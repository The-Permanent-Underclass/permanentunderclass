//! Linux supervisor. The daemon owns the process group until waitpid has
//! drained all descendants. The worker receives a duplex socket on fd 0
//! (use read/write), null stdout, bounded stderr, cwd = scratch, and one
//! absolute path argument per verified shard root. No caller environment.
mod cgroup;
mod filesystem;
mod filter;
#[cfg(test)]
mod gpu_tests;
mod launch;
mod monitor;

use crate::*;
pub(crate) use filesystem::pin_devices;
pub use filesystem::{gpu_uuid, validate_gpu_policy_and_paths};
pub use filter::build_seccomp_policy;
use pu_proto::{Frame, ProtoError, ReceivedFrame, SessionQuota};
use std::{
    io::{self, Write},
    os::unix::net::UnixStream,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, OnceLock,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

type Result<T> = std::result::Result<T, SandboxError>;

fn sys(ret: i64) -> io::Result<i64> {
    if ret < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(ret)
    }
}

impl From<io::Error> for SandboxError {
    fn from(_: io::Error) -> Self {
        Self::IsolationFailed
    }
}

/// A single assignment owns one session and its memory reservation until
/// teardown, independently of the lifetime of the public worker handle.
#[derive(Clone, Default)]
pub struct Supervisor {
    active: Arc<AtomicUsize>,
    pub logger: SupervisorLogger,
}

impl Supervisor {
    pub fn active_reservations(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }
    pub fn active_sessions(&self) -> usize {
        self.active_reservations()
    }

    pub fn spawn(&self, config: SandboxConfig) -> Result<SandboxedWorker> {
        self.start(config, launch::Program::Worker, GpuPolicy::check_devices)
    }

    /// Only the installed runtime and device policy enter this short-lived
    /// process. It has no stage, model paths or permission to run tensor RPCs.
    pub fn spawn_cuda_probe(&self, mut config: SandboxConfig) -> Result<SandboxedWorker> {
        if config.python.is_none()
            || config.gpu_policy == GpuPolicy::Disabled
            || !config.ro_shard_dirs.is_empty()
        {
            return Err(SandboxError::InvalidPolicy);
        }
        config.max_wall_ms = config.max_wall_ms.min(30_000);
        config.max_cpu_secs = config.max_cpu_secs.min(30);
        config.allowed_opcodes = ClosedOpSet::NONE.with(Opcode::Hello);
        self.start(config, launch::Program::CudaProbe, GpuPolicy::check_devices)
    }

    fn start(
        &self,
        mut config: SandboxConfig,
        program: launch::Program,
        check_devices: impl FnOnce(GpuPolicy) -> Result<()>,
    ) -> Result<SandboxedWorker> {
        config.validate_with_devices(check_devices)?;
        program.check_cuda_runtime(&config)?;
        let identity = gpu_uuid(config.gpu_policy)?;
        if config.expected_gpu_uuid.is_some() && config.expected_gpu_uuid != identity {
            return Err(SandboxError::GpuUnavailable);
        }
        config.expected_gpu_uuid = identity;
        let (tx, rx) = mpsc::sync_channel(1);
        let state = Arc::new(State {
            supervisor: self.clone(),
            ..State::default()
        });
        let allowed = config.allowed_opcodes;
        let wall = Duration::from_millis(config.max_wall_ms);
        let shared = state.clone();
        // Linux PDEATHSIG tracks the creating *thread*. Keep that thread
        // alive even when the client moves the handle to another executor.
        let thread = thread::Builder::new()
            .name("pu-watch".into())
            .spawn(move || monitor::run(config, program, shared, tx))?;
        let Ok((pid, status, started)) = rx.recv() else {
            return Err(thread
                .join()
                .ok()
                .and_then(|r| r.err())
                .unwrap_or(SandboxError::IsolationFailed));
        };
        Ok(SandboxedWorker {
            pid,
            status,
            cancel: Cancellation {
                state,
                watcher: thread.thread().clone(),
            },
            started,
            wall,
            allowed,
            thread: Some(thread),
            result: Ok(()),
        })
    }
}

// The first teardown request wins. A lost stream is not a caller cancel:
// Linux can close fd 0 before waitid reports the worker's terminating signal.
#[derive(Clone, Copy)]
enum StopRequest {
    Cancel,
    IpcError(SandboxError),
}

#[derive(Default)]
struct State {
    supervisor: Supervisor,
    stop: OnceLock<StopRequest>,
    ipc: Mutex<Option<UnixStream>>,
}

/// Can interrupt a blocked exchange from another thread. `wait` joins the
/// teardown; `cancel` combines both operations on the owning handle.
#[derive(Clone)]
pub struct Cancellation {
    state: Arc<State>,
    watcher: thread::Thread,
}
impl Cancellation {
    pub fn cancel(&self) {
        self.request(StopRequest::Cancel);
    }

    fn request(&self, reason: StopRequest) {
        let _ = self.state.stop.set(reason);
        self.watcher.unpark();
    }
}

pub struct SandboxedWorker {
    pid: u32,
    status: IsolationStatus,
    cancel: Cancellation,
    started: Instant,
    wall: Duration,
    allowed: ClosedOpSet,
    thread: Option<JoinHandle<Result<()>>>,
    result: Result<()>,
}

impl SandboxedWorker {
    pub fn spawn(config: SandboxConfig) -> Result<Self> {
        Supervisor::default().spawn(config)
    }
    pub fn pid(&self) -> u32 {
        self.pid
    }
    pub fn isolation_status(&self) -> IsolationStatus {
        self.status
    }
    pub fn cancellation(&self) -> Cancellation {
        self.cancel.clone()
    }
    pub fn supervisor(&self) -> &Supervisor {
        &self.cancel.state.supervisor
    }

    /// Single-flight dispatch. Validate the closed op and full PU01 request
    /// before writing even the prefix. Never expose the unfiltered socket.
    pub fn exchange<'a>(
        &mut self,
        version: u16,
        opcode: u16,
        request: &Frame,
        quota: &'a SessionQuota,
    ) -> Result<ReceivedFrame<'a>> {
        let op = self.allowed.check(version, opcode, request.msg_type())?;
        let bytes = request.encode().map_err(|_| SandboxError::InvalidFrame)?;
        self.check_live()?;
        let ipc = self
            .cancel
            .state
            .ipc
            .lock()
            .unwrap()
            .as_ref()
            .map(UnixStream::try_clone)
            .transpose()?;
        let Some(mut stream) = ipc else {
            self.wait()?;
            return Err(SandboxError::Closed);
        };
        let mut event = SanitizedLogEvent::new(self.pid, EventKind::Dispatch);
        event.opcode = Some(op);
        event.session_id_hash_prefix = request.session_meta().map(|meta| {
            let hash = blake3::derive_key("pu-sandbox session log v1", &meta.session_nonce);
            hash[..8].try_into().unwrap()
        });
        self.supervisor().logger.record(event);
        let reply = (|| {
            stream.write_all(&version.to_le_bytes())?;
            stream.write_all(&opcode.to_le_bytes())?;
            stream.write_all(&bytes)?;
            Frame::read_from(&mut stream, quota)
        })();
        // A late reply is not valid just because the socket still had
        // buffered data when the deadline or cancellation fired.
        self.check_live()?;
        let error = match reply {
            Ok(frame) if valid_reply(request, &frame) => return Ok(frame),
            Err(ProtoError::UnexpectedEof | ProtoError::Io(_)) => SandboxError::WorkerFailed,
            _ => SandboxError::InvalidFrame,
        };
        // Never resynchronize a damaged stream or drain its body.
        self.cancel.request(StopRequest::IpcError(error));
        self.wait()?;
        Err(error)
    }

    fn check_live(&mut self) -> Result<()> {
        if self.cancel.state.stop.get().is_some() || self.started.elapsed() >= self.wall {
            self.wait()?;
            return Err(SandboxError::Closed);
        }
        Ok(())
    }

    pub fn wait(&mut self) -> Result<()> {
        if let Some(thread) = self.thread.take() {
            self.result = thread.join().unwrap_or(Err(SandboxError::WorkerFailed));
        }
        self.result
    }
    pub fn cancel(&mut self) -> Result<()> {
        self.cancel.cancel();
        self.wait()
    }
    pub fn shutdown(&mut self) -> Result<()> {
        self.cancel()
    }
}

fn valid_reply(request: &Frame, response: &Frame) -> bool {
    use pu_proto::MsgType;
    if response.msg_type() == MsgType::Error {
        return true;
    }
    let expected = match request.msg_type() {
        MsgType::ForwardReq => MsgType::ForwardResp,
        MsgType::VerifyReq => MsgType::VerifyResp,
        control => control,
    };
    expected == response.msg_type() && request.session_meta() == response.session_meta()
}

impl Drop for SandboxedWorker {
    fn drop(&mut self) {
        let _ = self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pu_proto::SessionMeta;

    #[test]
    fn s5_replies_must_echo_the_entire_outstanding_rpc() {
        let meta = SessionMeta {
            session_nonce: [1; 16],
            attempt_id: 4,
            generation: 2,
            stage_id: 1,
            seq_pos: 5,
            deadline_ms: 1234,
        };
        let request = Frame::Cancel { meta };
        assert!(valid_reply(&request, &request));
        for meta in [
            SessionMeta {
                attempt_id: 3,
                ..meta
            },
            SessionMeta {
                generation: 1,
                ..meta
            },
            SessionMeta {
                stage_id: 0,
                ..meta
            },
            SessionMeta { seq_pos: 4, ..meta },
            SessionMeta {
                deadline_ms: 1235,
                ..meta
            },
        ] {
            assert!(!valid_reply(&request, &Frame::Cancel { meta }));
        }
    }
}

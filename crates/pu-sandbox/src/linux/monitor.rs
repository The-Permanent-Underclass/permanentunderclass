use super::{cgroup::Cgroup, filesystem::Scratch, launch, sys, Result, State, StopRequest};
use crate::{
    EventKind, IsolationStatus, SandboxConfig, SandboxError, SanitizedLogEvent, MEMORY_LIMIT_EXIT,
};
use std::{
    collections::HashSet,
    fs,
    io::{self, Read},
    net::Shutdown,
    os::{fd::AsRawFd, unix::process::ExitStatusExt},
    process::{Child, ChildStderr, ExitStatus},
    sync::{atomic::Ordering, mpsc::SyncSender, Arc},
    thread,
    time::{Duration, Instant},
};

const TICK: Duration = Duration::from_millis(5);

struct Group(Option<Child>);

impl Group {
    // Do not reap even a naturally exited leader before signalling the
    // group: its zombie pins the PGID against reuse until kill completes.
    fn reap(&mut self) -> io::Result<(ExitStatus, Duration)> {
        let mut child = self.0.take().ok_or(io::ErrorKind::InvalidInput)?;
        let pgid = child.id() as i32;
        // SAFETY: setsid completed before spawn returned. Seccomp prevents
        // descendants from leaving this group or selecting another parent.
        unsafe {
            libc::kill(-pgid, libc::SIGKILL);
        }
        // Hard RLIMIT_CPU delivers SIGKILL. Read Linux's CPUCLOCK_PROF
        // (MAKE_PROCESS_CPUCLOCK(pid, 0)) while WNOWAIT still pins the
        // leader. Unlike wait4's adjusted rusage this is the actual clock
        // used by the kernel to enforce the limit.
        let clock = (!pgid) << 3;
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: ts is writable; a failed query cannot skip the wait.
        let cpu = if unsafe { libc::clock_gettime(clock, &mut ts) } == 0 {
            Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32)
        } else {
            Duration::ZERO
        };
        let status = child.wait()?;
        loop {
            // The subreaper adopts orphaned grandchildren synchronously.
            // __WALL includes clone children with nonstandard exit signals.
            let n = unsafe { libc::waitpid(-pgid, std::ptr::null_mut(), libc::__WALL) };
            if n >= 0 {
                continue;
            }
            let err = io::Error::last_os_error();
            match err.raw_os_error() {
                Some(libc::EINTR) => continue,
                Some(libc::ECHILD) => return Ok((status, cpu)),
                _ => return Err(err),
            }
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        if self.0.is_some() {
            let _ = self.reap();
        }
    }
}

struct Reservation(Arc<State>);
impl Drop for Reservation {
    fn drop(&mut self) {
        if let Some(ipc) = self.0.ipc.lock().unwrap().take() {
            let _ = ipc.shutdown(Shutdown::Both);
        }
        self.0.supervisor.active.fetch_sub(1, Ordering::Release);
    }
}

pub(super) fn run(
    cfg: SandboxConfig,
    program: launch::Program,
    state: Arc<State>,
    ready: SyncSender<(u32, IsolationStatus, Instant)>,
) -> Result<()> {
    // SAFETY: process-wide adopter; all waits below are group-specific.
    unsafe {
        sys(libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0).into())?;
    }
    let scratch = Scratch::create(&cfg.scratch_dir)?;
    let cg = Cgroup::create(&cfg)?;
    // Without CONFIG_PROC_CHILDREN a missing children file would look like
    // a disappearing task on every scan. Require a group accounting path.
    if cg.is_none() && cfg.max_procs > 1 {
        fs::File::open("/proc/thread-self/children")?;
    }
    let started = Instant::now();
    let mut launch = launch::spawn(&cfg, &scratch, cg.as_ref(), program)?;
    let pid = launch.child.id();
    let status = launch.status(cg.is_some());
    let stderr = launch.child.stderr.take();
    let mut group = Group(Some(launch.child));
    let isolation = status?;
    let mut stderr = Stderr::new(stderr.ok_or(SandboxError::IsolationFailed)?)?;
    *state.ipc.lock().unwrap() = Some(launch.ipc);
    state.supervisor.active.fetch_add(1, Ordering::Release);
    let _reservation = Reservation(state.clone());
    let logger = &state.supervisor.logger;
    logger.record(SanitizedLogEvent::new(pid, EventKind::Started));
    if ready.send((pid, isolation, started)).is_err() {
        let _ = state.stop.set(StopRequest::Cancel);
    }
    let mut event = SanitizedLogEvent::new(pid, EventKind::Exited);
    let stop = watch(
        &cfg,
        &state,
        pid,
        started,
        &mut stderr,
        &mut event.rss_bytes,
    );
    let (exit, cpu) = group.reap().map_err(|_| SandboxError::CleanupFailed)?;
    let quota_result = launch
        .broker
        .join()
        .unwrap_or(Err(io::ErrorKind::Other.into()));
    stderr.drain();
    event.exit_code = exit.code();
    event.signal = exit.signal();
    event.stderr_bytes = stderr.bytes;
    event.wall_ms = started.elapsed().as_millis() as u64;
    // Kernel limit evidence takes precedence over a resulting IPC failure.
    let killed = event.signal == Some(libc::SIGKILL);
    let cpu_exceeded = event.signal == Some(libc::SIGXCPU)
        || (killed && cpu >= Duration::from_secs(cfg.max_cpu_secs));
    let mut result = match stop {
        _ if event.exit_code == Some(MEMORY_LIMIT_EXIT) || cg.as_ref().is_some_and(Cgroup::oom) => {
            Err(SandboxError::MemoryLimitExceeded)
        }
        Err(error) => Err(error),
        Ok(_) if cpu_exceeded => Err(SandboxError::CpuLimitExceeded),
        Ok(Some(StopRequest::IpcError(error))) => Err(error),
        Ok(Some(StopRequest::Cancel)) if killed => {
            event.event_kind = EventKind::Cancelled;
            Ok(())
        }
        Ok(_) if !exit.success() || quota_result.is_err() => Err(SandboxError::WorkerFailed),
        Ok(_) => Ok(()),
    };
    if scratch.cleanup().is_err() || cg.as_ref().is_some_and(|g| g.cleanup().is_err()) {
        result = Err(SandboxError::CleanupFailed);
    }
    event.err_code = result.err();
    logger.record(event);
    result
}

fn watch(
    cfg: &SandboxConfig,
    state: &State,
    pid: u32,
    start: Instant,
    stderr: &mut Stderr,
    peak: &mut u64,
) -> Result<Option<StopRequest>> {
    let wall = Duration::from_millis(cfg.max_wall_ms);
    loop {
        // Attribute a kill to a request only if the leader was still live
        // after that request. Never consult a later cancel during teardown.
        let requested = state.stop.get().copied();
        // SAFETY: waitid initializes siginfo; WNOWAIT keeps the PID pinned.
        unsafe {
            let mut info = std::mem::zeroed();
            let ret = libc::waitid(
                libc::P_PID,
                pid,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            );
            if ret < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                continue;
            }
            sys(ret.into())?;
            if info.si_pid() != 0 {
                return Ok(None);
            }
        }
        if requested.is_some() {
            return Ok(requested);
        }
        if start.elapsed() >= wall {
            return Err(SandboxError::WallClockExceeded);
        }
        *peak = (*peak).max(rss(pid, cfg.max_rss_bytes)?);
        if *peak > cfg.max_rss_bytes {
            return Err(SandboxError::MemoryLimitExceeded);
        }
        stderr.drain();
        let delay = TICK.min(wall.saturating_sub(start.elapsed()));
        thread::park_timeout(delay);
    }
}

// A task can vanish before open (ENOENT) or during a procfs read (ESRCH).
// Do not silently discard permission or other monitoring failures.
fn proc_entry<T>(entry: io::Result<T>) -> io::Result<Option<T>> {
    match entry {
        Ok(value) => Ok(Some(value)),
        Err(e) if e.kind() == io::ErrorKind::NotFound || e.raw_os_error() == Some(libc::ESRCH) => {
            Ok(None)
        }
        Err(e) => Err(e),
    }
}

/// Include forked workers even without a delegated cgroup. Count each
/// process once, even if it is reparented during the scan.
fn rss(pid: u32, limit: u64) -> io::Result<u64> {
    let mut todo = vec![pid];
    let mut visited = HashSet::new();
    let mut total = 0u64;
    while let Some(pid) = todo.pop() {
        if !visited.insert(pid) {
            continue;
        }
        let Some(status) = proc_entry(fs::read_to_string(format!("/proc/{pid}/status")))? else {
            continue;
        };
        if let Some(kb) = status.lines().find_map(|s| s.strip_prefix("VmRSS:")) {
            let kb = kb
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())
                .ok_or(io::ErrorKind::InvalidData)?;
            total = total.saturating_add(kb.saturating_mul(1024));
            if total > limit {
                break;
            }
        }
        let Some(tasks) = proc_entry(fs::read_dir(format!("/proc/{pid}/task")))? else {
            continue;
        };
        for task in tasks {
            let Some(task) = proc_entry(task)? else {
                continue;
            };
            if let Some(children) = proc_entry(fs::read_to_string(task.path().join("children")))? {
                for child in children.split_whitespace() {
                    todo.push(child.parse().map_err(|_| io::ErrorKind::InvalidData)?);
                }
            }
        }
    }
    Ok(total)
}

struct Stderr {
    pipe: ChildStderr,
    ring: [u8; 4096],
    bytes: u64,
}

impl Stderr {
    fn new(pipe: ChildStderr) -> io::Result<Self> {
        // SAFETY: only this reader owns the read end of the pipe.
        unsafe {
            sys(libc::fcntl(pipe.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK).into())?;
        }
        Ok(Self {
            pipe,
            ring: [0; 4096],
            bytes: 0,
        })
    }

    fn drain(&mut self) {
        // Bounded work even when a worker never stops writing.
        for _ in 0..32 {
            let offset = self.bytes as usize % self.ring.len();
            match self.pipe.read(&mut self.ring[offset..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => self.bytes = self.bytes.saturating_add(n as u64),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_disappearing_tasks_are_skipped() {
        let read_error = |errno| proc_entry::<()>(Err(io::Error::from_raw_os_error(errno)));
        for errno in [libc::ENOENT, libc::ESRCH] {
            assert_eq!(read_error(errno).unwrap(), None);
        }
        for errno in [libc::EACCES, libc::EIO] {
            assert_eq!(read_error(errno).unwrap_err().raw_os_error(), Some(errno));
        }
    }
}

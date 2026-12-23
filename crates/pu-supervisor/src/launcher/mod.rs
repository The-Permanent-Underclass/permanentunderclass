//! Only verified snapshots enter the sandbox.
mod execution;
mod plan;
mod session;

use plan::Plan;
use pu_proto::{Frame, ReceivedFrame, SessionQuota, MAX_LOGICAL_FRAME_BYTES};
use pu_sandbox::{
    ClosedOpSet, GpuPolicy, Opcode, PythonRuntime, SandboxConfig, SandboxError, SandboxedWorker,
    Supervisor, OPSET_VERSION,
};
use session::{now, Attempt, ERR_ATTEMPT, ERR_UNSUPPORTED_OP};
use std::{
    io::{self, Read, Write},
    path::PathBuf,
    process::ExitCode,
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

const OPS: ClosedOpSet = ClosedOpSet::NONE
    .with(Opcode::LoadStage)
    .with(Opcode::ReserveKv)
    .with(Opcode::StageFwd)
    .with(Opcode::RewindKv)
    .with(Opcode::FreeSession);

// The sandbox's lifetime watchdog is independent of the tighter RPC deadline.
// Cancellation also interrupts a blocked write or a partially delivered reply.
fn exchange<'a>(
    worker: &mut SandboxedWorker,
    op: Opcode,
    request: &Frame,
    quota: &'a SessionQuota,
) -> Result<ReceivedFrame<'a>, u16> {
    let deadline = request
        .session_meta()
        .map_or_else(|| now().saturating_add(30_000), |m| m.deadline_ms);
    let remaining = deadline.saturating_sub(now()).min(30_000);
    if remaining == 0 {
        return Err(ERR_ATTEMPT);
    }
    let expires = Instant::now() + Duration::from_millis(remaining);
    let cancel = worker.cancellation();
    let (tx, rx) = mpsc::channel();
    let result = thread::scope(|scope| {
        let timer = thread::Builder::new()
            .spawn_scoped(scope, move || {
                if rx
                    .recv_timeout(expires.saturating_duration_since(Instant::now()))
                    .is_err()
                {
                    cancel.cancel();
                }
            })
            .map_err(|_| ERR_ATTEMPT)?;
        let result = worker.exchange(OPSET_VERSION, op as u16, request, quota);
        let _ = tx.send(());
        timer.join().map_err(|_| ERR_ATTEMPT)?;
        result.map_err(|_| ERR_ATTEMPT)
    })?;
    if Instant::now() >= expires || now() >= deadline || matches!(*result, Frame::Error { .. }) {
        return Err(ERR_ATTEMPT);
    }
    Ok(result)
}

/// Finish and reap the shard-free probe before opening either stage. Even a
/// successful exit must carry the expected CUDA class, not a CPU Hello echo.
fn launch_pair(
    execution: &execution::StageLaunchPlan,
    probe: impl FnOnce() -> Result<SandboxedWorker, SandboxError>,
    mut stage: impl FnMut(usize) -> Result<SandboxedWorker, SandboxError>,
) -> Result<([SandboxedWorker; 2], Option<String>), SandboxError> {
    let mut class = None;
    if execution.gpu != GpuPolicy::Disabled {
        let mut process = probe()?;
        let nonce = *b"pu-cuda-probe-v1";
        let quota = SessionQuota::new(16);
        let reply = exchange(&mut process, Opcode::Hello, &Frame::Hello { nonce }, &quota)
            .map_err(|_| SandboxError::GpuUnavailable)?;
        let Frame::Hello { nonce: ack } = &*reply else {
            return Err(SandboxError::GpuUnavailable);
        };
        class = Some(
            execution
                .arithmetic_class(&nonce, ack)
                .ok_or(SandboxError::GpuUnavailable)?,
        );
        process.wait().map_err(|_| SandboxError::GpuUnavailable)?;
    }
    Ok(([stage(0)?, stage(1)?], class))
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    // All launch parameters are local. No path or executable exists in the RPC schema.
    let mut args = std::env::args_os().skip(1);
    let manifest = PathBuf::from(args.next().ok_or("manifest")?);
    let config = PathBuf::from(args.next().ok_or("config")?);
    let split = args.next().ok_or("cut")?.to_str().ok_or("cut")?.parse()?;
    let python = PathBuf::from(args.next().ok_or("python")?).canonicalize()?;
    let runtime = PythonRuntime {
        worker_package: PathBuf::from(args.next().ok_or("worker")?).canonicalize()?,
        site_packages: PathBuf::from(args.next().ok_or("packages")?).canonicalize()?,
    };
    let execution = execution::StageLaunchPlan::parse(args)?;
    let mut plan = Plan::prepare(&manifest, &config, split)?;
    let supervisor = Supervisor::default();
    let mut base = SandboxConfig::new(python, plan.dir.path().join("probe"));
    base.allowed_opcodes = OPS;
    base.gpu_policy = execution.gpu;
    base.expected_gpu_uuid = pu_sandbox::gpu_uuid(execution.gpu)?;
    base.dtype = execution.dtype;
    base.python = Some(runtime);
    let (mut workers, mut arithmetic_class) = launch_pair(
        &execution,
        || supervisor.spawn_cuda_probe(base.clone()),
        |i| {
            let mut cfg = base.clone();
            cfg.scratch_dir = plan.dir.path().join(format!("scratch{i}"));
            cfg.ro_shard_dirs.push(plan.stages[i].root.clone());
            supervisor.spawn(cfg)
        },
    )?;
    for (worker, stage) in workers.iter_mut().zip(&plan.stages) {
        let request = Frame::Hello {
            nonce: stage.commitment,
        };
        let quota = SessionQuota::new(16);
        let reply = exchange(worker, Opcode::LoadStage, &request, &quota).map_err(|_| "load")?;
        let Frame::Hello { nonce } = &*reply else {
            return Err("load".into());
        };
        let class = execution
            .arithmetic_class(&stage.commitment, nonce)
            .ok_or("profile")?;
        if arithmetic_class
            .as_ref()
            .is_some_and(|prior| prior != &class)
        {
            return Err("mixed profiles".into());
        }
        arithmetic_class = Some(class);
    }
    plan.ready["arith_class_id"] = serde_json::json!(arithmetic_class);
    let mut output = io::stdout().lock();
    plan.ready["pids"] = serde_json::json!([workers[0].pid(), workers[1].pid()]);
    writeln!(output, "{}", plan.ready)?;
    output.flush()?;
    let mut input = io::stdin().lock();
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let mut attempt = Attempt::default();
    loop {
        let mut prefix = [0; 4];
        if input.read_exact(&mut prefix).is_err() {
            break;
        }
        let version = u16::from_le_bytes([prefix[0], prefix[1]]);
        let opcode = u16::from_le_bytes([prefix[2], prefix[3]]);
        let req = Frame::read_from(&mut input, &quota)?;
        let result = match OPS.check(version, opcode, req.msg_type()) {
            Ok(op) if op != Opcode::LoadStage => attempt.dispatch(&plan, &mut workers, op, &req),
            _ => Err(ERR_UNSUPPORTED_OP),
        };
        let failed = matches!(result, Err(ERR_ATTEMPT));
        if failed {
            attempt.abort(&mut workers);
            for worker in &mut workers {
                let _ = worker.shutdown();
            }
        }
        let reply = result.unwrap_or_else(|code| Frame::Error { code });
        output.write_all(&reply.encode()?)?;
        // Local receipt only. A bit is set only on a validated FreeSession ACK.
        output.write_all(&[
            attempt.active(),
            attempt.free_acks,
            supervisor.active_reservations() as u8,
        ])?;
        output.flush()?;
        if failed {
            break;
        }
    }
    Ok(())
}

pub(super) fn start() -> ExitCode {
    if run().is_ok() {
        ExitCode::SUCCESS
    } else {
        eprintln!("ERR_SUPERVISOR");
        ExitCode::FAILURE
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_runtime_reaps_probe_without_starting_stages() {
        let tmp = tempfile::tempdir().unwrap();
        let execution = execution::StageLaunchPlan {
            gpu: GpuPolicy::Nvidia {
                device_index: 1,
                vram_limit_bytes: pu_sandbox::MIN_VRAM_BYTES,
            },
            ..Default::default()
        };
        // Simulate passing device admission, but the sandboxed runtime exits
        // without a working CUDA context. Even exit 0 isn't a valid receipt.
        for exe in ["/usr/bin/false", "/usr/bin/true"] {
            let supervisor = Supervisor::default();
            let cfg = SandboxConfig::new(PathBuf::from(exe), tmp.path().join("probe"));
            let mut starts = 0;
            let result = launch_pair(
                &execution,
                || supervisor.spawn(cfg),
                |_| {
                    starts += 1;
                    Err(SandboxError::InvalidPolicy)
                },
            );
            assert!(matches!(result, Err(SandboxError::GpuUnavailable)));
            assert_eq!(starts, 0);
            assert_eq!(supervisor.active_reservations(), 0);
            let events = supervisor.logger.events();
            let pids: Vec<_> = events
                .iter()
                .filter(|e| e.event_kind == pu_sandbox::EventKind::Started)
                .map(|e| e.worker_id)
                .collect();
            assert_eq!(pids.len(), 1);
            assert!(!PathBuf::from(format!("/proc/{}", pids[0])).exists());
            assert!(!tmp.path().join("probe").exists());
        }
    }
}

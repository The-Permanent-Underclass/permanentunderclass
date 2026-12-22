//! Only verified snapshots enter the sandbox.
mod execution;
mod plan;
mod session;

use plan::Plan;
use pu_proto::{Frame, ReceivedFrame, SessionQuota, MAX_LOGICAL_FRAME_BYTES};
use pu_sandbox::{
    ClosedOpSet, Opcode, PythonRuntime, SandboxConfig, SandboxedWorker, Supervisor, OPSET_VERSION,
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
    let launch = |i: usize| {
        let mut cfg =
            SandboxConfig::new(python.clone(), plan.dir.path().join(format!("scratch{i}")));
        cfg.allowed_opcodes = OPS;
        cfg.gpu_policy = execution.gpu;
        cfg.dtype = execution.dtype;
        cfg.python = Some(runtime.clone());
        cfg.ro_shard_dirs.push(plan.stages[i].root.clone());
        supervisor.spawn(cfg)
    };
    let mut workers = [launch(0)?, launch(1)?];
    let mut arithmetic_class = None;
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

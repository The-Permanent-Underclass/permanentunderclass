use super::{
    exchange,
    plan::{span, Stage},
    session::cuts,
    OPS,
};
pub(crate) use super::{
    plan::span::{settings, snapshot},
    session::now,
};
use crate::{
    model::{CpuProfile, Model},
    DonorArgs, Fallible,
};
use pu_proto::{Cut, DType, Frame, SessionMeta, SessionQuota, TensorCut};
use pu_sandbox::{Opcode, PythonRuntime, SandboxConfig, SandboxedWorker};
use pu_shards::LayerRange;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicBool, Ordering},
    thread,
    time::Duration,
};
use tempfile::TempDir;

#[cfg(test)]
pub(crate) use super::plan::span::prepare as prepare_stage;

pub(crate) struct Assignment {
    pub stage: Stage,
    config: SandboxConfig,
    _dir: TempDir,
}

// Closed, compile-time import set for both the boundary and the sandbox.
// Neither a shard path nor an installed pu_worker can supply a missing module.
const PACKAGE: &[(&str, &str)] = &[
    ("__init__.py", ""),
    ("cpu.py", include_str!("../python/cpu.py")),
    (
        "worker.py",
        include_str!("../../../python/pu_worker/worker.py"),
    ),
    (
        "model.py",
        include_str!("../../../python/pu_worker/model.py"),
    ),
    ("wire.py", include_str!("../../../python/pu_worker/wire.py")),
    #[cfg(worker_execution)]
    (
        "execution.py",
        include_str!("../../../python/pu_worker/execution.py"),
    ),
];
const ENTRY: &str = include_str!("../python/worker.py");

pub(crate) fn source_id() -> blake3::Hash {
    static ID: std::sync::OnceLock<blake3::Hash> = std::sync::OnceLock::new();
    *ID.get_or_init(|| {
        let mut hash = blake3::Hasher::new_derive_key("pu-node CPU worker sources v1");
        hash.update(blake3::hash(ENTRY.as_bytes()).as_bytes());
        for (name, source) in PACKAGE {
            hash.update(name.as_bytes())
                .update(blake3::hash(source.as_bytes()).as_bytes());
        }
        hash.finalize()
    })
}

pub(crate) fn package(dir: &Path) -> Fallible<PathBuf> {
    let pkg = dir.join("pu_worker");
    fs::create_dir(&pkg)?;
    for (file, source) in PACKAGE {
        fs::write(pkg.join(file), source)?;
    }
    Ok(pkg)
}

impl Assignment {
    pub fn fits(&self, tokens: u32) -> bool {
        // The upstream two-stage supervisor budgets two anchor histories.
        // Here each streamed layer owns its own history, even in a long span.
        let stage = &self.stage;
        let n = u128::from(tokens);
        let history = 32 * (n + 1) * u128::from(stage.layers.len());
        stage.fits(1, tokens)
            && u128::from(stage.fixed_bytes) + n * u128::from(stage.bytes_per_row) + history
                <= u128::from(super::plan::STATE_CAP)
    }

    pub fn prepare(args: &DonorArgs, model: &Model) -> Fallible<Self> {
        Self::prepare_span(
            model,
            args.stage_range,
            &args.common.worker_python,
            &args.scratch_root,
            args.max_rss_bytes,
            args.max_wall_ms,
        )
    }

    pub(crate) fn prepare_span(
        model: &Model,
        range: LayerRange,
        interpreter: &Path,
        scratch: &Path,
        max_rss_bytes: u64,
        max_wall_ms: u64,
    ) -> Fallible<Self> {
        let root = scratch.canonicalize()?;
        let dir = tempfile::Builder::new()
            .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .tempdir_in(root)?;
        let weights = dir.path().join("weights");
        fs::create_dir(&weights)?;
        let stage = span::prepare(model, &weights, range)?;
        let code = dir.path().join("runtime");
        fs::create_dir(&code)?;
        package(&code)?;
        fs::write(code.join("worker.py"), ENTRY)?;
        // Resolve only the trusted local interpreter and venv. No worker code
        // or weight loading executes outside pu-sandbox.
        let python = Command::new(interpreter)
            .args([
                "-IB",
                "-c",
                "import sys,sysconfig;print(sys.executable);print(sysconfig.get_path('purelib'))",
            ])
            .stderr(Stdio::null())
            .output()?;
        if !python.status.success() {
            return Err("runtime".into());
        }
        let output = std::str::from_utf8(&python.stdout)?;
        let (exe, packages) = output.trim_end().split_once('\n').ok_or("runtime")?;
        let mut config =
            SandboxConfig::new(Path::new(exe).canonicalize()?, dir.path().join("scratch"));
        config.python = Some(PythonRuntime {
            worker_package: code,
            site_packages: Path::new(packages).canonicalize()?,
        });
        config.ro_shard_dirs.push(weights);
        config.allowed_opcodes = OPS.with(Opcode::Hello);
        config.max_rss_bytes = max_rss_bytes;
        config.max_wall_ms = max_wall_ms;
        Ok(Self {
            stage,
            config,
            _dir: dir,
        })
    }

    pub fn launch_unless_stopped(
        &self,
        stop: &AtomicBool,
    ) -> Fallible<Option<(SandboxedWorker, CpuProfile)>> {
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        let mut worker = SandboxedWorker::spawn(self.config.clone())?;
        let status = worker.isolation_status();
        if !status.landlock_fs_enforced || !status.rlimits_applied || !status.seccomp_net_denied {
            return Err("isolation".into());
        }
        // A signal can arrive during a cold LoadStage, before a peer stream
        // exists. Interrupt the IPC rather than waiting for its 30 s deadline.
        let kill = worker.cancellation();
        let profile = thread::scope(|scope| {
            let task = scope.spawn(|| -> Option<CpuProfile> {
                echo(
                    &mut worker,
                    Opcode::LoadStage,
                    Frame::Hello {
                        nonce: self.stage.commitment,
                    },
                )
                .ok()?;
                let quota = SessionQuota::new(16);
                let request = Frame::Hello { nonce: [0; 16] };
                let reply = exchange(&mut worker, Opcode::Hello, &request, &quota).ok()?;
                match *reply {
                    Frame::Hello { nonce } if nonce != [0; 16] => Some(CpuProfile(nonce)),
                    _ => None,
                }
            });
            while !task.is_finished() {
                if stop.load(Ordering::Acquire) {
                    kill.cancel();
                    break;
                }
                thread::sleep(Duration::from_millis(20));
            }
            task.join().ok().flatten()
        });
        if stop.load(Ordering::Acquire) {
            return Ok(None);
        }
        Ok(Some((worker, profile.ok_or("exchange")?)))
    }
}

fn echo(worker: &mut SandboxedWorker, op: Opcode, frame: Frame) -> Fallible<()> {
    let quota = SessionQuota::new(64);
    if *exchange(worker, op, &frame, &quota).map_err(|_| "exchange")? != frame {
        return Err("echo".into());
    }
    Ok(())
}

pub(crate) fn reserve(
    worker: &mut SandboxedWorker,
    range: LayerRange,
    meta: SessionMeta,
    max_tokens: u32,
) -> Fallible<()> {
    for id in range.start..range.end {
        let meta = SessionMeta {
            stage_id: id.try_into()?,
            seq_pos: 1,
            ..meta
        };
        echo(
            worker,
            Opcode::ReserveKv,
            Frame::ReserveKv { meta, max_tokens },
        )?;
    }
    Ok(())
}

pub(crate) fn valid(cut: &Cut, width: u32, pos: u32) -> bool {
    cuts::valid(cut, width, pos) && cut.position_ids.data == pos.to_le_bytes()
}

pub(crate) fn anchor(previous: [u8; 32], meta: SessionMeta) -> [u8; 32] {
    let start = u32::from(meta.stage_id);
    cuts::next(
        previous,
        meta.seq_pos,
        LayerRange {
            start,
            end: start + 1,
        },
    )
}

// A span retains one activation at a time. Local replay and donor execution
// feed each layer their own preceding output, never the other party's cut.
pub(crate) struct Row {
    meta: SessionMeta,
    hidden: Vec<u8>,
}

impl Row {
    pub fn new(meta: SessionMeta, input: &Cut) -> Self {
        Self {
            meta,
            hidden: input.hidden_states.data.clone(),
        }
    }

    pub fn step(
        &mut self,
        worker: &mut SandboxedWorker,
        model: &Model,
        anchor: &mut [u8; 32],
    ) -> Fallible<(SessionMeta, Cut)> {
        let meta = self.meta;
        let mut input = crate::model::row(&self.hidden, meta.seq_pos, model.width);
        input.kv_anchor = *anchor;
        let output = forward(worker, model, meta, input)?;
        *anchor = output.kv_anchor;
        self.hidden.clone_from(&output.hidden_states.data);
        self.meta.stage_id = meta.stage_id.checked_add(1).ok_or("layer")?;
        Ok((meta, output))
    }
}

pub(crate) fn forward(
    worker: &mut SandboxedWorker,
    model: &Model,
    meta: SessionMeta,
    input: Cut,
) -> Fallible<Cut> {
    let id = u32::from(meta.stage_id);
    let expected = anchor(input.kv_anchor, meta);
    let request = Frame::ForwardReq { meta, cut: input };
    let quota = SessionQuota::new(model.frame_limit());
    let reply = exchange(worker, Opcode::StageFwd, &request, &quota).map_err(|_| "exchange")?;
    let Frame::ForwardResp { cut, .. } = &*reply else {
        return Err("reply".into());
    };
    let k = model.top_k(id);
    if cut.kv_anchor != expected || !valid(cut, model.width + 2 * k, meta.seq_pos) {
        return Err("reply".into());
    }
    let mut out = crate::model::row(
        &cut.hidden_states.data[..4 * model.width as usize],
        meta.seq_pos,
        model.width,
    );
    out.kv_anchor = expected;
    if k > 0 {
        let tail = &cut.hidden_states.data[4 * model.width as usize..];
        let (ids, weights) = tail.split_at(k as usize * 4);
        out.moe_expert_ids = Some(TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1, k],
            data: ids.to_vec(),
        });
        out.moe_router_weights = Some(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, k],
            data: weights.to_vec(),
        });
    }
    if !crate::verify::valid(model, &out, meta) {
        return Err("reply".into());
    }
    Ok(out)
}

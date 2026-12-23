//! One isolated worker per session. GPU access is opt-in. Paths and limits come from the local
//! donor, never the peer. Feed manifest-derived resource limits into
//! [`SandboxConfig`]; the sandbox never infers shapes, dtypes, expert counts
//! or resident memory from a model name or on-disk file size.
//!
//! The Linux backend requires Landlock ABI 1+, seccomp user notification,
//! openat2, close_range and procfs. Missing mandatory controls reject launch.
//! Supply a trusted native executable, verified local shard directories and
//! a **nonexistent** scratch path beneath a private supervisor-owned parent.
//! Scratch permits 64 regular-file create attempts at 1 MiB per file. Task
//! creation attempts, including threads, charge the worker's lifetime process
//! budget. Each worker owns one reservation until its process group is reaped.
#![deny(unsafe_op_in_unsafe_fn)]

mod ops;
pub use ops::*;

use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use thiserror::Error;

/// Linux runs native workers on little-endian x86-64, arm64 and riscv64.
/// The daemon is a child subreaper; do not run competing wait(-1) loops.
/// Other targets export policy types but no launcher. A macOS backend must
/// apply a deny-default Seatbelt profile (sandbox-exec), inherited IPC only,
/// rlimits and group teardown. Windows requires an AppContainer without
/// network capabilities, explicit handle and filesystem ACLs, and a suspended
/// launch into a memory/CPU limited kill-on-close Job Object before resume.
#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]
#[path = "linux/mod.rs"]
pub mod platform;
#[cfg(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
))]
pub use platform::*;

/// Worker runtime contract: report allocation failure with this exit status.
/// A failed mmap alone does not signal the process or notify its parent.
pub const MEMORY_LIMIT_EXIT: i32 = 71;

/// Local, administrator-installed code only. Neither path comes from a
/// model, shard store, remote request or inherited Python environment.
#[derive(Clone)]
pub struct PythonRuntime {
    pub worker_package: PathBuf,
    pub site_packages: PathBuf,
}

pub const MIN_VRAM_BYTES: u64 = 64 << 20;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum GpuPolicy {
    #[default]
    Disabled,
    /// Requires the managed Python runtime to enforce the allocator limit.
    Nvidia {
        device_index: u32,
        vram_limit_bytes: u64,
    },
}

impl GpuPolicy {
    pub fn validate(self) -> Result<(), SandboxError> {
        match self {
            Self::Disabled => Ok(()),
            Self::Nvidia {
                device_index,
                vram_limit_bytes,
            } if device_index < 64 && vram_limit_bytes >= MIN_VRAM_BYTES => Ok(()),
            _ => Err(SandboxError::InvalidPolicy),
        }
    }

    fn check_devices(self) -> Result<(), SandboxError> {
        #[cfg(all(
            target_os = "linux",
            target_endian = "little",
            target_pointer_width = "64",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        ))]
        platform::pin_devices(self)?;
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ComputeDtype {
    #[default]
    Fp32,
    Bf16,
    Fp16,
}

impl ComputeDtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
        }
    }
}

#[derive(Clone)]
pub struct SandboxConfig {
    pub worker_bin: PathBuf,
    pub python: Option<PythonRuntime>,
    pub gpu_policy: GpuPolicy,
    /// If set, require the same physical GPU across probe and stage launches.
    pub expected_gpu_uuid: Option<String>,
    pub dtype: ComputeDtype,
    pub ro_shard_dirs: Vec<PathBuf>,
    /// A new directory in a trusted supervisor-owned parent. Never reused.
    pub scratch_dir: PathBuf,
    pub max_rss_bytes: u64,
    pub max_cpu_secs: u64,
    pub max_wall_ms: u64,
    pub max_open_fds: u64,
    pub max_procs: u64,
    pub disable_core_dumps: bool,
    pub deny_network: bool,
    pub allowed_opcodes: ClosedOpSet,
}

impl SandboxConfig {
    pub fn new(worker_bin: PathBuf, scratch_dir: PathBuf) -> Self {
        Self {
            worker_bin,
            python: None,
            gpu_policy: GpuPolicy::Disabled,
            expected_gpu_uuid: None,
            dtype: ComputeDtype::Fp32,
            scratch_dir,
            ro_shard_dirs: Vec::new(),
            max_rss_bytes: 4 << 30,
            max_cpu_secs: 60,
            max_wall_ms: 120_000,
            max_open_fds: 128,
            max_procs: 64,
            disable_core_dumps: true,
            deny_network: true,
            allowed_opcodes: ClosedOpSet::ALL,
        }
    }

    pub fn validate(&self) -> Result<(), SandboxError> {
        self.validate_with_devices(GpuPolicy::check_devices)
    }

    fn validate_with_devices(
        &self,
        check_devices: impl FnOnce(GpuPolicy) -> Result<(), SandboxError>,
    ) -> Result<(), SandboxError> {
        if !self.deny_network
            || !self.disable_core_dumps
            || self.max_open_fds < 4
            || [
                self.max_rss_bytes,
                self.max_cpu_secs,
                self.max_wall_ms,
                self.max_open_fds,
                self.max_procs,
            ]
            .iter()
            .any(|&n| n == 0 || n > i64::MAX as u64)
            || self.allowed_opcodes == ClosedOpSet::NONE
        {
            return Err(SandboxError::InvalidPolicy);
        }
        self.gpu_policy.validate()?;
        check_devices(self.gpu_policy)?;
        // Preserve GpuUnavailable for missing nodes. A visibility mask alone
        // cannot enforce the VRAM cap for a native executable.
        if self.python.is_none() && matches!(self.gpu_policy, GpuPolicy::Nvidia { .. }) {
            return Err(SandboxError::InvalidPolicy);
        }
        let runtime_dirs = self
            .python
            .iter()
            .flat_map(|rt| [&rt.worker_package, &rt.site_packages]);
        for dir in runtime_dirs.clone() {
            if !dir.is_dir()
                || self
                    .ro_shard_dirs
                    .iter()
                    .any(|shard| dir.starts_with(shard) || shard.starts_with(dir))
            {
                return Err(SandboxError::InvalidPath);
            }
        }
        for path in std::iter::once(&self.worker_bin)
            .chain(&self.ro_shard_dirs)
            .chain(runtime_dirs)
        {
            if !path.is_absolute()
                || path.parent().is_none()
                || path.canonicalize().ok().as_ref().map(|p| p.as_os_str())
                    != Some(path.as_os_str())
                || self.scratch_dir.starts_with(path)
            {
                return Err(SandboxError::InvalidPath);
            }
        }
        let parent = self.scratch_dir.parent().ok_or(SandboxError::InvalidPath)?;
        let name = self
            .scratch_dir
            .file_name()
            .ok_or(SandboxError::InvalidPath)?;
        if !self.worker_bin.is_file()
            || self.ro_shard_dirs.iter().any(|p| !p.is_dir())
            || parent
                .canonicalize()
                .map_err(|_| SandboxError::InvalidPath)?
                .join(name)
                .as_os_str()
                != self.scratch_dir.as_os_str()
            || self.scratch_dir.symlink_metadata().is_ok()
        {
            return Err(SandboxError::InvalidPath);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = self
                .worker_bin
                .metadata()
                .map_err(|_| SandboxError::InvalidPath)?
                .permissions()
                .mode();
            if mode & 0o111 == 0 || mode & 0o6000 != 0 {
                return Err(SandboxError::InvalidPath);
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IsolationStatus {
    pub seccomp_net_denied: bool,
    pub landlock_fs_enforced: bool,
    pub netns_isolated: bool,
    pub rlimits_applied: bool,
    pub cgroup_v2_applied: bool,
    pub readonly_bind_mounts: bool,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum SandboxError {
    #[error("invalid sandbox policy")]
    InvalidPolicy,
    #[error("NVIDIA device unavailable")]
    GpuUnavailable,
    #[error("invalid worker or staging path")]
    InvalidPath,
    #[error("sandbox setup failed")]
    IsolationFailed,
    #[error("unsupported operation")]
    UnsupportedOperation,
    #[error("invalid worker frame")]
    InvalidFrame,
    #[error("worker memory limit exceeded")]
    MemoryLimitExceeded,
    #[error("worker wall deadline exceeded")]
    WallClockExceeded,
    #[error("worker CPU limit exceeded")]
    CpuLimitExceeded,
    #[error("worker terminated abnormally")]
    WorkerFailed,
    #[error("worker unavailable")]
    Closed,
    #[error("sandbox teardown failed")]
    CleanupFailed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    Started,
    Dispatch,
    Cancelled,
    Exited,
}

/// Deliberately no free-form message, payload, path or underlying OS error.
#[derive(Clone, Copy, Debug)]
pub struct SanitizedLogEvent {
    pub event_kind: EventKind,
    pub worker_id: u32,
    pub session_id_hash_prefix: Option<[u8; 8]>,
    pub opcode: Option<Opcode>,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub rss_bytes: u64,
    pub wall_ms: u64,
    pub stderr_bytes: u64,
    pub err_code: Option<SandboxError>,
}

impl SanitizedLogEvent {
    fn new(worker_id: u32, event_kind: EventKind) -> Self {
        Self {
            event_kind,
            worker_id,
            session_id_hash_prefix: None,
            opcode: None,
            exit_code: None,
            signal: None,
            rss_bytes: 0,
            wall_ms: 0,
            stderr_bytes: 0,
            err_code: None,
        }
    }
}

#[derive(Clone, Default)]
pub struct SupervisorLogger(Arc<Mutex<VecDeque<SanitizedLogEvent>>>);

impl SupervisorLogger {
    pub fn events(&self) -> Vec<SanitizedLogEvent> {
        self.0.lock().unwrap().iter().copied().collect()
    }

    fn record(&self, event: SanitizedLogEvent) {
        let mut events = self.0.lock().unwrap();
        if events.len() == 256 {
            events.pop_front();
        }
        events.push_back(event);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unsafe_and_unlimited_policy_rejected_before_paths() {
        let cfg = SandboxConfig::new("worker".into(), "scratch".into());
        assert!(cfg.deny_network && cfg.disable_core_dumps);
        assert_eq!(cfg.validate(), Err(SandboxError::InvalidPath));
        for policy in [
            SandboxConfig {
                max_cpu_secs: u64::MAX,
                ..cfg.clone()
            },
            SandboxConfig {
                max_rss_bytes: 0,
                ..cfg.clone()
            },
            SandboxConfig {
                max_wall_ms: 0,
                ..cfg.clone()
            },
            SandboxConfig {
                max_open_fds: 3,
                ..cfg.clone()
            },
            SandboxConfig {
                max_procs: 0,
                ..cfg.clone()
            },
            SandboxConfig {
                allowed_opcodes: ClosedOpSet::NONE,
                ..cfg
            },
        ] {
            assert_eq!(policy.validate(), Err(SandboxError::InvalidPolicy));
        }
    }

    #[test]
    fn logs_are_bounded_across_clones() {
        let logger = SupervisorLogger::default();
        let sink = logger.clone();
        for pid in 1..=300 {
            sink.record(SanitizedLogEvent::new(pid, EventKind::Started));
        }
        let log = logger.events();
        assert_eq!(log.len(), 256);
        assert_eq!(log[0].worker_id, 45);
        assert_eq!(log.last().unwrap().worker_id, 300);
    }
}

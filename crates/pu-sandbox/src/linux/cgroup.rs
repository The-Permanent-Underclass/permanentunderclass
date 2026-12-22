//! Optional delegated cgroup v2 subtree. Never change the daemon's limits or
//! enable controllers in a shared parent.
use crate::SandboxConfig;
use std::{
    fs::{self, File},
    io,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub struct Cgroup(PathBuf);

impl Cgroup {
    pub fn create(cfg: &SandboxConfig) -> io::Result<Option<Self>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let membership = fs::read_to_string("/proc/self/cgroup")?;
        let Some(rel) = membership
            .lines()
            .find_map(|line| line.strip_prefix("0::/"))
        else {
            return Ok(None);
        };
        if Path::new(rel)
            .components()
            .any(|c| !matches!(c, std::path::Component::Normal(_)))
        {
            return Ok(None);
        }
        let base = Path::new("/sys/fs/cgroup").join(rel);
        if !base.join("cgroup.controllers").exists() {
            return Ok(None);
        }
        let name = format!(
            "pu-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = base.join(name);
        if let Err(e) = fs::create_dir(&path) {
            return match e.raw_os_error() {
                Some(libc::EROFS | libc::EACCES | libc::EPERM) => Ok(None),
                _ => Err(e),
            };
        }
        let group = Self(path);
        if !group.0.join("memory.max").exists() {
            return Ok(None);
        }
        fs::write(group.0.join("memory.max"), cfg.max_rss_bytes.to_string())?;
        fs::write(group.0.join("memory.oom.group"), "1")?;
        if group.0.join("pids.max").exists() {
            fs::write(group.0.join("pids.max"), cfg.max_procs.to_string())?;
        }
        Ok(Some(group))
    }

    /// A write alone is not evidence of a finite cgroup v2 charge limit.
    /// Read the kernel value back before allowing CUDA address reservations.
    pub fn memory_limit(&self) -> io::Result<u64> {
        let file = File::open(self.0.join("memory.max"))?;
        // SAFETY: fstatfs initializes stat on success; file remains open.
        let mut stat = unsafe { std::mem::zeroed() };
        super::sys(unsafe { libc::fstatfs(file.as_raw_fd(), &mut stat) }.into())?;
        if stat.f_type != libc::CGROUP2_SUPER_MAGIC {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        io::read_to_string(file)?
            .trim()
            .parse()
            .map_err(|_| io::ErrorKind::InvalidData.into())
    }

    pub fn membership(&self) -> io::Result<File> {
        File::options()
            .write(true)
            .open(self.0.join("cgroup.procs"))
    }

    pub fn oom(&self) -> bool {
        fs::read_to_string(self.0.join("memory.events")).is_ok_and(|s| {
            s.lines()
                .any(|line| line.strip_prefix("oom_kill ").is_some_and(|n| n != "0"))
        })
    }

    pub fn cleanup(&self) -> io::Result<()> {
        fs::remove_dir(&self.0)
    }
}

impl Drop for Cgroup {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

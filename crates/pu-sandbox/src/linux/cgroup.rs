//! A delegated cgroup v2 subtree is mandatory for CUDA. Never move the
//! supervisor, change its limits, or enable controllers in a shared parent.
use crate::{GpuPolicy, SandboxConfig};
use std::{
    fs::{self, File},
    io,
    os::fd::AsRawFd,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub struct Cgroup {
    path: PathBuf,
    directory: File,
}

// The named leaf is an explicit administrator opt-in. Never walk up an
// arbitrary service hierarchy looking for a writable ancestor. The real
// hierarchy root can also distribute memory while populated.
fn worker_parent(root: &Path, membership: &str, gpu: GpuPolicy) -> io::Result<Option<PathBuf>> {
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
    let mut base = root.join(rel);
    if !base.join("cgroup.controllers").exists() {
        return Ok(None);
    }
    if gpu != GpuPolicy::Disabled {
        if !rel.is_empty() {
            if !base.ends_with("pu-supervisor") {
                return Ok(None);
            }
            base.pop();
            if !fs::read_to_string(base.join("cgroup.procs"))?.is_empty() {
                return Ok(None);
            }
        }
        if !fs::read_to_string(base.join("cgroup.subtree_control"))?
            .split_whitespace()
            .any(|c| c == "memory")
        {
            return Ok(None);
        }
    }
    Ok(Some(base))
}

impl Cgroup {
    pub fn create(cfg: &SandboxConfig) -> io::Result<Option<Self>> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let membership = fs::read_to_string("/proc/self/cgroup")?;
        let Some(base) = worker_parent(Path::new("/sys/fs/cgroup"), &membership, cfg.gpu_policy)?
        else {
            return Ok(None);
        };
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
        let directory = super::filesystem::pin(&path).inspect_err(|_| {
            let _ = fs::remove_dir(&path);
        })?;
        let group = Self { path, directory };
        if !group.control("memory.max").exists() {
            return Ok(None);
        }
        fs::write(group.control("memory.max"), cfg.max_rss_bytes.to_string())?;
        fs::write(group.control("memory.oom.group"), "1")?;
        if group.control("pids.max").exists() {
            fs::write(group.control("pids.max"), cfg.max_procs.to_string())?;
        }
        Ok(Some(group))
    }

    // A rename cannot redirect membership and memory readback to different groups.
    fn control(&self, name: &str) -> PathBuf {
        PathBuf::from(format!("/proc/self/fd/{}", self.directory.as_raw_fd())).join(name)
    }

    /// A write alone is not evidence of a finite cgroup v2 charge limit.
    /// Read the kernel value back before allowing CUDA address reservations.
    pub fn memory_limit(&self) -> io::Result<u64> {
        let file = File::open(self.control("memory.max"))?;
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
            .open(self.control("cgroup.procs"))
    }

    pub fn oom(&self) -> bool {
        fs::read_to_string(self.control("memory.events")).is_ok_and(|s| {
            s.lines()
                .any(|line| line.strip_prefix("oom_kill ").is_some_and(|n| n != "0"))
        })
    }

    pub fn cleanup(&self) -> io::Result<()> {
        fs::remove_dir(&self.path)
    }
}

impl Drop for Cgroup {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regular_files_cannot_authorize_cuda_address_space() {
        use super::super::{filesystem, launch};
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = SandboxConfig::new(tmp.path().join("missing"), tmp.path().join("scratch"));
        let scratch = filesystem::Scratch::create(&cfg.scratch_dir).unwrap();
        let path = tmp.path().join("worker");
        fs::create_dir(&path).unwrap();
        fs::write(path.join("memory.max"), cfg.max_rss_bytes.to_string()).unwrap();
        let procs = path.join("cgroup.procs");
        fs::write(&procs, "").unwrap();
        let group = Cgroup {
            directory: filesystem::pin(&path).unwrap(),
            path,
        };
        // CPU reaches the missing executable. CUDA must instead fail at the
        // kernel charge check, before opening the executable or any device.
        let cpu = launch::spawn(&cfg, &scratch, Some(&group), launch::Program::Worker);
        assert!(matches!(cpu, Err(e) if e.kind() == io::ErrorKind::NotFound));
        cfg.gpu_policy = GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: crate::MIN_VRAM_BYTES,
        };
        assert_eq!(
            group.memory_limit().unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        let result = launch::spawn(&cfg, &scratch, Some(&group), launch::Program::Worker);
        assert!(matches!(result, Err(e) if e.kind() == io::ErrorKind::PermissionDenied));
        assert_eq!(fs::read(procs).unwrap(), b"");
    }

    #[test]
    fn delegated_workers_are_siblings_only_under_an_empty_memory_domain() {
        let root = tempfile::tempdir().unwrap();
        let domain = root.path().join("donor");
        let leaf = domain.join("pu-supervisor");
        fs::create_dir_all(&leaf).unwrap();
        fs::write(leaf.join("cgroup.controllers"), "memory").unwrap();
        fs::write(leaf.join("memory.max"), "4096").unwrap();
        let membership = "0::/donor/pu-supervisor\n";
        let gpu = GpuPolicy::Nvidia {
            device_index: 1,
            vram_limit_bytes: crate::MIN_VRAM_BYTES,
        };
        let parent = |path| worker_parent(root.path(), path, gpu).unwrap();
        fs::write(domain.join("cgroup.procs"), "").unwrap();
        fs::write(domain.join("cgroup.subtree_control"), "pids cpu").unwrap();
        assert_eq!(parent(membership), None);
        fs::write(domain.join("cgroup.subtree_control"), "pids memory\n").unwrap();
        assert_eq!(parent(membership).as_ref(), Some(&domain));
        assert_eq!(
            worker_parent(root.path(), membership, GpuPolicy::Disabled).unwrap(),
            Some(leaf.clone())
        );
        assert_eq!(parent("0::/donor/../donor/pu-supervisor"), None);
        fs::write(domain.join("cgroup.procs"), "1\n").unwrap();
        assert_eq!(parent(membership), None);
        fs::rename(leaf, domain.join("other")).unwrap();
        assert_eq!(parent("0::/donor/other"), None);
    }
}

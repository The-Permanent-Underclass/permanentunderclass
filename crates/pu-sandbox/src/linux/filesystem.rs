use super::sys;
use crate::SandboxConfig;
use std::{
    ffi::CString,
    fs::{self, File},
    io,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::{
            ffi::OsStrExt,
            fs::{DirBuilderExt, MetadataExt},
        },
    },
    path::{Path, PathBuf},
};

// O_PATH pins the inode through policy construction and exec. openat2 closes
// the component-swap window after canonical path validation.
pub fn pin(path: &Path) -> io::Result<File> {
    let name = CString::new(path.as_os_str().as_bytes())?;
    // struct open_how { flags, mode, resolve }; RESOLVE_NO_SYMLINKS = 4.
    let how = [(libc::O_PATH | libc::O_CLOEXEC) as u64, 0, 4];
    // SAFETY: valid NUL-terminated pathname and three-u64 open_how.
    unsafe {
        let fd = sys(libc::syscall(
            libc::SYS_openat2,
            libc::AT_FDCWD,
            name.as_ptr(),
            &how,
            size_of_val(&how),
        ))?;
        Ok(File::from_raw_fd(fd as i32))
    }
}

pub struct Scratch {
    _parent: File,
    anchored: PathBuf,
    pub root: File,
}

impl Scratch {
    pub fn create(dir: &Path) -> io::Result<Self> {
        let parent = pin(dir.parent().ok_or(io::ErrorKind::InvalidInput)?)?;
        let anchored = PathBuf::from(format!("/proc/self/fd/{}", parent.as_raw_fd()))
            .join(dir.file_name().ok_or(io::ErrorKind::InvalidInput)?);
        fs::DirBuilder::new().mode(0o700).create(&anchored)?;
        let root = match pin(dir) {
            Ok(root) => root,
            Err(e) => {
                let _ = fs::remove_dir(&anchored);
                return Err(e);
            }
        };
        let scratch = Self {
            _parent: parent,
            anchored,
            root,
        };
        scratch.check_identity()?;
        Ok(scratch)
    }

    fn check_identity(&self) -> io::Result<()> {
        let actual = self.anchored.symlink_metadata()?;
        let pinned = self.root.metadata()?;
        if !actual.is_dir()
            || actual.mode() & 0o777 != 0o700
            || (actual.dev(), actual.ino()) != (pinned.dev(), pinned.ino())
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        Ok(())
    }

    pub fn cleanup(&self) -> io::Result<()> {
        self.check_identity()?;
        fs::remove_dir_all(&self.anchored)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = self.cleanup();
    }
}

// linux/landlock.h. Handle *all* filesystem rights through the running ABI,
// including REFER (2), TRUNCATE (3) and IOCTL_DEV (5).
const EXEC: u64 = 1;
const WRITE: u64 = 1 << 1;
const READ: u64 = 1 << 2;
const RO: u64 = READ | (1 << 3);
const REMOVE_FILE: u64 = 1 << 5;
const MAKE_REG: u64 = 1 << 8;
const TRUNCATE: u64 = 1 << 14;

#[repr(C, packed)]
struct Beneath {
    rights: u64,
    parent_fd: i32,
}

pub struct ShardMount {
    pub path: CString,
    pub remount_flags: libc::c_ulong,
}

// Linux statvfs flags. These two differ from their MS_* counterparts and
// are not exposed by libc on all Linux targets.
const ST_RELATIME: libc::c_ulong = 0x1000;
const ST_NOSYMFOLLOW: libc::c_ulong = 0x2000;

fn readonly_flags(flags: libc::c_ulong) -> libc::c_ulong {
    // Less privileged mount namespaces lock the inherited atime policy.
    // Strict atime is represented by the absence of both other modes.
    let mut remount = libc::MS_BIND
        | libc::MS_REMOUNT
        | libc::MS_RDONLY
        | libc::MS_NOSUID
        | libc::MS_NODEV
        | libc::MS_NOEXEC;
    if flags & (libc::ST_NOATIME | ST_RELATIME) == 0 {
        remount |= libc::MS_STRICTATIME;
    }
    for (stat, mount) in [
        (libc::ST_NOATIME, libc::MS_NOATIME),
        (libc::ST_NODIRATIME, libc::MS_NODIRATIME),
        (ST_RELATIME, libc::MS_RELATIME),
        (ST_NOSYMFOLLOW, libc::MS_NOSYMFOLLOW),
        (libc::ST_SYNCHRONOUS, libc::MS_SYNCHRONOUS),
        (libc::ST_MANDLOCK, libc::MS_MANDLOCK),
    ] {
        if flags & stat != 0 {
            remount |= mount;
        }
    }
    remount
}

pub struct Landlock {
    pub rules: File,
    pub abi: i64,
    pub mounts: Vec<ShardMount>,
}

impl Landlock {
    pub fn prepare(config: &SandboxConfig, worker: &File, scratch: &File) -> io::Result<Self> {
        // SAFETY: query the kernel before passing the single fs-access u64
        // prefix of struct landlock_ruleset_attr. No best-effort fallback.
        let (abi, handled, rules) = unsafe {
            let abi = sys(libc::syscall(libc::SYS_landlock_create_ruleset, 0, 0, 1))?;
            let handled: u64 =
                (1 << match abi {
                    1 => 13,
                    2 => 14,
                    3 | 4 => 15,
                    _ => 16,
                }) - 1;
            let fd = sys(libc::syscall(
                libc::SYS_landlock_create_ruleset,
                &handled,
                8,
                0,
            ))?;
            (abi, handled, File::from_raw_fd(fd as i32))
        };
        let allow = |file: &File, rights: u64| -> io::Result<()> {
            let attr = Beneath {
                rights: rights & handled,
                parent_fd: file.as_raw_fd(),
            };
            // SAFETY: PATH_BENEATH copies this packed UAPI struct synchronously.
            unsafe {
                sys(libc::syscall(
                    libc::SYS_landlock_add_rule,
                    rules.as_raw_fd(),
                    1,
                    &attr,
                    0,
                ))?;
            }
            Ok(())
        };
        allow(worker, READ | EXEC)?;
        // ELF PT_INTERP also requires EXECUTE. Do not grant it to every
        // program or shared object beneath the runtime library directories.
        #[cfg(target_arch = "x86_64")]
        let loader = "/lib64/ld-linux-x86-64.so.2";
        #[cfg(target_arch = "aarch64")]
        let loader = "/lib/ld-linux-aarch64.so.1";
        #[cfg(target_arch = "riscv64")]
        let loader = "/lib/ld-linux-riscv64-lp64d.so.1";
        if let Ok(path) = fs::canonicalize(loader) {
            allow(&pin(&path)?, READ | EXEC)?;
        }
        allow(scratch, RO | WRITE | MAKE_REG | REMOVE_FILE | TRUNCATE)?;
        for runtime in [
            "/lib",
            "/lib64",
            "/usr/lib",
            "/usr/lib64",
            "/etc/ld.so.cache",
        ] {
            match fs::canonicalize(runtime) {
                Ok(p) => allow(&pin(&p)?, if p.is_dir() { RO } else { READ })?,
                Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                Err(e) => return Err(e),
            }
        }
        if let Some(rt) = &config.python {
            // PyTorch seeds its CPU generator during import.
            allow(&pin(Path::new("/dev/urandom"))?, READ)?;
            for dir in [&rt.worker_package, &rt.site_packages] {
                if ["/dev", "/proc", "/sys", "/run"]
                    .iter()
                    .any(|p| dir.starts_with(p))
                {
                    return Err(io::ErrorKind::InvalidInput.into());
                }
                allow(&pin(dir)?, RO)?;
            }
        }
        let mut mounts = Vec::new();
        for dir in &config.ro_shard_dirs {
            let file = pin(dir)?;
            if !file.metadata()?.is_dir()
                || ["/dev", "/proc", "/sys", "/run"]
                    .iter()
                    .any(|p| dir.starts_with(p))
            {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            allow(&file, RO)?;
            // SAFETY: query the pinned directory before fork. The kernel
            // initializes stat on success; no path is reopened for the query.
            let mut stat = unsafe { std::mem::zeroed() };
            sys(unsafe { libc::fstatvfs(file.as_raw_fd(), &mut stat) }.into())?;
            mounts.push(ShardMount {
                path: CString::new(dir.as_os_str().as_bytes())?,
                remount_flags: readonly_flags(stat.f_flag),
            });
        }
        Ok(Self { rules, abi, mounts })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remount_preserves_locked_modes_without_copying_stat_bits() {
        let required = libc::MS_BIND
            | libc::MS_REMOUNT
            | libc::MS_RDONLY
            | libc::MS_NOSUID
            | libc::MS_NODEV
            | libc::MS_NOEXEC;
        for (stat, mount) in [
            (0, libc::MS_STRICTATIME),
            (ST_RELATIME, libc::MS_RELATIME),
            (libc::ST_NOATIME, libc::MS_NOATIME),
        ] {
            assert_eq!(readonly_flags(stat), required | mount);
            assert_eq!(
                readonly_flags(stat | libc::ST_NODIRATIME | libc::ST_SYNCHRONOUS | ST_NOSYMFOLLOW),
                required
                    | mount
                    | libc::MS_NODIRATIME
                    | libc::MS_SYNCHRONOUS
                    | libc::MS_NOSYMFOLLOW
            );
        }
    }
}

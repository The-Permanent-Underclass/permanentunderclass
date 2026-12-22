use super::{
    cgroup::Cgroup,
    filesystem::{pin, Landlock, Scratch},
    filter, sys,
};
use crate::{IsolationStatus, SandboxConfig};
use std::{
    ffi::{CStr, CString},
    fs::File,
    io,
    os::{
        fd::{AsRawFd, OwnedFd},
        unix::{ffi::OsStrExt, fs::MetadataExt, net::UnixStream, process::CommandExt},
    },
    process::{Child, Command, Stdio},
    ptr,
    sync::mpsc,
    thread::{self, JoinHandle},
};

pub struct Launch {
    pub child: Child,
    pub broker: JoinHandle<io::Result<()>>,
    layers: mpsc::Receiver<u8>,
    pub ipc: UnixStream,
}

impl Launch {
    pub fn status(&self, cfg: &SandboxConfig, cgroup: bool) -> io::Result<IsolationStatus> {
        let layers = self.layers.recv().map_err(|_| io::ErrorKind::BrokenPipe)?;
        Ok(IsolationStatus {
            seccomp_net_denied: true,
            landlock_fs_enforced: true,
            netns_isolated: layers & 1 != 0,
            readonly_bind_mounts: layers & 2 != 0 && !cfg.ro_shard_dirs.is_empty(),
            rlimits_applied: true,
            cgroup_v2_applied: cgroup,
        })
    }
}

pub fn spawn(cfg: &SandboxConfig, scratch: &Scratch, group: Option<&Cgroup>) -> io::Result<Launch> {
    let membership = group.map(Cgroup::membership).transpose()?;
    let worker = pin(&cfg.worker_bin)?;
    let stat = worker.metadata()?;
    if !stat.is_file() || stat.mode() & 0o111 == 0 || stat.mode() & 0o6000 != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    let policy = Landlock::prepare(cfg, &worker, &scratch.root)?;
    let (ipc, endpoint) = UnixStream::pair()?;
    let (control, report) = UnixStream::pair()?;
    let code = filter::compile(report.as_raw_fd(), worker.as_raw_fd(), policy.abi);
    let parent = std::process::id() as i32;
    let cwd = scratch.root.as_raw_fd();
    let nofile = libc::rlimit {
        rlim_cur: cfg.max_open_fds,
        rlim_max: cfg.max_open_fds,
    };
    let limits = [
        (libc::RLIMIT_CORE, 0),
        (libc::RLIMIT_DATA, cfg.max_rss_bytes),
        (libc::RLIMIT_AS, cfg.max_rss_bytes),
        (libc::RLIMIT_CPU, cfg.max_cpu_secs),
        (libc::RLIMIT_NPROC, cfg.max_procs),
        (libc::RLIMIT_FSIZE, filter::FILE_BYTES),
    ];
    let args = std::iter::once(&cfg.worker_bin)
        .chain(&cfg.ro_shard_dirs)
        .map(|p| CString::new(p.as_os_str().as_bytes()))
        .collect::<Result<Vec<_>, _>>()?;
    let mut argv: Vec<usize> = args.iter().map(|s| s.as_ptr() as usize).collect();
    argv.push(0);
    let uid = unsafe { libc::geteuid() };
    let gid = unsafe { libc::getegid() };
    let uid_map = format!("{uid} {uid} 1\n");
    let gid_map = format!("{gid} {gid} 1\n");
    let mut cmd = Command::new(&cfg.worker_bin);
    cmd.env_clear()
        .stdin(Stdio::from(OwnedFd::from(endpoint)))
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    // SAFETY: after fork use only stack data and async-signal-safe syscalls.
    // All allocations, including argv backing storage, live through spawn.
    // Successful execveat never returns; failures use Command's error pipe.
    unsafe {
        cmd.pre_exec(move || {
            sys(libc::setsid().into())?;
            sys(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0).into())?;
            sys(libc::syscall(
                libc::SYS_close_range,
                3u32,
                u32::MAX,
                libc::CLOSE_RANGE_CLOEXEC,
            ))?;
            if let Some(file) = &membership {
                write_all(file, b"0")?;
            }
            sys(libc::fchdir(cwd).into())?;
            let layers = namespaces(&policy, uid_map.as_bytes(), gid_map.as_bytes())?;
            // Drop every capability gained in a new user namespace, or
            // inherited from a privileged donor. NNP prevents reacquisition.
            let header = [0x20080522u32, 0]; // _LINUX_CAPABILITY_VERSION_3
            let empty = [0u32; 6];
            sys(libc::syscall(libc::SYS_capset, &header, &empty))?;
            sys(libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0).into())?;
            if libc::getppid() != parent {
                return Err(io::Error::from_raw_os_error(libc::ESRCH));
            }
            for (resource, cap) in limits {
                let limit = libc::rlimit {
                    rlim_cur: cap,
                    rlim_max: cap,
                };
                sys(libc::setrlimit(resource, &limit).into())?;
            }
            sys(libc::syscall(
                libc::SYS_landlock_restrict_self,
                policy.rules.as_raw_fd(),
                0,
            ))?;
            filter::install(&code, report.as_raw_fd(), layers)?;
            // Even if the donor's fd table already exceeds the worker cap,
            // the launcher can create its temporary seccomp listener first.
            sys(libc::syscall(
                libc::SYS_prlimit64,
                0,
                libc::RLIMIT_NOFILE,
                &nofile,
                0,
            ))?;
            let env = [
                c"PU_WORKER_FD=0".as_ptr(),
                c"TMPDIR=.".as_ptr(),
                ptr::null(),
            ];
            libc::syscall(
                libc::SYS_execveat,
                worker.as_raw_fd(),
                c"".as_ptr(),
                argv.as_ptr(),
                env.as_ptr(),
                libc::AT_EMPTY_PATH,
            );
            Err(io::Error::last_os_error())
        });
    }
    // The first notification authorizes exactly this launcher's execveat.
    // The broker must be listening before Command waits for the exec pipe.
    let (tx, layers) = mpsc::sync_channel(1);
    let tasks = cfg.max_procs;
    let broker = thread::Builder::new()
        .name("pu-quota".into())
        .spawn(move || filter::broker(control, tx, tasks))?;
    let result = cmd.spawn();
    drop(cmd); // close the parent's report endpoint on pre-exec failure
    match result {
        Ok(child) => Ok(Launch {
            child,
            broker,
            layers,
            ipc,
        }),
        Err(e) => {
            let _ = broker.join();
            Err(e)
        }
    }
}

fn write_all(file: &File, bytes: &[u8]) -> io::Result<()> {
    // SAFETY: write consumes exactly one mapping or cgroup assignment.
    let n = unsafe { libc::write(file.as_raw_fd(), bytes.as_ptr().cast(), bytes.len()) };
    if n != bytes.len() as isize {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

fn map(path: &CStr, bytes: &[u8]) -> io::Result<()> {
    use std::os::fd::FromRawFd;
    // SAFETY: these paths are constant procfs files for the current child.
    let file = unsafe {
        File::from_raw_fd(
            sys(libc::open(path.as_ptr(), libc::O_WRONLY | libc::O_CLOEXEC).into())? as i32,
        )
    };
    write_all(&file, bytes)
}

fn namespaces(policy: &Landlock, uid: &[u8], gid: &[u8]) -> io::Result<u8> {
    use libc::{CLONE_NEWNET, CLONE_NEWNS, CLONE_NEWUSER};
    // SAFETY: single-threaded fork child. Only mount after successfully
    // creating a *private* mount namespace, never in the daemon's namespace.
    unsafe {
        for flags in [
            CLONE_NEWNET | CLONE_NEWNS,
            CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWUSER,
            CLONE_NEWNET,
            CLONE_NEWNET | CLONE_NEWUSER,
        ] {
            if libc::unshare(flags) != 0 {
                continue;
            }
            if flags & CLONE_NEWUSER != 0 {
                map(c"/proc/self/setgroups", b"deny")?;
                map(c"/proc/self/uid_map", uid)?;
                map(c"/proc/self/gid_map", gid)?;
            }
            if flags & CLONE_NEWNS == 0 {
                return Ok(1);
            }
            sys(libc::mount(
                ptr::null(),
                c"/".as_ptr(),
                ptr::null(),
                libc::MS_REC | libc::MS_PRIVATE,
                ptr::null(),
            )
            .into())?;
            for path in &policy.mounts {
                sys(libc::mount(
                    path.as_ptr(),
                    path.as_ptr(),
                    ptr::null(),
                    libc::MS_BIND,
                    ptr::null(),
                )
                .into())?;
                let ro = libc::MS_BIND
                    | libc::MS_REMOUNT
                    | libc::MS_RDONLY
                    | libc::MS_NOSUID
                    | libc::MS_NODEV
                    | libc::MS_NOEXEC;
                sys(libc::mount(ptr::null(), path.as_ptr(), ptr::null(), ro, ptr::null()).into())?;
            }
            return Ok(3);
        }
    }
    Ok(0)
}

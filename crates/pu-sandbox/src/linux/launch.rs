use super::{
    cgroup::Cgroup,
    filesystem::{pin, Landlock, Scratch, ShardMount},
    filter, sys,
};
use crate::{GpuPolicy, IsolationStatus, SandboxConfig, SandboxError};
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

const NETNS: u8 = 1;
const READONLY_BINDS: u8 = 2;

pub struct Launch {
    pub child: Child,
    pub broker: JoinHandle<io::Result<()>>,
    layers: mpsc::Receiver<u8>,
    pub ipc: UnixStream,
}

impl Launch {
    pub fn status(&self, cgroup: bool) -> io::Result<IsolationStatus> {
        let layers = self.layers.recv().map_err(|_| io::ErrorKind::BrokenPipe)?;
        Ok(IsolationStatus {
            seccomp_net_denied: true,
            landlock_fs_enforced: true,
            netns_isolated: layers & NETNS != 0,
            readonly_bind_mounts: layers & READONLY_BINDS != 0,
            rlimits_applied: true,
            cgroup_v2_applied: cgroup,
        })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Program {
    Worker,
    CudaProbe,
}

impl Program {
    fn script(self) -> &'static str {
        match self {
            Self::Worker => "worker.py",
            Self::CudaProbe => "probe.py",
        }
    }

    // A visible GPU alone is not a usable runtime. Reject incomplete local
    // packages before creating a scratch directory, cgroup or child process.
    pub(super) fn check_cuda_runtime(self, cfg: &SandboxConfig) -> Result<(), SandboxError> {
        if cfg.gpu_policy == GpuPolicy::Disabled {
            return Ok(());
        }
        let runtime = cfg.python.as_ref().ok_or(SandboxError::InvalidPolicy)?;
        let entry = runtime.worker_package.join(self.script());
        if !pin(&entry)
            .and_then(|file| file.metadata())
            .is_ok_and(|m| m.is_file())
        {
            return Err(SandboxError::GpuUnavailable);
        }
        Ok(())
    }
}

fn address_space(cfg: &SandboxConfig, memory_max: Option<u64>) -> io::Result<u64> {
    match cfg.gpu_policy {
        GpuPolicy::Disabled => Ok(cfg.max_rss_bytes),
        // CUDA reserves large unbacked ranges. Neither RLIMIT_DATA nor RSS
        // sampling can replace a kernel charge limit for file-backed mappings.
        GpuPolicy::Nvidia { .. } if matches!(memory_max, Some(n) if n > 0 && n <= cfg.max_rss_bytes) => {
            Ok(64 << 40)
        }
        _ => Err(io::ErrorKind::PermissionDenied.into()),
    }
}

pub(super) fn spawn(
    cfg: &SandboxConfig,
    scratch: &Scratch,
    group: Option<&Cgroup>,
    program: Program,
) -> io::Result<Launch> {
    spawn_with_rules(cfg, scratch, group, program, Landlock::prepare)
}

fn spawn_with_rules(
    cfg: &SandboxConfig,
    scratch: &Scratch,
    group: Option<&Cgroup>,
    program: Program,
    prepare: impl FnOnce(&SandboxConfig, &File, &File) -> io::Result<Landlock>,
) -> io::Result<Launch> {
    let membership = group.map(Cgroup::membership).transpose()?;
    let memory_max = match cfg.gpu_policy {
        GpuPolicy::Disabled => None,
        GpuPolicy::Nvidia { .. } => group.map(Cgroup::memory_limit).transpose()?,
    };
    // pre_exec must write the membership fd successfully before setrlimit.
    let address_space = address_space(cfg, memory_max)?;
    let worker = pin(&cfg.worker_bin)?;
    let stat = worker.metadata()?;
    if !stat.is_file() || stat.mode() & 0o111 == 0 || stat.mode() & 0o6000 != 0 {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    let policy = prepare(cfg, &worker, &scratch.root)?;
    let (ipc, endpoint) = UnixStream::pair()?;
    let (control, report) = UnixStream::pair()?;
    let code = filter::build_seccomp_policy(
        report.as_raw_fd(),
        worker.as_raw_fd(),
        policy.abi,
        cfg.python.is_some(),
        cfg.gpu_policy,
    );
    let parent = std::process::id() as i32;
    let cwd = scratch.root.as_raw_fd();
    let nofile = libc::rlimit {
        rlim_cur: cfg.max_open_fds,
        rlim_max: cfg.max_open_fds,
    };
    let limits = [
        (libc::RLIMIT_CORE, 0),
        (libc::RLIMIT_DATA, cfg.max_rss_bytes),
        (libc::RLIMIT_AS, address_space),
        (libc::RLIMIT_CPU, cfg.max_cpu_secs),
        (libc::RLIMIT_NPROC, cfg.max_procs),
        (libc::RLIMIT_FSIZE, filter::FILE_BYTES),
    ];
    let mut args = vec![CString::new(cfg.worker_bin.as_os_str().as_bytes())?];
    if let Some(rt) = &cfg.python {
        // Ignore environment, user site, .pth hooks and cwd; never write pyc.
        args.push(c"-IBS".to_owned());
        args.push(CString::new(
            rt.worker_package
                .join(program.script())
                .as_os_str()
                .as_bytes(),
        )?);
        args.push(CString::new(rt.site_packages.as_os_str().as_bytes())?);
    }
    for path in &cfg.ro_shard_dirs {
        args.push(CString::new(path.as_os_str().as_bytes())?);
    }
    let mut environment = vec![c"PU_WORKER_FD=0".to_owned(), c"TMPDIR=.".to_owned()];
    if let GpuPolicy::Nvidia { .. } = cfg.gpu_policy {
        let uuid = cfg
            .expected_gpu_uuid
            .as_deref()
            .ok_or(io::ErrorKind::PermissionDenied)?;
        environment.extend([
            CString::new(format!("CUDA_VISIBLE_DEVICES={uuid}"))?,
            c"CUBLAS_WORKSPACE_CONFIG=:4096:8".to_owned(),
            c"CUBLASLT_WORKSPACE_SIZE=4096".to_owned(),
            c"PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True".to_owned(),
            c"CUDA_CACHE_DISABLE=1".to_owned(),
        ]);
    }
    if cfg.python.is_some() {
        args.extend([
            c"--dtype".to_owned(),
            CString::new(cfg.dtype.name())?,
            c"--device".to_owned(),
        ]);
        match cfg.gpu_policy {
            GpuPolicy::Disabled => args.push(c"cpu".to_owned()),
            // CUDA_VISIBLE_DEVICES renumbers the pinned GPU to ordinal 0.
            GpuPolicy::Nvidia {
                vram_limit_bytes, ..
            } => args.extend([
                c"cuda:0".to_owned(),
                c"--vram-limit-bytes".to_owned(),
                CString::new(vram_limit_bytes.to_string())?,
            ]),
        }
    }
    let mut env: Vec<usize> = environment.iter().map(|s| s.as_ptr() as usize).collect();
    env.push(0);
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
            // Keep double-forked descendants in the leader's procfs tree
            // for aggregate RSS accounting. This survives exec, not fork.
            sys(libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0).into())?;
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
                return Ok(NETNS);
            }
            return Ok(mount_layers(&policy.mounts, |source, target, flags| {
                libc::mount(
                    source.map_or(ptr::null(), CStr::as_ptr),
                    target.as_ptr(),
                    ptr::null(),
                    flags,
                    ptr::null(),
                ) == 0
            }));
        }
    }
    Ok(0)
}

// A container can permit unshare but deny mount. Never bind on a shared
// tree or claim a partial set of remounts. Landlock remains mandatory.
fn mount_layers(
    shards: &[ShardMount],
    mut mount: impl FnMut(Option<&CStr>, &CStr, libc::c_ulong) -> bool,
) -> u8 {
    if shards.is_empty() || !mount(None, c"/", libc::MS_REC | libc::MS_PRIVATE) {
        return NETNS;
    }
    for shard in shards {
        let path = shard.path.as_c_str();
        if !mount(Some(path), path, libc::MS_BIND) || !mount(None, path, shard.remount_flags) {
            return NETNS;
        }
    }
    NETNS | READONLY_BINDS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_address_space_requires_a_verified_charge_limit() {
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg =
            SandboxConfig::new(std::env::current_exe().unwrap(), tmp.path().join("scratch"));
        assert_eq!(address_space(&cfg, None).unwrap(), cfg.max_rss_bytes);
        cfg.gpu_policy = GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: crate::MIN_VRAM_BYTES,
        };
        for cap in [None, Some(0), Some(cfg.max_rss_bytes + 1), Some(u64::MAX)] {
            assert!(address_space(&cfg, cap).is_err());
        }
        assert_eq!(
            address_space(&cfg, Some(cfg.max_rss_bytes)).unwrap(),
            64 << 40
        );
        let scratch = Scratch::create(&cfg.scratch_dir).unwrap();
        assert!(
            matches!(spawn(&cfg, &scratch, None, Program::Worker), Err(e) if e.kind() == io::ErrorKind::PermissionDenied)
        );
    }

    // Requires a real writable delegation, but not an NVIDIA card. Exercise
    // the GPU pre-exec path with a harmless character node and a blocking
    // native child. A regular directory cannot pass the fstatfs check.
    #[cfg(feature = "delegated-cgroup-tests")]
    #[test]
    fn delegated_gpu_launch_and_cleanup() {
        use std::{fs, io::Write, path::Path};
        let tmp = tempfile::tempdir().unwrap();
        let mut cfg = SandboxConfig::new(
            Path::new("/usr/bin/cat").canonicalize().unwrap(),
            tmp.path().join("scratch"),
        );
        cfg.gpu_policy = GpuPolicy::Nvidia {
            device_index: 7,
            vram_limit_bytes: crate::MIN_VRAM_BYTES,
        };
        cfg.expected_gpu_uuid = Some("GPU-01020304-0506-0708-090a-0b0c0d0e0f10".into());
        let scratch = Scratch::create(&cfg.scratch_dir).unwrap();
        let own = fs::read_to_string("/proc/self/cgroup").unwrap();
        let parent = own
            .lines()
            .find_map(|l| l.strip_prefix("0::/"))
            .unwrap()
            .strip_suffix("pu-supervisor")
            .expect("run in the pu-supervisor leaf of a delegated cgroup v2 memory domain");
        let group = Cgroup::create(&cfg).unwrap().expect("memory delegation");
        let mut launched = spawn_with_rules(
            &cfg,
            &scratch,
            Some(&group),
            Program::Worker,
            |cfg, worker, root| {
                Landlock::with_pins(cfg, worker, root, vec![pin(Path::new("/dev/zero"))?])
            },
        )
        .unwrap();
        assert!(launched.status(true).unwrap().cgroup_v2_applied);
        let pid = launched.child.id();
        let membership = fs::read_to_string(format!("/proc/{pid}/cgroup")).unwrap();
        let rel = membership
            .lines()
            .find_map(|l| l.strip_prefix("0::/"))
            .unwrap();
        assert!(rel.starts_with(&format!("{parent}pu-{}-", std::process::id())));
        let path = Path::new("/sys/fs/cgroup").join(rel);
        assert_eq!(
            fs::read_to_string(path.join("cgroup.procs"))
                .unwrap()
                .trim(),
            pid.to_string()
        );
        assert_eq!(group.memory_limit().unwrap(), cfg.max_rss_bytes);
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        // SAFETY: query the owned child into a writable limit structure.
        assert_eq!(
            unsafe { libc::prlimit(pid as i32, libc::RLIMIT_AS, ptr::null(), &mut limit) },
            0
        );
        assert_eq!((limit.rlim_cur, limit.rlim_max), (64 << 40, 64 << 40));
        launched.ipc.write_all(b"ok").unwrap();
        launched.ipc.shutdown(std::net::Shutdown::Write).unwrap();
        assert!(launched.child.wait().unwrap().success());
        launched.broker.join().unwrap().unwrap();
        group.cleanup().unwrap();
        assert!(!path.exists());
        assert_eq!(fs::read_to_string("/proc/self/cgroup").unwrap(), own);
    }

    #[test]
    fn optional_mount_failure_keeps_netns_and_stops_at_first_denial() {
        let shards = [c"/a", c"/b"].map(|path| ShardMount {
            path: path.to_owned(),
            remount_flags: libc::MS_BIND | libc::MS_REMOUNT | libc::MS_RDONLY,
        });
        for denied in 1..=5 {
            let mut calls = 0;
            let layers = mount_layers(&shards, |_, _, _| {
                calls += 1;
                calls != denied
            });
            assert_eq!(calls, denied);
            assert_eq!(layers, NETNS);
        }
        assert_eq!(
            mount_layers(&shards, |_, _, _| true),
            NETNS | READONLY_BINDS
        );
        assert_eq!(mount_layers(&[], |_, _, _| unreachable!()), NETNS);
    }
}

//! Permanent red-team regressions for Issue #26 (GPU policy, seccomp, Landlock grants).
//! Attacks: spoofed /dev nodes, symlink/FIFO/regular nodes, invalid indices/caps,
//! ABI downgrade, GPU ioctl allowlist confusion, network/prlimit/exec escape.

use pu_sandbox::*;
use std::{
    fs,
    io,
    os::unix::{ffi::OsStrExt, fs::FileTypeExt},
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};

const GPU: GpuPolicy = GpuPolicy::Nvidia {
    device_index: 63,
    vram_limit_bytes: MIN_VRAM_BYTES,
};

const ALLOW: u32 = 0x7fff_0000;
const EPERM: u32 = 0x0005_0001;
const ENOSYS: u32 = 0x0005_0026;
const USER_NOTIF: u32 = 0x7fc0_0000;

#[path = "support/gpu.rs"]
mod gpu;

#[derive(Default)]
struct Emu {
    a: u32,
}

impl Emu {
    fn run(&mut self, code: &[libc::sock_filter], nr: i64, args: [u64; 6]) -> u32 {
        let mut data = [0u8; 64];
        data[..4].copy_from_slice(&(nr as u32).to_le_bytes());
        let arch = gpu::audit_arch(std::env::consts::ARCH);
        data[4..8].copy_from_slice(&arch.to_le_bytes());
        for (i, arg) in args.iter().enumerate() {
            data[16 + i * 8..24 + i * 8].copy_from_slice(&arg.to_le_bytes());
        }
        let mut pc = 0usize;
        loop {
            let ins = code[pc];
            let code_bits = ins.code as u32;
            match code_bits {
                0x20 => {
                    let off = ins.k as usize;
                    self.a = u32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    pc += 1;
                }
                0x15 | 0x25 | 0x35 | 0x45 => {
                    let jump = match code_bits {
                        0x15 => self.a == ins.k,
                        0x25 => self.a > ins.k,
                        0x35 => self.a >= ins.k,
                        0x45 => self.a & ins.k != 0,
                        _ => unreachable!(),
                    };
                    pc += 1 + if jump { ins.jt as usize } else { ins.jf as usize };
                }
                0x54 => {
                    self.a &= ins.k;
                    pc += 1;
                }
                0x06 => return ins.k,
                other => panic!("unexpected bpf opcode {other:#x}"),
            }
        }
    }
}

fn decide(code: &[libc::sock_filter], nr: i64, args: [u64; 6]) -> u32 {
    Emu::default().run(code, nr, args)
}

fn code_vec(code: &[libc::sock_filter]) -> Vec<(u16, u8, u8, u32)> {
    code.iter().map(|s| (s.code, s.jt, s.jf, s.k)).collect()
}

fn ioctl_cmd(dir: u32, ty: u8, nr: u8, size: u32) -> u64 {
    ((dir as u64) << 30 | (size as u64) << 16 | (ty as u64) << 8 | nr as u64) as u64
}

#[test]
fn rt_gpu_seccomp_matrix_and_abi_downgrade() {
    let cpu = build_seccomp_policy(100, 101, 5, true, GpuPolicy::Disabled);
    let gpu = build_seccomp_policy(100, 101, 5, true, GPU);
    for abi in 1..5 {
        assert_eq!(
            code_vec(&build_seccomp_policy(100, 101, abi, true, GPU)),
            code_vec(&build_seccomp_policy(100, 101, abi, true, GpuPolicy::Disabled)),
            "ABI {abi} must not admit GPU ioctls/eventfd"
        );
    }
    for bad in [
        GpuPolicy::Nvidia {
            device_index: 64,
            vram_limit_bytes: MIN_VRAM_BYTES,
        },
        GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: MIN_VRAM_BYTES - 1,
        },
    ] {
        assert_eq!(
            code_vec(&build_seccomp_policy(100, 101, 5, true, bad)),
            code_vec(&build_seccomp_policy(100, 101, 5, true, GpuPolicy::Disabled))
        );
    }

    // Network families/syscalls stay unconditionally EPERM under GPU policy.
    for nr in [
        libc::SYS_socket,
        libc::SYS_connect,
        libc::SYS_bind,
        libc::SYS_sendto,
        libc::SYS_execve,
        libc::SYS_ptrace,
        libc::SYS_mount,
        libc::SYS_bpf,
        libc::SYS_userfaultfd,
        libc::SYS_setns,
        libc::SYS_unshare,
    ] {
        assert_eq!(decide(&gpu, nr, [0; 6]), EPERM, "syscall {nr} admitted");
        assert_eq!(decide(&cpu, nr, [0; 6]), EPERM);
    }
    for domain in [
        libc::AF_INET,
        libc::AF_INET6,
        libc::AF_NETLINK,
        libc::AF_PACKET,
        libc::AF_UNIX,
    ] {
        assert_eq!(
            decide(&gpu, libc::SYS_socket, [domain as u64, 0, 0, 0, 0, 0]),
            EPERM
        );
    }
    // execveat only notifies for the pinned executable fd; other fds EPERM.
    assert_eq!(
        decide(&gpu, libc::SYS_execveat, [101, 0, 0, 0, 0, 0]),
        USER_NOTIF
    );
    assert_eq!(decide(&gpu, libc::SYS_execveat, [3, 0, 0, 0, 0, 0]), EPERM);
    // sendmsg only for the one status fd.
    assert_eq!(
        decide(&gpu, libc::SYS_sendmsg, [100, 0, 0, 0, 0, 0]),
        ALLOW
    );
    assert_eq!(decide(&gpu, libc::SYS_sendmsg, [3, 0, 0, 0, 0, 0]), EPERM);

    // GPU adds only eventfd/epoll/ioctl; Disabled denies them.
    for nr in [
        libc::SYS_eventfd2,
        libc::SYS_epoll_create1,
        libc::SYS_epoll_ctl,
        libc::SYS_epoll_pwait,
    ] {
        assert_eq!(decide(&gpu, nr, [0; 6]), ALLOW, "gpu missing {nr}");
        assert_eq!(decide(&cpu, nr, [0; 6]), EPERM, "cpu leaked {nr}");
    }

    // ioctl: inherited fds 0..2 denied, FIOCLEX only, cmd 0 denied,
    // raw UVM 1..255, RM alloc 0x30000001/2, _IOWR('F',*,*) only.
    let fioclex = libc::FIOCLEX as u64;
    let fionclex = libc::FIONCLEX as u64;
    let tiocsti = libc::TIOCSTI as u64;
    for fd in [0u64, 1, 2] {
        for cmd in [0u64, 1, 255, 0x30000001, 0x30000002, ioctl_cmd(3, b'F', 7, 40)] {
            assert_eq!(decide(&gpu, libc::SYS_ioctl, [fd, cmd, 0, 0, 0, 0]), EPERM);
        }
        // FIOCLEX is benign close-on-exec even on inherited descriptors.
        assert_eq!(decide(&gpu, libc::SYS_ioctl, [fd, fioclex, 0, 0, 0, 0]), ALLOW);
    }
    assert_eq!(
        decide(&gpu, libc::SYS_ioctl, [3, fioclex, 0, 0, 0, 0]),
        ALLOW
    );
    assert_eq!(
        decide(&gpu, libc::SYS_ioctl, [3, fionclex, 0, 0, 0, 0]),
        EPERM
    );
    assert_eq!(
        decide(&gpu, libc::SYS_ioctl, [3, tiocsti, 0, 0, 0, 0]),
        EPERM
    );
    for cmd in [1u64, 127, 255, 0x30000001, 0x30000002, ioctl_cmd(3, b'F', 0, 48)] {
        assert_eq!(
            decide(&gpu, libc::SYS_ioctl, [3, cmd, 0, 0, 0, 0]),
            ALLOW,
            "cmd {cmd:#x} should be allowed only on device fd>=3"
        );
    }
    assert_eq!(decide(&gpu, libc::SYS_ioctl, [3, 0, 0, 0, 0, 0]), EPERM);
    for cmd in [
        ioctl_cmd(1, b'F', 0x10, 8), // _IOW('F') — RM is _IOWR only
        ioctl_cmd(2, b'F', 0x10, 8), // _IOR('F')
        ioctl_cmd(3, b'T', 0x12, 8), // ioctl header magic
        ioctl_cmd(3, b'F', 0x10, 8) ^ 0x0040_0000, // still valid? dir bits/type same -> allowed only if mask same
    ] {
        let got = decide(&gpu, libc::SYS_ioctl, [3, cmd, 0, 0, 0, 0]);
        if cmd == ioctl_cmd(3, b'F', 0x10, 8) ^ 0x0040_0000 {
            // 0x00400000 is only the size field, deliberately ignored.
            assert_eq!(got, ALLOW);
        } else {
            assert_eq!(got, EPERM, "cmd {cmd:#x}");
        }
    }
    // CPU python only allows FIOCLEX.
    assert_eq!(
        decide(&cpu, libc::SYS_ioctl, [3, fioclex, 0, 0, 0, 0]),
        ALLOW
    );
    assert_eq!(decide(&cpu, libc::SYS_ioctl, [3, 1, 0, 0, 0, 0]), EPERM);
    assert_eq!(decide(&cpu, libc::SYS_ioctl, [3, 0x30000001, 0, 0, 0, 0]), EPERM);

    // prctl catalog and prlimit64: arbitrary resource set denied, NOFILE set allowed.
    for getter in [libc::PR_GET_PDEATHSIG, libc::PR_GET_NO_NEW_PRIVS, libc::PR_GET_SECCOMP] {
        assert_eq!(decide(&gpu, libc::SYS_prctl, [getter as u64, 0, 0, 0, 0, 0]), ALLOW);
    }
    for setter in [libc::PR_SET_NAME, libc::PR_SET_DUMPABLE, libc::PR_SET_NO_NEW_PRIVS] {
        assert_eq!(decide(&gpu, libc::SYS_prctl, [setter as u64, 0, 0, 0, 0, 0]), EPERM);
    }
    let nofile = libc::RLIMIT_NOFILE as u64;
    let as_limit = libc::RLIMIT_AS as u64;
    assert_eq!(
        decide(&gpu, libc::SYS_prlimit64, [0, as_limit, 0x1000, 0, 0, 0]),
        EPERM
    );
    assert_eq!(
        decide(&gpu, libc::SYS_prlimit64, [0, as_limit, 0, 0, 0, 0]),
        ALLOW
    );
    assert_eq!(
        decide(&gpu, libc::SYS_prlimit64, [0, nofile, 0x1000, 0, 0, 0]),
        ALLOW
    );
    assert_eq!(
        decide(&gpu, libc::SYS_prlimit64, [1, nofile, 0x1000, 0, 0, 0]),
        EPERM
    );
    // clone3 always ENOSYS; W+X mmap denied, W-only allowed.
    assert_eq!(decide(&gpu, libc::SYS_clone3, [0; 6]), ENOSYS);
    assert_eq!(
        decide(
            &gpu,
            libc::SYS_mmap,
            [0, 4096, (libc::PROT_WRITE | libc::PROT_EXEC) as u64, 0, 0, 0]
        ),
        EPERM
    );
    assert_eq!(
        decide(&gpu, libc::SYS_mmap, [0, 4096, libc::PROT_WRITE as u64, 0, 0, 0]),
        ALLOW
    );
}

fn gpu_policy_paths() -> (PathBuf, PathBuf) {
    let exe = std::env::current_exe().unwrap().canonicalize().unwrap();
    let dir = tempfile::tempdir().unwrap().keep();
    (exe, dir)
}

#[test]
fn rt_gpu_device_node_spoof_matrix() {
    let required = [Path::new("/dev/nvidiactl"), Path::new("/dev/nvidia63")];
    let optional = [
        Path::new("/dev/nvidia-uvm"),
        Path::new("/dev/nvidia-uvm-tools"),
        Path::new("/dev/nvidia-modeset"),
    ];
    for present in [&[][..], &optional[..]] {
        let mut nodes = required.to_vec();
        nodes.extend_from_slice(present);
        let inspect = gpu::character_nodes(&nodes);
        for path in optional {
            if present.contains(&path) {
                assert!(inspect(path).unwrap().is_char_device());
            } else {
                assert_eq!(inspect(path).unwrap_err().kind(), io::ErrorKind::NotFound);
            }
        }
        assert_eq!(validate_gpu_policy_and_paths(GPU, inspect).unwrap(), nodes);
    }

    // Disabled never inspects a path.
    let touched = AtomicBool::new(false);
    let out = validate_gpu_policy_and_paths(GpuPolicy::Disabled, |_| {
        touched.store(true, Ordering::SeqCst);
        Err(io::ErrorKind::NotFound.into())
    })
    .unwrap();
    assert!(out.is_empty() && !touched.load(Ordering::SeqCst));

    // Invalid policy fails before touching filesystem.
    let touched = AtomicBool::new(false);
    for policy in [
        GpuPolicy::Nvidia {
            device_index: 64,
            vram_limit_bytes: MIN_VRAM_BYTES,
        },
        GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: 0,
        },
        GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: MIN_VRAM_BYTES - 1,
        },
    ] {
        assert_eq!(
            validate_gpu_policy_and_paths(policy, |_| {
                touched.store(true, Ordering::SeqCst);
                Ok(fs::symlink_metadata("/dev/null").unwrap().file_type())
            }),
            Err(SandboxError::InvalidPolicy)
        );
    }
    assert!(!touched.load(Ordering::SeqCst));

    let dir = tempfile::tempdir().unwrap();
    let regular = dir.path().join("regular");
    let fifo = dir.path().join("fifo");
    let dirlink = dir.path().join("link");
    let dirp = dir.path().join("dir");
    fs::write(&regular, b"not a device").unwrap();
    fs::create_dir(&dirp).unwrap();
    std::os::unix::fs::symlink("/dev/null", &dirlink).unwrap();
    let c = std::ffi::CString::new(fifo.as_os_str().as_bytes()).unwrap();
    assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
    let types: Vec<(&Path, fs::FileType)> = vec![
        (&regular, regular.symlink_metadata().unwrap().file_type()),
        (&fifo, fifo.symlink_metadata().unwrap().file_type()),
        (&dirlink, dirlink.symlink_metadata().unwrap().file_type()),
        (&dirp, dirp.symlink_metadata().unwrap().file_type()),
    ];
    for (path, kind) in &types {
        assert!(!kind.is_char_device());
        for victim in required {
            let got = validate_gpu_policy_and_paths(GPU, |p| {
                if p == victim {
                    Ok(*kind)
                } else if p == required[0] || p == required[1] {
                    Ok(fs::symlink_metadata("/dev/null").unwrap().file_type())
                } else {
                    Err(io::ErrorKind::NotFound.into())
                }
            });
            assert_eq!(got, Err(SandboxError::GpuUnavailable), "{victim:?} := {path:?}");
        }
    }
    // Missing required node is GpuUnavailable; missing optional is tolerated.
    for victim in required {
        let got = validate_gpu_policy_and_paths(GPU, |p| {
            if p == victim {
                Err(io::ErrorKind::NotFound.into())
            } else if required.contains(&p) {
                Ok(fs::symlink_metadata("/dev/null").unwrap().file_type())
            } else {
                Err(io::ErrorKind::NotFound.into())
            }
        });
        assert_eq!(got, Err(SandboxError::GpuUnavailable));
    }
    // Optional existing non-char is rejected; only present char nodes returned.
    for missing_optional_all in [true, false] {
        let got = validate_gpu_policy_and_paths(GPU, |p| {
            if required.contains(&p) || !missing_optional_all && p == optional[0] {
                Ok(fs::symlink_metadata("/dev/null").unwrap().file_type())
            } else if optional.contains(&p) {
                Err(io::ErrorKind::NotFound.into())
            } else {
                unreachable!("unexpected path {p:?}")
            }
        })
        .unwrap();
        let want: Vec<_> = if missing_optional_all {
            required.to_vec()
        } else {
            vec![required[0], required[1], optional[0]]
        };
        assert_eq!(got, want);
    }
    // Sibling card / other device never selected even when all char.
    let path = validate_gpu_policy_and_paths(GPU, |_| {
        Ok(fs::symlink_metadata("/dev/null").unwrap().file_type())
    })
    .unwrap();
    assert!(path.iter().all(|p| p != Path::new("/dev/nvidia0") && p != Path::new("/dev/nvidia62")));
    assert!(path.iter().any(|p| p == Path::new("/dev/nvidia63")));
    assert!(path.iter().all(|p| {
        !p.to_str().unwrap().contains("nvidia-caps") && p != Path::new("/dev")
    }));
}

#[test]
fn rt_gpu_unavailable_and_native_reject_before_scratch() {
    let (exe, dir) = gpu_policy_paths();
    let root = PathBuf::from(&dir);
    // If the test host really has /dev/nvidia63 (unlikely), pick another missing path is impossible
    // without root; skip only that node-dependent assertion.
    let leaf = root.join("scratch");
    let mut cfg = SandboxConfig::new(exe.clone(), leaf.clone());
    cfg.gpu_policy = GPU;
    assert_eq!(gpu_uuid(GpuPolicy::Disabled).unwrap(), None);
    assert_eq!(
        gpu_uuid(GpuPolicy::Nvidia {
            device_index: 64,
            vram_limit_bytes: MIN_VRAM_BYTES,
        }),
        Err(SandboxError::InvalidPolicy)
    );
    assert!(matches!(
        gpu_uuid(GPU),
        Err(SandboxError::GpuUnavailable) | Ok(Some(_))
    ));
    let sup = Supervisor::default();
    if !Path::new("/dev/nvidia63").exists() || !Path::new("/dev/nvidiactl").exists() {
        assert_eq!(sup.spawn(cfg.clone()).err(), Some(SandboxError::GpuUnavailable));
        assert!(!leaf.exists());
        assert_eq!(sup.active_reservations(), 0);
        assert!(sup.logger.events().is_empty());
    }
    // Invalid device/cap is InvalidPolicy before any path probe.
    for bad in [
        GpuPolicy::Nvidia {
            device_index: 64,
            vram_limit_bytes: MIN_VRAM_BYTES,
        },
        GpuPolicy::Nvidia {
            device_index: 0,
            vram_limit_bytes: MIN_VRAM_BYTES - 1,
        },
    ] {
        let mut cfg = SandboxConfig::new(exe.clone(), leaf.clone());
        cfg.gpu_policy = bad;
        assert_eq!(sup.spawn(cfg).err(), Some(SandboxError::InvalidPolicy));
        assert!(!leaf.exists());
        assert!(sup.logger.events().is_empty());
    }
    // CUDA probe has the same pre-spawn rejection and no shard dirs.
    let mut probe = cfg.clone();
    let pkg = root.join("pkg");
    let site = root.join("site");
    fs::create_dir(&pkg).unwrap();
    fs::create_dir(&site).unwrap();
    probe.python = Some(PythonRuntime {
        worker_package: pkg,
        site_packages: site,
    });
    probe.scratch_dir = root.join("probe_scratch");
    assert_eq!(
        sup.spawn_cuda_probe(probe).err(),
        Some(SandboxError::GpuUnavailable)
    );
    assert!(!root.join("probe_scratch").exists());
    assert!(sup.logger.events().is_empty());
    let _ = fs::remove_dir_all(root);
}

#[test]
fn rt_gpu_seccomp_live_syscalls() {
    if std::env::var_os("PU_RT26_SECCOMP_CHILD").is_some() {
        live_child();
        return;
    }
    let exe = std::env::current_exe().unwrap();
    let status = Command::new(exe)
        .args(["--exact", "rt_gpu_seccomp_live_syscalls", "--nocapture"])
        .env_clear()
        .env("PU_RT26_SECCOMP_CHILD", "1")
        .status()
        .unwrap();
    assert!(status.success(), "GPU seccomp child failed");
}

fn errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn expect_eperm(ret: libc::c_long, what: &str) {
    assert_eq!(ret, -1, "{what} unexpectedly succeeded");
    assert_eq!(errno(), libc::EPERM, "{what} wrong errno");
}

#[allow(clippy::missing_transmute_annotations)]
fn live_child() {
    let code = build_seccomp_policy(100, 101, 5, true, GPU);
    let prog = libc::sock_fprog {
        len: code.len() as u16,
        filter: code.as_ptr().cast_mut(),
    };
    unsafe {
        assert_eq!(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
        assert_eq!(
            libc::syscall(libc::SYS_seccomp, libc::SECCOMP_SET_MODE_FILTER, 0, &prog),
            0
        );
        for family in [libc::AF_INET, libc::AF_INET6, libc::AF_NETLINK, libc::AF_PACKET, libc::AF_UNIX] {
            expect_eperm(libc::syscall(libc::SYS_socket, family, libc::SOCK_DGRAM, 0), "socket");
        }
        let path = std::ffi::CString::new("/bin/true").unwrap();
        expect_eperm(libc::syscall(libc::SYS_execve, path.as_ptr(), 0, 0), "execve");
        expect_eperm(
            libc::syscall(libc::SYS_connect, -1, 0, 0, 0, 0, 0),
            "connect",
        );
        expect_eperm(
            libc::syscall(libc::SYS_sendto, -1, 0, 0, 0, 0, 0),
            "sendto",
        );
        for nr in [
            libc::SYS_ptrace,
            libc::SYS_mount,
            libc::SYS_bpf,
            libc::SYS_userfaultfd,
            libc::SYS_setns,
            libc::SYS_unshare,
        ] {
            expect_eperm(libc::syscall(nr, -1, 0, 0, 0, 0, 0), "denied syscall");
        }
        // W+X mmap denied, W-only succeeds.
        let prot_rw = libc::PROT_WRITE;
        let rw = libc::mmap(
            std::ptr::null_mut(),
            4096,
            prot_rw,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_ne!(rw, libc::MAP_FAILED);
        let wx = libc::mmap(
            std::ptr::null_mut(),
            4096,
            libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_eq!(wx, libc::MAP_FAILED);
        assert_eq!(errno(), libc::EPERM);
        libc::munmap(rw, 4096);

        // eventfd + epoll allowed by GPU policy; ioctl allowlist exercised.
        let efd = libc::syscall(libc::SYS_eventfd2, 0, libc::EFD_CLOEXEC) as i32;
        assert!(efd >= 3, "eventfd2 failed errno {}", errno());
        // fd 0..2 ioctl denied before kernel.
        expect_eperm(libc::syscall(libc::SYS_ioctl, 0, 1, 0), "ioctl fd0");
        let ep = libc::syscall(libc::SYS_epoll_create1, libc::EPOLL_CLOEXEC) as i32;
        assert!(ep >= 3, "epoll_create1 failed errno {}", errno());
        // ioctl cmd 0 denied, FIONCLEX/TIOCSTI denied, UVM/RM commands pass filter.
        for cmd in [0, libc::FIONCLEX, libc::TIOCSTI, 0x40044600] {
            expect_eperm(
                libc::syscall(libc::SYS_ioctl, efd, cmd as libc::c_ulong, 0),
                "ioctl deny",
            );
        }
        for cmd in [1u64, 0x30000001, 0x30000002, 0xc0004600, 0xc00046ff] {
            let ret = libc::syscall(libc::SYS_ioctl, efd, cmd as libc::c_ulong, 0) as libc::c_long;
            assert!(
                !(ret == -1 && errno() == libc::EPERM),
                "ioctl {cmd:#x} was filter-denied"
            );
        }
        // FIOCLEX / F_GETFD allowed; F_SETFD and dup denied.
        assert_eq!(
            libc::syscall(libc::SYS_ioctl, efd, libc::FIOCLEX, 0),
            0
        );
        assert!(libc::fcntl(efd, libc::F_GETFD) >= 0);
        expect_eperm(
            libc::syscall(libc::SYS_fcntl, efd, libc::F_SETFD, 0),
            "fcntl F_SETFD",
        );
        expect_eperm(libc::syscall(libc::SYS_dup, efd), "dup");
        // prctl getters allowed, setters denied.
        let _ = libc::syscall(libc::SYS_prctl, libc::PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0);
        expect_eperm(
            libc::syscall(libc::SYS_prctl, libc::PR_SET_NAME, b"x\0".as_ptr(), 0, 0, 0),
            "prctl set",
        );
        // prlimit64: setting NOFILE allowed, setting AS denied, query allowed.
        let mut old = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(
            libc::syscall(
                libc::SYS_prlimit64,
                0,
                libc::RLIMIT_AS,
                std::ptr::null::<libc::rlimit>(),
                &mut old
            ),
            0
        );
        let nofile = old;
        let same = libc::rlimit {
            rlim_cur: nofile.rlim_cur.min(1024),
            rlim_max: nofile.rlim_cur.min(1024),
        };
        // Query NOFILE then set it to the queried hard cap (allowed).
        let mut cur = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(
            libc::syscall(libc::SYS_prlimit64, 0, libc::RLIMIT_NOFILE, 0, &mut cur),
            0
        );
        let set_no = libc::rlimit {
            rlim_cur: cur.rlim_cur,
            rlim_max: cur.rlim_max,
        };
        assert_eq!(
            libc::syscall(libc::SYS_prlimit64, 0, libc::RLIMIT_NOFILE, &set_no, 0),
            0
        );
        let bad = libc::rlimit {
            rlim_cur: cur.rlim_cur,
            rlim_max: cur.rlim_max,
        };
        expect_eperm(
            libc::syscall(libc::SYS_prlimit64, 0, libc::RLIMIT_AS, &bad, 0),
            "prlimit set AS",
        );
        let _ = same;
        // clone3 is ENOSYS so glibc falls back to screened clone.
        let ret = libc::syscall(libc::SYS_clone3, 0, 0);
        assert_eq!(ret, -1);
        assert_eq!(errno(), libc::ENOSYS);
        // sched_yield/futex available.
        assert_eq!(libc::syscall(libc::SYS_sched_yield), 0);
        let futex = libc::syscall(libc::SYS_futex, &mut old as *mut _ as usize, libc::FUTEX_WAKE, 1, 0, 0, 0);
        assert!(!(futex == -1 && errno() == libc::EPERM));
    }
}

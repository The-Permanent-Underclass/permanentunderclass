use super::filesystem::{pin, Landlock, Scratch};
use crate::*;
use std::{
    fs, io,
    os::{fd::AsRawFd, unix::fs::symlink},
    path::Path,
    process::Command,
};

const GPU: GpuPolicy = GpuPolicy::Nvidia {
    device_index: 7,
    vram_limit_bytes: MIN_VRAM_BYTES,
};

#[test]
fn disabled_never_inspects_devices_and_invalid_limits_fail_first() {
    let config = SandboxConfig::new("worker".into(), "scratch".into());
    assert_eq!(config.gpu_policy, GpuPolicy::Disabled);
    assert!(
        validate_gpu_policy_and_paths(config.gpu_policy, |_| unreachable!())
            .unwrap()
            .is_empty()
    );
    for (device_index, vram_limit_bytes) in [(64, MIN_VRAM_BYTES), (0, MIN_VRAM_BYTES - 1)] {
        let policy = GpuPolicy::Nvidia {
            device_index,
            vram_limit_bytes,
        };
        assert_eq!(
            validate_gpu_policy_and_paths(policy, |_| unreachable!()),
            Err(SandboxError::InvalidPolicy)
        );
    }
}

#[test]
fn only_the_selected_character_nodes_are_eligible() {
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("file");
    let link = dir.path().join("link");
    fs::write(&file, []).unwrap();
    symlink("/dev/null", &link).unwrap();
    let ctl = Path::new("/dev/nvidiactl");
    let gpu = Path::new("/dev/nvidia7");
    let character = || fs::symlink_metadata("/dev/null").map(|m| m.file_type());
    for required in [ctl, gpu] {
        for bad in [&file, &link, &dir.path().join("missing")] {
            let result = validate_gpu_policy_and_paths(GPU, |p| {
                if p == required {
                    bad.symlink_metadata().map(|m| m.file_type())
                } else {
                    character()
                }
            });
            assert_eq!(result, Err(SandboxError::GpuUnavailable));
        }
    }
    let paths = validate_gpu_policy_and_paths(GPU, |p| {
        if [ctl, gpu].contains(&p) {
            character()
        } else {
            Err(io::ErrorKind::NotFound.into())
        }
    })
    .unwrap();
    assert_eq!(paths, [ctl, gpu]);
    let paths = validate_gpu_policy_and_paths(GPU, |_| character()).unwrap();
    assert_eq!(
        paths,
        [
            ctl,
            gpu,
            Path::new("/dev/nvidia-uvm"),
            Path::new("/dev/nvidia-uvm-tools"),
            Path::new("/dev/nvidia-modeset")
        ]
    );
}

#[test]
fn unavailable_card_never_starts_a_worker() {
    if Path::new("/dev/nvidia7").exists() {
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let mut cfg = SandboxConfig::new(std::env::current_exe().unwrap(), tmp.path().join("scratch"));
    cfg.gpu_policy = GPU;
    let supervisor = Supervisor::default();
    assert!(matches!(
        supervisor.spawn(cfg),
        Err(SandboxError::GpuUnavailable)
    ));
    assert_eq!(supervisor.active_reservations(), 0);
    assert!(supervisor.logger.events().is_empty());
}

#[test]
fn native_gpu_worker_rejected_before_launch_even_with_valid_devices() {
    let tmp = tempfile::tempdir().unwrap();
    let scratch = tmp.path().join("scratch");
    let mut cfg = SandboxConfig::new(std::env::current_exe().unwrap(), scratch.clone());
    assert!(cfg.python.is_none());
    cfg.validate().unwrap(); // Native CPU workers remain eligible.
    cfg.gpu_policy = GPU;

    let devices = |policy| {
        assert_eq!(policy, GPU);
        validate_gpu_policy_and_paths(policy, |_| {
            fs::symlink_metadata("/dev/null").map(|m| m.file_type())
        })?;
        Ok(())
    };
    let mut managed = cfg.clone();
    managed.python = Some(PythonRuntime {
        worker_package: tempfile::tempdir_in(tmp.path()).unwrap().keep(),
        site_packages: tempfile::tempdir_in(tmp.path()).unwrap().keep(),
    });
    managed.validate_with_devices(devices).unwrap();

    let supervisor = Supervisor::default();
    let result = supervisor.start(cfg, super::launch::Program::Worker, devices);
    assert!(matches!(result, Err(SandboxError::InvalidPolicy)));
    assert!(supervisor.logger.events().is_empty()); // No PID was registered.
    assert_eq!(supervisor.active_reservations(), 0);
    assert!(!scratch.try_exists().unwrap());
}

#[test]
fn cuda_entrypoints_require_regular_files_even_with_a_present_card() {
    use super::launch::Program;

    let root = tempfile::tempdir().unwrap();
    let mut cfg = SandboxConfig::new(
        std::env::current_exe().unwrap(),
        root.path().join("scratch"),
    );
    cfg.gpu_policy = GPU;
    cfg.python = Some(PythonRuntime {
        worker_package: tempfile::tempdir_in(root.path()).unwrap().keep(),
        site_packages: tempfile::tempdir_in(root.path()).unwrap().keep(),
    });
    let package = &cfg.python.as_ref().unwrap().worker_package;
    for (program, name) in [
        (Program::CudaProbe, "probe.py"),
        (Program::Worker, "worker.py"),
    ] {
        let entry = package.join(name);
        let supervisor = Supervisor::default();
        let reject = || {
            assert_eq!(
                program.check_cuda_runtime(&cfg),
                Err(SandboxError::GpuUnavailable)
            );
            let result = supervisor.start(cfg.clone(), program, |_| Ok(()));
            assert!(matches!(result, Err(SandboxError::GpuUnavailable)));
            assert!(!cfg.scratch_dir.exists());
            assert_eq!(supervisor.active_reservations(), 0);
            assert!(supervisor.logger.events().is_empty());
        };
        reject();
        symlink(&cfg.worker_bin, &entry).unwrap();
        reject();
        fs::remove_file(&entry).unwrap();
        fs::create_dir(&entry).unwrap();
        reject();
        fs::remove_dir(&entry).unwrap();
        fs::write(&entry, []).unwrap();
        program.check_cuda_runtime(&cfg).unwrap();
    }
}

#[test]
fn pre_ioctl_landlock_abis_never_enable_gpu_syscalls() {
    let instructions = |abi, policy| {
        build_seccomp_policy(100, 101, abi, true, policy)
            .into_iter()
            .map(|s| (s.code, s.jt, s.jf, s.k))
            .collect::<Vec<_>>()
    };
    for abi in 1..5 {
        assert_eq!(
            instructions(abi, GPU),
            instructions(abi, GpuPolicy::Disabled)
        );
    }
    assert_ne!(instructions(5, GPU), instructions(5, GpuPolicy::Disabled));
}

// Run in a separate test process. No synthetic devices or validation bypass
// exist in the production launcher. Exercise the GPU Landlock grants and
// seccomp together with a harmless character inode standing in for the card.
#[test]
fn gpu_filter_probe() {
    let exe = std::env::current_exe().unwrap();
    let Some(root) = std::env::var_os("PU_PROBE_DIR") else {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("outside"), b"safe").unwrap();
        let status = Command::new(exe)
            .args(["--exact", "platform::gpu_tests::gpu_filter_probe"])
            .env_clear()
            .env("PU_PROBE_DIR", dir.path())
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(fs::read(dir.path().join("outside")).unwrap(), b"safe");
        assert!(dir.path().join("scratch").is_dir());
        return;
    };
    let root = PathBuf::from(root);
    let mut cfg = SandboxConfig::new(exe, root.join("scratch"));
    cfg.gpu_policy = GPU;
    let scratch = Scratch::create(&cfg.scratch_dir).unwrap();
    let worker = pin(&cfg.worker_bin).unwrap();
    let rules = Landlock::with_pins(
        &cfg,
        &worker,
        &scratch.root,
        vec![pin(Path::new("/dev/zero")).unwrap()],
    );
    // SAFETY: LANDLOCK_CREATE_RULESET_VERSION takes no user buffer.
    let abi = unsafe { libc::syscall(libc::SYS_landlock_create_ruleset, 0, 0, 1) };
    assert!(abi >= 1);
    let landlock = if abi < 5 {
        assert!(matches!(rules, Err(e) if e.kind() == io::ErrorKind::Unsupported));
        // Exercise the syscall filter even here, with a CPU-only ruleset
        // that denies *all* devices. Never grant unmediated GPU access.
        cfg.gpu_policy = GpuPolicy::Disabled;
        Landlock::prepare(&cfg, &worker, &scratch.root).unwrap()
    } else {
        rules.unwrap()
    };
    let code = build_seccomp_policy(100, 101, abi.max(5), true, GPU);
    let program = libc::sock_fprog {
        len: code.len() as u16,
        filter: code.as_ptr().cast_mut(),
    };
    // SAFETY: the filter is alive during installation, no listener is needed
    // for these probes. The outside file already exists (no O_CREAT ticket).
    unsafe {
        assert_eq!(libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0), 0);
        assert_eq!(
            libc::syscall(
                libc::SYS_landlock_restrict_self,
                landlock.rules.as_raw_fd(),
                0
            ),
            0
        );
        assert_eq!(
            libc::syscall(
                libc::SYS_seccomp,
                libc::SECCOMP_SET_MODE_FILTER,
                0,
                &program
            ),
            0
        );
        for domain in [
            libc::AF_INET,
            libc::AF_INET6,
            libc::AF_NETLINK,
            libc::AF_PACKET,
        ] {
            assert_eq!(libc::socket(domain, libc::SOCK_DGRAM, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        }
        for nr in [
            libc::SYS_connect,
            libc::SYS_sendto,
            libc::SYS_execve,
            libc::SYS_ptrace,
            libc::SYS_mount,
            libc::SYS_bpf,
            libc::SYS_userfaultfd,
            libc::SYS_setns,
        ] {
            assert_eq!(libc::syscall(nr, -1, 0, 0, 0, 0, 0), -1);
            assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        }
        assert_eq!(libc::ioctl(0, libc::FIONCLEX), -1);
        assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
        let fd = libc::eventfd(0, libc::EFD_CLOEXEC);
        assert!(fd >= 0);
        libc::close(fd);
    }
    use std::net::ToSocketAddrs;
    assert!("probe.invalid:53".to_socket_addrs().is_err());
    assert!(fs::File::options()
        .write(true)
        .open(root.join("outside"))
        .is_err());
    let zero = fs::File::options().read(true).write(true).open("/dev/zero");
    assert_eq!(zero.is_ok(), abi >= 5);
    assert!(fs::File::open("/dev/null").is_err());
    // The parent owns cleanup; this process cannot remove directories.
    std::mem::forget(scratch);
}

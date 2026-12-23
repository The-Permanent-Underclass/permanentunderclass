//! Exercise the GPU fixtures without consulting the host NVIDIA inventory.
#[path = "support/gpu.rs"]
mod gpu;

use pu_sandbox::{
    build_seccomp_policy, validate_gpu_policy_and_paths, GpuPolicy, SandboxError, MIN_VRAM_BYTES,
};
use std::{io, path::Path};

const GPU: GpuPolicy = GpuPolicy::Nvidia {
    device_index: 0,
    vram_limit_bytes: MIN_VRAM_BYTES,
};

#[test]
fn audit_ids_match_linux_and_the_native_filter_guard() {
    for (target, id) in [
        ("x86_64", 0xc000_003e),
        ("aarch64", 0xc000_00b7),
        ("riscv64", 0xc000_00f3),
    ] {
        assert_eq!(gpu::audit_arch(target), id);
    }

    for policy in [GpuPolicy::Disabled, GPU] {
        let code = build_seccomp_policy(100, 101, 5, true, policy);
        // Load seccomp_data.arch, skip KILL_PROCESS only for the native ABI.
        let [load, compare, kill, ..] = code.as_slice() else {
            panic!("missing seccomp architecture guard");
        };
        assert_eq!((load.code, load.k), (0x20, 4));
        assert_eq!((compare.code, compare.jt, compare.jf), (0x15, 1, 0));
        assert_eq!(compare.k, gpu::audit_arch(std::env::consts::ARCH));
        assert_eq!((kill.code, kill.k), (0x06, libc::SECCOMP_RET_KILL_PROCESS));
    }
}

#[test]
fn only_not_found_can_omit_an_optional_device() {
    let required = [Path::new("/dev/nvidiactl"), Path::new("/dev/nvidia0")];
    let optional = [
        Path::new("/dev/nvidia-uvm"),
        Path::new("/dev/nvidia-uvm-tools"),
        Path::new("/dev/nvidia-modeset"),
    ];
    let regular = tempfile::tempfile()
        .unwrap()
        .metadata()
        .unwrap()
        .file_type();
    for mask in 0..(1 << optional.len()) {
        let mut present = required.to_vec();
        for (bit, path) in optional.iter().enumerate() {
            if mask & (1 << bit) != 0 {
                present.push(path);
            }
        }
        let inspect = gpu::character_nodes(&present);
        let selected = validate_gpu_policy_and_paths(GPU, &inspect).unwrap();
        assert_eq!(selected, present, "optional mask {mask:03b}");
        for victim in optional {
            for fault in [Ok(regular), Err(io::ErrorKind::PermissionDenied)] {
                let result = validate_gpu_policy_and_paths(GPU, |path| {
                    if path == victim {
                        fault.map_err(io::Error::from)
                    } else {
                        inspect(path)
                    }
                });
                assert_eq!(result, Err(SandboxError::GpuUnavailable), "{victim:?}");
            }
        }
    }
}

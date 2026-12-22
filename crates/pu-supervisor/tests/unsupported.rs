//! A platform without the sandbox must refuse even a fully populated launch command.
#![cfg(not(all(
    target_os = "linux",
    target_endian = "little",
    target_pointer_width = "64",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
)))]

use std::process::Command;

#[test]
fn refuses_before_processing_launch_arguments() {
    let bin = env!("CARGO_BIN_EXE_pu-supervisor");
    for args in [
        &[][..],
        &[
            "manifest.json",
            "config.json",
            "2",
            "python",
            "worker",
            "site-packages",
        ],
    ] {
        let output = Command::new(bin).args(args).output().unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty()); // no readiness message or partial frame
        assert_eq!(
            output.stderr,
            b"ERR_UNSUPPORTED_PLATFORM: no worker sandbox for this target\n"
        );
    }
}

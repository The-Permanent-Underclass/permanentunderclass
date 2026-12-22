//! One local two-stage assignment. Never launch without a sandbox backend.
#![forbid(unsafe_code)]

// Match pu-sandbox::platform and the target dependencies in Cargo.toml.
#[cfg_attr(
    not(all(
        target_os = "linux",
        target_endian = "little",
        target_pointer_width = "64",
        any(
            target_arch = "x86_64",
            target_arch = "aarch64",
            target_arch = "riscv64"
        )
    )),
    path = "unsupported.rs"
)]
mod launcher;

fn main() -> std::process::ExitCode {
    launcher::start()
}

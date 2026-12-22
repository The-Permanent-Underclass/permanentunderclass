use std::{fs, io, path::Path};

/// Linux audit.h encodes the ELF machine plus the 64-bit and little-endian flags.
/// Derive the emulator input independently of the filter under test.
pub fn audit_arch(target: &str) -> u32 {
    let machine = match target {
        "x86_64" => libc::EM_X86_64,
        "aarch64" => libc::EM_AARCH64,
        "riscv64" => libc::EM_RISCV,
        _ => panic!("unsupported sandbox architecture: {target}"),
    };
    0xc000_0000 | u32::from(machine)
}

/// Only the file type comes from a real character node. The caller supplies
/// the entire NVIDIA inventory, including which optional nodes are absent.
pub fn character_nodes<'a>(
    present: &'a [&Path],
) -> impl Fn(&Path) -> io::Result<fs::FileType> + 'a {
    let character = fs::symlink_metadata("/dev/null").unwrap().file_type();
    move |path| {
        if present.contains(&path) {
            Ok(character)
        } else {
            Err(io::ErrorKind::NotFound.into())
        }
    }
}

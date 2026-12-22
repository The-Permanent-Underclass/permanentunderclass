//! S2: metadata and tensors fit individually, but not together with their
//! conversion tables. Exercise the actual allocator in a fresh process.
#![cfg(target_os = "linux")]

use std::fs::{self, File};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::Command;

use pu_shards::{parse_safetensors_header, ShardError};
use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
use tempfile::tempdir;

const TENSORS: usize = 90_305;
const MIB: usize = 1024 * 1024;

fn fixture(root: &Path, metadata_count: usize) {
    fs::write(root.join("config.json"), br#"{"model_type":"llama","num_hidden_layers":61,"hidden_size":16,"vocab_size":32,"num_attention_heads":4,"torch_dtype":"float16"}"#).unwrap();
    let tensors = (0..TENSORS).map(|i| {
        let name = format!("model.layers.{}.w{i:06}.weight", i % 61);
        let tensor = TensorView::new(Dtype::F16, vec![1], &[0, 0x3c]).unwrap();
        (name, tensor)
    });
    let metadata = (0..metadata_count)
        .map(|i| (i.to_string(), "x".repeat(MIB)))
        .collect();
    serialize_to_file(tensors, Some(metadata), &root.join("model.safetensors")).unwrap();
}

fn run_limited(mut cmd: Command, mib: usize, expected: i32) -> String {
    let bytes = (mib * MIB) as libc::rlim_t;
    // SAFETY: only setrlimit and errno access run between fork and exec.
    unsafe {
        cmd.pre_exec(move || {
            for (resource, limit) in [(libc::RLIMIT_CORE, 0), (libc::RLIMIT_AS, bytes)] {
                let bounds = libc::rlimit {
                    rlim_cur: limit,
                    rlim_max: limit,
                };
                if libc::setrlimit(resource, &bounds) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let out = cmd.output().unwrap();
    assert_eq!(out.status.code(), Some(expected), "{mib} MiB: {out:?}");
    String::from_utf8(out.stderr).unwrap()
}

#[test]
fn combined_source_storage_rejects_before_publication() {
    let temp = tempdir().unwrap();
    let root = temp.path();
    fixture(root, 32);
    let store = root.join("store");
    let split = || {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_pu-shards"));
        cmd.args(["split", "--input"])
            .arg(root)
            .arg("--output")
            .arg(&store)
            .args(["--ranges", "0-20,20-40,40-61"]);
        cmd
    };
    let error = run_limited(split(), 64, 1);
    assert!(
        error.contains("memory budget: memory allocation of"),
        "{error}"
    );
    assert!(!store.exists());
    assert_eq!(fs::read_dir(root).unwrap().count(), 2);
    run_limited(split(), 256, 0);
    let mut verify = Command::new(env!("CARGO_BIN_EXE_pu-shards"));
    verify
        .args(["verify", "--manifest"])
        .arg(store.join("manifest.json"));
    run_limited(verify, 64, 0);
}

#[test]
fn public_header_conversion_is_bounded() {
    const CHILD: &str = "PU_SHARDS_HEADER_FIXTURE";
    if let Some(path) = std::env::var_os(CHILD) {
        let path = Path::new(&path);
        match parse_safetensors_header(&mut File::open(path).unwrap(), path) {
            Ok(header) => {
                assert_eq!(header.tensors.len(), TENSORS);
                assert_eq!(header.metadata.len(), 24);
                assert!(header.metadata.values().all(|value| value.len() == MIB));
            }
            Err(ShardError::MemoryLimitExceeded { .. }) => std::process::exit(1),
            Err(err) => panic!("unexpected decoder error: {err}"),
        }
        return;
    }
    let temp = tempdir().unwrap();
    fixture(temp.path(), 24);
    for (limit, expected) in [(64, 1), (128, 0)] {
        let mut cmd = Command::new(std::env::current_exe().unwrap());
        cmd.args([
            "--exact",
            "public_header_conversion_is_bounded",
            "--test-threads=1",
        ])
        .env(CHILD, temp.path().join("model.safetensors"));
        run_limited(cmd, limit, expected);
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 2);
    }
}

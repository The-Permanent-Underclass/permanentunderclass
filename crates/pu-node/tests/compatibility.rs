#![forbid(unsafe_code)]
//! Exercise the real build script against an extended launcher, even in a
//! checkout where pu-supervisor still has only plan.rs and session.rs.
use std::{fs, os::unix::fs::symlink, path::Path, process::Command};

#[test]
fn launcher_keeps_unadapted_children_and_drops_removed_modules() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let node = root.join("crates/pu-node");
    let out = root.join("out");
    let launcher = root.join("crates/pu-supervisor/src/launcher");
    let source = Path::new(env!("CARGO_MANIFEST_DIR"));
    fs::create_dir_all(&node).unwrap();
    fs::create_dir_all(launcher.join("execution")).unwrap();
    fs::create_dir(&out).unwrap();
    symlink(source.join("../pu-client"), root.join("crates/pu-client")).unwrap();
    let worker = root.join("python/pu_worker");
    fs::create_dir_all(&worker).unwrap();
    fs::write(worker.join("execution.py"), "# optional worker import\n").unwrap();
    for file in ["mod.rs", "plan.rs", "session.rs"] {
        fs::copy(
            source.join("../pu-supervisor/src/launcher").join(file),
            launcher.join(file),
        )
        .unwrap();
    }
    let base = fs::read_to_string(launcher.join("mod.rs")).unwrap();
    if !base.contains("mod execution;") {
        fs::write(launcher.join("mod.rs"), format!("{base}\nmod execution;\n")).unwrap();
    }
    fs::write(launcher.join("execution.rs"), "mod profile;\n").unwrap();
    fs::write(launcher.join("execution/profile.rs"), "// nested\n").unwrap();
    let script = root.join("build-script");
    assert!(Command::new("rustc")
        .args(["--edition=2021", "build.rs", "-o"])
        .arg(&script)
        .current_dir(source)
        .status()
        .unwrap()
        .success());
    let generate = || {
        let result = Command::new(&script)
            .current_dir(&node)
            .env("OUT_DIR", &out)
            .output()
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        String::from_utf8(result.stdout)
            .unwrap()
            .lines()
            .any(|line| line == "cargo:rustc-cfg=worker_execution")
    };
    assert!(generate());
    let generated = out.join("launcher");
    for child in ["execution.rs", "execution/profile.rs"] {
        assert!(
            generated.join(child).exists(),
            "missing launcher child {child}"
        );
        assert_eq!(
            fs::read(generated.join(child)).unwrap(),
            fs::read(launcher.join(child)).unwrap()
        );
        fs::remove_file(launcher.join(child)).unwrap();
    }
    fs::remove_file(worker.join("execution.py")).unwrap();
    assert!(!generate());
    assert!(!generated.join("execution.rs").exists());
    assert!(!generated.join("execution/profile.rs").exists());
}

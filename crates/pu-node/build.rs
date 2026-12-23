#![forbid(unsafe_code)]
//! The supervisor ships only a binary. The client exports only a stochastic,
//! exact-only coordinator. Share their private modules rather than forking the
//! IPC, admission, dispute or journal implementations. Append child modules in
//! OUT_DIR; never modify a workspace source file.
use std::{env, fs, path::Path};

fn extend(source: &Path, out: &Path, children: &[(&str, &str)]) {
    let mut text = fs::read_to_string(source).unwrap();
    for (child, adapter) in children {
        text.push_str(&format!(
            "\npub(crate) mod {child} {{ include!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/src/{adapter}.rs\")); }}\n"
        ));
    }
    fs::write(out, text).unwrap();
}

// Preserve rustc's relative lookup for unmodified children (including nested
// modules). Never follow symlinks or stage non-Rust files with the launcher.
fn copy_modules(source: &Path, dest: &Path) {
    fs::create_dir(dest).unwrap();
    for entry in fs::read_dir(source).unwrap() {
        let entry = entry.unwrap();
        let kind = entry.file_type().unwrap();
        let path = entry.path();
        let target = dest.join(entry.file_name());
        if kind.is_dir() {
            copy_modules(&path, &target);
        } else if kind.is_file() && path.extension().is_some_and(|s| s == "rs") {
            fs::copy(path, target).unwrap();
        }
    }
}

// The client fixture's 5 s SOCKS handshake timeout otherwise leaks into
// io::copy, closing an authenticated tunnel while another sandbox is loading.
// Keep all handshake checks and deadlines. Only the test target includes this
// adapter; use pu-net's 120 s frame budget once the relay starts.
fn test_proxy(out: &Path) {
    let path = "../pu-client/tests/support/proxy.rs";
    println!("cargo:rerun-if-changed={path}");
    let source = fs::read_to_string(path).unwrap();
    let (handshake, relay) = source
        .split_once("let (back, client) =")
        .expect("SOCKS relay boundary");
    fs::write(out.join("test_proxy.rs"), format!(
        "#[allow(dead_code)] mod proxy {{\n{handshake}s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();\nlet (back, client) ={relay}\n}}"
    )).unwrap();
}

fn main() {
    let out = std::path::PathBuf::from(env::var_os("OUT_DIR").unwrap());
    test_proxy(&out);
    let launcher = Path::new("../pu-supervisor/src/launcher");
    let client = Path::new("../pu-client/src");
    let worker = Path::new("../../python/pu_worker");
    for path in [launcher, client, worker] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rustc-check-cfg=cfg(worker_execution)");
    if worker.join("execution.py").try_exists().unwrap() {
        println!("cargo:rustc-cfg=worker_execution");
    }
    // Cargo reuses OUT_DIR across checkouts. A removed module must not be
    // satisfied by an earlier build's source.
    let staged = out.join("launcher");
    if staged.try_exists().unwrap() {
        fs::remove_dir_all(&staged).unwrap();
    }
    copy_modules(launcher, &staged);
    for (file, child, adapter) in [
        ("mod.rs", "node", "worker"),
        ("plan.rs", "span", "snapshot"),
        ("session.rs", "cuts", "cuts"),
    ] {
        extend(
            &launcher.join(file),
            &staged.join(file),
            &[(child, adapter)],
        );
    }
    // Preserve rustc's child-module resolution for the canonical test suites.
    for dir in ["journal", "route"] {
        fs::create_dir_all(out.join(dir)).unwrap();
    }
    for (src, dst) in [
        ("journal.rs", "journal/mod.rs"),
        ("journal/tests.rs", "journal/tests.rs"),
    ] {
        fs::copy(client.join(src), out.join(dst)).unwrap();
    }
    let dispute = "route/dispute.rs";
    extend(
        &client.join(dispute),
        &out.join(dispute),
        &[("node", "challenge")],
    );
    // Bind the private route's pu_net imports to the cursor-aware adapter.
    // Both its ordinary links and its internal witness use the same dialer.
    extend(
        &client.join("route.rs"),
        &out.join("route/mod.rs"),
        &[("audit", "audit"), ("pu_net", "cursor")],
    );
    fs::write(
        out.join("bindings.rs"),
        r#"
        #[allow(dead_code)] #[path="launcher/mod.rs"] mod pu_supervisor;
        #[path="journal/mod.rs"] mod journal;
        #[allow(dead_code)] #[path="route/mod.rs"] mod route;
    "#,
    )
    .unwrap();
}

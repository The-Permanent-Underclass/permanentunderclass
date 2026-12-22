#![forbid(unsafe_code)]
//! The supervisor ships only a binary. The client exports only a stochastic,
//! exact-only coordinator. Share their private modules rather than forking the
//! IPC, admission, dispute or journal implementations. Append child modules in
//! OUT_DIR; never modify a workspace source file or rewrite upstream code.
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

fn main() {
    let out = std::path::PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let launcher = Path::new("../pu-supervisor/src/launcher");
    let client = Path::new("../pu-client/src");
    for path in [launcher, client] {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    for (file, child, adapter) in [
        ("mod.rs", "node", "worker"),
        ("plan.rs", "span", "snapshot"),
        ("session.rs", "cuts", "cuts"),
    ] {
        extend(&launcher.join(file), &out.join(file), &[(child, adapter)]);
    }
    // Preserve rustc's child-module resolution for the canonical test suites.
    for dir in ["journal", "route"] {
        fs::create_dir_all(out.join(dir)).unwrap();
    }
    for (src, dst) in [
        ("model.rs", "admission.rs"),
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
        #[allow(dead_code)] #[path="mod.rs"] mod pu_supervisor;
        #[allow(dead_code)] #[path="admission.rs"] mod admission;
        #[path="journal/mod.rs"] mod journal;
        #[allow(dead_code)] #[path="route/mod.rs"] mod route;
    "#,
    )
    .unwrap();
}

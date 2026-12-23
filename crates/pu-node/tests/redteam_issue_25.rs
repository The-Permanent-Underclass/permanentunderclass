#![forbid(unsafe_code)]
#![allow(dead_code)]
//! Independent regressions for Issue #25: policy parity and local CLI bounds.

// Include the real policy with only the small node-side dependencies stubbed.
type Fallible<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn random<const N: usize>() -> Fallible<[u8; N]> {
    Ok([7; N])
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Exact,
    Spot,
}
mod model {
    use pu_proto::{Cut, DType, TensorCut};
    pub struct Manifest {
        pub num_routed_experts: u32,
    }
    pub struct Model {
        pub width: u32,
        pub manifest: Manifest,
    }
    impl Model {
        pub fn top_k(&self, _id: u32) -> u32 {
            u32::from(self.manifest.num_routed_experts > 0)
        }
    }
    pub fn row(bytes: &[u8], position: u32, width: u32) -> Cut {
        activation(
            TensorCut {
                dtype: DType::FP32,
                shape: vec![1, 1, width],
                data: bytes.to_vec(),
            },
            position,
        )
    }
    pub fn activation(hidden_states: TensorCut, position: u32) -> Cut {
        Cut {
            hidden_states,
            position_ids: TensorCut {
                dtype: DType::Int32,
                shape: vec![1, 1],
                data: position.to_le_bytes().to_vec(),
            },
            kv_anchor: [0; 32],
            moe_expert_ids: None,
            moe_router_weights: None,
            logits_out: None,
            draft_mask: None,
        }
    }
}
mod worker {
    use pu_proto::SessionMeta;
    pub fn anchor(previous: [u8; 32], meta: SessionMeta) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(&previous)
            .update(&meta.stage_id.to_le_bytes())
            .update(&meta.seq_pos.to_le_bytes());
        *h.finalize().as_bytes()
    }
}
mod tests {
    use pu_proto::{DType, SessionMeta};
    use pu_verify::{ArithmeticClass, VendorId, WeightQuant};
    pub fn meta() -> SessionMeta {
        SessionMeta {
            session_nonce: [3; 16],
            attempt_id: 99,
            generation: 1,
            stage_id: 0,
            seq_pos: 0,
            deadline_ms: u64::MAX,
        }
    }
    pub fn class() -> ArithmeticClass {
        ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: DType::FP32,
            weight_quant: WeightQuant::Mxfp8,
            kernel_abi_version: 1,
            deterministic_flags: 1,
        }
    }
}
mod route {
    #[derive(Debug)]
    pub enum Fault {
        Local(&'static str),
        Peer([u8; 32]),
    }
    impl From<super::verify::CheckError> for Fault {
        fn from(error: super::verify::CheckError) -> Self {
            match error {
                super::verify::CheckError::InvalidEvidence(peer) => Self::Peer(peer),
                super::verify::CheckError::Local => Self::Local("local"),
            }
        }
    }
}
#[path = "support/redteam_verify/mod.rs"]
mod verify;

mod policy_parity {
    use crate::{
        model::{activation, row},
        route::Fault,
        tests::{class, meta},
        verify::{evidence, CheckError, Policy},
        Mode,
    };
    use pu_proto::Cut;
    use pu_verify::SpotCheckPolicy;

    fn draw(selected: bool) -> Policy {
        let p = if selected { 1.0 } else { f64::from_bits(1) };
        let policy = Policy::new(Mode::Spot, p, 1).unwrap();
        assert_eq!(
            SpotCheckPolicy::new(p).unwrap().select_step(&[7; 32], 0, 0),
            selected
        );
        policy
    }

    fn cut(position: u32) -> Cut {
        let mut cut = row(&1f32.to_le_bytes().repeat(64), position, 64);
        cut.kv_anchor = crate::worker::anchor([0; 32], meta());
        cut
    }

    #[test]
    fn local_admission_error_wins_before_any_discrete_or_projection_fault() {
        let mut other = class();
        other.deterministic_flags ^= 1;
        let a = cut(0);
        let mut b = cut(0);
        b.kv_anchor[0] ^= 1;
        let mut extreme = activation(
            row(&f32::MAX.to_le_bytes().repeat(64), 0, 64).hidden_states,
            0,
        );
        extreme.kv_anchor = a.kv_anchor;
        for selected in [false, true] {
            for primary_cut in [&a, &extreme] {
                let mut policy = draw(selected);
                policy.admit([other]);
                let primary = evidence([1; 32], class(), meta(), primary_cut);
                let checker = evidence([2; 32], class(), meta(), &b);
                let result = policy.accepts(0, &primary, &checker);
                assert!(
                    matches!(Fault::from(result.unwrap_err()), Fault::Local(_)),
                    "unadmitted class must stay local (selected={selected})"
                );
            }
        }
        for selected in [false, true] {
            let mut policy = draw(selected);
            policy.admit([class()]);
            let left = evidence([1; 32], class(), meta(), &a);
            let mut wrong = class();
            wrong.kernel_abi_version += 1;
            let b = cut(0);
            let right = evidence([2; 32], wrong, meta(), &b);
            assert!(matches!(
                policy.accepts(0, &left, &right),
                Err(CheckError::Local)
            ));
        }
    }

    #[test]
    fn only_primary_projection_is_required_when_the_pair_is_not_sampled() {
        let a = cut(0);
        let mut extreme = activation(
            row(&f32::MAX.to_le_bytes().repeat(64), 0, 64).hidden_states,
            0,
        );
        extreme.kv_anchor = a.kv_anchor;
        for selected in [false, true] {
            let mut policy = draw(selected);
            policy.admit([class()]);
            let good = evidence([1; 32], class(), meta(), &a);
            let bad = evidence([2; 32], class(), meta(), &extreme);
            assert!(matches!(
                policy.accepts(0, &bad, &good),
                Err(CheckError::InvalidEvidence(peer)) if peer == bad.peer
            ));
            let result = policy.accepts(0, &good, &bad);
            if selected {
                assert!(matches!(
                    result,
                    Err(CheckError::InvalidEvidence(peer)) if peer == bad.peer
                ));
            } else {
                assert!(result.unwrap());
            }
        }
    }

    #[test]
    fn exact_accepts_only_identical_class_evidence_and_rejects_nonfinite() {
        let mut policy = Policy::new(Mode::Exact, 1., 1).unwrap();
        policy.admit([class()]);
        let a = cut(0);
        let left = evidence([1; 32], class(), meta(), &a);
        let right = evidence([2; 32], class(), meta(), &a);
        assert!(policy.accepts(0, &left, &right).unwrap());
        let mut nan = activation(
            row(&f32::NAN.to_le_bytes().repeat(64), 0, 64).hidden_states,
            0,
        );
        nan.kv_anchor = a.kv_anchor;
        let bad = evidence([2; 32], class(), meta(), &nan);
        assert!(!policy.accepts(0, &left, &bad).unwrap());
        let mut other = class();
        other.deterministic_flags ^= 1;
        assert!(matches!(
            policy.accepts(0, &left, &evidence([2; 32], other, meta(), &a)),
            Err(CheckError::Local)
        ));
    }
}

// Local blackbox fixture and proxy control for ordinary CLI failures.
include!(concat!(env!("OUT_DIR"), "/test_proxy.rs"));
use pu_net::NodeIdentity;
use pu_shards::LayerRange;
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};
use serde_json::{json, Value};
use std::{
    fs,
    os::unix::fs::{symlink, PermissionsExt},
    path::Path,
    process::{Command, Output, Stdio},
    time::{Duration, Instant},
};
use tempfile::TempDir;

const NODE: &str = env!("CARGO_BIN_EXE_pu-node");
const PROMPT: &str = "17,83,152";
const KEY: &str = "CLIENT_KEY_CANARY_25";

fn seed(name: &str) -> [u8; 32] {
    format!("test-seed:{name:0>22}")
        .into_bytes()
        .try_into()
        .unwrap()
}

struct Fixture {
    tmp: TempDir,
    reference: Value,
    manifest: pu_shards::ModelManifest,
    digest: [u8; 32],
    cpu: [u8; 16],
    worker_source: [u8; 32],
}

impl Fixture {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let result = Command::new("python3")
            .args(["-IB", "-c", include_str!("../python/reference.py")])
            .arg(root.join("hf"))
            .args([&format!("[{PROMPT}]"), "8"])
            .output()
            .unwrap();
        assert!(result.status.success());
        let reference: Value = serde_json::from_slice(&result.stdout).unwrap();
        let hf = root.join("hf");
        let store = root.join("store");
        let mut options = pu_shards::SplitOptions::new(
            &hf,
            &store,
            pu_shards::parse_layer_ranges("0-1,1-4").unwrap(),
        );
        options.model_id = Some("pu-public-pilot-v1".into());
        pu_shards::split_model(&options).unwrap();
        pu_shards::verify_manifest_dir(&store).unwrap();
        fs::copy(hf.join("config.json"), store.join("config.json")).unwrap();
        let tokenizer = json!({"version":"1.0", "pre_tokenizer":{"type":"WhitespaceSplit"},
            "model":{"type":"WordLevel","unk_token":"UNK", "vocab":{"UNK":0,"CANARY":17,"public":83,"example":152}}});
        fs::write(store.join("tokenizer.json"), tokenizer.to_string()).unwrap();
        fs::write(root.join("input.txt"), "CANARY public example").unwrap();
        let manifest = pu_shards::load_manifest_file(&store.join("manifest.json")).unwrap();
        let digest = *blake3::hash(&serde_json::to_vec(&manifest).unwrap()).as_bytes();
        let profile = Command::new("python3")
            .args([
                "-IBc",
                concat!(
                    include_str!("../python/cpu.py"),
                    "\nimport sys; sys.stdout.buffer.write(profile())"
                ),
            ])
            .env_remove("ATEN_CPU_CAPABILITY")
            .output()
            .unwrap();
        assert!(profile.status.success());
        let cpu: [u8; 16] = profile.stdout.try_into().unwrap();
        let base = Path::new(env!("CARGO_MANIFEST_DIR"));
        let repo = base.parent().unwrap().parent().unwrap();
        let entry = fs::read(base.join("python/worker.py")).unwrap();
        let mut h = blake3::Hasher::new_derive_key("pu-node CPU worker sources v1");
        h.update(blake3::hash(&entry).as_bytes());
        let mut package = vec![
            ("__init__.py".to_owned(), Vec::new()),
            (
                "cpu.py".to_owned(),
                fs::read(base.join("python/cpu.py")).unwrap(),
            ),
        ];
        for name in ["worker.py", "model.py", "wire.py"] {
            package.push((
                name.to_owned(),
                fs::read(repo.join("python/pu_worker").join(name)).unwrap(),
            ));
        }
        if repo.join("python/pu_worker/execution.py").is_file() {
            package.push((
                "execution.py".to_owned(),
                fs::read(repo.join("python/pu_worker/execution.py")).unwrap(),
            ));
        }
        for (name, source) in package {
            h.update(name.as_bytes())
                .update(blake3::hash(&source).as_bytes());
        }
        let worker_source = *h.finalize().as_bytes();
        Self {
            tmp,
            reference,
            manifest,
            digest,
            cpu,
            worker_source,
        }
    }
    fn root(&self) -> &Path {
        self.tmp.path()
    }
    fn class_id(&self, range: LayerRange) -> String {
        let mut quant = WeightQuant::None;
        for shard in &self.manifest.shards {
            if shard.layer_range.is_some_and(|r| range.contains(r.start)) {
                for t in &shard.expected_tensors {
                    if t.name.ends_with(".weight") {
                        match t.dtype {
                            pu_shards::TensorDtype::F4 | pu_shards::TensorDtype::U8 => {
                                quant = WeightQuant::Mxfp4
                            }
                            pu_shards::TensorDtype::F8_E4M3 if quant == WeightQuant::None => {
                                quant = WeightQuant::Mxfp8
                            }
                            _ => (),
                        }
                    }
                }
            }
        }
        let class = ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: pu_proto::DType::FP32,
            weight_quant: quant,
            kernel_abi_version: 1,
            deterministic_flags: u32::from_le_bytes(self.cpu[..4].try_into().unwrap()),
        };
        let mut h = blake3::Hasher::new_derive_key("pu-node CPU arithmetic class v2");
        h.update(&class.class_id())
            .update(&self.cpu)
            .update(&self.worker_source);
        h.finalize().to_hex().to_string()
    }
    fn descriptor(&self, id: &NodeIdentity, range: LayerRange) -> Value {
        json!({
            "onion": id.onion_addr(443).unwrap().to_string(),
            "ed25519_pubkey": hex::encode(id.public_key()),
            "stage_range": range,
            "arith_class_id": self.class_id(range),
            "model_digest": hex::encode(self.digest),
            "max_rss_bytes": 4u64 << 30
        })
    }
}

fn save_key(root: &Path, name: &str) -> NodeIdentity {
    let id = NodeIdentity::from_seed(&seed(name));
    id.save(&root.join(name)).unwrap();
    id
}

fn clean(bytes: &[u8]) {
    let log = std::str::from_utf8(bytes).unwrap();
    for marker in [
        KEY,
        PROMPT,
        "17,83,152",
        ".onion",
        "CANARY",
        "test-seed:",
        "KEEP",
    ] {
        assert!(!log.contains(marker), "leaked marker {marker}: {log}");
    }
}

// A fresh thread confines the filter to this spawn. Any direct socket/connect
// is fatal, so local input errors must exit cleanly without touching a proxy.
fn guarded(mut command: Command) -> Output {
    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};
    std::thread::spawn(move || {
        let blocked = [
            libc::SYS_socket,
            libc::SYS_connect,
            libc::SYS_sendto,
            libc::SYS_sendmsg,
            libc::SYS_sendmmsg,
        ];
        let filter: BpfProgram = SeccompFilter::new(
            blocked.into_iter().map(|nr| (nr, vec![])).collect(),
            SeccompAction::Allow,
            SeccompAction::KillProcess,
            std::env::consts::ARCH.try_into().unwrap(),
        )
        .unwrap()
        .try_into()
        .unwrap();
        seccompiler::apply_filter(&filter).unwrap();
        command.output().unwrap()
    })
    .join()
    .unwrap()
}

struct ClientFixture {
    fx: Fixture,
    route: Value,
}

impl ClientFixture {
    fn new() -> Self {
        let fx = Fixture::new();
        let root = fx.root();
        let client = save_key(root, KEY);
        let primary = NodeIdentity::from_seed(&seed("primary"));
        let checker = NodeIdentity::from_seed(&seed("checker"));
        let range = LayerRange::new(0, 4).unwrap();
        let plan = json!({"stages":[{
            "primary": fx.descriptor(&primary, range),
            "checker": fx.descriptor(&checker, range),
            "standbys": []
        }]});
        fs::write(root.join("route.json"), plan.to_string()).unwrap();
        let _ = client;
        Self { fx, route: plan }
    }
    fn cmd_raw(&self, port: u16) -> Command {
        let mut cmd = Command::new(NODE);
        cmd.current_dir(self.fx.root()).args([
            "client",
            "--manifest",
            "store/manifest.json",
            "--route-plan",
            "route.json",
            "--identity-key",
            KEY,
            "--tor-socks",
            &format!("127.0.0.1:{port}"),
            "--journal",
            "commit",
            "--max-new-tokens",
            "8",
        ]);
        cmd
    }
    fn cmd(&self, port: u16) -> Command {
        let mut cmd = self.cmd_raw(port);
        cmd.args(["--tier", "0", "--acknowledge-tier0-warning"]);
        cmd
    }
}

#[test]
fn rt_client_invalid_inputs_fail_before_socket_or_journal() {
    let c = ClientFixture::new();
    let root = c.fx.root();
    let port = {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        l.local_addr().unwrap().port()
    };
    // Positive control: the derived descriptor/digest/admitted class reaches
    // journal creation, then fails only at the closed proxy port.
    let mut positive = c.cmd(port);
    positive.args(["--prompt-ids", PROMPT]);
    let out = positive.output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(
        root.join("commit").exists(),
        "valid route must admit before dial"
    );
    clean(&out.stderr);
    fs::remove_file(root.join("commit")).unwrap();

    let mut cases: Vec<(Vec<String>, &str)> = vec![
        (
            vec![
                "--prompt-ids".into(),
                PROMPT.into(),
                "--max-new-tokens".into(),
                "0".into(),
            ],
            "INVALID_ARGUMENTS",
        ),
        (
            vec![
                "--prompt-ids".into(),
                PROMPT.into(),
                "--rpc-timeout-ms".into(),
                "0".into(),
            ],
            "INVALID_ARGUMENTS",
        ),
        (
            vec![
                "--prompt-ids".into(),
                PROMPT.into(),
                "--rpc-timeout-ms".into(),
                "120001".into(),
            ],
            "INVALID_ARGUMENTS",
        ),
        (
            vec![
                "--prompt-ids".into(),
                PROMPT.into(),
                "--prompt-file".into(),
                "input.txt".into(),
            ],
            "INVALID_ARGUMENTS",
        ),
        (vec!["--prompt-ids".into(), "".into()], "ERR_NODE"),
        (vec!["--prompt-ids".into(), "17,,83".into()], "ERR_NODE"),
        (vec!["--prompt-ids".into(), "17,256".into()], "ERR_NODE"),
        (
            vec!["--prompt-ids".into(), vec!["17"; 121].join(",")],
            "ERR_NODE",
        ),
        (
            vec!["--prompt-file".into(), "missing.txt".into()],
            "ERR_NODE",
        ),
        (
            vec![
                "--resume-from".into(),
                "0".into(),
                "--prompt-ids".into(),
                PROMPT.into(),
            ],
            "ERR_NODE",
        ),
        (
            vec![
                "--resume-from".into(),
                "-1".into(),
                "--prompt-ids".into(),
                PROMPT.into(),
            ],
            "INVALID_ARGUMENTS",
        ),
    ];
    let run = |args: &[String], code: &str, label: &str, guard: bool| {
        let mut cmd = c.cmd(port);
        cmd.args(args);
        let out = if guard {
            guarded(cmd)
        } else {
            cmd.output().unwrap()
        };
        assert_eq!(out.status.code(), Some(1), "{label}");
        assert!(out.stdout.is_empty(), "{label}");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(log.contains(code), "{label}: {log}");
        clean(&out.stderr);
        assert!(!root.join("commit").exists(), "{label}: created journal");
    };
    for (args, code) in cases.drain(..) {
        let label = args.join(" ");
        run(&args, code, &label, true);
    }
    // Tier refusal happens before any file read, model start or packet.
    for tier in ["1", "2"] {
        let mut cmd = c.cmd_raw(port);
        cmd.args(["--prompt-ids", PROMPT, "--tier", tier]);
        let out = guarded(cmd);
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert_eq!(
            out.stderr, b"{\"error\":\"CONFIDENTIAL_UNAVAILABLE\"}\n",
            "tier {tier}"
        );
        assert!(!root.join("commit").exists());
    }
    // Oversize and symlink prompt/route inputs.
    let big = vec![b'x'; (1 << 20) + 1];
    fs::write(root.join("big.txt"), &big).unwrap();
    run(
        &["--prompt-file".into(), "big.txt".into()],
        "ERR_NODE",
        "oversize prompt",
        true,
    );
    symlink(root.join("input.txt"), root.join("prompt-link")).unwrap();
    run(
        &["--prompt-file".into(), "prompt-link".into()],
        "ERR_NODE",
        "symlink prompt",
        true,
    );
    symlink(root.join("route.json"), root.join("route-link")).unwrap();
    fs::rename(root.join("route.json"), root.join("route.good")).unwrap();
    symlink(root.join("route.good"), root.join("route.json")).unwrap();
    run(
        &["--prompt-ids".into(), PROMPT.into()],
        "ERR_NODE",
        "symlink route",
        true,
    );
    fs::remove_file(root.join("route.json")).unwrap();
    fs::rename(root.join("route.good"), root.join("route.json")).unwrap();
    fs::write(root.join("route.json"), &big).unwrap();
    run(
        &["--prompt-ids".into(), PROMPT.into()],
        "ERR_NODE",
        "oversize route",
        true,
    );
    fs::write(root.join("route.json"), c.route.to_string()).unwrap();

    // Structural route failures after parsing but before any dial/journal.
    let mut route_cases = vec![
        ("unknown field", {
            let mut r = c.route.clone();
            r["stages"][0]["extra"] = json!(1);
            r
        }),
        ("duplicate checker alias", {
            let mut r = c.route.clone();
            r["stages"][0]["verifier"] = r["stages"][0]["checker"].clone();
            r
        }),
        ("clearnet ip", {
            let mut r = c.route.clone();
            r["stages"][0]["primary"]["onion"] = json!("127.0.0.1:443");
            r
        }),
        ("dns name", {
            let mut r = c.route.clone();
            r["stages"][0]["primary"]["onion"] = json!("donor.example:443");
            r
        }),
        ("bad onion checksum", {
            let mut r = c.route.clone();
            r["stages"][0]["primary"]["onion"] = json!(format!("{}.onion:443", "a".repeat(56)));
            r
        }),
        ("duplicate primary checker", {
            let mut r = c.route.clone();
            r["stages"][0]["checker"] = r["stages"][0]["primary"].clone();
            r
        }),
        ("self primary", {
            let mut r = c.route.clone();
            let id = NodeIdentity::load(&root.join(KEY)).unwrap();
            r["stages"][0]["primary"] = c.fx.descriptor(&id, LayerRange::new(0, 4).unwrap());
            r
        }),
        ("incomplete coverage", {
            let id = NodeIdentity::from_seed(&seed("short"));
            json!({"stages":[{
                "primary": c.fx.descriptor(&id, LayerRange::new(0, 1).unwrap()),
                "checker": c.fx.descriptor(&NodeIdentity::from_seed(&seed("short-checker")), LayerRange::new(0, 1).unwrap()),
                "standbys": []
            }]})
        }),
        ("wrong model digest", {
            let mut r = c.route.clone();
            r["stages"][0]["primary"]["model_digest"] = json!("00".repeat(32));
            r
        }),
        ("wrong arithmetic class", {
            let mut r = c.route.clone();
            r["stages"][0]["primary"]["arith_class_id"] = json!("00".repeat(32));
            r
        }),
        ("onion key mismatch", {
            let mut r = c.route.clone();
            let other = NodeIdentity::from_seed(&seed("other"));
            r["stages"][0]["primary"]["onion"] = json!(other.onion_addr(443).unwrap().to_string());
            r
        }),
    ];
    for (label, route) in route_cases.drain(..) {
        fs::write(root.join("route.json"), route.to_string()).unwrap();
        let code = if label == "wrong arithmetic class" {
            "ARITH_CLASS_MISMATCH"
        } else {
            "ERR_NODE"
        };
        run(&["--prompt-ids".into(), PROMPT.into()], code, label, true);
    }
    fs::write(root.join("route.json"), c.route.to_string()).unwrap();
    let _ = c.fx.manifest; // keep fixture manifest alive/readable
}

#[test]
fn rt_donor_rejects_bad_ranges_pins_keys_and_resource_caps_before_listen() {
    let fx = Fixture::new();
    let root = fx.root();
    let donor = save_key(root, "donor");
    let client = save_key(root, "client");
    fs::write(root.join("cookie"), [9u8; 32]).unwrap();
    fs::set_permissions(root.join("cookie"), fs::Permissions::from_mode(0o600)).unwrap();
    let pk = hex::encode(client.public_key());

    let donor_cmd = |range: &str, pubkey: &str, extra: &[&str], key: &str| {
        let mut cmd = Command::new(NODE);
        cmd.current_dir(root).args([
            "donor",
            "--manifest",
            "store/manifest.json",
            "--stage-range",
            range,
            "--identity-key",
            key,
            "--client-pubkey",
            pubkey,
            "--tor-socks",
            "127.0.0.1:1",
            "--tor-control",
            "127.0.0.1:2",
            "--tor-cookie",
            "cookie",
            "--scratch-root",
            ".",
            "--peer-descriptor-out",
            "public.json",
        ]);
        cmd.args(extra);
        cmd
    };
    let weak = "00".repeat(32);
    let self_pin = hex::encode(donor.public_key());
    let mut cases: Vec<(Vec<&str>, &str, &str)> = vec![
        (vec!["1-1"], &pk, "INVALID_ARGUMENTS"),
        (vec!["0-2"], &pk, "ERR_CUT"),
        (vec!["0-5"], &pk, "ERR_CUT"),
        (vec!["2-4"], &pk, "ERR_CUT"),
        (vec!["0-1"], &weak, "ERR_NODE"),
        (vec!["0-1"], &self_pin, "ERR_NODE"),
        (vec!["0-1", "--max-rss-bytes", "0"], &pk, "ERR_NODE"),
        (vec!["0-1", "--max-rss-bytes", "1"], &pk, "ERR_NODE"),
        (vec!["0-1", "--max-wall-ms", "0"], &pk, "ERR_NODE"),
        (vec!["0-1", "--max-wall-ms", "1"], &pk, "ERR_NODE"),
    ];
    for (extra, pubkey, expected) in cases.drain(..) {
        // First element is range, rest optional flags.
        let range = extra[0];
        let mut flags = vec![];
        let mut i = 1;
        while i < extra.len() {
            flags.push(extra[i]);
            i += 1;
        }
        let label = format!("{extra:?}");
        let out = guarded(donor_cmd(range, pubkey, &flags, "donor"));
        assert_eq!(out.status.code(), Some(1), "{label}");
        assert!(out.stdout.is_empty(), "{label}");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(log.contains(expected), "{label}: {log}");
        clean(&out.stderr);
        assert!(!root.join("public.json").exists(), "{label}");
    }
    // Malformed and world-readable Ed25519 seed files fail closed.
    for (mode, bytes) in [(0o600, vec![1u8; 31]), (0o644, vec![1u8; 32])] {
        let path = root.join("bad.key");
        fs::write(&path, bytes).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(mode)).unwrap();
        let out = guarded(donor_cmd("0-1", &pk, &[], "bad.key"));
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("ERR_NODE"),
            "key mode {mode:o}: {:?}",
            String::from_utf8_lossy(&out.stderr)
        );
        clean(&out.stderr);
        assert!(!root.join("public.json").exists());
    }
    // Publication never overwrites a pre-existing descriptor, even after the
    // real LoadStage + ADD_ONION startup path.
    let sentinel = root.join("public.json");
    fs::write(&sentinel, b"KEEP").unwrap();
    let mut proxy = proxy::Proxy::new();
    let port = proxy.socks_port();
    let control = proxy.control_port();
    let mut child = Command::new(NODE)
        .current_dir(root)
        .args([
            "donor",
            "--manifest",
            "store/manifest.json",
            "--stage-range",
            "0-1",
            "--identity-key",
            "donor",
            "--client-pubkey",
            &pk,
            "--tor-socks",
            &format!("127.0.0.1:{port}"),
            "--tor-control",
            &format!("127.0.0.1:{control}"),
            "--tor-cookie",
            "cookie",
            "--scratch-root",
            ".",
            "--peer-descriptor-out",
            "public.json",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    proxy.register(donor.onion_addr(443).unwrap());
    let start = Instant::now();
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(15), "donor hung");
        std::thread::sleep(Duration::from_millis(10));
    }
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert!(String::from_utf8_lossy(&out.stderr).contains("ERR_NODE"));
    clean(&out.stderr);
    assert_eq!(fs::read(&sentinel).unwrap(), b"KEEP");
    // Keep fixture reference alive until descriptor hashing is done.
    assert!(!fx.reference["tokens"].as_array().unwrap().is_empty());
}

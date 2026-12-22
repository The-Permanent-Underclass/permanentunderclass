#![forbid(unsafe_code)]
// Only this test target links the loopback relay. Production has no way to
// construct a pu-net stream except through CTorBackend.
#[allow(dead_code)]
#[path = "../../pu-client/tests/support/proxy.rs"]
mod proxy;
use pu_net::NodeIdentity;
use rustix::process::{kill_process, set_child_subreaper, waitpid, Pid, Signal, WaitOptions};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};

const NODE: &str = env!("CARGO_BIN_EXE_pu-node");
const PROMPT: &str = "17,83,152";
const KEY: &str = "KEY_CANARY_829291";

struct Children(Vec<Child>);
impl Drop for Children {
    fn drop(&mut self) {
        for child in &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}
fn fixture(root: &Path) -> Value {
    let hf = root.join("hf");
    let result = Command::new("python3")
        .args(["-IB", "-c", include_str!("../python/reference.py")])
        .arg(&hf)
        .args([&format!("[{PROMPT}]"), "8"])
        .output()
        .unwrap();
    assert!(result.status.success());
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
    serde_json::from_slice(&result.stdout).unwrap()
}
fn client(root: &Path, port: u16) -> Command {
    let mut cmd = base(root, port);
    cmd.args(["--prompt-ids", PROMPT]);
    cmd
}
fn base(root: &Path, port: u16) -> Command {
    let mut cmd = Command::new(NODE);
    cmd.current_dir(root).args([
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
fn clean(bytes: &[u8]) {
    let log = std::str::from_utf8(bytes).unwrap();
    for marker in [KEY, PROMPT, ".onion", "CANARY"] {
        assert!(!log.contains(marker));
    }
}

#[test]
fn tier_gate_and_argument_errors_do_not_echo_or_dial() {
    let trap = proxy::local();
    trap.set_nonblocking(true).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    for (tier, code) in [
        ("1", "CONFIDENTIAL_UNAVAILABLE"),
        ("0", "ACK_REQUIRED"),
        ("CANARY", "INVALID_ARGUMENTS"),
    ] {
        let reply = client(tmp.path(), trap.local_addr().unwrap().port())
            .args(["--tier", tier])
            .output()
            .unwrap();
        assert!(!reply.status.success() && reply.stdout.is_empty());
        clean(&reply.stderr);
        let log = String::from_utf8_lossy(&reply.stderr);
        assert!(log.contains(code));
        if tier == "0" {
            assert!(log.contains("In standard mode (Tier 0), volunteers may be able to infer your prompt from Stage-0 embeddings. Keep sensitive text out of this mode. Confidential mode (Tier 1) requires attested hardware; if unavailable, your request stops."));
        }
        assert_eq!(
            trap.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
}

fn worker(child: &Child) -> Pid {
    let mut children = vec![];
    for task in fs::read_dir(format!("/proc/{}/task", child.id())).unwrap() {
        if let Ok(line) = fs::read_to_string(task.unwrap().path().join("children")) {
            children.extend(
                line.split_whitespace()
                    .map(|v| Pid::from_raw(v.parse().unwrap()).unwrap()),
            );
        }
    }
    assert_eq!(children.len(), 1);
    let status =
        fs::read_to_string(format!("/proc/{}/status", children[0].as_raw_nonzero())).unwrap();
    assert!(status.contains("Seccomp:\t2") && status.contains("NoNewPrivs:\t1"));
    children[0]
}

fn reaped(pid: Pid) {
    let start = Instant::now();
    while Path::new(&format!("/proc/{}", pid.as_raw_nonzero())).exists() {
        let _ = waitpid(Some(pid), WaitOptions::NOHANG);
        assert!(start.elapsed() < Duration::from_secs(5), "worker leaked");
        sleep(Duration::from_millis(10));
    }
}

// Drive the real client at its post-fsync barrier. The observer pipe contains
// only cursors, output IDs and errors relative to the independent HF oracle.
fn measured(root: &Path, port: u16, reference: &Value, host: &Child, trial: &str) {
    let mut c = client(root, port);
    c.args(["--acknowledge-tier0-warning", "--pilot-trial", trial]);
    if trial == "corruption" {
        c.args(["--verify-mode", "spot", "--spot-prob", "1"]);
    }
    if trial == "silent-outage" {
        c.args(["--rpc-timeout-ms", "1200"]);
    }
    let mut child = c
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.as_mut().unwrap(), "{}", reference["logits"]).unwrap();
    let pid = Pid::from_raw(host.id().try_into().unwrap()).unwrap();
    let mut tokens = Vec::new();
    let mut fault = None;
    let mut detected = 0;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let event: Value = serde_json::from_str(&line.unwrap()).unwrap();
        if event["detected"] == true {
            detected += 1;
            assert_eq!(tokens.len(), 3);
            if trial == "silent-outage" {
                assert!(fault.is_some_and(
                    |(_, t): (Pid, Instant)| t.elapsed() >= Duration::from_millis(1100)
                ));
            }
            continue;
        }
        tokens.push(event["token"].as_u64().unwrap());
        assert_eq!(event["cursor"], tokens.len());
        assert!(event["linf"].as_f64().unwrap() <= 1e-4);
        if tokens.len() == 3 && trial != "control" {
            fault = Some((worker(host), Instant::now()));
            if trial == "silent-outage" {
                kill_process(pid, Signal::STOP).unwrap();
            }
            child.stdin.as_mut().unwrap().write_all(&[1]).unwrap();
        }
    }
    if trial == "silent-outage" {
        kill_process(pid, Signal::CONT).unwrap();
    }
    if let Some((pid, _)) = fault {
        reaped(pid);
    }
    let result = child.wait_with_output().unwrap();
    clean(&result.stderr);
    assert!(result.status.success(), "{trial} failed");
    assert_eq!(json!(tokens), reference["tokens"]);
    assert_eq!(detected, usize::from(trial != "control"));
    let path = root.join("commit");
    let j = pu_client::CommitJournal::recover(&path).unwrap();
    let s = j.snapshot();
    assert_eq!(s.banned_peers.len(), detected);
    if detected != 0 {
        assert_eq!(
            s.banned_peers[0],
            NodeIdentity::load(&root.join("CANARY1")).unwrap().peer_id()
        );
    }
    assert_eq!(s.sampler_state.draws, 8);
    assert_eq!(s.generation as usize, detected);
    assert_eq!(json!(s.generated_tokens()), reference["tokens"]);
    drop(j);
    fs::remove_file(path).unwrap();
}

// Exercise the donor independently of the well-behaved coordinator. Each
// transport connection uses a fresh isolation scope, including the replay.
fn stale_and_shutdown(
    host: &mut Child,
    client: NodeIdentity,
    descriptor: &Value,
    proxy: &proxy::Proxy,
) {
    use pu_net::{
        CTorBackend, FrameLimits, GuardPolicy, IsolationCred, OnionV3Addr, StreamRole, TorConfig,
        TorDialer,
    };
    use pu_proto::{Cut, DType, Frame, SessionMeta, TensorCut};
    use std::{sync::Arc, time::SystemTime};

    let (socks, control) = proxy.endpoints();
    let config = TorConfig::new(socks, control, GuardPolicy::PolicyA).unwrap();
    let backend = CTorBackend::new(config, &[0; 32]);
    let dialer = TorDialer::new(Arc::new(backend), client);
    let addr: OnionV3Addr = descriptor["onion"].as_str().unwrap().parse().unwrap();
    let connect = |slot, nonce| {
        let auth = IsolationCred::new(nonce, StreamRole::Activation, slot).unwrap();
        dialer
            .dial_peer(&addr, &addr.ed25519_pubkey(), &auth, FrameLimits::default())
            .unwrap()
    };
    let meta = SessionMeta {
        session_nonce: [12; 16],
        attempt_id: 27,
        generation: 5,
        stage_id: 0,
        seq_pos: 0,
        deadline_ms: SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_millis() as u64
            + 60000,
    };
    let reserve = Frame::ReserveKv {
        meta,
        max_tokens: 2,
    };
    let mut first = connect(0, meta.session_nonce);
    first.write_frame(&reserve).unwrap();
    assert!(*first.read_frame().unwrap() == reserve);
    let pid = worker(host);
    let cut = Cut {
        hidden_states: TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 64],
            data: vec![0; 256],
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: vec![0; 4],
        },
        kv_anchor: [0; 32],
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        logits_out: None,
    };
    first
        .write_frame(&Frame::ForwardReq {
            meta: SessionMeta {
                generation: 4,
                ..meta
            },
            cut,
        })
        .unwrap();
    assert!(first.read_frame().is_err());
    reaped(pid);

    let mut replay = connect(1, meta.session_nonce);
    replay.write_frame(&reserve).unwrap();
    assert!(replay.read_frame().is_err());

    let meta = SessionMeta {
        session_nonce: [13; 16],
        ..meta
    };
    let mut blocked = connect(0, meta.session_nonce);
    let reserve = Frame::ReserveKv {
        meta,
        max_tokens: 2,
    };
    blocked.write_frame(&reserve).unwrap();
    assert!(*blocked.read_frame().unwrap() == reserve);
    let pid = worker(host);
    kill_process(
        Pid::from_raw(host.id().try_into().unwrap()).unwrap(),
        Signal::INT,
    )
    .unwrap();
    reaped(pid);
    assert!(host.wait().unwrap().success());
    assert!(blocked.read_frame().is_err());
}

#[test]
fn full_stack_s1_s5_s6_s10_and_journal_catchup() {
    set_child_subreaper(Pid::from_raw(1)).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let reference = fixture(root);
    let expected: Vec<u32> = serde_json::from_value(reference["tokens"].clone()).unwrap();
    let identity = NodeIdentity::generate().unwrap();
    identity.save(&root.join(KEY)).unwrap();
    identity.save(&root.join("cookie")).unwrap();
    let mut proxy = proxy::Proxy::new();
    let mut hosts = Children(vec![]);
    let mut descriptors = vec![];
    let port = proxy.socks_port();
    let control = proxy.control_port();
    let spawn = |key: &str, span: &str| {
        let id = NodeIdentity::generate().unwrap();
        id.save(&root.join(key)).unwrap();
        let child = Command::new(NODE)
            .current_dir(root)
            .args([
                "donor",
                "--manifest",
                "store/manifest.json",
                "--stage-range",
                span,
                "--identity-key",
                key,
                "--client-pubkey",
                &hex::encode(identity.public_key()),
                "--tor-socks",
                &format!("127.0.0.1:{port}"),
                "--tor-control",
                &format!("127.0.0.1:{control}"),
                "--tor-cookie",
                "cookie",
                "--scratch-root",
                ".",
                "--peer-descriptor-out",
                &format!("{key}.json"),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        (id, child)
    };
    // A bad shard fails even before a ControlPort handshake.
    let file = root.join("store/shards/layers_0000_0001.safetensors");
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(&file, fs::Permissions::from_mode(0o600)).unwrap();
    let mut bytes = fs::read(&file).unwrap();
    bytes[0] ^= 1;
    fs::write(&file, &bytes).unwrap();
    let bad = spawn("rejected", "0-1").1.wait_with_output().unwrap();
    assert!(!bad.status.success());
    clean(&bad.stderr);
    bytes[0] ^= 1;
    fs::write(file, &bytes).unwrap();
    for (i, span) in ["0-1", "1-4", "1-4", "0-1", "1-4"].into_iter().enumerate() {
        let key = format!("CANARY{i}");
        let (id, child) = spawn(&key, span);
        let path = format!("{key}.json");
        hosts.0.push(child);
        proxy.register(id.onion_addr(443).unwrap());
        let start = Instant::now();
        while !root.join(&path).exists() {
            assert!(start.elapsed() < Duration::from_secs(5));
            sleep(Duration::from_millis(5));
        }
        // LoadStage also requires the in-sandbox TCP, UDP and read-only
        // stage.json probes to have returned permission errors.
        worker(hosts.0.last().unwrap());
        let data = fs::read(root.join(path)).unwrap();
        let descriptor: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(descriptor["ed25519_pubkey"], hex::encode(id.public_key()));
        assert_eq!(descriptor.as_object().unwrap().len(), 6);
        descriptors.push(descriptor);
    }
    let d = descriptors;
    let plan = json!({"stages":[{"primary":d[0],"checker":d[3]},{"primary":d[1],"checker":d[4],"standbys":[d[2]]}]});
    let trap = proxy::local();
    trap.set_nonblocking(true).unwrap();
    for (field, bad) in [
        ("onion", json!("127.0.0.1:1")),
        ("onion", json!("CANARY.example:443")),
        ("ed25519_pubkey", d[0]["ed25519_pubkey"].clone()),
        ("arith_class_id", json!("00".repeat(32))),
        ("model_digest", json!("00".repeat(32))),
    ] {
        let mut invalid = plan.clone();
        invalid["stages"][1]["standbys"][0][field] = bad;
        fs::write(root.join("route.json"), invalid.to_string()).unwrap();
        let reply = client(root, trap.local_addr().unwrap().port())
            .arg("--acknowledge-tier0-warning")
            .output()
            .unwrap();
        assert!(!reply.status.success());
        clean(&reply.stderr);
        assert_eq!(
            trap.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        assert!(!root.join("commit").exists());
    }
    fs::write(root.join("route.json"), plan.to_string()).unwrap();
    proxy.run();
    for trial in ["control", "corruption", "silent-outage"] {
        measured(root, port, &reference, &hosts.0[1], trial);
    }
    let mut orphan = None;
    let mut child = base(root, port)
        .args(["--prompt-file", "input.txt", "--acknowledge-tier0-warning"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut tokens = vec![];
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        tokens.push(line.unwrap().parse::<u32>().unwrap());
        if tokens.len() == 3 {
            orphan = Some(worker(&hosts.0[1]));
            hosts.0[1].kill().unwrap();
        }
    }
    let result = child.wait_with_output().unwrap();
    reaped(orphan.unwrap());
    clean(&result.stderr);
    assert!(result.status.success());
    assert_eq!(tokens, expected);
    let j = pu_client::CommitJournal::recover(root.join("commit")).unwrap();
    assert_eq!(j.snapshot().generation, 1);
    assert_eq!(j.snapshot().generated_tokens(), tokens);
    drop(j);
    let output = client(root, port)
        .args(["--acknowledge-tier0-warning", "--resume-from", "5"])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|t| t.parse::<u32>().unwrap())
            .collect::<Vec<_>>(),
        expected[5..]
    );
    stale_and_shutdown(&mut hosts.0[0], identity, &d[0], &proxy);
    for h in &mut hosts.0 {
        if h.try_wait().unwrap().is_none() {
            kill_process(
                Pid::from_raw(h.id().try_into().unwrap()).unwrap(),
                Signal::TERM,
            )
            .unwrap();
            assert!(h.wait().unwrap().success());
        }
        let mut log = vec![];
        h.stderr.take().unwrap().read_to_end(&mut log).unwrap();
        clean(&log);
    }
}

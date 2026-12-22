#![forbid(unsafe_code)]
// Only this test target links the loopback relay. Production has no way to
// construct a pu-net stream except through CTorBackend.
include!(concat!(env!("OUT_DIR"), "/test_proxy.rs"));
#[path = "support/projection.rs"]
mod projection;
#[path = "support/recovery.rs"]
mod recovery;
use pu_net::NodeIdentity;
use rustix::process::{kill_process, set_child_subreaper, waitpid, Pid, Signal, WaitOptions};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    os::unix::process::ExitStatusExt,
    path::Path,
    process::{Child, Command, Output, Stdio},
    thread::sleep,
    time::{Duration, Instant},
};

const NODE: &str = env!("CARGO_BIN_EXE_pu-node");
const PROMPT: &str = "17,83,152";
const KEY: &str = "KEY_CANARY_829291";
const DONORS: [&str; 6] = [
    "CANARY0", "CANARY1", "CANARY2", "CANARY3", "CANARY4", "CANARY5",
];

// Printable synthetic seeds, distinct from the filename canary. NodeIdentity
// still creates and loads the real 0600 Ed25519 keys used for mutual TLS.
fn seed(name: &str) -> [u8; 32] {
    format!("test-seed:{name:0>22}")
        .into_bytes()
        .try_into()
        .unwrap()
}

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
    for marker in [KEY, PROMPT, ".onion", "CANARY", "test-seed:"] {
        assert!(!log.contains(marker));
    }
    for name in DONORS.into_iter().chain([KEY, "rejected", "cookie"]) {
        let private = seed(name);
        for material in [private, NodeIdentity::from_seed(&private).public_key()] {
            for encoded in [
                hex::encode(material),
                hex::encode_upper(material),
                data_encoding::BASE64_NOPAD.encode(&material),
                data_encoding::BASE64URL_NOPAD.encode(&material),
                format!("{material:?}"),
                serde_json::to_string(&material).unwrap(),
            ] {
                assert!(!log.contains(&encoded), "key material in process log");
            }
        }
    }
}

// A fresh thread confines the filter to this spawn. Its child inherits the
// filter across exec, so even failed direct TCP and resolver calls are fatal.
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

#[test]
fn syscall_tripwire_kills_child_socket_after_exec() {
    let mut control = Command::new("python3");
    control.args(["-ISc", "import socket; socket.socket()"]);
    assert_eq!(guarded(control).status.signal(), Some(libc::SIGSYS));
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
        let mut cmd = client(tmp.path(), trap.local_addr().unwrap().port());
        cmd.args(["--tier", tier]);
        let reply = guarded(cmd);
        assert_eq!(reply.status.code(), Some(1));
        assert!(reply.stdout.is_empty());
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

#[path = "../src/pilot/procfs.rs"]
mod procfs;

fn children(child: &Child, phase: &str) -> Vec<Pid> {
    procfs::children(child)
        .unwrap_or_else(|e| panic!("{phase}: host PID {}: /proc: {e}", child.id()))
}

fn worker(child: &Child, phase: &str) -> Pid {
    procfs::worker(child).unwrap_or_else(|e| panic!("{phase}: host PID {}: /proc: {e}", child.id()))
}

#[test]
fn procfs_distinguishes_empty_host_from_missing_host() {
    let mut child = Command::new("sleep").arg("10").spawn().unwrap();
    assert!(procfs::children(&child).unwrap().is_empty());
    assert_eq!(
        procfs::worker(&child).unwrap_err().kind(),
        std::io::ErrorKind::Other
    );
    child.kill().unwrap();
    child.wait().unwrap();
    assert_eq!(
        procfs::children(&child).unwrap_err().kind(),
        std::io::ErrorKind::NotFound
    );
}

fn reaped(pid: Pid) {
    let start = Instant::now();
    while Path::new(&format!("/proc/{}", pid.as_raw_nonzero()))
        .try_exists()
        .unwrap()
    {
        let _ = waitpid(Some(pid), WaitOptions::NOHANG);
        assert!(start.elapsed() < Duration::from_secs(5), "worker leaked");
        sleep(Duration::from_millis(10));
    }
}

// Drive the real client at its post-fsync barrier. The observer pipe contains
// only cursors, output IDs and errors relative to the independent HF oracle.
fn measured(
    root: &Path,
    port: u16,
    reference: &Value,
    hosts: &mut [Child],
    trial: &str,
    cold_witness: bool,
) {
    let mut c = if trial == "hard-crash" {
        let mut cmd = base(root, port);
        cmd.args(["--prompt-file", "input.txt"]);
        cmd
    } else {
        client(root, port)
    };
    c.args(["--acknowledge-tier0-warning", "--pilot-trial", trial]);
    if trial == "corruption" {
        c.args(["--verify-mode", "spot", "--spot-prob", "1"]);
    }
    c.args(["--rpc-timeout-ms", "1200"]);
    let mut child = c
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(child.stdin.as_mut().unwrap(), "{}", reference["logits"]).unwrap();
    let pid = Pid::from_raw(hosts[1].id().try_into().unwrap()).unwrap();
    let mut tokens = Vec::new();
    let mut fault = None;
    let mut detected = 0;
    let mut prior = None;
    let mut paused_witness = None;
    for line in BufReader::new(child.stdout.take().unwrap()).lines() {
        let line = line.unwrap();
        clean(line.as_bytes());
        let event: Value = serde_json::from_str(&line).unwrap();
        if event.get("probe").is_some() {
            assert_eq!(trial, "control");
            continue;
        }
        if event["detected"] == true {
            detected += 1;
            assert_eq!(detected, 1, "{trial}: second fault during recovery");
            assert_eq!(tokens.len(), 3, "{trial}: fault outside the barrier");
            if trial == "silent-outage" {
                assert!(fault.is_some_and(
                    |(_, t): (Pid, Instant)| (1100..5000).contains(&t.elapsed().as_millis())
                ));
            } else if trial == "corruption" {
                // Hold witness admission beyond the row deadline. Then force
                // a *cold* upstream LoadStage to exceed it even on fast CPUs.
                if cold_witness {
                    let start = Instant::now();
                    while procfs::worker(&hosts[2]).is_err() {
                        assert!(
                            start.elapsed() < Duration::from_secs(10),
                            "no witness replay"
                        );
                        sleep(Duration::from_millis(5));
                    }
                    let witness = worker(&hosts[2], "cold witness");
                    kill_process(witness, Signal::STOP).unwrap();
                    paused_witness = Some(witness);
                }
                sleep(Duration::from_millis(1500));
                let witness = paused_witness.take().unwrap();
                assert_eq!(worker(&hosts[2], "witness resume"), witness);
                kill_process(witness, Signal::CONT).unwrap();
                let start = Instant::now();
                while !children(&hosts[0], "upstream dispute replay")
                    .iter()
                    .any(|p| {
                        Some(*p) != prior
                            && fs::read(format!("/proc/{}/cmdline", p.as_raw_nonzero())).is_ok_and(
                                |cmd| {
                                    cmd.split(|b| *b == 0)
                                        .any(|arg| arg.ends_with(b"/worker.py"))
                                },
                            )
                    })
                {
                    assert!(
                        start.elapsed() < Duration::from_secs(10),
                        "no dispute replay"
                    );
                    sleep(Duration::from_millis(5));
                }
                // Pause the host after TLS and sandbox exec, not its new
                // child. PyTorch can load while the ReserveKv echo waits.
                let upstream = Pid::from_raw(hosts[0].id().try_into().unwrap()).unwrap();
                kill_process(upstream, Signal::STOP).unwrap();
                sleep(Duration::from_millis(1500));
                kill_process(upstream, Signal::CONT).unwrap();
            }
            continue;
        }
        tokens.push(event["token"].as_u64().unwrap());
        assert_eq!(event["cursor"], tokens.len());
        assert!(event["linf"].as_f64().unwrap() <= 1e-4);
        if tokens.len() == 3 && trial != "control" {
            fault = Some((worker(&hosts[1], trial), Instant::now()));
            match trial {
                "hard-crash" => {
                    hosts[1].kill().unwrap();
                    assert_eq!(hosts[1].wait().unwrap().signal(), Some(libc::SIGKILL));
                }
                "silent-outage" => kill_process(pid, Signal::STOP).unwrap(),
                "corruption" => {
                    prior = Some(worker(&hosts[0], "pre-dispute upstream"));
                    if cold_witness {
                        assert!(children(&hosts[2], "standby before dispute").is_empty());
                    } else {
                        let witness = worker(&hosts[2], "pause witness");
                        kill_process(witness, Signal::STOP).unwrap();
                        paused_witness = Some(witness);
                    }
                }
                _ => unreachable!(),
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
    let path = root.join("commit");
    let j = pu_client::CommitJournal::recover(&path).unwrap();
    let s = j.snapshot();
    let banned: Vec<_> = DONORS
        .iter()
        .enumerate()
        .filter_map(|(i, name)| {
            let peer = NodeIdentity::from_seed(&seed(name)).peer_id();
            s.banned_peers.contains(&peer).then_some(i)
        })
        .collect();
    assert!(
        result.status.success(),
        "{trial} failed after {} commits; banned fixture slots: {banned:?}",
        s.generated_tokens().len(),
    );
    assert_eq!(json!(tokens), reference["tokens"]);
    assert_eq!(detected, usize::from(trial != "control"));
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
    if trial != "hard-crash" {
        fs::remove_file(path).unwrap();
    }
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
    let pid = worker(host, "stale generation");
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
    // A Cancel is not exempt from the stream's exact next-row check.
    let mut wrong = connect(0, meta.session_nonce);
    let reserve = Frame::ReserveKv {
        meta,
        max_tokens: 2,
    };
    wrong.write_frame(&reserve).unwrap();
    assert!(*wrong.read_frame().unwrap() == reserve);
    let pid = worker(host, "wrong cancel cursor");
    wrong
        .write_frame(&Frame::Cancel {
            meta: SessionMeta { seq_pos: 1, ..meta },
        })
        .unwrap();
    assert!(wrong.read_frame().is_err());
    reaped(pid);

    let meta = SessionMeta {
        session_nonce: [14; 16],
        ..meta
    };
    let mut blocked = connect(0, meta.session_nonce);
    let reserve = Frame::ReserveKv {
        meta,
        max_tokens: 2,
    };
    blocked.write_frame(&reserve).unwrap();
    assert!(*blocked.read_frame().unwrap() == reserve);
    let pid = worker(host, "blocked shutdown");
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
    let identity = NodeIdentity::from_seed(&seed(KEY));
    identity.save(&root.join(KEY)).unwrap();
    NodeIdentity::from_seed(&seed("cookie"))
        .save(&root.join("cookie"))
        .unwrap();
    let mut proxy = proxy::Proxy::new();
    let mut hosts = Children(vec![]);
    let mut descriptors = vec![];
    let port = proxy.socks_port();
    let control = proxy.control_port();
    let spawn = |key: &str, span: &str| {
        let id = NodeIdentity::from_seed(&seed(key));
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
            .stdout(Stdio::piped())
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
    assert!(bad.stdout.is_empty());
    bytes[0] ^= 1;
    fs::write(file, &bytes).unwrap();
    for (i, span) in ["0-1", "1-4", "1-4", "0-1", "1-4", "0-1"]
        .into_iter()
        .enumerate()
    {
        let key = DONORS[i];
        let (id, child) = spawn(key, span);
        let path = format!("{key}.json");
        hosts.0.push(child);
        proxy.register(id.onion_addr(443).unwrap());
        let start = Instant::now();
        while !root.join(&path).exists() {
            let status = hosts.0[i].try_wait().unwrap();
            assert!(
                status.is_none() && start.elapsed() < Duration::from_secs(30),
                "LoadStage: host {i}, PID {}, status {status:?}",
                hosts.0[i].id()
            );
            sleep(Duration::from_millis(5));
        }
        // LoadStage also requires the in-sandbox TCP, UDP and read-only
        // stage.json probes to have returned permission errors.
        worker(&hosts.0[i], "LoadStage");
        let data = fs::read(root.join(path)).unwrap();
        let descriptor: Value = serde_json::from_slice(&data).unwrap();
        assert_eq!(descriptor["ed25519_pubkey"], hex::encode(id.public_key()));
        assert_eq!(descriptor.as_object().unwrap().len(), 6);
        descriptors.push(descriptor);
    }
    let d = descriptors;
    let plan = json!({"stages":[
        {"primary":d[0],"checker":d[3],"standbys":[d[5]]},
        {"primary":d[1],"checker":d[4],"standbys":[d[2]]}
    ]});
    let trap = proxy::local();
    trap.set_nonblocking(true).unwrap();
    let mut incomplete = vec![
        json!({"primary":d[1]}),
        json!({"primary":d[1],"standbys":[d[2],d[2]]}),
        json!({"primary":d[1],"checker":d[1],"standbys":[]}),
        json!({"primary":d[1],"checker":d[4],"verifier":d[2],"standbys":[d[2]]}),
        json!({"primary":d[1],"verifier":d[2],"standbys":[d[2]]}),
    ];
    for (field, bad) in [
        ("onion", json!("127.0.0.1:1")),
        ("onion", json!("CANARY.example:443")),
        ("ed25519_pubkey", d[0]["ed25519_pubkey"].clone()),
        ("arith_class_id", json!("00".repeat(32))),
        ("model_digest", json!("00".repeat(32))),
    ] {
        let mut stage = plan["stages"][1].clone();
        stage["standbys"][0][field] = bad;
        incomplete.push(stage);
    }
    for stage in incomplete {
        let mut invalid = plan.clone();
        invalid["stages"][1] = stage;
        fs::write(root.join("route.json"), invalid.to_string()).unwrap();
        let mut cmd = client(root, trap.local_addr().unwrap().port());
        cmd.arg("--acknowledge-tier0-warning");
        let reply = guarded(cmd);
        assert_eq!(reply.status.code(), Some(1));
        assert!(reply.stdout.is_empty());
        assert!(String::from_utf8_lossy(&reply.stderr).contains("ERR_NODE"));
        clean(&reply.stderr);
        assert_eq!(
            trap.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        assert!(!root.join("commit").exists());
    }
    fs::write(root.join("route.json"), plan.to_string()).unwrap();
    // With a fully usable store, identity and route, Tier 1 must still fail
    // before opening even a local proxy socket or creating a journal.
    let mut confidential = client(root, port);
    confidential.args(["--tier=1", "--acknowledge-tier0-warning"]);
    let refusal = guarded(confidential);
    assert_eq!(refusal.status.code(), Some(1));
    assert!(refusal.stdout.is_empty());
    assert_eq!(
        refusal.stderr,
        b"{\"error\":\"CONFIDENTIAL_UNAVAILABLE\"}\n"
    );
    assert!(!root.join("commit").exists());
    // Baseline sandbox dispatch versus a native ATen client interpreter.
    // Same descriptors, model and client as the successful exact run below.
    let native = Command::new("python3")
        .args([
            "-IBc",
            "import torch; print(torch.backends.cpu.get_cpu_capability())",
        ])
        .env_remove("ATEN_CPU_CAPABILITY")
        .output()
        .unwrap();
    assert!(native.status.success());
    let isa = std::str::from_utf8(&native.stdout).unwrap().trim();
    if matches!(isa, "AVX2" | "AVX512") {
        let mut incompatible = client(root, trap.local_addr().unwrap().port());
        incompatible
            .env("ATEN_CPU_CAPABILITY", isa.to_ascii_lowercase())
            .args(["--acknowledge-tier0-warning", "--verify-mode", "exact"]);
        let refusal = guarded(incompatible);
        assert_eq!(refusal.status.code(), Some(1));
        assert!(refusal.stdout.is_empty());
        clean(&refusal.stderr);
        assert!(String::from_utf8_lossy(&refusal.stderr).contains("ARITH_CLASS_MISMATCH"));
        assert!(!root.join("commit").exists());
        assert_eq!(
            trap.accept().unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
    }
    // Both forms of local replay leave every standby idle. A corrupt local
    // span must stop admission before any socket or journal, not fall back
    // to an unchecked primary or repurpose a named replacement.
    let local = json!({"stages":[
        {"primary":d[0],"checker":null,"standbys":[]},
        {"primary":d[1],"standbys":[d[2],d[4]]}
    ]});
    fs::write(root.join("route.json"), local.to_string()).unwrap();
    let file = root.join("store/shards/layers_0000_0001.safetensors");
    bytes[0] ^= 1;
    fs::write(&file, &bytes).unwrap();
    let mut cmd = client(root, trap.local_addr().unwrap().port());
    cmd.arg("--acknowledge-tier0-warning");
    let refusal = guarded(cmd);
    assert_eq!(refusal.status.code(), Some(1));
    assert!(refusal.stdout.is_empty());
    clean(&refusal.stderr);
    assert!(!root.join("commit").exists());
    assert_eq!(
        trap.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    bytes[0] ^= 1;
    fs::write(file, &bytes).unwrap();
    let probes = projection::Peers::register(&mut proxy, &identity);
    proxy.run();
    measured(root, port, &reference, &mut hosts.0, "control", false);
    fs::write(root.join("route.json"), plan.to_string()).unwrap();
    for trial in ["control", "corruption"] {
        measured(root, port, &reference, &mut hosts.0, trial, false);
    }
    // Rebuild the upstream local checker even when a downstream pair
    // needs a fresh third-party witness for dispute resolution.
    let mut mixed = plan.clone();
    mixed["stages"][0] = local["stages"][0].clone();
    fs::write(root.join("route.json"), mixed.to_string()).unwrap();
    measured(root, port, &reference, &mut hosts.0, "corruption", true);
    probes.exercise(root, port, &plan, &expected);
    fs::write(root.join("route.json"), plan.to_string()).unwrap();
    for trial in ["silent-outage", "hard-crash"] {
        measured(root, port, &reference, &mut hosts.0, trial, false);
    }
    let output = base(root, port)
        .args([
            "--prompt-file",
            "input.txt",
            "--acknowledge-tier0-warning",
            "--resume-from",
            "5",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    clean(&output.stderr);
    assert_eq!(
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .map(|t| t.parse::<u32>().unwrap())
            .collect::<Vec<_>>(),
        expected[5..]
    );
    stale_and_shutdown(&mut hosts.0[0], identity, &d[0], &proxy);
    for (index, h) in hosts.0.iter_mut().enumerate() {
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
        let events: Vec<Value> = std::str::from_utf8(&log)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        // Every responsive session, including dispute replay and the
        // checker's live stream when its primary is stopped or killed.
        // Stage 0 advances on each attempt and on upstream dispute replay.
        // Each projection trial adds two attempts, one session each on the
        // excluded peer and replacement, and no third-party dispute.
        // Local control adds [1,1,0,0,0,0], mixed dispute [3,1,2,0,2,0],
        // and the last-layer bit flip with local replay [2,1,1,2,0,0].
        let accepted = [18, 7, 9, 14, 13, 0][index];
        if index == 5 {
            assert!(events.is_empty(), "unused standby received traffic");
        }
        for event in &events[..accepted] {
            assert_eq!(
                event,
                &json!({"sessions":1,"cancelled":1,"error_code":0,"reservations":0}),
                "donor {index}"
            );
        }
        if index == 0 {
            // Wrong generation, reused nonce, and wrong Cancel position.
            for (event, code) in events[accepted..].iter().zip([2, 1, 2]) {
                assert_eq!(event["cancelled"], 0);
                assert_eq!(event["error_code"], code);
                assert_eq!(event["reservations"], 0);
            }
            assert!(events.len() >= accepted + 3);
        }
        let mut stdout = vec![];
        h.stdout.take().unwrap().read_to_end(&mut stdout).unwrap();
        assert!(stdout.is_empty());
    }
}

#[test]
fn unselected_invalid_projection_rotates_standby_delivers_reference_once() {
    set_child_subreaper(Pid::from_raw(1)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let expected: Vec<u32> = serde_json::from_value(fixture(root)["tokens"].clone()).unwrap();
    let client = NodeIdentity::from_seed(&seed(KEY));
    client.save(&root.join(KEY)).unwrap();
    NodeIdentity::from_seed(&seed("cookie"))
        .save(&root.join("cookie"))
        .unwrap();
    let mut proxy = proxy::Proxy::new();
    let port = proxy.socks_port();
    let name = DONORS[0];
    let id = NodeIdentity::from_seed(&seed(name));
    id.save(&root.join(name)).unwrap();
    let path = root.join("primary.json");
    let mut donor = Command::new(NODE)
        .current_dir(root)
        .args([
            "donor",
            "--manifest",
            "store/manifest.json",
            "--stage-range",
            "0-4",
            "--identity-key",
            name,
            "--client-pubkey",
            &hex::encode(client.public_key()),
            "--tor-socks",
            &format!("127.0.0.1:{port}"),
            "--tor-control",
            &format!("127.0.0.1:{}", proxy.control_port()),
            "--tor-cookie",
            "cookie",
            "--scratch-root",
            ".",
            "--peer-descriptor-out",
        ])
        .arg(&path)
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    proxy.register(id.onion_addr(443).unwrap());
    let start = Instant::now();
    while !path.exists() {
        assert!(donor.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(30));
        sleep(Duration::from_millis(5));
    }
    let backing: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    let probes = projection::Peers::register(&mut proxy, &client);
    proxy.run();
    probes.exercise_unselected_early(root, port, &backing, &expected);
    kill_process(
        Pid::from_raw(donor.id().try_into().unwrap()).unwrap(),
        Signal::TERM,
    )
    .unwrap();
    assert!(donor.wait().unwrap().success());
}

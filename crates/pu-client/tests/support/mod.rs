pub mod proxy;
pub mod transformer;
use proxy::{read, Proxy};
use pu_client::{Donor, Plan, StagePool, Tier};
use pu_net::*;
use pu_proto::{DType, Frame, SessionMeta};
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};
use std::{
    env,
    fs::{self, File},
    io::{self, Write},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::Arc,
    thread,
    time::{Duration, Instant},
};
use transformer::{ClientModel, Stage, SPANS};

const PORT: u16 = 4443;
pub const MIDDLE: usize = 2;
pub const FINAL: usize = 4;
pub const SPARE: usize = 6;
pub const FAULT_POSITION: u32 = 7;

pub struct Process(pub Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// stdin is a private bootstrap pipe. Neither keys nor addresses appear on
/// the command line. Trace files contain only operation and position counters.
pub fn worker() {
    let mut input = io::stdin().lock();
    let id = NodeIdentity::from_seed(&read(&mut input));
    let client = read(&mut input);
    let control = u16::from_le_bytes(read(&mut input));
    let cfg = TorConfig::new(
        proxy::endpoint(&proxy::local()),
        LoopbackProxyAddr::new(control).unwrap(),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    let backend = if let Some(cookie) = env::var_os("PU_NET_TEST_COOKIE") {
        CTorBackend::from_cookie_file(cfg, cookie.as_ref()).unwrap()
    } else {
        CTorBackend::new(cfg, &[0; 32])
    };
    let listener = backend.listen(id, PORT).unwrap();
    let index: usize = env::var("PU_CLIENT_WORKER").unwrap().parse().unwrap();
    let span = SPANS[if index >= SPARE { 1 } else { index / 2 }].clone();
    let fault = env::var("PU_CLIENT_FAULT").unwrap();
    // Both spares run the same script. Whichever wins the randomized first
    // draw disconnects; the other must adjudicate before replacing the primary.
    let retry_witness = matches!(fault.as_str(), "first_refuses" | "first_drops_replay");
    let mut trace = File::create(env::var_os("PU_CLIENT_TRACE").unwrap()).unwrap();
    'connections: loop {
        let Ok(mut conn) = listener.accept(&client, FrameLimits::default()) else {
            continue;
        };
        let mut stage = Stage::new(span.clone());
        let mut admission: Option<SessionMeta> = None;
        loop {
            let mut replies = vec![];
            let Ok(frame) = conn.read_frame() else {
                break;
            };
            match &*frame {
                Frame::ReserveKv { meta, max_tokens } => {
                    assert!(admission.is_none());
                    assert_eq!(meta.stage_id, span.start);
                    admission = Some(*meta);
                    writeln!(trace, "reserve {}", meta.generation).unwrap();
                    if fault == "refuse" || (fault == "first_refuses" && meta.generation == 0) {
                        continue 'connections;
                    }
                    match fault.as_str() {
                        "reserve_mismatch" if meta.generation == 0 => {
                            replies.push(Frame::ReserveKv {
                                meta: *meta,
                                max_tokens: max_tokens.wrapping_add(1),
                            });
                        }
                        "reserve_wrong_meta" if meta.generation == 0 => {
                            replies.push(Frame::ReserveKv {
                                meta: SessionMeta {
                                    seq_pos: 1,
                                    ..*meta
                                },
                                max_tokens: *max_tokens,
                            });
                        }
                        "reserve_silent" if meta.generation == 0 => {}
                        _ => replies.push(Frame::ReserveKv {
                            meta: *meta,
                            max_tokens: *max_tokens,
                        }),
                    }
                }
                Frame::Cancel { meta } => {
                    let active = admission.unwrap();
                    assert!(
                        active.attempt_id == meta.attempt_id
                            && active.generation == meta.generation
                            && active.stage_id == meta.stage_id
                    );
                    writeln!(trace, "cancel {}", meta.generation).unwrap();
                    break;
                }
                Frame::ForwardReq { meta, cut } | Frame::VerifyReq { meta, cut } => {
                    let active = admission.unwrap();
                    assert!(
                        active.attempt_id == meta.attempt_id
                            && active.generation == meta.generation
                            && active.stage_id == meta.stage_id
                    );
                    let audit = matches!(*frame, Frame::VerifyReq { .. });
                    let expect_audit = if index < SPARE {
                        index % 2 == 1
                    } else {
                        fault == "replace_audit" || meta.generation <= u32::from(retry_witness)
                    };
                    assert_eq!(audit, expect_audit);
                    writeln!(trace, "row {} {}", meta.generation, meta.seq_pos).unwrap();
                    if fault == "first_drops_replay" && meta.generation == 0 && meta.seq_pos == 2 {
                        continue 'connections;
                    }
                    let inject = meta.generation == 0 && meta.seq_pos == FAULT_POSITION;
                    if inject && fault == "kill" {
                        std::process::exit(17);
                    }
                    if inject && fault == "drop" {
                        continue 'connections;
                    }
                    let replay = meta.generation == 1 && meta.seq_pos == 2;
                    if (inject && fault == "crash_client") || (replay && fault == "hold_replay") {
                        // Hold the response until the parent kills the client.
                        // Reading again observes EOF without a graceful Cancel.
                        writeln!(trace, "held").unwrap();
                        continue;
                    }
                    if inject && fault == "silent" {
                        thread::sleep(Duration::from_secs(20));
                        continue 'connections;
                    }
                    let mut outputs = stage.forward(cut, meta.seq_pos);
                    if meta.seq_pos == FAULT_POSITION {
                        match fault.as_str() {
                            "tamper" => outputs[0].hidden_states.data[0] ^= 1,
                            "conflict" => outputs[0].hidden_states.data[0] ^= 2,
                            "dtype" => {
                                outputs[0].hidden_states.dtype = DType::BF16;
                                outputs[0].hidden_states.data.truncate(32);
                            }
                            "shape" => {
                                outputs[0].hidden_states.shape[2] = 32;
                                outputs[0].hidden_states.data.resize(128, 0);
                            }
                            "logits" => {
                                outputs[0].logits_out = Some(pu_proto::LogitsOut::Dense(
                                    pu_proto::TensorCut {
                                        dtype: DType::FP32,
                                        shape: vec![1, 1, 1],
                                        data: 0f32.to_le_bytes().to_vec(),
                                    },
                                ));
                            }
                            "moe" => {
                                outputs[0].moe_expert_ids = Some(pu_proto::TensorCut {
                                    dtype: DType::Int32,
                                    shape: vec![1, 1, 2],
                                    data: [0u32, 1].iter().flat_map(|v| v.to_le_bytes()).collect(),
                                });
                                outputs[0].moe_router_weights = Some(pu_proto::TensorCut {
                                    dtype: DType::FP32,
                                    shape: vec![1, 1, 2],
                                    data: [0.5f32, 0.5].iter().flat_map(|v| v.to_le_bytes()).collect(),
                                });
                            }
                            "pos_dtype" => {
                                outputs[0].position_ids.dtype = DType::Uint8;
                                outputs[0].position_ids.shape = vec![1, 4];
                            }
                            "anchor" => outputs[0].kv_anchor[7] ^= 1,
                            "wrong_msg" => replies.push(Frame::Cancel { meta: *meta }),
                            _ => (),
                        }
                    }
                    if replay && fault == "replay_bit" {
                        outputs.last_mut().unwrap().hidden_states.data[0] ^= 1;
                    }
                    if fault == "nan" && meta.seq_pos == FAULT_POSITION {
                        outputs[0].hidden_states.data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
                    }
                    if inject && fault == "wrong_position" {
                        outputs[0].position_ids.data[0] ^= 1;
                    }
                    if fault == "fork" && meta.generation == 1 && meta.seq_pos + 1 == FAULT_POSITION
                    {
                        outputs[0].kv_anchor[0] ^= 1;
                    }
                    if fault == "late" && meta.seq_pos == 0 && meta.generation == 1 {
                        let old = u64::from_le_bytes(read(&mut input));
                        assert!(old != meta.attempt_id);
                        // Even rebinding a poisoned old response to the new
                        // authenticated stream must not reach verification.
                        for stale_meta in [
                            SessionMeta {
                                attempt_id: old,
                                generation: 0,
                                ..*meta
                            },
                            SessionMeta {
                                attempt_id: old,
                                ..*meta
                            },
                            SessionMeta {
                                generation: 0,
                                ..*meta
                            },
                            SessionMeta {
                                deadline_ms: 1,
                                ..*meta
                            },
                            SessionMeta {
                                seq_pos: 1,
                                ..*meta
                            },
                            SessionMeta {
                                stage_id: span.end,
                                ..*meta
                            },
                        ] {
                            let mut stale = Stage::new(span.clone()).forward(cut, 0).remove(0);
                            stale.hidden_states.data[0] ^= 1;
                            replies.push(Frame::ForwardResp {
                                meta: stale_meta,
                                cut: stale,
                            });
                        }
                        writeln!(trace, "late").unwrap();
                    }
                    if fault == "stale_future" && meta.generation == 1 && meta.seq_pos == 0 {
                        fn dup(t: &pu_proto::TensorCut) -> pu_proto::TensorCut {
                            pu_proto::TensorCut {
                                dtype: t.dtype,
                                shape: t.shape.clone(),
                                data: t.data.clone(),
                            }
                        }
                        let o = &outputs[0];
                        let mut stale = pu_proto::Cut {
                            hidden_states: dup(&o.hidden_states),
                            position_ids: dup(&o.position_ids),
                            moe_expert_ids: o.moe_expert_ids.as_ref().map(dup),
                            moe_router_weights: o.moe_router_weights.as_ref().map(dup),
                            draft_mask: o.draft_mask.as_ref().map(dup),
                            kv_anchor: o.kv_anchor,
                            logits_out: None,
                        };
                        stale.hidden_states.data[0] ^= 1;
                        let mut stale_meta = *meta;
                        stale_meta.generation = meta.generation + 1;
                        stale_meta.attempt_id = meta.attempt_id.wrapping_add(1);
                        stale_meta.deadline_ms = u64::MAX;
                        replies.push(if audit {
                            Frame::VerifyResp {
                                meta: stale_meta,
                                cut: stale,
                            }
                        } else {
                            Frame::ForwardResp {
                                meta: stale_meta,
                                cut: stale,
                            }
                        });
                    }
                    for (layer, cut) in span.clone().zip(outputs) {
                        let meta = SessionMeta {
                            stage_id: layer,
                            ..*meta
                        };
                        replies.push(if audit {
                            Frame::VerifyResp { meta, cut }
                        } else {
                            Frame::ForwardResp { meta, cut }
                        });
                    }
                }
                _ => panic!("unexpected operation"),
            }
            drop(frame);
            for reply in replies {
                if conn.write_frame(&reply).is_err() {
                    continue 'connections;
                }
            }
        }
    }
}

pub struct Farm {
    pub workers: Vec<Process>,
    pub dir: tempfile::TempDir,
    addresses: Vec<OnionV3Addr>,
    backend: Arc<CTorBackend>,
    client: NodeIdentity,
    proxy: Option<Proxy>,
}
impl Farm {
    pub fn new(middle: &str, spare: &str, live: bool) -> Self {
        let audit = if spare == "fork" { "fork" } else { "" };
        Self::with_faults(middle, audit, spare, live)
    }

    pub fn faulty_auditor(fault: &str) -> Self {
        Self::with_faults("", fault, "replace_audit", false)
    }

    pub fn with_faults(middle: &str, audit: &str, spare: &str, live: bool) -> Self {
        Self::with_standbys(middle, audit, &[spare], live)
    }

    pub fn with_standbys(middle: &str, audit: &str, spares: &[&str], live: bool) -> Self {
        let mut proxy = (!live).then(Proxy::new);
        let (socks, control, port) = if let Some(ref p) = proxy {
            let (s, c) = p.endpoints();
            (s, c, p.control_port())
        } else {
            let c = env::var("PU_NET_TEST_CONTROL").unwrap();
            (
                env::var("PU_NET_TEST_SOCKS").unwrap().parse().unwrap(),
                c.parse().unwrap(),
                c.parse::<std::net::SocketAddr>().unwrap().port(),
            )
        };
        let cfg = TorConfig::new(socks, control, GuardPolicy::PolicyA).unwrap();
        let backend = if live {
            let path = PathBuf::from(env::var_os("PU_NET_TEST_COOKIE").unwrap());
            let backend = CTorBackend::from_cookie_file(cfg, &path).unwrap();
            assert!(backend.circuit_established().unwrap());
            backend
        } else {
            CTorBackend::new(cfg, &[0; 32])
        };
        let client = NodeIdentity::generate().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let mut workers = vec![];
        let mut addresses = vec![];
        for i in 0..SPARE + spares.len() {
            let mut seed = [0; 32];
            getrandom::fill(&mut seed).unwrap();
            let address = NodeIdentity::from_seed(&seed).onion_addr(PORT).unwrap();
            let trace = dir.path().join(i.to_string());
            let mut cmd = Command::new(env::current_exe().unwrap());
            if !live {
                cmd.env_remove("PU_NET_TEST_COOKIE");
            }
            let mut child = Process(
                cmd.args(["--exact", "multi_process_transformer_over_tor"])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::null())
                    .env_remove("PU_NET_TEST_CONTROL")
                    .env_remove("PU_NET_TEST_SOCKS")
                    .env("PU_CLIENT_WORKER", i.to_string())
                    .env("PU_CLIENT_TRACE", &trace)
                    .env(
                        "PU_CLIENT_FAULT",
                        match i {
                            MIDDLE => middle,
                            index if index >= SPARE => spares[index - SPARE],
                            index if index == MIDDLE + 1 => audit,
                            _ => "",
                        },
                    )
                    .spawn()
                    .unwrap(),
            );
            let pipe = child.0.stdin.as_mut().unwrap();
            pipe.write_all(&seed).unwrap();
            pipe.write_all(&client.public_key()).unwrap();
            pipe.write_all(&port.to_le_bytes()).unwrap();
            if let Some(p) = &mut proxy {
                p.register(address.clone());
            }
            let start = Instant::now();
            while !trace.exists() {
                assert!(
                    child.0.try_wait().unwrap().is_none()
                        && start.elapsed() < Duration::from_secs(10),
                    "donor startup failed"
                );
                thread::sleep(Duration::from_millis(2));
            }
            workers.push(child);
            addresses.push(address);
        }
        if let Some(p) = &mut proxy {
            p.run();
        }
        let farm = Self {
            dir,
            workers,
            addresses,
            client,
            backend: Arc::new(backend),
            proxy,
        };
        if live {
            farm.wait_for_descriptors();
        }
        farm
    }

    fn wait_for_descriptors(&self) {
        // Probe publication only; no inference metadata or reusable credentials.
        let dialer = TorDialer::new(self.backend.clone(), self.client.clone());
        for address in &self.addresses {
            let start = Instant::now();
            loop {
                let mut nonce = [0; 16];
                getrandom::fill(&mut nonce).unwrap();
                let cred = IsolationCred::new(nonce, StreamRole::Control, 0).unwrap();
                match dialer.dial_peer(
                    address,
                    &address.ed25519_pubkey(),
                    &cred,
                    FrameLimits::default(),
                ) {
                    Err(NetError::SocksProtocol) if start.elapsed() < Duration::from_secs(120) => {
                        thread::sleep(Duration::from_secs(2))
                    }
                    result => {
                        drop(result.unwrap());
                        break;
                    }
                }
            }
        }
    }
    pub fn trace(&self, i: usize) -> String {
        fs::read_to_string(self.dir.path().join(i.to_string())).unwrap()
    }
    pub fn journal(&self) -> PathBuf {
        self.dir.path().join("journal")
    }
    pub fn spawn_client(&self, test: &str) -> Process {
        let proxy = self.proxy.as_ref().unwrap();
        self.client.save(&self.dir.path().join("identity")).unwrap();
        let mut child = Process(
            Command::new(env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env("PU_CLIENT_CHILD", self.dir.path())
                .stdin(Stdio::piped())
                .stdout(File::create(self.dir.path().join("stdout")).unwrap())
                .stderr(File::create(self.dir.path().join("stderr")).unwrap())
                .spawn()
                .unwrap(),
        );
        let mut pipe = child.0.stdin.take().unwrap();
        pipe.write_all(&proxy.socks_port().to_le_bytes()).unwrap();
        pipe.write_all(&proxy.control_port().to_le_bytes()).unwrap();
        for addr in &self.addresses {
            pipe.write_all(&addr.ed25519_pubkey()).unwrap();
        }
        child
    }

    pub fn check_client_output(&self, prompt: &str, seed: &[u8; 32]) {
        for log in ["stdout", "stderr"] {
            let output = fs::read(self.dir.path().join(log)).unwrap();
            let absent = |marker: &[u8]| !output.windows(marker.len()).any(|w| w == marker);
            assert!(absent(prompt.as_bytes()) && absent(seed));
            assert!(absent(format!("{seed:?}").as_bytes()));
            assert!(absent(format!("{:?}", prompt.as_bytes()).as_bytes()));
            assert!(absent(&self.client.public_key()));
            for address in &self.addresses {
                assert!(absent(address.hostname().as_bytes()));
                assert!(absent(&address.ed25519_pubkey()));
            }
        }
    }

    #[allow(dead_code)]
    pub fn backend(&self) -> Arc<CTorBackend> {
        self.backend.clone()
    }
    #[allow(dead_code)]
    pub fn client(&self) -> NodeIdentity {
        self.client.clone()
    }
    #[allow(dead_code)]
    pub fn addresses(&self) -> &[OnionV3Addr] {
        &self.addresses
    }
    pub fn plan(&self) -> Plan<ClientModel> {
        let dialer = TorDialer::new(self.backend.clone(), self.client.clone());
        let timeout = if self.proxy.is_some() {
            Duration::from_millis(900)
        } else {
            Duration::from_secs(30)
        };
        test_plan(&self.addresses, dialer, timeout)
    }
}

pub fn child_plan(dir: &std::path::Path) -> Plan<ClientModel> {
    let mut pipe = io::stdin().lock();
    let mut endpoint = || LoopbackProxyAddr::new(u16::from_le_bytes(read(&mut pipe))).unwrap();
    let cfg = TorConfig::new(endpoint(), endpoint(), GuardPolicy::PolicyA).unwrap();
    let backend = CTorBackend::new(cfg, &[0; 32]);
    let key = dir.join("identity");
    let client = NodeIdentity::load(&key).unwrap();
    fs::remove_file(key).unwrap();
    let addresses = (0..=SPARE)
        .map(|_| OnionV3Addr::from_public_key(read(&mut pipe), PORT).unwrap())
        .collect::<Vec<_>>();
    test_plan(
        &addresses,
        TorDialer::new(Arc::new(backend), client),
        Duration::from_secs(30),
    )
}

fn test_plan(
    addresses: &[OnionV3Addr],
    dialer: TorDialer,
    rpc_timeout: Duration,
) -> Plan<ClientModel> {
    let donor = |i: usize| Donor {
        address: addresses[i].clone(),
        class: ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: DType::FP32,
            weight_quant: WeightQuant::None,
            kernel_abi_version: 1,
            deterministic_flags: 1,
        },
        storage_bytes: 1 << 20,
        available_memory: 1 << 20,
    };
    let stages = SPANS
        .into_iter()
        .enumerate()
        .map(|(i, layers)| StagePool {
            layers,
            primary: donor(2 * i),
            verifier: donor(2 * i + 1),
            standbys: if i == 1 {
                (SPARE..addresses.len()).map(donor).collect()
            } else {
                vec![]
            },
        })
        .collect();
    Plan {
        model: ClientModel::new(),
        stages,
        tier: Tier::NetworkAnonymous,
        dialer,
        rpc_timeout,
    }
}

pub fn real_control() {
    let dir = tempfile::tempdir().unwrap();
    let (socks, control) = (proxy::local(), proxy::local());
    let config = TorConfig::new(
        proxy::endpoint(&socks),
        proxy::endpoint(&control),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    drop((socks, control));
    let cookie = dir.path().join("control_auth_cookie");
    let tor = Command::new("tor")
        .args(["-f", "-", "--DisableNetwork", "1", "--DataDirectory"])
        .arg(dir.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn();
    if tor
        .as_ref()
        .is_err_and(|e| e.kind() == io::ErrorKind::NotFound)
    {
        return;
    }
    let mut tor = Process(tor.unwrap());
    tor.0
        .stdin
        .take()
        .unwrap()
        .write_all(config.torrc().as_bytes())
        .unwrap();
    let start = Instant::now();
    loop {
        if let Ok(backend) = CTorBackend::from_cookie_file(config, &cookie) {
            if let Ok(ready) = backend.circuit_established() {
                assert!(!ready);
                backend
                    .listen(NodeIdentity::generate().unwrap(), PORT)
                    .unwrap()
                    .shutdown()
                    .unwrap();
                return;
            }
        }
        assert!(tor.0.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(10));
        thread::sleep(Duration::from_millis(20));
    }
}

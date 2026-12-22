//! Test-only ControlPort and SOCKS relay. Neither accepts a caller-provided IP.
use super::*;

const COOKIE: [u8; 32] = [17; 32];
const PORT: u16 = 4443;
fn server() -> NodeIdentity {
    NodeIdentity::from_seed(&[3; 32])
}
fn client() -> NodeIdentity {
    NodeIdentity::from_seed(&[4; 32])
}
fn peer() -> OnionV3Addr {
    server().onion_addr(PORT).unwrap()
}

fn read_line(control: &mut BufReader<TcpStream>) -> String {
    let mut line = String::new();
    control.read_line(&mut line).unwrap();
    line
}

fn register(control: TcpListener) -> (BufReader<TcpStream>, SocketAddr) {
    let mut conn = BufReader::new(control.accept().unwrap().0);
    assert!(read_line(&mut conn) == format!("AUTHENTICATE {}\r\n", HEXLOWER.encode(&COOKIE)));
    conn.get_mut().write_all(b"250 OK\r\n").unwrap();
    let add = read_line(&mut conn);
    let prefix = format!(
        "ADD_ONION ED25519-V3:{} Port={PORT},",
        BASE64.encode(&*server().tor_secret())
    );
    let target = add
        .strip_prefix(&prefix)
        .unwrap()
        .strip_suffix("\r\n")
        .unwrap()
        .parse::<LoopbackProxyAddr>()
        .unwrap()
        .socket();
    write!(
        conn.get_mut(),
        "250-ServiceID={}\r\n250 OK\r\n",
        peer().service_id()
    )
    .unwrap();
    (conn, target)
}

fn read<const N: usize>(s: &mut TcpStream) -> [u8; N] {
    let mut buf = [0; N];
    s.read_exact(&mut buf).unwrap();
    buf
}

fn relay(mut inbound: TcpStream, mut outbound: TcpStream) {
    let _ = io::copy(&mut inbound, &mut outbound);
    let _ = outbound.shutdown(Shutdown::Write);
}

fn route(mut socket: TcpStream, target: SocketAddr) -> ([u8; 67], JoinHandle<()>) {
    assert_eq!(read::<3>(&mut socket), [5, 1, 2]);
    socket.write_all(&[5, 2]).unwrap();
    let auth = read::<67>(&mut socket);
    assert!(auth[..2] == [1, 32] && auth[34] == 32);
    assert!(auth[2..34]
        .iter()
        .chain(&auth[35..])
        .all(u8::is_ascii_hexdigit));
    socket.write_all(&[1, 0]).unwrap();
    let request = read::<5>(&mut socket);
    assert_eq!(request, [5, 1, 0, 3, 62]);
    assert!(read::<62>(&mut socket) == peer().hostname().as_bytes());
    assert_eq!(read::<2>(&mut socket), PORT.to_be_bytes());
    let onion = TcpStream::connect(target).unwrap();
    socket.write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap();
    let tx = socket.try_clone().unwrap();
    let rx = onion.try_clone().unwrap();
    let worker = thread::spawn(move || {
        let reverse = thread::spawn(move || relay(rx, tx));
        relay(socket, onion);
        reverse.join().unwrap();
    });
    (auth, worker)
}

struct Harness {
    backend: Arc<CTorBackend>,
    service: TorListener,
    worker: JoinHandle<Vec<[u8; 67]>>,
    proxy: u16,
}

impl Harness {
    fn new(count: usize) -> Self {
        let (socks, control) = (local(), local());
        let proxy = endpoint(&socks).socket().port();
        let backend = Arc::new(CTorBackend::new(config(&socks, &control), &COOKIE));
        let worker = thread::spawn(move || {
            let (mut conn, target) = register(control);
            let (auth, relays): (Vec<_>, Vec<_>) = (0..count)
                .map(|_| route(socks.accept().unwrap().0, target))
                .unzip();
            assert!(read_line(&mut conn) == format!("DEL_ONION {}\r\n", peer().service_id()));
            conn.get_mut().write_all(b"250 OK\r\n").unwrap();
            for relay in relays {
                relay.join().unwrap();
            }
            auth
        });
        let service = backend.listen(server(), PORT).unwrap();
        Self {
            backend,
            service,
            worker,
            proxy,
        }
    }

    fn dial(&self, limits: FrameLimits) -> Result<FramedPeerStream, NetError> {
        let cred = IsolationCred::new([1; 16], StreamRole::Control, 0).unwrap();
        TorDialer::new(self.backend.clone(), client()).dial_peer(
            &peer(),
            &server().public_key(),
            &cred,
            limits,
        )
    }

    fn finish(self) -> Vec<[u8; 67]> {
        self.service.shutdown().unwrap();
        self.worker.join().unwrap()
    }
}

#[test]
fn s1_wrong_server_or_client_key_never_returns_a_stream() {
    for malicious_server in [true, false] {
        let mut h = Harness::new(1);
        let mut expected = client().public_key();
        let other = NodeIdentity::from_seed(&[99; 32]);
        if malicious_server {
            // The proxy routed the onion to a different TLS endpoint.
            h.service.identity = other;
        } else {
            expected = other.public_key();
        }
        thread::scope(|scope| {
            let accept = scope.spawn(|| h.service.accept(&expected, FrameLimits::default()));
            let dial = h.dial(FrameLimits::default());
            let accepted = accept.join().unwrap();
            if malicious_server {
                assert!(matches!(dial, Err(NetError::PinnedKeyMismatch)));
                assert!(accepted.is_err());
            } else {
                assert!(matches!(accepted, Err(NetError::PinnedKeyMismatch)));
                assert!(matches!(
                    dial,
                    Err(NetError::TlsHandshake | NetError::PinnedKeyMismatch)
                ));
            }
        });
        h.finish();
    }
}

fn pair(
    client_limits: FrameLimits,
    server_limits: FrameLimits,
) -> (Harness, FramedPeerStream, FramedPeerStream) {
    let h = Harness::new(1);
    let (client, server) = thread::scope(|scope| {
        let accept = scope.spawn(|| h.service.accept(&client().public_key(), server_limits));
        (
            h.dial(client_limits).unwrap(),
            accept.join().unwrap().unwrap(),
        )
    });
    (h, client, server)
}

#[test]
fn inbound_limit_and_shared_quota_poison_stream_on_rejection() {
    for (limit, budget, expected) in [
        (15, 100, ProtoError::FrameTooLarge),
        (100, 15, ProtoError::QuotaExceeded),
    ] {
        let quota = Arc::new(SessionQuota::new(budget));
        let (h, mut tx, mut rx) = pair(
            FrameLimits::default(),
            FrameLimits::new(limit, quota.clone()).unwrap(),
        );
        tx.write_frame(&Frame::Hello { nonce: [1; 16] }).unwrap();
        assert_eq!(rx.read_frame().err(), Some(NetError::Frame(expected)));
        assert_eq!(rx.read_frame().err(), Some(NetError::Closed));
        assert_eq!(quota.remaining_bytes(), budget);
        drop((tx, rx));
        h.finish();
    }
}

#[test]
fn outbound_quota_nonce_binding_and_permit_release() {
    let quota = Arc::new(SessionQuota::new(16));
    let limits = FrameLimits::new(16, quota.clone()).unwrap();
    let (h, mut tx, mut rx) = pair(limits.clone(), limits);
    let hello = Frame::Hello { nonce: [1; 16] };
    assert_eq!(
        tx.write_frame(&Frame::Hello { nonce: [2; 16] }),
        Err(NetError::IsolationReuse)
    );
    assert_eq!(
        tx.write_frame(&tensor_frame([1; 16], false)),
        Err(NetError::Frame(ProtoError::FrameTooLarge))
    );
    let held = quota.try_reserve(1).unwrap();
    assert_eq!(
        tx.write_frame(&hello),
        Err(NetError::Frame(ProtoError::QuotaExceeded))
    );
    drop(held);
    tx.write_frame(&hello).unwrap();
    let received = rx.read_frame().unwrap();
    assert!(*received == hello);
    assert_eq!(quota.remaining_bytes(), 0);
    drop(received);
    assert_eq!(quota.remaining_bytes(), 16);
    assert_eq!(
        rx.write_frame(&Frame::Hello { nonce: [2; 16] }),
        Err(NetError::IsolationReuse)
    );
    drop((tx, rx));
    h.finish();
}

#[test]
fn cancellation_interrupts_blocked_read_and_discards_channel() {
    let (h, mut tx, rx) = pair(FrameLimits::default(), FrameLimits::default());
    let cancel = tx.cancel_handle().unwrap();
    let read = thread::spawn(move || {
        assert!(tx.read_frame().is_err());
        assert_eq!(tx.read_frame().err(), Some(NetError::Closed));
    });
    thread::sleep(Duration::from_millis(20));
    cancel.cancel();
    read.join().unwrap();
    drop(rx);
    h.finish();
}

fn tensor_frame(nonce: [u8; 16], response: bool) -> Frame {
    let meta = SessionMeta {
        session_nonce: nonce,
        attempt_id: 2,
        generation: 3,
        stage_id: 4,
        seq_pos: 5,
        deadline_ms: u64::MAX,
    };
    let shape = vec![1, 4, 32768];
    let hidden = if response { -0.5f32 } else { 0.25f32 };
    let cut = Cut {
        hidden_states: TensorCut {
            dtype: DType::FP32,
            data: hidden
                .to_le_bytes()
                .repeat(shape.iter().product::<u32>() as usize),
            shape,
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 4],
            data: (5i32..9).flat_map(i32::to_le_bytes).collect(),
        },
        moe_expert_ids: Some(TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 4, 32],
            data: (0i32..32)
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>()
                .repeat(4),
        }),
        moe_router_weights: Some(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 4, 32],
            data: (1f32 / 32.).to_le_bytes().repeat(128),
        }),
        draft_mask: None,
        kv_anchor: [9; 32],
        logits_out: None,
    };
    if response {
        Frame::ForwardResp { meta, cut }
    } else {
        Frame::ForwardReq { meta, cut }
    }
}

#[test]
fn variable_cuts_and_shards_preserve_wire_bytes_and_quota() {
    let quota = Arc::new(SessionQuota::new(1 << 20));
    let limits = FrameLimits::new(1 << 20, quota.clone())
        .unwrap()
        .with_chunk_bytes(4096)
        .unwrap();
    let (h, mut tx, mut rx) = pair(limits.clone(), limits);
    for dtype in [DType::Int4B32, DType::Fp8B32, DType::BF16] {
        let Frame::ForwardReq { meta, mut cut } = tensor_frame([1; 16], false) else {
            unreachable!()
        };
        let state = &mut cut.hidden_states;
        state.dtype = dtype;
        state
            .data
            .resize(dtype.expected_bytes(&state.shape).unwrap(), 0);
        cut.draft_mask = Some(TensorCut {
            dtype: DType::Uint8,
            shape: vec![1, 5],
            data: vec![1, 1, 0, 0, 0],
        });
        cut.logits_out = Some(pu_proto::LogitsOut::TopK {
            indices: TensorCut {
                dtype: DType::Int32,
                shape: vec![1, 1, 2],
                data: [1i32, 2].into_iter().flat_map(i32::to_le_bytes).collect(),
            },
            values: TensorCut {
                dtype: DType::FP32,
                shape: vec![1, 1, 2],
                data: [0.9f32, 0.1]
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            },
        });
        let frame = Frame::VerifyResp { meta, cut };
        tx.write_frame(&frame).unwrap();
        let received = rx.read_frame().unwrap();
        assert!(*received == frame);
        assert_eq!(
            quota.remaining_bytes(),
            (1 << 20) - (frame.encode().unwrap().len() - pu_proto::FrameHeader::SIZE)
        );
    }
    let shard = Frame::ShardFetch {
        shard_digest: [6; 32],
        offset: 17,
        data: vec![23; TOR_MAX_FLOW_CHUNK_PAYLOAD + 1],
    };
    tx.write_frame(&shard).unwrap();
    assert!(*rx.read_frame().unwrap() == shard);
    assert_eq!(quota.remaining_bytes(), 1 << 20);
    drop((tx, rx));
    h.finish();
}

fn client_exchange(dialer: TorDialer, service: &OnionV3Addr, live: bool) {
    let mut streams = Vec::new();
    let start = Instant::now();
    for (nonce, role, q) in [
        (1, StreamRole::Control, 1),
        (1, StreamRole::Activation, 2),
        (2, StreamRole::Control, 1),
    ] {
        let group = loop {
            let result = dialer.dial_striped(
                service,
                [nonce; 16],
                role,
                Striping::new(q, 1).unwrap(),
                FrameLimits::default(),
            );
            // A real HSDir needs time to publish a fresh descriptor. Retry only
            // initial SOCKS refusal, never a failed authentication or TLS pin.
            if live
                && streams.is_empty()
                && matches!(result, Err(NetError::SocksProtocol))
                && start.elapsed() < Duration::from_secs(120)
            {
                thread::sleep(Duration::from_secs(3));
                continue;
            }
            break result.unwrap();
        };
        streams.extend(group.into_iter().map(|s| ([nonce; 16], s)));
    }
    for (nonce, mut stream) in streams {
        let hello = Frame::Hello { nonce };
        stream.write_frame(&hello).unwrap();
        assert!(*stream.read_frame().unwrap() == hello);
        stream.write_frame(&tensor_frame(nonce, false)).unwrap();
        assert!(*stream.read_frame().unwrap() == tensor_frame(nonce, true));
        stream.shutdown().unwrap();
    }
}

fn server_exchange(service: &TorListener, proxy: LoopbackProxyAddr, live: bool) {
    let id = NodeIdentity::generate().unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "tests::harness::two_process_exchange"])
        .env_remove("PU_NET_TEST_COOKIE")
        .env_remove("PU_NET_TEST_SOCKS")
        .env_remove("PU_NET_TEST_CONTROL")
        .env("PU_NET_TEST_CHILD", if live { "live" } else { "mock" })
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // No addresses or credentials on the child command line or in its environment.
    let mut pipe = child.stdin.take().unwrap();
    pipe.write_all(id.0.as_bytes()).unwrap();
    pipe.write_all(&service.address().ed25519_pubkey()).unwrap();
    write!(pipe, "{}", proxy.socket()).unwrap();
    drop(pipe);
    let mut streams = Vec::new();
    service.listener.set_nonblocking(true).unwrap();
    let start = Instant::now();
    while streams.len() < 4 {
        match service.accept(&id.public_key(), FrameLimits::default()) {
            Ok(stream) => streams.push(stream),
            Err(NetError::TorUnavailable) => {
                assert!(
                    child.try_wait().unwrap().is_none(),
                    "client exited before exchange"
                );
                if start.elapsed() >= Duration::from_secs(if live { 240 } else { 10 }) {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!("timed out waiting for client");
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("{e}"),
        }
    }
    for (mut stream, byte) in streams.into_iter().zip([1, 1, 1, 2]) {
        let nonce = [byte; 16];
        let hello = Frame::Hello { nonce };
        assert!(*stream.read_frame().unwrap() == hello);
        stream.write_frame(&hello).unwrap();
        assert!(*stream.read_frame().unwrap() == tensor_frame(nonce, false));
        stream.write_frame(&tensor_frame(nonce, true)).unwrap();
        stream.shutdown().unwrap();
    }
    assert!(child.wait().unwrap().success());
}

#[test]
fn two_process_exchange() {
    if let Ok(mode) = std::env::var("PU_NET_TEST_CHILD") {
        let mut seed = zeroize::Zeroizing::new([0; 32]);
        let mut public = [0; 32];
        let mut address = String::new();
        let mut input = io::stdin().lock();
        input.read_exact(&mut *seed).unwrap();
        input.read_exact(&mut public).unwrap();
        input.read_to_string(&mut address).unwrap();
        let cfg = TorConfig::new(
            address.parse().unwrap(),
            endpoint(&local()),
            GuardPolicy::PolicyB,
        )
        .unwrap();
        let dialer = TorDialer::new(
            Arc::new(CTorBackend::new(cfg, &COOKIE)),
            NodeIdentity::from_seed(&seed),
        );
        client_exchange(
            dialer,
            &OnionV3Addr::from_public_key(public, PORT).unwrap(),
            mode == "live",
        );
        return;
    }
    let h = Harness::new(4);
    server_exchange(&h.service, LoopbackProxyAddr::new(h.proxy).unwrap(), false);
    let auth = h.finish();
    #[cfg(unix)]
    if let Some(path) = std::env::var_os("PU_NET_TEST_COOKIE") {
        let proxy = std::env::var("PU_NET_TEST_SOCKS").unwrap().parse().unwrap();
        let control = std::env::var("PU_NET_TEST_CONTROL")
            .unwrap()
            .parse()
            .unwrap();
        let cfg = TorConfig::new(proxy, control, GuardPolicy::PolicyA).unwrap();
        let backend = CTorBackend::from_cookie_file(cfg, path.as_ref()).unwrap();
        assert!(backend.circuit_established().unwrap());
        let service = backend
            .listen(NodeIdentity::generate().unwrap(), PORT)
            .unwrap();
        server_exchange(&service, proxy, true);
        service.shutdown().unwrap();
    }
    for (i, a) in auth.iter().enumerate() {
        assert!(!auth[..i].contains(a));
    }
    assert!(IsolationCred::from_parts(
        [1; 16],
        StreamRole::Control,
        0,
        &auth[0][2..34],
        &auth[0][35..]
    )
    .is_ok());
    for (nonce, role, slot) in [
        (2, StreamRole::Control, 0),
        (1, StreamRole::Dht, 0),
        (1, StreamRole::Control, 1),
    ] {
        assert!(matches!(
            IsolationCred::from_parts([nonce; 16], role, slot, &auth[0][2..34], &auth[0][35..]),
            Err(NetError::IsolationReuse)
        ));
    }
}

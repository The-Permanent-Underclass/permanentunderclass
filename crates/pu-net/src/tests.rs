use super::*;
use data_encoding::{BASE32_NOPAD, BASE64, HEXLOWER};
use pu_proto::{
    tor_cell::{TOR_MAX_FLOW_CHUNK_CELLS, TOR_MAX_FLOW_CHUNK_PAYLOAD},
    Cut, DType, Frame, ProtoError, SessionMeta, SessionQuota, TensorCut,
};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    process::Command,
    sync::Arc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

mod harness;

fn local() -> TcpListener {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap()
}
fn endpoint(listener: &TcpListener) -> LoopbackProxyAddr {
    listener.local_addr().unwrap().try_into().unwrap()
}
fn config(socks: &TcpListener, control: &TcpListener) -> TorConfig {
    TorConfig::new(endpoint(socks), endpoint(control), GuardPolicy::PolicyA).unwrap()
}

#[cfg(unix)]
#[test]
fn live_c_tor_cookie_status_add_and_del_onion() {
    use std::os::unix::fs::PermissionsExt;
    match Command::new("tor").arg("--version").output() {
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            eprintln!("Skipping C-Tor integration: tor not installed in PATH");
            return;
        }
        result => assert!(result.unwrap().status.success()),
    }
    let dir = tempfile::tempdir().unwrap();
    std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    let cfg = config(&local(), &local());
    // Exercise a real supervised daemon without contacting the public network.
    let backend = CTorBackend::launch(cfg, dir.path(), true).unwrap();
    assert!(!backend.circuit_established().unwrap());
    let identity = NodeIdentity::generate().unwrap();
    let service = backend.listen(identity.clone(), 443).unwrap();
    assert!(service.address().ed25519_pubkey() == identity.public_key());
    assert!(matches!(
        backend.listen(identity.clone(), 443),
        Err(NetError::ControlProtocol)
    ));
    service.shutdown().unwrap();
    backend.listen(identity, 443).unwrap().shutdown().unwrap();
}

#[test]
fn s1_dead_socks_and_control_fail_immediately() {
    let cfg = config(&local(), &local());
    let backend = Arc::new(CTorBackend::new(cfg, &[1; 32]));
    let id = NodeIdentity::generate().unwrap();
    let dialer = TorDialer::new(backend.clone(), id.clone());
    let iso = IsolationCred::new([1; 16], StreamRole::Control, 0).unwrap();
    let start = Instant::now();
    assert!(matches!(
        dialer.dial_peer(
            &id.onion_addr(443).unwrap(),
            &id.public_key(),
            &iso,
            FrameLimits::default()
        ),
        Err(NetError::TorUnavailable)
    ));
    assert_eq!(backend.circuit_established(), Err(NetError::TorUnavailable));
    assert!(matches!(
        backend.listen(id, 443),
        Err(NetError::TorUnavailable)
    ));
    assert!(start.elapsed() < Duration::from_secs(2));
}

#[test]
fn s1_socks_rejects_no_auth_bad_auth_and_invalid_connect_reply() {
    for (method, auth, expected) in [
        ([5, 0], [1, 0], NetError::MissingStreamIsolation),
        ([5, 255], [1, 0], NetError::MissingStreamIsolation),
        ([5, 2], [1, 1], NetError::MissingStreamIsolation),
        ([5, 2], [1, 0], NetError::SocksProtocol),
    ] {
        let socks = local();
        let backend = Arc::new(CTorBackend::new(config(&socks, &local()), &[1; 32]));
        let worker = thread::spawn(move || {
            let mut tcp = socks.accept().unwrap().0;
            tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let mut greeting = [0; 3];
            tcp.read_exact(&mut greeting).unwrap();
            assert_eq!(greeting, [5, 1, 2]);
            tcp.write_all(&method).unwrap();
            if method == [5, 2] {
                tcp.read_exact(&mut [0; 67]).unwrap();
                tcp.write_all(&auth).unwrap();
                if auth == [1, 0] {
                    tcp.read_exact(&mut [0; 69]).unwrap();
                    tcp.write_all(&[5, 0, 1, 1]).unwrap();
                }
            }
            assert_eq!(tcp.read(&mut [0]).unwrap(), 0);
        });
        let id = NodeIdentity::generate().unwrap();
        let dialer = TorDialer::new(backend, id.clone());
        let iso = IsolationCred::new([1; 16], StreamRole::Activation, 0).unwrap();
        assert_eq!(
            dialer
                .dial_peer(
                    &id.onion_addr(443).unwrap(),
                    &id.public_key(),
                    &iso,
                    FrameLimits::default()
                )
                .err(),
            Some(expected)
        );
        worker.join().unwrap();
    }
}

#[test]
fn control_rejects_errors_truncation_overlong_lines_and_wrong_service_id() {
    for (auth, add, response) in [
        (false, false, "515 Authentication failed\r\n"),
        (false, false, "250 OK\n"),
        (false, false, "250 OK"),
        (
            true,
            false,
            "250-status/circuit-established=2\r\n250 OK\r\n",
        ),
        (
            true,
            false,
            "250-status/circuit-established=1\r\n551 Error\r\n",
        ),
        (true, false, &"a".repeat(129)),
        (true, true, "250-ServiceID=incorrect\r\n250 OK\r\n"),
        (true, true, "551 ADD_ONION failed\r\n"),
    ] {
        let control = local();
        let backend = CTorBackend::new(config(&local(), &control), &[1; 32]);
        thread::scope(|scope| {
            scope.spawn(|| {
                let mut conn = BufReader::new(control.accept().unwrap().0);
                conn.read_line(&mut String::new()).unwrap();
                if auth {
                    conn.get_mut().write_all(b"250 OK\r\n").unwrap();
                    conn.read_line(&mut String::new()).unwrap();
                }
                conn.get_mut().write_all(response.as_bytes()).unwrap();
            });
            let error = if add {
                backend.listen(NodeIdentity::generate().unwrap(), 443).err()
            } else {
                backend.circuit_established().err()
            };
            assert_eq!(error, Some(NetError::ControlProtocol));
        });
    }
}

#[test]
fn address_checksum_version_and_peer_id() {
    let id = NodeIdentity::from_seed(&[7; 32]);
    let addr = id.onion_addr(65535).unwrap();
    let text = addr.to_string();
    assert!(text.to_ascii_uppercase().parse::<OnionV3Addr>().unwrap() == addr);
    assert!(addr.ed25519_pubkey() == id.public_key());
    let mut raw = BASE32_NOPAD
        .decode(text[..56].to_ascii_uppercase().as_bytes())
        .unwrap();
    assert!(raw[..32] == id.public_key());
    for i in 0..35 {
        raw[i] ^= 1;
        assert!(format!("{}.onion:443", BASE32_NOPAD.encode(&raw))
            .parse::<OnionV3Addr>()
            .is_err());
        raw[i] ^= 1;
    }
    let mut input = b"pu-peer-id-v1".to_vec();
    input.extend_from_slice(&id.public_key());
    assert!(id.peer_id() == *blake3::hash(&input).as_bytes());
    assert!(id.onion_addr(0).is_err());
}

#[cfg(unix)]
#[test]
fn key_file_hygiene() {
    use std::{
        fs,
        os::unix::fs::{symlink, PermissionsExt},
    };
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("identity");
    let id = NodeIdentity::generate().unwrap();
    id.save(&path).unwrap();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(NodeIdentity::load(&path).unwrap().public_key() == id.public_key());
    assert!(id.save(&path).is_err());
    let link = dir.path().join("link");
    symlink(&path, &link).unwrap();
    assert!(NodeIdentity::load(&link).is_err());
    assert!(id.save(&link).is_err());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(NodeIdentity::load(&path).is_err());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    fs::write(&path, [1; 33]).unwrap();
    assert!(NodeIdentity::load(&path).is_err());
}

#[test]
fn torrc_and_stripe_bounds() {
    let s = LoopbackProxyAddr::new(9050).unwrap();
    let c = LoopbackProxyAddr::new(9051).unwrap();
    assert!(TorConfig::new(c, c, GuardPolicy::PolicyA).is_err());
    for (policy, guards) in [(GuardPolicy::PolicyA, 1), (GuardPolicy::PolicyB, 2)] {
        let rc = TorConfig::new(s, c, policy).unwrap().torrc();
        for option in [
            "SafeLogging 1",
            "ClientOnly 1",
            "ExitRelay 0",
            "ExitPolicy reject *:*",
            "DNSPort 0",
            "AutomapHostsOnResolve 0",
            "SocksPort 127.0.0.1:9050 IsolateSOCKSAuth OnionTrafficOnly",
            "ControlPort 127.0.0.1:9051",
            "CookieAuthentication 1",
            &format!("NumEntryGuards {guards}"),
        ] {
            assert!(rc.lines().any(|line| line == option));
        }
    }
    assert_eq!(
        Striping::new(4, 2)
            .unwrap()
            .circuit_slots()
            .collect::<Vec<_>>(),
        [0, 0, 1, 1, 2, 2, 3, 3]
    );
    for (q, s) in [(0, 1), (5, 1), (1, 0), (1, 3)] {
        assert!(Striping::new(q, s).is_err());
    }
    assert_eq!(
        (TOR_MAX_FLOW_CHUNK_CELLS, TOR_MAX_FLOW_CHUNK_PAYLOAD),
        (480, 239_024)
    );
    for size in [0, 239_025, usize::MAX] {
        assert!(FrameLimits::default().with_chunk_bytes(size).is_err());
    }
    assert!(IsolationCred::new([0; 16], StreamRole::Control, 4).is_err());
}

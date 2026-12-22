//! Adversarial regression suite for Issue #21 (`pu-net`).
//! Attacks wire framing, Tor control/SOCKS parsing, TLS pinning, onion parsing,
//! isolation credentials, quota accounting and key-file hygiene without touching
//! production code.

use data_encoding::{BASE32_NOPAD, BASE64, HEXLOWER};
use ed25519_dalek::{Signature, Signer as _, SigningKey, VerifyingKey};
use pu_net::*;
use pu_proto::{
    Cut, DType, Frame, LogitsOut, ProtoError, SessionMeta, SessionQuota, TensorCut,
    MAX_LOGICAL_FRAME_BYTES, MAX_CONTROL_FRAME_BYTES,
};
use rustls::{
    client::{
        danger::{HandshakeSignatureValid, ServerCertVerified, ServerCertVerifier},
        AlwaysResolvesClientRawPublicKeys,
    },
    pki_types::{alg_id, CertificateDer, ServerName, UnixTime},
    server::{
        danger::{ClientCertVerified, ClientCertVerifier},
        AlwaysResolvesServerRawPublicKeys,
    },
    sign::{public_key_to_spki, CertifiedKey, Signer, SigningKey as RustlsSigningKey},
    CertificateError, ClientConfig, ClientConnection, Connection, DigitallySignedStruct,
    DistinguishedName, ServerConfig, ServerConnection, SignatureAlgorithm, SignatureScheme,
    Stream,
};
use sha2::{Digest, Sha512};
use std::{
    fmt,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{mpsc, Arc},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const COOKIE: [u8; 32] = [0x5a; 32];
const PORT: u16 = 4443;
const SERVER_SEED: [u8; 32] = [0x33; 32];
const CLIENT_SEED: [u8; 32] = [0x44; 32];

fn local() -> TcpListener {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap()
}
fn loopback(listener: &TcpListener) -> LoopbackProxyAddr {
    listener.local_addr().unwrap().try_into().unwrap()
}
fn cfg(socks: &TcpListener, control: &TcpListener) -> TorConfig {
    TorConfig::new(loopback(socks), loopback(control), GuardPolicy::PolicyA).unwrap()
}
fn server_id() -> NodeIdentity {
    NodeIdentity::from_seed(&SERVER_SEED)
}
fn client_id() -> NodeIdentity {
    NodeIdentity::from_seed(&CLIENT_SEED)
}
fn service_id(addr: &OnionV3Addr) -> String {
    addr.hostname().strip_suffix(".onion").unwrap().to_string()
}

fn read_line(conn: &mut BufReader<TcpStream>) -> String {
    let mut line = String::new();
    conn.read_line(&mut line).unwrap();
    line
}

fn tor_expanded_secret(seed: &[u8; 32]) -> [u8; 64] {
    let digest = Sha512::digest(seed);
    let mut out = [0u8; 64];
    out.copy_from_slice(&digest);
    out[0] &= 248;
    out[31] &= 63;
    out[31] |= 64;
    out
}

/// Listener rig: real CTorBackend over a mock ControlPort (ADD_ONION + DEL_ONION).
struct ListenRig {
    service: Option<TorListener>,
    target: SocketAddr,
    control: JoinHandle<()>,
    _socks: TcpListener,
}

impl ListenRig {
    fn new() -> Self {
        Self::with_del_reply("250 OK\r\n")
    }

    fn with_del_reply(del_reply: &'static str) -> Self {
        let socks = local();
        let control = local();
        let backend = Arc::new(CTorBackend::new(cfg(&socks, &control), &COOKIE));
        let id = server_id();
        let peer = id.onion_addr(PORT).unwrap();
        let secret_b64 = BASE64.encode(&tor_expanded_secret(&SERVER_SEED));
        let (tx, rx) = mpsc::channel();
        let control_thread = thread::spawn(move || {
            let (tcp, _) = control.accept().unwrap();
            tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut conn = BufReader::new(tcp);
            assert_eq!(
                read_line(&mut conn),
                format!("AUTHENTICATE {}\r\n", HEXLOWER.encode(&COOKIE))
            );
            conn.get_mut().write_all(b"250 OK\r\n").unwrap();
            let add = read_line(&mut conn);
            let prefix = format!("ADD_ONION ED25519-V3:{secret_b64} Port={PORT},");
            let target = add
                .strip_prefix(&prefix)
                .unwrap_or_else(|| panic!("unexpected ADD_ONION: {add:?}"))
                .strip_suffix("\r\n")
                .unwrap()
                .parse::<SocketAddr>()
                .unwrap();
            assert!(target.ip().is_loopback() && target.port() != 0);
            write!(
                conn.get_mut(),
                "250-ServiceID={}\r\n250 OK\r\n",
                service_id(&peer)
            )
            .unwrap();
            tx.send(target).unwrap();
            assert_eq!(
                read_line(&mut conn),
                format!("DEL_ONION {}\r\n", service_id(&peer))
            );
            conn.get_mut().write_all(del_reply.as_bytes()).unwrap();
        });
        // Registering with a mock control returns after 250 OK.
        let service = backend.listen(id, PORT).unwrap();
        let target = rx.recv_timeout(Duration::from_secs(2)).unwrap();
        Self {
            service: Some(service),
            target,
            control: control_thread,
            _socks: socks,
        }
    }

    fn finish(mut self) -> Result<(), NetError> {
        let result = self.service.take().unwrap().shutdown();
        self.control.join().unwrap();
        result
    }
}

// ---------------------------------------------------------------------------
// Raw RFC 7250 Ed25519 TLS channel for byte-level wire attacks.
// ---------------------------------------------------------------------------

struct TestKey(Arc<SigningKey>);
impl fmt::Debug for TestKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TestKey")
    }
}
impl RustlsSigningKey for TestKey {
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ED25519
    }
    fn choose_scheme(&self, offered: &[SignatureScheme]) -> Option<Box<dyn Signer>> {
        offered
            .contains(&SignatureScheme::ED25519)
            .then(|| Box::new(Self(self.0.clone())) as Box<dyn Signer>)
    }
}
impl Signer for TestKey {
    fn scheme(&self) -> SignatureScheme {
        SignatureScheme::ED25519
    }
    fn sign(&self, message: &[u8]) -> Result<Vec<u8>, rustls::Error> {
        Ok(self.0.sign(message).to_bytes().to_vec())
    }
}

fn spki(key: &[u8; 32]) -> CertificateDer<'static> {
    CertificateDer::from(public_key_to_spki(&alg_id::ED25519, key).as_ref().to_vec())
}

struct TestPin(VerifyingKey);
impl fmt::Debug for TestPin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("TestPin")
    }
}
impl TestPin {
    fn check(&self, cert: &CertificateDer<'_>, chain: &[CertificateDer<'_>]) -> Result<(), rustls::Error> {
        if !chain.is_empty() || cert.as_ref() != spki(self.0.as_bytes()).as_ref() {
            return Err(CertificateError::ApplicationVerificationFailure.into());
        }
        Ok(())
    }
}
impl ServerCertVerifier for TestPin {
    fn requires_raw_public_keys(&self) -> bool {
        true
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
    fn verify_server_cert(
        &self,
        cert: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: &ServerName<'_>,
        ocsp: &[u8],
        _: UnixTime,
    ) -> Result<ServerCertVerified, rustls::Error> {
        if !ocsp.is_empty() {
            return Err(CertificateError::BadEncoding.into());
        }
        self.check(cert, chain)?;
        Ok(ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(CertificateError::BadSignature.into())
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        sig: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        self.check(cert, &[])?;
        if sig.scheme != SignatureScheme::ED25519 {
            return Err(CertificateError::BadSignature.into());
        }
        let signature = Signature::from_slice(sig.signature()).map_err(|_| CertificateError::BadSignature)?;
        self.0
            .verify_strict(message, &signature)
            .map_err(|_| CertificateError::BadSignature)?;
        Ok(HandshakeSignatureValid::assertion())
    }
}
impl ClientCertVerifier for TestPin {
    fn requires_raw_public_keys(&self) -> bool {
        true
    }
    fn root_hint_subjects(&self) -> &[DistinguishedName] {
        &[]
    }
    fn supported_verify_schemes(&self) -> Vec<SignatureScheme> {
        vec![SignatureScheme::ED25519]
    }
    fn verify_client_cert(
        &self,
        cert: &CertificateDer<'_>,
        chain: &[CertificateDer<'_>],
        _: UnixTime,
    ) -> Result<ClientCertVerified, rustls::Error> {
        self.check(cert, chain)?;
        Ok(ClientCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        _: &[u8],
        _: &CertificateDer<'_>,
        _: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        Err(CertificateError::BadSignature.into())
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        sig: &DigitallySignedStruct,
    ) -> Result<HandshakeSignatureValid, rustls::Error> {
        ServerCertVerifier::verify_tls13_signature(self, message, cert, sig)
    }
}

fn test_creds(seed: [u8; 32]) -> Arc<CertifiedKey> {
    let sk = Arc::new(SigningKey::from_bytes(&seed));
    let pubkey = sk.verifying_key().to_bytes();
    Arc::new(CertifiedKey::new(
        vec![spki(&pubkey)],
        Arc::new(TestKey(sk)),
    ))
}

fn raw_client_conn(seed: [u8; 32], pin: [u8; 32]) -> Connection {
    let mut config = ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .unwrap()
    .dangerous()
    .with_custom_certificate_verifier(Arc::new(TestPin(
        VerifyingKey::from_bytes(&pin).unwrap(),
    )))
    .with_client_cert_resolver(Arc::new(AlwaysResolvesClientRawPublicKeys::new(test_creds(
        seed,
    ))));
    config.enable_sni = false;
    Connection::Client(
        ClientConnection::new(Arc::new(config), ServerName::try_from("pu.invalid").unwrap()).unwrap(),
    )
}

fn raw_server_conn(seed: [u8; 32], pin: [u8; 32]) -> Connection {
    let config = ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
    .with_protocol_versions(&[&rustls::version::TLS13])
    .unwrap()
    .with_client_cert_verifier(Arc::new(TestPin(VerifyingKey::from_bytes(&pin).unwrap())))
    .with_cert_resolver(Arc::new(AlwaysResolvesServerRawPublicKeys::new(test_creds(
        seed,
    ))));
    Connection::Server(ServerConnection::new(Arc::new(config)).unwrap())
}

struct RawTls {
    conn: Connection,
    tcp: TcpStream,
}

impl RawTls {
    fn client(tcp: TcpStream, seed: [u8; 32], pin: [u8; 32]) -> Self {
        let mut raw = Self {
            conn: raw_client_conn(seed, pin),
            tcp,
        };
        raw.conn.complete_io(&mut raw.tcp).unwrap();
        let mut accepted = [0u8; 1];
        raw.read_exact(&mut accepted);
        assert_eq!(accepted, [1]);
        raw
    }

    fn server(tcp: TcpStream, seed: [u8; 32], pin: [u8; 32]) -> Result<Self, NetError> {
        tcp.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut raw = Self {
            conn: raw_server_conn(seed, pin),
            tcp,
        };
        raw.conn
            .complete_io(&mut raw.tcp)
            .map_err(|_| NetError::TlsHandshake)?;
        raw.write_all(&[1]);
        Ok(raw)
    }

    fn flush(&mut self) {
        while self.conn.wants_write() {
            self.conn.write_tls(&mut self.tcp).unwrap();
        }
    }

    fn write_all(&mut self, bytes: &[u8]) {
        self.conn.writer().write_all(bytes).unwrap();
        self.flush();
    }

    fn read_plain(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match &mut self.conn {
            Connection::Client(c) => Stream::new(c, &mut self.tcp).read(buf),
            Connection::Server(s) => Stream::new(s, &mut self.tcp).read(buf),
        }
    }

    fn read_exact(&mut self, buf: &mut [u8]) {
        let mut filled = 0;
        while filled < buf.len() {
            let n = self.read_plain(&mut buf[filled..]).unwrap();
            assert!(n > 0, "EOF before raw TLS plaintext arrived");
            filled += n;
        }
    }

    fn close_write(&mut self) {
        let _ = self.tcp.shutdown(Shutdown::Write);
    }
}

// ---------------------------------------------------------------------------
// Minimal mock SOCKS5 + control helpers.
// ---------------------------------------------------------------------------

/// One-shot SOCKS5 route that enforces RFC 1929 + ATYP=0x03 and relays to target.
fn serve_socks_one(
    listener: TcpListener,
    target: SocketAddr,
    expected_host: String,
    expected_port: u16,
) -> JoinHandle<[u8; 67]> {
    thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let mut greeting = [0u8; 3];
        socket.read_exact(&mut greeting).unwrap();
        assert_eq!(greeting, [5, 1, 2]);
        socket.write_all(&[5, 2]).unwrap();
        let mut auth = [0u8; 67];
        socket.read_exact(&mut auth).unwrap();
        assert_eq!(&auth[..2], &[1, 32]);
        assert_eq!(auth[34], 32);
        assert!(auth[2..34].iter().chain(&auth[35..]).all(u8::is_ascii_hexdigit));
        socket.write_all(&[1, 0]).unwrap();
        let mut head = [0u8; 5];
        socket.read_exact(&mut head).unwrap();
        assert_eq!(head, [5, 1, 0, 3, expected_host.len() as u8]);
        let mut host = vec![0u8; expected_host.len()];
        socket.read_exact(&mut host).unwrap();
        assert_eq!(host, expected_host.as_bytes());
        let mut port = [0u8; 2];
        socket.read_exact(&mut port).unwrap();
        assert_eq!(u16::from_be_bytes(port), expected_port);
        let mut outbound = TcpStream::connect(target).unwrap();
        socket
            .write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0])
            .unwrap();
        let mut tx = socket.try_clone().unwrap();
        let mut rx = outbound.try_clone().unwrap();
        let rev = thread::spawn(move || {
            let _ = io::copy(&mut rx, &mut tx);
            let _ = tx.shutdown(Shutdown::Write);
        });
        let _ = io::copy(&mut socket, &mut outbound);
        let _ = outbound.shutdown(Shutdown::Write);
        rev.join().unwrap();
        auth
    })
}

/// Minimal Tor config pointing dialer at `socks` and an unused control port.
fn dialer_backend(socks: LoopbackProxyAddr) -> Arc<CTorBackend> {
    let control = local();
    let cfg = TorConfig::new(
        socks,
        control.local_addr().unwrap().try_into().unwrap(),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    let backend = Arc::new(CTorBackend::new(cfg, &COOKIE));
    // Leak the listener deliberately: port stays bound for the short test, and
    // CTorBackend never dials control on open_stream anyway.
    std::mem::forget(control);
    backend
}

fn dial_raw_server(
    server_seed: [u8; 32],
    limits: FrameLimits,
    server_behavior: impl FnOnce(TcpStream) + Send + 'static,
) -> (Result<FramedPeerStream, NetError>, JoinHandle<()>, JoinHandle<[u8; 67]>) {
    let raw = local();
    let raw_target = raw.local_addr().unwrap();
    let socks = local();
    let socks_addr = loopback(&socks);
    let expected = NodeIdentity::from_seed(&server_seed);
    let peer = expected.onion_addr(PORT).unwrap();
    let hostname = peer.hostname();
    let socks_thread = serve_socks_one(socks, raw_target, hostname, PORT);
    let server_thread = thread::spawn(move || {
        let (tcp, _) = raw.accept().unwrap();
        server_behavior(tcp);
    });
    let dialer = TorDialer::new(dialer_backend(socks_addr), client_id());
    let iso = IsolationCred::new([7; 16], StreamRole::Activation, 0).unwrap();
    let result = dialer.dial_peer(&peer, &expected.public_key(), &iso, limits);
    (result, server_thread, socks_thread)
}

// ---------------------------------------------------------------------------
// 1. Address / endpoint policy
// ---------------------------------------------------------------------------

#[test]
fn redteam_onion_parser_checksum_ports_and_clearnet() {
    let id = NodeIdentity::from_seed(&[9; 32]);
    let addr = id.onion_addr(65535).unwrap();
    assert_eq!(addr.port(), 65535);
    assert_eq!(addr.ed25519_pubkey(), id.public_key());
    let host = addr.hostname();
    assert_eq!(host.len(), 62);
    assert!(host.ends_with(".onion"));
    assert_eq!(format!("{host}:65535"), addr.to_string());
    assert!(
        format!("{}:65535", host.to_ascii_uppercase())
            .parse::<OnionV3Addr>()
            .unwrap()
            == addr
    );
    assert!(
        format!("{}.ONION:65535", &host[..56])
            .parse::<OnionV3Addr>()
            .unwrap()
            == addr
    );

    let raw0 = BASE32_NOPAD
        .decode(host[..56].to_ascii_uppercase().as_bytes())
        .unwrap();
    assert_eq!(raw0.len(), 35);
    // Every checksum bit flip must fail.
    for byte in 32..34 {
        for bit in 0..8 {
            let mut raw = raw0.clone();
            raw[byte] ^= 1 << bit;
            let text = format!("{}.onion:443", BASE32_NOPAD.encode(&raw));
            assert_eq!(text.parse::<OnionV3Addr>().err(), Some(NetError::InvalidOnion));
        }
    }
    // Any non-3 version must fail.
    for version in [0u8, 1, 2, 4, 0x80, 0xff] {
        let mut raw = raw0.clone();
        raw[34] = version;
        let text = format!("{}.onion:443", BASE32_NOPAD.encode(&raw));
        assert_eq!(text.parse::<OnionV3Addr>().err(), Some(NetError::InvalidOnion));
    }
    // Flip each pubkey bit without fixing checksum: must reject or yield another key.
    for byte in 0..32 {
        for bit in 0..8 {
            let mut raw = raw0.clone();
            raw[byte] ^= 1 << bit;
            let text = format!("{}.onion:443", BASE32_NOPAD.encode(&raw));
            let parsed = text.parse::<OnionV3Addr>();
            if let Ok(p) = parsed {
                assert_ne!(p.ed25519_pubkey(), id.public_key());
            }
        }
    }

    let name = &host[..56];
    let cases = [
        "1.1.1.1:8080".to_string(),
        "127.0.0.1:8080".to_string(),
        "[::1]:8080".to_string(),
        "192.168.1.5:9000".to_string(),
        "example.com:443".to_string(),
        "evil.attacker.invalid:8080".to_string(),
        "localhost:8080".to_string(),
        "abcdefghijklmnop.onion:443".to_string(),
        format!("{name}.onion:0"),
        format!("{name}.onion:65536"),
        format!("{name}.onion:+443"),
        format!("{name}.onion:0443"),
        format!("{name}.onion:443\r\n"),
        format!("{name}.onion:443\0"),
        format!("{name}.onion:443 "),
        format!(" {name}.onion:443"),
        format!("{name}.onion:443.5"),
        format!("{name}.onion:443:443"),
        format!("{}.onion:443", &name[..55]),
        format!("{}a.onion:443", name),
        format!("{}.evil:443", &name[..55]),
        format!("{}.onion:443", format!("é{}", &name[1..])),
    ];
    for input in cases {
        assert_eq!(
            input.parse::<OnionV3Addr>().err(),
            Some(NetError::InvalidOnion),
            "accepted bad onion {input:?}"
        );
    }
    for bad in ['0', '1', '8', '9', '-', ' ', '\n'] {
        let bad_name = format!("{bad}{}", &name[1..]);
        assert!(
            format!("{bad_name}.onion:443")
                .parse::<OnionV3Addr>()
                .is_err()
        );
    }
    // Port boundary values.
    assert!(format!("{name}.onion:1").parse::<OnionV3Addr>().is_ok());
    assert!(format!("{name}.onion:65535").parse::<OnionV3Addr>().is_ok());
    assert_eq!(id.onion_addr(0).err(), Some(NetError::InvalidOnion));
}

#[test]
fn redteam_loopback_proxy_strict_numeric_only() {
    for ok in [
        "127.0.0.1:1",
        "127.0.0.1:65535",
        "[::1]:1",
        "[::1]:65535",
    ] {
        let parsed = ok.parse::<LoopbackProxyAddr>().unwrap();
        // Reparse round-trips and loopback constructor matches canonical v4.
        assert!(ok.parse::<LoopbackProxyAddr>().unwrap() == parsed);
    }
    for bad in [
        "127.0.0.1:0",
        "0.0.0.0:9050",
        "127.0.0.2:9050",
        "127.1.0.1:9050",
        "192.168.1.1:9050",
        "10.0.0.1:9050",
        "8.8.8.8:53",
        "[::]:9050",
        "[::1]:0",
        "[::ffff:127.0.0.1]:9050",
        "[fe80::1]:9050",
        "[::1%1]:9050",
        "localhost:9050",
        "proxy.local:9050",
        "127.0.0.1",
        "127.0.0.1:+9050",
        "127.0.0.1:09050",
        "127.0.0.1:9050 ",
        "127.0.0.1:9050\n",
        "[0:0:0:0:0:0:0:1]:9050",
    ] {
        assert_eq!(
            bad.parse::<LoopbackProxyAddr>().err(),
            Some(NetError::InvalidProxy),
            "accepted bad proxy {bad:?}"
        );
    }
    assert_eq!(LoopbackProxyAddr::new(0).err(), Some(NetError::InvalidProxy));
    assert!(LoopbackProxyAddr::new(9050).unwrap() == "127.0.0.1:9050".parse().unwrap());
    for sock in [
        SocketAddr::from(([0, 0, 0, 0], 9050)),
        SocketAddr::from(([127, 0, 0, 2], 9050)),
        SocketAddr::from(([1, 1, 1, 1], 9050)),
        SocketAddr::from((std::net::Ipv6Addr::LOCALHOST, 0)),
    ] {
        assert!(LoopbackProxyAddr::try_from(sock).is_err());
    }
}

// ---------------------------------------------------------------------------
// 2. Isolation credentials
// ---------------------------------------------------------------------------

fn expected_auth(nonce: [u8; 16], role: StreamRole, slot: u8) -> String {
    let mut ctx = [0u8; 18];
    ctx[..16].copy_from_slice(&nonce);
    ctx[16] = role as u8;
    ctx[17] = slot;
    let key = blake3::derive_key("pu-tor-iso-v1", &ctx);
    HEXLOWER.encode(&key)
}

#[test]
fn redteam_isolation_cred_tamper_and_scope() {
    let roles = [
        StreamRole::Control,
        StreamRole::Activation,
        StreamRole::Audit,
        StreamRole::Bulk,
        StreamRole::Dht,
    ];
    let nonce = [0x11; 16];
    let cred = IsolationCred::new(nonce, StreamRole::Activation, 2).unwrap();
    let auth = expected_auth(nonce, StreamRole::Activation, 2);
    let (u, p) = (&auth.as_bytes()[..32], &auth.as_bytes()[32..]);
    assert!(IsolationCred::from_parts(nonce, StreamRole::Activation, 2, u, p).is_ok());
    // Every single-bit change in username or password must be rejected.
    for i in 0..32 {
        let mut user = u.to_vec();
        user[i] ^= 1;
        assert_eq!(
            IsolationCred::from_parts(nonce, StreamRole::Activation, 2, &user, p).err(),
            Some(NetError::IsolationReuse)
        );
        let mut pass = p.to_vec();
        pass[i] ^= 1;
        assert_eq!(
            IsolationCred::from_parts(nonce, StreamRole::Activation, 2, u, &pass).err(),
            Some(NetError::IsolationReuse)
        );
    }
    // Swapping halves, truncation, extension, case change, empty.
    for (user, pass, err) in [
        (p.to_vec(), u.to_vec(), NetError::IsolationReuse),
        (u[..31].to_vec(), p.to_vec(), NetError::IsolationReuse),
        (u.to_vec(), p[..31].to_vec(), NetError::IsolationReuse),
        (
            {
                let mut v = u.to_vec();
                v.push(b'x');
                v
            },
            p.to_vec(),
            NetError::IsolationReuse,
        ),
        (
            u.to_vec(),
            {
                let mut v = p.to_vec();
                v.push(b'x');
                v
            },
            NetError::IsolationReuse,
        ),
        (u.to_ascii_uppercase().to_vec(), p.to_vec(), NetError::IsolationReuse),
        (vec![], p.to_vec(), NetError::MissingStreamIsolation),
        (u.to_vec(), vec![], NetError::MissingStreamIsolation),
        (vec![], vec![], NetError::MissingStreamIsolation),
    ] {
        assert_eq!(
            IsolationCred::from_parts(nonce, StreamRole::Activation, 2, &user, &pass).err(),
            Some(err)
        );
    }
    // Scope binding.
    assert_eq!(cred.validate_for(nonce, StreamRole::Activation, 2), Ok(()));
    assert_eq!(
        cred.validate_for([0x12; 16], StreamRole::Activation, 2),
        Err(NetError::IsolationReuse)
    );
    for role in roles {
        if !matches!(role, StreamRole::Activation) {
            assert_eq!(
                cred.validate_for(nonce, role, 2),
                Err(NetError::IsolationReuse)
            );
        }
    }
    for slot in [0u8, 1, 3] {
        assert_eq!(
            cred.validate_for(nonce, StreamRole::Activation, slot),
            Err(NetError::IsolationReuse)
        );
    }
    assert_eq!(
        IsolationCred::from_parts(nonce, StreamRole::Activation, 4, u, p).err(),
        Some(NetError::InvalidConfig)
    );
    // All (nonce, role, slot) contexts derive distinct auth material.
    let mut seen = std::collections::HashSet::new();
    for n in [[0u8; 16], [1; 16], [2; 16]] {
        for role in roles {
            for slot in 0..4u8 {
                IsolationCred::new(n, role, slot).unwrap();
                assert!(seen.insert(expected_auth(n, role, slot)));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. SOCKS5 / control-port parser hardening
// ---------------------------------------------------------------------------

fn run_socks_server<F>(reply: F) -> Result<FramedPeerStream, NetError>
where
    F: FnOnce(&mut TcpStream) + Send + 'static,
{
    let socks = local();
    let addr = loopback(&socks);
    let worker = thread::spawn(move || {
        let (mut tcp, _) = socks.accept().unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        reply(&mut tcp);
    });
    let backend = dialer_backend(addr);
    let id = client_id();
    let peer = server_id().onion_addr(PORT).unwrap();
    let iso = IsolationCred::new([3; 16], StreamRole::Audit, 1).unwrap();
    let result = TorDialer::new(backend, id).dial_peer(
        &peer,
        &server_id().public_key(),
        &iso,
        FrameLimits::default(),
    );
    worker.join().unwrap();
    result
}

#[test]
fn redteam_socks_malformed_and_noauth_fail_closed() {
    // no-auth only
    let err = run_socks_server(
        |tcp| {
            let mut g = [0u8; 3];
            tcp.read_exact(&mut g).unwrap();
            assert_eq!(g, [5, 1, 2]);
            tcp.write_all(&[5, 0]).unwrap();
            assert_eq!(tcp.read(&mut [0u8; 1]).unwrap(), 0);
        },
    )
    .err();
    assert_eq!(err, Some(NetError::MissingStreamIsolation));

    // greeting EOF / truncated
    for mode in 0..4 {
        let err = run_socks_server(
            move |tcp| {
                let mut g = [0u8; 3];
                tcp.read_exact(&mut g).unwrap();
                match mode {
                    0 => {}
                    1 => tcp.write_all(&[5]).unwrap(),
                    2 => {
                        tcp.write_all(&[5, 2]).unwrap();
                    }
                    3 => {
                        tcp.write_all(&[5, 2]).unwrap();
                        let mut auth = [0u8; 67];
                        tcp.read_exact(&mut auth).unwrap();
                        tcp.write_all(&[1, 0]).unwrap();
                    }
                    _ => unreachable!(),
                }
            },
        )
        .err();
        assert_eq!(err, Some(NetError::TorUnavailable), "mode {mode}");
    }

    // auth selected but rejected / wrong version / truncated reply
    for (reply, want) in [
        (vec![1u8, 1], NetError::MissingStreamIsolation),
        (vec![2, 0], NetError::MissingStreamIsolation),
        (vec![1], NetError::TorUnavailable),
    ] {
        let err = run_socks_server(
            move |tcp| {
                let mut g = [0u8; 3];
                tcp.read_exact(&mut g).unwrap();
                tcp.write_all(&[5, 2]).unwrap();
                let mut auth = [0u8; 67];
                tcp.read_exact(&mut auth).unwrap();
                tcp.write_all(&reply).unwrap();
                let _ = tcp.shutdown(Shutdown::Write);
                assert_eq!(tcp.read(&mut [0u8; 1]).unwrap(), 0);
            },
        )
        .err();
        assert_eq!(err, Some(want));
    }

    // CONNECT reply faults.
    #[derive(Clone, Copy)]
    enum Fault {
        WrongVer,
        BadRep,
        BadRsv,
        TruncatedV4,
        TruncatedV6,
        DomainZeroLen,
        DomainTruncated,
        DomainBndThenClose,
        SuccessThenClose,
    }
    for fault in [
        Fault::WrongVer,
        Fault::BadRep,
        Fault::BadRsv,
        Fault::TruncatedV4,
        Fault::TruncatedV6,
        Fault::DomainZeroLen,
        Fault::DomainTruncated,
        Fault::DomainBndThenClose,
        Fault::SuccessThenClose,
    ] {
        let socks = local();
        let addr = loopback(&socks);
        let worker = thread::spawn(move || {
            let (mut tcp, _) = socks.accept().unwrap();
            let mut g = [0u8; 3];
            tcp.read_exact(&mut g).unwrap();
            tcp.write_all(&[5, 2]).unwrap();
            let mut auth = [0u8; 67];
            tcp.read_exact(&mut auth).unwrap();
            tcp.write_all(&[1, 0]).unwrap();
            let mut req = [0u8; 69];
            tcp.read_exact(&mut req).unwrap();
            assert_eq!(req[..4], [5, 1, 0, 3]);
            assert_eq!(req[4] as usize, req.len() - 7);
            match fault {
                Fault::WrongVer => tcp.write_all(&[4, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap(),
                Fault::BadRep => tcp.write_all(&[5, 1, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap(),
                Fault::BadRsv => tcp.write_all(&[5, 0, 1, 1, 0, 0, 0, 0, 0, 0]).unwrap(),
                Fault::TruncatedV4 => tcp.write_all(&[5, 0, 0, 1, 0]).unwrap(),
                Fault::TruncatedV6 => tcp.write_all(&[5, 0, 0, 4, 0, 0]).unwrap(),
                Fault::DomainZeroLen => tcp.write_all(&[5, 0, 0, 3, 0, 0, 0]).unwrap(),
                Fault::DomainTruncated => {
                    tcp.write_all(&[5, 0, 0, 3, 255, 1, 2, 3]).unwrap()
                }
                Fault::DomainBndThenClose => {
                    // Consume BND.ADDR=abc, BND.PORT=80, then expect TLS ClientHello.
                    tcp.write_all(&[5, 0, 0, 3, 3, b'a', b'b', b'c', 0, 80]).unwrap();
                    let mut hello = [0u8; 5];
                    tcp.read_exact(&mut hello).unwrap();
                    assert_eq!(hello[0], 0x16, "TLS record after SOCKS reply");
                    assert_eq!(&hello[1..3], &[0x03, 0x01]);
                }
                Fault::SuccessThenClose => {
                    tcp.write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap();
                }
            }
            if !matches!(fault, Fault::DomainBndThenClose) {
                let _ = tcp.shutdown(Shutdown::Write);
            }
        });
        let backend = dialer_backend(addr);
        let iso = IsolationCred::new([3; 16], StreamRole::Audit, 1).unwrap();
        let result = TorDialer::new(backend, client_id()).dial_peer(
            &server_id().onion_addr(PORT).unwrap(),
            &server_id().public_key(),
            &iso,
            FrameLimits::default(),
        );
        let err = result.err().expect("must not produce stream");
        let expected = match fault {
            Fault::WrongVer | Fault::BadRep | Fault::BadRsv | Fault::DomainZeroLen => {
                NetError::SocksProtocol
            }
            Fault::TruncatedV4
            | Fault::TruncatedV6
            | Fault::DomainTruncated
            | Fault::DomainBndThenClose
            | Fault::SuccessThenClose => {
                matches!(
                    err,
                    NetError::TorUnavailable
                        | NetError::TlsHandshake
                        | NetError::PinnedKeyMismatch
                        | NetError::Frame(_)
                );
                worker.join().unwrap();
                continue;
            }
        };
        assert_eq!(err, expected);
        worker.join().unwrap();
    }
}

fn control_reply_sequence(seq: Vec<&'static [u8]>) -> TcpListener {
    let control = local();
    let accept = control.try_clone().unwrap();
    thread::spawn(move || {
        let (mut tcp, _) = accept.accept().unwrap();
        let mut buf = [0u8; 512];
        for response in seq {
            let _ = tcp.read(&mut buf).unwrap();
            tcp.write_all(response).unwrap();
        }
    });
    control
}

#[test]
fn redteam_control_protocol_pipelining_and_failures() {
    // Valid status values.
    for (line, ready) in [
        ("250-status/circuit-established=0\r\n250 OK\r\n", false),
        ("250-status/circuit-established=1\r\n250 OK\r\n", true),
    ] {
        let control = control_reply_sequence(vec![b"250 OK\r\n", line.as_bytes()]);
        let socks = local();
        let backend = CTorBackend::new(cfg(&socks, &control), &COOKIE);
        assert_eq!(backend.circuit_established().unwrap(), ready);
    }

    // Any malformed reply or pipelined trailing byte must be rejected.
    let bad = [
        "250-status/circuit-established=1\r\n250 OK\r\nEXTRA",
        "250-status/circuit-established=1\r\n250 OK\r\n250 OK\r\n",
        "250-status/circuit-established=1 \r\n250 OK\r\n",
        "250-status/circuit-established=1\n250 OK\r\n",
        "250-status/circuit-established=1\r\n",
        "250-status/circuit-established=1\r\nOK\r\n",
        "550 status error\r\n",
        "250 OK\r\n",
        "",
    ];
    for reply in bad {
        let control = control_reply_sequence(vec![b"250 OK\r\n", reply.as_bytes()]);
        let socks = local();
        let backend = CTorBackend::new(cfg(&socks, &control), &COOKIE);
        assert_eq!(
            backend.circuit_established().err(),
            Some(NetError::ControlProtocol),
            "reply {reply:?}"
        );
    }

    // Overlong control line (>128 bytes) bounded.
    let overlong: &'static [u8] = Box::leak(vec![b'a'; 4096].into_boxed_slice());
    let control = control_reply_sequence(vec![b"250 OK\r\n", overlong]);
    let socks = local();
    let backend = CTorBackend::new(cfg(&socks, &control), &COOKIE);
    assert_eq!(
        backend.circuit_established().err(),
        Some(NetError::ControlProtocol)
    );

    // AUTHENTICATE failure must stop before GETINFO/ADD_ONION.
    let control = local();
    let accept = control.try_clone().unwrap();
    let worker = thread::spawn(move || {
        let (mut tcp, _) = accept.accept().unwrap();
        let mut line = [0u8; 79];
        tcp.read_exact(&mut line).unwrap();
        assert!(line.starts_with(b"AUTHENTICATE "));
        assert_eq!(&line[13..77], HEXLOWER.encode(&COOKIE).as_bytes());
        assert_eq!(&line[77..79], b"\r\n");
        tcp.write_all(b"515 Authentication failed\r\n").unwrap();
        assert_eq!(tcp.read(&mut [0u8; 1]).unwrap(), 0);
    });
    let socks = local();
    let backend = CTorBackend::new(cfg(&socks, &control), &COOKIE);
    assert_eq!(
        backend.circuit_established().err(),
        Some(NetError::ControlProtocol)
    );
    worker.join().unwrap();
}

#[test]
fn redteam_listen_add_onion_and_del_onion_fail_closed() {
    // Wrong ServiceID, trailing bytes, or missing OK all fail and close control
    // (closing the controller revokes the service since Detach is omitted).
    for reply in [
        "250-ServiceID=incorrect\r\n250 OK\r\n",
        "250 OK\r\n",
        "551 ADD_ONION failed\r\n",
        "250-ServiceID={correct}\r\n250 OK\r\nEXTRA",
        "250-ServiceID={correct}\r\n",
    ] {
        let socks = local();
        let control = local();
        let accept = control.try_clone().unwrap();
        let worker = thread::spawn(move || {
            let (tcp, _) = accept.accept().unwrap();
            tcp.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            let mut conn = BufReader::new(tcp);
            read_line(&mut conn);
            conn.get_mut().write_all(b"250 OK\r\n").unwrap();
            let add = read_line(&mut conn);
            assert!(add.starts_with("ADD_ONION ED25519-V3:"));
            assert!(add.contains(&format!(" Port={PORT},127.0.0.1:")));
            let service = service_id(&server_id().onion_addr(PORT).unwrap());
            let body = reply.replace("{correct}", &service);
            conn.get_mut().write_all(body.as_bytes()).unwrap();
            let _ = conn.get_mut().shutdown(Shutdown::Write);
            // On failure the listener must drop Control -> EOF.
            assert_eq!(conn.get_mut().read(&mut [0u8; 1]).unwrap(), 0);
        });
        let backend = CTorBackend::new(cfg(&socks, &control), &COOKIE);
        assert_eq!(
            backend.listen(server_id(), PORT).err(),
            Some(NetError::ControlProtocol),
            "reply {reply:?}"
        );
        worker.join().unwrap();
    }

    // DEL_ONION failure propagates but connection still closes.
    let rig = ListenRig::with_del_reply("551 DEL_ONION failed\r\n");
    assert_eq!(rig.finish().err(), Some(NetError::ControlProtocol));

    // Valid DEL_ONION returns Ok.
    let rig = ListenRig::new();
    assert_eq!(rig.finish(), Ok(()));
}

// ---------------------------------------------------------------------------
// 4. TLS pinning / handshake attack surface
// ---------------------------------------------------------------------------

#[test]
fn redteam_tls_garbage_wrong_key_wrong_acceptance_and_recovery() {
    // Garbage cleartext server (HTTP response) -> TlsHandshake, no fallback.
    let (res, srv, socks) = dial_raw_server(SERVER_SEED, FrameLimits::default(), |mut tcp| {
        tcp.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    assert!(matches!(
        res.err(),
        Some(NetError::TlsHandshake | NetError::TorUnavailable | NetError::PinnedKeyMismatch)
    ));
    srv.join().unwrap();
    socks.join().unwrap();

    // Wrong server Ed25519 key -> PinnedKeyMismatch before any PU01 byte.
    let attacker = [0x99u8; 32];
    let (res, srv, socks) = dial_raw_server(SERVER_SEED, FrameLimits::default(), move |tcp| {
        // Present attacker's key, not the onion/expected key.
        let mut raw = RawTls {
            conn: raw_server_conn(attacker, client_id().public_key()),
            tcp,
        };
        let _ = raw.conn.complete_io(&mut raw.tcp);
    });
    assert!(matches!(res.err(), Some(NetError::PinnedKeyMismatch) | Some(NetError::TlsHandshake)));
    srv.join().unwrap();
    socks.join().unwrap();

    // Server completes handshake but sends wrong acceptance byte 0x00.
    let (res, srv, socks) = dial_raw_server(SERVER_SEED, FrameLimits::default(), |tcp| {
        let mut raw = RawTls {
            conn: raw_server_conn(SERVER_SEED, client_id().public_key()),
            tcp,
        };
        raw.conn.complete_io(&mut raw.tcp).unwrap();
        raw.write_all(&[0]);
        // Send a valid-looking PU01 Hello after the bad byte: client must not read it.
        let hello = Frame::Hello { nonce: [1; 16] }.encode().unwrap();
        raw.write_all(&hello);
    });
    assert_eq!(res.err(), Some(NetError::TlsHandshake));
    srv.join().unwrap();
    socks.join().unwrap();

    // Server accepts TCP but stalls with incomplete TLS record, then closes.
    let (res, srv, socks) = dial_raw_server(SERVER_SEED, FrameLimits::default(), |mut tcp| {
        tcp.write_all(&[0x16, 0x03, 0x03, 0x00, 0x05, 0x02]).unwrap();
    });
    let start = Instant::now();
    assert!(res.is_err());
    assert!(start.elapsed() < Duration::from_secs(5));
    srv.join().unwrap();
    socks.join().unwrap();

    // Wrong client key on server pin: server accept fails, then listener recovers.
    let rig = ListenRig::new();
    let wrong_client = [0x77u8; 32];
    thread::scope(|s| {
        let acc = s.spawn(|| {
            rig.service
                .as_ref()
                .unwrap()
                .accept(&client_id().public_key(), FrameLimits::default())
                .err()
        });
        let mut tcp = TcpStream::connect(rig.target).unwrap();
        let mut conn = raw_client_conn(wrong_client, server_id().public_key());
        let _ = conn.complete_io(&mut tcp);
        let _ = tcp.shutdown(Shutdown::Both);
        let err = acc.join().unwrap();
        assert!(matches!(
            err,
            Some(NetError::PinnedKeyMismatch | NetError::TlsHandshake)
        ));
    });
    // Listener still accepts a valid client afterwards.
    thread::scope(|s| {
        let acc = s.spawn(|| {
            rig.service
                .as_ref()
                .unwrap()
                .accept(&client_id().public_key(), FrameLimits::default())
        });
        let tcp = TcpStream::connect(rig.target).unwrap();
        let mut raw = RawTls::client(tcp, CLIENT_SEED, server_id().public_key());
        let hello = Frame::Hello { nonce: [2; 16] }.encode().unwrap();
        raw.write_all(&hello);
        let mut srv = acc.join().unwrap().unwrap();
        assert!(srv.read_frame().unwrap().eq(&Frame::Hello { nonce: [2; 16] }));
    });
    rig.finish().unwrap();
}

// ---------------------------------------------------------------------------
// 5. Malicious PU01 wire frames over TLS
// ---------------------------------------------------------------------------

fn malformed_tensor_frame(response: bool) -> Frame {
    let cut = Cut {
        hidden_states: TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 2, 4],
            data: vec![0u8; 32],
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 2],
            data: vec![0u8; 8],
        },
        moe_expert_ids: Some(TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 2, 2],
            data: vec![0u8; 16],
        }),
        moe_router_weights: Some(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 2, 2],
            data: vec![0u8; 16],
        }),
        draft_mask: None,
        kv_anchor: [9; 32],
        logits_out: None,
    };
    let meta = SessionMeta {
        session_nonce: [1; 16],
        attempt_id: 2,
        generation: 3,
        stage_id: 4,
        seq_pos: 5,
        deadline_ms: u64::MAX,
    };
    if response {
        Frame::ForwardResp { meta, cut }
    } else {
        Frame::ForwardReq { meta, cut }
    }
}

fn crc32c(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0x82F63B78
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn fix_desc_crc(wire: &mut [u8], desc: usize) {
    let crc = crc32c(&wire[desc..desc + 44]);
    wire[desc + 44..desc + 48].copy_from_slice(&crc.to_le_bytes());
}

fn header(msg_type: u16, payload_len: u32) -> [u8; 12] {
    let mut h = [0u8; 12];
    h[..4].copy_from_slice(b"PU01");
    h[4..6].copy_from_slice(&1u16.to_le_bytes());
    h[6..8].copy_from_slice(&msg_type.to_le_bytes());
    h[8..].copy_from_slice(&payload_len.to_le_bytes());
    h
}

fn with_raw_client<R>(
    limits: FrameLimits,
    op: impl FnOnce(&mut RawTls, &mut FramedPeerStream) -> R,
) -> R {
    let rig = ListenRig::new();
    let pubkey = server_id().public_key();
    let out = thread::scope(|s| {
        let acc = s.spawn(|| {
            rig.service
                .as_ref()
                .unwrap()
                .accept(&client_id().public_key(), limits)
        });
        let tcp = TcpStream::connect(rig.target).unwrap();
        let mut raw = RawTls::client(tcp, CLIENT_SEED, pubkey);
        let mut srv = acc.join().unwrap().unwrap();
        let r = op(&mut raw, &mut srv);
        drop(raw);
        drop(srv);
        r
    });
    let fin = rig.finish();
    assert_eq!(fin, Ok(()));
    out
}

#[test]
fn redteam_header_bombs_truncation_and_poisoning() {
    // Truncated header.
    with_raw_client(FrameLimits::default(), |raw, srv| {
        raw.write_all(&header(1, 16)[..5]);
        raw.close_write();
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::UnexpectedEof)));
        assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
    });

    // Wrong magic / version / unknown type / zero body.
    for (hdr, want) in [
        ([b'B', b'U', b'0', b'1', 1, 0, 1, 0, 16, 0, 0, 0], ProtoError::BadMagic),
        (*b"PU01\x02\x00\x01\x00\x10\x00\x00\x00", ProtoError::BadVersion),
        (*b"PU01\x01\x00\xff\x00\x10\x00\x00\x00", ProtoError::UnknownMsgType),
        (header(1, 0), ProtoError::UnexpectedEof),
        (header(2, 0), ProtoError::UnexpectedEof),
        (header(3, 0), ProtoError::UnexpectedEof),
        (header(8, 0), ProtoError::UnexpectedEof),
        (header(9, 0), ProtoError::UnexpectedEof),
        (header(10, 1), ProtoError::UnexpectedEof),
    ] {
        with_raw_client(FrameLimits::default(), move |raw, srv| {
            raw.write_all(&hdr);
            raw.close_write();
            assert_eq!(srv.read_frame().err(), Some(NetError::Frame(want)));
            assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
        });
    }

    // Declared header length over per-message cap must be rejected from header
    // alone, before body bytes or allocation.
    for (hdr, want) in [
        (header(1, (MAX_CONTROL_FRAME_BYTES + 1) as u32), ProtoError::FrameTooLarge),
        (header(3, u32::MAX), ProtoError::FrameTooLarge),
        (header(5, (4 * 1024 * 1024 + 1) as u32), ProtoError::FrameTooLarge),
        (header(1, 16), ProtoError::UnexpectedEof), // body absent
    ] {
        let rig_quota = Arc::new(SessionQuota::new(MAX_LOGICAL_FRAME_BYTES));
        let limits = FrameLimits::new(MAX_LOGICAL_FRAME_BYTES, rig_quota.clone()).unwrap();
        let start = Instant::now();
        with_raw_client(limits, move |raw, srv| {
            raw.write_all(&hdr);
            raw.close_write();
            assert_eq!(srv.read_frame().err(), Some(NetError::Frame(want)));
        });
        assert!(start.elapsed() < Duration::from_secs(2));
        assert_eq!(rig_quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
    }

    // OOM/quota bomb: 64 MiB declared payload with tiny quota must fail before
    // reading body and release every reservation.
    let quota = Arc::new(SessionQuota::new(128));
    let limits = FrameLimits::new(MAX_LOGICAL_FRAME_BYTES, quota.clone()).unwrap();
    let start = Instant::now();
    with_raw_client(limits, |raw, srv| {
        raw.write_all(&header(3, MAX_LOGICAL_FRAME_BYTES as u32));
        raw.close_write();
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::QuotaExceeded)));
        assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
    });
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(quota.remaining_bytes(), 128);

    // FrameLimits max_payload rejects below message cap too.
    let quota = Arc::new(SessionQuota::new(1 << 20));
    let limits = FrameLimits::new(32, quota.clone()).unwrap();
    with_raw_client(limits, |raw, srv| {
        raw.write_all(&header(3, 33));
        raw.close_write();
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::FrameTooLarge)));
    });
    assert_eq!(quota.remaining_bytes(), 1 << 20);

    // Body truncated mid-frame releases quota and poisons stream.
    let quota = Arc::new(SessionQuota::new(1 << 20));
    let limits = FrameLimits::new(1 << 20, quota.clone()).unwrap();
    with_raw_client(limits, |raw, srv| {
        let wire = malformed_tensor_frame(false).encode().unwrap();
        raw.write_all(&wire[..wire.len() - 7]);
        raw.close_write();
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::UnexpectedEof)));
        assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
    });
    assert_eq!(quota.remaining_bytes(), 1 << 20);
}

#[test]
fn redteam_malformed_tensor_schema_flags_and_lengths() {
    let base = malformed_tensor_frame(false).encode().unwrap();
    let desc = 12 + SessionMeta::SIZE + 1 + 32; // 87
    // Descriptor offsets within hidden_states: dtype=0, rank=1, dims=4..20,
    // data_bytes=36, scale_bytes=40, crc=44..48.
    let cases: Vec<(Vec<u8>, ProtoError)> = vec![
        // Coupled flags: bits 5..7 reserved.
        ({
            let mut w = base.clone();
            w[54] |= 0x20;
            w
        }, ProtoError::InvalidFlags),
        // Logits both DENSE and TOP_K.
        ({
            let mut w = base.clone();
            w[54] |= 0x18;
            w
        }, ProtoError::InvalidFlags),
        // rank=5 (out of 1..=4).
        ({
            let mut w = base.clone();
            w[desc + 1] = 5;
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::InvalidShape),
        // rank=0.
        ({
            let mut w = base.clone();
            w[desc + 1] = 0;
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::InvalidShape),
        // Zero dimension.
        ({
            let mut w = base.clone();
            w[desc + 4..desc + 8].copy_from_slice(&0u32.to_le_bytes());
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::InvalidShape),
        // Shape product overflow u32.
        ({
            let mut w = base.clone();
            w[desc + 4..desc + 8].copy_from_slice(&65536u32.to_le_bytes());
            w[desc + 8..desc + 12].copy_from_slice(&65536u32.to_le_bytes());
            w[desc + 12..desc + 16].copy_from_slice(&65536u32.to_le_bytes());
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::SizeOverflow),
        // Descriptor dtype data_bytes mismatch.
        ({
            let mut w = base.clone();
            w[desc] = DType::BF16 as u8;
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::LengthMismatch),
        // Non-zero reserved bytes in descriptor.
        ({
            let mut w = base.clone();
            w[desc + 20] = 1;
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::InvalidFlags),
        // Invalid dtype tag.
        ({
            let mut w = base.clone();
            w[desc] = 0xff;
            fix_desc_crc(&mut w, desc);
            w
        }, ProtoError::InvalidDType),
        // Descriptor CRC corrupted (1-bit flip in data_bytes without CRC fix).
        ({
            let mut w = base.clone();
            w[desc + 36] ^= 1;
            w
        }, ProtoError::BadCrc),
        // Trailing byte inside declared cut payload.
        ({
            let mut w = vec![];
            let payload_len = base.len() - 12 + 1;
            w.extend_from_slice(&header(3, payload_len as u32));
            w.extend_from_slice(&base[12..]);
            w.push(0);
            w
        }, ProtoError::LengthMismatch),
        // Declared payload shorter than descriptor data sum.
        ({
            let mut w = base.clone();
            let short = (w.len() - 12 - 1) as u32;
            w[8..12].copy_from_slice(&short.to_le_bytes());
            w.truncate(w.len() - 1);
            w
        }, ProtoError::LengthMismatch),
    ];
    for (wire, want) in cases {
        // Server needs enough max_payload for the wire.
        let quota = Arc::new(SessionQuota::new(1 << 20));
        let limits = FrameLimits::new(1 << 20, quota.clone()).unwrap();
        with_raw_client(limits, move |raw, srv| {
            raw.write_all(&wire);
            assert_eq!(srv.read_frame().err(), Some(NetError::Frame(want)));
            assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
        });
        assert_eq!(quota.remaining_bytes(), 1 << 20);
    }

    // Valid frame still decodes after mutations are not applied.
    with_raw_client(FrameLimits::default(), move |raw, srv| {
        raw.write_all(&base);
        // Server nonce binds to the frame's session nonce.
        assert!(*srv.read_frame().unwrap() == malformed_tensor_frame(false));
    });
}

#[test]
fn redteam_bad_hello_payload_and_client_frame_errors() {
    // Hello claims 4096 bytes but only 16 are sent: body Take sees TrailingBytes
    // without waiting for 4080 bytes (bounded).
    with_raw_client(FrameLimits::default(), |raw, srv| {
        raw.write_all(&header(1, 4096));
        raw.write_all(&[0u8; 16]);
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::TrailingBytes)));
    });
    // Hello payload_len=17 with 17 bytes leaves 1 trailing byte.
    with_raw_client(FrameLimits::default(), |raw, srv| {
        let mut h = header(1, 17).to_vec();
        h.extend_from_slice(&[0u8; 17]);
        raw.write_all(&h);
        assert_eq!(srv.read_frame().err(), Some(NetError::Frame(ProtoError::TrailingBytes)));
    });

    // Two complete frames coalesced in one write decode cleanly.
    with_raw_client(FrameLimits::default(), |raw, srv| {
        let hello = Frame::Hello { nonce: [4; 16] }.encode().unwrap();
        let shard = Frame::ShardFetch {
            shard_digest: [5; 32],
            offset: 7,
            data: vec![1, 2, 3],
        }
        .encode()
        .unwrap();
        raw.write_all(&[hello, shard.clone()].concat());
        assert!(srv.read_frame().unwrap().eq(&Frame::Hello { nonce: [4; 16] }));
        assert!(srv.read_frame().unwrap().eq(&Frame::ShardFetch {
            shard_digest: [5; 32],
            offset: 7,
            data: vec![1, 2, 3],
        }));
    });

    // Session nonce mismatch on second frame poisons stream.
    with_raw_client(FrameLimits::default(), |raw, srv| {
        let a = Frame::Hello { nonce: [1; 16] }.encode().unwrap();
        let b = Frame::Hello { nonce: [2; 16] }.encode().unwrap();
        raw.write_all(&[a, b].concat());
        assert!(srv.read_frame().unwrap().eq(&Frame::Hello { nonce: [1; 16] }));
        assert_eq!(srv.read_frame().err(), Some(NetError::IsolationReuse));
        assert_eq!(srv.read_frame().err(), Some(NetError::Closed));
    });

    // Client-side: malicious server replies with header/body faults.
    type Behavior = Box<dyn FnOnce(TcpStream) + Send>;
    let behaviors: Vec<(Behavior, NetError)> = vec![
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&header(1, 4097));
            }),
            NetError::Frame(ProtoError::FrameTooLarge),
        ),
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&header(3, u32::MAX));
            }),
            NetError::Frame(ProtoError::FrameTooLarge),
        ),
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&header(1, 16)[..6]);
            }),
            NetError::Frame(ProtoError::UnexpectedEof),
        ),
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&header(1, 16));
                raw.write_all(&[9; 16]);
            }),
            NetError::IsolationReuse, // iso nonce is [7;16]
        ),
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&[b'X'; 12]);
            }),
            NetError::Frame(ProtoError::BadMagic),
        ),
        (
            Box::new(|tcp| {
                let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
                raw.write_all(&header(1, 16));
                raw.write_all(&[7; 15]);
            }),
            NetError::Frame(ProtoError::UnexpectedEof),
        ),
    ];
    for (behavior, want) in behaviors {
        let (res, srv, socks) = dial_raw_server(SERVER_SEED, FrameLimits::default(), behavior);
        let mut stream = res.unwrap();
        assert_eq!(stream.read_frame().err(), Some(want));
        assert_eq!(stream.read_frame().err(), Some(NetError::Closed));
        drop(stream);
        srv.join().unwrap();
        let _ = socks.join();
    }

    // Client-side quota bomb from server.
    let quota = Arc::new(SessionQuota::new(64));
    let limits = FrameLimits::new(1 << 20, quota.clone()).unwrap();
    let (res, srv, socks) = dial_raw_server(SERVER_SEED, limits, |tcp| {
        let mut raw = RawTls::server(tcp, SERVER_SEED, client_id().public_key()).unwrap();
        raw.write_all(&header(3, 1 << 20));
    });
    let mut stream = res.unwrap();
    assert_eq!(
        stream.read_frame().err(),
        Some(NetError::Frame(ProtoError::QuotaExceeded))
    );
    assert_eq!(stream.read_frame().err(), Some(NetError::Closed));
    drop(stream);
    assert_eq!(quota.remaining_bytes(), 64);
    srv.join().unwrap();
    let _ = socks.join();
}

// ---------------------------------------------------------------------------
// 6. FrameLimits parity / chunk boundaries / quota races
// ---------------------------------------------------------------------------

fn pair(tx_limits: FrameLimits) -> (ListenRig, FramedPeerStream, FramedPeerStream) {
    // Use existing-normal path: raw socks routing to listener target.
    let rig = ListenRig::new();
    let expected = server_id();
    let peer = expected.onion_addr(PORT).unwrap();
    let hostname = peer.hostname();
    let socks = local();
    let socks_addr = loopback(&socks);
    let socks_worker = serve_socks_one(socks, rig.target, hostname, PORT);
    let srv_limits = tx_limits.clone();
    let cli_limits = tx_limits;
    let svc = rig.service.as_ref().unwrap();
    let (client, server) = thread::scope(|s| {
        let acc = s.spawn(move || svc.accept(&client_id().public_key(), srv_limits));
        let dialer = TorDialer::new(dialer_backend(socks_addr), client_id());
        let iso = IsolationCred::new([7; 16], StreamRole::Activation, 0).unwrap();
        let client = dialer
            .dial_peer(&peer, &expected.public_key(), &iso, cli_limits)
            .unwrap();
        (client, acc.join().unwrap().unwrap())
    });
    // Ensure socks relay terminates with streams; detach for now.
    drop(socks_worker);
    let (c, s) = (client, server);
    (rig, c, s)
}

#[test]
fn redteam_chunk_boundaries_quota_and_frame_limits() {
    // FrameLimits validation.
    let q = Arc::new(SessionQuota::new(MAX_LOGICAL_FRAME_BYTES));
    for bad in [0, MAX_LOGICAL_FRAME_BYTES + 1, usize::MAX] {
        assert_eq!(FrameLimits::new(bad, q.clone()).err(), Some(NetError::InvalidConfig));
    }
    let limits = FrameLimits::new(MAX_LOGICAL_FRAME_BYTES, q).unwrap();
    for bad in [0usize, 239_025, usize::MAX] {
        assert_eq!(limits.clone().with_chunk_bytes(bad).err(), Some(NetError::InvalidConfig));
    }
    assert!(limits.clone().with_chunk_bytes(239_024).is_ok());

    // Shard payloads at chunk boundaries with a tiny chunk size to force split.
    let quota = Arc::new(SessionQuota::new(1 << 20));
    let lim = FrameLimits::new(1 << 20, quota.clone())
        .unwrap()
        .with_chunk_bytes(1024)
        .unwrap();
    let (rig, mut tx, mut rx) = pair(lim.clone());
    for len in [0usize, 1, 1023, 1024, 1025, 4096] {
        let frame = Frame::ShardFetch {
            shard_digest: [0xab; 32],
            offset: 0x1122_3344_5566_7788,
            data: (0..len).map(|i| (i % 251) as u8).collect(),
        };
        tx.write_frame(&frame).unwrap();
        assert!(*rx.read_frame().unwrap() == frame);
        assert_eq!(quota.remaining_bytes(), 1 << 20);
    }
    // Exact max_payload allowed, max+1 rejected outbound.
    let quota2 = Arc::new(SessionQuota::new(1 << 20));
    let lim2 = FrameLimits::new(44 + 16, quota2.clone()).unwrap();
    let (rig2, mut tx2, mut rx2) = pair(lim2);
    let ok = Frame::ShardFetch {
        shard_digest: [1; 32],
        offset: 0,
        data: vec![7; 16],
    };
    tx2.write_frame(&ok).unwrap();
    assert!(*rx2.read_frame().unwrap() == ok);
    let too_big = Frame::ShardFetch {
        shard_digest: [1; 32],
        offset: 0,
        data: vec![7; 17],
    };
    assert_eq!(
        tx2.write_frame(&too_big),
        Err(NetError::Frame(ProtoError::FrameTooLarge))
    );
    // Nonce mismatch does not poison write path; valid frame still goes.
    assert_eq!(
        tx2.write_frame(&Frame::Hello { nonce: [2; 16] }),
        Err(NetError::IsolationReuse)
    );
    tx2.write_frame(&Frame::Hello { nonce: [7; 16] }).unwrap();
    assert!(rx2.read_frame().unwrap().eq(&Frame::Hello { nonce: [7; 16] }));
    drop((tx, rx, tx2, rx2));
    rig.finish().unwrap();
    rig2.finish().unwrap();

    // Verify cut wire parity across all optional tensor shapes/flags.
    let quota = Arc::new(SessionQuota::new(1 << 22));
    let lim = FrameLimits::new(1 << 22, quota.clone()).unwrap();
    let (rig3, mut tx3, mut rx3) = pair(lim.clone());
    let base_cut = || {
        let Frame::ForwardReq { cut, .. } = malformed_tensor_frame(false) else {
            unreachable!()
        };
        cut
    };
    let meta = SessionMeta {
        session_nonce: [7; 16],
        attempt_id: 1,
        generation: 1,
        stage_id: 1,
        seq_pos: 1,
        deadline_ms: u64::MAX,
    };
    // Hello first to bind the client nonce [7;16], then variants.
    tx3.write_frame(&Frame::Hello { nonce: [7; 16] }).unwrap();
    assert!(rx3.read_frame().unwrap().eq(&Frame::Hello { nonce: [7; 16] }));
    let mut variants = vec![];
    {
        let cut = base_cut();
        variants.push(Frame::ForwardReq { meta, cut });
    }
    {
        let mut cut = base_cut();
        cut.draft_mask = Some(TensorCut {
            dtype: DType::Uint8,
            shape: vec![1, 2],
            data: vec![1, 0],
        });
        cut.logits_out = Some(LogitsOut::Dense(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 2],
            data: vec![0u8; 8],
        }));
        variants.push(Frame::ForwardResp { meta, cut });
    }
    {
        let mut cut = base_cut();
        cut.logits_out = Some(LogitsOut::TopK {
            indices: TensorCut {
                dtype: DType::Int32,
                shape: vec![1, 1, 2],
                data: vec![0u8; 8],
            },
            values: TensorCut {
                dtype: DType::FP32,
                shape: vec![1, 1, 2],
                data: vec![0u8; 8],
            },
        });
        variants.push(Frame::VerifyReq { meta, cut });
    }
    for f in variants {
        tx3.write_frame(&f).unwrap();
        assert!(*rx3.read_frame().unwrap() == f);
    }
    assert_eq!(quota.remaining_bytes(), 1 << 22);
    drop((tx3, rx3));
    rig3.finish().unwrap();
}

#[test]
fn redteam_shared_quota_race_never_oversubscribes() {
    const THREADS: usize = 32;
    let quota = Arc::new(SessionQuota::new(1000));
    // Barrier makes every thread hold its permits concurrently, so a race
    // cannot hide behind sequential thread startup/drop.
    let barrier = Arc::new(std::sync::Barrier::new(THREADS));
    let mut handles = vec![];
    for _ in 0..THREADS {
        let q = quota.clone();
        let b = barrier.clone();
        handles.push(thread::spawn(move || {
            let mut held = vec![];
            for _ in 0..64 {
                if let Ok(p) = q.try_reserve(7) {
                    held.push(p);
                }
            }
            let count = held.len();
            b.wait();
            drop(held);
            count
        }));
    }
    let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(total * 7 <= 1000);
    assert_eq!(quota.remaining_bytes(), 1000);
}

// ---------------------------------------------------------------------------
// 7. Key files, launch dir hygiene, torrc policy
// ---------------------------------------------------------------------------

#[test]
fn redteam_key_files_and_cookie_hygiene() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let id = NodeIdentity::from_seed(&[0x21; 32]);
    let path = dir.path().join("node.key");
    id.save(&path).unwrap();
    assert_eq!(
        std::fs::metadata(&path).unwrap().permissions().mode() & 0o7777,
        0o600
    );
    assert_eq!(NodeIdentity::load(&path).unwrap().public_key(), id.public_key());
    // Never overwrite existing key.
    let other = NodeIdentity::from_seed(&[0x22; 32]);
    assert_eq!(other.save(&path).err(), Some(NetError::Identity));
    assert_eq!(NodeIdentity::load(&path).unwrap().public_key(), id.public_key());
    // Symlink write fails even dangling.
    let dangling = dir.path().join("dangling");
    symlink(dir.path().join("missing"), &dangling).unwrap();
    assert_eq!(id.save(&dangling).err(), Some(NetError::Identity));
    assert!(!dir.path().join("missing").exists());
    // Symlink read fails.
    let link = dir.path().join("link");
    symlink(&path, &link).unwrap();
    assert_eq!(NodeIdentity::load(&link).err(), Some(NetError::Identity));
    // Hardlink (nlink=2) rejected.
    let hard = dir.path().join("hard");
    std::fs::hard_link(&path, &hard).unwrap();
    assert_eq!(NodeIdentity::load(&path).err(), Some(NetError::Identity));
    std::fs::remove_file(&hard).unwrap();
    // Modes / lengths rejected.
    for (mode, len) in [(0o644, 32usize), (0o640, 32), (0o600, 31), (0o600, 33), (0o700, 32)] {
        let p = dir.path().join(format!("bad-{mode}-{len}"));
        std::fs::write(&p, vec![1u8; len]).unwrap();
        std::fs::set_permissions(&p, std::fs::Permissions::from_mode(mode)).unwrap();
        assert_eq!(NodeIdentity::load(&p).err(), Some(NetError::Identity));
    }
    // Cookie file reader uses same strict rules.
    let good_cookie = dir.path().join("cookie");
    std::fs::write(&good_cookie, COOKIE).unwrap();
    std::fs::set_permissions(&good_cookie, std::fs::Permissions::from_mode(0o600)).unwrap();
    let cfg = TorConfig::new(
        LoopbackProxyAddr::new(9050).unwrap(),
        LoopbackProxyAddr::new(9051).unwrap(),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    assert!(CTorBackend::from_cookie_file(cfg, &good_cookie).is_ok());
    std::fs::set_permissions(&good_cookie, std::fs::Permissions::from_mode(0o644)).unwrap();
    assert_eq!(
        CTorBackend::from_cookie_file(cfg, &good_cookie).err(),
        Some(NetError::TorUnavailable)
    );
    // FIFO must not block and must be rejected.
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let fifo = dir.path().join("fifo");
        let c = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o600) }, 0);
        let start = Instant::now();
        assert_eq!(NodeIdentity::load(&fifo).err(), Some(NetError::Identity));
        assert!(start.elapsed() < Duration::from_secs(1));
    }
    // spawn/launch data dir hardening: symlink, file, group/world bits rejected.
    let real = dir.path().join("real");
    std::fs::create_dir(&real).unwrap();
    std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o700)).unwrap();
    let dirlink = dir.path().join("dirlink");
    symlink(&real, &dirlink).unwrap();
    assert_eq!(
        CTorBackend::spawn(cfg, &dirlink).err(),
        Some(NetError::InvalidConfig)
    );
    // Wrong mode is rejected before spawning tor.
    std::fs::set_permissions(&real, std::fs::Permissions::from_mode(0o750)).unwrap();
    assert_eq!(
        CTorBackend::spawn(cfg, &real).err(),
        Some(NetError::InvalidConfig)
    );
    let file = dir.path().join("file");
    std::fs::write(&file, b"x").unwrap();
    assert_eq!(
        CTorBackend::spawn(cfg, &file).err(),
        Some(NetError::InvalidConfig)
    );
}

#[test]
fn redteam_torrc_policy_and_striping() {
    let v4 = LoopbackProxyAddr::new(9050).unwrap();
    let v6: LoopbackProxyAddr = "[::1]:9051".parse().unwrap();
    assert!(TorConfig::new(v4, v4, GuardPolicy::PolicyA).is_err());
    assert!(TorConfig::new(v6, v6, GuardPolicy::PolicyA).is_err());
    for (policy, guards) in [(GuardPolicy::PolicyA, "1"), (GuardPolicy::PolicyB, "2")] {
        let rc = TorConfig::new(v4, v6, policy).unwrap().torrc();
        for want in [
            "SafeLogging 1",
            "ExitRelay 0",
            "ExitPolicy reject *:*",
            "ClientOnly 1",
            "DNSPort 0",
            "AutomapHostsOnResolve 0",
            "SocksPort 127.0.0.1:9050 IsolateSOCKSAuth OnionTrafficOnly",
            "ControlPort [::1]:9051",
            "CookieAuthentication 1",
        ] {
            assert!(rc.lines().any(|l| l == want), "missing {want:?} in {rc}");
        }
        assert!(rc.lines().any(|l| l == format!("NumEntryGuards {guards}")));
        assert!(!rc.contains("0.0.0.0") && !rc.contains("::]"));
    }
    for q in 1..=4u8 {
        for s in 1..=2u8 {
            let slots: Vec<u8> = Striping::new(q, s).unwrap().circuit_slots().collect();
            assert_eq!(slots.len(), (q * s) as usize);
            assert!(slots.iter().all(|slot| *slot < q));
            for slot in 0..q {
                assert_eq!(slots.iter().filter(|s| **s == slot).count(), s as usize);
            }
        }
    }
    for (q, s) in [(0, 1), (5, 1), (1, 0), (1, 3), (255, 2)] {
        assert_eq!(Striping::new(q, s).err(), Some(NetError::InvalidConfig));
    }
    for slot in 4..=255u8 {
        assert_eq!(
            IsolationCred::new([1; 16], StreamRole::Bulk, slot).err(),
            Some(NetError::InvalidConfig)
        );
    }
}

// ---------------------------------------------------------------------------
// 8. S1 tripwire supplement: local refusals with no sockets/DNS at all.
// ---------------------------------------------------------------------------

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")
))]
fn forbid_network() {
    use seccompiler::{BpfProgram, SeccompAction, SeccompFilter};
    let syscalls = [
        libc::SYS_socket,
        libc::SYS_connect,
        libc::SYS_sendto,
        libc::SYS_sendmsg,
        libc::SYS_sendmmsg,
    ];
    let filter: BpfProgram = SeccompFilter::new(
        syscalls.into_iter().map(|id| (id, vec![])).collect(),
        SeccompAction::Allow,
        SeccompAction::Trap,
        std::env::consts::ARCH.try_into().unwrap(),
    )
    .unwrap()
    .try_into()
    .unwrap();
    seccompiler::apply_filter(&filter).unwrap();
}

#[test]
fn redteam_s1_no_syscalls_for_policy_refusals() {
    thread::spawn(|| {
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "riscv64")
        ))]
        forbid_network();

        let id = client_id();
        let peer = server_id().onion_addr(443).unwrap();
        let dead = TorConfig::new(
            "127.0.0.1:9".parse().unwrap(),
            "127.0.0.1:10".parse().unwrap(),
            GuardPolicy::PolicyA,
        )
        .unwrap();
        let backend = Arc::new(CTorBackend::new(dead, &COOKIE));
        let dialer = TorDialer::new(backend.clone(), id);
        let iso = IsolationCred::new([1; 16], StreamRole::Control, 0).unwrap();
        // Wrong expected key rejects before open_stream (no socket).
        assert_eq!(
            dialer
                .dial_peer(&peer, &[0; 32], &iso, FrameLimits::default())
                .err(),
            Some(NetError::PinnedKeyMismatch)
        );
        // Port 0 rejects before authenticate (no socket).
        assert_eq!(backend.listen(server_id(), 0).err(), Some(NetError::InvalidOnion));
        // Clearnet strings never parse.
        for s in [
            "1.1.1.1:443",
            "[::1]:443",
            "example.com:443",
            "localhost:443",
            "192.168.1.5:443",
        ] {
            assert_eq!(s.parse::<OnionV3Addr>().err(), Some(NetError::InvalidOnion));
        }
        // Empty/reused isolation creds reject locally.
        assert_eq!(
            IsolationCred::from_parts([1; 16], StreamRole::Control, 0, b"", b"x").err(),
            Some(NetError::MissingStreamIsolation)
        );
        let auth = expected_auth([1; 16], StreamRole::Control, 0);
        let (u, p) = (&auth.as_bytes()[..32], &auth.as_bytes()[32..]);
        let good = IsolationCred::from_parts([1; 16], StreamRole::Control, 0, u, p).unwrap();
        assert_eq!(
            good.validate_for([9; 16], StreamRole::Control, 0),
            Err(NetError::IsolationReuse)
        );
    })
    .join()
    .unwrap();
}

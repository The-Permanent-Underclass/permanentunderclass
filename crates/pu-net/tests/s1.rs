//! Kernel tripwire: endpoint parsing and local policy refusals must not even
//! attempt a DNS socket, regardless of host resolver or network configuration.
use pu_net::*;
use std::sync::Arc;

#[cfg(all(
    target_os = "linux",
    any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "riscv64"
    )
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
fn s1_reject_before_socket_or_dns() {
    std::thread::spawn(|| {
        #[cfg(all(
            target_os = "linux",
            any(
                target_arch = "x86_64",
                target_arch = "aarch64",
                target_arch = "riscv64"
            )
        ))]
        forbid_network();
        for input in [
            "1.1.1.1:8080",
            "127.0.0.1:8080",
            "[::1]:8080",
            "192.168.1.5:9000",
            "example.com:443",
            "evil.attacker.invalid:8080",
            "localhost:8080",
            "abcdefghijklmnop.onion:443",
        ] {
            assert!(matches!(
                input.parse::<OnionV3Addr>(),
                Err(NetError::InvalidOnion)
            ));
        }
        for input in [
            "192.168.1.1:9050",
            "proxy.local:9050",
            "localhost:9050",
            "127.0.0.2:9050",
            "0.0.0.0:9050",
            "[::ffff:127.0.0.1]:9050",
            "[::1%1]:9050",
            "[::]:9050",
            "127.0.0.1:0",
            "127.0.0.1:9050\r\n",
        ] {
            assert!(matches!(
                input.parse::<LoopbackProxyAddr>(),
                Err(NetError::InvalidProxy)
            ));
        }
        let id = NodeIdentity::from_seed(&[42; 32]);
        let peer = id.onion_addr(443).unwrap();
        let name = peer.hostname();
        for suffix in [
            "", ":0", ":+1", ":080", ":65536", ":80\0", ":80\r\n", ":80 ", ".evil:80",
        ] {
            assert!(format!("{name}{suffix}").parse::<OnionV3Addr>().is_err());
        }
        for c in ['0', '1', '8', '9', '-', ' ', '\n', 'é'] {
            assert!(format!("{c}{}:80", &name[1..])
                .parse::<OnionV3Addr>()
                .is_err());
        }
        let config = TorConfig::new(
            "127.0.0.1:9050".parse().unwrap(),
            "[::1]:9051".parse().unwrap(),
            GuardPolicy::PolicyA,
        )
        .unwrap();
        let dialer = TorDialer::new(Arc::new(CTorBackend::new(config, &[1; 32])), id);
        let iso = IsolationCred::new([1; 16], StreamRole::Audit, 0).unwrap();
        assert!(matches!(
            dialer.dial_peer(&peer, &[0; 32], &iso, FrameLimits::default()),
            Err(NetError::PinnedKeyMismatch)
        ));
        for (username, password) in [(b"".as_slice(), b"x".as_slice()), (b"x", b""), (b"", b"")] {
            assert!(matches!(
                IsolationCred::from_parts([1; 16], StreamRole::Audit, 0, username, password),
                Err(NetError::MissingStreamIsolation)
            ));
        }
        assert_eq!(
            iso.validate_for([2; 16], StreamRole::Audit, 0),
            Err(NetError::IsolationReuse)
        );
        assert_eq!(
            iso.validate_for([1; 16], StreamRole::Bulk, 0),
            Err(NetError::IsolationReuse)
        );
        assert_eq!(
            iso.validate_for([1; 16], StreamRole::Audit, 1),
            Err(NetError::IsolationReuse)
        );
    })
    .join()
    .unwrap();
}

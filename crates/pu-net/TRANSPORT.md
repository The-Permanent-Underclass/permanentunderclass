# pu-net: Tor v3 transport for PU01

Use one trusted local C-Tor per daemon. On Unix, `CTorBackend::spawn` starts
`tor` from the trusted PATH with a persistent owner-only data directory (0700).
Keep that directory across restarts to retain guards. The last backend, listener,
or stream handle reaps the child. For an externally managed Tor, use
`TorConfig::torrc` and `CTorBackend::from_cookie_file`. Restrict local access to
the control and SOCKS ports: the control process receives the expanded service
secret. The control cookie and persisted node seeds are 32-byte, owner-only
0600 files. Never log their contents, peer addresses, or session nonces.

```no_run
use pu_net::*;
use pu_proto::{Frame, SessionQuota};
use std::{path::Path, sync::Arc};

fn connect(peer: OnionV3Addr, expected: [u8; 32], nonce: [u8; 16]) -> Result<FramedPeerStream, NetError> {
    let cfg = TorConfig::new(LoopbackProxyAddr::new(9050)?,
        LoopbackProxyAddr::new(9051)?, GuardPolicy::PolicyA)?;
    let backend = Arc::new(CTorBackend::spawn(cfg, Path::new("tor-data"))?);
    let dialer = TorDialer::new(backend, NodeIdentity::load(Path::new("node.key"))?);
    let limits = FrameLimits::new(4 << 20, Arc::new(SessionQuota::new(16 << 20)))?;
    let iso = IsolationCred::new(nonce, StreamRole::Activation, 0)?;
    let mut stream = dialer.dial_peer(&peer, &expected, &iso, limits)?;
    stream.write_frame(&Frame::Hello { nonce })?;
    Ok(stream)
}
```

Clients only dial. Donors call `TorBackend::listen` and pass the assigned
client public key to `TorListener::accept`. Keep the listener alive while
advertising the service. `shutdown` checks `DEL_ONION`; closing the controller
also revokes the registration. Use a fresh random 16-byte nonce per session.
`dial_striped` opens `q` isolation groups with `s` streams per group. Clone
`FrameLimits` across streams of one session to share its in-flight quota.

TLS 1.3 negotiates RFC 7250 Ed25519 raw public keys in both directions. There
is no CA or X.509 fallback. The server sends encrypted byte `0x01` after checking
the client proof, before either side exchanges PU01. `write_frame` splits the
encoded wire into writes of at most 239,024 bytes; these are not extra PU01
frames. The transport is model-independent. Tensor layouts, encodings and
session metadata pass through `pu-proto` unchanged. The caller checks RPC
freshness, assignment, and confidentiality policy before dispatch. Tor and TLS
do not provide Tier 1 compute confidentiality.

Calls block. Use `cancel_handle` to interrupt frame I/O from another thread.
Discard the stream after a read or I/O error. `shutdown` sends TLS close-notify.

## Tests

`cargo test -p pu-net` runs the two-process exchange and S1 suite. With `tor`
in PATH on Unix, it also runs the real ControlPort lifecycle with networking
disabled. To additionally run the same four-stream tensor exchange through a
bootstrapped Tor testnet, set `PU_NET_TEST_COOKIE` to the service daemon's
cookie path, `PU_NET_TEST_CONTROL` to its numeric loopback control endpoint,
and `PU_NET_TEST_SOCKS` to the client daemon's isolated loopback SOCKS endpoint.
Run `cargo test -p pu-net two_process_exchange`. The test creates fresh keys
and waits for descriptor publication before sending frames.

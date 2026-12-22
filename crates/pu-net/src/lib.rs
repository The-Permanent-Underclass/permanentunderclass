#![doc = include_str!("../TRANSPORT.md")]
#![forbid(unsafe_code)]

mod address;
mod control;
mod identity;
mod socks;
mod stream;
mod tls;

pub use address::{LoopbackProxyAddr, OnionV3Addr};
pub use control::{CTorBackend, GuardPolicy, TorBackend, TorConfig};
pub use identity::{NodeIdentity, PeerId};
pub use socks::{IsolationCred, StreamRole, Striping};
pub use stream::{CancelHandle, FrameLimits, FramedPeerStream, TorDialer, TorListener, TorStream};

/// Error values never include peer input, routes, cookies, or credentials.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum NetError {
    #[error("invalid v3 onion endpoint")]
    InvalidOnion,
    #[error("invalid loopback proxy endpoint")]
    InvalidProxy,
    #[error("invalid Tor configuration")]
    InvalidConfig,
    #[error("Tor unavailable")]
    TorUnavailable,
    #[error("invalid Tor control response")]
    ControlProtocol,
    #[error("SOCKS5 connect rejected")]
    SocksProtocol,
    #[error("SOCKS5 isolation required")]
    MissingStreamIsolation,
    #[error("isolation scope mismatch")]
    IsolationReuse,
    #[error("identity unavailable or insecure")]
    Identity,
    #[error("peer key mismatch")]
    PinnedKeyMismatch,
    #[error("TLS handshake failed")]
    TlsHandshake,
    #[error("stream closed")]
    Closed,
    #[error(transparent)]
    Frame(#[from] pu_proto::ProtoError),
}

#[cfg(test)]
mod tests;

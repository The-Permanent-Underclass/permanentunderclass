use crate::NetError;
use data_encoding::BASE32_NOPAD;
use sha3::{Digest, Sha3_256};
use std::{
    fmt,
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr},
    num::NonZeroU16,
    str::FromStr,
};

fn checksum(key: &[u8; 32]) -> [u8; 2] {
    let hash = Sha3_256::new()
        .chain_update(b".onion checksum")
        .chain_update(key)
        .chain_update([3])
        .finalize();
    [hash[0], hash[1]]
}

/// A canonical, checksummed onion service. Never convert it to a socket address.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct OnionV3Addr {
    key: [u8; 32],
    port: NonZeroU16,
}

impl OnionV3Addr {
    pub fn from_public_key(key: [u8; 32], port: u16) -> Result<Self, NetError> {
        Ok(Self {
            key,
            port: NonZeroU16::new(port).ok_or(NetError::InvalidOnion)?,
        })
    }

    pub fn ed25519_pubkey(&self) -> [u8; 32] {
        self.key
    }
    pub fn port(&self) -> u16 {
        self.port.get()
    }

    pub(crate) fn service_id(&self) -> String {
        let mut bytes = [0; 35];
        bytes[..32].copy_from_slice(&self.key);
        bytes[32..34].copy_from_slice(&checksum(&self.key));
        bytes[34] = 3;
        BASE32_NOPAD.encode(&bytes).to_ascii_lowercase()
    }

    pub fn hostname(&self) -> String {
        format!("{}.onion", self.service_id())
    }
}

impl fmt::Display for OnionV3Addr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.hostname(), self.port)
    }
}

impl FromStr for OnionV3Addr {
    type Err = NetError;
    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let bad = NetError::InvalidOnion;
        if !(64..=68).contains(&input.len()) || !input.is_ascii() {
            return Err(bad);
        }
        let (name, suffix) = input.split_at(56);
        let port = suffix.to_ascii_lowercase();
        let port = port.strip_prefix(".onion:").ok_or(NetError::InvalidOnion)?;
        if !port.bytes().all(|c| c.is_ascii_digit()) || port.starts_with('0') {
            return Err(bad);
        }
        let raw = BASE32_NOPAD
            .decode(name.to_ascii_uppercase().as_bytes())
            .map_err(|_| NetError::InvalidOnion)?;
        let key = raw[..32].try_into().map_err(|_| NetError::InvalidOnion)?;
        if raw[34] != 3 || raw[32..34] != checksum(&key) {
            return Err(bad);
        }
        Self::from_public_key(key, port.parse().map_err(|_| NetError::InvalidOnion)?)
    }
}

/// The only endpoints the daemon can connect to: local Tor SOCKS and control.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LoopbackProxyAddr(SocketAddr);

impl LoopbackProxyAddr {
    pub fn new(port: u16) -> Result<Self, NetError> {
        Self::try_from(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))
    }
    pub(crate) fn socket(self) -> SocketAddr {
        self.0
    }
}

impl TryFrom<SocketAddr> for LoopbackProxyAddr {
    type Error = NetError;
    fn try_from(addr: SocketAddr) -> Result<Self, Self::Error> {
        let canonical = match addr.ip() {
            IpAddr::V4(_) => SocketAddr::from((Ipv4Addr::LOCALHOST, addr.port())),
            IpAddr::V6(_) => SocketAddr::from((Ipv6Addr::LOCALHOST, addr.port())),
        };
        if addr != canonical || addr.port() == 0 {
            return Err(NetError::InvalidProxy);
        }
        Ok(Self(addr))
    }
}

impl FromStr for LoopbackProxyAddr {
    type Err = NetError;
    fn from_str(input: &str) -> Result<Self, Self::Err> {
        let addr: SocketAddr = input.parse().map_err(|_| NetError::InvalidProxy)?;
        if addr.to_string() != input {
            return Err(NetError::InvalidProxy);
        }
        Self::try_from(addr)
    }
}

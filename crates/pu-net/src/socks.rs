use crate::{NetError, OnionV3Addr};
use data_encoding::HEXLOWER;
use std::io::{Read, Write};
use zeroize::Zeroizing;

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum StreamRole {
    Control = 1,
    Activation,
    Audit,
    Bulk,
    Dht,
}

/// q isolated circuits, s parallel streams sharing each slot's isolation group.
#[derive(Clone, Copy)]
pub struct Striping {
    q: u8,
    s: u8,
}

impl Striping {
    pub fn new(q: u8, s: u8) -> Result<Self, NetError> {
        if !(1..=4).contains(&q) || !(1..=2).contains(&s) {
            return Err(NetError::InvalidConfig);
        }
        Ok(Self { q, s })
    }

    pub fn circuit_slots(self) -> impl Iterator<Item = u8> {
        (0..self.q).flat_map(move |slot| std::iter::repeat_n(slot, self.s.into()))
    }
}

/// Scope is immutable. The caller must generate a fresh random nonce per session.
/// Both halves are printable to work with Tor's SOCKS authentication parser.
pub struct IsolationCred {
    pub(crate) nonce: [u8; 16],
    role: StreamRole,
    slot: u8,
    auth: Zeroizing<[u8; 64]>,
}

impl IsolationCred {
    pub fn new(nonce: [u8; 16], role: StreamRole, slot: u8) -> Result<Self, NetError> {
        if slot >= 4 {
            return Err(NetError::InvalidConfig);
        }
        let mut context = Zeroizing::new([0; 18]);
        context[..16].copy_from_slice(&nonce);
        context[16] = role as u8;
        context[17] = slot;
        let key = Zeroizing::new(blake3::derive_key("pu-tor-iso-v1", &*context));
        let mut auth = Zeroizing::new([0; 64]);
        HEXLOWER.encode_mut(&*key, &mut *auth);
        Ok(Self {
            nonce,
            role,
            slot,
            auth,
        })
    }

    /// Import credentials only if they belong to the requested scope. No registry
    /// of past sessions or long-lived credential logs is required.
    pub fn from_parts(
        nonce: [u8; 16],
        role: StreamRole,
        slot: u8,
        username: &[u8],
        password: &[u8],
    ) -> Result<Self, NetError> {
        if username.is_empty() || password.is_empty() {
            return Err(NetError::MissingStreamIsolation);
        }
        let expected = Self::new(nonce, role, slot)?;
        if expected.auth[..32] != *username || expected.auth[32..] != *password {
            return Err(NetError::IsolationReuse);
        }
        Ok(expected)
    }

    pub fn validate_for(
        &self,
        nonce: [u8; 16],
        role: StreamRole,
        slot: u8,
    ) -> Result<(), NetError> {
        if (self.nonce, self.role, self.slot) != (nonce, role, slot) {
            return Err(NetError::IsolationReuse);
        }
        Ok(())
    }
}

fn read<const N: usize>(io: &mut impl Read) -> Result<[u8; N], NetError> {
    let mut buf = [0; N];
    io.read_exact(&mut buf)
        .map_err(|_| NetError::TorUnavailable)?;
    Ok(buf)
}

/// RFC 1928 CONNECT, offering only RFC 1929. Never resolve or connect to the
/// proxy's BND.ADDR; consume it solely to find the start of TLS.
pub(crate) fn connect(
    io: &mut (impl Read + Write),
    peer: &OnionV3Addr,
    iso: &IsolationCred,
) -> Result<(), NetError> {
    io.write_all(&[5, 1, 2])
        .map_err(|_| NetError::TorUnavailable)?;
    if read::<2>(io)? != [5, 2] {
        return Err(NetError::MissingStreamIsolation);
    }
    let mut req = Zeroizing::new([0; 67]);
    req[..2].copy_from_slice(&[1, 32]);
    req[2..34].copy_from_slice(&iso.auth[..32]);
    req[34] = 32;
    req[35..].copy_from_slice(&iso.auth[32..]);
    io.write_all(&*req).map_err(|_| NetError::TorUnavailable)?;
    if read::<2>(io)? != [1, 0] {
        return Err(NetError::MissingStreamIsolation);
    }

    let name = peer.hostname();
    let mut request = vec![5, 1, 0, 3, name.len() as u8];
    request.extend_from_slice(name.as_bytes());
    request.extend_from_slice(&peer.port().to_be_bytes());
    io.write_all(&request)
        .map_err(|_| NetError::TorUnavailable)?;
    match read::<4>(io)? {
        [5, 0, 0, 1] => {
            read::<4>(io)?;
        }
        [5, 0, 0, 4] => {
            read::<16>(io)?;
        }
        [5, 0, 0, 3] => {
            let [len] = read(io)?;
            if len == 0 {
                return Err(NetError::SocksProtocol);
            }
            io.read_exact(&mut [0; 255][..usize::from(len)])
                .map_err(|_| NetError::TorUnavailable)?;
        }
        _ => return Err(NetError::SocksProtocol),
    }
    read::<2>(io)?;
    Ok(())
}

use crate::{NetError, OnionV3Addr};
use ed25519_dalek::SigningKey;
use sha2::{Digest, Sha512};
use std::sync::Arc;
use zeroize::Zeroizing;

pub type PeerId = [u8; 32];

/// Clones share a single seed. Dalek's `zeroize` feature wipes it on final drop.
#[derive(Clone)]
pub struct NodeIdentity(pub(crate) Arc<SigningKey>);

impl NodeIdentity {
    pub fn generate() -> Result<Self, NetError> {
        let mut seed = Zeroizing::new([0; 32]);
        getrandom::fill(&mut *seed).map_err(|_| NetError::Identity)?;
        Ok(Self::from_seed(&seed))
    }

    pub fn from_seed(seed: &[u8; 32]) -> Self {
        Self(Arc::new(SigningKey::from_bytes(seed)))
    }

    pub fn public_key(&self) -> [u8; 32] {
        self.0.verifying_key().to_bytes()
    }

    pub fn peer_id(&self) -> PeerId {
        *blake3::Hasher::new()
            .update(b"pu-peer-id-v1")
            .update(&self.public_key())
            .finalize()
            .as_bytes()
    }

    pub fn onion_addr(&self, port: u16) -> Result<OnionV3Addr, NetError> {
        OnionV3Addr::from_public_key(self.public_key(), port)
    }

    // ADD_ONION ED25519-V3 takes the expanded secret (pruned scalar || nonce
    // prefix), not the seed, PKCS#8, or the 64-byte seed || public key pair.
    pub(crate) fn tor_secret(&self) -> Zeroizing<[u8; 64]> {
        let mut secret = Zeroizing::new([0; 64]);
        Sha512::new()
            .chain_update(self.0.as_bytes())
            .finalize_into((&mut *secret).into());
        secret[0] &= 248;
        secret[31] &= 63;
        secret[31] |= 64;
        secret
    }
}

#[cfg(unix)]
impl NodeIdentity {
    /// Create a new 0600 seed file in a trusted private directory. Never overwrite.
    pub fn save(&self, path: &std::path::Path) -> Result<(), NetError> {
        use std::{fs::OpenOptions, io::Write, os::unix::fs::OpenOptionsExt};
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(path)
            .map_err(|_| NetError::Identity)?;
        f.write_all(self.0.as_bytes())
            .and_then(|_| f.sync_all())
            .map_err(|_| NetError::Identity)
    }

    pub fn load(path: &std::path::Path) -> Result<Self, NetError> {
        let seed = read_secret(path)?;
        Ok(Self::from_seed(&seed))
    }
}

#[cfg(unix)]
pub(crate) fn read_secret(path: &std::path::Path) -> Result<Zeroizing<[u8; 32]>, NetError> {
    use rustix::{fs::OFlags, process::geteuid};
    use std::{
        fs::OpenOptions,
        io::Read,
        os::unix::fs::{MetadataExt, OpenOptionsExt},
    };
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(path)
        .map_err(|_| NetError::Identity)?;
    let m = file.metadata().map_err(|_| NetError::Identity)?;
    if !m.is_file()
        || m.len() != 32
        || m.mode() & 0o7777 != 0o600
        || m.nlink() != 1
        || m.uid() != geteuid().as_raw()
    {
        return Err(NetError::Identity);
    }
    let mut buf = Zeroizing::new([0; 32]);
    file.read_exact(&mut *buf).map_err(|_| NetError::Identity)?;
    Ok(buf)
}

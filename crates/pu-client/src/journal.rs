//! PUJ1, little endian. Each record has a magic, length and its complement,
//! a delta, CRC32C(header || delta), then BLAKE3(previous || header || delta || CRC).
//! Record zero pins the prompt and seed. Subsequent records advance exactly one
//! token or one generation, so storage is linear even for long contexts.
use crate::{random, ClientError, Result, SamplerState};
use pu_net::PeerId;
use rustix::fs::{fstat, open, openat, statat, AtFlags, FileType, Mode, OFlags, Stat};
use std::{
    fs::File,
    io::{BufReader, Read, Seek, Write},
    path::{Component, Path, PathBuf},
};

#[cfg(test)]
mod tests;

const MAGIC: &[u8; 4] = b"PUJ1";
const GENESIS_FIXED: usize = 16 + 32 + 8 + 32 + 2;
const DELTA_FIXED: usize = 1 + 4 + 8; // tag, token/generation, draws/attempt
const MAX_BODY: usize = 64 << 20;
const HEADER: usize = 12;
const TRAILER: usize = 4 + 32;
const CORRUPT: ClientError = ClientError::CorruptJournal;
const IO: ClientError = ClientError::JournalIo;

/// Private client data. No Debug or Display implementation.
pub struct Snapshot {
    pub session_nonce: [u8; 16],
    pub model_id_hash: [u8; 32],
    pub generation: u32,
    pub attempt_id: u64,
    pub committed_prefix: Vec<u32>,
    pub sampler_state: SamplerState,
    pub kv_anchors: Vec<[u8; 32]>,
    pub banned_peers: Vec<PeerId>,
}

/// An exclusive writer. Recovery holds the same lock through validation,
/// tail repair, resumption and subsequent commits.
pub struct CommitJournal {
    file: File,
    binding: Binding,
    chain: [u8; 32],
    // Includes every byte of each validated record, including its trailer.
    seal: blake3::Hasher,
    state: Snapshot,
    poisoned: bool,
}

// An exclusive advisory lock alone cannot detect unlink, rotation or a
// non-cooperating writer. A successful fsync on an orphaned inode is not a
// recoverable commit. Rewalk the recovery path: the original directory
// descriptor would still work after a rename or substitution of a parent.
struct Binding {
    path: PathBuf,
    locked: File,
    opened: Stat,
    offset: u64,
}

impl Drop for Binding {
    fn drop(&mut self) {
        // close alone releases flock only on the last reference. A concurrent
        // spawn can still hold the description until exec closes CLOEXEC fds.
        let _ = self.locked.unlock();
    }
}

impl Binding {
    fn stat(&self, expected_size: u64) -> Result<Stat> {
        let dir = open_parent(&self.path)?;
        let name = self.path.file_name().ok_or(IO)?;
        let m = statat(&dir, name, AtFlags::SYMLINK_NOFOLLOW).map_err(|_| IO)?;
        if m.st_dev != self.opened.st_dev
            || m.st_ino != self.opened.st_ino
            || m.st_nlink != 1
            || m.st_uid != rustix::process::geteuid().as_raw()
            || m.st_mode & 0o7777 != 0o600
            || m.st_size as u64 != expected_size
        {
            return Err(IO);
        }
        Ok(m)
    }

    fn check(&self) -> Result<()> {
        let m = self.stat(self.offset)?;
        if m.st_mtime != self.opened.st_mtime || m.st_mtime_nsec != self.opened.st_mtime_nsec {
            return Err(IO);
        }
        Ok(())
    }

    // Timestamps and size can be restored by an uncooperative writer. Read
    // exactly the sealed extent, not an unbounded stream or just the last hash.
    fn verify(&self, seal: &blake3::Hasher) -> Result<()> {
        self.check()?;
        let mut reader = &self.locked;
        reader.rewind().map_err(|_| IO)?;
        let mut actual = blake3::Hasher::new();
        actual
            .update_reader(reader.take(self.offset))
            .map_err(|_| IO)?;
        if actual.finalize() != seal.finalize() {
            return Err(IO);
        }
        self.check()
    }

    fn after_write(&mut self, offset: u64) -> Result<()> {
        self.opened = self.stat(offset)?;
        self.offset = offset;
        Ok(())
    }
}

const SAFE_OPEN: OFlags = OFlags::CLOEXEC
    .union(OFlags::NOFOLLOW)
    .union(OFlags::NONBLOCK);

// Walk by directory descriptor so even a concurrent parent rename cannot
// redirect an open through a symlink. Sync the *same* directory on creation.
fn open_parent(path: &Path) -> Result<File> {
    let directory = SAFE_OPEN | OFlags::DIRECTORY | OFlags::RDONLY;
    let mut dir = open(
        if path.is_absolute() { "/" } else { "." },
        directory,
        Mode::empty(),
    )
    .map_err(|_| IO)?;
    for component in path.parent().ok_or(IO)?.components() {
        match component {
            Component::RootDir | Component::CurDir => continue,
            Component::Normal(name) => {
                dir = openat(&dir, name, directory, Mode::empty()).map_err(|_| IO)?
            }
            _ => return Err(IO),
        }
    }
    Ok(File::from(dir))
}

fn secure_open(path: &Path, create: bool) -> Result<(File, Binding)> {
    let dir = open_parent(path)?;
    let mut flags = SAFE_OPEN | OFlags::RDWR | OFlags::APPEND;
    if create {
        flags |= OFlags::CREATE | OFlags::EXCL;
    }
    let name = path.file_name().ok_or(IO)?;
    let file = File::from(openat(&dir, name, flags, Mode::from_raw_mode(0o600)).map_err(|_| IO)?);
    file.try_lock().map_err(|_| IO)?;
    let opened = fstat(&file).map_err(|_| IO)?;
    if FileType::from_raw_mode(opened.st_mode) != FileType::RegularFile
        || (create && opened.st_size != 0)
    {
        return Err(IO);
    }
    let binding = Binding {
        path: path.to_owned(),
        locked: file,
        offset: u64::try_from(opened.st_size).map_err(|_| IO)?,
        opened,
    };
    binding.check()?;
    if create {
        dir.sync_all().map_err(|_| IO)?;
    }
    // The append handle shares the lock. O_APPEND makes writes independent
    // of the position left by recovery or prefix verification.
    let writer = binding.locked.try_clone().map_err(|_| IO)?;
    Ok((writer, binding))
}

fn digest(previous: &[u8; 32], record: &[u8]) -> [u8; 32] {
    *blake3::Hasher::new_derive_key("pu-client-journal-v1")
        .update(previous)
        .update(record)
        .finalize()
        .as_bytes()
}

fn take<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N]> {
    let (chunk, rest) = bytes.split_first_chunk::<N>().ok_or(CORRUPT)?;
    *bytes = rest;
    Ok(*chunk)
}

impl Snapshot {
    /// The durable output log, excluding the prompt. On restart, consume the
    /// suffix after the caller's acknowledged output cursor before decoding.
    pub fn generated_tokens(&self) -> &[u32] {
        let start = self
            .committed_prefix
            .len()
            .saturating_sub(self.sampler_state.draws as usize);
        &self.committed_prefix[start..]
    }

    // Genesis pins the prompt, not a cache. After the first draw the final
    // row of a replay must reproduce every durable layer anchor.
    pub(crate) fn replay_target(&self, position: u32) -> Option<&[[u8; 32]]> {
        (self.sampler_state.draws != 0 && position as usize + 1 == self.committed_prefix.len())
            .then_some(&self.kv_anchors)
    }

    fn genesis(mut data: &[u8]) -> Result<Self> {
        let session_nonce = take(&mut data)?;
        let model_id_hash = take(&mut data)?;
        let attempt_id = u64::from_le_bytes(take(&mut data)?);
        let seed = take(&mut data)?;
        let layers = u16::from_le_bytes(take(&mut data)?);
        let (ids, extra) = data.as_chunks::<4>();
        if layers == 0 || ids.is_empty() || !extra.is_empty() {
            return Err(CORRUPT);
        }
        Ok(Self {
            session_nonce,
            model_id_hash,
            generation: 0,
            attempt_id,
            committed_prefix: ids.iter().copied().map(u32::from_le_bytes).collect(),
            sampler_state: SamplerState { seed, draws: 0 },
            kv_anchors: vec![[0; 32]; layers.into()],
            banned_peers: Vec::new(),
        })
    }

    fn apply(&mut self, mut data: &[u8]) -> Result<()> {
        match take::<1>(&mut data)?[0] {
            1 => {
                let token = u32::from_le_bytes(take(&mut data)?);
                let draws = u64::from_le_bytes(take(&mut data)?);
                let (anchors, extra) = data.as_chunks::<32>();
                if anchors.len() != self.kv_anchors.len()
                    || !extra.is_empty()
                    || draws != self.sampler_state.draws + 1
                    || self.committed_prefix.len() >= i32::MAX as usize
                {
                    return Err(CORRUPT);
                }
                self.kv_anchors.copy_from_slice(anchors);
                self.committed_prefix.push(token);
                self.sampler_state.draws = draws;
            }
            2 => {
                let generation = u32::from_le_bytes(take(&mut data)?);
                let attempt_id = u64::from_le_bytes(take(&mut data)?);
                if Some(generation) != self.generation.checked_add(1)
                    || attempt_id == self.attempt_id
                {
                    return Err(CORRUPT);
                }
                if !data.is_empty() {
                    let peer = data.try_into().map_err(|_| CORRUPT)?;
                    if self.banned_peers.contains(&peer) {
                        return Err(CORRUPT);
                    }
                    self.banned_peers.push(peer);
                }
                self.attempt_id = attempt_id;
                self.generation = generation;
            }
            _ => return Err(CORRUPT),
        }
        Ok(())
    }
}

impl CommitJournal {
    pub fn snapshot(&self) -> &Snapshot {
        &self.state
    }

    pub(crate) fn create(
        path: &Path,
        model: [u8; 32],
        seed: [u8; 32],
        layers: u16,
        prompt: &[u32],
    ) -> Result<Self> {
        if prompt.len() > (MAX_BODY - GENESIS_FIXED) / 4 {
            return Err(ClientError::ContextLimit);
        }
        let mut data = Vec::new();
        data.extend(random::<16>()?);
        data.extend(model);
        data.extend(random::<8>()?);
        data.extend(seed);
        data.extend(layers.to_le_bytes());
        data.extend(prompt.iter().flat_map(|x| x.to_le_bytes()));
        let state = Snapshot::genesis(&data)?;
        let (file, binding) = secure_open(path, true)?;
        let mut journal = Self {
            file,
            binding,
            chain: [0; 32],
            seal: blake3::Hasher::new(),
            state,
            poisoned: false,
        };
        journal.append(&data)?;
        Ok(journal)
    }

    pub fn recover(path: impl AsRef<Path>) -> Result<Self> {
        let (file, mut binding) = secure_open(path.as_ref(), false)?;
        let mut reader = BufReader::new(&file);
        let size = binding.offset;
        let mut offset = 0;
        let mut chain = [0; 32];
        let mut seal = blake3::Hasher::new();
        let mut state: Option<Snapshot> = None;
        while size - offset >= HEADER as u64 {
            let mut header = [0; HEADER];
            reader.read_exact(&mut header).map_err(|_| IO)?;
            let mut bytes = header.as_slice();
            if &take::<4>(&mut bytes)? != MAGIC {
                return Err(CORRUPT);
            }
            let len = u32::from_le_bytes(take(&mut bytes)?);
            if len == 0 || len as usize > MAX_BODY || !len != u32::from_le_bytes(take(&mut bytes)?)
            {
                return Err(CORRUPT);
            }
            let len = len as usize;
            let end = HEADER + len;
            let total = end + TRAILER;
            // Reject impossible delta lengths before allocation or tail
            // repair. A damaged length and complement must not turn intact
            // commits into a supposedly torn tail.
            if let Some(prior) = &state {
                let commit = len == DELTA_FIXED + 32 * prior.kv_anchors.len();
                let rotation = len == DELTA_FIXED || len == DELTA_FIXED + 32;
                if !commit && !rotation {
                    return Err(CORRUPT);
                }
                if size - offset < total as u64 {
                    if size - offset > HEADER as u64 {
                        let mut tag = [0];
                        reader.read_exact(&mut tag).map_err(|_| IO)?;
                        if !(commit && tag == [1] || rotation && tag == [2]) {
                            return Err(CORRUPT);
                        }
                    }
                    break;
                }
            } else if size < total as u64 {
                return Err(CORRUPT);
            }
            let mut record = vec![0; total];
            record[..HEADER].copy_from_slice(&header);
            reader.read_exact(&mut record[HEADER..]).map_err(|_| IO)?;
            chain = digest(&chain, &record[..end + 4]);
            if crc32c::crc32c(&record[..end]).to_le_bytes() != record[end..end + 4]
                || chain != record[end + 4..]
            {
                return Err(CORRUPT);
            }
            let body = &record[HEADER..end];
            if let Some(current) = &mut state {
                current.apply(body)?;
            } else {
                state = Some(Snapshot::genesis(body)?);
            }
            seal.update(&record);
            offset += total as u64;
        }
        let state = state.ok_or(CORRUPT)?;
        binding.check()?;
        if offset < size {
            file.set_len(offset).map_err(|_| IO)?;
            binding.after_write(offset)?;
        }
        // Also seal a complete record left in the page cache by a crashed writer.
        file.sync_all().map_err(|_| IO)?;
        binding.verify(&seal)?;
        Ok(Self {
            file,
            binding,
            chain,
            seal,
            state,
            poisoned: false,
        })
    }

    fn append(&mut self, body: &[u8]) -> Result<()> {
        if self.poisoned || body.len() > MAX_BODY {
            return Err(IO);
        }
        let len = body.len() as u32;
        let mut record = Vec::with_capacity(HEADER + body.len() + TRAILER);
        record.extend(MAGIC);
        record.extend(len.to_le_bytes());
        record.extend((!len).to_le_bytes());
        record.extend(body);
        record.extend(crc32c::crc32c(&record).to_le_bytes());
        let next = digest(&self.chain, &record);
        record.extend(next);
        self.poisoned = true;
        self.binding.verify(&self.seal)?;
        self.file
            .write_all(&record)
            .and_then(|_| self.file.sync_all())
            .map_err(|_| IO)?;
        self.binding
            .after_write(self.binding.offset + record.len() as u64)?;
        self.seal.update(&record);
        self.binding.verify(&self.seal)?;
        self.chain = next;
        self.poisoned = false;
        Ok(())
    }

    pub(crate) fn commit(&mut self, token: u32, anchors: &[[u8; 32]]) -> Result<()> {
        if anchors.len() != self.state.kv_anchors.len() {
            return Err(ClientError::InvalidPlan);
        }
        let mut data = vec![1];
        data.extend(token.to_le_bytes());
        data.extend((self.state.sampler_state.draws + 1).to_le_bytes());
        data.extend(anchors.as_flattened());
        self.append(&data)?;
        self.state.apply(&data)
    }

    pub(crate) fn rotate(&mut self, ban: Option<PeerId>) -> Result<()> {
        let generation = self
            .state
            .generation
            .checked_add(1)
            .ok_or(ClientError::ContextLimit)?;
        let mut id = self.state.attempt_id;
        while id == self.state.attempt_id {
            id = u64::from_le_bytes(random()?);
        }
        let mut data = vec![2];
        data.extend(generation.to_le_bytes());
        data.extend(id.to_le_bytes());
        if let Some(peer) = ban {
            if self.state.banned_peers.contains(&peer) {
                return Err(ClientError::InvalidPlan);
            }
            data.extend(peer);
        }
        self.append(&data)?;
        self.state.apply(&data)
    }
}

use std::io::Write;

use crate::error::{Result, ShardError};

/// Default chunk size for BLAKE3 Merkle chunking (`1 MiB` per R07).
pub const DEFAULT_CHUNK_SIZE: u32 = 1_048_576;

/// Maximum allowed chunk size (`64 MiB`).
pub const MAX_CHUNK_SIZE: u32 = 64 * 1024 * 1024;

/// Domain separation prefix for chunk leaf hashes.
pub const CHUNK_DOMAIN: &[u8] = b"pu-shard-chunk-v1";

/// Domain separation prefix for internal binary Merkle tree nodes.
pub const NODE_DOMAIN: &[u8] = b"pu-shard-node-v1";

/// Validate a chunk size is strictly within `1..=MAX_CHUNK_SIZE`.
pub fn validate_chunk_size(chunk_size: u32) -> Result<u32> {
    if chunk_size == 0 || chunk_size > MAX_CHUNK_SIZE {
        return Err(ShardError::InvalidChunkSize {
            chunk_size,
            max: MAX_CHUNK_SIZE,
        });
    }
    Ok(chunk_size)
}

/// Compute the domain-separated BLAKE3 leaf digest for chunk `chunk_index`:
/// `BLAKE3("pu-shard-chunk-v1" || u32_le(chunk_index) || chunk_bytes)`.
pub fn hash_chunk_leaf(chunk_index: u32, chunk_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(CHUNK_DOMAIN);
    hasher.update(&chunk_index.to_le_bytes());
    hasher.update(chunk_bytes);
    *hasher.finalize().as_bytes()
}

/// Compute the domain-separated BLAKE3 internal node digest:
/// `BLAKE3("pu-shard-node-v1" || left || right)`.
pub fn hash_internal_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(NODE_DOMAIN);
    hasher.update(left);
    hasher.update(right);
    *hasher.finalize().as_bytes()
}

/// O(log N) streaming binary Merkle root accumulator matching `compute_merkle_root` identically.
///
/// Uses fixed stack memory (~1 KiB) regardless of chunk count (`u32::MAX` leaves max),
/// avoiding O(N) leaf buffering during streaming shard and `chunks.idx` verification (`INV-7`, `S2`).
#[derive(Debug, Clone)]
pub struct StreamingMerkleRoot {
    peaks: [Option<[u8; 32]>; 33],
    leaf_count: u64,
}

impl Default for StreamingMerkleRoot {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamingMerkleRoot {
    pub const fn new() -> Self {
        Self {
            peaks: [None; 33],
            leaf_count: 0,
        }
    }

    /// Push the next sequential leaf digest into the binary Merkle frontier.
    pub fn push_leaf(&mut self, leaf: [u8; 32]) -> Result<()> {
        if self.leaf_count >= u64::from(u32::MAX) {
            return Err(ShardError::ArithmeticOverflow("merkle leaf_count"));
        }
        let mut node = leaf;
        let mut height = 0usize;
        while let Some(left) = self.peaks[height].take() {
            node = hash_internal_node(&left, &node);
            height += 1;
        }
        self.peaks[height] = Some(node);
        self.leaf_count += 1;
        Ok(())
    }

    pub const fn leaf_count(&self) -> u64 {
        self.leaf_count
    }

    /// Finalize the binary Merkle tree by folding remaining right-to-left peaks.
    pub fn finalize(self) -> Result<[u8; 32]> {
        if self.leaf_count == 0 {
            return Err(ShardError::ManifestValidation(
                "cannot compute Merkle root over zero chunks".to_string(),
            ));
        }
        let mut acc: Option<[u8; 32]> = None;
        for peak in self.peaks.into_iter().flatten() {
            acc = Some(match acc {
                None => peak,
                Some(right) => hash_internal_node(&peak, &right),
            });
        }
        acc.ok_or_else(|| {
            ShardError::ManifestValidation(
                "cannot compute Merkle root over zero chunks".to_string(),
            )
        })
    }
}

/// Compute the deterministic binary Merkle root over non-empty leaf digests.
///
/// Tree rule:
/// - Single leaf (`len == 1`): root is `leaves[0]`.
/// - Multiple leaves: pair adjacent nodes `(2k, 2k+1)` using `hash_internal_node`.
/// - Odd node count at any level: the unpaired rightmost node is promoted directly
///   to the next level (unambiguous because leaves and internal nodes use distinct
///   domain prefixes and `verify_chunk_proof` validates the exact tree shape from
///   `(chunk_index, total_chunks)`).
pub fn compute_merkle_root(leaves: &[[u8; 32]]) -> Result<[u8; 32]> {
    if leaves.is_empty() {
        return Err(ShardError::ManifestValidation(
            "cannot compute Merkle root over zero chunks".to_string(),
        ));
    }
    let mut acc = StreamingMerkleRoot::new();
    for &leaf in leaves {
        acc.push_leaf(leaf)?;
    }
    acc.finalize()
}

/// Merkle inclusion proof for a single chunk in a binary Merkle tree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkMerkleProof {
    pub chunk_index: u32,
    pub total_chunks: u32,
    /// Sibling digests ordered bottom-up (only for levels where a sibling exists).
    pub siblings: Vec<[u8; 32]>,
}

/// Generate a Merkle inclusion proof for `chunk_index` given all chunk leaf digests.
pub fn proof_for_chunk(leaves: &[[u8; 32]], chunk_index: u32) -> Result<ChunkMerkleProof> {
    let total_chunks =
        u32::try_from(leaves.len()).map_err(|_| ShardError::ArithmeticOverflow("total_chunks"))?;
    if total_chunks == 0 || chunk_index >= total_chunks {
        return Err(ShardError::InvalidMerkleProof {
            chunk_index,
            reason: format!("chunk_index {chunk_index} out of bounds for {total_chunks} chunks"),
        });
    }

    // The sibling subtrees partition every leaf except the requested one.
    // Fold each disjoint slice in place of cloning entire levels. Promotion
    // makes the root of a short rightmost subtree independent of its height.
    let mut siblings = Vec::with_capacity(total_chunks.ilog2() as usize + 1);
    let mut width = 1usize;
    while width < leaves.len() {
        let sibling_start = ((chunk_index as usize / width) ^ 1) * width;
        if sibling_start < leaves.len() {
            let end = (sibling_start + width).min(leaves.len());
            siblings.push(compute_merkle_root(&leaves[sibling_start..end])?);
        }
        width *= 2;
    }

    Ok(ChunkMerkleProof {
        chunk_index,
        total_chunks,
        siblings,
    })
}

/// Verify a Merkle inclusion proof for `chunk_bytes` at `proof.chunk_index` against `expected_root`.
/// For untrusted fetch responses use [`crate::ShardEntry::verify_chunk`] to
/// additionally bind the requested index, tree width and exact byte count.
pub fn verify_chunk_proof(
    chunk_bytes: &[u8],
    proof: &ChunkMerkleProof,
    expected_root: &[u8; 32],
) -> Result<()> {
    if proof.total_chunks == 0 || proof.chunk_index >= proof.total_chunks {
        return Err(ShardError::InvalidMerkleProof {
            chunk_index: proof.chunk_index,
            reason: format!(
                "chunk_index {} out of bounds for total_chunks {}",
                proof.chunk_index, proof.total_chunks
            ),
        });
    }

    let mut acc = hash_chunk_leaf(proof.chunk_index, chunk_bytes);
    let mut idx = proof.chunk_index as usize;
    let mut level_len = proof.total_chunks as usize;
    let mut sibling_iter = proof.siblings.iter();

    while level_len > 1 {
        if idx.is_multiple_of(2) {
            if idx + 1 < level_len {
                let sibling =
                    sibling_iter
                        .next()
                        .ok_or_else(|| ShardError::InvalidMerkleProof {
                            chunk_index: proof.chunk_index,
                            reason: "proof truncated: missing right sibling".to_string(),
                        })?;
                acc = hash_internal_node(&acc, sibling);
            }
            // Else unpaired rightmost node promoted unchanged.
        } else {
            let sibling = sibling_iter
                .next()
                .ok_or_else(|| ShardError::InvalidMerkleProof {
                    chunk_index: proof.chunk_index,
                    reason: "proof truncated: missing left sibling".to_string(),
                })?;
            acc = hash_internal_node(sibling, &acc);
        }

        idx /= 2;
        level_len = level_len.div_ceil(2);
    }

    if sibling_iter.next().is_some() {
        return Err(ShardError::InvalidMerkleProof {
            chunk_index: proof.chunk_index,
            reason: "proof contains unexpected trailing siblings".to_string(),
        });
    }

    if &acc != expected_root {
        return Err(ShardError::InvalidMerkleProof {
            chunk_index: proof.chunk_index,
            reason: format!(
                "computed root {} does not match expected {}",
                hex::encode(acc),
                hex::encode(expected_root)
            ),
        });
    }

    Ok(())
}

/// Encode chunk leaf digests into the raw `chunks.idx` binary format (`n_chunks * 32` bytes).
pub fn encode_chunks_index(leaves: &[[u8; 32]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(leaves.len() * 32);
    for leaf in leaves {
        out.extend_from_slice(leaf);
    }
    out
}

/// Decode raw `chunks.idx` bytes into `expected_n_chunks` 32-byte leaf digests.
pub fn decode_chunks_index(
    bytes: &[u8],
    expected_n_chunks: u32,
    path: &std::path::Path,
) -> Result<Vec<[u8; 32]>> {
    let expected_bytes = u64::from(expected_n_chunks)
        .checked_mul(32)
        .ok_or(ShardError::ArithmeticOverflow("chunks.idx byte length"))?;
    let actual_bytes = bytes.len() as u64;
    if actual_bytes != expected_bytes {
        return Err(ShardError::ChunksIndexMismatch {
            path: path.to_path_buf(),
            expected_bytes,
            actual_bytes,
        });
    }

    let (chunks, _) = bytes.as_chunks::<32>();
    Ok(chunks.to_vec())
}

/// Streaming chunked BLAKE3 hasher that splits an arbitrary byte stream into exact
/// `chunk_size` blocks, recording each leaf digest and total byte length.
pub struct StreamingChunkHasher {
    chunk_size: usize,
    chunk_index: u32,
    cur_hasher: blake3::Hasher,
    cur_len: usize,
    total_bytes: u64,
    leaves: Vec<[u8; 32]>,
}

impl StreamingChunkHasher {
    pub fn new(chunk_size: u32) -> Result<Self> {
        validate_chunk_size(chunk_size)?;
        Ok(Self {
            chunk_size: chunk_size as usize,
            chunk_index: 0,
            cur_hasher: Self::init_chunk_hasher(0),
            cur_len: 0,
            total_bytes: 0,
            leaves: Vec::new(),
        })
    }

    fn init_chunk_hasher(chunk_index: u32) -> blake3::Hasher {
        let mut h = blake3::Hasher::new();
        h.update(CHUNK_DOMAIN);
        h.update(&chunk_index.to_le_bytes());
        h
    }

    /// Feed bytes into the chunker.
    pub fn update(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let remaining = self.chunk_size - self.cur_len;
            let take = remaining.min(data.len());
            self.cur_hasher.update(&data[..take]);
            self.cur_len += take;
            self.total_bytes = self
                .total_bytes
                .checked_add(take as u64)
                .ok_or(ShardError::ArithmeticOverflow("shard total_bytes"))?;
            data = &data[take..];

            if self.cur_len == self.chunk_size {
                let digest = *self.cur_hasher.finalize().as_bytes();
                self.leaves.push(digest);
                self.chunk_index = self
                    .chunk_index
                    .checked_add(1)
                    .ok_or(ShardError::ArithmeticOverflow("chunk_index"))?;
                self.cur_hasher = Self::init_chunk_hasher(self.chunk_index);
                self.cur_len = 0;
            }
        }
        Ok(())
    }

    /// Finalize the stream, returning `(total_bytes, leaves, merkle_root)`.
    pub fn finalize(mut self) -> Result<(u64, Vec<[u8; 32]>, [u8; 32])> {
        if self.cur_len > 0 {
            let digest = *self.cur_hasher.finalize().as_bytes();
            self.leaves.push(digest);
        }
        let root = compute_merkle_root(&self.leaves)?;
        Ok((self.total_bytes, self.leaves, root))
    }
}

/// Wrapper implementing `std::io::Write` that simultaneously writes to an inner writer
/// and feeds a `StreamingChunkHasher`.
pub struct TeeChunkWriter<W: Write> {
    inner: W,
    hasher: StreamingChunkHasher,
}

/// Result of finalizing a `TeeChunkWriter`.
pub struct TeeChunkOutput<W> {
    pub inner: W,
    pub total_bytes: u64,
    pub leaves: Vec<[u8; 32]>,
    pub root: [u8; 32],
}

impl<W: Write> TeeChunkWriter<W> {
    pub fn new(inner: W, chunk_size: u32) -> Result<Self> {
        Ok(Self {
            inner,
            hasher: StreamingChunkHasher::new(chunk_size)?,
        })
    }

    pub fn into_inner_and_finalize(mut self) -> Result<TeeChunkOutput<W>> {
        self.inner.flush().map_err(|e| ShardError::Io {
            path: std::path::PathBuf::from("<shard-writer>"),
            source: e,
        })?;
        let (total_bytes, leaves, root) = self.hasher.finalize()?;
        Ok(TeeChunkOutput {
            inner: self.inner,
            total_bytes,
            leaves,
            root,
        })
    }
}

impl<W: Write> Write for TeeChunkWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.inner.write(buf)?;
        self.hasher
            .update(&buf[..written])
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Bounded-memory streaming writer that writes shard bytes to `shard_writer`, streams every
/// 32-byte BLAKE3 chunk leaf digest directly to `idx_writer` (`chunks.idx`), and accumulates
/// the binary Merkle root in O(log N) stack memory (`~1 KiB`) with zero O(N) leaf buffering (`INV-7`, `S2`).
pub struct StreamingShardWriter<W: Write, I: Write> {
    shard_writer: W,
    idx_writer: I,
    chunk_size: u32,
    chunks_completed: u64,
    cur_hasher: blake3::Hasher,
    cur_len: u32,
    total_bytes: u64,
    merkle: StreamingMerkleRoot,
    error: Option<ShardError>,
}

/// Output produced upon finalizing a `StreamingShardWriter`.
pub struct StreamingShardOutput<W, I> {
    pub shard_writer: W,
    pub idx_writer: I,
    pub total_bytes: u64,
    pub n_chunks: u32,
    pub root: [u8; 32],
}

impl<W: Write, I: Write> StreamingShardWriter<W, I> {
    pub fn new(shard_writer: W, idx_writer: I, chunk_size: u32) -> Result<Self> {
        validate_chunk_size(chunk_size)?;
        Ok(Self {
            shard_writer,
            idx_writer,
            chunk_size,
            chunks_completed: 0,
            cur_hasher: Self::init_chunk_hasher(0),
            cur_len: 0,
            total_bytes: 0,
            merkle: StreamingMerkleRoot::new(),
            error: None,
        })
    }

    fn init_chunk_hasher(chunk_index: u32) -> blake3::Hasher {
        let mut h = blake3::Hasher::new();
        h.update(CHUNK_DOMAIN);
        h.update(&chunk_index.to_le_bytes());
        h
    }

    fn finish_chunk(&mut self) -> Result<()> {
        if self.chunks_completed >= u64::from(u32::MAX) {
            return Err(ShardError::ArithmeticOverflow("n_chunks"));
        }
        let leaf = *self.cur_hasher.finalize().as_bytes();
        self.idx_writer
            .write_all(&leaf)
            .map_err(|e| ShardError::Io {
                path: std::path::PathBuf::from("<chunks-index-writer>"),
                source: e,
            })?;
        self.merkle.push_leaf(leaf)?;
        self.chunks_completed += 1;
        self.cur_len = 0;
        if self.chunks_completed < u64::from(u32::MAX) {
            self.cur_hasher = Self::init_chunk_hasher(self.chunks_completed as u32);
        }
        Ok(())
    }

    fn feed_hash(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            if self.cur_len == 0 && self.chunks_completed >= u64::from(u32::MAX) {
                return Err(ShardError::ArithmeticOverflow("n_chunks"));
            }
            let remaining = (self.chunk_size - self.cur_len) as usize;
            let take = remaining.min(data.len());
            self.cur_hasher.update(&data[..take]);
            self.cur_len += take as u32;
            self.total_bytes = self
                .total_bytes
                .checked_add(take as u64)
                .ok_or(ShardError::ArithmeticOverflow("shard total_bytes"))?;
            data = &data[take..];

            if self.cur_len == self.chunk_size {
                self.finish_chunk()?;
            }
        }
        Ok(())
    }

    /// Take any captured `ShardError` recorded during `Write::write`.
    pub fn take_error(&mut self) -> Option<ShardError> {
        self.error.take()
    }

    /// Finalize any trailing partial chunk, flush both writers, and return the exact Merkle root.
    pub fn into_inner_and_finalize(mut self) -> Result<StreamingShardOutput<W, I>> {
        if let Some(err) = self.error.take() {
            return Err(err);
        }
        if self.cur_len > 0 {
            self.finish_chunk()?;
        }
        self.shard_writer.flush().map_err(|e| ShardError::Io {
            path: std::path::PathBuf::from("<shard-writer>"),
            source: e,
        })?;
        self.idx_writer.flush().map_err(|e| ShardError::Io {
            path: std::path::PathBuf::from("<chunks-index-writer>"),
            source: e,
        })?;
        let n_chunks = u32::try_from(self.chunks_completed)
            .map_err(|_| ShardError::ArithmeticOverflow("n_chunks"))?;
        let root = self.merkle.finalize()?;
        Ok(StreamingShardOutput {
            shard_writer: self.shard_writer,
            idx_writer: self.idx_writer,
            total_bytes: self.total_bytes,
            n_chunks,
            root,
        })
    }
}

impl<W: Write, I: Write> Write for StreamingShardWriter<W, I> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let written = self.shard_writer.write(buf)?;
        if let Err(err) = self.feed_hash(&buf[..written]) {
            let msg = err.to_string();
            if self.error.is_none() {
                self.error = Some(err);
            }
            return Err(std::io::Error::other(msg));
        }
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.shard_writer.flush()?;
        self.idx_writer.flush()
    }
}

use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::binary_manifest::ShardKind;
use crate::classify::{classify_tensor, LayerRange, TensorPlacement};
use crate::error::{Result, ShardError};
use crate::json_bounds::{BoundedJsonReader, JsonPolicy};
use crate::manifest::{
    deserialize_manifest_from_reader, ModelManifest, ShardEntry, MAX_MANIFEST_JSON_BYTES,
};
use crate::merkle::{validate_chunk_size, StreamingMerkleRoot, CHUNK_DOMAIN};
use crate::path_safety::{open_standalone_regular_file_anchored, BoundedReader, CheckedDir};
use crate::safetensors_io::{
    parse_safetensors_header_for_expected, SafetensorsHeader, VerifiedExpectedHeader,
    MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::splitter::read_up_to;

/// Fixed streaming read buffer for shard chunk verification (`64 KiB`).
const VERIFY_READ_BUF_BYTES: usize = 64 * 1024;

/// Fixed streaming buffer for `chunks.idx` reads (`8 KiB`).
const IDX_READ_BUF_BYTES: usize = 8 * 1024;

/// Maximum extra tensor names rendered in a single diagnostic error message (`INV-7`, `S2`).
#[allow(dead_code)]
const MAX_DIAGNOSTIC_EXTRA_TENSORS: usize = 8;

/// Summary returned upon successful fail-closed shard verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub model_id: String,
    pub verified_shards: usize,
    pub verified_chunks: u64,
    pub verified_tensors: usize,
    pub total_bytes: u64,
}

/// Verified open shard descriptor pinned to a validated `ModelManifest` for reassembly.
pub(crate) struct VerifiedShardHandle {
    pub(crate) shard_id: String,
    pub(crate) path: PathBuf,
    pub(crate) file: File,
    pub(crate) header: VerifiedExpectedHeader,
    /// Per-tensor BLAKE3 digests indexed 1-to-1 with `shard.expected_tensors` when
    /// `collect_tensor_digests` is true (empty otherwise).
    pub(crate) tensor_digests: Vec<[u8; 32]>,
}

/// Load and strictly validate `manifest.json` while anchoring the store root directory
/// without following any symlinks along any path component (`INV-2`, `INV-7`, `S2`).
///
/// When `retain_source_metadata` is `false` (`verify` / `verify --stage-range`),
/// `source_metadata` is stream-validated for syntax, key uniqueness, and limits without
/// retaining values in RAM.
pub(crate) fn load_manifest_anchored(
    manifest_path: &Path,
    retain_source_metadata: bool,
) -> Result<(CheckedDir, ModelManifest)> {
    let (store_dir, full_path, file, file_len) =
        open_standalone_regular_file_anchored(manifest_path)?;
    if file_len > MAX_MANIFEST_JSON_BYTES {
        return Err(ShardError::FileTooLarge {
            path: full_path,
            size: file_len,
            max: MAX_MANIFEST_JSON_BYTES,
        });
    }
    let mut reader = BufReader::with_capacity(
        VERIFY_READ_BUF_BYTES,
        BoundedJsonReader::new(
            BoundedReader::new(file, MAX_MANIFEST_JSON_BYTES),
            JsonPolicy::Manifest,
        ),
    );
    let mut deferred_error: Option<ShardError> = None;
    let parsed_res =
        deserialize_manifest_from_reader(&mut reader, retain_source_metadata, &mut deferred_error);
    let mut json_guard = reader.into_inner();
    let json_err = json_guard.take_error();
    let bounded = json_guard.into_inner();
    if bounded.exceeded() {
        return Err(ShardError::FileTooLarge {
            path: full_path,
            size: bounded.read_bytes(),
            max: MAX_MANIFEST_JSON_BYTES,
        });
    }
    if let Some(err) = json_err {
        return Err(err);
    }
    if let Some(err) = deferred_error {
        return Err(err);
    }
    let manifest = parsed_res.map_err(|e| ShardError::json(full_path.display().to_string(), e))?;
    manifest.validate()?;
    Ok((store_dir, manifest))
}

/// Load and strictly validate `manifest.json` without allowing symlinks on any ancestor or target.
pub fn load_manifest_file(manifest_path: &Path) -> Result<ModelManifest> {
    let (_, manifest) = load_manifest_anchored(manifest_path, true)?;
    Ok(manifest)
}

/// Verify an entire shard store directory containing `manifest.json` (`INV-2`, `S2`).
pub fn verify_manifest_dir(dir: &Path) -> Result<VerificationReport> {
    verify_manifest_file(&dir.join("manifest.json"))
}

/// Verify all shards referenced by `manifest_path` fail-closed (`INV-2`, `S2`).
pub fn verify_manifest_file(manifest_path: &Path) -> Result<VerificationReport> {
    let (store_dir, manifest) = load_manifest_anchored(manifest_path, false)?;

    let mut report = VerificationReport {
        model_id: manifest.model_id.clone(),
        verified_shards: 0,
        verified_chunks: 0,
        verified_tensors: 0,
        total_bytes: 0,
    };

    for shard in &manifest.shards {
        verify_shard_anchored(&store_dir, &manifest, shard, false, false)?;
        report.verified_shards += 1;
        report.verified_chunks += u64::from(shard.n_chunks);
        report.verified_tensors += shard.expected_tensors.len();
        report.total_bytes = report
            .total_bytes
            .checked_add(shard.total_bytes)
            .ok_or(ShardError::ArithmeticOverflow("verified total_bytes"))?;
    }

    Ok(report)
}

/// Verify all shards supplying expected tensors for stage `range` fail-closed (`INV-2`, `S2`).
///
/// Validates the full manifest schema (including tensor-to-stage binding and path safety for
/// all entries) before opening any shard files, checks that `LayerRange` shards align cleanly
/// with `[range.start, range.end)` (accepting any contiguous union of published `LayerRange`
/// shards rather than arbitrary internal architectural cuts in `legal_cut_indices`), and
/// verifies EVERY `LayerRange` and supplemental shard (`Attn`, `DenseMlp`, `RoutedExpert`,
/// `SharedExpert`) overlapping `range` — asserting exact per-layer byte completeness for
/// every layer in `range`.
pub fn verify_stage_range(manifest_path: &Path, range: LayerRange) -> Result<VerificationReport> {
    let (store_dir, manifest) = load_manifest_anchored(manifest_path, false)?;

    if range.start >= range.end || range.end > manifest.num_layers {
        return Err(ShardError::StageRangeNotFound {
            start: range.start,
            end: range.end,
        });
    }

    let mut matched_layer_ranges: Vec<&ShardEntry> = manifest
        .shards
        .iter()
        .filter(|s| {
            s.kind == ShardKind::LayerRange
                && s.layer_range
                    .is_some_and(|r| r.start >= range.start && r.end <= range.end)
        })
        .collect();
    matched_layer_ranges.sort_by_key(|s| s.layer_range.map_or(0, |r| r.start));

    // Assert matched `LayerRange` shards cover [range.start, range.end) contiguously with zero gaps.
    let mut cursor = range.start;
    for shard in &matched_layer_ranges {
        let r = shard.layer_range.ok_or(ShardError::StageRangeNotFound {
            start: range.start,
            end: range.end,
        })?;
        if r.start != cursor {
            return Err(ShardError::StageRangeNotFound {
                start: range.start,
                end: range.end,
            });
        }
        cursor = r.end;
    }
    if matched_layer_ranges.is_empty() || cursor != range.end {
        return Err(ShardError::StageRangeNotFound {
            start: range.start,
            end: range.end,
        });
    }

    // Select EVERY shard supplying tensors for any layer in `range`, including supplemental
    // `Attn`, `DenseMlp`, `RoutedExpert`, and `SharedExpert` shards with exact or overlapping ranges.
    let selected: Vec<&ShardEntry> = manifest
        .shards
        .iter()
        .filter(|s| match s.kind {
            ShardKind::LayerRange => s
                .layer_range
                .is_some_and(|r| r.start >= range.start && r.end <= range.end),
            ShardKind::Attn
            | ShardKind::DenseMlp
            | ShardKind::RoutedExpert
            | ShardKind::SharedExpert => s
                .layer_range
                .is_some_and(|r| r.start < range.end && r.end > range.start),
            ShardKind::Embed | ShardKind::Norm | ShardKind::LmHead => false,
        })
        .collect();

    let mut report = VerificationReport {
        model_id: manifest.model_id.clone(),
        verified_shards: 0,
        verified_chunks: 0,
        verified_tensors: 0,
        total_bytes: 0,
    };

    let mut verified_stage_layer_bytes: u64 = 0;
    for shard in &selected {
        verify_shard_anchored(&store_dir, &manifest, shard, false, false)?;
        report.verified_shards += 1;
        report.verified_chunks += u64::from(shard.n_chunks);
        report.verified_tensors += shard.expected_tensors.len();
        report.total_bytes = report
            .total_bytes
            .checked_add(shard.total_bytes)
            .ok_or(ShardError::ArithmeticOverflow("verified stage total_bytes"))?;

        for t in &shard.expected_tensors {
            if let TensorPlacement::Layer { layer_idx, .. } =
                classify_tensor(&t.name, manifest.num_layers)?
            {
                if range.contains(layer_idx) {
                    verified_stage_layer_bytes = verified_stage_layer_bytes
                        .checked_add(t.byte_len)
                        .ok_or(ShardError::ArithmeticOverflow("verified stage layer bytes"))?;
                }
            }
        }
    }

    // Mathematical completeness check: every tensor byte belonging to `[range.start, range.end)`
    // declared in `manifest.per_layer_bytes` MUST have been verified.
    let mut expected_stage_layer_bytes: u64 = 0;
    for layer_idx in range.start..range.end {
        expected_stage_layer_bytes = expected_stage_layer_bytes
            .checked_add(manifest.per_layer_bytes[layer_idx as usize])
            .ok_or(ShardError::ArithmeticOverflow("expected stage layer bytes"))?;
    }
    if verified_stage_layer_bytes != expected_stage_layer_bytes {
        return Err(ShardError::ManifestValidation(format!(
            "stage [{}, {}) verification covered {verified_stage_layer_bytes} tensor bytes, expected {expected_stage_layer_bytes}",
            range.start, range.end
        )));
    }

    Ok(report)
}

/// Fail-closed verification of one shard entry bound strictly to `manifest`, verifying
/// `manifest.validate()`, exact entry equality by `shard_id` BEFORE opening any files,
/// `chunks.idx`, BLAKE3 Merkle root, exact file size, and exact `safetensors` tensor descriptors (`INV-2`, `S2`).
pub fn verify_shard_entry(
    store_root: &Path,
    manifest: &ModelManifest,
    shard: &ShardEntry,
) -> Result<SafetensorsHeader> {
    manifest.validate()?;
    let pinned_entry = manifest
        .shards
        .iter()
        .find(|s| s.shard_id == shard.shard_id)
        .ok_or_else(|| {
            ShardError::ManifestValidation(format!(
                "shard '{}' is not declared in manifest '{}'",
                shard.shard_id, manifest.model_id
            ))
        })?;
    if pinned_entry != shard {
        return Err(ShardError::ManifestValidation(format!(
            "supplied shard entry '{}' does not match manifest '{}' entry",
            shard.shard_id, manifest.model_id
        )));
    }

    let store_dir = CheckedDir::open_existing(store_root)?;
    let verified = verify_shard_anchored(&store_dir, manifest, pinned_entry, false, true)?;
    verified
        .header
        .into_safetensors_header(&pinned_entry.expected_tensors)
}

/// Streaming chunk verifier comparing each chunk incrementally against `chunks.idx`
/// and accumulating the binary Merkle root in O(log N) stack memory.
struct StreamingChunkVerifier<'a> {
    shard_id: &'a str,
    idx_path: &'a Path,
    idx_reader: BufReader<&'a mut File>,
    chunk_size: u32,
    expected_n_chunks: u32,
    expected_idx_bytes: u64,
    chunk_index: u32,
    cur_hasher: blake3::Hasher,
    cur_len: u32,
    bytes_fed: u64,
    merkle: StreamingMerkleRoot,
}

impl<'a> StreamingChunkVerifier<'a> {
    fn new(
        shard_id: &'a str,
        idx_path: &'a Path,
        idx_file: &'a mut File,
        chunk_size: u32,
        expected_n_chunks: u32,
        expected_idx_bytes: u64,
    ) -> Self {
        Self {
            shard_id,
            idx_path,
            idx_reader: BufReader::with_capacity(IDX_READ_BUF_BYTES, idx_file),
            chunk_size,
            expected_n_chunks,
            expected_idx_bytes,
            chunk_index: 0,
            cur_hasher: Self::init_chunk_hasher(0),
            cur_len: 0,
            bytes_fed: 0,
            merkle: StreamingMerkleRoot::new(),
        }
    }

    fn init_chunk_hasher(chunk_index: u32) -> blake3::Hasher {
        let mut h = blake3::Hasher::new();
        h.update(CHUNK_DOMAIN);
        h.update(&chunk_index.to_le_bytes());
        h
    }

    fn read_next_expected_leaf(&mut self) -> Result<[u8; 32]> {
        let mut leaf = [0u8; 32];
        match self.idx_reader.read_exact(&mut leaf) {
            Ok(()) => Ok(leaf),
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                Err(ShardError::ChunksIndexMismatch {
                    path: self.idx_path.to_path_buf(),
                    expected_bytes: self.expected_idx_bytes,
                    actual_bytes: u64::from(self.chunk_index) * 32,
                })
            }
            Err(e) => Err(ShardError::io(self.idx_path, e)),
        }
    }

    fn finish_current_chunk(&mut self) -> Result<()> {
        if self.chunk_index >= self.expected_n_chunks {
            return Err(ShardError::FileSizeMismatch {
                path: self.idx_path.to_path_buf(),
                expected: u64::from(self.expected_n_chunks),
                actual: u64::from(self.chunk_index).saturating_add(1),
            });
        }
        let actual_leaf = *self.cur_hasher.finalize().as_bytes();
        let expected_leaf = self.read_next_expected_leaf()?;
        if actual_leaf != expected_leaf {
            return Err(ShardError::ChunkHashMismatch {
                shard_id: self.shard_id.to_string(),
                chunk_index: self.chunk_index,
                expected: hex::encode(expected_leaf),
                actual: hex::encode(actual_leaf),
            });
        }
        self.merkle.push_leaf(actual_leaf)?;
        self.chunk_index = self
            .chunk_index
            .checked_add(1)
            .ok_or(ShardError::ArithmeticOverflow("verify chunk_idx"))?;
        self.cur_hasher = Self::init_chunk_hasher(self.chunk_index);
        self.cur_len = 0;
        Ok(())
    }

    fn update(&mut self, mut data: &[u8]) -> Result<()> {
        while !data.is_empty() {
            let remaining = (self.chunk_size - self.cur_len) as usize;
            let take = remaining.min(data.len());
            self.cur_hasher.update(&data[..take]);
            self.cur_len += take as u32;
            self.bytes_fed = self
                .bytes_fed
                .checked_add(take as u64)
                .ok_or(ShardError::ArithmeticOverflow("verify bytes_fed"))?;
            data = &data[take..];

            if self.cur_len == self.chunk_size {
                self.finish_current_chunk()?;
            }
        }
        Ok(())
    }

    fn finalize(mut self, expected_root: &[u8; 32]) -> Result<()> {
        if self.cur_len > 0 {
            self.finish_current_chunk()?;
        }
        if self.chunk_index != self.expected_n_chunks {
            return Err(ShardError::MerkleRootMismatch {
                shard_id: self.shard_id.to_string(),
                expected: hex::encode(expected_root),
                actual: format!(
                    "<chunk count {} != {}>",
                    self.chunk_index, self.expected_n_chunks
                ),
            });
        }
        // Detect concurrent growth of `chunks.idx`.
        let mut extra = [0u8; 1];
        if self
            .idx_reader
            .read(&mut extra)
            .map_err(|e| ShardError::io(self.idx_path, e))?
            != 0
        {
            return Err(ShardError::ChunksIndexMismatch {
                path: self.idx_path.to_path_buf(),
                expected_bytes: self.expected_idx_bytes,
                actual_bytes: self.expected_idx_bytes.saturating_add(1),
            });
        }

        let computed_root = self.merkle.finalize()?;
        if &computed_root != expected_root {
            return Err(ShardError::MerkleRootMismatch {
                shard_id: self.shard_id.to_string(),
                expected: hex::encode(expected_root),
                actual: hex::encode(computed_root),
            });
        }
        Ok(())
    }
}

/// Fail-closed streaming verification of one shard anchored to a checked store directory (`INV-2`, `INV-7`, `S2`).
pub(crate) fn verify_shard_anchored(
    store_dir: &CheckedDir,
    manifest: &ModelManifest,
    shard: &ShardEntry,
    collect_tensor_digests: bool,
    retain_metadata: bool,
) -> Result<VerifiedShardHandle> {
    // Validate chunk_size and shard entry metadata even when called directly.
    validate_chunk_size(manifest.chunk_size)?;
    shard.validate_entry(manifest.num_layers, manifest.chunk_size)?;

    let expected_idx_bytes = u64::from(shard.n_chunks)
        .checked_mul(32)
        .ok_or(ShardError::ArithmeticOverflow("chunks.idx byte length"))?;

    // 1. Open `chunks.idx` anchored to `store_dir` (no symlinks) and check opened length
    //    BEFORE reading or allocating anything (`INV-7`, `S2`).
    let (idx_path, mut idx_file, idx_opened_len) =
        store_dir.open_regular_rel(&shard.chunks_index_path)?;
    if idx_opened_len != expected_idx_bytes {
        return Err(ShardError::ChunksIndexMismatch {
            path: idx_path,
            expected_bytes: expected_idx_bytes,
            actual_bytes: idx_opened_len,
        });
    }

    // 2. Open the shard `.safetensors` file anchored to `store_dir` and check exact length
    //    BEFORE reading or allocating anything.
    let (shard_path, mut shard_file, actual_len) =
        store_dir.open_regular_rel(&shard.relative_path)?;
    if actual_len != shard.total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path,
            expected: shard.total_bytes,
            actual: actual_len,
        });
    }

    let (header, tensor_digests) = verify_open_shard_files_with_hooks(
        &mut shard_file,
        &shard_path,
        &mut idx_file,
        &idx_path,
        shard,
        manifest.chunk_size,
        collect_tensor_digests,
        retain_metadata,
        || Ok(()),
        || Ok(()),
    )?;

    Ok(VerifiedShardHandle {
        shard_id: shard.shard_id.clone(),
        path: shard_path,
        file: shard_file,
        header,
        tensor_digests,
    })
}

/// Streaming reader that BLAKE3-hashes every header byte read while counting exact byte length.
struct HeaderRecheckReader<R> {
    inner: R,
    hasher: blake3::Hasher,
    bytes_read: u64,
}

impl<R> HeaderRecheckReader<R> {
    fn new(inner: R, len_prefix: &[u8; 8]) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(len_prefix);
        Self {
            inner,
            hasher,
            bytes_read: 0,
        }
    }
}

impl<R: Read> Read for HeaderRecheckReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
            self.bytes_read = self.bytes_read.saturating_add(n as u64);
        }
        Ok(n)
    }
}

/// Fail-closed bounded-memory verification directly on already-open `(shard_file, idx_file)` descriptors.
///
/// Streams `chunks.idx` in 8 KiB blocks and `shard_file` in 64 KiB blocks using O(log N) Merkle
/// stack memory (~1 KiB), stream-parses and authenticates the safetensors header directly against
/// `shard.expected_tensors` and `pass_a_header_digest` without buffering raw header bytes (rejecting
/// on the first unknown/excess tensor before reading the remainder), and when `collect_tensor_digests`
/// is true authenticates every tensor's BLAKE3 digest against `expected_root` in Pass B (`INV-2`, `INV-7`, `S2`, `R07`).
pub(crate) fn verify_open_shard_files(
    shard_file: &mut File,
    shard_path: &Path,
    idx_file: &mut File,
    idx_path: &Path,
    shard: &ShardEntry,
    chunk_size: u32,
    collect_tensor_digests: bool,
) -> Result<(VerifiedExpectedHeader, Vec<[u8; 32]>)> {
    verify_open_shard_files_with_hooks(
        shard_file,
        shard_path,
        idx_file,
        idx_path,
        shard,
        chunk_size,
        collect_tensor_digests,
        false,
        || Ok(()),
        || Ok(()),
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_open_shard_files_with_hooks<F1, F2>(
    shard_file: &mut File,
    shard_path: &Path,
    idx_file: &mut File,
    idx_path: &Path,
    shard: &ShardEntry,
    chunk_size: u32,
    collect_tensor_digests: bool,
    retain_metadata: bool,
    after_idx_pass_hook: F1,
    after_pass_a_hook: F2,
) -> Result<(VerifiedExpectedHeader, Vec<[u8; 32]>)>
where
    F1: FnOnce() -> Result<()>,
    F2: FnOnce() -> Result<()>,
{
    let expected_root = shard.chunk_root_bytes()?;
    let expected_idx_bytes = u64::from(shard.n_chunks)
        .checked_mul(32)
        .ok_or(ShardError::ArithmeticOverflow("chunks.idx byte length"))?;

    let idx_len = idx_file
        .metadata()
        .map_err(|e| ShardError::io(idx_path, e))?
        .len();
    if idx_len != expected_idx_bytes {
        return Err(ShardError::ChunksIndexMismatch {
            path: idx_path.to_path_buf(),
            expected_bytes: expected_idx_bytes,
            actual_bytes: idx_len,
        });
    }

    let shard_len = shard_file
        .metadata()
        .map_err(|e| ShardError::io(shard_path, e))?
        .len();
    if shard_len != shard.total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path.to_path_buf(),
            expected: shard.total_bytes,
            actual: shard_len,
        });
    }

    // 1. Stream `chunks.idx` in 8 KiB blocks using O(log N) Merkle frontier (~9 KiB RAM).
    idx_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(idx_path, e))?;
    {
        let mut idx_reader = BufReader::with_capacity(IDX_READ_BUF_BYTES, &mut *idx_file);
        let mut idx_merkle = StreamingMerkleRoot::new();
        let mut leaf = [0u8; 32];
        for i in 0..shard.n_chunks {
            match idx_reader.read_exact(&mut leaf) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                    return Err(ShardError::ChunksIndexMismatch {
                        path: idx_path.to_path_buf(),
                        expected_bytes: expected_idx_bytes,
                        actual_bytes: u64::from(i) * 32,
                    });
                }
                Err(e) => return Err(ShardError::io(idx_path, e)),
            }
            idx_merkle.push_leaf(leaf)?;
        }
        // Reject concurrent file growth beyond `expected_idx_bytes`.
        let mut extra = [0u8; 1];
        if idx_reader
            .read(&mut extra)
            .map_err(|e| ShardError::io(idx_path, e))?
            != 0
        {
            return Err(ShardError::ChunksIndexMismatch {
                path: idx_path.to_path_buf(),
                expected_bytes: expected_idx_bytes,
                actual_bytes: expected_idx_bytes.saturating_add(1),
            });
        }
        let idx_root = idx_merkle.finalize()?;
        if idx_root != expected_root {
            return Err(ShardError::MerkleRootMismatch {
                shard_id: shard.shard_id.clone(),
                expected: hex::encode(expected_root),
                actual: hex::encode(idx_root),
            });
        }
    }

    after_idx_pass_hook()?;

    // 2. Pass A: Stream every chunk with fixed 64 KiB buffer, checking every chunk digest
    //    against `chunks.idx` and finalizing against `expected_root` BEFORE allocating ANY
    //    header buffer driven by the 8-byte length prefix (`INV-2`, `INV-7`, `R07`, `S2`).
    //    Simultaneously compute a stack-only BLAKE3 digest of `[0..8+captured_header_len)` so
    //    the subsequent bounded header read is cryptographically bound to this root-verified stream.
    let mut read_buf = vec![0u8; VERIFY_READ_BUF_BYTES];
    let mut len_buf = [0u8; 8];
    let mut header_len_known = false;
    let mut captured_header_len: u64 = 0;
    let mut header_target_end: Option<u64> = None;
    let mut header_section_hasher = blake3::Hasher::new();
    {
        shard_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| ShardError::io(shard_path, e))?;
        idx_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| ShardError::io(idx_path, e))?;
        let mut verifier = StreamingChunkVerifier::new(
            &shard.shard_id,
            idx_path,
            idx_file,
            chunk_size,
            shard.n_chunks,
            expected_idx_bytes,
        );

        let mut file_pos: u64 = 0;
        let mut remaining = shard.total_bytes;
        while remaining > 0 {
            let want = (read_buf.len() as u64).min(remaining) as usize;
            let n = read_up_to(shard_file, &mut read_buf[..want], shard_path)?;
            if n < want {
                return Err(ShardError::FileSizeMismatch {
                    path: shard_path.to_path_buf(),
                    expected: shard.total_bytes,
                    actual: shard.total_bytes - remaining + (n as u64),
                });
            }
            verifier.update(&read_buf[..n])?;

            let slice_start = file_pos;
            let slice_end = file_pos + (n as u64);

            // Capture header length prefix `[0..8)` into stack array (zero heap allocation).
            if slice_start < 8 {
                let copy_end = slice_end.min(8);
                let dst_start = slice_start as usize;
                let dst_end = copy_end as usize;
                let src_len = dst_end - dst_start;
                len_buf[dst_start..dst_end].copy_from_slice(&read_buf[..src_len]);
            }

            if !header_len_known && slice_end >= 8 {
                header_len_known = true;
                captured_header_len = u64::from_le_bytes(len_buf);
                if captured_header_len > 0 && captured_header_len <= MAX_SAFETENSORS_HEADER_BYTES {
                    if let Some(end) = 8u64.checked_add(captured_header_len) {
                        if end <= shard.total_bytes {
                            header_target_end = Some(end);
                            header_section_hasher.update(&len_buf);
                        }
                    }
                }
            }

            // Hash `[8..8+captured_header_len)` in-stream with zero heap allocation.
            if let Some(target_end) = header_target_end {
                if slice_end > 8 && slice_start < target_end {
                    let cap_start = slice_start.max(8);
                    let cap_end = slice_end.min(target_end);
                    let buf_off = (cap_start - slice_start) as usize;
                    let buf_len = (cap_end - cap_start) as usize;
                    header_section_hasher.update(&read_buf[buf_off..buf_off + buf_len]);
                }
            }

            file_pos = slice_end;
            remaining -= n as u64;
        }

        // Detect concurrent file growth past `shard.total_bytes`.
        let mut extra = [0u8; 1];
        if read_up_to(shard_file, &mut extra, shard_path)? != 0 {
            return Err(ShardError::FileSizeMismatch {
                path: shard_path.to_path_buf(),
                expected: shard.total_bytes,
                actual: shard.total_bytes.saturating_add(1),
            });
        }

        verifier.finalize(&expected_root)?;
    }

    // Validate header framing ONLY AFTER the full shard stream (including chunk 0 containing
    // `len_buf` and every chunk containing the header) has been authenticated against `expected_root`.
    if shard.total_bytes < 8 {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "file '{}' is too short ({} bytes, minimum 8)",
            shard_path.display(),
            shard.total_bytes
        )));
    }
    if captured_header_len == 0 {
        return Err(ShardError::InvalidSafetensorsHeader(
            "header length must be > 0".to_string(),
        ));
    }
    if captured_header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ShardError::HeaderTooLarge {
            size: captured_header_len,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    let data_start = 8u64
        .checked_add(captured_header_len)
        .ok_or(ShardError::ArithmeticOverflow("safetensors data_start"))?;
    if data_start > shard.total_bytes {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "header extends past EOF: 8 + {captured_header_len} > {}",
            shard.total_bytes
        )));
    }

    let pass_a_header_digest = *header_section_hasher.finalize().as_bytes();

    // Stream-parse the authenticated header directly from the same open descriptor against
    // `shard.expected_tensors` with ZERO raw header buffer allocation, rejecting on the first
    // unknown/excess tensor before scanning the rest, and binding every byte read against
    // `pass_a_header_digest` so concurrent in-place mutations cannot substitute unauthenticated
    // header bytes (`INV-2`, `INV-7`, `S2`).
    shard_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(shard_path, e))?;
    let mut recheck_len_buf = [0u8; 8];
    let len_read = read_up_to(shard_file, &mut recheck_len_buf, shard_path)?;
    if len_read < 8 {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path.to_path_buf(),
            expected: shard.total_bytes,
            actual: len_read as u64,
        });
    }
    if recheck_len_buf != len_buf {
        return Err(ShardError::PayloadIntegrityMismatch {
            shard_id: shard.shard_id.clone(),
            tensor: "<header>".to_string(),
            expected: hex::encode(len_buf),
            actual: hex::encode(recheck_len_buf),
        });
    }

    let (header, recheck_reader) = parse_safetensors_header_for_expected(
        HeaderRecheckReader::new(
            (&mut *shard_file).take(captured_header_len),
            &recheck_len_buf,
        ),
        captured_header_len,
        shard.total_bytes,
        shard_path,
        &shard.shard_id,
        &shard.expected_tensors,
        retain_metadata,
    )?;
    if recheck_reader.bytes_read != captured_header_len {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path.to_path_buf(),
            expected: shard.total_bytes,
            actual: 8u64.saturating_add(recheck_reader.bytes_read),
        });
    }
    let recheck_digest = *recheck_reader.hasher.finalize().as_bytes();
    if recheck_digest != pass_a_header_digest {
        return Err(ShardError::PayloadIntegrityMismatch {
            shard_id: shard.shard_id.clone(),
            tensor: "<header>".to_string(),
            expected: hex::encode(pass_a_header_digest),
            actual: hex::encode(recheck_digest),
        });
    }

    after_pass_a_hook()?;

    let mut tensor_digests: Vec<[u8; 32]> = Vec::new();
    if collect_tensor_digests {
        tensor_digests
            .try_reserve_exact(shard.expected_tensors.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (shard.expected_tensors.len() as u64).saturating_mul(32),
                context: "verified tensor digests".to_string(),
            })?;
        tensor_digests.resize(shard.expected_tensors.len(), [0u8; 32]);

        // 3. Pass B (reassembly only): Stream the entire file from offset 0 through EOF on the
        //    same open descriptors, authenticating the header section against `pass_a_header_digest`,
        //    computing every tensor's BLAKE3 digest in file order, and finalizing the full stream
        //    against the manifest-pinned `expected_root` (`INV-2`, `S2`).
        shard_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| ShardError::io(shard_path, e))?;
        idx_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| ShardError::io(idx_path, e))?;

        let mut verifier = StreamingChunkVerifier::new(
            &shard.shard_id,
            idx_path,
            idx_file,
            chunk_size,
            shard.n_chunks,
            expected_idx_bytes,
        );

        let mut header_recheck = blake3::Hasher::new();
        let mut header_rem = header.data_start;
        while header_rem > 0 {
            let want = (read_buf.len() as u64).min(header_rem) as usize;
            let n = read_up_to(shard_file, &mut read_buf[..want], shard_path)?;
            if n < want {
                return Err(ShardError::FileSizeMismatch {
                    path: shard_path.to_path_buf(),
                    expected: shard.total_bytes,
                    actual: verifier.bytes_fed + (n as u64),
                });
            }
            verifier.update(&read_buf[..n])?;
            header_recheck.update(&read_buf[..n]);
            header_rem -= n as u64;
        }
        let actual_hdr_digest = *header_recheck.finalize().as_bytes();
        if actual_hdr_digest != pass_a_header_digest {
            return Err(ShardError::PayloadIntegrityMismatch {
                shard_id: shard.shard_id.clone(),
                tensor: "<header>".to_string(),
                expected: hex::encode(pass_a_header_digest),
                actual: hex::encode(actual_hdr_digest),
            });
        }

        for &(start, end, exp_idx) in &header.ordered_offsets {
            let mut tensor_rem = end - start;
            let mut tensor_hasher = blake3::Hasher::new();
            while tensor_rem > 0 {
                let want = (read_buf.len() as u64).min(tensor_rem) as usize;
                let n = read_up_to(shard_file, &mut read_buf[..want], shard_path)?;
                if n < want {
                    return Err(ShardError::FileSizeMismatch {
                        path: shard_path.to_path_buf(),
                        expected: shard.total_bytes,
                        actual: verifier.bytes_fed + (n as u64),
                    });
                }
                verifier.update(&read_buf[..n])?;
                tensor_hasher.update(&read_buf[..n]);
                tensor_rem -= n as u64;
            }
            tensor_digests[exp_idx] = *tensor_hasher.finalize().as_bytes();
        }

        // Confirm EOF (no concurrent growth) and finalize Pass B against `expected_root`.
        let mut extra = [0u8; 1];
        if read_up_to(shard_file, &mut extra, shard_path)? != 0 {
            return Err(ShardError::FileSizeMismatch {
                path: shard_path.to_path_buf(),
                expected: shard.total_bytes,
                actual: shard.total_bytes.saturating_add(1),
            });
        }
        verifier.finalize(&expected_root)?;
    }

    Ok((header, tensor_digests))
}

#[allow(dead_code)]
pub(crate) fn verify_expected_tensors_against_header(
    shard: &ShardEntry,
    header: &SafetensorsHeader,
) -> Result<()> {
    // Check for missing expected tensors or mismatched metadata.
    for exp in &shard.expected_tensors {
        let Some(actual) = header.tensors.get(&exp.name) else {
            return Err(ShardError::TensorListMismatch {
                shard_id: shard.shard_id.clone(),
                details: format!("missing required tensor '{}'", exp.name),
            });
        };
        if actual.dtype != exp.dtype {
            return Err(ShardError::TensorListMismatch {
                shard_id: shard.shard_id.clone(),
                details: format!(
                    "tensor '{}' dtype mismatch: expected {}, found {}",
                    exp.name, exp.dtype, actual.dtype
                ),
            });
        }
        if actual.shape != exp.shape {
            return Err(ShardError::TensorListMismatch {
                shard_id: shard.shard_id.clone(),
                details: format!(
                    "tensor '{}' shape mismatch: expected {:?}, found {:?}",
                    exp.name, exp.shape, actual.shape
                ),
            });
        }
        if actual.byte_len() != exp.byte_len {
            return Err(ShardError::TensorListMismatch {
                shard_id: shard.shard_id.clone(),
                details: format!(
                    "tensor '{}' byte_len mismatch: expected {}, found {}",
                    exp.name,
                    exp.byte_len,
                    actual.byte_len()
                ),
            });
        }
    }

    // Check for unexpected extra tensors with bounded diagnostic formatting (`INV-7`).
    if header.tensors.len() != shard.expected_tensors.len() {
        let expected_names: std::collections::HashSet<&str> = shard
            .expected_tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        let mut extras: Vec<&str> = Vec::with_capacity(MAX_DIAGNOSTIC_EXTRA_TENSORS);
        let mut total_extras: usize = 0;
        for name in header.tensors.keys() {
            if !expected_names.contains(name.as_str()) {
                total_extras += 1;
                if extras.len() < MAX_DIAGNOSTIC_EXTRA_TENSORS {
                    extras.push(name.as_str());
                }
            }
        }
        let suffix = if total_extras > extras.len() {
            format!(" (... and {} more)", total_extras - extras.len())
        } else {
            String::new()
        };
        return Err(ShardError::TensorListMismatch {
            shard_id: shard.shard_id.clone(),
            details: format!("unexpected extra tensor(s): {}{suffix}", extras.join(", ")),
        });
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{Seek, SeekFrom, Write};

    use tempfile::tempdir;

    use super::*;
    use crate::classify::LayerRange;
    use crate::merkle::{encode_chunks_index, StreamingChunkHasher};
    use crate::safetensors_io::{write_safetensors_from_slices, TensorDtype};
    use crate::splitter::{split_model, SplitOptions};

    fn make_writable(path: &Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(path).unwrap().permissions();
            perms.set_mode(perms.mode() | 0o200);
            fs::set_permissions(path, perms).unwrap();
        }
    }

    fn mutate_header_and_index_in_place(shard_path: &Path, idx_path: &Path, chunk_size: u32) {
        make_writable(shard_path);
        make_writable(idx_path);
        let mut raw = fs::read(shard_path).unwrap();
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        // Replace a valid JSON shape digit or add harmless whitespace? Better: swap two equal-length
        // shape dimensions (`[8,8]` -> `[4,16]` won't keep byte length, `[16,4]` -> `[8,8]` won't keep
        // string length; `[16,16]` -> `[32,08]` invalid JSON; `[16,16]` -> `[64, 4]` exact same length!).
        let hdr_str = std::str::from_utf8(&raw[8..8 + header_len]).unwrap();
        assert!(
            hdr_str.contains("[16,16]"),
            "expected [16,16] in header: {hdr_str}"
        );
        let mutated_hdr = hdr_str.replacen("[16,16]", "[64, 4]", 1);
        assert_eq!(mutated_hdr.len(), header_len);
        raw[8..8 + header_len].copy_from_slice(mutated_hdr.as_bytes());

        // Overwrite shard IN PLACE (same inode, exact same byte size).
        let mut sf = OpenOptions::new().write(true).open(shard_path).unwrap();
        sf.seek(SeekFrom::Start(0)).unwrap();
        sf.write_all(&raw).unwrap();
        sf.sync_all().unwrap();

        // Recompute chunks.idx for the mutated shard and overwrite IN PLACE (same inode, exact same size).
        let mut hasher = StreamingChunkHasher::new(chunk_size).unwrap();
        hasher.update(&raw).unwrap();
        let (_, leaves, _) = hasher.finalize().unwrap();
        let new_idx = encode_chunks_index(&leaves);
        let mut idxf = OpenOptions::new().write(true).open(idx_path).unwrap();
        idxf.seek(SeekFrom::Start(0)).unwrap();
        idxf.write_all(&new_idx).unwrap();
        idxf.sync_all().unwrap();
    }

    #[test]
    fn simultaneous_inplace_header_and_index_mutation_between_passes_rejected() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 16,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![16, 16], vec![0x42u8; 1024]),
        );
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let mut opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 1).unwrap()]);
        opts.chunk_size = 128;
        let manifest = split_model(&opts).unwrap();
        let shard = &manifest.shards[0];
        let shard_path = store_dir.join(&shard.relative_path);
        let idx_path = store_dir.join(&shard.chunks_index_path);
        let orig_shard = fs::read(&shard_path).unwrap();
        let orig_idx = fs::read(&idx_path).unwrap();

        // Case 1 (`collect_tensor_digests = false`): mutate BOTH shard header AND chunks.idx in-place
        // between Pass 1 (index check) and Pass A (stream check), keeping manifest.json unchanged.
        {
            let mut sf = File::open(&shard_path).unwrap();
            let mut idxf = File::open(&idx_path).unwrap();
            let err = verify_open_shard_files_with_hooks(
                &mut sf,
                &shard_path,
                &mut idxf,
                &idx_path,
                shard,
                manifest.chunk_size,
                false,
                false,
                || {
                    mutate_header_and_index_in_place(&shard_path, &idx_path, manifest.chunk_size);
                    Ok(())
                },
                || Ok(()),
            )
            .unwrap_err();
            assert!(
                matches!(err, ShardError::MerkleRootMismatch { .. }),
                "case 1: expected MerkleRootMismatch, got: {err}"
            );
        }

        // Restore original bytes.
        fs::write(&shard_path, &orig_shard).unwrap();
        fs::write(&idx_path, &orig_idx).unwrap();

        // Case 2 (`collect_tensor_digests = false`): mutate BOTH shard header AND chunks.idx in-place
        // right after Pass A finishes. Parsed header MUST come from the Pass A root-verified bytes
        // (shape [16, 16]), NEVER from the unauthenticated mutated bytes ([64, 4]) on disk!
        {
            let mut sf = File::open(&shard_path).unwrap();
            let mut idxf = File::open(&idx_path).unwrap();
            let (hdr, _) = verify_open_shard_files_with_hooks(
                &mut sf,
                &shard_path,
                &mut idxf,
                &idx_path,
                shard,
                manifest.chunk_size,
                false,
                false,
                || Ok(()),
                || {
                    mutate_header_and_index_in_place(&shard_path, &idx_path, manifest.chunk_size);
                    Ok(())
                },
            )
            .unwrap();
            let materialized = hdr
                .into_safetensors_header(&shard.expected_tensors)
                .unwrap();
            assert_eq!(
                materialized.tensors["model.layers.0.self_attn.q_proj.weight"].shape,
                vec![16, 16]
            );
        }

        // Restore original bytes.
        fs::write(&shard_path, &orig_shard).unwrap();
        fs::write(&idx_path, &orig_idx).unwrap();

        // Case 3 (`collect_tensor_digests = true`): mutate BOTH shard header AND chunks.idx in-place
        // between Pass A and Pass B, keeping manifest.json unchanged -> rejected immediately!
        {
            let mut sf = File::open(&shard_path).unwrap();
            let mut idxf = File::open(&idx_path).unwrap();
            let err = verify_open_shard_files_with_hooks(
                &mut sf,
                &shard_path,
                &mut idxf,
                &idx_path,
                shard,
                manifest.chunk_size,
                true,
                false,
                || Ok(()),
                || {
                    mutate_header_and_index_in_place(&shard_path, &idx_path, manifest.chunk_size);
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(
                matches!(
                    err,
                    ShardError::PayloadIntegrityMismatch { .. }
                        | ShardError::MerkleRootMismatch { .. }
                ),
                "case 3: expected PayloadIntegrityMismatch or MerkleRootMismatch, got: {err}"
            );
        }
    }
}

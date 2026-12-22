use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use crate::binary_manifest::ShardKind;
use crate::classify::{classify_tensor, LayerRange, TensorPlacement};
use crate::error::{Result, ShardError};
use crate::manifest::{ModelManifest, ShardEntry, MAX_MANIFEST_JSON_BYTES};
use crate::merkle::{validate_chunk_size, StreamingMerkleRoot, CHUNK_DOMAIN};
use crate::path_safety::{open_standalone_regular_file_anchored, read_file_bounded, CheckedDir};
use crate::safetensors_io::{
    parse_safetensors_header_bytes, SafetensorsHeader, MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::splitter::read_up_to;

/// Fixed streaming read buffer for shard chunk verification (`64 KiB`).
const VERIFY_READ_BUF_BYTES: usize = 64 * 1024;

/// Fixed streaming buffer for `chunks.idx` reads (`8 KiB`).
const IDX_READ_BUF_BYTES: usize = 8 * 1024;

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
    pub(crate) header: SafetensorsHeader,
    pub(crate) tensor_digests: BTreeMap<String, [u8; 32]>,
}

/// Load and strictly validate `manifest.json` while anchoring the store root directory
/// without following any symlinks along any path component (`INV-2`, `INV-7`, `S2`).
pub(crate) fn load_manifest_anchored(manifest_path: &Path) -> Result<(CheckedDir, ModelManifest)> {
    let (store_dir, full_path, mut file, file_len) =
        open_standalone_regular_file_anchored(manifest_path)?;
    let bytes = read_file_bounded(&mut file, file_len, MAX_MANIFEST_JSON_BYTES, &full_path)?;
    let manifest: ModelManifest = serde_json::from_slice(&bytes)
        .map_err(|e| ShardError::json(full_path.display().to_string(), e))?;
    manifest.validate()?;
    Ok((store_dir, manifest))
}

/// Load and strictly validate `manifest.json` without allowing symlinks on any ancestor or target.
pub fn load_manifest_file(manifest_path: &Path) -> Result<ModelManifest> {
    let (_, manifest) = load_manifest_anchored(manifest_path)?;
    Ok(manifest)
}

/// Verify an entire shard store directory containing `manifest.json` (`INV-2`, `S2`).
pub fn verify_manifest_dir(dir: &Path) -> Result<VerificationReport> {
    verify_manifest_file(&dir.join("manifest.json"))
}

/// Verify all shards referenced by `manifest_path` fail-closed (`INV-2`, `S2`).
pub fn verify_manifest_file(manifest_path: &Path) -> Result<VerificationReport> {
    let (store_dir, manifest) = load_manifest_anchored(manifest_path)?;

    let mut report = VerificationReport {
        model_id: manifest.model_id.clone(),
        verified_shards: 0,
        verified_chunks: 0,
        verified_tensors: 0,
        total_bytes: 0,
    };

    for shard in &manifest.shards {
        verify_shard_anchored(&store_dir, &manifest, shard, false)?;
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
/// with `[range.start, range.end)`, and verifies EVERY `LayerRange` and supplemental shard
/// (`Attn`, `DenseMlp`, `RoutedExpert`, `SharedExpert`) overlapping `range` — asserting exact
/// per-layer byte completeness for every layer in `range`.
pub fn verify_stage_range(manifest_path: &Path, range: LayerRange) -> Result<VerificationReport> {
    let (store_dir, manifest) = load_manifest_anchored(manifest_path)?;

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
        verify_shard_anchored(&store_dir, &manifest, shard, false)?;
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

/// Fail-closed verification of one shard entry against `chunks.idx`, BLAKE3 Merkle root,
/// exact file size, and exact `safetensors` tensor descriptors.
pub fn verify_shard_entry(
    store_root: &Path,
    manifest: &ModelManifest,
    shard: &ShardEntry,
) -> Result<SafetensorsHeader> {
    let store_dir = CheckedDir::open_existing(store_root)?;
    let verified = verify_shard_anchored(&store_dir, manifest, shard, false)?;
    Ok(verified.header)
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
) -> Result<VerifiedShardHandle> {
    // Validate chunk_size and shard entry metadata even when called directly via public API.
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

    let (header, tensor_digests) = verify_open_shard_files(
        &mut shard_file,
        &shard_path,
        &mut idx_file,
        &idx_path,
        shard,
        manifest.chunk_size,
        collect_tensor_digests,
    )?;

    Ok(VerifiedShardHandle {
        shard_id: shard.shard_id.clone(),
        path: shard_path,
        file: shard_file,
        header,
        tensor_digests,
    })
}

/// Fail-closed bounded-memory verification directly on already-open `(shard_file, idx_file)` descriptors.
///
/// Streams `chunks.idx` in 8 KiB blocks and `shard_file` in 64 KiB blocks using O(log N) Merkle
/// stack memory (~1 KiB), then binds the parsed `safetensors` header (and optional per-tensor
/// BLAKE3 digests) to the exact same verified descriptor stream (`INV-2`, `INV-7`, `S2`, `R07`).
pub(crate) fn verify_open_shard_files(
    shard_file: &mut File,
    shard_path: &Path,
    idx_file: &mut File,
    idx_path: &Path,
    shard: &ShardEntry,
    chunk_size: u32,
    collect_tensor_digests: bool,
) -> Result<(SafetensorsHeader, BTreeMap<String, [u8; 32]>)> {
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

    // 2. Pass A: Stream every chunk with fixed 64 KiB buffer, checking every chunk digest
    //    against `chunks.idx` BEFORE allocating or parsing the header (`R07`, `S2`).
    let mut read_buf = vec![0u8; VERIFY_READ_BUF_BYTES];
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

    // 3. Pass B: Parse safetensors header and bind header (and optionally every tensor's
    //    payload BLAKE3 digest for reassembly) directly to the verified chunk stream on the
    //    SAME opened file descriptor so in-place concurrent mutation cannot slip past.
    shard_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(shard_path, e))?;
    idx_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(idx_path, e))?;

    if shard.total_bytes < 8 {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "file '{}' is too short ({} bytes, minimum 8)",
            shard_path.display(),
            shard.total_bytes
        )));
    }

    let mut verifier = StreamingChunkVerifier::new(
        &shard.shard_id,
        idx_path,
        idx_file,
        chunk_size,
        shard.n_chunks,
        expected_idx_bytes,
    );

    let mut len_buf = [0u8; 8];
    shard_file
        .read_exact(&mut len_buf)
        .map_err(|e| ShardError::io(shard_path, e))?;
    verifier.update(&len_buf)?;

    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 {
        return Err(ShardError::InvalidSafetensorsHeader(
            "header length must be > 0".to_string(),
        ));
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ShardError::HeaderTooLarge {
            size: header_len,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or(ShardError::ArithmeticOverflow("safetensors data_start"))?;
    if data_start > shard.total_bytes {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "header extends past EOF: 8 + {header_len} > {}",
            shard.total_bytes
        )));
    }

    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| ShardError::ArithmeticOverflow("header_len usize"))?;
    let mut header_bytes = vec![0u8; header_len_usize];
    shard_file
        .read_exact(&mut header_bytes)
        .map_err(|e| ShardError::io(shard_path, e))?;
    verifier.update(&header_bytes)?;

    let header = parse_safetensors_header_bytes(&header_bytes, shard.total_bytes, shard_path)?;
    verify_expected_tensors_against_header(shard, &header)?;

    let mut tensor_digests = BTreeMap::new();
    if collect_tensor_digests {
        // Stream every tensor in exact file offset order, computing its BLAKE3 digest from the
        // exact bytes verified against `chunks.idx` and `expected_root` in one continuous pass.
        let mut ordered: Vec<(&str, u64)> = header
            .tensors
            .values()
            .map(|t| (t.name.as_str(), t.byte_len()))
            .collect();
        ordered.sort_by_key(|&(name, _)| header.tensors[name].data_offsets.0);

        for (name, mut tensor_rem) in ordered {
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
            tensor_digests.insert(name.to_string(), *tensor_hasher.finalize().as_bytes());
        }

        // Confirm EOF (no concurrent growth).
        let mut extra = [0u8; 1];
        if read_up_to(shard_file, &mut extra, shard_path)? != 0 {
            return Err(ShardError::FileSizeMismatch {
                path: shard_path.to_path_buf(),
                expected: shard.total_bytes,
                actual: shard.total_bytes.saturating_add(1),
            });
        }
        verifier.finalize(&expected_root)?;
    } else if verifier.cur_len > 0 {
        // Finish verifying the boundary chunk overlapping the end of the header so the exact
        // parsed header bytes are cryptographically bound to `chunks.idx`.
        let mut rem_in_chunk =
            u64::from(chunk_size - verifier.cur_len).min(shard.total_bytes - verifier.bytes_fed);
        while rem_in_chunk > 0 {
            let want = (read_buf.len() as u64).min(rem_in_chunk) as usize;
            let n = read_up_to(shard_file, &mut read_buf[..want], shard_path)?;
            if n < want {
                return Err(ShardError::FileSizeMismatch {
                    path: shard_path.to_path_buf(),
                    expected: shard.total_bytes,
                    actual: verifier.bytes_fed + (n as u64),
                });
            }
            verifier.update(&read_buf[..n])?;
            rem_in_chunk -= n as u64;
        }
        if verifier.bytes_fed == shard.total_bytes && verifier.cur_len > 0 {
            verifier.finish_current_chunk()?;
        }
    }

    Ok((header, tensor_digests))
}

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

    // Check for unexpected extra tensors.
    if header.tensors.len() != shard.expected_tensors.len() {
        let expected_names: std::collections::HashSet<&str> = shard
            .expected_tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect();
        let extras: Vec<&str> = header
            .tensors
            .keys()
            .filter(|name| !expected_names.contains(name.as_str()))
            .map(String::as_str)
            .collect();
        return Err(ShardError::TensorListMismatch {
            shard_id: shard.shard_id.clone(),
            details: format!("unexpected extra tensor(s): {}", extras.join(", ")),
        });
    }

    Ok(())
}

use std::io::Read;
use std::path::Path;

use crate::binary_manifest::ShardKind;
use crate::classify::LayerRange;
use crate::error::{Result, ShardError};
use crate::manifest::{ModelManifest, ShardEntry};
use crate::merkle::{compute_merkle_root, decode_chunks_index, hash_chunk_leaf};
use crate::path_safety::{
    open_regular_file_no_symlink, open_standalone_regular_file_no_symlink, validate_safe_rel_path,
};
use crate::safetensors_io::{parse_safetensors_header, SafetensorsHeader};
use crate::splitter::read_up_to;

/// Summary returned upon successful fail-closed shard verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerificationReport {
    pub model_id: String,
    pub verified_shards: usize,
    pub verified_chunks: u64,
    pub verified_tensors: usize,
    pub total_bytes: u64,
}

/// Load and strictly validate `manifest.json` without allowing symlinks.
pub fn load_manifest_file(manifest_path: &Path) -> Result<ModelManifest> {
    let (mut file, _) = open_standalone_regular_file_no_symlink(manifest_path)?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| ShardError::io(manifest_path, e))?;
    let manifest: ModelManifest = serde_json::from_slice(&bytes)
        .map_err(|e| ShardError::json(manifest_path.display().to_string(), e))?;
    manifest.validate()?;
    Ok(manifest)
}

/// Verify an entire shard store directory containing `manifest.json` (`INV-2`, `S2`).
pub fn verify_manifest_dir(dir: &Path) -> Result<VerificationReport> {
    verify_manifest_file(&dir.join("manifest.json"))
}

/// Verify all shards referenced by `manifest_path` fail-closed (`INV-2`, `S2`).
pub fn verify_manifest_file(manifest_path: &Path) -> Result<VerificationReport> {
    let manifest = load_manifest_file(manifest_path)?;
    let store_root = manifest_path.parent().ok_or_else(|| ShardError::UnsafePath {
        path: manifest_path.display().to_string(),
        reason: "manifest path has no parent directory".to_string(),
    })?;

    let mut report = VerificationReport {
        model_id: manifest.model_id.clone(),
        verified_shards: 0,
        verified_chunks: 0,
        verified_tensors: 0,
        total_bytes: 0,
    };

    for shard in &manifest.shards {
        verify_shard_entry(store_root, &manifest, shard)?;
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

/// Verify only the `LayerRange` shard(s) exactly covering `range` fail-closed (`INV-2`, `S2`).
///
/// Validates the full manifest schema (including path safety for all entries) before
/// opening any files, then verifies every chunk digest, Merkle root, and exact expected
/// tensor list for the assigned stage range.
pub fn verify_stage_range(
    manifest_path: &Path,
    range: LayerRange,
) -> Result<VerificationReport> {
    let manifest = load_manifest_file(manifest_path)?;
    let store_root = manifest_path.parent().ok_or_else(|| ShardError::UnsafePath {
        path: manifest_path.display().to_string(),
        reason: "manifest path has no parent directory".to_string(),
    })?;

    let mut matched: Vec<&ShardEntry> = manifest
        .shards
        .iter()
        .filter(|s| {
            s.kind == ShardKind::LayerRange
                && s.layer_range
                    .is_some_and(|r| r.start >= range.start && r.end <= range.end)
        })
        .collect();
    matched.sort_by_key(|s| s.layer_range.map_or(0, |r| r.start));

    // Assert matched shards cover [range.start, range.end) contiguously with zero gaps.
    let mut cursor = range.start;
    for shard in &matched {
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
    if matched.is_empty() || cursor != range.end {
        return Err(ShardError::StageRangeNotFound {
            start: range.start,
            end: range.end,
        });
    }

    let mut report = VerificationReport {
        model_id: manifest.model_id.clone(),
        verified_shards: 0,
        verified_chunks: 0,
        verified_tensors: 0,
        total_bytes: 0,
    };

    for shard in matched {
        verify_shard_entry(store_root, &manifest, shard)?;
        report.verified_shards += 1;
        report.verified_chunks += u64::from(shard.n_chunks);
        report.verified_tensors += shard.expected_tensors.len();
        report.total_bytes = report
            .total_bytes
            .checked_add(shard.total_bytes)
            .ok_or(ShardError::ArithmeticOverflow("verified stage total_bytes"))?;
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
    validate_safe_rel_path(&shard.relative_path)?;
    validate_safe_rel_path(&shard.chunks_index_path)?;

    let expected_root = shard.chunk_root_bytes()?;

    // 1. Open and validate `chunks.idx` (no symlinks).
    let (idx_path, mut idx_file, _) =
        open_regular_file_no_symlink(store_root, &shard.chunks_index_path)?;
    let mut idx_bytes = Vec::new();
    idx_file
        .read_to_end(&mut idx_bytes)
        .map_err(|e| ShardError::io(&idx_path, e))?;
    let expected_leaves = decode_chunks_index(&idx_bytes, shard.n_chunks, &idx_path)?;

    let idx_root = compute_merkle_root(&expected_leaves)?;
    if idx_root != expected_root {
        return Err(ShardError::MerkleRootMismatch {
            shard_id: shard.shard_id.clone(),
            expected: hex::encode(expected_root),
            actual: hex::encode(idx_root),
        });
    }

    // 2. Open the shard `.safetensors` file (no symlinks) and check exact file length.
    let (shard_path, mut shard_file, actual_len) =
        open_regular_file_no_symlink(store_root, &shard.relative_path)?;
    if actual_len != shard.total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path,
            expected: shard.total_bytes,
            actual: actual_len,
        });
    }

    // 3. Stream every chunk, checking each chunk digest against `chunks.idx` BEFORE buffering
    //    the rest of the file (`R07`, `S2`).
    let mut chunk_buf = vec![0u8; manifest.chunk_size as usize];
    let mut actual_leaves = Vec::with_capacity(shard.n_chunks as usize);
    let mut chunk_idx: u32 = 0;
    let mut bytes_read: u64 = 0;

    loop {
        let n = read_up_to(&mut shard_file, &mut chunk_buf, &shard_path)?;
        if n == 0 {
            break;
        }
        bytes_read = bytes_read
            .checked_add(n as u64)
            .ok_or(ShardError::ArithmeticOverflow("verify bytes_read"))?;

        let expected_leaf = expected_leaves.get(chunk_idx as usize).ok_or_else(|| {
            ShardError::FileSizeMismatch {
                path: shard_path.clone(),
                expected: shard.total_bytes,
                actual: bytes_read,
            }
        })?;

        let actual_leaf = hash_chunk_leaf(chunk_idx, &chunk_buf[..n]);
        if actual_leaf != *expected_leaf {
            return Err(ShardError::ChunkHashMismatch {
                shard_id: shard.shard_id.clone(),
                chunk_index: chunk_idx,
                expected: hex::encode(expected_leaf),
                actual: hex::encode(actual_leaf),
            });
        }
        actual_leaves.push(actual_leaf);
        chunk_idx = chunk_idx
            .checked_add(1)
            .ok_or(ShardError::ArithmeticOverflow("verify chunk_idx"))?;
    }

    if bytes_read != shard.total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: shard_path,
            expected: shard.total_bytes,
            actual: bytes_read,
        });
    }
    if actual_leaves.len() != shard.n_chunks as usize {
        return Err(ShardError::MerkleRootMismatch {
            shard_id: shard.shard_id.clone(),
            expected: hex::encode(expected_root),
            actual: format!("<chunk count {} != {}>", actual_leaves.len(), shard.n_chunks),
        });
    }

    let computed_root = compute_merkle_root(&actual_leaves)?;
    if computed_root != expected_root {
        return Err(ShardError::MerkleRootMismatch {
            shard_id: shard.shard_id.clone(),
            expected: hex::encode(expected_root),
            actual: hex::encode(computed_root),
        });
    }

    // 4. Parse and validate the `safetensors` header on the SAME opened file descriptor.
    let header = parse_safetensors_header(&mut shard_file, &shard_path)?;

    // 5. Verify exact expected tensor list (names, dtypes, shapes, byte lengths).
    verify_expected_tensors(shard, &header)?;

    Ok(header)
}

fn verify_expected_tensors(shard: &ShardEntry, header: &SafetensorsHeader) -> Result<()> {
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

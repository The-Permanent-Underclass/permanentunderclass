use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use crate::error::{Result, ShardError};
use crate::path_safety::{atomic_write_file, open_regular_file_no_symlink};
use crate::safetensors_io::{
    build_canonical_safetensors_header, copy_exact_range, parse_safetensors_header,
    SafetensorsHeader, TensorDescriptor, WriteTensorSpec,
};
use crate::verifier::{load_manifest_file, verify_manifest_file};

/// Summary returned after verifying and reassembling all shards into one `safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReassembleReport {
    pub model_id: String,
    pub output_path: PathBuf,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub blake3_hex: String,
}

struct VerifiedShardSource {
    path: PathBuf,
    file: File,
    header: SafetensorsHeader,
}

/// Fail-closed reassembly: verifies every shard in `manifest_path` first, then streams
/// all tensors in deterministic sorted name order into a single `safetensors` file at `output_path`.
pub fn reassemble_model(manifest_path: &Path, output_path: &Path) -> Result<ReassembleReport> {
    // 1. Mandatory fail-closed verification of all shards before touching output.
    verify_manifest_file(manifest_path)?;

    let manifest = load_manifest_file(manifest_path)?;
    let store_root = manifest_path.parent().ok_or_else(|| ShardError::UnsafePath {
        path: manifest_path.display().to_string(),
        reason: "manifest path has no parent directory".to_string(),
    })?;

    // 2. Open all verified shards and index every tensor globally sorted by name.
    let mut sources = Vec::with_capacity(manifest.shards.len());
    let mut tensor_index: BTreeMap<String, (usize, TensorDescriptor)> = BTreeMap::new();

    for shard in &manifest.shards {
        let (shard_path, mut file, _) =
            open_regular_file_no_symlink(store_root, &shard.relative_path)?;
        let header = parse_safetensors_header(&mut file, &shard_path)?;
        let src_idx = sources.len();
        for (name, desc) in &header.tensors {
            if tensor_index
                .insert(name.clone(), (src_idx, desc.clone()))
                .is_some()
            {
                return Err(ShardError::DuplicateTensor(name.clone()));
            }
        }
        sources.push(VerifiedShardSource {
            path: shard_path,
            file,
            header,
        });
    }

    let mut specs = Vec::with_capacity(tensor_index.len());
    for (_, desc) in tensor_index.values() {
        specs.push(WriteTensorSpec {
            name: desc.name.clone(),
            dtype: desc.dtype,
            shape: desc.shape.clone(),
            byte_len: desc.byte_len(),
        });
    }

    let (header_bytes, _) = build_canonical_safetensors_header(&specs, &manifest.source_metadata)?;

    // Ensure output parent directory exists if specified.
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent).map_err(|e| ShardError::io(parent, e))?;
        }
    }

    // 3. Stream deterministically into `.part` file, compute BLAKE3 digest, sync, and rename.
    let (total_bytes, digest) = atomic_write_file(
        output_path,
        |part_file| {
            let mut hasher = blake3::Hasher::new();
            let mut writer = HashingWriter {
                inner: BufWriter::new(part_file),
                hasher: &mut hasher,
                written: 0,
            };

            writer
                .write_all(&(header_bytes.len() as u64).to_le_bytes())
                .map_err(|e| ShardError::io(output_path, e))?;
            writer
                .write_all(&header_bytes)
                .map_err(|e| ShardError::io(output_path, e))?;

            for (src_idx, desc) in tensor_index.values() {
                let src = &mut sources[*src_idx];
                let abs_offset = src
                    .header
                    .data_start
                    .checked_add(desc.data_offsets.0)
                    .ok_or(ShardError::ArithmeticOverflow("reassemble source offset"))?;
                copy_exact_range(
                    &mut src.file,
                    &src.path,
                    abs_offset,
                    desc.byte_len(),
                    &mut writer,
                    output_path,
                )?;
            }

            writer.flush().map_err(|e| ShardError::io(output_path, e))?;
            let total_bytes = writer.written;
            let digest = *hasher.finalize().as_bytes();
            Ok((total_bytes, digest))
        },
        |part_path, (expected_bytes, _)| {
            // Confirm staged reassembled file parses cleanly as valid safetensors.
            let mut f = File::open(part_path).map_err(|e| ShardError::io(part_path, e))?;
            let len = f
                .metadata()
                .map_err(|e| ShardError::io(part_path, e))?
                .len();
            if len != *expected_bytes {
                return Err(ShardError::FileSizeMismatch {
                    path: part_path.to_path_buf(),
                    expected: *expected_bytes,
                    actual: len,
                });
            }
            let hdr = parse_safetensors_header(&mut f, part_path)?;
            if hdr.tensors.len() != tensor_index.len() {
                return Err(ShardError::TensorListMismatch {
                    shard_id: "reassembled".to_string(),
                    details: format!(
                        "expected {} tensors, staged file has {}",
                        tensor_index.len(),
                        hdr.tensors.len()
                    ),
                });
            }
            Ok(())
        },
    )?;

    Ok(ReassembleReport {
        model_id: manifest.model_id,
        output_path: output_path.to_path_buf(),
        tensor_count: tensor_index.len(),
        total_bytes,
        blake3_hex: hex::encode(digest),
    })
}

struct HashingWriter<'a, W: Write> {
    inner: W,
    hasher: &'a mut blake3::Hasher,
    written: u64,
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written = self
            .written
            .checked_add(n as u64)
            .ok_or_else(|| std::io::Error::other("reassemble byte count overflow"))?;
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::error::{Result, ShardError};
use crate::manifest::ExpectedTensor;
use crate::path_safety::{
    atomic_write_staged_noclobber, extract_normal_file_name, normalized_parent_dir, CheckedDir,
};
use crate::safetensors_io::{
    build_canonical_safetensors_header_refs, copy_exact_range_hashed,
    parse_safetensors_header_for_expected, WriteTensorSpecRef, MAX_SAFETENSORS_HEADER_BYTES,
};
use crate::splitter::read_up_to;
use crate::verifier::{load_manifest_anchored, verify_shard_anchored, VerifiedShardHandle};

/// Fixed streaming read buffer for staged output verification (`64 KiB`).
const STAGED_REASSEMBLE_BUF_BYTES: usize = 64 * 1024;

/// Minimal pinned shard source retained during reassembly (drops shard headers and `__metadata__`
/// immediately after verification so aggregate shard metadata cannot exhaust memory; `INV-7`, `S2`).
struct PinnedShardSource {
    shard_id: String,
    path: PathBuf,
    file: File,
    data_start: u64,
}

struct ReassembleTensorPlan {
    src_idx: usize,
    data_start_offset: u64,
    digest: [u8; 32],
    expected: ExpectedTensor,
}

/// Summary returned after verifying and reassembling all shards into one `safetensors` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReassembleReport {
    pub model_id: String,
    pub output_path: PathBuf,
    pub tensor_count: usize,
    pub total_bytes: u64,
    pub blake3_hex: String,
}

/// Fail-closed reassembly: pins and verifies the manifest and every shard once, retains
/// the verified file handles and Merkle-bound per-tensor BLAKE3 digests, verifies every
/// copied tensor payload against its pinned digest while streaming into a private staged
/// file, and atomically publishes `output_path` with strict NO-CLOBBER semantics without
/// following any symlinks (`INV-2`, `INV-7`, `S2`).
pub fn reassemble_model(manifest_path: &Path, output_path: &Path) -> Result<ReassembleReport> {
    reassemble_model_with_hooks(manifest_path, output_path, || Ok(()), |_| Ok(()))
}

pub(crate) fn reassemble_model_with_hooks<F, H>(
    manifest_path: &Path,
    output_path: &Path,
    after_verify_hook: F,
    before_publish_hook: H,
) -> Result<ReassembleReport>
where
    F: FnOnce() -> Result<()>,
    H: FnOnce(&Path) -> Result<()>,
{
    // 1. Check output path ancestors for symlinks early, validate filename, and reject
    //    clobbering any existing file (including immutable store files) BEFORE heavy I/O.
    let out_parent = normalized_parent_dir(output_path)?;
    let out_file_name = extract_normal_file_name(output_path)?;
    CheckedDir::check_existing_ancestors_no_symlink(out_parent)?;
    match CheckedDir::open_existing(out_parent) {
        Ok(existing_out_dir) => {
            if existing_out_dir.exists_no_follow(out_file_name)?.is_some() {
                return Err(ShardError::AlreadyExists(
                    existing_out_dir.path().join(out_file_name),
                ));
            }
        }
        Err(ShardError::Io { ref source, .. }) if source.kind() == std::io::ErrorKind::NotFound => {
        }
        Err(e) => return Err(e),
    }

    // 2. Pin ONE validated manifest and ONE anchored store directory handle.
    let (store_dir, mut manifest) = load_manifest_anchored(manifest_path, true)?;

    // 3. Verify every shard ONCE anchored to `store_dir`, retaining ONLY the pinned File handles,
    //    `data_start` offsets, and Merkle-bound per-tensor descriptors/digests in a fallible Vec
    //    (zero duplicate strings or `BTreeMap` node overhead; `INV-7`, `S2`).
    let total_expected_tensors: usize = manifest
        .shards
        .iter()
        .map(|s| s.expected_tensors.len())
        .sum();
    let mut sources: Vec<PinnedShardSource> = Vec::new();
    sources
        .try_reserve_exact(manifest.shards.len())
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (manifest.shards.len() as u64)
                .saturating_mul(std::mem::size_of::<PinnedShardSource>() as u64),
            context: "reassemble shard sources".to_string(),
        })?;
    let mut tensor_plan: Vec<ReassembleTensorPlan> = Vec::new();
    tensor_plan
        .try_reserve_exact(total_expected_tensors)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (total_expected_tensors as u64)
                .saturating_mul(std::mem::size_of::<ReassembleTensorPlan>() as u64),
            context: "reassemble tensor plan".to_string(),
        })?;

    let mut shards = std::mem::take(&mut manifest.shards);
    for shard in &mut shards {
        let VerifiedShardHandle {
            shard_id,
            path,
            file,
            header,
            tensor_digests,
        } = verify_shard_anchored(&store_dir, &manifest, shard, true, false)?;
        let data_start = header.data_start;
        // Explicitly drop any shard-local metadata before moving on to the next shard.
        drop(header.metadata);

        let src_idx = sources.len();
        let mut expected_slots: Vec<Option<ExpectedTensor>> = Vec::new();
        expected_slots
            .try_reserve_exact(shard.expected_tensors.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (shard.expected_tensors.len() as u64)
                    .saturating_mul(std::mem::size_of::<Option<ExpectedTensor>>() as u64),
                context: "reassemble shard expected slots".to_string(),
            })?;
        for exp in std::mem::take(&mut shard.expected_tensors) {
            expected_slots.push(Some(exp));
        }

        for (start, _end, exp_idx) in header.ordered_offsets {
            let exp =
                expected_slots[exp_idx]
                    .take()
                    .ok_or_else(|| ShardError::TensorListMismatch {
                        shard_id: shard_id.clone(),
                        details: format!("duplicate offset entry for tensor index {exp_idx}"),
                    })?;
            let digest =
                *tensor_digests
                    .get(exp_idx)
                    .ok_or_else(|| ShardError::TensorListMismatch {
                        shard_id: shard_id.clone(),
                        details: format!("missing verified digest for tensor '{}'", exp.name),
                    })?;
            tensor_plan.push(ReassembleTensorPlan {
                src_idx,
                data_start_offset: start,
                digest,
                expected: exp,
            });
        }
        sources.push(PinnedShardSource {
            shard_id,
            path,
            file,
            data_start,
        });
    }
    drop(shards);

    tensor_plan.sort_unstable_by(|a, b| a.expected.name.cmp(&b.expected.name));
    for win in tensor_plan.windows(2) {
        if win[0].expected.name == win[1].expected.name {
            return Err(ShardError::DuplicateTensor(win[0].expected.name.clone()));
        }
    }

    // Hook used by regression tests to inject a deterministic same-size in-place mutation
    // between verification and copying.
    after_verify_hook()?;

    // Split `tensor_plan` into parallel arrays (`expected_all` + `copy_meta`) so staged output
    // verification reuses `expected_all` directly with ZERO descriptor cloning (`INV-7`, `S2`).
    let tensor_count = tensor_plan.len();
    let mut expected_all: Vec<ExpectedTensor> = Vec::new();
    expected_all
        .try_reserve_exact(tensor_count)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (tensor_count as u64)
                .saturating_mul(std::mem::size_of::<ExpectedTensor>() as u64),
            context: "reassemble expected tensor list".to_string(),
        })?;
    let mut copy_meta: Vec<(usize, u64, [u8; 32])> = Vec::new();
    copy_meta
        .try_reserve_exact(tensor_count)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (tensor_count as u64).saturating_mul(std::mem::size_of::<(
                usize,
                u64,
                [u8; 32],
            )>() as u64),
            context: "reassemble copy metadata".to_string(),
        })?;
    for entry in tensor_plan {
        copy_meta.push((entry.src_idx, entry.data_start_offset, entry.digest));
        expected_all.push(entry.expected);
    }

    let (header_bytes, _) = {
        let mut spec_refs: Vec<WriteTensorSpecRef<'_>> = Vec::new();
        spec_refs
            .try_reserve_exact(expected_all.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (expected_all.len() as u64)
                    .saturating_mul(std::mem::size_of::<WriteTensorSpecRef<'_>>() as u64),
                context: "reassemble header spec refs".to_string(),
            })?;
        for exp in &expected_all {
            spec_refs.push(WriteTensorSpecRef {
                name: exp.name.as_str(),
                dtype: exp.dtype,
                shape: exp.shape.as_slice(),
                byte_len: exp.byte_len,
            });
        }
        build_canonical_safetensors_header_refs(
            &spec_refs,
            &manifest.source_metadata,
            MAX_SAFETENSORS_HEADER_BYTES,
        )?
    };
    let model_id = std::mem::take(&mut manifest.model_id);
    drop(manifest);

    // Ensure output parent directory tree exists without following any symlink.
    let out_dir = CheckedDir::ensure_dir_tree(out_parent)?;

    // 4. Stream deterministically into an isolated private staging file inside `out_dir`,
    //    verifying EVERY copied tensor payload against its Merkle-verified digest, verifying
    //    directly on the open staged descriptor, and publishing atomically with NO-CLOBBER.
    let (total_bytes, digest) = atomic_write_staged_noclobber(
        &out_dir,
        out_file_name,
        |part_file, part_path| {
            let mut hasher = blake3::Hasher::new();
            let mut writer = HashingWriter {
                inner: BufWriter::new(part_file),
                hasher: &mut hasher,
                written: 0,
            };

            writer
                .write_all(&(header_bytes.len() as u64).to_le_bytes())
                .map_err(|e| ShardError::io(part_path, e))?;
            writer
                .write_all(&header_bytes)
                .map_err(|e| ShardError::io(part_path, e))?;

            for (exp, &(src_idx, data_start_offset, expected_digest)) in
                expected_all.iter().zip(copy_meta.iter())
            {
                let src = &mut sources[src_idx];
                let abs_offset = src
                    .data_start
                    .checked_add(data_start_offset)
                    .ok_or(ShardError::ArithmeticOverflow("reassemble source offset"))?;
                let copied_digest = copy_exact_range_hashed(
                    &mut src.file,
                    &src.path,
                    abs_offset,
                    exp.byte_len,
                    &mut writer,
                    part_path,
                )?;
                if copied_digest != expected_digest {
                    return Err(ShardError::PayloadIntegrityMismatch {
                        shard_id: src.shard_id.clone(),
                        tensor: exp.name.clone(),
                        expected: hex::encode(expected_digest),
                        actual: hex::encode(copied_digest),
                    });
                }
            }

            writer.flush().map_err(|e| ShardError::io(part_path, e))?;
            let total_bytes = writer.written;
            let digest = *hasher.finalize().as_bytes();
            Ok((total_bytes, digest))
        },
        |f, part_path, (expected_bytes, expected_digest)| {
            // Verify directly on the SAME open staged descriptor (no path reopen): exact byte
            // length, full-file BLAKE3 digest, and exact safetensors tensor descriptors.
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
            f.seek(SeekFrom::Start(0))
                .map_err(|e| ShardError::io(part_path, e))?;

            let mut buf = vec![0u8; STAGED_REASSEMBLE_BUF_BYTES];
            let mut hasher = blake3::Hasher::new();
            let mut remaining = *expected_bytes;
            while remaining > 0 {
                let want = (buf.len() as u64).min(remaining) as usize;
                let n = read_up_to(f, &mut buf[..want], part_path)?;
                if n < want {
                    return Err(ShardError::FileSizeMismatch {
                        path: part_path.to_path_buf(),
                        expected: *expected_bytes,
                        actual: *expected_bytes - remaining + (n as u64),
                    });
                }
                hasher.update(&buf[..n]);
                remaining -= n as u64;
            }
            let mut extra = [0u8; 1];
            if read_up_to(f, &mut extra, part_path)? != 0 {
                return Err(ShardError::FileSizeMismatch {
                    path: part_path.to_path_buf(),
                    expected: *expected_bytes,
                    actual: expected_bytes.saturating_add(1),
                });
            }
            let actual_digest = *hasher.finalize().as_bytes();
            if actual_digest != *expected_digest {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: "reassembled".to_string(),
                    tensor: "<full-file>".to_string(),
                    expected: hex::encode(expected_digest),
                    actual: hex::encode(actual_digest),
                });
            }

            f.seek(SeekFrom::Start(0))
                .map_err(|e| ShardError::io(part_path, e))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)
                .map_err(|e| ShardError::io(part_path, e))?;
            let staged_hdr_len = u64::from_le_bytes(len_buf);
            let _ = parse_safetensors_header_for_expected(
                f.take(staged_hdr_len),
                staged_hdr_len,
                *expected_bytes,
                part_path,
                "reassembled",
                &expected_all,
                false,
            )?;
            Ok(())
        },
        before_publish_hook,
    )?;

    Ok(ReassembleReport {
        model_id,
        output_path: output_path.to_path_buf(),
        tensor_count,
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs::{self, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};

    use tempfile::tempdir;

    use super::*;
    use crate::classify::LayerRange;
    use crate::safetensors_io::{write_safetensors_from_slices, TensorDtype};
    use crate::splitter::{split_model, SplitOptions};

    #[test]
    fn reassemble_rejects_deterministic_same_size_mutation_between_verify_and_copy() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        let out_path = tmp.path().join("reassembled.safetensors");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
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
            (TensorDtype::F32, vec![8, 8], vec![0x11u8; 256]),
        );
        tensors.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x22u8; 256]),
        );
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let manifest = split_model(&opts).unwrap();
        let shard_path = store_dir.join(&manifest.shards[0].relative_path);
        let manifest_path = store_dir.join("manifest.json");

        // Deterministically overwrite 1 payload byte IN PLACE (same inode, same exact file size!)
        // right after verification succeeds and right before copying begins.
        let err = reassemble_model_with_hooks(
            &manifest_path,
            &out_path,
            || {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let mut perms = fs::metadata(&shard_path).unwrap().permissions();
                    perms.set_mode(perms.mode() | 0o200);
                    fs::set_permissions(&shard_path, perms).unwrap();
                }
                let mut f = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&shard_path)
                    .unwrap();
                let len = f.metadata().unwrap().len();
                f.seek(SeekFrom::Start(len - 1)).unwrap();
                let mut b = [0u8; 1];
                f.read_exact(&mut b).unwrap();
                b[0] ^= 0xFF;
                f.seek(SeekFrom::Start(len - 1)).unwrap();
                f.write_all(&b).unwrap();
                f.sync_all().unwrap();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap_err();

        assert!(
            matches!(err, ShardError::PayloadIntegrityMismatch { .. }),
            "expected PayloadIntegrityMismatch, got: {err}"
        );
        // Output file must NOT be published and no `.part` files may remain.
        assert!(!out_path.exists());
        for entry in fs::read_dir(tmp.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.ends_with(".part"), "leftover part file: {name}");
        }
    }

    #[test]
    fn reassemble_uses_pinned_verified_snapshot_even_if_shard_replaced_via_rename() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        let out_path = tmp.path().join("reassembled.safetensors");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let orig_bytes_0 = vec![0x33u8; 256];
        let orig_bytes_1 = vec![0x44u8; 256];
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], orig_bytes_0.clone()),
        );
        tensors.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], orig_bytes_1.clone()),
        );
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let manifest = split_model(&opts).unwrap();
        let shard_path = store_dir.join(&manifest.shards[0].relative_path);
        let manifest_path = store_dir.join("manifest.json");

        // Replace the shard path via atomic rename to a same-size corrupted file between
        // verification and copy. Because `reassemble_model` holds the verified open fd
        // and verifies every copied tensor's BLAKE3 digest, the output MUST contain the
        // exact verified original bytes (never the attacker's replacement).
        let report = reassemble_model_with_hooks(
            &manifest_path,
            &out_path,
            || {
                let mut tampered = fs::read(&shard_path).unwrap();
                let last = tampered.len() - 1;
                tampered[last] ^= 0xAA;
                let attacker = store_dir.join("shards/attacker.tmp");
                fs::write(&attacker, &tampered).unwrap();
                fs::rename(&attacker, &shard_path).unwrap();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();

        assert_eq!(report.tensor_count, 2);
        let raw = fs::read(&out_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        assert_eq!(
            st.tensor("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            orig_bytes_0.as_slice()
        );
        assert_eq!(
            st.tensor("model.layers.1.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            orig_bytes_1.as_slice()
        );
    }

    #[cfg(unix)]
    #[test]
    fn reassemble_rejects_staged_output_substitution_between_verify_and_publish() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        let out_path = tmp.path().join("reassembled.safetensors");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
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
            (TensorDtype::F32, vec![8, 8], vec![0x55u8; 256]),
        );
        tensors.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x66u8; 256]),
        );
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        split_model(&opts).unwrap();
        let manifest_path = store_dir.join("manifest.json");

        let err = reassemble_model_with_hooks(
            &manifest_path,
            &out_path,
            || Ok(()),
            |staged_path| {
                let evil = staged_path.parent().unwrap().join("evil_reassembled.tmp");
                fs::write(&evil, b"attacker-reassembled-payload").unwrap();
                fs::rename(&evil, staged_path).unwrap();
                Ok(())
            },
        )
        .unwrap_err();

        assert!(
            matches!(err, ShardError::PayloadIntegrityMismatch { .. }),
            "expected PayloadIntegrityMismatch when staged output replaced, got: {err}"
        );
        assert!(
            !out_path.exists(),
            "substituted output must not be committed"
        );
        for entry in fs::read_dir(tmp.path()).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".pu-stage") && !name.ends_with(".part"),
                "leftover staging artifact: {name}"
            );
        }
    }
}

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::binary_manifest::ShardKind;
use crate::classify::{
    classify_tensor, validate_layer_ranges, LayerRange, LayerTensorRole, SharedBoundaryKind,
    TensorPlacement,
};
use crate::config::HfModelConfig;
use crate::error::{Result, ShardError};
use crate::manifest::{
    ExpectedTensor, LayerByteBreakdown, ModelManifest, ShardEntry, SharedTensorsSummary,
    MANIFEST_JSON_VERSION,
};
use crate::merkle::{
    compute_merkle_root, encode_chunks_index, hash_chunk_leaf, validate_chunk_size,
    TeeChunkWriter, DEFAULT_CHUNK_SIZE,
};
use crate::path_safety::{
    atomic_write_file, ensure_dir_no_symlink, open_regular_file_no_symlink, reject_if_symlink,
    validate_safe_rel_path,
};
use crate::safetensors_io::{
    build_canonical_safetensors_header, copy_exact_range, parse_safetensors_header,
    SafetensorsHeader, TensorDescriptor, TensorDtype, WriteTensorSpec,
};

/// Options controlling `split_model`.
#[derive(Debug, Clone)]
pub struct SplitOptions {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub ranges: Vec<LayerRange>,
    pub chunk_size: u32,
    pub model_id: Option<String>,
}

impl SplitOptions {
    pub fn new(
        input_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
        ranges: Vec<LayerRange>,
    ) -> Self {
        Self {
            input_dir: input_dir.into(),
            output_dir: output_dir.into(),
            ranges,
            chunk_size: DEFAULT_CHUNK_SIZE,
            model_id: None,
        }
    }
}

#[derive(Debug, Deserialize)]
struct HfSafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

struct SourceFileEntry {
    path: PathBuf,
    file: File,
    header: SafetensorsHeader,
}

struct SourceTensorRef {
    file_idx: usize,
    descriptor: TensorDescriptor,
}

struct LoadedHfModel {
    config: HfModelConfig,
    config_digest: [u8; 32],
    files: Vec<SourceFileEntry>,
    tensors: BTreeMap<String, SourceTensorRef>,
    metadata: BTreeMap<String, String>,
}

fn load_hf_model_sources(input_dir: &Path) -> Result<LoadedHfModel> {
    let dir_meta = reject_if_symlink(input_dir)?;
    if !dir_meta.is_dir() {
        return Err(ShardError::Io {
            path: input_dir.to_path_buf(),
            source: std::io::Error::new(
                std::io::ErrorKind::NotADirectory,
                "input path is not a directory",
            ),
        });
    }

    // 1. Read and hash config.json (no symlinks).
    let (config_path, mut config_file, _) = open_regular_file_no_symlink(input_dir, "config.json")?;
    let mut config_bytes = Vec::new();
    config_file
        .read_to_end(&mut config_bytes)
        .map_err(|e| ShardError::io(&config_path, e))?;
    let config_digest = *blake3::hash(&config_bytes).as_bytes();
    let config = HfModelConfig::from_json_bytes(&config_bytes)?;

    // 2. Detect sharded index vs single model.safetensors.
    let index_candidate = input_dir.join("model.safetensors.index.json");
    let mut files = Vec::new();
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();

    if index_candidate.exists() {
        let (index_path, mut index_file, _) =
            open_regular_file_no_symlink(input_dir, "model.safetensors.index.json")?;
        let mut index_bytes = Vec::new();
        index_file
            .read_to_end(&mut index_bytes)
            .map_err(|e| ShardError::io(&index_path, e))?;
        let index: HfSafetensorsIndex = serde_json::from_slice(&index_bytes)
            .map_err(|e| ShardError::json("model.safetensors.index.json", e))?;
        if index.weight_map.is_empty() {
            return Err(ShardError::InvalidConfig(
                "model.safetensors.index.json weight_map is empty".to_string(),
            ));
        }

        // Collect unique shard filenames deterministically.
        let mut rel_to_idx: BTreeMap<String, usize> = BTreeMap::new();
        for rel_file in index.weight_map.values() {
            validate_safe_rel_path(rel_file)?;
            if !rel_to_idx.contains_key(rel_file) {
                let (full_path, mut file, _) = open_regular_file_no_symlink(input_dir, rel_file)?;
                let header = parse_safetensors_header(&mut file, &full_path)?;
                for (k, v) in &header.metadata {
                    metadata.entry(k.clone()).or_insert_with(|| v.clone());
                }
                let idx = files.len();
                files.push(SourceFileEntry {
                    path: full_path,
                    file,
                    header,
                });
                rel_to_idx.insert(rel_file.clone(), idx);
            }
        }

        // Verify every weight_map entry exists in its referenced file.
        for (tensor_name, rel_file) in &index.weight_map {
            let file_idx = rel_to_idx[rel_file];
            let descriptor = files[file_idx]
                .header
                .tensors
                .get(tensor_name)
                .cloned()
                .ok_or_else(|| {
                    ShardError::InvalidSafetensorsHeader(format!(
                        "weight_map tensor '{tensor_name}' not found in '{rel_file}'"
                    ))
                })?;
            if tensors
                .insert(
                    tensor_name.clone(),
                    SourceTensorRef {
                        file_idx,
                        descriptor,
                    },
                )
                .is_some()
            {
                return Err(ShardError::DuplicateTensor(tensor_name.clone()));
            }
        }

        // Verify no unindexed tensors exist in referenced shard files.
        for src in &files {
            for tensor_name in src.header.tensors.keys() {
                if !index.weight_map.contains_key(tensor_name) {
                    return Err(ShardError::InvalidSafetensorsHeader(format!(
                        "tensor '{tensor_name}' in '{}' is missing from model.safetensors.index.json weight_map",
                        src.path.display()
                    )));
                }
            }
        }
    } else {
        let (full_path, mut file, _) =
            open_regular_file_no_symlink(input_dir, "model.safetensors")?;
        let header = parse_safetensors_header(&mut file, &full_path)?;
        metadata = header.metadata.clone();
        for (name, descriptor) in &header.tensors {
            tensors.insert(
                name.clone(),
                SourceTensorRef {
                    file_idx: 0,
                    descriptor: descriptor.clone(),
                },
            );
        }
        files.push(SourceFileEntry {
            path: full_path,
            file,
            header,
        });
    }

    if tensors.is_empty() {
        return Err(ShardError::InvalidSafetensorsHeader(
            "source model contains zero tensors".to_string(),
        ));
    }

    Ok(LoadedHfModel {
        config,
        config_digest,
        files,
        tensors,
        metadata,
    })
}

struct PlannedShard {
    shard_id: String,
    kind: ShardKind,
    layer_range: Option<LayerRange>,
    tensor_names: Vec<String>,
}

/// Split a Hugging Face `safetensors` model directory into immutable layer-range and
/// shared-boundary shards indexed by a deterministic chunked BLAKE3 Merkle manifest (`INV-2`, `S2`).
pub fn split_model(options: &SplitOptions) -> Result<ModelManifest> {
    validate_chunk_size(options.chunk_size)?;
    let mut loaded = load_hf_model_sources(&options.input_dir)?;
    let num_layers = loaded.config.num_hidden_layers;
    validate_layer_ranges(&options.ranges, num_layers)?;

    let model_id = options
        .model_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            options
                .input_dir
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("unnamed-model")
                .to_string()
        });

    // Classify every source tensor and accumulate exact per-layer byte accounting.
    let mut embed_tensors = Vec::new();
    let mut norm_tensors = Vec::new();
    let mut lm_head_tensors = Vec::new();
    let mut range_buckets: Vec<Vec<String>> = vec![Vec::new(); options.ranges.len()];

    let mut per_layer_bytes = vec![0u64; num_layers as usize];
    let mut layer_attn_bytes = vec![0u64; num_layers as usize];
    let mut layer_dense_bytes = vec![0u64; num_layers as usize];
    let mut layer_moe_routed_bytes = vec![0u64; num_layers as usize];
    let mut layer_moe_shared_bytes = vec![0u64; num_layers as usize];
    let mut layer_moe_router_bytes = vec![0u64; num_layers as usize];
    let mut layer_expert_ids: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); num_layers as usize];

    let mut first_dtype: Option<TensorDtype> = None;

    for (name, tref) in &loaded.tensors {
        if first_dtype.is_none() {
            first_dtype = Some(tref.descriptor.dtype);
        }
        let byte_len = tref.descriptor.byte_len();
        match classify_tensor(name, num_layers)? {
            TensorPlacement::Shared(SharedBoundaryKind::Embed) => {
                embed_tensors.push(name.clone());
            }
            TensorPlacement::Shared(SharedBoundaryKind::Norm) => {
                norm_tensors.push(name.clone());
            }
            TensorPlacement::Shared(SharedBoundaryKind::LmHead) => {
                lm_head_tensors.push(name.clone());
            }
            TensorPlacement::Layer { layer_idx, role } => {
                let idx = layer_idx as usize;
                per_layer_bytes[idx] = per_layer_bytes[idx]
                    .checked_add(byte_len)
                    .ok_or(ShardError::ArithmeticOverflow("per_layer_bytes"))?;

                match role {
                    LayerTensorRole::Attention => {
                        layer_attn_bytes[idx] = layer_attn_bytes[idx]
                            .checked_add(byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("layer_attn_bytes"))?;
                    }
                    LayerTensorRole::Dense => {
                        layer_dense_bytes[idx] = layer_dense_bytes[idx]
                            .checked_add(byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("layer_dense_bytes"))?;
                    }
                    LayerTensorRole::MoeRouter => {
                        layer_moe_router_bytes[idx] = layer_moe_router_bytes[idx]
                            .checked_add(byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("layer_moe_router_bytes"))?;
                    }
                    LayerTensorRole::SharedExpert => {
                        layer_moe_shared_bytes[idx] = layer_moe_shared_bytes[idx]
                            .checked_add(byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("layer_moe_shared_bytes"))?;
                    }
                    LayerTensorRole::RoutedExpert(eid) => {
                        layer_moe_routed_bytes[idx] = layer_moe_routed_bytes[idx]
                            .checked_add(byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("layer_moe_routed_bytes"))?;
                        layer_expert_ids[idx].insert(eid);
                    }
                }

                let range_pos = options
                    .ranges
                    .iter()
                    .position(|r| r.contains(layer_idx))
                    .ok_or_else(|| {
                        ShardError::InvalidLayerRanges(format!(
                            "layer {layer_idx} not covered by target ranges"
                        ))
                    })?;
                range_buckets[range_pos].push(name.clone());
            }
        }
    }

    // Build deterministic shard plan (shared boundaries + layer ranges).
    let mut planned = Vec::new();
    if !embed_tensors.is_empty() {
        embed_tensors.sort();
        planned.push(PlannedShard {
            shard_id: "embed".to_string(),
            kind: ShardKind::Embed,
            layer_range: None,
            tensor_names: embed_tensors,
        });
    }
    if !norm_tensors.is_empty() {
        norm_tensors.sort();
        planned.push(PlannedShard {
            shard_id: "norm".to_string(),
            kind: ShardKind::Norm,
            layer_range: None,
            tensor_names: norm_tensors,
        });
    }
    if !lm_head_tensors.is_empty() {
        lm_head_tensors.sort();
        planned.push(PlannedShard {
            shard_id: "lm_head".to_string(),
            kind: ShardKind::LmHead,
            layer_range: None,
            tensor_names: lm_head_tensors,
        });
    }

    for (range, mut names) in options.ranges.iter().copied().zip(range_buckets) {
        if names.is_empty() {
            return Err(ShardError::InvalidLayerRanges(format!(
                "layer range [{}, {}) contains zero source tensors",
                range.start, range.end
            )));
        }
        names.sort();
        planned.push(PlannedShard {
            shard_id: format!("layers_{:04}_{:04}", range.start, range.end),
            kind: ShardKind::LayerRange,
            layer_range: Some(range),
            tensor_names: names,
        });
    }

    // Guarantee exact 1-to-1 assignment of every source tensor (no drops, no duplicates).
    let mut assigned = BTreeSet::new();
    for p in &planned {
        for name in &p.tensor_names {
            if !assigned.insert(name.clone()) {
                return Err(ShardError::DuplicateTensor(name.clone()));
            }
        }
    }
    if assigned.len() != loaded.tensors.len() {
        return Err(ShardError::ManifestValidation(format!(
            "internal assignment mismatch: assigned {} tensors vs {} source tensors",
            assigned.len(),
            loaded.tensors.len()
        )));
    }

    // Create output directory and `shards/` safely without symlinks.
    ensure_dir_no_symlink(&options.output_dir, Path::new("shards"))?;

    // Emit each shard atomically, verifying chunks + Merkle root + safetensors header on `.part` before rename.
    let mut shard_entries = Vec::with_capacity(planned.len());
    let mut shared_summary = SharedTensorsSummary::default();

    for plan in planned {
        let rel_path = format!("shards/{}.safetensors", plan.shard_id);
        let chunks_idx_rel = format!("shards/{}.chunks.idx", plan.shard_id);
        validate_safe_rel_path(&rel_path)?;
        validate_safe_rel_path(&chunks_idx_rel)?;

        let mut expected_tensors = Vec::with_capacity(plan.tensor_names.len());
        let mut write_specs = Vec::with_capacity(plan.tensor_names.len());
        for name in &plan.tensor_names {
            let desc = &loaded.tensors[name].descriptor;
            let byte_len = desc.byte_len();
            expected_tensors.push(ExpectedTensor {
                name: desc.name.clone(),
                dtype: desc.dtype,
                shape: desc.shape.clone(),
                byte_len,
            });
            write_specs.push(WriteTensorSpec {
                name: desc.name.clone(),
                dtype: desc.dtype,
                shape: desc.shape.clone(),
                byte_len,
            });
        }

        match plan.kind {
            ShardKind::Embed => shared_summary.embed = expected_tensors.clone(),
            ShardKind::Norm => shared_summary.norm = expected_tensors.clone(),
            ShardKind::LmHead => shared_summary.lm_head = expected_tensors.clone(),
            _ => {}
        }

        let (header_bytes, _) =
            build_canonical_safetensors_header(&write_specs, &BTreeMap::new())?;
        let target_shard_path = options.output_dir.join(&rel_path);
        let chunk_size = options.chunk_size;
        let shard_id_for_verify = plan.shard_id.clone();

        let (total_bytes, leaves, chunk_root) = atomic_write_file(
            &target_shard_path,
            |part_file| {
                let buffered = BufWriter::new(part_file);
                let mut tee = TeeChunkWriter::new(buffered, chunk_size)?;
                tee.write_all(&(header_bytes.len() as u64).to_le_bytes())
                    .map_err(|e| ShardError::io(&target_shard_path, e))?;
                tee.write_all(&header_bytes)
                    .map_err(|e| ShardError::io(&target_shard_path, e))?;

                for name in &plan.tensor_names {
                    let tref = &loaded.tensors[name];
                    let src_entry = &mut loaded.files[tref.file_idx];
                    let abs_offset = src_entry
                        .header
                        .data_start
                        .checked_add(tref.descriptor.data_offsets.0)
                        .ok_or(ShardError::ArithmeticOverflow("source tensor offset"))?;
                    copy_exact_range(
                        &mut src_entry.file,
                        &src_entry.path,
                        abs_offset,
                        tref.descriptor.byte_len(),
                        &mut tee,
                        &target_shard_path,
                    )?;
                }

                let mut out = tee.into_inner_and_finalize()?;
                out.inner
                    .flush()
                    .map_err(|e| ShardError::io(&target_shard_path, e))?;
                Ok((out.total_bytes, out.leaves, out.root))
            },
            |part_path, (expected_total_bytes, expected_leaves, expected_root)| {
                verify_staged_part_file(
                    part_path,
                    &shard_id_for_verify,
                    chunk_size,
                    *expected_total_bytes,
                    expected_leaves,
                    expected_root,
                    &expected_tensors,
                )
            },
        )?;

        // Atomically write chunks.idx (`n_chunks * 32 B`).
        let idx_bytes = encode_chunks_index(&leaves);
        let target_idx_path = options.output_dir.join(&chunks_idx_rel);
        atomic_write_file(
            &target_idx_path,
            |part_file| {
                part_file
                    .write_all(&idx_bytes)
                    .map_err(|e| ShardError::io(&target_idx_path, e))
            },
            |_, ()| Ok(()),
        )?;

        let n_chunks = u32::try_from(leaves.len())
            .map_err(|_| ShardError::ArithmeticOverflow("n_chunks"))?;

        shard_entries.push(ShardEntry {
            shard_id: plan.shard_id,
            kind: plan.kind,
            layer_range: plan.layer_range,
            relative_path: rel_path,
            chunks_index_path: chunks_idx_rel,
            total_bytes,
            n_chunks,
            chunk_root: hex::encode(chunk_root),
            expected_tensors,
        });
    }

    // Assemble per-layer stats and manifest metadata.
    let mut per_layer_stats = Vec::with_capacity(num_layers as usize);
    let mut observed_moe = false;
    for idx in 0..num_layers as usize {
        let num_experts_present = u32::try_from(layer_expert_ids[idx].len())
            .map_err(|_| ShardError::ArithmeticOverflow("num_routed_experts_present"))?;
        let is_moe_layer = num_experts_present > 0
            || layer_moe_routed_bytes[idx] > 0
            || layer_moe_router_bytes[idx] > 0;
        if is_moe_layer {
            observed_moe = true;
        }
        per_layer_stats.push(LayerByteBreakdown {
            layer_index: idx as u32,
            total_bytes: per_layer_bytes[idx],
            attention_bytes: layer_attn_bytes[idx],
            dense_bytes: layer_dense_bytes[idx],
            moe_routed_bytes: layer_moe_routed_bytes[idx],
            moe_shared_bytes: layer_moe_shared_bytes[idx],
            moe_router_bytes: layer_moe_router_bytes[idx],
            is_moe: is_moe_layer,
            num_routed_experts_present: num_experts_present,
        });
    }

    let resolved_dtype = loaded
        .config
        .resolved_dtype(first_dtype.unwrap_or(TensorDtype::BF16));
    let kv_bytes_per_token_per_layer = loaded.config.kv_bytes_per_token_per_layer(resolved_dtype)?;
    let legal_cut_indices: Vec<u32> = (0..=num_layers).collect();

    let manifest = ModelManifest {
        manifest_version: MANIFEST_JSON_VERSION,
        model_id,
        architecture: loaded.config.architecture_name(),
        arch_id: loaded.config.architecture_id(),
        dtype: resolved_dtype.as_str().to_string(),
        num_layers,
        hidden_size: loaded.config.hidden_size,
        vocab_size: loaded.config.vocab_size,
        num_kv_heads: loaded.config.effective_kv_heads(),
        head_dim: loaded.config.effective_head_dim(),
        num_routed_experts: loaded.config.routed_experts().unwrap_or(0),
        num_experts_per_tok: loaded.config.num_experts_per_tok.unwrap_or(0),
        first_k_dense_replace: loaded.config.first_k_dense_replace.unwrap_or(0),
        is_moe: loaded.config.is_moe() || observed_moe,
        has_mla: loaded.config.has_mla(),
        tied_embeddings: loaded.config.tie_word_embeddings.unwrap_or(false),
        chunk_size: options.chunk_size,
        config_digest: hex::encode(loaded.config_digest),
        per_layer_bytes,
        per_layer_stats,
        legal_cut_indices,
        kv_bytes_per_token_per_layer,
        shared_tensors: shared_summary,
        shards: shard_entries,
        source_metadata: loaded.metadata,
    };

    manifest.validate()?;
    // Also validate binary V1 conversion succeeds cleanly.
    let _ = manifest.to_binary_v1()?;

    // Atomically write `manifest.json`.
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| ShardError::json("serialize manifest.json", e))?;
    let manifest_path = options.output_dir.join("manifest.json");
    atomic_write_file(
        &manifest_path,
        |part_file| {
            part_file
                .write_all(&manifest_bytes)
                .map_err(|e| ShardError::io(&manifest_path, e))
        },
        |_, ()| Ok(()),
    )?;

    Ok(manifest)
}

/// Re-read and verify a staged `.part` file's byte length, chunk hashes, Merkle root,
/// and safetensors header BEFORE atomic rename into the immutable store (`R14`).
fn verify_staged_part_file(
    part_path: &Path,
    shard_id: &str,
    chunk_size: u32,
    expected_total_bytes: u64,
    expected_leaves: &[[u8; 32]],
    expected_root: &[u8; 32],
    expected_tensors: &[ExpectedTensor],
) -> Result<()> {
    let mut file = File::open(part_path).map_err(|e| ShardError::io(part_path, e))?;
    let actual_len = file
        .metadata()
        .map_err(|e| ShardError::io(part_path, e))?
        .len();
    if actual_len != expected_total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: part_path.to_path_buf(),
            expected: expected_total_bytes,
            actual: actual_len,
        });
    }

    let mut buf = vec![0u8; chunk_size as usize];
    let mut leaves = Vec::with_capacity(expected_leaves.len());
    let mut chunk_idx: u32 = 0;

    loop {
        let n = read_up_to(&mut file, &mut buf, part_path)?;
        if n == 0 {
            break;
        }
        let leaf = hash_chunk_leaf(chunk_idx, &buf[..n]);
        let expected_leaf = expected_leaves.get(chunk_idx as usize).ok_or_else(|| {
            ShardError::MerkleRootMismatch {
                shard_id: shard_id.to_string(),
                expected: hex::encode(expected_root),
                actual: "<extra-chunk>".to_string(),
            }
        })?;
        if &leaf != expected_leaf {
            return Err(ShardError::ChunkHashMismatch {
                shard_id: shard_id.to_string(),
                chunk_index: chunk_idx,
                expected: hex::encode(expected_leaf),
                actual: hex::encode(leaf),
            });
        }
        leaves.push(leaf);
        chunk_idx = chunk_idx
            .checked_add(1)
            .ok_or(ShardError::ArithmeticOverflow("staged chunk_idx"))?;
    }

    let actual_root = compute_merkle_root(&leaves)?;
    if &actual_root != expected_root {
        return Err(ShardError::MerkleRootMismatch {
            shard_id: shard_id.to_string(),
            expected: hex::encode(expected_root),
            actual: hex::encode(actual_root),
        });
    }

    let header = parse_safetensors_header(&mut file, part_path)?;
    if header.tensors.len() != expected_tensors.len() {
        return Err(ShardError::TensorListMismatch {
            shard_id: shard_id.to_string(),
            details: format!(
                "staged header has {} tensors, expected {}",
                header.tensors.len(),
                expected_tensors.len()
            ),
        });
    }

    Ok(())
}

pub(crate) fn read_up_to(file: &mut File, buf: &mut [u8], path: &Path) -> Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(ShardError::io(path, e)),
        }
    }
    Ok(total)
}

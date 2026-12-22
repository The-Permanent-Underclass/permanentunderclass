use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::binary_manifest::{ShardKind, NONE_U16};
use crate::classify::{
    classify_tensor, validate_layer_ranges, LayerRange, LayerTensorRole, SharedBoundaryKind,
    TensorPlacement,
};
use crate::config::HfModelConfig;
use crate::error::{Result, ShardError};
use crate::manifest::{
    ExpectedTensor, LayerByteBreakdown, ModelManifest, ShardEntry, SharedTensorsSummary,
    MANIFEST_JSON_VERSION, MAX_SHARDS,
};
use crate::merkle::{
    encode_chunks_index, validate_chunk_size, StreamingMerkleRoot, TeeChunkWriter, CHUNK_DOMAIN,
    DEFAULT_CHUNK_SIZE,
};
use crate::path_safety::{read_file_bounded, validate_safe_rel_path, CheckedDir, EntryKind};
use crate::safetensors_io::{
    build_canonical_safetensors_header, copy_exact_range, parse_safetensors_header,
    SafetensorsHeader, TensorDescriptor, TensorDtype, WriteTensorSpec,
};
use crate::verifier::verify_expected_tensors_against_header;

/// Maximum permitted `config.json` byte size (`16 MiB`).
pub const MAX_CONFIG_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum permitted `model.safetensors.index.json` byte size (`100,000,000` bytes).
pub const MAX_INDEX_JSON_BYTES: u64 = 100_000_000;

/// Fixed streaming read buffer for verifying staged files (`64 KiB`).
const STAGED_VERIFY_BUF_BYTES: usize = 64 * 1024;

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
    #[serde(deserialize_with = "crate::safetensors_io::deserialize_unique_string_map")]
    weight_map: BTreeMap<String, String>,
}

struct SourceFileEntry {
    rel_name: String,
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

fn load_hf_model_sources(input_dir_path: &Path) -> Result<LoadedHfModel> {
    // Walk ALL ancestors of input_dir without following any symlink (`INV-7`, `S2`).
    let input_dir = CheckedDir::open_existing(input_dir_path)?;

    // 1. Read and hash config.json (bounded, no symlinks).
    let (config_path, mut config_file, config_len) = input_dir.open_regular_name("config.json")?;
    let config_bytes = read_file_bounded(
        &mut config_file,
        config_len,
        MAX_CONFIG_JSON_BYTES,
        &config_path,
    )?;
    let config_digest = *blake3::hash(&config_bytes).as_bytes();
    let config = HfModelConfig::from_json_bytes(&config_bytes)?;

    // 2. Detect sharded index vs single model.safetensors without following symlinks.
    let mut files: Vec<SourceFileEntry> = Vec::new();
    let mut tensors = BTreeMap::new();
    let mut metadata = BTreeMap::new();

    match input_dir.exists_no_follow("model.safetensors.index.json")? {
        Some(EntryKind::File) => {
            let (index_path, mut index_file, index_len) =
                input_dir.open_regular_name("model.safetensors.index.json")?;
            let index_bytes = read_file_bounded(
                &mut index_file,
                index_len,
                MAX_INDEX_JSON_BYTES,
                &index_path,
            )?;
            let index: HfSafetensorsIndex = serde_json::from_slice(&index_bytes)
                .map_err(|e| ShardError::json("model.safetensors.index.json", e))?;
            if index.weight_map.is_empty() {
                return Err(ShardError::InvalidConfig(
                    "model.safetensors.index.json weight_map is empty".to_string(),
                ));
            }

            // Collect unique shard filenames deterministically and reject duplicate physical
            // tensor definitions across different referenced files before deduplication.
            let mut rel_to_idx: BTreeMap<String, usize> = BTreeMap::new();
            let mut seen_physical_tensors: BTreeMap<String, usize> = BTreeMap::new();

            for rel_file in index.weight_map.values() {
                validate_safe_rel_path(rel_file)?;
                if !rel_to_idx.contains_key(rel_file) {
                    let (full_path, mut file, _) = input_dir.open_regular_rel(rel_file)?;
                    let header = parse_safetensors_header(&mut file, &full_path)?;
                    for (k, v) in &header.metadata {
                        metadata.entry(k.clone()).or_insert_with(|| v.clone());
                    }
                    let idx = files.len();
                    for tensor_name in header.tensors.keys() {
                        if let Some(&prev_file_idx) = seen_physical_tensors.get(tensor_name) {
                            return Err(ShardError::DuplicateTensor(format!(
                                "{tensor_name} (present in both '{}' and '{rel_file}')",
                                files[prev_file_idx].rel_name
                            )));
                        }
                        seen_physical_tensors.insert(tensor_name.clone(), idx);
                    }
                    files.push(SourceFileEntry {
                        rel_name: rel_file.clone(),
                        path: full_path,
                        file,
                        header,
                    });
                    rel_to_idx.insert(rel_file.clone(), idx);
                }
            }

            // Enforce exact 1-to-1 match between weight_map and every physical (file, tensor).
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

            for (file_idx, src) in files.iter().enumerate() {
                for tensor_name in src.header.tensors.keys() {
                    match index.weight_map.get(tensor_name) {
                        None => {
                            return Err(ShardError::InvalidSafetensorsHeader(format!(
                                "tensor '{tensor_name}' in '{}' is missing from model.safetensors.index.json weight_map",
                                src.rel_name
                            )));
                        }
                        Some(mapped_file) if rel_to_idx.get(mapped_file) != Some(&file_idx) => {
                            return Err(ShardError::DuplicateTensor(format!(
                                "{tensor_name} (in '{}' but weight_map points to '{mapped_file}')",
                                src.rel_name
                            )));
                        }
                        Some(_) => {}
                    }
                }
            }
        }
        Some(EntryKind::Dir | EntryKind::Other) => {
            return Err(ShardError::NotARegularFile(
                input_dir.path().join("model.safetensors.index.json"),
            ));
        }
        None => {
            let (full_path, mut file, _) = input_dir.open_regular_name("model.safetensors")?;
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
                rel_name: "model.safetensors".to_string(),
                path: full_path,
                file,
                header,
            });
        }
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

struct StagedFile {
    in_shards_dir: bool,
    part_name: String,
    final_name: String,
}

/// RAII guard that removes every staged `.part` file and rolls back any final files published
/// during a failed split run, preserving any pre-existing store untouched (`INV-2`, `INV-7`).
struct SplitRollbackGuard<'a> {
    output_dir: &'a CheckedDir,
    shards_dir: &'a CheckedDir,
    staged_parts: Vec<(bool, String)>,
    published_finals: Vec<(bool, String)>,
    committed: bool,
}

impl<'a> SplitRollbackGuard<'a> {
    fn new(output_dir: &'a CheckedDir, shards_dir: &'a CheckedDir) -> Self {
        Self {
            output_dir,
            shards_dir,
            staged_parts: Vec::new(),
            published_finals: Vec::new(),
            committed: false,
        }
    }

    fn track_part(&mut self, in_shards_dir: bool, part_name: String) {
        self.staged_parts.push((in_shards_dir, part_name));
    }

    fn track_published(&mut self, in_shards_dir: bool, final_name: String) {
        self.published_finals.push((in_shards_dir, final_name));
    }

    fn commit(mut self) {
        self.committed = true;
    }
}

impl Drop for SplitRollbackGuard<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for (in_shards_dir, part_name) in &self.staged_parts {
            let dir = if *in_shards_dir {
                self.shards_dir
            } else {
                self.output_dir
            };
            let _ = dir.unlink_name(part_name);
        }
        for (in_shards_dir, final_name) in &self.published_finals {
            let dir = if *in_shards_dir {
                self.shards_dir
            } else {
                self.output_dir
            };
            let _ = dir.unlink_name(final_name);
        }
    }
}

/// Split a Hugging Face `safetensors` model directory into immutable layer-range and
/// shared-boundary shards indexed by a deterministic chunked BLAKE3 Merkle manifest (`INV-2`, `S2`).
pub fn split_model(options: &SplitOptions) -> Result<ModelManifest> {
    validate_chunk_size(options.chunk_size)?;
    // Check existing ancestors of output_dir for symlinks BEFORE doing any work or creating dirs.
    CheckedDir::check_existing_ancestors_no_symlink(&options.output_dir)?;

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
    let n_layers = num_layers as usize;
    let mut embed_tensors = Vec::new();
    let mut norm_tensors = Vec::new();
    let mut lm_head_tensors = Vec::new();
    let mut range_buckets: Vec<Vec<String>> = vec![Vec::new(); options.ranges.len()];

    let mut per_layer_bytes = vec![0u64; n_layers];
    let mut layer_attn_bytes = vec![0u64; n_layers];
    let mut layer_dense_bytes = vec![0u64; n_layers];
    let mut layer_moe_routed_bytes = vec![0u64; n_layers];
    let mut layer_moe_shared_bytes = vec![0u64; n_layers];
    let mut layer_moe_router_bytes = vec![0u64; n_layers];
    let mut layer_expert_ids: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n_layers];
    let mut layer_tensor_counts = vec![0usize; n_layers];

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
                layer_tensor_counts[idx] += 1;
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

    // Reject incomplete models where any declared layer has zero tensors (`INV-2`, `S2`).
    for (idx, &count) in layer_tensor_counts.iter().enumerate() {
        if count == 0 {
            return Err(ShardError::InvalidConfig(format!(
                "incomplete source model: layer {idx} contains zero tensors"
            )));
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

    if planned.is_empty() || planned.len() > MAX_SHARDS {
        return Err(ShardError::ManifestValidation(format!(
            "planned shard count {} must be in 1..={MAX_SHARDS}",
            planned.len()
        )));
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

    // Validate metadata & binary V1 representability BEFORE touching output_dir (`INV-2`, `INV-7`).
    let resolved_dtype = loaded
        .config
        .resolved_dtype(first_dtype.unwrap_or(TensorDtype::BF16));
    let kv_bytes_per_token_per_layer =
        loaded.config.kv_bytes_per_token_per_layer(resolved_dtype)?;
    if kv_bytes_per_token_per_layer == 0 {
        return Err(ShardError::InvalidConfig(
            "kv_bytes_per_token_per_layer must be > 0".to_string(),
        ));
    }
    u32::try_from(kv_bytes_per_token_per_layer)
        .map_err(|_| ShardError::ArithmeticOverflow("kv_bytes_per_token_per_layer u32"))?;
    u32::try_from(planned.len()).map_err(|_| ShardError::ArithmeticOverflow("shard_count"))?;
    for p in &planned {
        if let Some(r) = p.layer_range {
            if r.end >= u32::from(NONE_U16) {
                return Err(ShardError::BinaryCodec(format!(
                    "layer_range [{}, {}) exceeds u16 binary manifest range",
                    r.start, r.end
                )));
            }
        }
    }

    // Open/create output directory tree safely without following ANY symlink along any component.
    let output_dir = CheckedDir::ensure_dir_tree(&options.output_dir)?;
    // Refuse to clobber an already published immutable store (`INV-2`).
    if output_dir.exists_no_follow("manifest.json")?.is_some() {
        return Err(ShardError::AlreadyExists(
            output_dir.path().join("manifest.json"),
        ));
    }

    let shards_dir = output_dir.ensure_subdir("shards")?;
    // Pre-check that no target shard or index file already exists (no-clobber).
    for plan in &planned {
        let shard_file_name = format!("{}.safetensors", plan.shard_id);
        let idx_file_name = format!("{}.chunks.idx", plan.shard_id);
        if shards_dir.exists_no_follow(&shard_file_name)?.is_some() {
            return Err(ShardError::AlreadyExists(
                shards_dir.path().join(shard_file_name),
            ));
        }
        if shards_dir.exists_no_follow(&idx_file_name)?.is_some() {
            return Err(ShardError::AlreadyExists(
                shards_dir.path().join(idx_file_name),
            ));
        }
    }

    let mut rollback = SplitRollbackGuard::new(&output_dir, &shards_dir);
    let mut staged_to_publish = Vec::with_capacity(planned.len() * 2 + 1);
    let mut shard_entries = Vec::with_capacity(planned.len());
    let mut shared_summary = SharedTensorsSummary::default();

    // Phase 1: Stage every shard + chunks.idx as exclusive `.part` files and verify before publishing anything.
    for plan in planned {
        let shard_file_name = format!("{}.safetensors", plan.shard_id);
        let idx_file_name = format!("{}.chunks.idx", plan.shard_id);
        let rel_path = format!("shards/{shard_file_name}");
        let chunks_idx_rel = format!("shards/{idx_file_name}");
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

        let (header_bytes, _) = build_canonical_safetensors_header(&write_specs, &BTreeMap::new())?;
        let chunk_size = options.chunk_size;

        let (shard_part_name, shard_part_path, mut shard_part_file) =
            shards_dir.create_exclusive_part(&shard_file_name)?;
        rollback.track_part(true, shard_part_name.clone());

        let (total_bytes, leaves, chunk_root) = {
            let buffered = BufWriter::new(&mut shard_part_file);
            let mut tee = TeeChunkWriter::new(buffered, chunk_size)?;
            tee.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .map_err(|e| ShardError::io(&shard_part_path, e))?;
            tee.write_all(&header_bytes)
                .map_err(|e| ShardError::io(&shard_part_path, e))?;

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
                    &shard_part_path,
                )?;
            }

            let mut out = tee.into_inner_and_finalize()?;
            out.inner
                .flush()
                .map_err(|e| ShardError::io(&shard_part_path, e))?;
            (out.total_bytes, out.leaves, out.root)
        };
        shard_part_file
            .sync_all()
            .map_err(|e| ShardError::io(&shard_part_path, e))?;
        drop(shard_part_file);

        let n_chunks =
            u32::try_from(leaves.len()).map_err(|_| ShardError::ArithmeticOverflow("n_chunks"))?;

        let shard_entry = ShardEntry {
            shard_id: plan.shard_id,
            kind: plan.kind,
            layer_range: plan.layer_range,
            relative_path: rel_path,
            chunks_index_path: chunks_idx_rel,
            total_bytes,
            n_chunks,
            chunk_root: hex::encode(chunk_root),
            expected_tensors,
        };

        // Reopen staged `.part` anchored to `shards_dir` with `O_NOFOLLOW` and verify chunks,
        // Merkle root, exact byte length, and exact safetensors tensor list.
        verify_staged_part_file(
            &shards_dir,
            &shard_part_name,
            &shard_entry,
            chunk_size,
            &leaves,
            &chunk_root,
        )?;

        // Stage `chunks.idx` as an exclusive `.part` file.
        let idx_bytes = encode_chunks_index(&leaves);
        let (idx_part_name, idx_part_path, mut idx_part_file) =
            shards_dir.create_exclusive_part(&idx_file_name)?;
        rollback.track_part(true, idx_part_name.clone());
        idx_part_file
            .write_all(&idx_bytes)
            .map_err(|e| ShardError::io(&idx_part_path, e))?;
        idx_part_file
            .sync_all()
            .map_err(|e| ShardError::io(&idx_part_path, e))?;
        drop(idx_part_file);

        staged_to_publish.push(StagedFile {
            in_shards_dir: true,
            part_name: shard_part_name,
            final_name: shard_file_name,
        });
        staged_to_publish.push(StagedFile {
            in_shards_dir: true,
            part_name: idx_part_name,
            final_name: idx_file_name,
        });
        shard_entries.push(shard_entry);
    }

    // Phase 2: Assemble and validate complete ModelManifest + binary V1 BEFORE publishing ANY file.
    let mut per_layer_stats = Vec::with_capacity(n_layers);
    let mut observed_moe = false;
    for idx in 0..n_layers {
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
    let _ = manifest.to_binary_v1()?;

    // Stage `manifest.json` as an exclusive `.part` file.
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)
        .map_err(|e| ShardError::json("serialize manifest.json", e))?;
    let (manifest_part_name, manifest_part_path, mut manifest_part_file) =
        output_dir.create_exclusive_part("manifest.json")?;
    rollback.track_part(false, manifest_part_name.clone());
    manifest_part_file
        .write_all(&manifest_bytes)
        .map_err(|e| ShardError::io(&manifest_part_path, e))?;
    manifest_part_file
        .sync_all()
        .map_err(|e| ShardError::io(&manifest_part_path, e))?;
    drop(manifest_part_file);

    // Phase 3: Atomic no-clobber publication of all shards/indices first, then `manifest.json` last.
    for item in staged_to_publish {
        let dir = if item.in_shards_dir {
            &shards_dir
        } else {
            &output_dir
        };
        dir.publish_part_noclobber(&item.part_name, &item.final_name)?;
        rollback.track_published(item.in_shards_dir, item.final_name);
    }

    output_dir.publish_part_noclobber(&manifest_part_name, "manifest.json")?;
    rollback.commit();

    Ok(manifest)
}

/// Re-read and verify a staged `.part` file anchored to `shards_dir` (no symlinks)
/// using a fixed 64 KiB buffer and O(log N) Merkle accumulator BEFORE publication (`R14`).
fn verify_staged_part_file(
    shards_dir: &CheckedDir,
    part_name: &str,
    shard: &ShardEntry,
    chunk_size: u32,
    expected_leaves: &[[u8; 32]],
    expected_root: &[u8; 32],
) -> Result<()> {
    let (part_path, mut file, actual_len) = shards_dir.open_regular_name(part_name)?;
    if actual_len != shard.total_bytes {
        return Err(ShardError::FileSizeMismatch {
            path: part_path,
            expected: shard.total_bytes,
            actual: actual_len,
        });
    }

    let mut read_buf = vec![0u8; STAGED_VERIFY_BUF_BYTES];
    let mut merkle = StreamingMerkleRoot::new();
    let mut bytes_remaining = shard.total_bytes;

    for (idx_usize, expected_leaf) in expected_leaves.iter().enumerate() {
        let chunk_idx = u32::try_from(idx_usize)
            .map_err(|_| ShardError::ArithmeticOverflow("staged chunk_idx"))?;
        let mut chunk_rem = bytes_remaining.min(u64::from(chunk_size));
        if chunk_rem == 0 {
            return Err(ShardError::FileSizeMismatch {
                path: part_path,
                expected: shard.total_bytes,
                actual: shard.total_bytes - bytes_remaining,
            });
        }
        let mut hasher = blake3::Hasher::new();
        hasher.update(CHUNK_DOMAIN);
        hasher.update(&chunk_idx.to_le_bytes());

        while chunk_rem > 0 {
            let want = (read_buf.len() as u64).min(chunk_rem) as usize;
            let n = read_up_to(&mut file, &mut read_buf[..want], &part_path)?;
            if n < want {
                return Err(ShardError::FileSizeMismatch {
                    path: part_path,
                    expected: shard.total_bytes,
                    actual: shard.total_bytes - bytes_remaining + (n as u64),
                });
            }
            hasher.update(&read_buf[..n]);
            chunk_rem -= n as u64;
            bytes_remaining -= n as u64;
        }

        let leaf = *hasher.finalize().as_bytes();
        if &leaf != expected_leaf {
            return Err(ShardError::ChunkHashMismatch {
                shard_id: shard.shard_id.clone(),
                chunk_index: chunk_idx,
                expected: hex::encode(expected_leaf),
                actual: hex::encode(leaf),
            });
        }
        merkle.push_leaf(leaf)?;
    }

    // Confirm EOF (no concurrent growth).
    let mut extra = [0u8; 1];
    if read_up_to(&mut file, &mut extra, &part_path)? != 0 {
        return Err(ShardError::FileSizeMismatch {
            path: part_path,
            expected: shard.total_bytes,
            actual: shard.total_bytes.saturating_add(1),
        });
    }

    let actual_root = merkle.finalize()?;
    if &actual_root != expected_root {
        return Err(ShardError::MerkleRootMismatch {
            shard_id: shard.shard_id.clone(),
            expected: hex::encode(expected_root),
            actual: hex::encode(actual_root),
        });
    }

    let header = parse_safetensors_header(&mut file, &part_path)?;
    verify_expected_tensors_against_header(shard, &header)?;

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

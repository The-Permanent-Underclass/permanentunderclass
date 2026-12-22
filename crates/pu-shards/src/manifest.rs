use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::binary_manifest::{
    ModelManifestV1, ShardKind, ShardManifestV1, MANIFEST_BINARY_VERSION_V1, MAX_MODEL_LAYERS,
    MODEL_FLAG_HAS_MLA, MODEL_FLAG_IS_MOE, MODEL_FLAG_TIED_EMBEDDINGS, NONE_U16,
};
use crate::classify::{
    classify_tensor, validate_layer_ranges, LayerRange, LayerTensorRole, SharedBoundaryKind,
    TensorPlacement,
};
use crate::error::{Result, ShardError};
use crate::merkle::{compute_merkle_root, validate_chunk_size};
use crate::path_safety::validate_safe_rel_path;
use crate::safetensors_io::{
    deserialize_bounded_shape, deserialize_bounded_vec, TensorDtype, MAX_METADATA_ENTRIES,
    MAX_TENSOR_RANK, MAX_TOTAL_TENSORS,
};

/// Current JSON manifest schema version.
pub const MANIFEST_JSON_VERSION: u32 = 1;

/// Maximum permitted `manifest.json` byte size (`100,000,000` bytes).
pub const MAX_MANIFEST_JSON_BYTES: u64 = 100_000_000;

/// Maximum permitted shard entries in a single manifest.
pub const MAX_SHARDS: usize = 65_536;

const MAX_MODEL_LAYERS_USIZE: usize = MAX_MODEL_LAYERS as usize;
const MAX_LEGAL_CUT_INDICES: usize = MAX_MODEL_LAYERS_USIZE + 1;

fn deserialize_bounded_expected_tensors<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<ExpectedTensor>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, ExpectedTensor, MAX_TOTAL_TENSORS>(deserializer)
}

fn deserialize_bounded_layer_bytes<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, u64, MAX_MODEL_LAYERS_USIZE>(deserializer)
}

fn deserialize_bounded_layer_stats<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<LayerByteBreakdown>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, LayerByteBreakdown, MAX_MODEL_LAYERS_USIZE>(deserializer)
}

fn deserialize_bounded_cut_indices<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<u32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, u32, MAX_LEGAL_CUT_INDICES>(deserializer)
}

fn deserialize_bounded_shards<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<ShardEntry>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserialize_bounded_vec::<D, ShardEntry, MAX_SHARDS>(deserializer)
}

/// Expected tensor entry recorded in `manifest.json` for exact stage verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTensor {
    pub name: String,
    pub dtype: TensorDtype,
    #[serde(deserialize_with = "deserialize_bounded_shape")]
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

impl ExpectedTensor {
    /// Validate that `shape` rank is bounded and `byte_len` matches `dtype * prod(shape)` with overflow protection.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(ShardError::ManifestValidation(
                "expected tensor name must not be empty".to_string(),
            ));
        }
        if self.shape.len() > MAX_TENSOR_RANK {
            return Err(ShardError::TensorRankTooLarge {
                tensor: self.name.clone(),
                rank: self.shape.len(),
                max: MAX_TENSOR_RANK,
            });
        }
        let expected = self.dtype.checked_byte_len(&self.shape)?;
        if expected != self.byte_len {
            return Err(ShardError::TensorByteLengthMismatch {
                tensor: self.name.clone(),
                expected,
                actual: self.byte_len,
            });
        }
        Ok(())
    }
}

/// Exact per-layer byte accounting (distinguishing dense vs MoE layers).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerByteBreakdown {
    pub layer_index: u32,
    pub total_bytes: u64,
    pub attention_bytes: u64,
    pub dense_bytes: u64,
    pub moe_routed_bytes: u64,
    pub moe_shared_bytes: u64,
    pub moe_router_bytes: u64,
    pub is_moe: bool,
    pub num_routed_experts_present: u32,
}

/// Shared boundary tensors (`embed`, `norm`, `lm_head`) separated for client boundary hosting (`INV-4`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SharedTensorsSummary {
    #[serde(deserialize_with = "deserialize_bounded_expected_tensors")]
    pub embed: Vec<ExpectedTensor>,
    #[serde(deserialize_with = "deserialize_bounded_expected_tensors")]
    pub norm: Vec<ExpectedTensor>,
    #[serde(deserialize_with = "deserialize_bounded_expected_tensors")]
    pub lm_head: Vec<ExpectedTensor>,
}

/// Metadata for a single immutable content-addressed shard file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShardEntry {
    pub shard_id: String,
    pub kind: ShardKind,
    pub layer_range: Option<LayerRange>,
    pub relative_path: String,
    pub chunks_index_path: String,
    pub total_bytes: u64,
    pub n_chunks: u32,
    pub chunk_root: String,
    #[serde(deserialize_with = "deserialize_bounded_expected_tensors")]
    pub expected_tensors: Vec<ExpectedTensor>,
}

impl ShardEntry {
    /// Parse `chunk_root` hex string into a 32-byte digest.
    pub fn chunk_root_bytes(&self) -> Result<[u8; 32]> {
        decode_hex_32(&self.chunk_root, "chunk_root")
    }

    /// Compute deterministic BLAKE3 digest over the canonical sorted `expected_tensors` list.
    pub fn tensor_list_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"pu-shard-tensors-v1");
        hasher.update(&(self.expected_tensors.len() as u32).to_le_bytes());
        for t in &self.expected_tensors {
            hasher.update(&(t.name.len() as u32).to_le_bytes());
            hasher.update(t.name.as_bytes());
            hasher.update(&t.dtype.to_code().to_le_bytes());
            hasher.update(&(t.shape.len() as u32).to_le_bytes());
            for &dim in &t.shape {
                hasher.update(&dim.to_le_bytes());
            }
            hasher.update(&t.byte_len.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    /// Strictly validate this shard entry's paths, bounds, chunk count, root encoding,
    /// tensor descriptors, and binding of every tensor's classification to `kind` and `layer_range` (`INV-2`, `S2`).
    pub fn validate_entry(&self, num_layers: u32, chunk_size: u32) -> Result<()> {
        if num_layers == 0 || num_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::ManifestValidation(format!(
                "num_layers ({num_layers}) must be in 1..={MAX_MODEL_LAYERS}"
            )));
        }
        validate_chunk_size(chunk_size)?;

        if self.shard_id.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "shard_id must not be empty".to_string(),
            ));
        }

        validate_safe_rel_path(&self.relative_path)?;
        validate_safe_rel_path(&self.chunks_index_path)?;
        if self.relative_path == self.chunks_index_path {
            return Err(ShardError::DuplicateShardPath(self.relative_path.clone()));
        }

        if self.total_bytes == 0 {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' has total_bytes == 0",
                self.shard_id
            )));
        }
        let expected_chunks = self.total_bytes.div_ceil(u64::from(chunk_size));
        if self.n_chunks == 0 || u64::from(self.n_chunks) != expected_chunks {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' n_chunks ({}) != ceil({}/{}) ({expected_chunks})",
                self.shard_id, self.n_chunks, self.total_bytes, chunk_size
            )));
        }
        u64::from(self.n_chunks)
            .checked_mul(32)
            .ok_or(ShardError::ArithmeticOverflow("chunks.idx byte length"))?;

        self.chunk_root_bytes()?;

        if self.expected_tensors.is_empty() {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' must declare at least one expected tensor",
                self.shard_id
            )));
        }

        // Validate layer_range presence and bounds according to kind.
        let required_range = match self.kind {
            ShardKind::Embed | ShardKind::Norm | ShardKind::LmHead => {
                if self.layer_range.is_some() {
                    return Err(ShardError::ManifestValidation(format!(
                        "shared boundary shard '{}' ({:?}) must not declare layer_range",
                        self.shard_id, self.kind
                    )));
                }
                None
            }
            ShardKind::LayerRange
            | ShardKind::RoutedExpert
            | ShardKind::SharedExpert
            | ShardKind::Attn
            | ShardKind::DenseMlp => {
                let range = self.layer_range.ok_or_else(|| {
                    ShardError::ManifestValidation(format!(
                        "layer shard '{}' ({:?}) is missing layer_range",
                        self.shard_id, self.kind
                    ))
                })?;
                if range.start >= range.end || range.end > num_layers {
                    return Err(ShardError::ManifestValidation(format!(
                        "shard '{}' has invalid layer_range [{}, {}) for num_layers {num_layers}",
                        self.shard_id, range.start, range.end
                    )));
                }
                Some(range)
            }
        };

        let mut covered_layers = match (self.kind, required_range) {
            (ShardKind::LayerRange, Some(r)) => {
                if self.expected_tensors.len() < r.len() as usize {
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' declares {} layers [{}, {}) but only lists {} expected tensors",
                        self.shard_id,
                        r.len(),
                        r.start,
                        r.end,
                        self.expected_tensors.len()
                    )));
                }
                Some(vec![false; r.len() as usize])
            }
            _ => None,
        };

        let mut prev_name: Option<&str> = None;
        for t in &self.expected_tensors {
            t.validate()?;
            if let Some(prev) = prev_name {
                if t.name.as_str() <= prev {
                    return Err(ShardError::ManifestValidation(format!(
                        "expected_tensors in shard '{}' must be strictly sorted by name",
                        self.shard_id
                    )));
                }
            }
            prev_name = Some(t.name.as_str());

            let placement = classify_tensor(&t.name, num_layers)?;
            match (self.kind, placement, required_range) {
                (ShardKind::Embed, TensorPlacement::Shared(SharedBoundaryKind::Embed), None)
                | (ShardKind::Norm, TensorPlacement::Shared(SharedBoundaryKind::Norm), None)
                | (ShardKind::LmHead, TensorPlacement::Shared(SharedBoundaryKind::LmHead), None) => {
                }
                (ShardKind::LayerRange, TensorPlacement::Layer { layer_idx, .. }, Some(range))
                    if range.contains(layer_idx) =>
                {
                    if let Some(ref mut cov) = covered_layers {
                        cov[(layer_idx - range.start) as usize] = true;
                    }
                }
                (
                    ShardKind::RoutedExpert,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::RoutedExpert(_),
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::SharedExpert,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::SharedExpert,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::Attn,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::Attention,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::DenseMlp,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::Dense,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                _ => {
                    return Err(ShardError::ManifestValidation(format!(
                        "tensor '{}' (classified as {:?}) does not belong to shard '{}' (kind {:?}, layer_range {:?})",
                        t.name, placement, self.shard_id, self.kind, self.layer_range
                    )));
                }
            }
        }

        if let (Some(range), Some(cov)) = (required_range, covered_layers) {
            for (offset, present) in cov.into_iter().enumerate() {
                if !present {
                    let missing_layer = range.start + offset as u32;
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' declares [{}, {}) but contains zero tensors for layer {missing_layer}",
                        self.shard_id, range.start, range.end
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Rich JSON model manifest (`manifest.json`) indexing all immutable shards (`INV-2`, `R07`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub manifest_version: u32,
    pub model_id: String,
    pub architecture: String,
    pub arch_id: u16,
    pub dtype: String,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub num_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub first_k_dense_replace: u32,
    pub is_moe: bool,
    pub has_mla: bool,
    #[serde(default)]
    pub kv_lora_rank: Option<u32>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<u32>,
    pub tied_embeddings: bool,
    pub chunk_size: u32,
    pub config_digest: String,
    #[serde(deserialize_with = "deserialize_bounded_layer_bytes")]
    pub per_layer_bytes: Vec<u64>,
    #[serde(deserialize_with = "deserialize_bounded_layer_stats")]
    pub per_layer_stats: Vec<LayerByteBreakdown>,
    #[serde(deserialize_with = "deserialize_bounded_cut_indices")]
    pub legal_cut_indices: Vec<u32>,
    pub kv_bytes_per_token_per_layer: u64,
    pub shared_tensors: SharedTensorsSummary,
    #[serde(deserialize_with = "deserialize_bounded_shards")]
    pub shards: Vec<ShardEntry>,
    #[serde(
        default,
        deserialize_with = "crate::safetensors_io::deserialize_bounded_metadata_map"
    )]
    pub source_metadata: BTreeMap<String, String>,
}

impl ModelManifest {
    /// Strictly validate every schema invariant, path rule, range coverage, tensor placement,
    /// KV capacity consistency, and metadata reconciliation (`INV-2`, `S2`).
    pub fn validate(&self) -> Result<()> {
        if self.manifest_version != MANIFEST_JSON_VERSION {
            return Err(ShardError::ManifestValidation(format!(
                "unsupported manifest_version {} (expected {MANIFEST_JSON_VERSION})",
                self.manifest_version
            )));
        }
        if self.model_id.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "model_id must not be empty".to_string(),
            ));
        }
        if self.architecture.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "architecture must not be empty".to_string(),
            ));
        }
        // Require a valid canonical safetensors dtype.
        let parsed_dtype = TensorDtype::from_str(&self.dtype).map_err(|_| {
            ShardError::ManifestValidation(format!("invalid model dtype '{}'", self.dtype))
        })?;

        if self.num_layers == 0 || self.num_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::ManifestValidation(format!(
                "num_layers ({}) must be in 1..={MAX_MODEL_LAYERS}",
                self.num_layers
            )));
        }
        if self.hidden_size == 0 {
            return Err(ShardError::ManifestValidation(
                "hidden_size must be > 0".to_string(),
            ));
        }
        if self.vocab_size == 0 {
            return Err(ShardError::ManifestValidation(
                "vocab_size must be > 0".to_string(),
            ));
        }
        if self.first_k_dense_replace > self.num_layers {
            return Err(ShardError::ManifestValidation(format!(
                "first_k_dense_replace ({}) exceeds num_layers ({})",
                self.first_k_dense_replace, self.num_layers
            )));
        }
        if self.kv_bytes_per_token_per_layer == 0 {
            return Err(ShardError::ManifestValidation(
                "kv_bytes_per_token_per_layer must be > 0".to_string(),
            ));
        }
        if self.has_mla {
            let lora_rank = self.kv_lora_rank.filter(|&r| r > 0).ok_or_else(|| {
                ShardError::ManifestValidation(
                    "MLA manifest (has_mla=true) must declare kv_lora_rank > 0".to_string(),
                )
            })?;
            let rope_dim = self.qk_rope_head_dim.ok_or_else(|| {
                ShardError::ManifestValidation(
                    "MLA manifest (has_mla=true) must declare qk_rope_head_dim".to_string(),
                )
            })?;
            let expected_kv_bytes = u64::from(lora_rank)
                .checked_add(u64::from(rope_dim))
                .and_then(|v| v.checked_mul(parsed_dtype.byte_size()))
                .ok_or(ShardError::ArithmeticOverflow(
                    "MLA kv_bytes_per_token_per_layer",
                ))?;
            if self.kv_bytes_per_token_per_layer != expected_kv_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "MLA kv_bytes_per_token_per_layer ({}) does not match (kv_lora_rank ({lora_rank}) + qk_rope_head_dim ({rope_dim})) * dtype_bytes ({}) = {expected_kv_bytes}",
                    self.kv_bytes_per_token_per_layer,
                    parsed_dtype.byte_size()
                )));
            }
        } else {
            if self.kv_lora_rank.is_some() || self.qk_rope_head_dim.is_some() {
                return Err(ShardError::ManifestValidation(
                    "non-MLA manifest (has_mla=false) must not declare kv_lora_rank or qk_rope_head_dim"
                        .to_string(),
                ));
            }
            if self.num_kv_heads == 0 {
                return Err(ShardError::ManifestValidation(
                    "num_kv_heads must be > 0 for non-MLA models".to_string(),
                ));
            }
            if self.head_dim == 0 {
                return Err(ShardError::ManifestValidation(
                    "head_dim must be > 0 for non-MLA models".to_string(),
                ));
            }
            let expected_kv_bytes = 2u64
                .checked_mul(u64::from(self.num_kv_heads))
                .and_then(|v| v.checked_mul(u64::from(self.head_dim)))
                .and_then(|v| v.checked_mul(parsed_dtype.byte_size()))
                .ok_or(ShardError::ArithmeticOverflow(
                    "non-MLA kv_bytes_per_token_per_layer",
                ))?;
            if self.kv_bytes_per_token_per_layer != expected_kv_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "kv_bytes_per_token_per_layer ({}) does not match 2 * num_kv_heads ({}) * head_dim ({}) * dtype_bytes ({}) = {expected_kv_bytes}",
                    self.kv_bytes_per_token_per_layer,
                    self.num_kv_heads,
                    self.head_dim,
                    parsed_dtype.byte_size()
                )));
            }
        }
        if u32::try_from(self.kv_bytes_per_token_per_layer).is_err() {
            return Err(ShardError::ManifestValidation(format!(
                "kv_bytes_per_token_per_layer ({}) exceeds V1 u32 maximum ({})",
                self.kv_bytes_per_token_per_layer,
                u32::MAX
            )));
        }
        if self.source_metadata.len() > MAX_METADATA_ENTRIES {
            return Err(ShardError::ManifestValidation(format!(
                "source_metadata entry count ({}) exceeds maximum allowed {MAX_METADATA_ENTRIES}",
                self.source_metadata.len()
            )));
        }
        if self.num_routed_experts > 0 && !self.is_moe {
            return Err(ShardError::ManifestValidation(
                "manifest declares num_routed_experts > 0 with is_moe=false".to_string(),
            ));
        }
        validate_chunk_size(self.chunk_size)?;
        decode_hex_32(&self.config_digest, "config_digest")?;

        let n_layers = self.num_layers as usize;
        if self.per_layer_bytes.len() != n_layers {
            return Err(ShardError::ManifestValidation(format!(
                "per_layer_bytes length {} does not match num_layers {}",
                self.per_layer_bytes.len(),
                self.num_layers
            )));
        }
        if self.per_layer_stats.len() != n_layers {
            return Err(ShardError::ManifestValidation(format!(
                "per_layer_stats length {} does not match num_layers {}",
                self.per_layer_stats.len(),
                self.num_layers
            )));
        }

        if self.legal_cut_indices.is_empty() {
            return Err(ShardError::ManifestValidation(
                "legal_cut_indices must not be empty".to_string(),
            ));
        }
        for window in self.legal_cut_indices.windows(2) {
            if window[0] >= window[1] {
                return Err(ShardError::ManifestValidation(
                    "legal_cut_indices must be strictly ascending".to_string(),
                ));
            }
        }
        if self.legal_cut_indices.first() != Some(&0)
            || self.legal_cut_indices.last() != Some(&self.num_layers)
        {
            return Err(ShardError::ManifestValidation(format!(
                "legal_cut_indices must start at 0 and end at num_layers ({})",
                self.num_layers
            )));
        }
        let legal_cuts: HashSet<u32> = self.legal_cut_indices.iter().copied().collect();

        if self.shards.is_empty() || self.shards.len() > MAX_SHARDS {
            return Err(ShardError::ManifestValidation(format!(
                "manifest shard count {} must be in 1..={MAX_SHARDS}",
                self.shards.len()
            )));
        }

        let mut seen_ids = HashSet::new();
        let mut seen_paths = HashSet::new();
        let mut seen_tensors = HashSet::new();
        let mut layer_ranges = Vec::new();

        let mut computed_per_layer_bytes = vec![0u64; n_layers];
        let mut computed_attn_bytes = vec![0u64; n_layers];
        let mut computed_dense_bytes = vec![0u64; n_layers];
        let mut computed_moe_routed_bytes = vec![0u64; n_layers];
        let mut computed_moe_shared_bytes = vec![0u64; n_layers];
        let mut computed_moe_router_bytes = vec![0u64; n_layers];
        let mut computed_expert_ids: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n_layers];
        let mut computed_layer_tensor_counts = vec![0usize; n_layers];

        let mut computed_embed = Vec::new();
        let mut computed_norm = Vec::new();
        let mut computed_lm_head = Vec::new();
        let mut total_model_bytes: u64 = 0;

        for shard in &self.shards {
            shard.validate_entry(self.num_layers, self.chunk_size)?;
            total_model_bytes = total_model_bytes
                .checked_add(shard.total_bytes)
                .ok_or(ShardError::ArithmeticOverflow("total_model_bytes"))?;

            if !seen_ids.insert(shard.shard_id.clone()) {
                return Err(ShardError::ManifestValidation(format!(
                    "duplicate shard_id '{}'",
                    shard.shard_id
                )));
            }
            if !seen_paths.insert(shard.relative_path.clone()) {
                return Err(ShardError::DuplicateShardPath(shard.relative_path.clone()));
            }
            if !seen_paths.insert(shard.chunks_index_path.clone()) {
                return Err(ShardError::DuplicateShardPath(
                    shard.chunks_index_path.clone(),
                ));
            }

            for t in &shard.expected_tensors {
                if !seen_tensors.insert(t.name.clone()) {
                    return Err(ShardError::DuplicateTensor(t.name.clone()));
                }

                match classify_tensor(&t.name, self.num_layers)? {
                    TensorPlacement::Shared(SharedBoundaryKind::Embed) => {
                        computed_embed.push(t.clone());
                    }
                    TensorPlacement::Shared(SharedBoundaryKind::Norm) => {
                        computed_norm.push(t.clone());
                    }
                    TensorPlacement::Shared(SharedBoundaryKind::LmHead) => {
                        computed_lm_head.push(t.clone());
                    }
                    TensorPlacement::Layer { layer_idx, role } => {
                        let idx = layer_idx as usize;
                        computed_layer_tensor_counts[idx] += 1;
                        computed_per_layer_bytes[idx] = computed_per_layer_bytes[idx]
                            .checked_add(t.byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("per_layer_bytes"))?;
                        match role {
                            LayerTensorRole::Attention => {
                                computed_attn_bytes[idx] = computed_attn_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("attention_bytes"))?;
                            }
                            LayerTensorRole::Dense => {
                                computed_dense_bytes[idx] = computed_dense_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("dense_bytes"))?;
                            }
                            LayerTensorRole::MoeRouter => {
                                computed_moe_router_bytes[idx] = computed_moe_router_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_router_bytes"))?;
                            }
                            LayerTensorRole::SharedExpert => {
                                computed_moe_shared_bytes[idx] = computed_moe_shared_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_shared_bytes"))?;
                            }
                            LayerTensorRole::RoutedExpert(eid) => {
                                computed_moe_routed_bytes[idx] = computed_moe_routed_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_routed_bytes"))?;
                                computed_expert_ids[idx].insert(eid);
                            }
                        }
                    }
                }
            }

            if shard.kind == ShardKind::LayerRange {
                let range = shard.layer_range.ok_or_else(|| {
                    ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' is missing layer_range",
                        shard.shard_id
                    ))
                })?;
                if !legal_cuts.contains(&range.start) || !legal_cuts.contains(&range.end) {
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' [{}, {}) boundaries are not in legal_cut_indices",
                        shard.shard_id, range.start, range.end
                    )));
                }
                layer_ranges.push(range);
            }
        }

        layer_ranges.sort();
        validate_layer_ranges(&layer_ranges, self.num_layers)?;

        // Reconcile per-layer byte totals and detailed per-layer stats.
        let mut observed_moe = false;
        for idx in 0..n_layers {
            if computed_layer_tensor_counts[idx] == 0 {
                return Err(ShardError::ManifestValidation(format!(
                    "layer {idx} has zero tensors across manifest shards"
                )));
            }
            if self.per_layer_bytes[idx] != computed_per_layer_bytes[idx] {
                return Err(ShardError::ManifestValidation(format!(
                    "per_layer_bytes[{idx}] ({}) does not match expected tensors total ({})",
                    self.per_layer_bytes[idx], computed_per_layer_bytes[idx]
                )));
            }

            let num_experts = u32::try_from(computed_expert_ids[idx].len())
                .map_err(|_| ShardError::ArithmeticOverflow("num_routed_experts_present"))?;
            let layer_is_moe = num_experts > 0
                || computed_moe_routed_bytes[idx] > 0
                || computed_moe_router_bytes[idx] > 0;
            if layer_is_moe {
                observed_moe = true;
            }
            let expected_stat = LayerByteBreakdown {
                layer_index: idx as u32,
                total_bytes: computed_per_layer_bytes[idx],
                attention_bytes: computed_attn_bytes[idx],
                dense_bytes: computed_dense_bytes[idx],
                moe_routed_bytes: computed_moe_routed_bytes[idx],
                moe_shared_bytes: computed_moe_shared_bytes[idx],
                moe_router_bytes: computed_moe_router_bytes[idx],
                is_moe: layer_is_moe,
                num_routed_experts_present: num_experts,
            };
            if self.per_layer_stats[idx] != expected_stat {
                return Err(ShardError::ManifestValidation(format!(
                    "per_layer_stats[{idx}] does not match expected tensors breakdown"
                )));
            }
        }

        if observed_moe && !self.is_moe {
            return Err(ShardError::ManifestValidation(
                "manifest declares is_moe=false despite MoE layer tensors".to_string(),
            ));
        }

        // Reconcile shared boundary tensor summaries.
        computed_embed.sort_by(|a, b| a.name.cmp(&b.name));
        computed_norm.sort_by(|a, b| a.name.cmp(&b.name));
        computed_lm_head.sort_by(|a, b| a.name.cmp(&b.name));
        if self.shared_tensors.embed != computed_embed {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.embed does not match embed shard expected_tensors".to_string(),
            ));
        }
        if self.shared_tensors.norm != computed_norm {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.norm does not match norm shard expected_tensors".to_string(),
            ));
        }
        if self.shared_tensors.lm_head != computed_lm_head {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.lm_head does not match lm_head shard expected_tensors".to_string(),
            ));
        }

        Ok(())
    }

    /// Derive fixed-width binary `ModelManifestV1` (`176 B`) and `ShardManifestV1` (`160 B`) records.
    pub fn to_binary_v1(&self) -> Result<(ModelManifestV1, Vec<ShardManifestV1>)> {
        self.validate()?;

        let model_id_hash = *blake3::hash(self.model_id.as_bytes()).as_bytes();
        let config_digest = decode_hex_32(&self.config_digest, "config_digest")?;
        let dtype_id = TensorDtype::from_str(&self.dtype)?.to_code();

        let mut flags = 0u16;
        if self.is_moe {
            flags |= MODEL_FLAG_IS_MOE;
        }
        if self.has_mla {
            flags |= MODEL_FLAG_HAS_MLA;
        }
        if self.tied_embeddings {
            flags |= MODEL_FLAG_TIED_EMBEDDINGS;
        }

        let mut total_model_bytes: u64 = 0;
        let mut shard_roots = Vec::with_capacity(self.shards.len());
        let mut shard_binaries = Vec::with_capacity(self.shards.len());

        for shard in &self.shards {
            total_model_bytes = total_model_bytes
                .checked_add(shard.total_bytes)
                .ok_or(ShardError::ArithmeticOverflow("total_model_bytes"))?;
            let chunk_root = shard.chunk_root_bytes()?;
            shard_roots.push(chunk_root);

            let (layer_start, layer_end) = match shard.layer_range {
                Some(r) => (
                    u16::try_from(r.start).map_err(|_| {
                        ShardError::BinaryCodec("layer_start exceeds u16 range".to_string())
                    })?,
                    u16::try_from(r.end).map_err(|_| {
                        ShardError::BinaryCodec("layer_end exceeds u16 range".to_string())
                    })?,
                ),
                None => (NONE_U16, NONE_U16),
            };

            let bin = ShardManifestV1 {
                version: MANIFEST_BINARY_VERSION_V1,
                kind: shard.kind,
                layer_start,
                layer_end,
                expert_id: NONE_U16,
                flags: 0,
                chunk_size: self.chunk_size,
                n_chunks: shard.n_chunks,
                total_bytes: shard.total_bytes,
                model_id_hash,
                shard_id_hash: *blake3::hash(shard.shard_id.as_bytes()).as_bytes(),
                chunk_root,
                tensor_list_digest: shard.tensor_list_digest(),
            };
            bin.validate()?;
            shard_binaries.push(bin);
        }

        let shards_root = compute_merkle_root(&shard_roots)?;
        let shard_count = u32::try_from(self.shards.len())
            .map_err(|_| ShardError::ArithmeticOverflow("shard_count"))?;
        let kv_bytes_u32 = u32::try_from(self.kv_bytes_per_token_per_layer)
            .map_err(|_| ShardError::ArithmeticOverflow("kv_bytes_per_token_per_layer u32"))?;

        let model_bin = ModelManifestV1 {
            version: MANIFEST_BINARY_VERSION_V1,
            arch_id: self.arch_id,
            dtype_id,
            flags,
            num_layers: self.num_layers,
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            num_routed_experts: self.num_routed_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            first_k_dense_replace: self.first_k_dense_replace,
            chunk_size: self.chunk_size,
            shard_count,
            kv_bytes_per_token_per_layer: kv_bytes_u32,
            total_model_bytes,
            model_id_hash,
            config_digest,
            shards_root,
        };
        model_bin.validate()?;

        Ok((model_bin, shard_binaries))
    }
}

pub(crate) fn decode_hex_32(s: &str, field: &str) -> Result<[u8; 32]> {
    if s.len() != 64 {
        return Err(ShardError::ManifestValidation(format!(
            "{field} must be 64 hex chars (32 bytes), got {} chars",
            s.len()
        )));
    }
    let bytes = hex::decode(s)
        .map_err(|e| ShardError::ManifestValidation(format!("{field} is not valid hex: {e}")))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

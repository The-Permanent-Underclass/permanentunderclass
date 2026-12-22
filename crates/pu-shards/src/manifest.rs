use std::collections::{BTreeMap, HashSet};
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::binary_manifest::{
    ModelManifestV1, ShardKind, ShardManifestV1, MANIFEST_BINARY_VERSION_V1, MODEL_FLAG_HAS_MLA,
    MODEL_FLAG_IS_MOE, MODEL_FLAG_TIED_EMBEDDINGS, NONE_U16,
};
use crate::classify::{validate_layer_ranges, LayerRange};
use crate::error::{Result, ShardError};
use crate::merkle::{compute_merkle_root, validate_chunk_size};
use crate::path_safety::validate_safe_rel_path;
use crate::safetensors_io::TensorDtype;

/// Current JSON manifest schema version.
pub const MANIFEST_JSON_VERSION: u32 = 1;

/// Expected tensor entry recorded in `manifest.json` for exact stage verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTensor {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

impl ExpectedTensor {
    /// Validate that `byte_len` matches `dtype * prod(shape)` with overflow protection.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(ShardError::ManifestValidation(
                "expected tensor name must not be empty".to_string(),
            ));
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
    pub embed: Vec<ExpectedTensor>,
    pub norm: Vec<ExpectedTensor>,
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
    pub tied_embeddings: bool,
    pub chunk_size: u32,
    pub config_digest: String,
    pub per_layer_bytes: Vec<u64>,
    pub per_layer_stats: Vec<LayerByteBreakdown>,
    pub legal_cut_indices: Vec<u32>,
    pub kv_bytes_per_token_per_layer: u64,
    pub shared_tensors: SharedTensorsSummary,
    pub shards: Vec<ShardEntry>,
    #[serde(default)]
    pub source_metadata: BTreeMap<String, String>,
}

impl ModelManifest {
    /// Strictly validate every schema invariant, path rule, range coverage, and tensor list (`S2`).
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
        if self.num_layers == 0 {
            return Err(ShardError::ManifestValidation(
                "num_layers must be > 0".to_string(),
            ));
        }
        validate_chunk_size(self.chunk_size)?;
        decode_hex_32(&self.config_digest, "config_digest")?;

        if self.per_layer_bytes.len() != self.num_layers as usize {
            return Err(ShardError::ManifestValidation(format!(
                "per_layer_bytes length {} does not match num_layers {}",
                self.per_layer_bytes.len(),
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
        if let Some(&last) = self.legal_cut_indices.last() {
            if last > self.num_layers {
                return Err(ShardError::ManifestValidation(format!(
                    "legal_cut_indices entry {last} exceeds num_layers {}",
                    self.num_layers
                )));
            }
        }

        if self.shards.is_empty() {
            return Err(ShardError::ManifestValidation(
                "manifest must contain at least one shard".to_string(),
            ));
        }

        let mut seen_ids = HashSet::new();
        let mut seen_paths = HashSet::new();
        let mut seen_tensors = HashSet::new();
        let mut layer_ranges = Vec::new();

        for shard in &self.shards {
            if shard.shard_id.trim().is_empty() {
                return Err(ShardError::ManifestValidation(
                    "shard_id must not be empty".to_string(),
                ));
            }
            if !seen_ids.insert(shard.shard_id.clone()) {
                return Err(ShardError::ManifestValidation(format!(
                    "duplicate shard_id '{}'",
                    shard.shard_id
                )));
            }

            // Path safety & uniqueness (`S2`).
            validate_safe_rel_path(&shard.relative_path)?;
            validate_safe_rel_path(&shard.chunks_index_path)?;
            if !seen_paths.insert(shard.relative_path.clone()) {
                return Err(ShardError::DuplicateShardPath(shard.relative_path.clone()));
            }
            if !seen_paths.insert(shard.chunks_index_path.clone()) {
                return Err(ShardError::DuplicateShardPath(
                    shard.chunks_index_path.clone(),
                ));
            }

            if shard.total_bytes == 0 {
                return Err(ShardError::ManifestValidation(format!(
                    "shard '{}' has total_bytes == 0",
                    shard.shard_id
                )));
            }
            let expected_chunks = shard.total_bytes.div_ceil(u64::from(self.chunk_size));
            if u64::from(shard.n_chunks) != expected_chunks {
                return Err(ShardError::ManifestValidation(format!(
                    "shard '{}' n_chunks ({}) != ceil({}/{}) ({expected_chunks})",
                    shard.shard_id, shard.n_chunks, shard.total_bytes, self.chunk_size
                )));
            }

            shard.chunk_root_bytes()?;

            if shard.expected_tensors.is_empty() {
                return Err(ShardError::ManifestValidation(format!(
                    "shard '{}' must declare at least one expected tensor",
                    shard.shard_id
                )));
            }

            let mut prev_name: Option<&str> = None;
            for t in &shard.expected_tensors {
                t.validate()?;
                if let Some(prev) = prev_name {
                    if t.name.as_str() <= prev {
                        return Err(ShardError::ManifestValidation(format!(
                            "expected_tensors in shard '{}' must be strictly sorted by name",
                            shard.shard_id
                        )));
                    }
                }
                prev_name = Some(t.name.as_str());
                if !seen_tensors.insert(t.name.clone()) {
                    return Err(ShardError::DuplicateTensor(t.name.clone()));
                }
            }

            if shard.kind == ShardKind::LayerRange {
                let range = shard.layer_range.ok_or_else(|| {
                    ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' is missing layer_range",
                        shard.shard_id
                    ))
                })?;
                layer_ranges.push(range);
            }
        }

        layer_ranges.sort();
        validate_layer_ranges(&layer_ranges, self.num_layers)?;

        Ok(())
    }

    /// Derive fixed-width binary `ModelManifestV1` (`176 B`) and `ShardManifestV1` (`160 B`) records.
    pub fn to_binary_v1(&self) -> Result<(ModelManifestV1, Vec<ShardManifestV1>)> {
        self.validate()?;

        let model_id_hash = *blake3::hash(self.model_id.as_bytes()).as_bytes();
        let config_digest = decode_hex_32(&self.config_digest, "config_digest")?;
        let dtype_id = TensorDtype::from_str(&self.dtype)
            .ok()
            .or_else(|| TensorDtype::from_torch_dtype(&self.dtype))
            .map_or(0, TensorDtype::to_code);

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
    let bytes = hex::decode(s).map_err(|e| {
        ShardError::ManifestValidation(format!("{field} is not valid hex: {e}"))
    })?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

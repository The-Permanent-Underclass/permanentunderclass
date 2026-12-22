use std::fmt;
use std::io::Cursor;

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::binary_manifest::MAX_MODEL_LAYERS;
use crate::error::{Result, ShardError};
use crate::json_bounds::{BoundedJsonReader, JsonPolicy};
use crate::safetensors_io::{deserialize_bounded_string, TensorDtype};

/// Maximum permitted entries in `config.json` `architectures` array (`INV-7`, `S2`).
pub const MAX_CONFIG_ARCHITECTURES: usize = 64;

/// Maximum permitted byte length of a retained string field in `config.json` (`INV-7`, `S2`).
pub const MAX_CONFIG_STRING_BYTES: usize = 4_096;

/// Maximum cumulative string bytes across all `config.json` `architectures` entries (`INV-7`, `S2`).
pub const MAX_CONFIG_ARCHITECTURES_BYTES: usize = 16_384;

struct BoundedConfigString(String);

impl<'de> Deserialize<'de> for BoundedConfigString {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_string::<D, MAX_CONFIG_STRING_BYTES>(deserializer).map(Self)
    }
}

fn deserialize_bounded_opt_string<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<BoundedConfigString>::deserialize(deserializer).map(|opt| opt.map(|s| s.0))
}

struct BoundedArchitecturesVec(Vec<String>);

impl<'de> Deserialize<'de> for BoundedArchitecturesVec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct ArchitecturesVisitor;

        impl<'de> Visitor<'de> for ArchitecturesVisitor {
            type Value = BoundedArchitecturesVec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a JSON array of at most {MAX_CONFIG_ARCHITECTURES} architecture strings"
                )
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out: Vec<String> = Vec::new();
                let mut total_bytes: usize = 0;

                while let Some(item) = seq.next_element::<BoundedConfigString>()? {
                    if out.len() >= MAX_CONFIG_ARCHITECTURES {
                        return Err(de::Error::custom(format!(
                            "config.json architectures array length exceeds maximum allowed {MAX_CONFIG_ARCHITECTURES}"
                        )));
                    }
                    let s = item.0;
                    total_bytes = total_bytes.saturating_add(s.len());
                    if total_bytes > MAX_CONFIG_ARCHITECTURES_BYTES {
                        return Err(de::Error::custom(format!(
                            "config.json architectures string storage ({total_bytes} bytes) exceeds maximum allowed {MAX_CONFIG_ARCHITECTURES_BYTES} bytes"
                        )));
                    }
                    if out.len() == out.capacity() {
                        let old_cap = out.capacity();
                        let new_cap = if old_cap == 0 {
                            4.min(MAX_CONFIG_ARCHITECTURES)
                        } else {
                            old_cap.saturating_mul(2).min(MAX_CONFIG_ARCHITECTURES)
                        };
                        let add_elems = new_cap - old_cap;
                        out.try_reserve_exact(add_elems).map_err(|_| {
                            de::Error::custom(format!(
                                "memory allocation of {} bytes failed for config.json architectures",
                                new_cap.saturating_mul(std::mem::size_of::<String>())
                            ))
                        })?;
                    }
                    out.push(s);
                }

                Ok(BoundedArchitecturesVec(out))
            }
        }

        deserializer.deserialize_seq(ArchitecturesVisitor)
    }
}

fn deserialize_bounded_architectures<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<BoundedArchitecturesVec>::deserialize(deserializer).map(|opt| opt.map(|v| v.0))
}

/// Maximum cumulative string bytes across `config.json` `layer_types` entries (`INV-7`, `S2`).
pub const MAX_CONFIG_LAYER_TYPES_BYTES: usize = 2 * 1024 * 1024;

pub(crate) struct BoundedLayerTypesVec(pub(crate) Vec<String>);

impl<'de> Deserialize<'de> for BoundedLayerTypesVec {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LayerTypesVisitor;

        impl<'de> Visitor<'de> for LayerTypesVisitor {
            type Value = BoundedLayerTypesVec;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a JSON array of at most {MAX_MODEL_LAYERS} layer type strings"
                )
            }

            fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let max_len = MAX_MODEL_LAYERS as usize;
                let mut out: Vec<String> = Vec::new();
                let mut total_bytes: usize = 0;

                while let Some(item) = seq.next_element::<BoundedConfigString>()? {
                    if out.len() >= max_len {
                        return Err(de::Error::custom(format!(
                            "config.json layer_types length exceeds maximum allowed {max_len}"
                        )));
                    }
                    let s = item.0;
                    total_bytes = total_bytes.saturating_add(s.len());
                    if total_bytes > MAX_CONFIG_LAYER_TYPES_BYTES {
                        return Err(de::Error::custom(format!(
                            "config.json layer_types string storage ({total_bytes} bytes) exceeds maximum allowed {MAX_CONFIG_LAYER_TYPES_BYTES} bytes"
                        )));
                    }
                    if out.len() == out.capacity() {
                        let old_cap = out.capacity();
                        let new_cap = if old_cap == 0 {
                            16.min(max_len)
                        } else {
                            old_cap.saturating_add((old_cap / 2).max(16)).min(max_len)
                        };
                        out.try_reserve_exact(new_cap - old_cap).map_err(|_| {
                            de::Error::custom(format!(
                                "memory allocation of {} bytes failed for config.json layer_types",
                                new_cap.saturating_mul(std::mem::size_of::<String>())
                            ))
                        })?;
                    }
                    out.push(s);
                }

                Ok(BoundedLayerTypesVec(out))
            }
        }

        deserializer.deserialize_seq(LayerTypesVisitor)
    }
}

fn deserialize_bounded_layer_types<'de, D>(
    deserializer: D,
) -> std::result::Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<BoundedLayerTypesVec>::deserialize(deserializer).map(|opt| opt.map(|v| v.0))
}

/// Parsed Hugging Face `config.json` metadata needed for sharding and capacity planning.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HfModelConfig {
    #[serde(default, deserialize_with = "deserialize_bounded_opt_string")]
    pub model_type: Option<String>,
    #[serde(default, deserialize_with = "deserialize_bounded_architectures")]
    pub architectures: Option<Vec<String>>,
    #[serde(alias = "n_layer")]
    pub num_hidden_layers: u32,
    #[serde(alias = "n_embd")]
    pub hidden_size: u32,
    pub vocab_size: u32,
    #[serde(
        default,
        alias = "dtype",
        deserialize_with = "deserialize_bounded_opt_string"
    )]
    pub torch_dtype: Option<String>,
    #[serde(default, alias = "n_head")]
    pub num_attention_heads: Option<u32>,
    #[serde(default)]
    pub num_key_value_heads: Option<u32>,
    #[serde(default)]
    pub head_dim: Option<u32>,

    // Optional MoE fields across DeepSeek-V2/V3/V4, Kimi K3, GLM-5, Qwen3.5/3.8 MoE, Mixtral
    #[serde(default, alias = "num_experts")]
    pub num_routed_experts: Option<u32>,
    #[serde(default)]
    pub n_routed_experts: Option<u32>,
    #[serde(default)]
    pub num_local_experts: Option<u32>,
    // Bare `top_k` in HF configs can be a generation (sampling) parameter.
    #[serde(default, alias = "moe_top_k", alias = "router_top_k")]
    pub num_experts_per_tok: Option<u32>,
    #[serde(default)]
    pub first_k_dense_replace: Option<u32>,

    // Optional Multi-head Latent Attention (MLA) fields (DeepSeek-V2/V3/V4, Kimi K3)
    #[serde(default)]
    pub kv_lora_rank: Option<u32>,
    #[serde(default)]
    pub qk_rope_head_dim: Option<u32>,

    // Optional 2026+ wide-state boundary fields (mHC hyper-connections / AttnRes)
    #[serde(
        default,
        alias = "hyper_connection_streams",
        alias = "state_width_multiplier"
    )]
    pub mhc_expansion_rate: Option<u32>,
    #[serde(default)]
    pub attn_res_blocks: Option<u32>,

    // Optional 2026+ hybrid recurrent + KV state fields (KDA / CSA2 / GatedDeltaNet / Mamba)
    #[serde(default)]
    pub recurrent_state_bytes_per_layer: Option<u64>,
    #[serde(default)]
    pub csa_window_size: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_bounded_layer_types")]
    pub layer_types: Option<Vec<String>>,

    // Optional 2026+ split storage vs active VRAM fields (Engram lookup tables)
    #[serde(default)]
    pub engram_vocab_size: Option<u64>,
    #[serde(default)]
    pub engram_embed_dim: Option<u32>,

    #[serde(default)]
    pub tie_word_embeddings: Option<bool>,
}

impl HfModelConfig {
    /// Parse `config.json` raw bytes and validate required structural fields.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let mut guard = BoundedJsonReader::new(Cursor::new(bytes), JsonPolicy::HfConfig);
        let parsed = serde_json::from_reader::<_, Self>(&mut guard);
        if let Some(err) = guard.take_error() {
            return Err(err);
        }
        let cfg = parsed.map_err(|e| ShardError::json("config.json", e))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validate structural invariants of `config.json`.
    pub fn validate(&self) -> Result<()> {
        if let Some(mt) = &self.model_type {
            if mt.len() > MAX_CONFIG_STRING_BYTES {
                return Err(ShardError::InvalidConfig(format!(
                    "model_type length ({} bytes) exceeds maximum allowed {MAX_CONFIG_STRING_BYTES} bytes",
                    mt.len()
                )));
            }
        }
        if let Some(td) = &self.torch_dtype {
            if td.len() > MAX_CONFIG_STRING_BYTES {
                return Err(ShardError::InvalidConfig(format!(
                    "torch_dtype length ({} bytes) exceeds maximum allowed {MAX_CONFIG_STRING_BYTES} bytes",
                    td.len()
                )));
            }
        }
        if let Some(archs) = &self.architectures {
            if archs.len() > MAX_CONFIG_ARCHITECTURES {
                return Err(ShardError::InvalidConfig(format!(
                    "architectures array length ({}) exceeds maximum allowed {MAX_CONFIG_ARCHITECTURES}",
                    archs.len()
                )));
            }
            let mut total_bytes = 0usize;
            for arch in archs {
                if arch.len() > MAX_CONFIG_STRING_BYTES {
                    return Err(ShardError::InvalidConfig(format!(
                        "architecture entry length ({} bytes) exceeds maximum allowed {MAX_CONFIG_STRING_BYTES} bytes",
                        arch.len()
                    )));
                }
                total_bytes = total_bytes.saturating_add(arch.len());
                if total_bytes > MAX_CONFIG_ARCHITECTURES_BYTES {
                    return Err(ShardError::InvalidConfig(format!(
                        "architectures total string storage ({total_bytes} bytes) exceeds maximum allowed {MAX_CONFIG_ARCHITECTURES_BYTES} bytes"
                    )));
                }
            }
        }
        if self.num_hidden_layers == 0 || self.num_hidden_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::InvalidConfig(format!(
                "num_hidden_layers ({}) must be in 1..={MAX_MODEL_LAYERS}",
                self.num_hidden_layers
            )));
        }
        if self.hidden_size == 0 {
            return Err(ShardError::InvalidConfig(
                "hidden_size must be > 0".to_string(),
            ));
        }
        if self.vocab_size == 0 {
            return Err(ShardError::InvalidConfig(
                "vocab_size must be > 0".to_string(),
            ));
        }
        if let Some(k) = self.first_k_dense_replace {
            if k > self.num_hidden_layers {
                return Err(ShardError::InvalidConfig(format!(
                    "first_k_dense_replace ({k}) exceeds num_hidden_layers ({})",
                    self.num_hidden_layers
                )));
            }
        }
        if self
            .num_experts_per_tok
            .is_some_and(|k| k == 0 || k > crate::MAX_TOP_K)
        {
            return Err(ShardError::InvalidConfig(format!(
                "num_experts_per_tok must be in 1..={} when specified",
                crate::MAX_TOP_K
            )));
        }
        let mut pools = [
            self.num_routed_experts,
            self.n_routed_experts,
            self.num_local_experts,
        ]
        .into_iter()
        .flatten();
        if let Some(first) = pools.next() {
            if pools.any(|n| n != first) {
                return Err(ShardError::InvalidConfig(
                    "conflicting routed expert counts".into(),
                ));
            }
        }
        if let Some(pool) = self.routed_experts() {
            if let Some(top_k) = self.num_experts_per_tok {
                if top_k > pool {
                    return Err(ShardError::InvalidConfig(format!(
                        "num_experts_per_tok ({top_k}) must be in 1..={pool} when routed experts ({pool}) are declared"
                    )));
                }
            }
            if let Some(k) = self.first_k_dense_replace {
                if k == self.num_hidden_layers {
                    return Err(ShardError::InvalidConfig(format!(
                        "first_k_dense_replace ({k}) equals num_hidden_layers ({}) for an MoE model with {pool} routed experts",
                        self.num_hidden_layers
                    )));
                }
            }
        }
        if self.mhc_expansion_rate == Some(0) {
            return Err(ShardError::InvalidConfig(
                "mhc_expansion_rate must be >= 1 when specified".to_string(),
            ));
        }
        if self.attn_res_blocks == Some(0) {
            return Err(ShardError::InvalidConfig(
                "attn_res_blocks must be >= 1 when specified".to_string(),
            ));
        }
        if self.csa_window_size == Some(0) {
            return Err(ShardError::InvalidConfig(
                "csa_window_size must be >= 1 when specified".to_string(),
            ));
        }
        if let Some(layer_types) = &self.layer_types {
            validate_layer_types(layer_types, self.num_hidden_layers)
                .map_err(ShardError::InvalidConfig)?;
        }
        if !self.has_mla() {
            if self.num_attention_heads == Some(0) {
                return Err(ShardError::InvalidConfig(
                    "num_attention_heads must be > 0 for non-MLA models".to_string(),
                ));
            }
            if self.num_key_value_heads == Some(0) {
                return Err(ShardError::InvalidConfig(
                    "num_key_value_heads must be > 0 for non-MLA models".to_string(),
                ));
            }
            if self.head_dim == Some(0) {
                return Err(ShardError::InvalidConfig(
                    "head_dim must be > 0 for non-MLA models".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Canonical architecture identifier (prefers `architectures[0]`, then `model_type`).
    pub fn architecture_name(&self) -> String {
        if let Some(archs) = &self.architectures {
            if let Some(first) = archs.first() {
                if !first.trim().is_empty() {
                    return first.trim().to_string();
                }
            }
        }
        if let Some(mt) = &self.model_type {
            if !mt.trim().is_empty() {
                return mt.trim().to_string();
            }
        }
        "unknown".to_string()
    }

    /// Numeric architecture ID for binary `ModelManifestV1`.
    pub fn architecture_id(&self) -> u16 {
        let lower = self.architecture_name().to_ascii_lowercase();
        let mt = self
            .model_type
            .as_deref()
            .unwrap_or("")
            .to_ascii_lowercase();
        let combined = format!("{lower} {mt}");
        if combined.contains("deepseek_v4") || combined.contains("deepseekv4") {
            8
        } else if combined.contains("deepseek_v3") || combined.contains("deepseekv3") {
            4
        } else if combined.contains("deepseek") {
            3
        } else if combined.contains("kimi") {
            9
        } else if combined.contains("glm") {
            10
        } else if combined.contains("qwen") {
            2
        } else if combined.contains("llama") {
            1
        } else if combined.contains("mixtral") {
            7
        } else if combined.contains("mistral") {
            5
        } else if combined.contains("gpt_neox") || combined.contains("gptneox") {
            6
        } else {
            0
        }
    }

    /// Effective number of routed experts (if MoE).
    pub fn routed_experts(&self) -> Option<u32> {
        self.num_routed_experts
            .or(self.n_routed_experts)
            .or(self.num_local_experts)
            .filter(|&n| n > 0)
    }

    /// Whether the config describes an MoE architecture.
    pub fn is_moe(&self) -> bool {
        self.routed_experts().is_some()
    }

    /// Whether the config uses Multi-head Latent Attention (MLA).
    pub fn has_mla(&self) -> bool {
        self.kv_lora_rank.is_some_and(|r| r > 0)
    }

    /// Resolved primary `TensorDtype` from `torch_dtype` or fallback.
    pub fn resolved_dtype(&self, fallback: TensorDtype) -> TensorDtype {
        self.torch_dtype
            .as_deref()
            .and_then(TensorDtype::from_torch_dtype)
            .unwrap_or(fallback)
    }

    /// Effective KV head count (for GQA/MHA).
    pub fn effective_kv_heads(&self) -> u32 {
        self.num_key_value_heads
            .or(self.num_attention_heads)
            .filter(|&h| h > 0)
            .unwrap_or(1)
    }

    /// Effective per-head dimension.
    pub fn effective_head_dim(&self) -> u32 {
        if let Some(hd) = self.head_dim.filter(|&d| d > 0) {
            return hd;
        }
        if let Some(heads) = self.num_attention_heads.filter(|&h| h > 0) {
            let hd = self.hidden_size / heads;
            if hd > 0 {
                return hd;
            }
        }
        self.hidden_size
    }

    /// Exact KV-cache bytes per token per transformer layer.
    ///
    /// - MLA (`kv_lora_rank` set): `(kv_lora_rank + qk_rope_head_dim) * dtype_bits / 8`
    /// - Standard MHA/GQA/CSA2: `2 * num_kv_heads * head_dim * dtype_bits / 8`
    pub fn kv_bytes_per_token_per_layer(&self, dtype: TensorDtype) -> Result<u64> {
        let elem_bits = dtype.bit_size();
        let total_bits = if let Some(lora_rank) = self.kv_lora_rank.filter(|&r| r > 0) {
            let rope_dim = self.qk_rope_head_dim.unwrap_or(0);
            let total_dim = u64::from(lora_rank)
                .checked_add(u64::from(rope_dim))
                .ok_or(ShardError::ArithmeticOverflow("MLA kv dim"))?;
            total_dim
                .checked_mul(elem_bits)
                .ok_or(ShardError::ArithmeticOverflow("MLA kv bits"))?
        } else {
            let kv_heads = u64::from(self.effective_kv_heads());
            let head_dim = u64::from(self.effective_head_dim());
            2u64.checked_mul(kv_heads)
                .and_then(|v| v.checked_mul(head_dim))
                .and_then(|v| v.checked_mul(elem_bits))
                .ok_or(ShardError::ArithmeticOverflow("GQA kv bits"))?
        };
        if !total_bits.is_multiple_of(8) {
            return Err(ShardError::InvalidConfig(format!(
                "KV cache per-token bit width ({total_bits}) for dtype {dtype} is not byte-aligned"
            )));
        }
        Ok(total_bits / 8)
    }

    /// Effective wide-state boundary multiplier (`>= 1`; `mhc_expansion_rate` when configured).
    pub fn state_width_multiplier(&self) -> u32 {
        self.mhc_expansion_rate.unwrap_or(1)
    }

    /// Whether the config declares hybrid recurrent + KV attention layers (KDA/GatedDeltaNet/SSM).
    pub fn has_hybrid_recurrent(&self) -> bool {
        self.recurrent_state_bytes_per_layer.is_some_and(|b| b > 0)
            || self.layer_types.as_ref().is_some_and(|types| {
                types.iter().any(|t| {
                    matches!(
                        LayerState::parse(t),
                        Some(LayerState::Recurrent | LayerState::Hybrid)
                    )
                })
            })
    }
}

pub(crate) fn validate_layer_types(
    types: &[String],
    layers: u32,
) -> std::result::Result<(), String> {
    if types.len() != layers as usize {
        return Err(format!(
            "layer_types length ({}) must match layer count ({layers})",
            types.len()
        ));
    }
    let mut total = 0usize;
    for (i, name) in types.iter().enumerate() {
        if name.trim().is_empty()
            || name.len() > MAX_CONFIG_STRING_BYTES
            || name.chars().any(char::is_control)
        {
            return Err(format!("invalid layer_types[{i}]"));
        }
        total = total.saturating_add(name.len());
        if total > MAX_CONFIG_LAYER_TYPES_BYTES {
            return Err("layer_types exceeds cumulative string budget".into());
        }
    }
    Ok(())
}

/// Interpret only explicit layer kinds. Unknown names survive sharding, but do
/// not authorize dropping a cache or recurrent reservation during sizing.
#[derive(Clone, Copy)]
pub(crate) enum LayerState {
    Kv,
    WindowedKv,
    Recurrent,
    Hybrid,
}

impl LayerState {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "full_attention" | "attention" | "mla" | "mla_attention" | "gqa" | "mha" => Self::Kv,
            "csa" | "csa2" | "csa_attention" | "csa2_attention" | "sliding_attention" => {
                Self::WindowedKv
            }
            "kda" | "kda_attention" | "kda_recurrent" | "linear_attention" | "gated_delta_net"
            | "gated_deltanet" | "delta_net" | "recurrent" | "ssm" | "mamba" => Self::Recurrent,
            "hybrid" | "hybrid_attention" => Self::Hybrid,
            _ => return None,
        })
    }
}

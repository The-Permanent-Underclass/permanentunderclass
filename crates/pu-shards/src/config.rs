use std::fmt;
use std::io::Cursor;

use serde::de::{self, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::binary_manifest::MAX_MODEL_LAYERS;
use crate::error::{Result, ShardError};
use crate::json_bounds::{BoundedJsonReader, JsonObject, JsonPolicy};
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

impl BoundedLayerTypesVec {
    pub(crate) fn next_capacity(old: usize) -> usize {
        old.saturating_add((old / 2).max(16))
            .min(MAX_MODEL_LAYERS as usize)
    }
}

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
                        let new_cap = BoundedLayerTypesVec::next_capacity(old_cap);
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

// Decode flat and composite HF configs in one bounded pass. Only the outer
// object may contain a text_config object; the inner type has no recursion.
// Do not use serde(flatten) or untagged enums: both buffer unknown fields.
type ConfigDocument = ConfigFields<JsonObject<ConfigFields<()>>>;

// HF distinguishes an omitted KV count (architecture default) from an
// explicit null (use the query count, even on a GQA-by-default decoder).
fn deserialize_kv_heads<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Option<Option<u32>>, D::Error> {
    Option::<u32>::deserialize(deserializer).map(Some)
}

#[derive(Default, Deserialize)]
struct ConfigFields<Text> {
    text_config: Option<Text>,
    #[serde(default, deserialize_with = "deserialize_bounded_opt_string")]
    model_type: Option<String>,
    #[serde(default, deserialize_with = "deserialize_bounded_architectures")]
    architectures: Option<Vec<String>>,
    #[serde(alias = "n_layer")]
    num_hidden_layers: Option<u32>,
    #[serde(alias = "n_embd")]
    hidden_size: Option<u32>,
    vocab_size: Option<u32>,
    #[serde(
        default,
        alias = "dtype",
        deserialize_with = "deserialize_bounded_opt_string"
    )]
    torch_dtype: Option<String>,
    #[serde(alias = "n_head")]
    num_attention_heads: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_kv_heads")]
    num_key_value_heads: Option<Option<u32>>,
    head_dim: Option<u32>,
    #[serde(alias = "num_experts")]
    num_routed_experts: Option<u32>,
    n_routed_experts: Option<u32>,
    num_local_experts: Option<u32>,
    // Bare `top_k` in HF configs can be a generation (sampling) parameter.
    #[serde(alias = "moe_top_k", alias = "router_top_k")]
    num_experts_per_tok: Option<u32>,
    first_k_dense_replace: Option<u32>,
    kv_lora_rank: Option<u32>,
    qk_rope_head_dim: Option<u32>,
    #[serde(alias = "hyper_connection_streams", alias = "state_width_multiplier")]
    mhc_expansion_rate: Option<u32>,
    attn_res_blocks: Option<u32>,
    recurrent_state_bytes_per_layer: Option<u64>,
    csa_window_size: Option<u32>,
    #[serde(default, deserialize_with = "deserialize_bounded_layer_types")]
    layer_types: Option<Vec<String>>,
    engram_vocab_size: Option<u64>,
    engram_embed_dim: Option<u32>,
    tie_word_embeddings: Option<bool>,
}

/// Resolved Hugging Face decoder metadata needed for sharding and capacity planning.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(try_from = "ConfigDocument")]
pub struct HfModelConfig {
    pub model_type: Option<String>,
    pub architectures: Option<Vec<String>>,
    pub num_hidden_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub torch_dtype: Option<String>,
    pub num_attention_heads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_key_value_heads: Option<u32>,
    pub head_dim: Option<u32>,
    pub num_routed_experts: Option<u32>,
    pub n_routed_experts: Option<u32>,
    pub num_local_experts: Option<u32>,
    pub num_experts_per_tok: Option<u32>,
    pub first_k_dense_replace: Option<u32>,
    pub kv_lora_rank: Option<u32>,
    pub qk_rope_head_dim: Option<u32>,
    pub mhc_expansion_rate: Option<u32>,
    pub attn_res_blocks: Option<u32>,
    pub recurrent_state_bytes_per_layer: Option<u64>,
    pub csa_window_size: Option<u32>,
    pub layer_types: Option<Vec<String>>,
    pub engram_vocab_size: Option<u64>,
    pub engram_embed_dim: Option<u32>,
    pub tie_word_embeddings: Option<bool>,
}

impl TryFrom<ConfigDocument> for HfModelConfig {
    type Error = &'static str;

    fn try_from(root: ConfigDocument) -> std::result::Result<Self, Self::Error> {
        let text = root.text_config.map(|JsonObject(t)| t).unwrap_or_default();
        // A wrapper can carry defaults but may not contradict the decoder.
        // Check both locations even when one would otherwise take precedence.
        macro_rules! resolve {
            ($field:ident) => {
                match (root.$field, text.$field) {
                    (Some(a), Some(b)) if a != b => {
                        return Err(concat!("conflicting text_config.", stringify!($field)))
                    }
                    (outer, inner) => inner.or(outer),
                }
            };
        }
        let torch_dtype = match (&root.torch_dtype, &text.torch_dtype) {
            (Some(a), Some(b)) if a != b => {
                let dtype = TensorDtype::from_torch_dtype(a);
                if dtype.is_none() || dtype != TensorDtype::from_torch_dtype(b) {
                    return Err("conflicting text_config.torch_dtype");
                }
                text.torch_dtype
            }
            _ => text.torch_dtype.or(root.torch_dtype),
        };
        // Use the decoder's identity for defaults, but preserve the outer
        // checkpoint identity in the manifest.
        let defaults = if text.model_type.is_some() || text.architectures.is_some() {
            attention_defaults(text.model_type.as_deref(), text.architectures.as_deref())
        } else {
            attention_defaults(root.model_type.as_deref(), root.architectures.as_deref())
        };
        let kv_heads = resolve!(num_key_value_heads);
        let mut cfg = Self {
            // Wrapper and decoder identities are distinct by design.
            model_type: root.model_type.or(text.model_type),
            architectures: root.architectures.or(text.architectures),
            num_hidden_layers: resolve!(num_hidden_layers).ok_or("missing num_hidden_layers")?,
            hidden_size: resolve!(hidden_size).ok_or("missing hidden_size")?,
            vocab_size: resolve!(vocab_size).ok_or("missing vocab_size")?,
            torch_dtype,
            num_attention_heads: resolve!(num_attention_heads),
            num_key_value_heads: kv_heads.flatten(),
            head_dim: resolve!(head_dim),
            num_routed_experts: resolve!(num_routed_experts),
            n_routed_experts: resolve!(n_routed_experts),
            num_local_experts: resolve!(num_local_experts),
            num_experts_per_tok: resolve!(num_experts_per_tok),
            first_k_dense_replace: resolve!(first_k_dense_replace),
            kv_lora_rank: resolve!(kv_lora_rank),
            qk_rope_head_dim: resolve!(qk_rope_head_dim),
            mhc_expansion_rate: resolve!(mhc_expansion_rate),
            attn_res_blocks: resolve!(attn_res_blocks),
            recurrent_state_bytes_per_layer: resolve!(recurrent_state_bytes_per_layer),
            csa_window_size: resolve!(csa_window_size),
            layer_types: resolve!(layer_types),
            engram_vocab_size: resolve!(engram_vocab_size),
            engram_embed_dim: resolve!(engram_embed_dim),
            tie_word_embeddings: resolve!(tie_word_embeddings),
        };
        if let Some((queries, kv, dim)) = defaults.filter(|_| !cfg.has_mla()) {
            let omitted = cfg.num_attention_heads.is_none() && cfg.head_dim.is_none();
            cfg.head_dim = cfg.head_dim.or(dim);
            // A derived dimension needs an exact divisor. Leave ambiguous
            // layouts unresolved for KvLayout rather than rounding down.
            if !omitted || cfg.head_dim.is_some() || cfg.hidden_size.is_multiple_of(queries) {
                cfg.num_attention_heads.get_or_insert(queries);
                cfg.num_key_value_heads = match kv_heads {
                    Some(Some(n)) => Some(n),
                    Some(None) => cfg.num_attention_heads,
                    None if omitted && kv.is_none() => cfg.num_attention_heads,
                    None => kv,
                };
            }
        }
        Ok(cfg)
    }
}

/// HF defaults for query heads, fixed KV heads (otherwise MHA), and fixed
/// head dimension (otherwise derived). Match both identifiers when present:
/// Qwen3Moe, for example, does not inherit Qwen3's fixed head dimension.
fn attention_defaults(
    model_type: Option<&str>,
    architectures: Option<&[String]>,
) -> Option<(u32, Option<u32>, Option<u32>)> {
    let arch = architectures.and_then(|names| names.first());
    if model_type.is_none() && arch.is_none() {
        return None;
    }
    [
        ("llama", "Llama", 32, None, None),
        ("qwen2", "Qwen2", 32, Some(32), None),
        ("qwen3", "Qwen3", 32, Some(32), Some(128)),
        ("qwen2_moe", "Qwen2Moe", 16, Some(16), None),
        ("qwen3_moe", "Qwen3Moe", 32, Some(4), None),
        ("mistral", "Mistral", 32, Some(8), None),
        ("mixtral", "Mixtral", 32, Some(8), None),
        ("gpt_neox", "GPTNeoX", 64, None, None),
    ]
    .into_iter()
    .find(|&(kind, stem, ..)| {
        model_type.is_none_or(|mt| mt == kind)
            && arch
                .is_none_or(|name| matches!(name.strip_prefix(stem), Some("ForCausalLM" | "Model")))
    })
    .map(|(_, _, queries, kv, dim)| (queries, kv, dim))
}

/// V1 has one cache width. Reconcile it against every standard projection,
/// including projections in different layers or supplemental shards.
pub(crate) struct KvLayout {
    hidden_size: u32,
    rank: Option<u32>,
    rope_dim: Option<u32>,
    gqa_width: Option<u64>,
    neox_mha: bool,
}

impl KvLayout {
    pub(crate) fn new(hidden_size: u32, rank: Option<u32>, rope_dim: Option<u32>) -> Self {
        let rank = rank.filter(|&r| r > 0);
        Self {
            hidden_size,
            rank,
            rope_dim: rank.and(rope_dim),
            gqa_width: None,
            neox_mha: false,
        }
    }

    fn record_kv_width(&mut self, width: u64) -> std::result::Result<(), &'static str> {
        if self.gqa_width.is_some_and(|previous| previous != width) {
            return Err("inconsistent K/V projection output widths");
        }
        self.gqa_width = Some(width);
        Ok(())
    }

    pub(crate) fn check_gqa_width(
        &self,
        heads: u32,
        dim: u32,
    ) -> std::result::Result<(), &'static str> {
        if self
            .gqa_width
            .is_some_and(|width| width != u64::from(heads) * u64::from(dim))
        {
            return Err("K/V projection output width contradicts num_kv_heads * head_dim");
        }
        Ok(())
    }

    /// A width alone cannot distinguish one wide head from several narrow
    /// ones. Use a supported HF default or an exact quotient with a known divisor.
    pub(crate) fn resolve_config(self, cfg: &mut HfModelConfig) -> Result<()> {
        cfg.qk_rope_head_dim = self.rope_dim;
        let Some(width) = self.gqa_width else {
            return Ok(());
        };
        let infer = |divisor: u32| {
            width
                .checked_div(u64::from(divisor))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0 && u64::from(n) * u64::from(divisor) == width)
                .ok_or_else(|| {
                    ShardError::InvalidConfig("invalid K/V projection width for head layout".into())
                })
        };
        let dim = match (
            cfg.head_dim,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        ) {
            (Some(dim), _, _) => dim,
            (None, Some(heads), _) if self.hidden_size.is_multiple_of(heads) => {
                self.hidden_size / heads
            }
            (None, None, Some(heads)) => infer(heads)?,
            _ => {
                return Err(ShardError::InvalidConfig(
                    "ambiguous head_dim for K/V projection".into(),
                ))
            }
        };
        let heads = match cfg.num_key_value_heads {
            Some(heads) => heads,
            None => infer(dim)?,
        };
        self.check_gqa_width(heads, dim)
            .map_err(|msg| ShardError::InvalidConfig(msg.into()))?;
        if let Some(queries) = cfg.num_attention_heads {
            if self.neox_mha && queries != heads {
                return Err(ShardError::InvalidConfig(
                    "GPT-NeoX QKV requires equal query and KV head counts".into(),
                ));
            }
            if !queries.is_multiple_of(heads) {
                return Err(ShardError::InvalidConfig(
                    "GQA query heads must divide into equal KV groups".into(),
                ));
            }
        }
        cfg.num_key_value_heads = Some(heads);
        cfg.head_dim = Some(dim);
        Ok(())
    }

    pub(crate) fn observe(
        &mut self,
        name: &str,
        dtype: TensorDtype,
        shape: &[u64],
    ) -> std::result::Result<(), &'static str> {
        // Native E4M3/E5M2 preserve projection axes, including the standard
        // fused NeoX and MLA weights. Packed blocks and scales do not.
        if !dtype.is_unpacked_float() {
            return Ok(());
        }
        let separate_kv = name
            .strip_suffix(".k_proj.weight")
            .or_else(|| name.strip_suffix(".v_proj.weight"))
            .is_some_and(|module| {
                module.ends_with(".self_attn")
                    || module.ends_with(".attn")
                    || module.ends_with(".attention")
            });
        if separate_kv {
            // V1 cannot encode both GQA and MLA widths.
            if self.rank.is_some() {
                return Err("separate K/V projections contradict the V1 MLA cache layout");
            }
            let [rows, cols] = shape else {
                return Err("K/V projection must be a matrix");
            };
            if *cols != u64::from(self.hidden_size) || *rows == 0 {
                return Err("invalid K/V projection shape for hidden_size");
            }
            return self.record_kv_width(*rows);
        }
        // The classified NeoX path denotes interleaved MHA: one Q, K and V
        // per head. Other fused QKV modules can have unequal widths.
        if let Some((_, field)) = name
            .strip_prefix("gpt_neox.layers.")
            .and_then(|rest| rest.split_once('.'))
        {
            let hidden = u64::from(self.hidden_size);
            match field {
                "attention.query_key_value.weight" => {
                    if shape != [3 * hidden, hidden] {
                        return Err(
                            "GPT-NeoX QKV weight must have shape [3 * hidden_size, hidden_size]",
                        );
                    }
                    if self.rank.is_some() {
                        return Err("GPT-NeoX QKV contradicts the V1 MLA cache layout");
                    }
                    self.neox_mha = true;
                    return self.record_kv_width(hidden);
                }
                "attention.query_key_value.bias" if shape != [3 * hidden] => {
                    return Err("GPT-NeoX QKV bias must have shape [3 * hidden_size]");
                }
                _ => {}
            }
        }
        let norm = name.ends_with(".kv_a_layernorm.weight");
        if !norm && !name.ends_with(".kv_a_proj_with_mqa.weight") {
            return Ok(());
        }
        let rank = u64::from(self.rank.ok_or("MLA weights require kv_lora_rank > 0")?);
        if norm {
            if shape != [rank] {
                return Err("kv_a_layernorm width contradicts kv_lora_rank");
            }
            return Ok(());
        }
        let [rows, cols] = shape else {
            return Err("kv_a_proj_with_mqa must be a matrix");
        };
        if *cols != u64::from(self.hidden_size) {
            return Err("kv_a_proj_with_mqa input width contradicts hidden_size");
        }
        // HF concatenates the latent KV and RoPE key coordinates along
        // the output axis of a [out_features, in_features] matrix.
        let rope = rows
            .checked_sub(rank)
            .and_then(|width| u32::try_from(width).ok())
            .ok_or("invalid kv_a_proj_with_mqa output width for kv_lora_rank")?;
        if self.rope_dim.is_some_and(|dim| dim != rope) {
            return Err("kv_a_proj_with_mqa output width contradicts qk_rope_head_dim");
        }
        self.rope_dim = Some(rope);
        Ok(())
    }
}

impl HfModelConfig {
    /// Parse `config.json` raw bytes and validate required structural fields.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let mut guard = BoundedJsonReader::new(Cursor::new(bytes), JsonPolicy::HfConfig);
        let parsed = serde_json::from_reader::<_, JsonObject<Self>>(&mut guard);
        if let Some(err) = guard.take_error() {
            return Err(err);
        }
        let JsonObject(cfg) = parsed.map_err(|e| ShardError::json("config.json", e))?;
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
            let rope_dim = self.qk_rope_head_dim.ok_or_else(|| {
                ShardError::InvalidConfig("unresolved MLA qk_rope_head_dim".into())
            })?;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gqa_evidence_excludes_packed_fused_recurrent_and_latent_layouts() {
        let key = "model.language_model.layers.0.self_attn.k_proj.weight";
        let value = "model.language_model.layers.1.self_attn.v_proj.weight";
        let mut layout = KvLayout::new(16, None, None);
        for (name, dtype) in [
            (key, TensorDtype::U8),
            (value, TensorDtype::F4),
            (
                "model.layers.0.self_attn.qkv_proj.weight",
                TensorDtype::BF16,
            ),
            (
                "model.layers.0.self_attn.k_proj.weight_scale_inv",
                TensorDtype::F32,
            ),
            ("model.layers.0.kda.v_proj.weight", TensorDtype::F16),
            (
                "model.layers.0.linear_attn.k_proj.weight",
                TensorDtype::BF16,
            ),
        ] {
            layout.observe(name, dtype, &[24, 8]).unwrap();
        }
        assert_eq!(layout.gqa_width, None);
        let mut mla = KvLayout::new(16, Some(8), Some(2));
        mla.observe(key, TensorDtype::U8, &[24, 8]).unwrap();
        mla.observe(
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            TensorDtype::F16,
            &[10, 16],
        )
        .unwrap();
        for name in [key, value] {
            assert!(mla.observe(name, TensorDtype::F16, &[24, 16]).is_err());
        }
        assert_eq!(mla.gqa_width, None);
        for shape in [&[8][..], &[0, 16], &[8, 12], &[8, 16, 2]] {
            assert!(layout.observe(key, TensorDtype::F16, shape).is_err());
        }
        layout.observe(key, TensorDtype::BF16, &[8, 16]).unwrap();
        assert!(layout.observe(value, TensorDtype::F32, &[4, 16]).is_err());
        layout.observe(value, TensorDtype::F32, &[8, 16]).unwrap();
        layout.check_gqa_width(2, 4).unwrap();
        assert!(layout.check_gqa_width(u32::MAX, u32::MAX).is_err());
    }

    #[test]
    fn native_fp8_records_each_kv_axis_but_not_scales_or_adapters() {
        for dtype in [TensorDtype::F8_E4M3, TensorDtype::F8_E5M2] {
            for proj in ["k_proj", "v_proj"] {
                let base = format!("model.layers.0.self_attn.{proj}");
                let mut layout = KvLayout::new(16, None, None);
                for suffix in [
                    "weight_scale_inv",
                    "scales",
                    "lora_A.weight",
                    "adapter.weight",
                ] {
                    layout
                        .observe(&format!("{base}.{suffix}"), dtype, &[1, 16])
                        .unwrap();
                }
                let name = format!("{base}.weight");
                layout
                    .observe(&name, TensorDtype::F8_E8M0, &[1, 16])
                    .unwrap();
                assert_eq!(layout.gqa_width, None);
                layout.observe(&name, dtype, &[8, 16]).unwrap();
                layout.check_gqa_width(2, 4).unwrap();
                assert!(layout.check_gqa_width(1, 4).is_err());
            }
        }
    }

    #[test]
    fn neox_width_only_comes_from_the_standard_unpacked_projection() {
        let name = "gpt_neox.layers.7.attention.query_key_value.weight";
        let mut layout = KvLayout::new(24, None, None);
        for dtype in [TensorDtype::U8, TensorDtype::F4, TensorDtype::F8_E8M0] {
            layout.observe(name, dtype, &[12, 3]).unwrap();
        }
        for dtype in [TensorDtype::F8_E4M3, TensorDtype::F8_E5M2] {
            assert!(layout.observe(name, dtype, &[12, 3]).is_err());
        }
        for other in [
            "model.layers.7.attention.query_key_value.weight",
            "gpt_neox.layers.7.attention.adapter.query_key_value.weight",
            "gpt_neox.layers.7.attention.query_key_value.weight_scale_inv",
        ] {
            layout.observe(other, TensorDtype::BF16, &[12, 3]).unwrap();
        }
        assert_eq!(layout.gqa_width, None);
        for shape in [&[72][..], &[71, 24], &[72, 23], &[3, 24, 24]] {
            assert!(layout.observe(name, TensorDtype::F16, shape).is_err());
        }
        layout.observe(name, TensorDtype::BF16, &[72, 24]).unwrap();
        layout.check_gqa_width(6, 4).unwrap();
        assert!(layout.check_gqa_width(2, 4).is_err());
        assert!(layout
            .observe(
                "model.layers.8.self_attn.k_proj.weight",
                TensorDtype::F32,
                &[8, 24]
            )
            .is_err());
        let mut mla = KvLayout::new(24, Some(8), Some(4));
        assert!(mla.observe(name, TensorDtype::F32, &[72, 24]).is_err());
    }

    #[test]
    fn attention_defaults_are_decoder_specific_and_preserve_explicit_fields() {
        let parse = |fields: &str| {
            let json =
                format!(r#"{{"num_hidden_layers":1,"hidden_size":128,"vocab_size":32,{fields}}}"#);
            HfModelConfig::from_json_bytes(json.as_bytes()).unwrap()
        };
        for (fields, heads, dim) in [
            (r#""model_type":"qwen3""#, 32, 128),
            (r#""architectures":["Qwen3Model"]"#, 32, 128),
            (
                r#""model_type":"wrapper","text_config":{"model_type":"qwen3"}"#,
                32,
                128,
            ),
            (r#""model_type":"qwen3_moe""#, 4, 4),
            (r#""architectures":["Qwen2MoeForCausalLM"]"#, 16, 8),
            (
                r#""model_type":"mistral","num_key_value_heads":null"#,
                32,
                4,
            ),
            (
                r#""model_type":"qwen3","num_attention_heads":4,"num_key_value_heads":2,"head_dim":64"#,
                2,
                64,
            ),
        ] {
            let cfg = parse(fields);
            assert_eq!(
                (cfg.effective_kv_heads(), cfg.effective_head_dim()),
                (heads, dim),
                "{fields}"
            );
        }
        for fields in [
            r#""model_type":"custom_qwen3""#,
            r#""architectures":["Qwen3NextForCausalLM"]"#,
            r#""model_type":"qwen3","architectures":["Qwen2ForCausalLM"]"#,
        ] {
            let mut cfg = parse(fields);
            let mut layout = KvLayout::new(128, None, None);
            layout.record_kv_width(128).unwrap();
            assert!(
                matches!(layout.resolve_config(&mut cfg), Err(ShardError::InvalidConfig(msg))
                if msg.contains("ambiguous head_dim"))
            );
        }
    }

    #[test]
    fn defaults_cannot_be_replaced_by_a_quotient_that_fits_the_weights() {
        for (fields, width) in [
            (
                r#""model_type":"qwen3","num_attention_heads":4,"num_key_value_heads":2"#,
                64,
            ),
            (r#""model_type":"mistral""#, 128),
            (r#""architectures":["Qwen2ForCausalLM"]"#, 64),
        ] {
            let json =
                format!(r#"{{"num_hidden_layers":1,"hidden_size":128,"vocab_size":32,{fields}}}"#);
            let mut cfg = HfModelConfig::from_json_bytes(json.as_bytes()).unwrap();
            let mut layout = KvLayout::new(128, None, None);
            layout.record_kv_width(width).unwrap();
            assert!(
                matches!(layout.resolve_config(&mut cfg), Err(ShardError::InvalidConfig(msg))
                if msg.contains("num_kv_heads * head_dim"))
            );
        }
    }

    #[test]
    fn gqa_inference_rejects_inexact_or_overflowing_head_counts() {
        for rows in [7, 12, 4 * (u64::from(u32::MAX) + 1)] {
            let mut cfg = HfModelConfig::from_json_bytes(
                br#"{"num_hidden_layers":1,"hidden_size":16,"vocab_size":32,"num_attention_heads":4}"#,
            ).unwrap();
            let mut layout = KvLayout::new(cfg.hidden_size, None, None);
            layout
                .observe(
                    "model.layers.0.self_attn.v_proj.weight",
                    TensorDtype::BF16,
                    &[rows, 16],
                )
                .unwrap();
            assert!(matches!(
                layout.resolve_config(&mut cfg),
                Err(ShardError::InvalidConfig(_))
            ));
        }
    }

    #[test]
    fn mla_sizing_requires_resolved_width_and_consistent_projection_axes() {
        let cfg = HfModelConfig::from_json_bytes(
            br#"{"num_hidden_layers":2,"hidden_size":12,"vocab_size":20,"kv_lora_rank":6}"#,
        )
        .unwrap();
        assert!(cfg.kv_bytes_per_token_per_layer(TensorDtype::BF16).is_err());
        let mut layout = KvLayout::new(cfg.hidden_size, cfg.kv_lora_rank, None);
        let name = "model.layers.0.self_attn.kv_a_proj_with_mqa.weight";
        for dtype in [TensorDtype::U8, TensorDtype::F4, TensorDtype::F8_E8M0] {
            layout.observe(name, dtype, &[8, 6]).unwrap();
        }
        for dtype in [TensorDtype::F8_E4M3, TensorDtype::F8_E5M2] {
            assert!(layout.observe(name, dtype, &[8, 6]).is_err());
            for suffix in ["_scale_inv", ".lora_A.weight", ".adapter.weight"] {
                layout
                    .observe(&format!("{name}{suffix}"), dtype, &[8, 6])
                    .unwrap();
            }
        }
        assert_eq!(layout.rope_dim, None);
        for shape in [&[5, 12][..], &[8, 13], &[8], &[u64::MAX, 12]] {
            assert!(layout.observe(name, TensorDtype::BF16, shape).is_err());
        }
        layout.observe(name, TensorDtype::BF16, &[8, 12]).unwrap();
        assert_eq!(layout.rope_dim, Some(2));
        assert!(layout.observe(name, TensorDtype::F32, &[9, 12]).is_err());
    }

    #[test]
    fn text_config_accepts_equivalent_aliases_but_not_conflicting_or_repeated_keys() {
        let parse = |fields: &str| {
            let json = format!(
                r#"{{"dtype":"bfloat16","n_layer":2,"text_config":{{"num_hidden_layers":2,"hidden_size":4,"vocab_size":16,{fields}}}}}"#
            );
            HfModelConfig::from_json_bytes(json.as_bytes())
        };
        let cfg = parse(r#""torch_dtype":"bf16""#).unwrap();
        assert_eq!(cfg.num_hidden_layers, 2);
        assert_eq!(cfg.torch_dtype.as_deref(), Some("bf16"));
        for fields in [
            r#""torch_dtype":"float16""#,
            r#""n_layer":2"#,
            r#""router_top_k":32,"num_experts_per_tok":1"#,
            r#""layer_types":[],"layer_types":["kda","mla"]"#,
        ] {
            assert!(parse(fields).is_err());
        }
    }
}

/// Unknown kinds survive sharding. A layer label alone does not establish
/// which buffers an execution backend can safely omit.
#[derive(Clone, Copy)]
pub(crate) enum LayerState {
    Kv,
    Recurrent,
    Hybrid,
}

impl LayerState {
    pub(crate) fn parse(name: &str) -> Option<Self> {
        Some(match name.trim().to_ascii_lowercase().as_str() {
            "full_attention" | "attention" | "mla" | "mla_attention" | "gqa" | "mha" => Self::Kv,
            "csa" | "csa2" | "csa_attention" | "csa2_attention" | "sliding_attention" => Self::Kv,
            "kda" | "kda_attention" | "kda_recurrent" | "linear_attention" | "gated_delta_net"
            | "gated_deltanet" | "delta_net" | "recurrent" | "ssm" | "mamba" => Self::Recurrent,
            "hybrid" | "hybrid_attention" => Self::Hybrid,
            _ => return None,
        })
    }
}

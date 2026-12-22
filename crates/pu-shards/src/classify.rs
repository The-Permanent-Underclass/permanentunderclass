use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

use crate::error::{Result, ShardError};

/// Half-open contiguous transformer layer range `[start, end)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct LayerRange {
    pub start: u32,
    pub end: u32,
}

impl LayerRange {
    pub fn new(start: u32, end: u32) -> Result<Self> {
        if start >= end {
            return Err(ShardError::InvalidLayerRanges(format!(
                "layer range [{start}, {end}) must have start < end"
            )));
        }
        Ok(Self { start, end })
    }

    pub const fn contains(self, layer_idx: u32) -> bool {
        layer_idx >= self.start && layer_idx < self.end
    }

    pub const fn len(self) -> u32 {
        self.end.saturating_sub(self.start)
    }

    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }
}

impl fmt::Display for LayerRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{}", self.start, self.end)
    }
}

impl FromStr for LayerRange {
    type Err = ShardError;

    fn from_str(s: &str) -> Result<Self> {
        let mut parts = s.trim().split('-');
        let start_str = parts.next().ok_or_else(|| {
            ShardError::InvalidLayerRanges(format!("invalid range '{s}': expected 'start-end'"))
        })?;
        let end_str = parts.next().ok_or_else(|| {
            ShardError::InvalidLayerRanges(format!("invalid range '{s}': expected 'start-end'"))
        })?;
        if parts.next().is_some() {
            return Err(ShardError::InvalidLayerRanges(format!(
                "invalid range '{s}': unexpected extra '-'"
            )));
        }
        let start = parse_strict_u32(start_str).ok_or_else(|| {
            ShardError::InvalidLayerRanges(format!("invalid range start '{start_str}' in '{s}'"))
        })?;
        let end = parse_strict_u32(end_str).ok_or_else(|| {
            ShardError::InvalidLayerRanges(format!("invalid range end '{end_str}' in '{s}'"))
        })?;
        Self::new(start, end)
    }
}

/// Parse a comma-separated list of ranges such as `"0-2,2-4"`.
pub fn parse_layer_ranges(spec: &str) -> Result<Vec<LayerRange>> {
    if spec.trim().is_empty() {
        return Err(ShardError::InvalidLayerRanges(
            "ranges list must not be empty".to_string(),
        ));
    }
    let mut ranges = Vec::new();
    for item in spec.split(',') {
        ranges.push(LayerRange::from_str(item)?);
    }
    Ok(ranges)
}

/// Validate that `ranges` cover `[0, num_layers)` contiguously with zero gaps,
/// zero overlaps, and strictly ascending order.
pub fn validate_layer_ranges(ranges: &[LayerRange], num_layers: u32) -> Result<()> {
    if num_layers == 0 {
        return Err(ShardError::InvalidLayerRanges(
            "num_layers must be > 0".to_string(),
        ));
    }
    if ranges.is_empty() {
        return Err(ShardError::InvalidLayerRanges(
            "at least one layer range is required".to_string(),
        ));
    }

    let mut expected_start: u32 = 0;
    for (idx, r) in ranges.iter().enumerate() {
        if r.start >= r.end {
            return Err(ShardError::InvalidLayerRanges(format!(
                "range #{idx} [{}, {}) has start >= end",
                r.start, r.end
            )));
        }
        if r.end > num_layers {
            return Err(ShardError::InvalidLayerRanges(format!(
                "range #{idx} [{}, {}) exceeds num_layers ({num_layers})",
                r.start, r.end
            )));
        }
        if r.start < expected_start {
            return Err(ShardError::InvalidLayerRanges(format!(
                "range #{idx} [{}, {}) overlaps or is out of order (expected start {expected_start})",
                r.start, r.end
            )));
        }
        if r.start > expected_start {
            return Err(ShardError::InvalidLayerRanges(format!(
                "gap detected before range #{idx}: missing layers [{expected_start}, {})",
                r.start
            )));
        }
        expected_start = r.end;
    }

    if expected_start != num_layers {
        return Err(ShardError::InvalidLayerRanges(format!(
            "ranges end at layer {expected_start}, missing trailing layers [{expected_start}, {num_layers})"
        )));
    }

    Ok(())
}

/// Shared boundary tensor kind (can be hosted locally by clients for `INV-4`,
/// or offloaded to host RAM/NVMe for `Engram` split-storage lookup tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SharedBoundaryKind {
    Embed,
    Norm,
    LmHead,
    Engram,
}

/// Fine-grained role of a tensor inside a transformer layer (for exact dense vs MoE
/// and split-storage Engram vs active-VRAM accounting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerTensorRole {
    Attention,
    Dense,
    MoeRouter,
    SharedExpert,
    RoutedExpert(u32),
    FusedRoutedExperts,
    EngramTable,
}

impl LayerTensorRole {
    // Presence, not payload size, determines whether a layer can be dense.
    pub(crate) const fn is_moe(self) -> bool {
        matches!(
            self,
            Self::MoeRouter | Self::SharedExpert | Self::RoutedExpert(_) | Self::FusedRoutedExperts
        )
    }
}

/// Deterministic classification result for any model tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TensorPlacement {
    Shared(SharedBoundaryKind),
    Layer {
        layer_idx: u32,
        role: LayerTensorRole,
    },
}

/// Classify a Hugging Face tensor name across Llama, Qwen, DeepSeek-V2/V3/MoE,
/// Mistral/Mixtral, and GPT-NeoX/GPT-2 naming conventions.
pub fn classify_tensor(name: &str, num_layers: u32) -> Result<TensorPlacement> {
    if name.split('.').any(str::is_empty) || name.chars().any(char::is_control) {
        return Err(ShardError::UnclassifiedTensor(
            name.escape_debug().to_string(),
        ));
    }
    // Composite HF checkpoints wrap the decoder. Match only known roots,
    // never an arbitrary embedded `.layers.` (e.g. a separate vision encoder).
    // Keep the full source name in descriptors, digests and diagnostics.
    let decoder = name
        .strip_prefix("model.language_model.")
        .or_else(|| name.strip_prefix("language_model.model."))
        .or_else(|| name.strip_prefix("language_model."))
        .or_else(|| name.strip_prefix("model."));

    // 1. Shared boundary tensors
    if decoder.is_some_and(|s| s == "embed_tokens" || s.starts_with("embed_tokens."))
        || name.starts_with("transformer.wte.")
        || name.starts_with("transformer.wpe.")
        || name.starts_with("gpt_neox.embed_in.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::Embed));
    }

    if decoder.is_some_and(|s| s.starts_with("engram.") || s.starts_with("engram_tables."))
        || name.starts_with("engram.")
        || name.starts_with("engram_tables.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::Engram));
    }

    if decoder.is_some_and(|s| {
        s.starts_with("norm.") || s.starts_with("mhc.") || s.starts_with("attn_res.")
    }) || name.starts_with("transformer.ln_f.")
        || name.starts_with("gpt_neox.final_layer_norm.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::Norm));
    }

    if name.starts_with("lm_head.")
        || name == "lm_head"
        || name.starts_with("embed_out.")
        || decoder.is_some_and(|s| s.starts_with("lm_head."))
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::LmHead));
    }

    // 2. Per-layer tensors
    let (idx_str, suffix) = decoder
        .and_then(|s| s.strip_prefix("layers."))
        .or_else(|| name.strip_prefix("transformer.h."))
        .or_else(|| name.strip_prefix("gpt_neox.layers."))
        .or_else(|| name.strip_prefix("layers."))
        .and_then(|rest| rest.split_once('.'))
        .ok_or_else(|| ShardError::UnclassifiedTensor(name.to_string()))?;
    let layer_idx = parse_strict_u32(idx_str)
        .ok_or_else(|| ShardError::UnclassifiedTensor(name.to_string()))?;
    if layer_idx >= num_layers {
        return Err(ShardError::LayerOutOfRange {
            tensor: name.to_string(),
            layer: layer_idx,
            num_layers,
        });
    }
    let role = classify_layer_suffix(suffix)?;
    Ok(TensorPlacement::Layer { layer_idx, role })
}

fn classify_layer_suffix(suffix: &str) -> Result<LayerTensorRole> {
    // A shared module may itself contain projections named `experts`.
    // Neither it nor its private gate supplies routed weights.
    let mut routed_field = None;
    let mut parts = suffix.split('.').peekable();
    while let Some(part) = parts.next() {
        match part {
            "experts" if routed_field.is_none() => routed_field = parts.peek().copied(),
            "shared_experts" | "shared_expert" | "shared_expert_gate" => {
                if routed_field.is_some() {
                    return Err(ShardError::InvalidConfig(
                        "ambiguous routed and shared expert path".into(),
                    ));
                }
                return Ok(if part == "shared_expert_gate" {
                    LayerTensorRole::MoeRouter
                } else {
                    LayerTensorRole::SharedExpert
                });
            }
            _ => {}
        }
    }
    // Distinguish explicit routed IDs from named fused projections. Malformed
    // numeric IDs must not bypass pool bounds by falling back to fused weights.
    if let Some(field) = routed_field {
        if let Some(id) = parse_strict_u32(field) {
            return Ok(LayerTensorRole::RoutedExpert(id));
        }
        if !field.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_') {
            return Err(ShardError::InvalidConfig(
                "invalid routed expert index".into(),
            ));
        }
        return Ok(LayerTensorRole::FusedRoutedExperts);
    }
    Ok(classify_non_routed_suffix(suffix))
}

fn classify_non_routed_suffix(suffix: &str) -> LayerTensorRole {
    // Per-layer Engram lookup tables (split storage vs active VRAM).
    if suffix
        .split('.')
        .any(|part| matches!(part, "engram" | "engram_table" | "engram_tables"))
    {
        return LayerTensorRole::EngramTable;
    }

    // MoE router / gate (not `gate_proj` or `gate_up_proj`).
    if suffix.starts_with("mlp.gate.")
        || suffix.starts_with("block_sparse_moe.gate.")
        || suffix.starts_with("moe.gate.")
        || suffix.starts_with("router.")
        || suffix.contains(".router.")
    {
        return LayerTensorRole::MoeRouter;
    }

    // Attention & hybrid recurrent submodules (MLA, GQA, CSA2, KDA, GatedDeltaNet, LinearAttn, SSM/Mamba).
    if suffix.starts_with("self_attn.")
        || suffix.starts_with("attn.")
        || suffix.starts_with("attention.")
        || suffix.starts_with("linear_attn.")
        || suffix.starts_with("kda.")
        || suffix.starts_with("kda_attn.")
        || suffix.starts_with("mla.")
        || suffix.starts_with("mla_attn.")
        || suffix.starts_with("csa2.")
        || suffix.starts_with("csa2_attn.")
        || suffix.starts_with("csa.")
        || suffix.starts_with("csa_attn.")
        || suffix.starts_with("delta_net.")
        || suffix.starts_with("gated_delta_net.")
        || suffix.starts_with("ssm.")
        || suffix.starts_with("mamba.")
        || suffix.starts_with("recurrent.")
    {
        return LayerTensorRole::Attention;
    }

    LayerTensorRole::Dense
}

/// Strictly parse an unsigned base-10 integer (digits only, no sign, no leading zeros unless `"0"`).
fn parse_strict_u32(s: &str) -> Option<u32> {
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if s.len() > 1 && s.starts_with('0') {
        return None;
    }
    s.parse::<u32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_llama_qwen_deepseek_mistral_and_gpt_neox_tensors() {
        assert_eq!(
            classify_tensor("model.embed_tokens.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::Embed)
        );
        assert_eq!(
            classify_tensor("transformer.wte.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::Embed)
        );
        assert_eq!(
            classify_tensor("gpt_neox.embed_in.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::Embed)
        );
        assert_eq!(
            classify_tensor("model.norm.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::Norm)
        );
        assert_eq!(
            classify_tensor("transformer.ln_f.bias", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::Norm)
        );
        assert_eq!(
            classify_tensor("lm_head.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::LmHead)
        );
        assert_eq!(
            classify_tensor("embed_out.weight", 4).unwrap(),
            TensorPlacement::Shared(SharedBoundaryKind::LmHead)
        );
        assert_eq!(
            classify_tensor("model.layers.2.self_attn.q_proj.weight", 4).unwrap(),
            TensorPlacement::Layer {
                layer_idx: 2,
                role: LayerTensorRole::Attention
            }
        );
        assert_eq!(
            classify_tensor("model.layers.3.mlp.experts.7.gate_proj.weight", 4).unwrap(),
            TensorPlacement::Layer {
                layer_idx: 3,
                role: LayerTensorRole::RoutedExpert(7)
            }
        );
        assert_eq!(
            classify_tensor("model.layers.3.mlp.shared_experts.up_proj.weight", 4).unwrap(),
            TensorPlacement::Layer {
                layer_idx: 3,
                role: LayerTensorRole::SharedExpert
            }
        );
        assert_eq!(
            classify_tensor("model.layers.1.mlp.gate.weight", 4).unwrap(),
            TensorPlacement::Layer {
                layer_idx: 1,
                role: LayerTensorRole::MoeRouter
            }
        );
        assert_eq!(
            classify_tensor("transformer.h.0.attn.c_attn.weight", 4).unwrap(),
            TensorPlacement::Layer {
                layer_idx: 0,
                role: LayerTensorRole::Attention
            }
        );
    }

    #[test]
    fn malformed_expert_ids_never_become_fused_projections() {
        for invalid in ["-1", "+1", "01", "", "4294967296", "3x", "٠"] {
            let name = format!("model.layers.0.mlp.experts.{invalid}.up_proj.weight");
            assert!(classify_tensor(&name, 1).is_err(), "{name}");
        }
        for (suffix, role) in [
            (
                "mlp.experts.gate_up_proj.weight",
                LayerTensorRole::FusedRoutedExperts,
            ),
            ("mlp.experts.25.weight", LayerTensorRole::RoutedExpert(25)),
            ("csa2.indexer.weight", LayerTensorRole::Attention),
            ("mla.kv_proj.weight", LayerTensorRole::Attention),
        ] {
            assert_eq!(
                classify_tensor(&format!("model.layers.0.{suffix}"), 1).unwrap(),
                TensorPlacement::Layer { layer_idx: 0, role }
            );
        }
    }

    #[test]
    fn rejects_out_of_range_and_malformed_layer_indices() {
        assert!(matches!(
            classify_tensor("model.layers.4.self_attn.q_proj.weight", 4),
            Err(ShardError::LayerOutOfRange {
                layer: 4,
                num_layers: 4,
                ..
            })
        ));
        assert!(matches!(
            classify_tensor("model.layers.01.self_attn.q_proj.weight", 4),
            Err(ShardError::UnclassifiedTensor(_))
        ));
        assert!(matches!(
            classify_tensor("model.layers.+1.self_attn.q_proj.weight", 4),
            Err(ShardError::UnclassifiedTensor(_))
        ));
        assert!(matches!(
            classify_tensor("totally.unknown.tensor", 4),
            Err(ShardError::UnclassifiedTensor(_))
        ));
    }
}

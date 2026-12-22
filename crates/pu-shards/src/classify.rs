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
        self.end - self.start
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
            ShardError::InvalidLayerRanges(format!(
                "invalid range start '{start_str}' in '{s}'"
            ))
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

/// Shared boundary tensor kind (can be hosted locally by clients for `INV-4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum SharedBoundaryKind {
    Embed,
    Norm,
    LmHead,
}

/// Fine-grained role of a tensor inside a transformer layer (for exact dense vs MoE accounting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LayerTensorRole {
    Attention,
    Dense,
    MoeRouter,
    SharedExpert,
    RoutedExpert(u32),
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
    // 1. Shared boundary tensors
    if name.starts_with("model.embed_tokens.")
        || name == "model.embed_tokens"
        || name.starts_with("transformer.wte.")
        || name.starts_with("transformer.wpe.")
        || name.starts_with("gpt_neox.embed_in.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::Embed));
    }

    if name.starts_with("model.norm.")
        || name.starts_with("transformer.ln_f.")
        || name.starts_with("gpt_neox.final_layer_norm.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::Norm));
    }

    if name.starts_with("lm_head.")
        || name == "lm_head"
        || name.starts_with("embed_out.")
    {
        return Ok(TensorPlacement::Shared(SharedBoundaryKind::LmHead));
    }

    // 2. Per-layer tensors
    for prefix in [
        "model.layers.",
        "transformer.h.",
        "gpt_neox.layers.",
        "layers.",
    ] {
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Some((idx_str, suffix)) = rest.split_once('.') {
                let layer_idx = parse_strict_u32(idx_str)
                    .ok_or_else(|| ShardError::UnclassifiedTensor(name.to_string()))?;
                if layer_idx >= num_layers {
                    return Err(ShardError::LayerOutOfRange {
                        tensor: name.to_string(),
                        layer: layer_idx,
                        num_layers,
                    });
                }
                let role = classify_layer_suffix(suffix);
                return Ok(TensorPlacement::Layer { layer_idx, role });
            }
        }
    }

    Err(ShardError::UnclassifiedTensor(name.to_string()))
}

fn classify_layer_suffix(suffix: &str) -> LayerTensorRole {
    // Check shared experts before generic `experts.` check so `shared_experts.` doesn't get misread.
    if suffix.contains("shared_experts.") || suffix.contains("shared_expert.") {
        return LayerTensorRole::SharedExpert;
    }

    // Routed experts: e.g. `mlp.experts.0.gate_proj.weight` or `block_sparse_moe.experts.3.w1.weight`.
    if let Some(after_experts) = extract_after_segment(suffix, "experts.") {
        if let Some((expert_str, _)) = after_experts.split_once('.') {
            if let Some(expert_id) = parse_strict_u32(expert_str) {
                return LayerTensorRole::RoutedExpert(expert_id);
            }
        }
    }

    // MoE router / gate (not `gate_proj` or `gate_up_proj`).
    if suffix.starts_with("mlp.gate.")
        || suffix.starts_with("block_sparse_moe.gate.")
        || suffix.starts_with("moe.gate.")
        || suffix.contains(".router.")
    {
        return LayerTensorRole::MoeRouter;
    }

    // Attention submodules.
    if suffix.starts_with("self_attn.")
        || suffix.starts_with("attn.")
        || suffix.starts_with("attention.")
    {
        return LayerTensorRole::Attention;
    }

    LayerTensorRole::Dense
}

fn extract_after_segment<'a>(s: &'a str, marker: &str) -> Option<&'a str> {
    if let Some(rest) = s.strip_prefix(marker) {
        return Some(rest);
    }
    let dot_marker = format!(".{marker}");
    s.find(&dot_marker)
        .map(|pos| &s[pos + dot_marker.len()..])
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

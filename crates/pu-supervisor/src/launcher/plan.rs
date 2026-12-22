//! Make a private snapshot, then verify the exact bytes the workers will map.
//! Neither worker gets access to the source store or the other stage's files.
use pu_shards::{
    load_manifest_file, path_safety::CheckedDir, verify_shard_entry, HfModelConfig, LayerRange,
    ModelManifest, MAX_CONFIG_JSON_BYTES, MAX_TOP_K,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
};
use tempfile::TempDir;

pub const STATE_CAP: u64 = 256 << 20;
// 32 bytes per stage, including the genesis anchors at position zero.
const HISTORY_ROW: u64 = 64;

// Pass only the numeric kernel inputs and closed model selectors. The full
// HF document (including any auto_map or repository fields) stays local.
#[derive(Deserialize, Serialize)]
struct DecoderConfig {
    model_type: String,
    #[serde(default = "default_causal")]
    is_causal: bool,
    #[serde(skip_serializing)]
    text_config: Option<TextConfig>,
    hidden_size: u32,
    intermediate_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    moe_intermediate_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hidden_act: Option<String>,
    max_position_embeddings: u32,
    rms_norm_eps: f64,
    use_sliding_window: Option<bool>,
    #[serde(default, deserialize_with = "present")]
    rope_theta: Option<f64>,
    #[serde(skip_serializing)]
    rope_parameters: Option<Rope>,
    #[serde(skip_serializing)]
    rope_scaling: Option<Rope>,
}

fn default_causal() -> bool {
    true
}

#[derive(Deserialize)]
struct TextConfig {
    #[serde(default = "default_causal")]
    is_causal: bool,
    #[serde(default, deserialize_with = "present")]
    rope_theta: Option<f64>,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<Rope>,
}

impl DecoderConfig {
    fn parse(bytes: &[u8]) -> Result<Self> {
        let mut cfg: Self = serde_json::from_slice(bytes)?;
        // Cached prefix rows are immutable. Neither the wrapper nor the text
        // decoder may require attention to future positions.
        if !cfg.is_causal || cfg.text_config.as_ref().is_some_and(|t| !t.is_causal) {
            return Err("noncausal attention".into());
        }
        let theta = resolve_rope(
            cfg.rope_theta,
            cfg.rope_parameters.take(),
            cfg.rope_scaling.take(),
        )?
        .unwrap_or(DEFAULT_THETA);
        if let Some(text) = cfg.text_config.take() {
            let nested = resolve_rope(text.rope_theta, text.rope_parameters, text.rope_scaling)?;
            if nested.is_some_and(|t| t != theta) {
                return Err("conflicting text RoPE".into());
            }
        }
        cfg.rope_theta = Some(theta);
        Ok(cfg)
    }
}

// A missing scalar can inherit a default; an explicit null cannot.
fn present<'de, D: serde::Deserializer<'de>, T: Deserialize<'de>>(
    input: D,
) -> std::result::Result<Option<T>, D::Error> {
    T::deserialize(input).map(Some)
}

const DEFAULT_THETA: f64 = 10_000.0;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Rope {
    #[serde(default, alias = "type", deserialize_with = "present")]
    rope_type: Option<String>,
    #[serde(default, deserialize_with = "present")]
    rope_theta: Option<f64>,
}

fn resolve_rope(
    top: Option<f64>,
    parameters: Option<Rope>,
    scaling: Option<Rope>,
) -> Result<Option<f64>> {
    // HF prefers nonempty rope_scaling. Resolve each declaration independently
    // against the same fallback so neither can silently shadow the other.
    let mut theta = top;
    for rope in [parameters, scaling].into_iter().flatten() {
        if rope.rope_type.is_none() && rope.rope_theta.is_none() {
            continue;
        }
        if rope.rope_type.as_deref().is_some_and(|t| t != "default") {
            return Err("unsupported RoPE".into());
        }
        let candidate = rope.rope_theta.or(top).unwrap_or(DEFAULT_THETA);
        if theta.is_some_and(|t| t != candidate) {
            return Err("conflicting RoPE".into());
        }
        theta = Some(candidate);
    }
    if theta.is_some_and(|t| !(f32::MIN_POSITIVE as f64..=f32::MAX as f64).contains(&t)) {
        return Err("invalid FP32 RoPE theta".into());
    }
    Ok(theta)
}

pub struct Stage {
    pub root: PathBuf,
    pub layers: LayerRange,
    pub commitment: [u8; 16],
    pub bytes_per_row: u64,
    pub fixed_bytes: u64,
}

impl Stage {
    pub fn fits(&self, batch: u32, tokens: u32) -> bool {
        let n = u64::from(tokens);
        let bytes = self
            .bytes_per_row
            .saturating_mul(n)
            .saturating_add(self.fixed_bytes)
            .saturating_mul(batch.into())
            .saturating_add(HISTORY_ROW * (n + 1));
        batch != 0 && tokens != 0 && bytes <= STATE_CAP
    }
}

pub struct Plan {
    pub dir: TempDir,
    pub stages: [Stage; 2],
    pub width: u32,
    pub context: u32,
    pub heads: u32,
    pub ready: Value,
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn copy_file(src: &CheckedDir, dest: &Path, rel: &str, expected: u64) -> Result<()> {
    let (_, file, len) = src.open_regular_rel(rel)?;
    if len != expected {
        return Err("size".into());
    }
    let path = dest.join(pu_shards::validate_safe_rel_path(rel)?);
    fs::create_dir_all(path.parent().ok_or("path")?)?;
    let mut target = File::create_new(path)?;
    if io::copy(&mut file.take(len), &mut target)? != len {
        return Err("short copy".into());
    }
    let mut mode = target.metadata()?.permissions();
    mode.set_readonly(true);
    target.set_permissions(mode)?;
    Ok(())
}

fn config(path: &Path, manifest: &ModelManifest) -> Result<(HfModelConfig, DecoderConfig)> {
    let parent = CheckedDir::open_existing(path.parent().ok_or("config")?)?;
    let (_, file, size) =
        parent.open_regular_name(path.file_name().and_then(|s| s.to_str()).ok_or("config")?)?;
    if size > MAX_CONFIG_JSON_BYTES {
        return Err("config size".into());
    }
    let mut bytes = Vec::new();
    file.take(size + 1).read_to_end(&mut bytes)?;
    if blake3::hash(&bytes).to_hex().as_str() != manifest.config_digest {
        return Err("config digest".into());
    }
    let hf = HfModelConfig::from_json_bytes(&bytes)?;
    if hf.hidden_size != manifest.hidden_size
        || hf.num_hidden_layers != manifest.num_layers
        || hf.vocab_size != manifest.vocab_size
        || hf.state_width_multiplier() != manifest.state_width_multiplier
        || hf.num_experts_per_tok.unwrap_or(0) != manifest.num_experts_per_tok
        || hf.routed_experts().unwrap_or(0) != manifest.num_routed_experts
        || hf.first_k_dense_replace.unwrap_or(0) != manifest.first_k_dense_replace
        || hf.tie_word_embeddings.unwrap_or(false) != manifest.tied_embeddings
        || hf.has_mla() != manifest.has_mla
        || hf.kv_lora_rank.filter(|&r| r > 0) != manifest.kv_lora_rank
        || hf
            .qk_rope_head_dim
            .is_some_and(|d| Some(d) != manifest.qk_rope_head_dim)
        || hf.csa_window_size != manifest.csa_window_size
        || manifest.num_experts_per_tok > MAX_TOP_K
        || hf
            .num_key_value_heads
            .is_some_and(|h| h != manifest.num_kv_heads)
        || hf.effective_head_dim() != manifest.head_dim
        || hf.attn_res_blocks != manifest.attn_res_blocks
        || hf.layer_types != manifest.layer_types
        || hf.recurrent_state_bytes_per_layer.unwrap_or_default()
            != manifest.recurrent_state_bytes_per_layer
    {
        return Err("layout".into());
    }
    Ok((hf, DecoderConfig::parse(&bytes)?))
}

impl Plan {
    pub fn prepare(path: &Path, config_path: &Path, split: u32) -> Result<Self> {
        let m = load_manifest_file(path)?;
        let (hf, decoder) = config(config_path, &m)?;
        let heads = hf.num_attention_heads.ok_or("heads")?;
        let width = m
            .hidden_size
            .checked_mul(m.state_width_multiplier)
            .ok_or("width")?;
        let ranges = [
            LayerRange::new(0, split)?,
            LayerRange::new(split, m.num_layers)?,
        ];
        if !m.legal_cut_indices.contains(&split) {
            return Err("cut".into());
        }
        let dir = tempfile::Builder::new()
            .prefix("pu-")
            .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .tempdir()?;
        let src = CheckedDir::open_existing(path.parent().ok_or("manifest")?)?;
        let roots = ["a", "b", "client"].map(|name| dir.path().join(name));
        let mut paths: [Vec<PathBuf>; 3] = Default::default();
        for entry in &m.shards {
            let i = match entry.layer_range {
                Some(r) if r.end <= split => 0,
                Some(r) if r.start >= split => 1,
                Some(_) => return Err("shard crosses cut".into()),
                None => 2,
            };
            let root = &roots[i];
            copy_file(&src, root, &entry.relative_path, entry.total_bytes)?;
            copy_file(
                &src,
                root,
                &entry.chunks_index_path,
                32 * u64::from(entry.n_chunks),
            )?;
            verify_shard_entry(root, &m, entry)?;
            paths[i].push(root.join(&entry.relative_path));
        }
        let stage = |i: usize| -> Result<Stage> {
            let layers = ranges[i];
            let fixed_bytes = m.stage_state_bytes(layers, 0)?;
            let per_row = m.stage_state_bytes(layers, 1)? - fixed_bytes;
            // Charge the FP32 execution layout independently of stored dtype.
            // Never discount fixed state or sparse windows on a layer label alone.
            let kv_shape = if let Some(rank) = m.kv_lora_rank {
                vec![rank
                    .checked_add(m.qk_rope_head_dim.ok_or("rope")?)
                    .ok_or("mla")?]
            } else {
                vec![2, m.num_kv_heads, m.head_dim]
            };
            let fp32 = kv_shape
                .iter()
                .try_fold(4 * u64::from(layers.len()), |n, &d| {
                    n.checked_mul(u64::from(d)).ok_or("kv size")
                })?;
            let stats = &m.per_layer_stats[layers.start as usize..layers.end as usize];
            let storage: u64 = stats.iter().map(|s| s.total_bytes).sum();
            let active: u64 = stats
                .iter()
                .map(|s| s.active_vram_bytes.unwrap_or(s.total_bytes))
                .sum();
            let engram: u64 = stats.iter().map(|s| s.engram_bytes).sum();
            let spec = json!({
                "model_id": m.model_id, "stage_id": i, "layer_start": layers.start,
                "layer_end": layers.end, "ro_shard_paths": paths[i], "config": decoder,
                "boundary_width": width, "attn_res_blocks": m.attn_res_blocks,
                "state_cap": STATE_CAP, "recurrent_bytes": m.recurrent_state_bytes_per_layer,
                "has_mla": m.has_mla, "heads": heads, "kv_shape": kv_shape,
                "csa_window_size": m.csa_window_size,
                "kv_heads": m.num_kv_heads, "head_dim": m.head_dim,
                "top_k": m.num_experts_per_tok, "experts": m.num_routed_experts,
                "layer_types": m.layer_types.as_ref().map(|types| &types[layers.start as usize..layers.end as usize]),
                "storage_bytes": storage, "active_vram_bytes": active, "engram_bytes": engram,
            });
            let bytes = serde_json::to_vec(&spec)?;
            File::create_new(roots[i].join("stage.json"))?.write_all(&bytes)?;
            let mut commitment = [0; 16];
            commitment.copy_from_slice(&blake3::hash(&bytes).as_bytes()[..16]);
            Ok(Stage {
                root: roots[i].clone(),
                layers,
                commitment,
                bytes_per_row: per_row.max(fp32),
                fixed_bytes,
            })
        };
        let ready = json!({"shared":paths[2], "width":width, "layers":m.num_layers,
                           "heads":heads, "hidden_size":m.hidden_size,
                           "vocab":m.vocab_size, "tied":m.tied_embeddings, "eps":decoder.rms_norm_eps});
        Ok(Self {
            dir,
            stages: [stage(0)?, stage(1)?],
            width,
            context: decoder.max_position_embeddings,
            heads,
            ready,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decoder() -> Value {
        json!({
            "model_type": "llama", "hidden_size": 64, "intermediate_size": 128,
            "max_position_embeddings": 128, "rms_norm_eps": 1e-6,
        })
    }

    fn parse(value: &Value) -> Result<DecoderConfig> {
        DecoderConfig::parse(&serde_json::to_vec(value)?)
    }

    fn parse_with(fields: &Value) -> Result<DecoderConfig> {
        let mut cfg = decoder();
        for (key, value) in fields.as_object().unwrap() {
            cfg[key] = value.clone();
        }
        parse(&cfg)
    }

    #[test]
    fn stage_config_contains_only_the_resolved_default_rope_base() {
        assert_eq!(parse(&decoder()).unwrap().rope_theta, Some(10_000.0));
        for fields in [
            json!({"rope_theta": 500000, "rope_scaling": null}),
            json!({"rope_parameters": {"rope_theta": 500000}, "rope_scaling": {}}),
            json!({"rope_scaling": {"type": "default", "rope_theta": 500000}}),
            json!({"rope_theta": 500000, "rope_parameters": {"rope_type": "default"},
                   "rope_scaling": {"type": "default", "rope_theta": 500000},
                   "text_config": {"rope_theta": 500000}}),
        ] {
            let stage = serde_json::to_value(parse_with(&fields).unwrap()).unwrap();
            assert_eq!(stage["rope_theta"], 500_000.0);
            for key in ["rope_parameters", "rope_scaling", "text_config"] {
                assert!(stage.get(key).is_none());
            }
        }
    }

    #[test]
    fn reject_shadowed_unsupported_or_invalid_rope_before_launch() {
        for fields in [
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 10000},
                   "rope_scaling": {"rope_type": "default", "rope_theta": 1000000}}),
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1000000},
                   "rope_scaling": {"rope_type": "default"}}),
            json!({"rope_theta": 500000, "rope_parameters": {"rope_theta": 10000}}),
            json!({"rope_scaling": {"type": "linear"}}),
            json!({"rope_parameters": {"rope_type": "dynamic"},
                   "rope_scaling": {"rope_type": "default"}}),
            json!({"text_config": {"rope_scaling": {"rope_type": "linear", "factor": 8}}}),
            json!({"text_config": {"rope_theta": 500000}}),
            json!({"rope_parameters": {"rope_type": "default", "factor": 8}}),
            json!({"rope_parameters": {"rope_type": null}}),
            json!({"rope_scaling": {"rope_theta": null}}),
            json!({"rope_theta": null}),
            json!({"rope_theta": 0}),
            json!({"rope_theta": -1}),
            json!({"rope_theta": 1e100}),
        ] {
            assert!(parse_with(&fields).is_err(), "{fields}");
        }
    }

    #[test]
    fn causal_default_applies_only_to_omitted_flags() {
        let mut cfg = decoder();
        assert!(parse(&cfg).unwrap().is_causal);
        cfg["is_causal"] = json!(true);
        assert!(parse(&cfg).is_ok());
        for bad in [json!(false), json!(null), json!(0), json!("true")] {
            cfg["text_config"] = json!({"is_causal": bad});
            assert!(parse(&cfg).is_err());
            cfg["text_config"] = json!({"is_causal": true});
            cfg["is_causal"] = bad;
            assert!(parse(&cfg).is_err());
            cfg["is_causal"] = json!(true);
        }
    }

    #[test]
    fn hybrid_cache_charges_fixed_and_growing_bytes_for_every_batch_item() {
        let stage = Stage {
            root: PathBuf::new(),
            layers: LayerRange { start: 1, end: 4 },
            commitment: [0; 16],
            bytes_per_row: 1024,
            fixed_bytes: STATE_CAP / 4,
        };
        assert!(stage.fits(3, 1024));
        assert!(!stage.fits(4, 1));
        assert!(!stage.fits(3, u32::MAX));
        assert!(!stage.fits(u32::MAX, u32::MAX));
        assert!(!stage.fits(0, 1));
        assert!(!stage.fits(1, 0));
    }
}

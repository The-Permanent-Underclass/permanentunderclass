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
    hidden_size: u32,
    intermediate_size: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    moe_intermediate_size: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hidden_act: Option<String>,
    max_position_embeddings: u32,
    rms_norm_eps: f64,
    use_sliding_window: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    rope_theta: Option<f64>,
    rope_parameters: Option<Rope>,
    rope_scaling: Option<Rope>,
}

#[derive(Deserialize, Serialize)]
struct Rope {
    #[serde(alias = "type")]
    rope_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    rope_theta: Option<f64>,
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
        || manifest.num_experts_per_tok > MAX_TOP_K
        || hf
            .num_key_value_heads
            .is_some_and(|h| h != manifest.num_kv_heads)
        || hf.head_dim.is_some_and(|d| d != manifest.head_dim)
        || hf.attn_res_blocks != manifest.attn_res_blocks
        || hf.layer_types != manifest.layer_types
        || hf.recurrent_state_bytes_per_layer.unwrap_or_default()
            != manifest.recurrent_state_bytes_per_layer
    {
        return Err("layout".into());
    }
    Ok((hf, serde_json::from_slice(&bytes)?))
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
            // FP32 execution can require more bytes than quantized storage.
            let fp32 = u64::from(m.num_kv_heads)
                .checked_mul(m.head_dim.into())
                .and_then(|n| n.checked_mul(8 * u64::from(layers.len())))
                .ok_or("kv size")?;
            let spec = json!({
                "model_id": m.model_id, "stage_id": i, "layer_start": layers.start,
                "layer_end": layers.end, "ro_shard_paths": paths[i], "config": decoder,
                "boundary_width": width, "attn_res_blocks": m.attn_res_blocks,
                "state_cap": STATE_CAP, "recurrent_bytes": m.recurrent_state_bytes_per_layer,
                "has_mla": m.has_mla, "heads": heads,
                "kv_heads": m.num_kv_heads, "head_dim": m.head_dim,
                "top_k": m.num_experts_per_tok, "experts": m.num_routed_experts,
                "layer_types": m.layer_types.as_ref().map(|types| &types[layers.start as usize..layers.end as usize]),
                "storage_bytes": m.storage_total_bytes, "active_vram_bytes": m.active_vram_weight_bytes,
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

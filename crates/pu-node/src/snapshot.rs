// Single-span entry to the supervisor's config and verified-copy routines.
use super::{config, copy_file, CheckedDir, File, Stage, Write, STATE_CAP};
use crate::{model::Model, Fallible};
use pu_shards::{verify_shard_entry, LayerRange};
use serde_json::json;
use std::path::{Path, PathBuf};

pub(crate) fn snapshot(
    model: &Model,
    root: &Path,
    span: Option<LayerRange>,
) -> Fallible<Vec<PathBuf>> {
    let src = CheckedDir::open_existing(&model.store)?;
    let mut paths = Vec::new();
    for entry in &model.manifest.shards {
        match (span, entry.layer_range) {
            (None, None) => (),
            (Some(s), Some(r)) if s.start < r.end && r.start < s.end => {
                if r.start < s.start || r.end > s.end {
                    return Err("cut".into());
                }
            }
            _ => continue,
        }
        copy_file(&src, root, &entry.relative_path, entry.total_bytes)?;
        copy_file(
            &src,
            root,
            &entry.chunks_index_path,
            32 * u64::from(entry.n_chunks),
        )?;
        verify_shard_entry(root, &model.manifest, entry)?;
        paths.push(root.join(&entry.relative_path));
    }
    if paths.is_empty() {
        return Err("empty".into());
    }
    Ok(paths)
}

pub(crate) fn settings(model: &Model) -> Fallible<(u32, f64)> {
    let (_, decoder) = config(&model.config, &model.manifest)?;
    Ok((decoder.max_position_embeddings, decoder.rms_norm_eps))
}

pub(crate) fn prepare(model: &Model, root: &Path, layers: LayerRange) -> Fallible<Stage> {
    let m = &model.manifest;
    let (hf, decoder) = config(&model.config, m)?;
    let paths = snapshot(model, root, Some(layers))?;
    let stats = &m.per_layer_stats[layers.start as usize..layers.end as usize];
    let (shape, row) = model.kv_layout()?;
    let spec = json!({
        "model_id":m.model_id, "stage_id":layers.start, "layer_start":layers.start,
        "layer_end":layers.end, "ro_shard_paths":paths, "config":decoder,
        "boundary_width":model.width, "attn_res_blocks":m.attn_res_blocks,
        "state_cap":STATE_CAP, "recurrent_bytes":m.recurrent_state_bytes_per_layer,
        "has_mla":m.has_mla, "heads":hf.num_attention_heads.ok_or("heads")?, "kv_shape":shape,
        "csa_window_size":m.csa_window_size, "kv_heads":m.num_kv_heads, "head_dim":m.head_dim,
        "top_k":m.num_experts_per_tok, "experts":m.num_routed_experts,
        "layer_types":m.layer_types.as_ref().map(|types| &types[layers.start as usize..layers.end as usize]),
        "storage_bytes":stats.iter().map(|s| s.total_bytes).sum::<u64>(),
        "active_vram_bytes":stats.iter().map(|s| s.active_vram_bytes.unwrap_or(s.total_bytes)).sum::<u64>(),
        "engram_bytes":stats.iter().map(|s| s.engram_bytes).sum::<u64>(),
    });
    let bytes = serde_json::to_vec(&spec)?;
    File::create_new(root.join("stage.json"))?.write_all(&bytes)?;
    Ok(Stage {
        root: root.into(),
        layers,
        commitment: blake3::hash(&bytes).as_bytes()[..16].try_into()?,
        bytes_per_row: row.checked_mul(layers.len().into()).ok_or("kv")?,
        fixed_bytes: m.stage_state_bytes(layers, 0)?,
    })
}

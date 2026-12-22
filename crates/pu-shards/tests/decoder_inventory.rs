use std::fs;
use std::path::Path;

use pu_shards::{
    load_manifest_file, reassemble_model, split_model, verify_manifest_file, verify_stage_range,
    HfModelConfig, LayerRange, ModelManifest, ShardError, SplitOptions,
    MAX_SAFETENSORS_HEADER_BYTES,
};
use safetensors::tensor::{serialize, Dtype, SafeTensors, TensorView};
use serde_json::{json, Value};
use tempfile::tempdir;

fn config() -> Value {
    json!({
        "architectures": ["HybridForConditionalGeneration"],
        "model_type": "hybrid",
        "torch_dtype": "bfloat16",
        "vision_config": {"hidden_size": 80, "num_hidden_layers": 3},
        "text_config": {
            "model_type": "hybrid_text", "num_hidden_layers": 2,
            "hidden_size": 4, "vocab_size": 16, "num_attention_heads": 2,
            "num_key_value_heads": 1, "layer_types": ["kda", "csa2"],
            "recurrent_state_bytes_per_layer": 128, "csa_window_size": 5,
            "hyper_connection_streams": 3, "attn_res_blocks": 2,
            "num_experts": 40, "router_top_k": 32, "first_k_dense_replace": 1
        }
    })
}

fn input(root: &Path, cfg: &Value, names: &[&str]) -> SplitOptions {
    fs::write(root.join("config.json"), cfg.to_string()).unwrap();
    let payloads: Vec<_> = names
        .iter()
        .map(|name| blake3::hash(name.as_bytes()))
        .collect();
    let tensors = names.iter().zip(&payloads).map(|(&name, hash)| {
        let (dtype, shape) = if name.ends_with(".scales") {
            (Dtype::F8_E8M0, vec![4, 8])
        } else if name.contains(".experts.") {
            (Dtype::F4, vec![4, 16])
        } else {
            (Dtype::BF16, vec![4, 4])
        };
        (
            name,
            TensorView::new(dtype, shape, hash.as_bytes()).unwrap(),
        )
    });
    fs::write(
        root.join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    SplitOptions::new(
        root,
        root.join("store"),
        vec![
            LayerRange::new(0, 1).unwrap(),
            LayerRange::new(1, 2).unwrap(),
        ],
    )
}

#[test]
fn composite_decoder_preserves_source_names_layout_and_payloads() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = config();
    let names = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.kda.weight",
        "model.language_model.layers.0.engram_tables.keys.weight",
        "model.language_model.layers.1.csa2.indexer.weight",
        "model.language_model.layers.1.mlp.shared_expert_gate.weight",
        "model.language_model.layers.1.mlp.experts.gate_up_proj.weight",
        "model.language_model.layers.1.mlp.experts.gate_up_proj.scales",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ];
    let options = input(root, &cfg, &names);
    let manifest = split_model(&options).unwrap();
    assert_eq!(
        manifest.config_digest,
        blake3::hash(cfg.to_string().as_bytes()).to_hex().as_str()
    );
    assert_eq!(manifest.architecture, "HybridForConditionalGeneration");
    assert_eq!(manifest.num_layers, 2);
    assert_eq!(manifest.hidden_size, 4);
    assert_eq!(manifest.num_experts_per_tok, 32);
    assert_eq!(manifest.num_routed_experts, 40);
    assert_eq!(manifest.state_width_multiplier, 3);
    assert_eq!(manifest.attn_res_blocks, Some(2));
    assert_eq!(manifest.layer_types.as_deref().unwrap(), ["kda", "csa2"]);
    assert_eq!(manifest.csa_window_size, Some(5));
    assert_eq!(manifest.kv_bytes_per_token_per_layer, 8);
    assert_eq!(
        manifest.stage_state_bytes(options.ranges[0], 16).unwrap(),
        256
    );
    assert_eq!(manifest.per_layer_bytes, [64, 128]);
    assert_eq!(manifest.per_layer_stats[0].engram_bytes, 32);
    assert_eq!(manifest.engram_tensor(names[2]).unwrap().byte_len, 32);
    assert_eq!(manifest.per_layer_stats[1].moe_router_bytes, 32);
    assert_eq!(manifest.per_layer_stats[1].moe_routed_bytes, 64);
    assert_eq!(manifest.to_binary_v1().unwrap().0.num_experts_per_tok, 32);
    let path = options.output_dir.join("manifest.json");
    assert_eq!(
        verify_manifest_file(&path).unwrap().verified_tensors,
        names.len()
    );
    assert_eq!(
        verify_stage_range(&path, options.ranges[1])
            .unwrap()
            .verified_tensors,
        4
    );
    let output = root.join("rebuilt.safetensors");
    reassemble_model(&path, &output).unwrap();
    let source = fs::read(root.join("model.safetensors")).unwrap();
    let rebuilt = fs::read(output).unwrap();
    let source = SafeTensors::deserialize(&source).unwrap();
    let rebuilt = SafeTensors::deserialize(&rebuilt).unwrap();
    assert_eq!(source.len(), rebuilt.len());
    for name in names {
        let a = source.tensor(name).unwrap();
        let b = rebuilt.tensor(name).unwrap();
        assert_eq!(a.shape(), b.shape());
        assert_eq!(a.dtype(), b.dtype());
        assert_eq!(a.data(), b.data());
    }
}

#[test]
fn reject_ambiguous_nested_settings_and_invalid_names_before_staging() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let valid = [
        "language_model.model.layers.0.kda.weight",
        "language_model.model.layers.1.mlp.gate.weight",
    ];
    for (pointer, value) in [
        ("/hidden_size", json!(5)),
        ("/num_experts_per_tok", json!(31)),
        ("/n_routed_experts", json!(39)),
        ("/text_config/router_top_k", json!(33)),
        ("/text_config/architectures", json!(vec!["a"; 65])),
        ("/text_config/layer_types", json!(["kda", "x".repeat(4097)])),
        ("/text_config/text_config", json!({})),
        ("/text_config", json!([2, 4, 16])),
    ] {
        let mut cfg = config();
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        cfg.pointer_mut(parent).unwrap()[key] = value;
        let options = input(root, &cfg, &valid);
        assert!(
            HfModelConfig::from_json_bytes(cfg.to_string().as_bytes()).is_err(),
            "{pointer}"
        );
        assert!(split_model(&options).is_err(), "{pointer}");
        assert!(!options.output_dir.exists());
    }
    for bad in [
        "model.visual.layers.0.kda.weight",
        "model.language_model.layers.00.kda.weight",
        "model.language_model.layers.2.kda.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
    ] {
        let options = input(root, &config(), &[bad, valid[1]]);
        assert!(split_model(&options).is_err(), "{bad}");
        assert!(!options.output_dir.exists());
    }
    let options = input(root, &config(), &valid);
    split_model(&options).unwrap();
}

fn rejection_errors(options: &SplitOptions, manifest: &ModelManifest) -> Vec<ShardError> {
    let path = options.output_dir.join("changed.json");
    fs::write(&path, serde_json::to_vec(manifest).unwrap()).unwrap();
    let output = options.output_dir.join("bad.safetensors");
    let errors = vec![
        manifest.to_binary_v1().unwrap_err(),
        load_manifest_file(&path).unwrap_err(),
        verify_manifest_file(&path).unwrap_err(),
        verify_stage_range(&path, options.ranges[0]).unwrap_err(),
        reassemble_model(&path, &output).unwrap_err(),
    ];
    assert!(!output.exists());
    errors
}

#[test]
fn undeclared_expert_pool_cannot_borrow_ids_from_another_layer() {
    let dir = tempdir().unwrap();
    let names = [
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.1.up_proj.weight",
        "model.layers.1.mlp.experts.0.up_proj.weight",
        "model.layers.1.mlp.experts.0.down_proj.weight",
    ];
    let mut cfg =
        json!({"num_hidden_layers": 2, "hidden_size": 4, "vocab_size": 16, "moe_top_k": 2});
    let options = input(dir.path(), &cfg, &names);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg)) if msg.contains("layer 1"))
    );
    assert!(!options.output_dir.exists());
    cfg["moe_top_k"] = json!(1);
    let options = input(dir.path(), &cfg, &names);
    let mut manifest = split_model(&options).unwrap();
    assert_eq!(manifest.per_layer_stats[0].num_routed_experts_present, 2);
    assert_eq!(manifest.per_layer_stats[1].num_routed_experts_present, 1);
    manifest.num_experts_per_tok = 2;
    for err in rejection_errors(&options, &manifest) {
        assert!(matches!(err, ShardError::ManifestValidation(msg) if msg.contains("layer 1")));
    }
}

#[test]
fn stage_rejects_impossible_unselected_shard_sizes_without_opening_files() {
    let dir = tempdir().unwrap();
    let options = input(
        dir.path(),
        &config(),
        &["model.layers.0.kda.weight", "model.layers.1.csa2.weight"],
    );
    let mut manifest = split_model(&options).unwrap();
    // Prove schema rejection wins over a file-open failure in the first shard.
    fs::remove_file(options.output_dir.join(&manifest.shards[0].relative_path)).unwrap();
    let payload = manifest.shards[1].expected_tensors[0].byte_len;
    for bytes in [
        payload - 1,
        payload + 8,
        payload + 9,
        payload + 8 + MAX_SAFETENSORS_HEADER_BYTES + 1,
    ] {
        let shard = &mut manifest.shards[1];
        shard.total_bytes = bytes;
        shard.n_chunks = bytes.div_ceil(u64::from(manifest.chunk_size)) as u32;
        for err in rejection_errors(&options, &manifest) {
            assert!(
                matches!(err, ShardError::TensorListMismatch { shard_id, .. } if shard_id == manifest.shards[1].shard_id)
            );
        }
    }
}

use std::fs;
use std::path::Path;
use std::process::Command;

use pu_shards::{
    load_manifest_file, reassemble_model, split_model, verify_manifest_file, verify_stage_range,
    HfModelConfig, LayerRange, ModelManifest, ShardError, ShardKind, SplitOptions,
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
    let rows = cfg["text_config"]["num_experts"]
        .as_u64()
        .or_else(|| cfg["n_routed_experts"].as_u64())
        .unwrap_or(4) as usize;
    let router = vec![0x3c; rows * 4 * 2];
    let tensors = names.iter().zip(&payloads).map(|(&name, hash)| {
        if name.ends_with(".mlp.gate.weight") {
            return (
                name,
                TensorView::new(Dtype::BF16, vec![rows, 4], &router).unwrap(),
            );
        }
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
        "language_model.model.layers.1.mlp.experts.gate_up_proj.weight",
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
        let options = input(root, &config(), &[bad, valid[1], valid[2]]);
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
fn declared_pool_does_not_supply_missing_experts() {
    let dir = tempdir().unwrap();
    let names = [
        "model.layers.0.mlp.gate.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.layers.0.mlp.experts.0.up_proj.weight",
        "model.layers.0.mlp.experts.0.down_proj.weight",
        "model.layers.0.mlp.shared_experts.down_proj.weight",
        "model.layers.1.mlp.experts.0.up_proj.weight",
        "model.layers.1.mlp.experts.1.up_proj.weight",
    ];
    let mut cfg = json!({
        "num_hidden_layers": 2, "hidden_size": 4, "vocab_size": 16,
        "n_routed_experts": 2, "num_experts_per_tok": 2
    });
    let options = input(dir.path(), &cfg, &names);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
        if msg.contains("observed routed expert count (1) at layer 0"))
    );
    assert!(!options.output_dir.exists());

    // The same on-disk tensors and hashes are sufficient for top-1 only.
    cfg["num_experts_per_tok"] = json!(1);
    let options = input(dir.path(), &cfg, &names);
    let mut manifest = split_model(&options).unwrap();
    assert_eq!(manifest.num_routed_experts, 2);
    assert_eq!(manifest.per_layer_stats[0].num_routed_experts_present, 1);
    verify_manifest_file(&options.output_dir.join("manifest.json")).unwrap();
    manifest.num_experts_per_tok = 2;
    for err in rejection_errors(&options, &manifest) {
        assert!(matches!(err, ShardError::ManifestValidation(msg)
            if msg.contains("observed routed expert count (1) at layer 0")));
    }
}

#[test]
fn supplemental_experts_count_toward_the_same_layers_fanout() {
    let dir = tempdir().unwrap();
    let cfg = json!({
        "num_hidden_layers": 2, "hidden_size": 4, "vocab_size": 16,
        "num_local_experts": 2, "num_experts_per_tok": 2
    });
    let first = "model.layers.0.mlp.experts.0.gate_proj.weight";
    let second = "model.layers.0.mlp.experts.1.gate_proj.weight";
    let dense = "model.layers.1.mlp.up_proj.weight";
    let options = input(dir.path(), &cfg, &[first, second, dense]);
    let mut manifest = split_model(&options).unwrap();
    // Repackage the same payloads as two individually hashed shards. Keep
    // the original per-layer counts, totals and top-2 routing contract.
    let mut single = cfg;
    single["num_experts_per_tok"] = json!(1);
    manifest.shards.remove(0);
    for (label, name) in [("primary", first), ("extra", second)] {
        let mut part = input(dir.path(), &single, &[name, dense]);
        part.output_dir = options.output_dir.join(label);
        let mut shard = split_model(&part).unwrap().shards.remove(0);
        shard.relative_path = format!("{label}/{}", shard.relative_path);
        shard.chunks_index_path = format!("{label}/{}", shard.chunks_index_path);
        if name == second {
            shard.shard_id = "expert_1".into();
            shard.kind = ShardKind::RoutedExpert;
        }
        manifest.shards.push(shard);
    }
    let path = options.output_dir.join("supplemented.json");
    fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    assert_eq!(verify_manifest_file(&path).unwrap().verified_tensors, 3);
    let report = verify_stage_range(&path, options.ranges[0]).unwrap();
    assert_eq!(report.verified_shards, 2);
    assert_eq!(report.verified_tensors, 2);
}

fn reject_split_cli(options: &SplitOptions) {
    let output = Command::new(env!("CARGO_BIN_EXE_pu-shards"))
        .args(["split", "--input"])
        .arg(&options.input_dir)
        .arg("--output")
        .arg(&options.output_dir)
        .args(["--ranges", "0-1"])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid model config"));
    assert!(!options.output_dir.exists());
}

fn verify_cli(path: &Path, valid: bool) {
    for stage in [false, true] {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_pu-shards"));
        cmd.args(["verify", "--manifest"]).arg(path);
        if stage {
            cmd.args(["--stage-range", "0-1"]);
        }
        let output = cmd.output().unwrap();
        assert_eq!(
            output.status.code(),
            Some(if valid { 0 } else { 1 }),
            "{output:?}"
        );
        if !valid {
            assert!(String::from_utf8_lossy(&output.stderr).contains("manifest validation failed"));
        }
    }
}

fn fp16_input(root: &Path, cfg: &Value, matrices: &[(&str, usize, usize)]) -> SplitOptions {
    fp16_weights(
        root,
        cfg,
        matrices
            .iter()
            .map(|&(name, rows, cols)| (name, vec![rows, cols])),
    )
}

fn fp16_weights<'a>(
    root: &Path,
    cfg: &Value,
    weights: impl IntoIterator<Item = (&'a str, Vec<usize>)>,
) -> SplitOptions {
    let tensors = weights.into_iter().map(|(name, shape)| {
        let data = &[0x3c; 2048][..shape.iter().product::<usize>() * 2];
        (name, TensorView::new(Dtype::F16, shape, data).unwrap())
    });
    fs::write(root.join("config.json"), cfg.to_string()).unwrap();
    fs::write(
        root.join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    )
}

#[test]
fn qwen_router_and_shared_expert_cannot_supply_routed_fanout() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = json!({
        "architectures": ["Qwen2MoeForCausalLM"], "num_hidden_layers": 1,
        "hidden_size": 16, "vocab_size": 32, "num_attention_heads": 4,
        "num_experts": 2, "num_experts_per_tok": 2, "torch_dtype": "float16"
    });
    let weights = [
        ("model.layers.0.mlp.gate.weight", 2, 16),
        ("model.layers.0.mlp.shared_expert_gate.weight", 1, 16),
        ("model.layers.0.mlp.shared_expert.gate_proj.weight", 8, 16),
        ("model.layers.0.mlp.shared_expert.up_proj.weight", 8, 16),
        ("model.layers.0.mlp.shared_expert.down_proj.weight", 16, 8),
        ("model.layers.0.mlp.experts.gate_up_proj.scales", 2, 1),
        ("model.layers.0.mlp.experts.gate_up_proj.weight", 32, 16),
    ];
    for count in [1, 5, 6] {
        let options = fp16_input(root, &cfg, &weights[..count]);
        assert!(
            matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
            if msg.contains("observed routed expert count (0) at layer 0"))
        );
        assert!(!options.output_dir.exists());
        reject_split_cli(&options);
    }
    // Publish the same router and shared weights with fanout unspecified.
    // Only the fanout changes in the forged manifest, not the shard or index.
    let mut unspecified = cfg.clone();
    unspecified
        .as_object_mut()
        .unwrap()
        .remove("num_experts_per_tok");
    let options = fp16_input(root, &unspecified, &weights[..5]);
    let mut manifest = split_model(&options).unwrap();
    assert_eq!(manifest.per_layer_stats[0].moe_router_bytes, 96);
    assert_eq!(manifest.per_layer_stats[0].moe_routed_bytes, 0);
    verify_cli(&options.output_dir.join("manifest.json"), true);
    manifest.num_experts_per_tok = 2;
    for err in rejection_errors(&options, &manifest) {
        assert!(matches!(err, ShardError::ManifestValidation(msg)
            if msg.contains("observed routed expert count (0) at layer 0")));
    }
    verify_cli(&options.output_dir.join("changed.json"), false);

    // A fused parameter may live entirely in a supplemental shard. Verify
    // the same fanout and total bytes before and after moving it there.
    let mut fused = fp16_input(root, &cfg, &weights);
    fused.output_dir = root.join("fused");
    let mut complete = split_model(&fused).unwrap();
    verify_cli(&fused.output_dir.join("manifest.json"), true);
    let mut extra = fp16_input(root, &cfg, &weights[5..]);
    extra.output_dir = options.output_dir.join("extra");
    let mut shard = split_model(&extra).unwrap().shards.remove(0);
    shard.kind = ShardKind::RoutedExpert;
    shard.shard_id = "fused_experts".into();
    shard.relative_path = format!("extra/{}", shard.relative_path);
    shard.chunks_index_path = format!("extra/{}", shard.chunks_index_path);
    complete.shards = manifest.shards;
    complete.shards.push(shard);
    let path = options.output_dir.join("supplemented.json");
    fs::write(&path, serde_json::to_vec(&complete).unwrap()).unwrap();
    verify_cli(&path, true);
    assert_eq!(
        verify_stage_range(&path, options.ranges[0])
            .unwrap()
            .verified_shards,
        2
    );
}

fn check_layout_control(options: &SplitOptions, manifest: &ModelManifest) {
    let path = options.output_dir.join("manifest.json");
    verify_cli(&path, true);
    assert_eq!(load_manifest_file(&path).unwrap(), *manifest);
    manifest.to_binary_v1().unwrap().0.pack().unwrap();
    let output = options.output_dir.join("rebuilt.safetensors");
    reassemble_model(&path, &output).unwrap();
    let bytes = fs::read(options.input_dir.join("model.safetensors")).unwrap();
    let expected = SafeTensors::deserialize(&bytes).unwrap();
    let bytes = fs::read(output).unwrap();
    let actual = SafeTensors::deserialize(&bytes).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (name, tensor) in expected.tensors() {
        let rebuilt = actual.tensor(&name).unwrap();
        assert_eq!(rebuilt.dtype(), tensor.dtype());
        assert_eq!(rebuilt.shape(), tensor.shape());
        assert_eq!(rebuilt.data(), tensor.data());
    }
}

fn reject_layout(options: &SplitOptions, manifest: &ModelManifest, reason: &str) {
    let sizing = manifest
        .stage_state_bytes(options.ranges[0], 4096)
        .unwrap_err();
    for err in rejection_errors(options, manifest)
        .into_iter()
        .chain([sizing])
    {
        assert!(
            matches!(&err, ShardError::ManifestValidation(msg) if msg.contains(reason)),
            "{err}"
        );
    }
    verify_cli(&options.output_dir.join("changed.json"), false);
}

#[test]
fn neox_fused_qkv_binds_mha_cache_width_before_publication_and_sizing() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = json!({
        "architectures": ["GPTNeoXForCausalLM"], "model_type": "gpt_neox",
        "num_hidden_layers": 1, "hidden_size": 16, "vocab_size": 32,
        "num_attention_heads": 4, "torch_dtype": "float16"
    });
    let weights = [
        (
            "gpt_neox.layers.0.attention.query_key_value.weight",
            vec![48, 16],
        ),
        ("gpt_neox.layers.0.attention.query_key_value.bias", vec![48]),
        ("gpt_neox.layers.0.attention.dense.weight", vec![16, 16]),
    ];
    for fields in [
        json!({"num_key_value_heads": 1, "head_dim": 4}),
        json!({"num_key_value_heads": 1, "head_dim": 16}),
        json!({"kv_lora_rank": 2, "qk_rope_head_dim": 2}),
    ] {
        let mut bad = cfg.clone();
        bad.as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let opts = fp16_weights(root, &bad, weights.clone());
        assert!(matches!(
            split_model(&opts),
            Err(ShardError::InvalidConfig(_))
        ));
        reject_split_cli(&opts);
    }
    for (i, shape) in [(0, vec![24, 16]), (0, vec![48, 8]), (1, vec![16])] {
        let mut malformed = weights.clone();
        malformed[i].1 = shape;
        let opts = fp16_weights(root, &cfg, malformed);
        assert!(
            matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg.contains("GPT-NeoX QKV"))
        );
        assert!(!opts.output_dir.exists());
    }
    let opts = fp16_weights(root, &cfg, weights);
    let control = split_model(&opts).unwrap();
    assert_eq!((control.num_kv_heads, control.head_dim), (4, 4));
    assert_eq!(control.kv_bytes_per_token_per_layer, 64);
    assert_eq!(
        control.stage_state_bytes(opts.ranges[0], 4096).unwrap(),
        262_144
    );
    check_layout_control(&opts, &control);

    // Neither forged cache tuple changes the descriptors, bytes or digests.
    let mut bad = control.clone();
    bad.num_kv_heads = 1;
    bad.kv_bytes_per_token_per_layer = 16;
    reject_layout(&opts, &bad, "num_kv_heads * head_dim");
    let mut mla = control;
    mla.has_mla = true;
    mla.kv_lora_rank = Some(2);
    mla.qk_rope_head_dim = Some(2);
    mla.kv_bytes_per_token_per_layer = 8;
    reject_layout(&opts, &mla, "GPT-NeoX QKV");
}

fn qwen_config(count: usize) -> Value {
    json!({
        "architectures": ["Qwen3MoeForCausalLM"], "num_hidden_layers": 1,
        "hidden_size": 16, "vocab_size": 32, "num_attention_heads": 4,
        "num_experts": count, "num_experts_per_tok": count, "torch_dtype": "float16"
    })
}

fn qwen_stack(router: usize, up: usize, down: usize) -> [(&'static str, Vec<usize>); 3] {
    [
        ("model.layers.0.mlp.gate.weight", vec![router, 16]),
        ("model.layers.0.mlp.experts.gate_up_proj", vec![up, 32, 16]),
        ("model.layers.0.mlp.experts.down_proj", vec![down, 16, 16]),
    ]
}

#[test]
fn indexed_experts_cannot_supply_missing_router_scores() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let mut cfg = qwen_config(2);
    let mut weights = [
        ("model.layers.0.mlp.gate.weight", 1, 16),
        ("model.layers.0.mlp.experts.0.up_proj.weight", 8, 16),
        ("model.layers.0.mlp.experts.1.up_proj.weight", 8, 16),
    ];
    let opts = fp16_input(root, &cfg, &weights);
    let reason = "num_experts_per_tok (2) exceeds router rows (1) at layer 0";
    assert!(matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg == reason));
    assert!(!opts.output_dir.exists());
    reject_split_cli(&opts);

    // Publish the same bytes at top-1; change only the fanout in the manifest.
    cfg["num_experts_per_tok"] = json!(1);
    let opts = fp16_input(root, &cfg, &weights);
    let mut model = split_model(&opts).unwrap();
    assert_eq!(model.per_layer_stats[0].num_routed_experts_present, 2);
    check_layout_control(&opts, &model);
    model.num_experts_per_tok = 2;
    reject_layout(&opts, &model, reason);

    weights[0].1 = 2;
    let mut opts = fp16_input(root, &qwen_config(2), &weights);
    opts.output_dir = root.join("two-rows");
    let model = split_model(&opts).unwrap();
    assert_eq!(model.to_binary_v1().unwrap().0.num_experts_per_tok, 2);
    check_layout_control(&opts, &model);
}

#[test]
fn mixtral_gate_limits_fanout_independently_of_indexed_experts() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let mut cfg = json!({
        "model_type": "mixtral", "num_hidden_layers": 1, "hidden_size": 16,
        "vocab_size": 32, "num_attention_heads": 4, "num_local_experts": 4,
        "num_experts_per_tok": 4, "torch_dtype": "float16"
    });
    let weights = [
        ("model.layers.0.block_sparse_moe.gate.weight", 2, 16),
        (
            "model.layers.0.block_sparse_moe.shared_expert_gate.weight",
            1,
            16,
        ),
        ("model.layers.0.block_sparse_moe.experts.0.w1.weight", 8, 16),
        ("model.layers.0.block_sparse_moe.experts.1.w1.weight", 8, 16),
        ("model.layers.0.block_sparse_moe.experts.2.w1.weight", 8, 16),
        ("model.layers.0.block_sparse_moe.experts.3.w1.weight", 8, 16),
    ];
    let opts = fp16_input(root, &cfg, &weights);
    let reason = "num_experts_per_tok (4) exceeds router rows (2) at layer 0";
    assert!(matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg == reason));
    reject_split_cli(&opts);

    cfg["num_experts_per_tok"] = json!(2);
    fs::write(root.join("config.json"), cfg.to_string()).unwrap();
    let mut model = split_model(&opts).unwrap();
    assert_eq!(model.per_layer_stats[0].num_routed_experts_present, 4);
    assert_eq!(model.per_layer_stats[0].moe_router_bytes, 96);
    check_layout_control(&opts, &model);
    model.num_experts_per_tok = 4;
    reject_layout(&opts, &model, reason);
}

#[test]
fn mixtral_top_k_requires_selectable_weights_across_shards() {
    for (ids, selectable) in [([6, 7], 0), ([0, 7], 1), ([0, 1], 2)] {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let cfg = json!({
            "model_type": "mixtral", "architectures": ["MixtralForCausalLM"],
            "num_hidden_layers": 1, "hidden_size": 16, "vocab_size": 32,
            "num_attention_heads": 4, "num_key_value_heads": 2,
            "num_local_experts": 8, "num_experts_per_tok": 2, "dtype": "float16"
        });
        let names = ids.map(|id| {
            ["w1", "w2", "w3"]
                .map(|w| format!("model.layers.0.block_sparse_moe.experts.{id}.{w}.weight"))
        });
        let mut weights = vec![("model.layers.0.block_sparse_moe.gate.weight", 2, 16)];
        for [w1, w2, w3] in &names {
            weights.extend([
                (w1.as_str(), 8, 16),
                (w2.as_str(), 16, 8),
                (w3.as_str(), 8, 16),
            ]);
        }
        let opts = fp16_input(root, &cfg, &weights);
        let reason = format!("selectable routed expert count ({selectable}) at layer 0");
        if selectable < 2 {
            assert!(
                matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg))
                if msg.contains(&reason))
            );
            reject_split_cli(&opts);
        }

        // Publish the exact same bytes without a fanout requirement. Change
        // only top-k, so all descriptors, byte counts and hashes still agree.
        let mut unpinned = cfg;
        unpinned
            .as_object_mut()
            .unwrap()
            .remove("num_experts_per_tok");
        if selectable < 2 {
            fs::write(root.join("config.json"), unpinned.to_string()).unwrap();
        }
        let mut model = split_model(&opts).unwrap();
        assert_eq!(model.per_layer_stats[0].num_routed_experts_present, 2);
        check_layout_control(&opts, &model);
        model.num_experts_per_tok = 2;
        if selectable < 2 {
            assert!(model.validate().is_err());
            reject_layout(&opts, &model, &reason);
        }

        // Keep one complete expert with the gate. The second expert lives
        // in an independently hashed supplemental shard, visited first.
        model.shards.clear();
        for (label, part) in [("extra", &weights[4..]), ("primary", &weights[..4])] {
            let mut sub = fp16_input(root, &unpinned, part);
            sub.output_dir = opts.output_dir.join(label);
            let mut shard = split_model(&sub).unwrap().shards.remove(0);
            shard.relative_path = format!("{label}/{}", shard.relative_path);
            shard.chunks_index_path = format!("{label}/{}", shard.chunks_index_path);
            if label == "extra" {
                shard.kind = ShardKind::RoutedExpert;
                shard.shard_id = label.into();
            }
            model.shards.push(shard);
        }
        if selectable < 2 {
            assert!(model.validate().is_err());
            reject_layout(&opts, &model, &reason);
        } else {
            model.validate().unwrap();
            let path = opts.output_dir.join("supplemented.json");
            fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
            verify_cli(&path, true);
            let report = verify_stage_range(&path, opts.ranges[0]).unwrap();
            assert_eq!((report.verified_shards, report.verified_tensors), (2, 7));
            let output = root.join("supplemented.safetensors");
            reassemble_model(&path, &output).unwrap();
            assert_eq!(
                fs::read(output).unwrap(),
                fs::read(opts.output_dir.join("rebuilt.safetensors")).unwrap()
            );
        }
    }
}

#[test]
fn qwen_fused_stack_bounds_fanout_independently_of_declared_pool() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = qwen_config(2);
    for (stack, reason) in [
        (qwen_stack(2, 1, 1), "fused expert count (1)"),
        (qwen_stack(2, 1, 2), "inconsistent fused expert axes"),
        (qwen_stack(2, 2, 1), "inconsistent fused expert axes"),
        (qwen_stack(1, 2, 2), "router rows"),
    ] {
        let opts = fp16_weights(root, &cfg, stack);
        assert!(
            matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg.contains(reason))
        );
        reject_split_cli(&opts);
    }
    let opts = fp16_weights(root, &qwen_config(1), qwen_stack(2, 1, 1));
    assert!(
        matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg.contains("router rows"))
    );
    assert!(!opts.output_dir.exists());
    for count in [1, 2] {
        let mut opts = fp16_weights(root, &qwen_config(count), qwen_stack(count, count, count));
        opts.output_dir = root.join(format!("store-{count}"));
        let mut model = split_model(&opts).unwrap();
        check_layout_control(&opts, &model);
        if count == 1 {
            model.num_routed_experts = 0;
            model.validate().unwrap();
            model.num_experts_per_tok = 2;
            for pool in [2, 0] {
                model.num_routed_experts = pool;
                reject_layout(&opts, &model, "fused expert count (1)");
            }
        } else {
            model.num_experts_per_tok = 1;
            model.num_routed_experts = 1;
            reject_layout(&opts, &model, "exceeds num_routed_experts");
        }
    }
}

#[test]
fn supplemental_fused_axis_must_agree_even_when_totals_and_hashes_match() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let mut cfg = qwen_config(2);
    cfg["num_experts_per_tok"] = json!(1);
    let weights = qwen_stack(2, 2, 2);
    let opts = fp16_weights(root, &cfg, weights.clone());
    let mut manifest = split_model(&opts).unwrap();
    let mut primary = fp16_weights(root, &cfg, weights[..2].iter().cloned());
    primary.output_dir = opts.output_dir.join("primary");
    manifest.shards = split_model(&primary).unwrap().shards;
    let main = &mut manifest.shards[0];
    main.relative_path = format!("primary/{}", main.relative_path);
    main.chunks_index_path = format!("primary/{}", main.chunks_index_path);
    // Both down projections have 512 elements and support top-1 in isolation.
    for (label, shape) in [("valid", vec![2, 16, 16]), ("mismatch", vec![1, 16, 32])] {
        let mut extra = fp16_weights(root, &cfg, [(weights[2].0, shape)]);
        extra.output_dir = opts.output_dir.join(label);
        let mut shard = split_model(&extra).unwrap().shards.remove(0);
        shard.kind = ShardKind::RoutedExpert;
        shard.shard_id = "down".into();
        shard.relative_path = format!("{label}/{}", shard.relative_path);
        shard.chunks_index_path = format!("{label}/{}", shard.chunks_index_path);
        let mut supplemented = manifest.clone();
        supplemented.shards.push(shard);
        if label == "valid" {
            let path = opts.output_dir.join("supplemented.json");
            fs::write(&path, serde_json::to_vec(&supplemented).unwrap()).unwrap();
            assert_eq!(verify_manifest_file(&path).unwrap().verified_tensors, 3);
            assert_eq!(
                verify_stage_range(&path, opts.ranges[0])
                    .unwrap()
                    .verified_shards,
                2
            );
        } else {
            reject_layout(&opts, &supplemented, "inconsistent fused expert axes");
            supplemented.shards.reverse();
            reject_layout(&opts, &supplemented, "inconsistent fused expert axes");
        }
    }
}

#[test]
fn llama_default_heads_match_explicit_mha_and_require_consistent_projections() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let defaults = json!({
        "model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 1,
        "hidden_size": 128, "intermediate_size": 64, "vocab_size": 32, "dtype": "float32"
    });
    let mut opts = SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    );
    let write_weights = |kv_width| {
        let matrices = [
            ("model.embed_tokens.weight", vec![32, 128]),
            ("model.layers.0.self_attn.q_proj.weight", vec![128, 128]),
            (
                "model.layers.0.self_attn.k_proj.weight",
                vec![kv_width, 128],
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                vec![kv_width, 128],
            ),
            ("model.layers.0.self_attn.o_proj.weight", vec![128, 128]),
            ("model.layers.0.mlp.gate_proj.weight", vec![64, 128]),
            ("model.layers.0.mlp.up_proj.weight", vec![64, 128]),
            ("model.layers.0.mlp.down_proj.weight", vec![128, 64]),
            ("model.layers.0.input_layernorm.weight", vec![128]),
            ("model.layers.0.post_attention_layernorm.weight", vec![128]),
            ("model.norm.weight", vec![128]),
            ("lm_head.weight", vec![32, 128]),
        ];
        let data = (0..128 * 128)
            .flat_map(|x| (x as f32).to_le_bytes())
            .collect::<Vec<_>>();
        let tensors = matrices.into_iter().map(|(name, shape)| {
            let bytes = shape.iter().product::<usize>() * 4;
            (
                name,
                TensorView::new(Dtype::F32, shape, &data[..bytes]).unwrap(),
            )
        });
        fs::write(
            root.join("model.safetensors"),
            serialize(tensors, None).unwrap(),
        )
        .unwrap();
    };
    write_weights(64);
    fs::write(root.join("config.json"), defaults.to_string()).unwrap();
    reject_split_cli(&opts);
    write_weights(128);
    let mut unknown = defaults.clone();
    unknown["model_type"] = json!("custom_llama");
    unknown["architectures"] = json!(["CustomLlamaForCausalLM"]);
    fs::write(root.join("config.json"), unknown.to_string()).unwrap();
    reject_split_cli(&opts);

    fs::write(root.join("config.json"), defaults.to_string()).unwrap();
    let inferred = split_model(&opts).unwrap();
    check_layout_control(&opts, &inferred);
    let mut explicit = defaults;
    explicit["num_attention_heads"] = json!(32);
    explicit["num_key_value_heads"] = json!(32);
    explicit["head_dim"] = json!(4);
    fs::write(root.join("config.json"), explicit.to_string()).unwrap();
    opts.output_dir = root.join("explicit");
    let control = split_model(&opts).unwrap();
    check_layout_control(&opts, &control);
    assert_eq!(inferred.shards, control.shards);
    for model in [&inferred, &control] {
        assert_eq!((model.num_kv_heads, model.head_dim), (32, 4));
        assert_eq!(model.kv_bytes_per_token_per_layer, 1024);
        assert_eq!(
            model.stage_state_bytes(opts.ranges[0], 4096).unwrap(),
            4_194_304
        );
    }
}

#[test]
fn hf_default_head_layouts_match_explicit_checkpoints() {
    // (model type, architecture, queries, KV heads, head dim, FP32 KV bytes).
    // The last case omits only head_dim: hidden_size / queries is 32, not 128.
    for (kind, arch, queries, kv, dim, bytes) in [
        ("qwen2", "Qwen2ForCausalLM", 32, 32, 4, 1024),
        ("qwen3", "Qwen3ForCausalLM", 32, 32, 128, 32768),
        ("mistral", "MistralForCausalLM", 32, 8, 4, 256),
        ("mixtral", "MixtralForCausalLM", 32, 8, 4, 256),
        ("gpt_neox", "GPTNeoXForCausalLM", 64, 64, 2, 1024),
        ("qwen3", "Qwen3ForCausalLM", 4, 2, 128, 2048),
    ] {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let mut cfg = json!({
            "model_type": kind, "architectures": [arch], "num_hidden_layers": 1,
            "hidden_size": 128, "vocab_size": 32, "dtype": "float32"
        });
        if queries == 4 {
            cfg["num_attention_heads"] = json!(queries);
            cfg["num_key_value_heads"] = json!(kv);
        }
        let matrices = if kind == "gpt_neox" {
            vec![(
                "gpt_neox.layers.0.attention.query_key_value.weight",
                [384, 128],
            )]
        } else {
            vec![
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    [queries * dim, 128],
                ),
                ("model.layers.0.self_attn.k_proj.weight", [kv * dim, 128]),
                ("model.layers.0.self_attn.v_proj.weight", [kv * dim, 128]),
                (
                    "model.layers.0.self_attn.o_proj.weight",
                    [128, queries * dim],
                ),
            ]
        };
        let payloads: Vec<Vec<u8>> = matrices
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| {
                (0..shape.iter().product::<usize>())
                    .flat_map(|x| ((x * 4 + i) as f32).to_le_bytes())
                    .collect()
            })
            .collect();
        let tensors = matrices
            .iter()
            .zip(&payloads)
            .map(|(&(name, shape), data)| {
                (
                    name,
                    TensorView::new(Dtype::F32, shape.to_vec(), data).unwrap(),
                )
            });
        fs::write(
            root.join("model.safetensors"),
            serialize(tensors, None).unwrap(),
        )
        .unwrap();
        let mut opts = SplitOptions::new(
            root,
            root.join("default"),
            vec![LayerRange::new(0, 1).unwrap()],
        );
        let config = root.join("config.json");
        fs::write(&config, cfg.to_string()).unwrap();
        let inferred = split_model(&opts).unwrap();
        check_layout_control(&opts, &inferred);
        cfg["num_attention_heads"] = json!(queries);
        cfg["num_key_value_heads"] = json!(kv);
        cfg["head_dim"] = json!(dim);
        opts.output_dir = root.join("explicit");
        fs::write(&config, cfg.to_string()).unwrap();
        let explicit = split_model(&opts).unwrap();
        check_layout_control(&opts, &explicit);
        assert_eq!(inferred.shards, explicit.shards);
        for model in [&inferred, &explicit] {
            assert_eq!(
                (model.num_kv_heads, model.head_dim),
                (kv as u32, dim as u32)
            );
            assert_eq!(model.kv_bytes_per_token_per_layer, bytes);
            assert_eq!(
                model.stage_state_bytes(opts.ranges[0], 10).unwrap(),
                10 * bytes
            );
        }
        // Explicit contradictions must not be repaired using a default.
        cfg["head_dim"] = json!(dim / 2);
        fs::write(&config, cfg.to_string()).unwrap();
        opts.output_dir = root.join("bad");
        reject_split_cli(&opts);
    }
}

#[test]
fn llama_gqa_cache_reservation_is_bound_to_both_projection_widths() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = json!({
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 1, "hidden_size": 16,
        "vocab_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 4, "torch_dtype": "float16"
    });
    let weights = [
        ("model.layers.0.self_attn.k_proj.weight", 8, 16),
        ("model.layers.0.self_attn.v_proj.weight", 8, 16),
    ];
    let mut wrong = cfg.clone();
    wrong["num_key_value_heads"] = json!(1);
    for matrices in [&weights[..], &weights[..1], &weights[1..]] {
        let options = fp16_input(root, &wrong, matrices);
        assert!(
            matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
            if msg.contains("num_kv_heads * head_dim"))
        );
        assert!(!options.output_dir.exists());
        reject_split_cli(&options);
    }
    let mut ambiguous = cfg.clone();
    for key in ["num_attention_heads", "num_key_value_heads", "head_dim"] {
        ambiguous.as_object_mut().unwrap().remove(key);
    }
    let options = fp16_input(root, &ambiguous, &weights);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
        if msg.contains("ambiguous head_dim"))
    );
    assert!(!options.output_dir.exists());

    let options = fp16_input(root, &cfg, &weights);
    let mut control = split_model(&options).unwrap();
    assert_eq!(control.kv_bytes_per_token_per_layer, 32);
    assert_eq!(
        control.stage_state_bytes(options.ranges[0], 4096).unwrap(),
        131_072
    );
    verify_cli(&options.output_dir.join("manifest.json"), true);
    // Resolve each missing operand only when the other follows from config.
    for key in ["num_attention_heads", "num_key_value_heads", "head_dim"] {
        let mut inferred = ambiguous.clone();
        inferred[key] = cfg[key].clone();
        let mut opts = fp16_input(root, &inferred, &weights);
        opts.output_dir = root.join(key);
        let model = split_model(&opts).unwrap();
        assert_eq!(model.shards, control.shards);
        assert_eq!((model.num_kv_heads, model.head_dim), (2, 4));
        assert_eq!(model.kv_bytes_per_token_per_layer, 32);
        verify_cli(&opts.output_dir.join("manifest.json"), true);
    }
    control.num_kv_heads = 1;
    control.kv_bytes_per_token_per_layer = 16;
    assert!(control.stage_state_bytes(options.ranges[0], 4096).is_err());
    for err in rejection_errors(&options, &control) {
        assert!(matches!(err, ShardError::ManifestValidation(msg)
            if msg.contains("num_kv_heads * head_dim")));
    }
    verify_cli(&options.output_dir.join("changed.json"), false);
}

#[test]
fn native_fp8_kv_weights_bind_the_fp16_cache_reservation() {
    for dtype in [Dtype::F8_E4M3, Dtype::F8_E5M2] {
        let dir = tempdir().unwrap();
        let root = dir.path();
        let opts = SplitOptions::new(
            root,
            root.join("store"),
            vec![LayerRange::new(0, 1).unwrap()],
        );
        let mut cfg = json!({
            "model_type": "llama", "num_hidden_layers": 1, "hidden_size": 16,
            "vocab_size": 32, "num_attention_heads": 4, "num_key_value_heads": 1,
            "head_dim": 4, "torch_dtype": "float16"
        });
        let weights = [
            (
                "model.layers.0.self_attn.k_proj.weight",
                TensorView::new(dtype, vec![8, 16], &[1; 128]).unwrap(),
            ),
            (
                "model.layers.0.self_attn.v_proj.weight",
                TensorView::new(dtype, vec![8, 16], &[2; 128]).unwrap(),
            ),
        ];
        fs::write(
            root.join("model.safetensors"),
            serialize(weights, None).unwrap(),
        )
        .unwrap();
        fs::write(root.join("config.json"), cfg.to_string()).unwrap();
        let reason = "num_kv_heads * head_dim";
        assert!(
            matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg.contains(reason))
        );
        assert!(!opts.output_dir.exists());
        reject_split_cli(&opts);

        cfg["num_key_value_heads"] = json!(2);
        fs::write(root.join("config.json"), cfg.to_string()).unwrap();
        let mut model = split_model(&opts).unwrap();
        assert_eq!(
            model.to_binary_v1().unwrap().0.kv_bytes_per_token_per_layer,
            32
        );
        assert_eq!(
            model.stage_state_bytes(opts.ranges[0], 4096).unwrap(),
            131_072
        );
        check_layout_control(&opts, &model);

        model.num_kv_heads = 1;
        model.kv_bytes_per_token_per_layer = 16;
        reject_layout(&opts, &model, reason);
    }
}

#[test]
fn native_fp8_mla_and_neox_projections_bind_cache_width() {
    for dtype in [Dtype::F8_E4M3, Dtype::F8_E5M2] {
        for mla in [true, false] {
            let dir = tempdir().unwrap();
            let root = dir.path();
            let opts = SplitOptions::new(
                root,
                root.join("store"),
                vec![LayerRange::new(0, 1).unwrap()],
            );
            let mut cfg = json!({
                "num_hidden_layers": 1, "hidden_size": 16, "vocab_size": 32,
                "num_attention_heads": 4, "torch_dtype": "float16"
            });
            let mut weights = Vec::new();
            let (field, invalid, correct, kv_bytes, reason) = if mla {
                cfg["model_type"] = json!("deepseek_v2");
                cfg["kv_lora_rank"] = json!(512);
                weights.push((
                    "model.layers.0.self_attn.kv_a_layernorm.weight",
                    TensorView::new(Dtype::F16, vec![512], &[1; 1024]).unwrap(),
                ));
                weights.push((
                    "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
                    TensorView::new(dtype, vec![576, 16], &[2; 576 * 16]).unwrap(),
                ));
                ("qk_rope_head_dim", 0, 64, 1152, "qk_rope_head_dim")
            } else {
                cfg["model_type"] = json!("gpt_neox");
                weights.push((
                    "gpt_neox.layers.0.attention.query_key_value.weight",
                    TensorView::new(dtype, vec![48, 16], &[3; 48 * 16]).unwrap(),
                ));
                ("num_key_value_heads", 1, 4, 64, "num_kv_heads * head_dim")
            };
            fs::write(
                root.join("model.safetensors"),
                serialize(weights, None).unwrap(),
            )
            .unwrap();
            cfg[field] = json!(invalid);
            fs::write(root.join("config.json"), cfg.to_string()).unwrap();
            assert!(
                matches!(split_model(&opts), Err(ShardError::InvalidConfig(msg)) if msg.contains(reason))
            );
            reject_split_cli(&opts);
            cfg[field] = json!(correct);
            fs::write(root.join("config.json"), cfg.to_string()).unwrap();
            let mut manifest = split_model(&opts).unwrap();
            assert_eq!(manifest.kv_bytes_per_token_per_layer, kv_bytes);
            assert_eq!(
                manifest.stage_state_bytes(opts.ranges[0], 4096).unwrap(),
                kv_bytes * 4096
            );
            check_layout_control(&opts, &manifest);
            if mla {
                manifest.qk_rope_head_dim = Some(0);
                manifest.kv_bytes_per_token_per_layer = 1024;
            } else {
                manifest.num_kv_heads = 1;
                manifest.kv_bytes_per_token_per_layer = 16;
            }
            reject_layout(&opts, &manifest, reason);
        }
    }
}

#[test]
fn mla_declaration_cannot_hide_separate_llama_kv_projections() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let cfg = json!({
        "model_type": "llama", "num_hidden_layers": 1, "hidden_size": 16,
        "vocab_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 4, "torch_dtype": "float16"
    });
    let weights = [
        ("model.layers.0.self_attn.k_proj.weight", 8, 16),
        ("model.layers.0.self_attn.v_proj.weight", 8, 16),
    ];
    let mut mixed = cfg.clone();
    mixed["kv_lora_rank"] = json!(1);
    mixed["qk_rope_head_dim"] = json!(1);
    for matrices in [&weights[..], &weights[..1], &weights[1..]] {
        let options = fp16_input(root, &mixed, matrices);
        assert!(
            matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
            if msg.contains("separate K/V projections"))
        );
        reject_split_cli(&options);
        assert!(!options.output_dir.exists());
    }

    let options = fp16_input(root, &cfg, &weights);
    let mut forged = split_model(&options).unwrap();
    let range = options.ranges[0];
    assert_eq!(forged.stage_state_bytes(range, 4096).unwrap(), 131_072);
    verify_cli(&options.output_dir.join("manifest.json"), true);
    // Change only the cache tuple, leaving all descriptors and digests intact.
    forged.has_mla = true;
    forged.kv_lora_rank = Some(1);
    forged.qk_rope_head_dim = Some(1);
    forged.kv_bytes_per_token_per_layer = 4;
    let sizing_error = forged.stage_state_bytes(range, 4096).unwrap_err();
    for err in rejection_errors(&options, &forged)
        .into_iter()
        .chain([sizing_error])
    {
        assert!(matches!(err, ShardError::ManifestValidation(msg)
            if msg.contains("separate K/V projections")));
    }
    verify_cli(&options.output_dir.join("changed.json"), false);
}

#[test]
fn mla_projection_resolves_omitted_width_and_binds_verified_capacity() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let mut cfg = json!({
        "model_type": "deepseek", "num_hidden_layers": 1, "hidden_size": 16,
        "vocab_size": 32, "num_attention_heads": 4, "torch_dtype": "float16",
        "kv_lora_rank": 512
    });
    let options = SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    );
    let weights = [
        (
            "model.layers.0.self_attn.kv_a_layernorm.weight",
            TensorView::new(Dtype::F16, vec![512], &[1; 1024]).unwrap(),
        ),
        (
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            TensorView::new(Dtype::F16, vec![576, 16], &[2; 576 * 16 * 2]).unwrap(),
        ),
    ];
    let set_source = |cfg: &Value, count: usize| {
        fs::write(root.join("config.json"), cfg.to_string()).unwrap();
        fs::write(
            root.join("model.safetensors"),
            serialize(weights.iter().take(count).cloned(), None).unwrap(),
        )
        .unwrap();
    };
    // The norm establishes rank only, not the width of the RoPE component.
    set_source(&cfg, 1);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
        if msg.contains("qk_rope_head_dim"))
    );
    assert!(!options.output_dir.exists());
    let mut missing_rank = cfg.clone();
    missing_rank.as_object_mut().unwrap().remove("kv_lora_rank");
    missing_rank["qk_rope_head_dim"] = json!(64);
    set_source(&missing_rank, 2);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
        if msg.contains("kv_lora_rank"))
    );
    assert!(!options.output_dir.exists());
    for bad in [0, 32, 128] {
        let mut contradictory = cfg.clone();
        contradictory["qk_rope_head_dim"] = json!(bad);
        set_source(&contradictory, 2);
        assert!(
            matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
            if msg.contains("qk_rope_head_dim"))
        );
        assert!(!options.output_dir.exists());
    }

    set_source(&cfg, 2);
    let inferred = split_model(&options).unwrap();
    cfg["qk_rope_head_dim"] = json!(64);
    set_source(&cfg, 2);
    let mut explicit = options.clone();
    explicit.output_dir = root.join("explicit");
    let control = split_model(&explicit).unwrap();
    assert_eq!(inferred.shards, control.shards);
    for (opts, manifest) in [(&options, &inferred), (&explicit, &control)] {
        let path = opts.output_dir.join("manifest.json");
        assert_eq!(manifest.qk_rope_head_dim, Some(64));
        assert_eq!(manifest.kv_bytes_per_token_per_layer, 1_152);
        assert_eq!(
            manifest.stage_state_bytes(opts.ranges[0], 4096).unwrap(),
            4_718_592
        );
        assert_eq!(verify_manifest_file(&path).unwrap().verified_tensors, 2);
        verify_stage_range(&path, opts.ranges[0]).unwrap();
    }
    // Replacing the MLA reservation with a smaller GQA reservation must
    // also fail even if the GQA arithmetic is internally consistent.
    let mut disguised = inferred.clone();
    disguised.has_mla = false;
    disguised.kv_lora_rank = None;
    disguised.qk_rope_head_dim = None;
    disguised.kv_bytes_per_token_per_layer = 2 * 4 * 4 * 2;
    for err in rejection_errors(&options, &disguised) {
        assert!(matches!(err, ShardError::ManifestValidation(msg) if msg.contains("kv_lora_rank")));
    }
    // Both forged tuples pass the arithmetic check, but not the weight shapes.
    for (rank, rope) in [(512, 0), (480, 96)] {
        let mut bad = inferred.clone();
        bad.kv_lora_rank = Some(rank);
        bad.qk_rope_head_dim = Some(rope);
        bad.kv_bytes_per_token_per_layer = u64::from(rank + rope) * 2;
        for err in rejection_errors(&options, &bad) {
            assert!(matches!(err, ShardError::ManifestValidation(msg) if msg.contains("kv_a_")));
        }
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

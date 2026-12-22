use std::fs;

use pu_shards::{
    decode_chunks_index, load_manifest_file, proof_for_chunk, reassemble_model, split_model,
    validate_safe_rel_path, verify_manifest_dir, verify_stage_range, HfModelConfig, LayerRange,
    ShardError, SplitOptions,
};
use safetensors::tensor::{serialize, Dtype, SafeTensors, TensorView};
use serde_json::json;
use tempfile::tempdir;

// Use the upstream writer, including its own dtype-dependent payload order.
fn hybrid_input() -> (tempfile::TempDir, SplitOptions) {
    let root = tempdir().unwrap();
    let config = json!({
        "model_type": "hybrid_text", "num_hidden_layers": 4, "hidden_size": 12,
        "num_attention_heads": 3, "num_key_value_heads": 1, "vocab_size": 96,
        "dtype": "bfloat16", "state_width_multiplier": 5, "attn_res_blocks": 3,
        "layer_types": ["linear_attention", "mla", "csa2_attention", "hybrid"],
        "kv_lora_rank": 6, "qk_rope_head_dim": 2,
        "recurrent_state_bytes_per_layer": 192, "csa_window_size": 7,
        "num_experts": 48, "router_top_k": 32,
        "top_k": 50
    });
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let tensors = [
        (
            "model.layers.0.linear_attn.weight",
            TensorView::new(Dtype::BF16, vec![12, 12], &[1; 288]).unwrap(),
        ),
        (
            "model.layers.1.mla.kv_proj.weight",
            TensorView::new(Dtype::F8_E4M3, vec![8, 12], &[2; 96]).unwrap(),
        ),
        (
            "model.layers.2.csa2.indexer.weight",
            TensorView::new(Dtype::F32, vec![12], &[3; 48]).unwrap(),
        ),
        (
            "model.layers.3.mlp.experts.up_proj.weight",
            TensorView::new(Dtype::F4, vec![48, 12, 12], &[4; 3456]).unwrap(),
        ),
        (
            "model.layers.3.mlp.experts.up_proj.scales",
            TensorView::new(Dtype::F8_E8M0, vec![48, 12, 1], &[5; 576]).unwrap(),
        ),
    ];
    fs::write(
        root.path().join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    let mut options = SplitOptions::new(
        root.path(),
        root.path().join("store"),
        vec![LayerRange::new(0, 4).unwrap()],
    );
    options.chunk_size = 1024;
    (root, options)
}

#[test]
fn upstream_hybrid_schedule_roundtrips_without_implicit_discounts() {
    let (root, options) = hybrid_input();
    let manifest = split_model(&options).unwrap();
    let path = options.output_dir.join("manifest.json");
    let loaded = load_manifest_file(&path).unwrap();
    assert_eq!(loaded, manifest);
    assert_eq!(loaded.num_routed_experts, 48);
    assert_eq!(loaded.num_experts_per_tok, 32);
    assert_eq!(loaded.state_width_multiplier, 5);
    assert_eq!(loaded.attn_res_blocks, Some(3));
    assert_eq!(loaded.kv_bytes_per_token_per_layer, 16);
    assert_eq!(loaded.per_layer_stats[2].attention_bytes, 48);
    assert_eq!(loaded.per_layer_stats[3].moe_routed_bytes, 3456 + 576);
    let all = options.ranges[0];
    assert_eq!(
        loaded.layer_types.as_deref().unwrap(),
        ["linear_attention", "mla", "csa2_attention", "hybrid"]
    );
    assert_eq!(loaded.csa_window_size, Some(7));
    assert_eq!(loaded.recurrent_state_bytes_per_layer, 192);
    assert_eq!(
        loaded.stage_state_bytes(all, 10).unwrap(),
        4 * (192 + 10 * 16)
    );
    assert!(matches!(
        loaded.stage_state_bytes(LayerRange::new(0, 1).unwrap(), u64::MAX),
        Err(ShardError::ArithmeticOverflow(_))
    ));
    assert_eq!(
        loaded
            .stage_state_bytes(LayerRange::new(1, 3).unwrap(), 4)
            .unwrap(),
        2 * (192 + 4 * 16)
    );
    assert!(loaded
        .stage_state_bytes(LayerRange::new(2, 5).unwrap(), 10)
        .is_err());
    assert!(matches!(
        loaded.stage_state_bytes(all, u64::MAX),
        Err(ShardError::ArithmeticOverflow(_))
    ));
    verify_manifest_dir(&options.output_dir).unwrap();
    let out = root.path().join("output.safetensors");
    reassemble_model(&path, &out).unwrap();
    let original = fs::read(root.path().join("model.safetensors")).unwrap();
    let rebuilt = fs::read(out).unwrap();
    let input = SafeTensors::deserialize(&original).unwrap();
    let output = SafeTensors::deserialize(&rebuilt).unwrap();
    assert_eq!(input.len(), output.len());
    for (name, expected) in input.tensors() {
        let actual = output.tensor(&name).unwrap();
        assert_eq!(actual.shape(), expected.shape());
        assert_eq!(actual.dtype(), expected.dtype());
        assert_eq!(actual.data(), expected.data());
    }
}

#[test]
fn verified_llama_weights_cannot_lose_kv_to_a_forged_schedule() {
    let root = tempdir().unwrap();
    let config = json!({
        "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 2, "hidden_size": 4,
        "vocab_size": 16, "torch_dtype": "float32"
    });
    fs::write(root.path().join("config.json"), config.to_string()).unwrap();
    let tensors = ["q", "k", "v", "o"].map(|proj| {
        (
            format!("model.layers.0.self_attn.{proj}_proj.weight"),
            TensorView::new(Dtype::F32, vec![4, 4], &[1; 64]).unwrap(),
        )
    });
    fs::write(
        root.path().join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    let range = LayerRange::new(0, 1).unwrap();
    let options = SplitOptions::new(root.path(), root.path().join("store"), vec![range]);
    let original = split_model(&options).unwrap();
    assert_eq!(original.kv_bytes_per_token_per_layer, 32);
    assert_eq!(original.stage_state_bytes(range, 4096).unwrap(), 131_072);
    let path = options.output_dir.join("changed.json");
    for (kind, fixed, window) in [
        ("linear_attention", 1, None),
        ("kda", 1, None),
        ("csa2_attention", 0, Some(1)),
        ("sliding_attention", 0, Some(1)),
    ] {
        let mut changed = original.clone();
        changed.layer_types = Some(vec![kind.into()]);
        changed.recurrent_state_bytes_per_layer = fixed;
        changed.csa_window_size = window;
        fs::write(&path, serde_json::to_vec(&changed).unwrap()).unwrap();
        assert_eq!(
            verify_stage_range(&path, range).unwrap().verified_tensors,
            4
        );
        let loaded = load_manifest_file(&path).unwrap();
        assert_eq!(loaded.shards, original.shards);
        assert_eq!(loaded.config_digest, original.config_digest);
        assert_eq!(
            loaded.stage_state_bytes(range, 4096).unwrap(),
            131_072 + fixed
        );
    }
}

#[test]
fn reject_invalid_schedules_and_never_guess_unknown_reservations() {
    let (_root, options) = hybrid_input();
    let mut model = split_model(&options).unwrap();
    let range = options.ranges[0];
    let path = options.output_dir.join("bad.json");
    for types in [
        json!(["kda"]),
        json!(["kda", "", "kda", "mla"]),
        json!(["kda", "mla", "kda", "x".repeat(4097)]),
        json!(null),
    ] {
        let mut value = serde_json::to_value(&model).unwrap();
        value["layer_types"] = types;
        fs::write(&path, value.to_string()).unwrap();
        assert!(verify_stage_range(&path, range).is_err());
    }
    model.layer_types.as_mut().unwrap()[0] = "future_linear_variant".into();
    model.validate().unwrap();
    assert!(model.stage_state_bytes(range, 2).is_err());
    model.layer_types.as_mut().unwrap()[0] = "kda".into();
    model.recurrent_state_bytes_per_layer = 0;
    assert!(model.stage_state_bytes(range, 2).is_err());
    model.layer_types = None;
    assert_eq!(model.stage_state_bytes(range, 2).unwrap(), 4 * 2 * 16);
}

#[test]
fn fetched_proof_is_bound_to_the_request_and_pinned_tree_width() {
    let (_root, options) = hybrid_input();
    let model = split_model(&options).unwrap();
    let entry = &model.shards[0];
    let index = options.output_dir.join(&entry.chunks_index_path);
    let leaves = decode_chunks_index(&fs::read(&index).unwrap(), entry.n_chunks, &index).unwrap();
    let data = fs::read(options.output_dir.join(&entry.relative_path)).unwrap();
    assert!(entry.n_chunks > 4 && entry.n_chunks < 8);
    for (i, chunk) in data.chunks(model.chunk_size as usize).enumerate() {
        let i = i as u32;
        let proof = proof_for_chunk(&leaves, i).unwrap();
        entry
            .verify_chunk(model.chunk_size, i, chunk, &proof)
            .unwrap();
        assert!(entry
            .verify_chunk(model.chunk_size, i + 1, chunk, &proof)
            .is_err());
        assert!(entry
            .verify_chunk(model.chunk_size, i, &chunk[1..], &proof)
            .is_err());
    }
    // The first leaf has three siblings for any width in 5..=8.
    let mut proof = proof_for_chunk(&leaves, 0).unwrap();
    proof.total_chunks = 8;
    assert!(entry
        .verify_chunk(model.chunk_size, 0, &data[..1024], &proof)
        .is_err());
}

#[test]
fn reject_ambiguous_expert_pools_and_oversized_router_fanout() {
    for extra in [
        json!({"n_routed_experts": 64}),
        json!({"num_local_experts": 0}),
        json!({"moe_top_k": 33}),
        json!({"router_top_k": 0}),
    ] {
        let mut cfg =
            json!({"num_hidden_layers":1, "hidden_size":12, "vocab_size":96, "num_experts":48});
        cfg.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert!(HfModelConfig::from_json_bytes(cfg.to_string().as_bytes()).is_err());
    }
}

#[test]
fn cli_never_prints_manifest_identifiers_or_terminal_controls() {
    let (_root, mut options) = hybrid_input();
    options.model_id = Some("PRIVATE_MARKER\n\x1b[2J".into());
    let mut model = split_model(&options).unwrap();
    let path = options.output_dir.join("manifest.json");
    let verify = |path: &std::path::Path| {
        std::process::Command::new(env!("CARGO_BIN_EXE_pu-shards"))
            .args(["verify", "--manifest"])
            .arg(path)
            .output()
            .unwrap()
    };
    let ok = verify(&path);
    assert!(ok.status.success());
    assert!(ok.stderr.is_empty());
    let stdout = String::from_utf8(ok.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 1);
    assert!(!stdout.contains("PRIVATE_MARKER"));
    let bad_path = options.output_dir.join("PRIVATE_MARKER.json");
    model.shards[0].shard_id = "PRIVATE_MARKER\n\x1b[2J".into();
    fs::write(&bad_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let shard = options.output_dir.join(&model.shards[0].relative_path);
    let mut bytes = fs::read(&shard).unwrap();
    let mut permissions = fs::metadata(&shard).unwrap().permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(0o600);
    }
    fs::set_permissions(&shard, permissions).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&shard, bytes).unwrap();
    let corrupt = verify(&bad_path);
    assert_eq!(corrupt.status.code(), Some(1));
    assert!(corrupt.stdout.is_empty());
    let stderr = String::from_utf8(corrupt.stderr).unwrap();
    assert_eq!(
        stderr,
        format!(
            "pu-shards error: chunk hash mismatch: chunk {}\n",
            model.shards[0].n_chunks - 1
        )
    );
    assert!(!stderr.contains("PRIVATE_MARKER"));
    model.shards[0].relative_path = "PRIVATE_MARKER\n\x1b[2J.safetensors".into();
    fs::write(&bad_path, serde_json::to_vec(&model).unwrap()).unwrap();
    let bad = verify(&bad_path);
    assert_eq!(bad.status.code(), Some(1));
    let stderr = String::from_utf8(bad.stderr).unwrap();
    assert!(bad.stdout.is_empty());
    assert!(stderr.contains("unsafe relative path"));
    assert!(!stderr.contains("PRIVATE_MARKER"));
    assert_eq!(stderr.lines().count(), 1);
    assert!(!stderr.contains('\x1b'));
    for args in [
        vec!["verify", "--manifest", "PRIVATE_MARKER"],
        vec![
            "verify",
            "--manifest",
            "x",
            "--stage-range",
            "PRIVATE_MARKER",
        ],
        vec!["split", "--chunk-size", "PRIVATE_MARKER"],
        vec!["--PRIVATE_MARKER"],
    ] {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_pu-shards"))
            .args(args)
            .current_dir(options.output_dir.as_path())
            .output()
            .unwrap();
        assert!(!result.status.success());
        assert!(result.stdout.is_empty());
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(stderr.lines().count(), 1);
        assert!(stderr.len() < 128 && !stderr.contains("PRIVATE_MARKER"));
    }
}

#[test]
fn reject_disguised_device_names_and_non_safetensors_index_paths() {
    for path in [
        "sub/Con .safetensors",
        "COM¹.idx",
        "lpt³.safetensors",
        "CONOUT$",
    ] {
        assert!(matches!(
            validate_safe_rel_path(path),
            Err(ShardError::UnsafePath { .. })
        ));
    }
    validate_safe_rel_path("sub/convolution.safetensors").unwrap();
    let (root, options) = hybrid_input();
    let index = json!({"weight_map":{"model.layers.0.weight":"missing.safetensors", "model.layers.1.weight":"other.bin"}});
    fs::write(
        root.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
    assert!(matches!(
        split_model(&options),
        Err(ShardError::InvalidConfig(_))
    ));
    assert!(!options.output_dir.exists());
}

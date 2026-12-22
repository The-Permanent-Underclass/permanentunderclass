use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use pu_shards::{
    reassemble_model, split_model, verify_manifest_file, verify_stage_range, LayerRange,
    ShardError, SplitOptions,
};
use safetensors::tensor::{serialize, Dtype, SafeTensors, TensorView};
use serde_json::json;
use tempfile::tempdir;

fn matrix() -> TensorView<'static> {
    TensorView::new(Dtype::F32, vec![2, 2], &[0; 16]).unwrap()
}

#[test]
fn shared_experts_are_moe_even_without_a_local_router() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let options = SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 3).unwrap()],
    );
    let tensors = [
        ("model.layers.0.mlp.gate_proj.weight", matrix()),
        ("model.layers.1.self_attn.q_proj.weight", matrix()),
        (
            "model.layers.1.mlp.shared_experts.gate_proj.weight",
            matrix(),
        ),
        ("model.layers.2.mlp.experts.0.down_proj.weight", matrix()),
    ];
    fs::write(
        root.join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    let config = |prefix| {
        let value = json!({
            "model_type":"deepseek", "num_hidden_layers":3, "hidden_size":2,
            "vocab_size":8, "num_attention_heads":1, "num_routed_experts":1,
            "first_k_dense_replace":prefix
        });
        fs::write(root.join("config.json"), value.to_string()).unwrap();
    };
    config(2);
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg))
        if msg.contains("dense prefix"))
    );
    assert!(!options.output_dir.exists());

    config(1);
    let mut model = split_model(&options).unwrap();
    let path = options.output_dir.join("manifest.json");
    assert!(!model.per_layer_stats[0].is_moe);
    let shared = &model.per_layer_stats[1];
    assert!(shared.is_moe);
    assert_eq!(shared.moe_shared_bytes, 16);
    assert_eq!(shared.moe_router_bytes + shared.moe_routed_bytes, 0);
    verify_manifest_file(&path).unwrap();
    verify_stage_range(&path, options.ranges[0]).unwrap();

    // Reproduce the contradictory stats accepted by the old verifier, then
    // ensure even a truthful is_moe flag cannot override the dense prefix.
    let path = options.output_dir.join("contradictory.json");
    model.first_k_dense_replace = 2;
    for flag in [false, true] {
        model.per_layer_stats[1].is_moe = flag;
        fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
        for err in [
            verify_manifest_file(&path).unwrap_err(),
            verify_stage_range(&path, options.ranges[0]).unwrap_err(),
        ] {
            assert!(
                matches!(err, ShardError::ManifestValidation(msg) if msg.contains("dense prefix"))
            );
        }
    }
}

#[test]
fn duplicated_boundary_descriptors_exceed_budget_before_store_creation() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    let config = json!({"model_type":"llama", "num_hidden_layers":1, "hidden_size":2,
                        "vocab_size":8, "num_attention_heads":1});
    fs::write(root.join("config.json"), config.to_string()).unwrap();
    // Source descriptors fit once, but the summary and shard arrays together
    // exceed the 24 MiB structural budget. No payload may be staged.
    let suffix = "a".repeat(3800);
    let boundary = (0..3500).map(|i| (format!("model.embed_tokens.{i}.{suffix}"), matrix()));
    let layer = (
        "model.layers.0.self_attn.q_proj.weight".to_owned(),
        matrix(),
    );
    let bytes = serialize(boundary.chain([layer]), None).unwrap();
    fs::write(root.join("model.safetensors"), bytes).unwrap();
    let options = SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    );
    let err = split_model(&options).unwrap_err();
    assert!(
        matches!(&err, ShardError::ManifestValidation(msg)
        if msg.contains("manifest expanded memory budget")),
        "{err}"
    );
    assert!(!options.output_dir.exists());
}

fn projection(names: &mut Vec<String>, base: &str) {
    names.push(format!("{base}.weight"));
    names.push(format!("{base}.weight_scale_inv"));
}

fn layer_names(names: &mut Vec<String>, layer: usize) {
    let prefix = format!("model.layers.{layer}");
    for norm in ["input_layernorm", "post_attention_layernorm"] {
        names.push(format!("{prefix}.{norm}.weight"));
    }
    for proj in [
        "q_a_proj",
        "q_b_proj",
        "kv_a_proj_with_mqa",
        "kv_b_proj",
        "o_proj",
    ] {
        projection(names, &format!("{prefix}.self_attn.{proj}"));
    }
    let mut mlp = |module: &str| {
        for proj in ["gate_proj", "down_proj", "up_proj"] {
            projection(names, &format!("{prefix}.mlp{module}.{proj}"));
        }
    };
    if layer < 3 {
        mlp("");
    } else {
        mlp(".shared_experts");
        for expert in 0..256 {
            mlp(&format!(".experts.{expert}"));
        }
        names.push(format!("{prefix}.mlp.gate.weight"));
        names.push(format!("{prefix}.mlp.gate.e_score_correction_bias"));
    }
}

fn indexed_moe(root: &Path) {
    let config = json!({
        "model_type":"deepseek", "num_hidden_layers":61, "hidden_size":2,
        "vocab_size":8, "num_attention_heads":1, "torch_dtype":"bfloat16",
        "kv_lora_rank":1,
        "num_routed_experts":256, "num_experts_per_tok":16, "first_k_dense_replace":3
    });
    fs::write(root.join("config.json"), config.to_string()).unwrap();
    let router_rows = config["num_routed_experts"].as_u64().unwrap() as usize;
    let router = vec![1; router_rows * 2];
    let mut weight_map = BTreeMap::new();
    for (file, layers) in [("a.safetensors", 0..31), ("b.safetensors", 31..61)] {
        let mut names = Vec::new();
        if layers.start == 0 {
            names.extend(
                [
                    "model.embed_tokens.weight",
                    "model.norm.weight",
                    "lm_head.weight",
                ]
                .map(String::from),
            );
        }
        for layer in layers {
            layer_names(&mut names, layer);
        }
        let payloads: Vec<_> = names
            .iter()
            .map(|name| blake3::hash(name.as_bytes()))
            .collect();
        let views = names.iter().zip(&payloads).map(|(name, data)| {
            if name.ends_with(".mlp.gate.weight") {
                return (
                    name.as_str(),
                    TensorView::new(Dtype::F8_E4M3, vec![router_rows, 2], &router).unwrap(),
                );
            }
            let (dtype, shape) = if name.ends_with("weight_scale_inv") {
                (Dtype::F32, vec![1, 1])
            } else {
                (Dtype::F8_E4M3, vec![2, 2])
            };
            (
                name.as_str(),
                TensorView::new(dtype, shape, &data.as_bytes()[..4]).unwrap(),
            )
        });
        fs::write(root.join(file), serialize(views, None).unwrap()).unwrap();
        weight_map.extend(names.into_iter().map(|name| (name, file)));
    }
    assert_eq!(weight_map.len(), 90_305);
    let index = json!({"weight_map":weight_map});
    fs::write(
        root.join("model.safetensors.index.json"),
        serde_json::to_vec(&index).unwrap(),
    )
    .unwrap();
}

#[test]
fn skewed_90305_tensor_moe_cuts_roundtrip_with_full_projection_names() {
    let dir = tempdir().unwrap();
    let root = dir.path();
    indexed_moe(root);
    for cut in [8, 9, 10] {
        let ranges = vec![
            LayerRange::new(0, cut).unwrap(),
            LayerRange::new(cut, 61).unwrap(),
        ];
        let store = root.join(format!("cut-{cut}"));
        let manifest = split_model(&SplitOptions::new(root, &store, ranges)).unwrap();
        // The native FP8 [2, 2] MLA projections have one latent and one RoPE row.
        assert_eq!(manifest.qk_rope_head_dim, Some(1));
        assert_eq!(manifest.kv_bytes_per_token_per_layer, 4);
        let path = store.join("manifest.json");
        assert_eq!(
            verify_manifest_file(&path).unwrap().verified_tensors,
            90_305
        );
        let output = root.join(format!("out-{cut}.safetensors"));
        assert_eq!(
            reassemble_model(&path, &output).unwrap().tensor_count,
            90_305
        );
        let bytes = fs::read(output).unwrap();
        let actual = SafeTensors::deserialize(&bytes).unwrap();
        assert_eq!(actual.len(), 90_305);
        for file in ["a.safetensors", "b.safetensors"] {
            let input = fs::read(root.join(file)).unwrap();
            let original = SafeTensors::deserialize(&input).unwrap();
            for (name, expected) in original.iter() {
                let tensor = actual.tensor(name).unwrap();
                assert_eq!(tensor.dtype(), expected.dtype(), "{name}");
                assert_eq!(tensor.shape(), expected.shape(), "{name}");
                assert_eq!(tensor.data(), expected.data(), "{name}");
            }
        }
    }
}

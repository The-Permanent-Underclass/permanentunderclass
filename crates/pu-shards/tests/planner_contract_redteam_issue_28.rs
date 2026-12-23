use std::{collections::BTreeMap, fs};

use pu_shards::{
    split_model, write_safetensors_from_slices, HfModelConfig, LayerRange, SplitOptions,
    TensorDtype,
};
use serde_json::{json, Value};

const CORPUS: &str = include_str!("../../../contracts/fixtures/planner-v1.json");

#[test]
fn every_positive_fixture_case_splits_with_declared_axes() {
    let corpus: Value = serde_json::from_str(CORPUS).unwrap();
    assert_eq!(corpus["version"], 1);
    for case in corpus["cases"].as_array().unwrap() {
        if case["reject"] == true {
            let parsed =
                HfModelConfig::from_json_bytes(&serde_json::to_vec(&case["config"]).unwrap());
            assert!(parsed.is_err(), "{} should reject", case["id"]);
            continue;
        }
        let axes = &case["expected"];
        let heads = axes["heads"].as_u64().unwrap();
        let kv_heads = axes["kv_heads"].as_u64().unwrap();
        let dim = axes["head_dim"].as_u64().unwrap();
        let manifest = split_dense(
            &case["config"],
            heads * dim,
            kv_heads * dim,
            TensorDtype::BF16,
        );
        assert_eq!(
            manifest.kv_bytes_per_token_per_layer, axes["bf16_kv"],
            "{}",
            case["id"]
        );
        assert_eq!(manifest.num_kv_heads, kv_heads as u32, "{}", case["id"]);
        assert_eq!(manifest.head_dim, dim as u32, "{}", case["id"]);
        assert_eq!(
            manifest.num_routed_experts,
            axes["experts"].as_u64().unwrap() as u32,
            "{}",
            case["id"]
        );
        assert_eq!(
            manifest.num_experts_per_tok,
            axes["router"].as_u64().unwrap_or(0) as u32,
            "{}",
            case["id"]
        );
        if let Some(placement) = case.get("placement") {
            let stored = manifest.per_layer_stats[0].total_bytes;
            assert_eq!(stored, placement["layer_bytes"], "{}", case["id"]);
            let context = placement["context"].as_u64().unwrap();
            let state = manifest
                .stage_state_bytes(LayerRange::new(0, 1).unwrap(), context)
                .unwrap();
            let total = stored + state;
            assert_eq!(total, 4_980_736, "{}", case["id"]);
            assert!(total > placement["reject_bytes"].as_u64().unwrap());
        }
    }
}

#[test]
fn tied_and_untied_boundary_shards_are_preserved_physically() {
    for tied in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        let config = json!({
            "model_type": "llama", "num_hidden_layers": 1, "hidden_size": 8,
            "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 16,
            "torch_dtype": "bfloat16", "tie_word_embeddings": tied
        });
        fs::write(
            root.join("config.json"),
            serde_json::to_vec(&config).unwrap(),
        )
        .unwrap();
        let mut tensors = BTreeMap::new();
        let mut add = |name: &str, shape: Vec<u64>| {
            let bytes = 2 * shape.iter().product::<u64>() as usize;
            tensors.insert(name.to_string(), (TensorDtype::BF16, shape, vec![0; bytes]));
        };
        add("model.embed_tokens.weight", vec![16, 8]);
        add("model.norm.weight", vec![8]);
        add("model.layers.0.self_attn.q_proj.weight", vec![8, 8]);
        add("model.layers.0.self_attn.k_proj.weight", vec![4, 8]);
        add("model.layers.0.self_attn.v_proj.weight", vec![4, 8]);
        add("model.layers.0.self_attn.o_proj.weight", vec![8, 8]);
        if !tied {
            add("lm_head.weight", vec![16, 8]);
        }
        write_safetensors_from_slices(&root.join("model.safetensors"), &tensors, &BTreeMap::new())
            .unwrap();
        let manifest = split_model(&SplitOptions::new(
            root,
            root.join("store"),
            vec![LayerRange::new(0, 1).unwrap()],
        ))
        .unwrap();
        assert_eq!(manifest.tied_embeddings, tied);
        assert_eq!(manifest.shared_tensors.embed.len(), 1);
        assert_eq!(manifest.shared_tensors.embed[0].byte_len, 256);
        assert_eq!(manifest.shared_tensors.norm[0].byte_len, 16);
        assert_eq!(manifest.shared_tensors.lm_head.len(), usize::from(!tied));
        if !tied {
            assert_eq!(manifest.shared_tensors.lm_head[0].byte_len, 256);
        }
        assert_eq!(manifest.per_layer_stats[0].total_bytes, 128 + 64 + 64 + 128);
    }
}

fn split_dense(config: &Value, q: u64, kv: u64, dtype: TensorDtype) -> pu_shards::ModelManifest {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let decoder = config
        .get("text_config")
        .filter(|text| text.get("hidden_size").is_some() || text.get("n_embd").is_some())
        .unwrap_or(config);
    let d = decoder
        .get("hidden_size")
        .or_else(|| decoder.get("n_embd"))
        .and_then(Value::as_u64)
        .unwrap();
    let mut projections = vec![
        ("self_attn.q_proj", q, d),
        ("self_attn.k_proj", kv, d),
        ("self_attn.v_proj", kv, d),
        ("self_attn.o_proj", d, q),
    ];
    if let Some(inner) = decoder.get("intermediate_size").and_then(Value::as_u64) {
        projections.extend([
            ("mlp.up_proj", inner, d),
            ("mlp.gate_proj", inner, d),
            ("mlp.down_proj", d, inner),
        ]);
    }
    let mut tensors = BTreeMap::new();
    for (name, rows, cols) in projections {
        tensors.insert(
            format!("model.layers.0.{name}.weight"),
            (
                dtype,
                vec![rows, cols],
                vec![0; dtype.checked_byte_len(&[rows, cols]).unwrap() as usize],
            ),
        );
    }
    write_safetensors_from_slices(&root.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();
    split_model(&SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    ))
    .unwrap()
}

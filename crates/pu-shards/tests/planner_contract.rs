use std::{collections::BTreeMap, fs};

use pu_shards::{
    split_model, write_safetensors_from_slices, HfModelConfig, LayerRange, SplitOptions,
    TensorDtype,
};
use serde_json::{json, Value};

#[test]
fn shared_planner_decoder_contract() {
    let corpus: Value =
        serde_json::from_str(include_str!("../../../contracts/fixtures/planner-v1.json")).unwrap();
    assert_eq!(corpus["version"], 1);
    let cases = corpus["cases"].as_array().unwrap();
    assert!(!cases.is_empty());
    for case in cases {
        let id = &case["id"];
        let config = HfModelConfig::from_json_bytes(&serde_json::to_vec(&case["config"]).unwrap());
        if case["reject"] == true {
            assert!(config.is_err(), "{id} should fail");
            continue;
        }
        let cfg = config.unwrap_or_else(|err| panic!("{id}: {err}"));
        let kv = cfg.kv_bytes_per_token_per_layer(TensorDtype::BF16).unwrap();
        assert_eq!(
            json!({
                "heads": cfg.num_attention_heads,
                "kv_heads": cfg.effective_kv_heads(),
                "head_dim": cfg.effective_head_dim(),
                "bf16_kv": kv,
                "experts": cfg.routed_experts().unwrap_or(0),
                "router": cfg.num_experts_per_tok,
            }),
            case["expected"],
            "{id}"
        );
        if let Some(p) = case.get("placement") {
            let manifest = split_dense(case);
            assert_eq!(manifest.kv_bytes_per_token_per_layer, kv);
            let stored = manifest.per_layer_stats[0].total_bytes;
            assert_eq!(stored, p["layer_bytes"]);
            let total = stored + kv * p["context"].as_u64().unwrap();
            assert!(total > p["reject_bytes"].as_u64().unwrap(), "{id}");
        }
    }
}

// Generate physical BF16 projections from the expected axes, independently of
// the reader. This exercises KvLayout and shard byte accounting on both forms.
fn split_dense(case: &Value) -> pu_shards::ModelManifest {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let config = &case["config"];
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let axes = &case["expected"];
    let d = config["hidden_size"].as_u64().unwrap();
    let inner = config["intermediate_size"].as_u64().unwrap();
    let dim = axes["head_dim"].as_u64().unwrap();
    let q = axes["heads"].as_u64().unwrap() * dim;
    let kv = axes["kv_heads"].as_u64().unwrap() * dim;
    let mut tensors = BTreeMap::new();
    for (name, rows, cols) in [
        ("self_attn.q_proj", q, d),
        ("self_attn.k_proj", kv, d),
        ("self_attn.v_proj", kv, d),
        ("self_attn.o_proj", d, q),
        ("mlp.up_proj", inner, d),
        ("mlp.gate_proj", inner, d),
        ("mlp.down_proj", d, inner),
    ] {
        tensors.insert(
            format!("model.layers.0.{name}.weight"),
            (
                TensorDtype::BF16,
                vec![rows, cols],
                vec![0; (rows * cols * 2) as usize],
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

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
            let axes = &case["expected"];
            let dim = axes["head_dim"].as_u64().unwrap();
            let manifest = split_dense(
                &case["config"],
                axes["heads"].as_u64().unwrap() * dim,
                axes["kv_heads"].as_u64().unwrap() * dim,
                TensorDtype::BF16,
            );
            assert_eq!(manifest.kv_bytes_per_token_per_layer, kv);
            let stored = manifest.per_layer_stats[0].total_bytes;
            assert_eq!(stored, p["layer_bytes"]);
            let total = stored + kv * p["context"].as_u64().unwrap();
            assert!(total > p["reject_bytes"].as_u64().unwrap(), "{id}");
        }
    }
}

#[test]
fn nested_dtype_contract() {
    let corpus: Value =
        serde_json::from_str(include_str!("../../../contracts/fixtures/planner-v1.json")).unwrap();
    let pairs = &corpus["nested_dtypes"];
    let text = &pairs["text_config"];
    let dim = text["head_dim"].as_u64().unwrap();
    let q = text["num_attention_heads"].as_u64().unwrap() * dim;
    let kv = text["num_key_value_heads"].as_u64().unwrap() * dim;
    for case in pairs["cases"].as_array().unwrap() {
        let mut config = json!({"model_type":"wrapper", "dtype":case["outer"], "text_config":text});
        config["text_config"]["torch_dtype"] = case["inner"].clone();
        let parsed = HfModelConfig::from_json_bytes(&serde_json::to_vec(&config).unwrap());
        if case["reject"] == true {
            assert!(parsed.is_err(), "{case} should fail");
            continue;
        }
        let cfg = parsed.unwrap_or_else(|err| panic!("{case}: {err}"));
        assert_eq!(cfg.torch_dtype.as_deref(), case["inner"].as_str());
        let physical = case["physical"].as_str().unwrap().parse().unwrap();
        let manifest = split_dense(&config, q, kv, physical);
        assert_eq!(manifest.dtype, case["physical"], "{case}");
        assert_eq!(
            manifest.kv_bytes_per_token_per_layer, case["kv_bytes"],
            "{case}"
        );
    }
}

#[test]
fn v1_schedules_charge_both_buffers() {
    let corpus: Value =
        serde_json::from_str(include_str!("../../../contracts/fixtures/planner-v1.json")).unwrap();
    let state = &corpus["state"];
    let tokens = state["context"].as_u64().unwrap();
    for case in state["cases"].as_array().unwrap() {
        let mut config = state["config"].clone();
        config
            .as_object_mut()
            .unwrap()
            .extend(case["fields"].as_object().unwrap().clone());
        let width = config["hidden_size"].as_u64().unwrap();
        let manifest = split_dense(&config, width, width, TensorDtype::BF16);
        assert_eq!(
            manifest.per_layer_stats[0].total_bytes,
            state["layer_bytes"]
        );
        let range = LayerRange::new(0, 1).unwrap();
        assert_eq!(
            manifest.stage_state_bytes(range, tokens).unwrap(),
            case["v1_bytes"]
        );
    }
}

// Generate physical projections from the expected axes, independently of the reader.
fn split_dense(config: &Value, q: u64, kv: u64, dtype: TensorDtype) -> pu_shards::ModelManifest {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(config).unwrap(),
    )
    .unwrap();
    let decoder = config.get("text_config").unwrap_or(config);
    let d = decoder["hidden_size"].as_u64().unwrap();
    let mut projections = vec![
        ("self_attn.q_proj", q, d),
        ("self_attn.k_proj", kv, d),
        ("self_attn.v_proj", kv, d),
        ("self_attn.o_proj", d, q),
    ];
    if let Some(inner) = decoder["intermediate_size"].as_u64() {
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

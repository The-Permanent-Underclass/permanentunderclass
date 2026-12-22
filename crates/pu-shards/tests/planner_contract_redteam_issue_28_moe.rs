use std::{collections::BTreeMap, fs};

use pu_shards::{
    split_model, write_safetensors_from_slices, HfModelConfig, LayerRange, SplitOptions,
    TensorDtype,
};
use serde_json::{json, Value};

const CORPUS: &str = include_str!("../../../contracts/fixtures/planner-v1.json");

fn fixture_case(id: &str) -> Value {
    let corpus: Value = serde_json::from_str(CORPUS).unwrap();
    corpus["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["id"] == id)
        .unwrap_or_else(|| panic!("missing fixture case {id}"))
        .clone()
}

fn add(
    tensors: &mut BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
    name: &str,
    shape: Vec<u64>,
) {
    let bytes = TensorDtype::BF16.checked_byte_len(&shape).unwrap() as usize;
    tensors.insert(name.to_string(), (TensorDtype::BF16, shape, vec![0; bytes]));
}

fn split_complete(
    case: &Value,
    width: u64,
    include_experts: bool,
) -> Result<pu_shards::ModelManifest, pu_shards::ShardError> {
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    fs::write(
        root.join("config.json"),
        serde_json::to_vec(&case["config"]).unwrap(),
    )
    .unwrap();
    let cfg =
        HfModelConfig::from_json_bytes(&serde_json::to_vec(&case["config"]).unwrap()).unwrap();
    let axes = &case["expected"];
    let hidden = case["config"]["hidden_size"].as_u64().unwrap();
    let q = axes["heads"].as_u64().unwrap() * axes["head_dim"].as_u64().unwrap();
    let kv = axes["kv_heads"].as_u64().unwrap() * axes["head_dim"].as_u64().unwrap();
    let experts = axes["experts"].as_u64().unwrap();
    let mut tensors = BTreeMap::new();
    add(
        &mut tensors,
        "model.layers.0.self_attn.q_proj.weight",
        vec![q, hidden],
    );
    add(
        &mut tensors,
        "model.layers.0.self_attn.k_proj.weight",
        vec![kv, hidden],
    );
    add(
        &mut tensors,
        "model.layers.0.self_attn.v_proj.weight",
        vec![kv, hidden],
    );
    add(
        &mut tensors,
        "model.layers.0.self_attn.o_proj.weight",
        vec![hidden, q],
    );
    add(
        &mut tensors,
        "model.layers.0.mlp.gate.weight",
        vec![experts, hidden],
    );
    if include_experts {
        for expert in 0..experts {
            for proj in ["gate_proj", "up_proj"] {
                add(
                    &mut tensors,
                    &format!("model.layers.0.mlp.experts.{expert}.{proj}.weight"),
                    vec![width, hidden],
                );
            }
            add(
                &mut tensors,
                &format!("model.layers.0.mlp.experts.{expert}.down_proj.weight"),
                vec![hidden, width],
            );
        }
    }
    assert_eq!(cfg.routed_experts(), Some(experts as u32));
    write_safetensors_from_slices(&root.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();
    split_model(&SplitOptions::new(
        root,
        root.join("store"),
        vec![LayerRange::new(0, 1).unwrap()],
    ))
}

#[test]
fn complete_moe_inventories_match_python_bytes_and_router_fanout() {
    let expected = [
        ("qwen3-moe-sampling-only", 2_408_448u64, 256u64, 0u32),
        ("router-and-sampling", 4_030_464, 1024, 32),
        ("matching-expert-pools", 525_312, 768, 3),
    ];
    for (id, stored, kv, router) in expected {
        let case = fixture_case(id);
        assert_eq!(case["expected"]["bf16_kv"], kv, "{id}");
        assert_eq!(
            case["expected"]["router"],
            json!(if router == 0 {
                Value::Null
            } else {
                json!(router)
            }),
            "{id}"
        );
        let manifest = split_complete(&case, 8, true).unwrap_or_else(|err| panic!("{id}: {err}"));
        assert_eq!(manifest.per_layer_stats[0].total_bytes, stored, "{id}");
        assert_eq!(manifest.kv_bytes_per_token_per_layer, kv, "{id}");
        assert_eq!(
            manifest.num_routed_experts,
            case["expected"]["experts"].as_u64().unwrap() as u32
        );
        assert_eq!(manifest.num_experts_per_tok, router, "{id}");
        let range = LayerRange::new(0, 1).unwrap();
        assert_eq!(
            manifest.stage_state_bytes(range, 11).unwrap(),
            11 * kv,
            "{id}"
        );
    }
}

#[test]
fn routed_fanout_requires_observed_expert_weights_and_uses_header_width() {
    let case = fixture_case("router-and-sampling");
    let err = split_complete(&case, 8, false).unwrap_err();
    assert!(err.to_string().contains("invalid model config"), "{err}");

    let narrow = split_complete(&case, 8, true).unwrap();
    let wider = split_complete(&case, 9, true).unwrap();
    let experts = case["expected"]["experts"].as_u64().unwrap();
    let hidden = case["config"]["hidden_size"].as_u64().unwrap();
    assert_eq!(
        wider.per_layer_stats[0].total_bytes - narrow.per_layer_stats[0].total_bytes,
        experts * 3 * hidden * 2
    );
    assert_eq!(
        wider.kv_bytes_per_token_per_layer,
        narrow.kv_bytes_per_token_per_layer
    );
}

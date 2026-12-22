use super::*;
use pu_proto::{DType, SessionMeta, TensorCut};
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};

fn meta() -> SessionMeta {
    SessionMeta {
        session_nonce: [3; 16],
        attempt_id: 99,
        generation: 1,
        stage_id: 0,
        seq_pos: 0,
        deadline_ms: u64::MAX,
    }
}
fn class() -> ArithmeticClass {
    ArithmeticClass {
        backend_vendor: VendorId::CpuRef,
        dtype: DType::FP32,
        weight_quant: WeightQuant::Mxfp8,
        kernel_abi_version: 1,
        deterministic_flags: 1,
    }
}
#[test]
fn exact_and_calibrated_checks_reject_finite_mutation_and_shared_identity() {
    let a = model::row(&1.0f32.to_le_bytes(), 0, 1);
    for mode in [Mode::Exact, Mode::Spot] {
        let policy = verify::Policy::new(mode, 1., 3).unwrap();
        let mut b = model::row(&1.0f32.to_le_bytes(), 0, 1);
        let left = verify::evidence([0; 32], class(), meta(), &a);
        assert!(policy.compare(&left, &left).is_err());
        assert!(policy
            .compare(&left, &verify::evidence([1; 32], class(), meta(), &b))
            .unwrap());
        b.hidden_states.data[0] ^= 1;
        assert!(!policy
            .compare(&left, &verify::evidence([1; 32], class(), meta(), &b))
            .unwrap());
        b.hidden_states.data = 1.0f32.to_le_bytes().to_vec();
        b.kv_anchor[31] ^= 1;
        assert!(!policy
            .compare(&left, &verify::evidence([1; 32], class(), meta(), &b))
            .unwrap());
    }
}
#[test]
fn exact_expert_ids_and_wide_cut_even_under_spot_policy() {
    let routed = || {
        let mut cut = model::row(&[0; 4 * 4096], 0, 4096);
        cut.moe_expert_ids = Some(TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1, 32],
            data: (0..32i32).flat_map(i32::to_le_bytes).collect(),
        });
        cut.moe_router_weights = Some(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 32],
            data: (1f32 / 32.).to_le_bytes().repeat(32),
        });
        cut
    };
    let policy = verify::Policy::new(Mode::Spot, 1., 1).unwrap();
    let (a, mut b) = (routed(), routed());
    let l = verify::evidence([3; 32], class(), meta(), &a);
    assert!(policy
        .compare(&l, &verify::evidence([4; 32], class(), meta(), &b))
        .unwrap());
    b.moe_expert_ids.as_mut().unwrap().data[0] ^= 1;
    assert!(!policy
        .compare(&l, &verify::evidence([4; 32], class(), meta(), &b))
        .unwrap());
}
#[test]
fn manifest_preserves_wide_hybrid_mx_layout_and_separate_storage() {
    use pu_shards::{split_model, LayerRange, SplitOptions};
    use safetensors::tensor::{serialize, Dtype, TensorView};
    use std::fs;

    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let config = root.join("config.json");
    let cfg = serde_json::json!({
        "model_type":"hybrid_text", "num_hidden_layers":4, "hidden_size":12,
        "num_attention_heads":3,"num_key_value_heads":1,"vocab_size":96,
        "intermediate_size":32,"max_position_embeddings":128,"rms_norm_eps":0.00001,
        "dtype":"bfloat16","state_width_multiplier":5,"attn_res_blocks":3,
        "layer_types":["kda","mla","csa2_attention","hybrid"],
        "kv_lora_rank":6,"qk_rope_head_dim":2,"recurrent_state_bytes_per_layer":192,
        "csa_window_size":7,"num_experts":48,"router_top_k":32
    });
    fs::write(&config, cfg.to_string()).unwrap();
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
            "model.layers.1.mla.kv_proj.weight_scale",
            TensorView::new(Dtype::F8_E8M0, vec![8, 1], &[127; 8]).unwrap(),
        ),
        (
            "model.layers.2.csa2.indexer.weight",
            TensorView::new(Dtype::F32, vec![12], &[3; 48]).unwrap(),
        ),
        (
            "model.layers.2.engram.table.weight",
            TensorView::new(Dtype::BF16, vec![96, 12], &[1; 2304]).unwrap(),
        ),
        (
            "model.layers.3.mlp.experts.up_proj.weight",
            TensorView::new(Dtype::F4, vec![48, 12, 12], &[4; 3456]).unwrap(),
        ),
        (
            "model.layers.3.mlp.experts.up_proj.scales",
            TensorView::new(Dtype::F8_E8M0, vec![48, 12, 1], &[127; 576]).unwrap(),
        ),
    ];
    fs::write(
        root.join("model.safetensors"),
        serialize(tensors, None).unwrap(),
    )
    .unwrap();
    let store = root.join("store");
    let first = LayerRange::new(0, 2).unwrap();
    let second = LayerRange::new(2, 4).unwrap();
    split_model(&SplitOptions::new(root, &store, vec![first, second])).unwrap();
    let model = model::Model::load(&Common {
        manifest: store.join("manifest.json"),
        config: Some(config),
        identity_key: PathBuf::new(),
        tor_socks: LoopbackProxyAddr::new(9050).unwrap(),
        worker_python: PathBuf::new(),
    })
    .unwrap();
    assert!(model.check_range(LayerRange::new(0, 1).unwrap()).is_err());
    assert_eq!(model.width, 60);
    assert_eq!(model.kv_layout().unwrap(), (vec![8], 32));
    assert_eq!(model.class(first).weight_quant, WeightQuant::Mxfp8);
    assert_eq!(model.class(second).weight_quant, WeightQuant::Mxfp4);
    let layout = client::Local::layout(&model, 64).unwrap();
    assert_eq!(layout.embedding.width, 60);
    assert_eq!(layout.layers[3].output.router.unwrap().top_k, 32);
    assert!(layout
        .layers
        .iter()
        .all(|l| l.kv_bytes_per_token == 32 && l.recurrent_bytes == 192));
    let layer = &layout.layers[2];
    assert_eq!(layer.storage_bytes, 2352);
    assert_eq!(
        layer.active_weight_bytes,
        model.manifest.per_layer_stats[2]
            .active_vram_bytes
            .unwrap_or(2352)
    );
    let scratch = tempfile::tempdir().unwrap();
    let stage = worker::prepare_stage(&model, scratch.path(), second).unwrap();
    assert_eq!(stage.fixed_bytes, 384);
    assert_eq!(stage.bytes_per_row, 64);
    let spec: serde_json::Value =
        serde_json::from_slice(&fs::read(scratch.path().join("stage.json")).unwrap()).unwrap();
    assert_eq!(spec["engram_bytes"], 2304);
    assert_eq!(spec["attn_res_blocks"], 3);
    assert_eq!(
        spec["layer_types"],
        serde_json::json!(["csa2_attention", "hybrid"])
    );
}
#[test]
fn pilot_rates_roundtrip_without_changing_the_observed_fraction() {
    // The pilot has three prompt rows and eight sampled rows in a trial.
    for selected in 0..=11 {
        let probability = f64::from(selected) / 11.0;
        let wire = serde_json::to_vec(&probability).unwrap();
        assert_eq!(serde_json::from_slice::<f64>(&wire).unwrap(), probability);
    }
}
#[test]
fn spot_probability_has_no_unverified_mode() {
    for p in [0., -1., 1.1, f64::NAN, f64::INFINITY] {
        assert!(verify::Policy::new(Mode::Spot, p, 1).is_err());
    }
    assert!(verify::Policy::new(Mode::Spot, 1., 0).is_err());
}
#[test]
fn donor_boundary_rejects_wrong_positions_width_and_nan() {
    let mut cut = model::row(&1.0f32.to_le_bytes(), 0, 1);
    assert!(worker::valid(&cut, 1, 0));
    assert!(!worker::valid(&cut, 2, 0));
    assert!(!worker::valid(&cut, 1, 1));
    cut.hidden_states.data = f32::NAN.to_le_bytes().to_vec();
    assert!(!worker::valid(&cut, 1, 0));
}

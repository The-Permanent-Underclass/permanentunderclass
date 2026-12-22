use super::*;
use pu_proto::{DType, SessionMeta, TensorCut};
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};

pub(crate) fn meta() -> SessionMeta {
    SessionMeta {
        session_nonce: [3; 16],
        attempt_id: 99,
        generation: 1,
        stage_id: 0,
        seq_pos: 0,
        deadline_ms: u64::MAX,
    }
}
pub(crate) fn class() -> ArithmeticClass {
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
fn selected_projection_failure_identifies_only_the_sender() {
    use route::Fault;
    let spot = verify::Policy::new(Mode::Spot, 1., 1).unwrap();
    let exact = verify::Policy::new(Mode::Exact, 1., 1).unwrap();
    let normal = model::row(&1f32.to_le_bytes().repeat(64), 0, 64);
    let extreme = model::row(&f32::MAX.to_le_bytes().repeat(64), 0, 64);
    let good = verify::evidence([1; 32], class(), meta(), &normal);
    let bad = verify::evidence([2; 32], class(), meta(), &extreme);
    for (left, right) in [(bad, good), (good, bad)] {
        assert!(!exact.accepts(0, &left, &right).unwrap());
        let error = spot.accepts(0, &left, &right).unwrap_err();
        assert!(matches!(Fault::from(error), Fault::Peer(id) if id == bad.peer));
    }
    // Neither a bad assignment nor a missing calibration justifies a ban.
    let mut incompatible = bad;
    incompatible.arith_class.kernel_abi_version += 1;
    for result in [
        spot.accepts(0, &good, &good),
        spot.compare(&good, &incompatible),
    ] {
        assert!(matches!(Fault::from(result.unwrap_err()), Fault::Local(_)));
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
    let right = verify::evidence([4; 32], class(), meta(), &b);
    assert!(!policy.compare(&l, &right).unwrap());
    // A skipped FP audit cannot authorize a different discrete choice.
    let sparse = verify::Policy::new(Mode::Spot, f64::MIN_POSITIVE, 1).unwrap();
    assert!(!sparse.accepts(0, &l, &right).unwrap());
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
    let cpu = model::CpuProfile([1; 16]);
    assert_eq!(model.class(first, cpu).weight_quant, WeightQuant::Mxfp8);
    assert_eq!(model.class(second, cpu).weight_quant, WeightQuant::Mxfp4);
    let mut other = cpu;
    other.0[15] ^= 1;
    assert_ne!(
        cpu.class_id(model.class(first, cpu)),
        other.class_id(model.class(first, other))
    );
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
fn sandboxed_mixed_mx_layer_preserves_all_32_actual_expert_picks() {
    use serde::Deserialize;
    use std::{process::Command, time::Duration};

    #[derive(Deserialize)]
    struct Reference {
        x: Vec<f32>,
        y: Vec<f32>,
        ids: Vec<i32>,
        weights: Vec<f32>,
    }
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path();
    let output = Command::new("python3")
        .args(["-IB", "-c", include_str!("../tests/routed.py")])
        .arg(root)
        .output()
        .unwrap();
    assert!(output.status.success());
    let oracle: Reference = serde_json::from_slice(&output.stdout).unwrap();
    let store = root.join("store");
    let stage_range = LayerRange::new(0, 1).unwrap();
    pu_shards::split_model(&pu_shards::SplitOptions::new(
        root,
        &store,
        vec![stage_range],
    ))
    .unwrap();
    let args = DonorArgs {
        common: Common {
            manifest: store.join("manifest.json"),
            config: Some(root.join("config.json")),
            identity_key: PathBuf::new(),
            tor_socks: LoopbackProxyAddr::new(9050).unwrap(),
            worker_python: "python3".into(),
        },
        stage_range,
        client_pubkey: None,
        tor_control: LoopbackProxyAddr::new(9051).unwrap(),
        tor_cookie: PathBuf::new(),
        max_rss_bytes: 4 << 30,
        max_wall_ms: 60000,
        scratch_root: root.into(),
        peer_descriptor_out: PathBuf::new(),
    };
    let model = model::Model::load(&args.common).unwrap();
    let assignment = worker::Assignment::prepare(&args, &model).unwrap();
    let (mut process, cpu) = assignment
        .launch_unless_stopped(&std::sync::atomic::AtomicBool::new(false))
        .unwrap()
        .unwrap();
    let probe = Command::new("python3")
        .args([
            "-IBc",
            concat!(
                include_str!("../python/cpu.py"),
                "\nimport sys; sys.stdout.buffer.write(profile())"
            ),
        ])
        .env_remove("ATEN_CPU_CAPABILITY")
        .output()
        .unwrap();
    assert!(probe.status.success());
    assert_eq!(cpu.0.as_slice(), probe.stdout);
    let m = SessionMeta {
        deadline_ms: worker::now() + Duration::from_secs(10).as_millis() as u64,
        ..meta()
    };
    worker::reserve(&mut process, stage_range, m, 2).unwrap();
    let bytes: Vec<_> = oracle.x.into_iter().flat_map(f32::to_le_bytes).collect();
    let input = model::row(&bytes, 0, model.width);
    let mut cut = worker::forward(&mut process, &model, m, input).unwrap();
    process.shutdown().unwrap();
    assert_eq!(process.supervisor().active_reservations(), 0);
    assert_eq!(cut.kv_anchor, worker::anchor([0; 32], m));
    let ids = cut.moe_expert_ids.as_ref().unwrap();
    assert_eq!(ids.shape, [1, 1, 32]);
    assert_eq!(
        ids.data,
        oracle
            .ids
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect::<Vec<_>>()
    );
    for (tensor, expected) in [
        (&cut.hidden_states, oracle.y),
        (cut.moe_router_weights.as_ref().unwrap(), oracle.weights),
    ] {
        assert_eq!(tensor.data.len(), 4 * expected.len());
        for (&bytes, y) in tensor.data.as_chunks::<4>().0.iter().zip(expected) {
            assert!((f32::from_le_bytes(bytes) - y).abs() <= 1e-5);
        }
    }
    assert!(verify::valid(&model, &cut, m));
    cut.moe_router_weights.as_mut().unwrap().data.fill(0);
    assert!(!verify::valid(&model, &cut, m));
}

#[test]
fn pilot_requires_a_full_nonce_budget_per_four_arm_trial() {
    for (budget, supported) in [(7, 0), (8, 1), (15, 1), (16, 2)] {
        assert_eq!(pilot::trial_limit(budget), supported);
    }
    let parse = |n| {
        Cli::try_parse_from([
            "pu-node",
            "pilot",
            "--work-dir",
            "w",
            "--out-report",
            "r",
            "--trials",
            n,
        ])
    };
    assert!(parse("512").is_ok());
    assert!(parse("513").is_err());
    assert!(parse("0").is_err());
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
fn local_inputs_reject_oversize_and_symlinks_including_parent_directories() {
    use std::{fs, os::unix::fs::symlink};
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("tokenizer.json");
    fs::write(&file, b"data").unwrap();
    assert_eq!(model::bounded(&file, 4).unwrap(), b"data");
    assert!(model::bounded(&file, 3).is_err());
    let alias = dir.path().join("alias");
    symlink(&file, &alias).unwrap();
    assert!(model::bounded(&alias, 4).is_err());
    let parent = dir.path().join("parent");
    symlink(dir.path(), &parent).unwrap();
    assert!(model::bounded(&parent.join("tokenizer.json"), 4).is_err());
}

#[test]
fn reject_weak_and_malformed_pins_before_publication_or_routing() {
    for pin in ["00".repeat(32), "00".repeat(31), "zz".repeat(32)] {
        assert!(donor::peer_key(&pin).is_err());
    }
    let valid = pu_net::NodeIdentity::generate().unwrap().public_key();
    assert_eq!(donor::peer_key(&hex::encode(valid)).unwrap(), valid);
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

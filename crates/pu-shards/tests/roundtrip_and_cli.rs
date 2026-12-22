use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::process::Command;

use pu_shards::{
    load_manifest_file, parse_safetensors_header, reassemble_model, split_model,
    verify_manifest_dir, verify_manifest_file, verify_stage_range, write_safetensors_from_slices,
    LayerRange, ModelManifestV1, ShardKind, ShardManifestV1, SplitOptions, TensorDtype,
    MODEL_MANIFEST_V1_BYTES, SHARD_MANIFEST_V1_BYTES,
};
use safetensors::SafeTensors;
use tempfile::tempdir;

fn deterministic_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    for _ in 0..len {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        out.push((state & 0xFF) as u8);
    }
    out
}

/// Build a real single-file dense Llama/Qwen-style Hugging Face model fixture in `dir`.
/// Returns the map of all original tensors `(dtype, shape, raw_bytes)`.
fn build_dense_hf_fixture(dir: &Path) -> BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)> {
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 16,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": false
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = BTreeMap::new();
    let mut add = |name: &str, dtype: TensorDtype, shape: Vec<u64>, seed: u64| {
        let len = dtype.checked_byte_len(&shape).unwrap() as usize;
        tensors.insert(
            name.to_string(),
            (dtype, shape, deterministic_bytes(seed, len)),
        );
    };

    // Shared boundary tensors
    add(
        "model.embed_tokens.weight",
        TensorDtype::BF16,
        vec![32, 16],
        10,
    );
    add("model.norm.weight", TensorDtype::F32, vec![16], 11);
    add("lm_head.weight", TensorDtype::BF16, vec![32, 16], 12);

    // 4 transformer layers with realistic attention + MLP + layernorm tensors
    for layer in 0..4u64 {
        let base = 100 + layer * 20;
        add(
            &format!("model.layers.{layer}.input_layernorm.weight"),
            TensorDtype::F32,
            vec![16],
            base + 1,
        );
        add(
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            TensorDtype::BF16,
            vec![16, 16],
            base + 2,
        );
        add(
            &format!("model.layers.{layer}.self_attn.k_proj.weight"),
            TensorDtype::BF16,
            vec![8, 16],
            base + 3,
        );
        add(
            &format!("model.layers.{layer}.self_attn.v_proj.weight"),
            TensorDtype::BF16,
            vec![8, 16],
            base + 4,
        );
        add(
            &format!("model.layers.{layer}.self_attn.o_proj.weight"),
            TensorDtype::BF16,
            vec![16, 16],
            base + 5,
        );
        add(
            &format!("model.layers.{layer}.post_attention_layernorm.weight"),
            TensorDtype::F32,
            vec![16],
            base + 6,
        );
        add(
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            TensorDtype::BF16,
            vec![32, 16],
            base + 7,
        );
        add(
            &format!("model.layers.{layer}.mlp.up_proj.weight"),
            TensorDtype::BF16,
            vec![32, 16],
            base + 8,
        );
        add(
            &format!("model.layers.{layer}.mlp.down_proj.weight"),
            TensorDtype::BF16,
            vec![16, 32],
            base + 9,
        );
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("format".to_string(), "pt".to_string());
    write_safetensors_from_slices(&dir.join("model.safetensors"), &tensors, &metadata).unwrap();
    tensors
}

/// Build a real multi-file sharded MoE DeepSeek-style HF fixture in `dir`:
/// - Layer 0: dense (`first_k_dense_replace = 1`)
/// - Layers 1..3: MoE with 4 routed experts + shared expert + router gate
/// - MLA KV config (`kv_lora_rank = 64`, `qk_rope_head_dim = 16`)
/// - Split across 2 source `*.safetensors` files indexed by `model.safetensors.index.json`.
fn build_sharded_moe_hf_fixture(dir: &Path) -> BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)> {
    let config = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "num_hidden_layers": 4,
        "hidden_size": 16,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "kv_lora_rank": 64,
        "qk_rope_head_dim": 16,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": false
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut shard1 = BTreeMap::new();
    let mut shard2 = BTreeMap::new();
    let mut all = BTreeMap::new();

    let add = |target: &mut BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
               all_map: &mut BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
               name: &str,
               dtype: TensorDtype,
               shape: Vec<u64>,
               seed: u64| {
        let len = dtype.checked_byte_len(&shape).unwrap() as usize;
        let entry = (dtype, shape, deterministic_bytes(seed, len));
        target.insert(name.to_string(), entry.clone());
        all_map.insert(name.to_string(), entry);
    };

    // Put embed + layers 0..2 in shard 1, layers 2..4 + norm + lm_head in shard 2.
    add(
        &mut shard1,
        &mut all,
        "model.embed_tokens.weight",
        TensorDtype::BF16,
        vec![32, 16],
        1,
    );

    // Layer 0: dense
    add(
        &mut shard1,
        &mut all,
        "model.layers.0.self_attn.q_proj.weight",
        TensorDtype::BF16,
        vec![16, 16],
        10,
    );
    add(
        &mut shard1,
        &mut all,
        "model.layers.0.mlp.gate_proj.weight",
        TensorDtype::BF16,
        vec![32, 16],
        11,
    );
    add(
        &mut shard1,
        &mut all,
        "model.layers.0.mlp.down_proj.weight",
        TensorDtype::BF16,
        vec![16, 32],
        12,
    );

    // Layers 1..4: MoE (routed experts 0..4 + shared_experts + mlp.gate)
    for layer in 1..4u64 {
        let target = if layer == 1 { &mut shard1 } else { &mut shard2 };
        let seed_base = 1000 + layer * 100;
        add(
            target,
            &mut all,
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            TensorDtype::BF16,
            vec![16, 16],
            seed_base + 1,
        );
        add(
            target,
            &mut all,
            &format!("model.layers.{layer}.mlp.gate.weight"),
            TensorDtype::F32,
            vec![4, 16],
            seed_base + 2,
        );
        add(
            target,
            &mut all,
            &format!("model.layers.{layer}.mlp.shared_experts.gate_proj.weight"),
            TensorDtype::BF16,
            vec![16, 16],
            seed_base + 3,
        );
        for expert in 0..4u64 {
            add(
                target,
                &mut all,
                &format!("model.layers.{layer}.mlp.experts.{expert}.gate_proj.weight"),
                TensorDtype::BF16,
                vec![24, 16],
                seed_base + 10 + expert * 2,
            );
            add(
                target,
                &mut all,
                &format!("model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"),
                TensorDtype::BF16,
                vec![16, 24],
                seed_base + 11 + expert * 2,
            );
        }
    }

    add(
        &mut shard2,
        &mut all,
        "model.norm.weight",
        TensorDtype::F32,
        vec![16],
        9001,
    );
    add(
        &mut shard2,
        &mut all,
        "lm_head.weight",
        TensorDtype::BF16,
        vec![32, 16],
        9002,
    );

    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "pt".to_string());
    let f1 = "model-00001-of-00002.safetensors";
    let f2 = "model-00002-of-00002.safetensors";
    write_safetensors_from_slices(&dir.join(f1), &shard1, &meta).unwrap();
    write_safetensors_from_slices(&dir.join(f2), &shard2, &meta).unwrap();

    let mut weight_map = BTreeMap::new();
    for k in shard1.keys() {
        weight_map.insert(k.clone(), f1.to_string());
    }
    for k in shard2.keys() {
        weight_map.insert(k.clone(), f2.to_string());
    }
    let index = serde_json::json!({
        "metadata": { "total_size": all.values().map(|(_, _, b)| b.len()).sum::<usize>() },
        "weight_map": weight_map,
    });
    fs::write(
        dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();

    all
}

/// Assert that `safetensors_path` parses with Hugging Face's official `safetensors` crate
/// AND matches every original tensor name, dtype, shape, and raw byte payload identically.
fn assert_safetensors_matches_original(
    safetensors_path: &Path,
    expected: &BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
) {
    let raw = fs::read(safetensors_path).unwrap();
    let st = SafeTensors::deserialize(&raw).expect("official safetensors crate must deserialize");
    assert_eq!(st.len(), expected.len());

    // Also validate with our header parser.
    let mut f = File::open(safetensors_path).unwrap();
    let hdr = parse_safetensors_header(&mut f, safetensors_path).unwrap();
    assert_eq!(hdr.tensors.len(), expected.len());

    for (name, (exp_dtype, exp_shape, exp_bytes)) in expected {
        let view = st.tensor(name).expect("expected tensor missing");
        let actual_shape: Vec<u64> = view.shape().iter().map(|&d| d as u64).collect();
        assert_eq!(&actual_shape, exp_shape, "shape mismatch for {name}");
        assert_eq!(
            format!("{:?}", view.dtype()),
            exp_dtype.as_str(),
            "dtype mismatch for {name}"
        );
        assert_eq!(
            view.data(),
            exp_bytes.as_slice(),
            "byte mismatch for {name}"
        );
    }
}

#[test]
fn dense_single_file_split_verify_reassemble_byte_exact() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("llama-tiny");
    let out_dir_a = tmp.path().join("shards_a");
    let out_dir_b = tmp.path().join("shards_b");
    fs::create_dir_all(&hf_dir).unwrap();

    let original = build_dense_hf_fixture(&hf_dir);

    let ranges = vec![
        LayerRange::new(0, 2).unwrap(),
        LayerRange::new(2, 4).unwrap(),
    ];
    let mut opts_a = SplitOptions::new(&hf_dir, &out_dir_a, ranges.clone());
    opts_a.chunk_size = 512; // Small chunk size so every shard exercises multi-chunk Merkle trees.
    opts_a.model_id = Some("llama-tiny-4l".to_string());

    let manifest_a = split_model(&opts_a).unwrap();
    assert_eq!(manifest_a.model_id, "llama-tiny-4l");
    assert_eq!(manifest_a.architecture, "LlamaForCausalLM");
    assert_eq!(manifest_a.dtype, "BF16");
    assert_eq!(manifest_a.num_layers, 4);
    assert_eq!(manifest_a.legal_cut_indices, vec![0, 1, 2, 3, 4]);
    // GQA KV bytes: 2 * num_kv_heads(2) * head_dim(4) * bf16(2) = 32 B/tok/layer
    assert_eq!(manifest_a.kv_bytes_per_token_per_layer, 32);
    assert_eq!(manifest_a.shards.len(), 5); // embed, norm, lm_head, layers_0000_0002, layers_0002_0004
    assert!(!manifest_a.is_moe);

    // Confirm shared tensors are separated into their own shards (`INV-4`).
    assert!(manifest_a.shards.iter().any(|s| s.kind == ShardKind::Embed));
    assert!(manifest_a.shards.iter().any(|s| s.kind == ShardKind::Norm));
    assert!(manifest_a
        .shards
        .iter()
        .any(|s| s.kind == ShardKind::LmHead));

    // Confirm every individual emitted shard is valid Hugging Face safetensors.
    for shard in &manifest_a.shards {
        let raw = fs::read(out_dir_a.join(&shard.relative_path)).unwrap();
        let st = SafeTensors::deserialize(&raw).unwrap();
        assert_eq!(st.len(), shard.expected_tensors.len());
        assert!(shard.n_chunks >= 1);
    }

    // Confirm deterministic byte-reproducible output across independent splits.
    let mut opts_b = SplitOptions::new(&hf_dir, &out_dir_b, ranges);
    opts_b.chunk_size = 512;
    opts_b.model_id = Some("llama-tiny-4l".to_string());
    let manifest_b = split_model(&opts_b).unwrap();
    assert_eq!(manifest_a, manifest_b);
    for shard in &manifest_a.shards {
        assert_eq!(
            fs::read(out_dir_a.join(&shard.relative_path)).unwrap(),
            fs::read(out_dir_b.join(&shard.relative_path)).unwrap()
        );
        assert_eq!(
            fs::read(out_dir_a.join(&shard.chunks_index_path)).unwrap(),
            fs::read(out_dir_b.join(&shard.chunks_index_path)).unwrap()
        );
    }

    // Verify full store and stage ranges.
    let report = verify_manifest_dir(&out_dir_a).unwrap();
    assert_eq!(report.verified_shards, 5);
    assert_eq!(report.verified_tensors, original.len());

    let manifest_path = out_dir_a.join("manifest.json");
    let stage0 = verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()).unwrap();
    assert_eq!(stage0.verified_shards, 1);
    let stage1 = verify_stage_range(&manifest_path, LayerRange::new(2, 4).unwrap()).unwrap();
    assert_eq!(stage1.verified_shards, 1);
    let all_stages = verify_stage_range(&manifest_path, LayerRange::new(0, 4).unwrap()).unwrap();
    assert_eq!(all_stages.verified_shards, 2);

    // Non-matching stage cut must fail cleanly.
    assert!(verify_stage_range(&manifest_path, LayerRange::new(1, 3).unwrap()).is_err());

    // Binary ModelManifestV1 (176 B) & ShardManifestV1 (160 B) round-trip from manifest.
    let (model_v1, shards_v1) = manifest_a.to_binary_v1().unwrap();
    let packed_model = model_v1.pack().unwrap();
    assert_eq!(packed_model.len(), MODEL_MANIFEST_V1_BYTES);
    assert_eq!(ModelManifestV1::unpack(&packed_model).unwrap(), model_v1);
    assert_eq!(shards_v1.len(), manifest_a.shards.len());
    for s in &shards_v1 {
        let packed = s.pack().unwrap();
        assert_eq!(packed.len(), SHARD_MANIFEST_V1_BYTES);
        assert_eq!(ShardManifestV1::unpack(&packed).unwrap(), *s);
    }

    // Reassemble and assert byte-for-byte tensor fidelity against original.
    let reassembled_path = tmp.path().join("reassembled.safetensors");
    let re_report = reassemble_model(&manifest_path, &reassembled_path).unwrap();
    assert_eq!(re_report.tensor_count, original.len());
    assert_safetensors_matches_original(&reassembled_path, &original);
}

#[test]
fn sharded_moe_multi_file_split_verify_reassemble_byte_exact() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("deepseek-moe-tiny");
    let out_dir = tmp.path().join("moe_shards");
    fs::create_dir_all(&hf_dir).unwrap();

    let original = build_sharded_moe_hf_fixture(&hf_dir);

    let ranges = vec![
        LayerRange::new(0, 1).unwrap(),
        LayerRange::new(1, 3).unwrap(),
        LayerRange::new(3, 4).unwrap(),
    ];
    let mut opts = SplitOptions::new(&hf_dir, &out_dir, ranges);
    opts.chunk_size = 1024;
    opts.model_id = Some("deepseek-moe-tiny-4l".to_string());

    let manifest = split_model(&opts).unwrap();
    assert_eq!(manifest.architecture, "DeepseekV3ForCausalLM");
    assert!(manifest.is_moe);
    assert!(manifest.has_mla);
    // MLA KV bytes: (kv_lora_rank(64) + qk_rope_head_dim(16)) * bf16(2) = 160
    assert_eq!(manifest.kv_bytes_per_token_per_layer, 160);

    // Exact per-layer byte accounting (no uniform averaging!): dense layer 0 != MoE layers 1..3.
    assert_eq!(manifest.per_layer_bytes.len(), 4);
    assert_ne!(
        manifest.per_layer_bytes[0], manifest.per_layer_bytes[1],
        "dense layer 0 must have distinct byte count from MoE layer 1"
    );
    assert!(!manifest.per_layer_stats[0].is_moe);
    assert_eq!(manifest.per_layer_stats[0].num_routed_experts_present, 0);
    for st in &manifest.per_layer_stats[1..4] {
        assert!(st.is_moe);
        assert_eq!(st.num_routed_experts_present, 4);
        assert!(st.moe_routed_bytes > 0);
        assert!(st.moe_shared_bytes > 0);
        assert!(st.moe_router_bytes > 0);
        assert!(st.attention_bytes > 0);
        assert_eq!(
            st.total_bytes,
            st.attention_bytes
                + st.dense_bytes
                + st.moe_routed_bytes
                + st.moe_shared_bytes
                + st.moe_router_bytes
        );
    }

    // Verify all shards and reassemble back to single safetensors file matching original byte-for-byte.
    let manifest_path = out_dir.join("manifest.json");
    let report = verify_manifest_file(&manifest_path).unwrap();
    assert_eq!(report.verified_tensors, original.len());

    let reassembled = tmp.path().join("moe_reassembled.safetensors");
    reassemble_model(&manifest_path, &reassembled).unwrap();
    assert_safetensors_matches_original(&reassembled, &original);
}

#[test]
fn cli_split_verify_reassemble_end_to_end() {
    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("cli_model");
    let out_dir = tmp.path().join("cli_out");
    let reassembled = tmp.path().join("cli_reassembled.safetensors");
    fs::create_dir_all(&hf_dir).unwrap();

    let original = build_dense_hf_fixture(&hf_dir);

    // 1. CLI split
    let split_out = Command::new(bin)
        .args([
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            out_dir.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
            "--chunk-size",
            "512",
            "--model-id",
            "cli-test-model",
        ])
        .output()
        .unwrap();
    assert!(
        split_out.status.success(),
        "cli split failed: {}",
        String::from_utf8_lossy(&split_out.stderr)
    );
    let manifest_path = out_dir.join("manifest.json");
    assert!(manifest_path.is_file());

    // 2. CLI verify (all)
    let verify_all = Command::new(bin)
        .args(["verify", "--manifest", manifest_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        verify_all.status.success(),
        "cli verify failed: {}",
        String::from_utf8_lossy(&verify_all.stderr)
    );

    // 3. CLI verify (stage range)
    let verify_stage = Command::new(bin)
        .args([
            "verify",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--stage-range",
            "0-2",
        ])
        .output()
        .unwrap();
    assert!(
        verify_stage.status.success(),
        "cli verify --stage-range failed: {}",
        String::from_utf8_lossy(&verify_stage.stderr)
    );

    // 4. CLI reassemble
    let reassemble_out = Command::new(bin)
        .args([
            "reassemble",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--output",
            reassembled.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        reassemble_out.status.success(),
        "cli reassemble failed: {}",
        String::from_utf8_lossy(&reassemble_out.stderr)
    );
    assert_safetensors_matches_original(&reassembled, &original);

    // 5. CLI negative: gapped ranges rejected non-zero
    let bad_split = Command::new(bin)
        .args([
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            tmp.path().join("bad_out").to_str().unwrap(),
            "--ranges",
            "0-1,2-4",
        ])
        .output()
        .unwrap();
    assert!(!bad_split.status.success());

    // 6. CLI negative: flip 1 bit in a shard -> verify & reassemble both fail non-zero
    let manifest = load_manifest_file(&manifest_path).unwrap();
    let shard_file = out_dir.join(&manifest.shards[0].relative_path);
    let mut bytes = Vec::new();
    File::open(&shard_file)
        .unwrap()
        .read_to_end(&mut bytes)
        .unwrap();
    let mid = bytes.len() / 2;
    bytes[mid] ^= 0x01;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&shard_file).unwrap().permissions();
        perms.set_mode(perms.mode() | 0o200);
        fs::set_permissions(&shard_file, perms).unwrap();
    }
    fs::write(&shard_file, &bytes).unwrap();

    let bad_verify = Command::new(bin)
        .args(["verify", "--manifest", manifest_path.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!bad_verify.status.success());

    let bad_reassembled = tmp.path().join("should_not_exist.safetensors");
    let bad_reassemble = Command::new(bin)
        .args([
            "reassemble",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--output",
            bad_reassembled.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!bad_reassemble.status.success());
    assert!(!bad_reassembled.exists());
}

#[test]
fn cli_bare_manifest_filename_from_store_working_directory() {
    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_dir).unwrap();

    let original = build_dense_hf_fixture(&hf_dir);

    let split_out = Command::new(bin)
        .args([
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            store_dir.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
            "--chunk-size",
            "512",
        ])
        .output()
        .unwrap();
    assert!(
        split_out.status.success(),
        "split failed: {}",
        String::from_utf8_lossy(&split_out.stderr)
    );

    // 1. Full verify using bare `manifest.json` from inside the store directory.
    let verify_bare = Command::new(bin)
        .current_dir(&store_dir)
        .args(["verify", "--manifest", "manifest.json"])
        .output()
        .unwrap();
    assert!(
        verify_bare.status.success(),
        "bare verify failed: {}",
        String::from_utf8_lossy(&verify_bare.stderr)
    );

    // 2. Stage-range verify using bare `manifest.json` from inside the store directory.
    let stage_bare = Command::new(bin)
        .current_dir(&store_dir)
        .args([
            "verify",
            "--manifest",
            "manifest.json",
            "--stage-range",
            "0-2",
        ])
        .output()
        .unwrap();
    assert!(
        stage_bare.status.success(),
        "bare stage verify failed: {}",
        String::from_utf8_lossy(&stage_bare.stderr)
    );

    // 3. Reassemble using bare `manifest.json` and bare output filename from inside the store directory.
    let reassemble_bare = Command::new(bin)
        .current_dir(&store_dir)
        .args([
            "reassemble",
            "--manifest",
            "manifest.json",
            "--output",
            "bare_reassembled.safetensors",
        ])
        .output()
        .unwrap();
    assert!(
        reassemble_bare.status.success(),
        "bare reassemble failed: {}",
        String::from_utf8_lossy(&reassemble_bare.stderr)
    );
    assert_safetensors_matches_original(&store_dir.join("bare_reassembled.safetensors"), &original);
}

/// 2026+ Frontier architecture round-trip & negative validation test:
/// - Strictly manifest-driven non-V3 dimensions (`L=6`, `d=48`, `N=384` routed experts, `top_k=32`)
/// - Wide-state boundaries (`mhc_expansion_rate=4`, `attn_res_blocks=2`, `model.mhc.*` + per-layer `mhc.*`)
/// - Hybrid recurrent + KV attention (`KDA` linear_attn/kda layers + `MLA`/`CSA2` attention layers)
/// - Split storage vs active VRAM (`model.engram.*` top-level table + per-layer `engram.*` table)
/// - OCP microscaling MXFP4 (`F4` + `F8_E8M0` scales) and MXFP8 (`F8_E4M3` + `F8_E8M0` scales)
/// - Fused 3D MoE experts + per-expert MoE layers
/// - Negative checks: misaligned `F4`/`F6_E2M3` bit-lengths, zero `state_width_multiplier`,
///   tampered `active_vram_weight_bytes` / `engram_bytes`, and mismatched `layer_types` length.
#[test]
fn frontier_2026_hybrid_mhc_engram_mxfp4_mxfp8_roundtrip_and_negatives() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf_frontier_2026");
    let store_dir = tmp.path().join("store_frontier_2026");
    let reassembled_path = tmp.path().join("frontier_2026_reassembled.safetensors");
    fs::create_dir_all(&hf_dir).unwrap();

    let config = serde_json::json!({
        "architectures": ["DeepseekV4FlashForCausalLM"],
        "model_type": "deepseek_v4",
        "num_hidden_layers": 6,
        "hidden_size": 48,
        "vocab_size": 64,
        "num_attention_heads": 6,
        "kv_lora_rank": 32,
        "qk_rope_head_dim": 16,
        "num_routed_experts": 384,
        "num_experts_per_tok": 32,
        "first_k_dense_replace": 1,
        "mhc_expansion_rate": 4,
        "attn_res_blocks": 2,
        "recurrent_state_bytes_per_layer": 65536,
        "csa_window_size": 4096,
        "layer_types": [
            "full_attention",
            "kda_recurrent",
            "csa2_attention",
            "kda_recurrent",
            "mla_attention",
            "kda_recurrent"
        ],
        "engram_vocab_size": 1048576,
        "engram_embed_dim": 48,
        "torch_dtype": "mxfp8",
        "tie_word_embeddings": false
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = BTreeMap::new();
    let mut add = |name: &str, dtype: TensorDtype, shape: Vec<u64>, seed: u64| {
        let len = dtype.checked_byte_len(&shape).unwrap() as usize;
        tensors.insert(
            name.to_string(),
            (dtype, shape, deterministic_bytes(seed, len)),
        );
    };

    // Shared boundaries + top-level wide-state adapter + top-level split-storage Engram table
    add(
        "model.embed_tokens.weight",
        TensorDtype::BF16,
        vec![64, 48],
        1,
    );
    add("model.norm.weight", TensorDtype::F32, vec![48], 2);
    add(
        "model.mhc.collapse_proj.weight",
        TensorDtype::BF16,
        vec![4, 48],
        3,
    );
    add("lm_head.weight", TensorDtype::BF16, vec![64, 48], 4);
    add(
        "model.engram.ngram_table.weight",
        TensorDtype::F4,
        vec![128, 48],
        5,
    );
    add(
        "model.engram.ngram_table.scales",
        TensorDtype::F8_E8M0,
        vec![128, 2],
        6,
    );

    // Layer 0: dense prefix + wide-state mHC + MLA attention (MXFP8 weights + E8M0 scales)
    add(
        "model.layers.0.self_attn.kv_a_proj.weight",
        TensorDtype::F8_E4M3,
        vec![48, 48],
        10,
    );
    add(
        "model.layers.0.self_attn.kv_a_proj.scales",
        TensorDtype::F8_E8M0,
        vec![48, 2],
        11,
    );
    add(
        "model.layers.0.mhc.h_mix.weight",
        TensorDtype::F32,
        vec![4, 4],
        12,
    );
    add(
        "model.layers.0.mlp.gate_proj.weight",
        TensorDtype::F4,
        vec![64, 48],
        13,
    );
    add(
        "model.layers.0.mlp.gate_proj.scales",
        TensorDtype::F8_E8M0,
        vec![64, 2],
        14,
    );

    // Layers 1..6: hybrid KDA recurrent + CSA2/MLA + MoE (fused 3D & per-expert MXFP4/MXFP8)
    // + per-layer Engram table on layers 2 and 4.
    for layer in 1..6u64 {
        let base = 100 + layer * 30;
        let attn_prefix = match layer {
            1 | 3 | 5 => "kda",
            2 => "csa",
            _ => "self_attn",
        };
        add(
            &format!("model.layers.{layer}.{attn_prefix}.q_proj.weight"),
            TensorDtype::F8_E4M3,
            vec![48, 48],
            base + 1,
        );
        add(
            &format!("model.layers.{layer}.attn_res.alpha"),
            TensorDtype::F32,
            vec![2, 48],
            base + 2,
        );
        add(
            &format!("model.layers.{layer}.mlp.gate.weight"),
            TensorDtype::F32,
            vec![384, 48],
            base + 3,
        );
        add(
            &format!("model.layers.{layer}.mlp.shared_experts.down_proj.weight"),
            TensorDtype::F8_E4M3,
            vec![48, 48],
            base + 4,
        );
        if layer % 2 == 1 {
            // Fused 3D routed experts in MXFP4 (`F4` + `F8_E8M0`)
            add(
                &format!("model.layers.{layer}.mlp.experts.gate_up_proj.weight"),
                TensorDtype::F4,
                vec![4, 32, 48],
                base + 5,
            );
            add(
                &format!("model.layers.{layer}.mlp.experts.gate_up_proj.scales"),
                TensorDtype::F8_E8M0,
                vec![4, 32, 2],
                base + 6,
            );
        } else {
            // Per-expert routed tensors (`experts.0`, `experts.383`)
            for expert in [0u32, 383u32] {
                add(
                    &format!("model.layers.{layer}.mlp.experts.{expert}.down_proj.weight"),
                    TensorDtype::F4,
                    vec![48, 32],
                    base + 10 + u64::from(expert),
                );
            }
            // Per-layer split-storage Engram table
            add(
                &format!("model.layers.{layer}.engram.table.weight"),
                TensorDtype::F4,
                vec![64, 48],
                base + 20,
            );
        }
    }

    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    // Split -> verify -> stage-verify -> reassemble byte-for-byte.
    let mut opts = SplitOptions::new(
        &hf_dir,
        &store_dir,
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
            LayerRange::new(4, 6).unwrap(),
        ],
    );
    opts.chunk_size = 512;
    let manifest = split_model(&opts).unwrap();

    assert_eq!(manifest.num_layers, 6);
    assert_eq!(manifest.hidden_size, 48);
    assert_eq!(manifest.num_routed_experts, 384);
    assert_eq!(manifest.num_experts_per_tok, 32);
    assert_eq!(manifest.dtype, "F8_E4M3");
    assert_eq!(manifest.kv_bytes_per_token_per_layer, 48); // (32 + 16) * 8 bits / 8
    assert_eq!(manifest.state_width_multiplier, 4);
    assert_eq!(manifest.attn_res_blocks, Some(2));
    assert_eq!(manifest.recurrent_state_bytes_per_layer, 65536);
    assert_eq!(manifest.csa_window_size, Some(4096));
    let resident = manifest.weight_residency(&Default::default()).unwrap();
    assert_eq!(
        manifest.storage_total_bytes,
        Some(resident.storage_total_bytes)
    );
    assert_eq!(
        manifest.active_vram_weight_bytes,
        Some(resident.storage_total_bytes)
    );
    assert_eq!(
        resident.per_layer_active_vram_bytes,
        manifest.per_layer_bytes
    );
    assert_eq!(
        resident.active_vram_weight_bytes,
        resident.storage_total_bytes
    );
    assert!(manifest
        .shards
        .iter()
        .any(|s| s.shard_id == "engram" && s.kind == ShardKind::Embed));
    assert_eq!(manifest.shared_tensors.engram.len(), 2);

    // Layer 0 dense; layers 1..6 MoE (both fused and per-expert); layers 2 & 4 report split engram_bytes.
    assert!(!manifest.per_layer_stats[0].is_moe);
    for st in &manifest.per_layer_stats[1..6] {
        assert!(st.is_moe);
        assert!(st.attention_bytes > 0);
        assert!(st.moe_routed_bytes > 0);
    }
    assert!(manifest.per_layer_stats[2].engram_bytes > 0);
    assert_eq!(
        manifest.per_layer_stats[2].active_vram_bytes,
        Some(manifest.per_layer_stats[2].total_bytes)
    );
    // Only the explicitly selected tensors leave VRAM. Other Engram weights stay resident.
    let offloaded = manifest
        .weight_residency(
            &[
                "model.engram.ngram_table.weight",
                "model.engram.ngram_table.scales",
                "model.layers.2.engram.table.weight",
            ]
            .into(),
        )
        .unwrap();
    assert_eq!(offloaded.storage_total_bytes, resident.storage_total_bytes);
    assert_eq!(
        offloaded.active_vram_weight_bytes,
        resident.storage_total_bytes - 128 * 48 / 2 - 128 * 2 - 64 * 48 / 2
    );
    assert_eq!(
        offloaded.per_layer_active_vram_bytes[2],
        manifest.per_layer_stats[2].total_bytes - manifest.per_layer_stats[2].engram_bytes
    );
    assert_eq!(
        offloaded.per_layer_active_vram_bytes[4],
        manifest.per_layer_bytes[4]
    );
    for name in ["model.engram.unknown", "lm_head.weight"] {
        assert!(manifest.weight_residency(&[name].into()).is_err());
    }
    let mut discounted = manifest.clone();
    discounted.active_vram_weight_bytes = Some(offloaded.active_vram_weight_bytes);
    assert!(discounted.validate().is_err());
    discounted.active_vram_weight_bytes = manifest.active_vram_weight_bytes;
    discounted.per_layer_stats[2].active_vram_bytes =
        Some(offloaded.per_layer_active_vram_bytes[2]);
    assert!(discounted.validate().is_err());

    let mut bad_top_k = manifest.clone();
    bad_top_k.num_experts_per_tok = 33;
    assert!(bad_top_k.validate().is_err());
    assert!(pu_shards::HfModelConfig::from_json_bytes(br#"{"num_hidden_layers":1,"hidden_size":48,"vocab_size":64,"num_routed_experts":384,"num_experts_per_tok":33}"#).is_err());

    // Binary V1 manifest stays strictly within approved V1 flags/kinds in exact 176 B / 160 B records.
    let (model_bin, shard_bins) = manifest.to_binary_v1().unwrap();
    assert_eq!(model_bin.pack().unwrap().len(), MODEL_MANIFEST_V1_BYTES);
    assert_eq!(shard_bins.len(), manifest.shards.len());
    for sb in &shard_bins {
        assert_eq!(sb.pack().unwrap().len(), SHARD_MANIFEST_V1_BYTES);
    }

    let manifest_path = store_dir.join("manifest.json");
    let vrep = verify_manifest_file(&manifest_path).unwrap();
    assert_eq!(vrep.verified_tensors, tensors.len());
    let srep = verify_stage_range(&manifest_path, LayerRange::new(2, 4).unwrap()).unwrap();
    assert_eq!(srep.verified_shards, 1);

    let rrep = reassemble_model(&manifest_path, &reassembled_path).unwrap();
    assert_eq!(rrep.tensor_count, tensors.len());
    assert_safetensors_matches_original(&reassembled_path, &tensors);

    // Negative checks:
    // 1. Misaligned sub-byte F4/F6 shapes rejected fail-closed.
    assert!(TensorDtype::F4.checked_byte_len(&[3]).is_err());
    assert!(TensorDtype::F6_E2M3.checked_byte_len(&[1]).is_err());
    assert_eq!(TensorDtype::F4.checked_byte_len(&[4, 2]).unwrap(), 4);
    assert_eq!(TensorDtype::F6_E2M3.checked_byte_len(&[4]).unwrap(), 3);

    // 2. Zero state_width_multiplier rejected in manifest validation.
    let mut bad_state = manifest.clone();
    bad_state.state_width_multiplier = 0;
    assert!(bad_state.validate().is_err());

    // 3. Tampered active_vram_weight_bytes / engram_bytes rejected in manifest validation.
    let mut bad_vram = manifest.clone();
    bad_vram.active_vram_weight_bytes = Some(manifest.active_vram_weight_bytes.unwrap() + 1);
    assert!(bad_vram.validate().is_err());

    let mut bad_engram = manifest.clone();
    bad_engram.per_layer_stats[2].engram_bytes = 0;
    assert!(bad_engram.validate().is_err());

    // 4. Mismatched config.json `layer_types` length rejected.
    let bad_cfg = serde_json::json!({
        "model_type": "deepseek_v4",
        "num_hidden_layers": 6,
        "hidden_size": 48,
        "vocab_size": 64,
        "num_attention_heads": 6,
        "layer_types": ["full_attention", "kda_recurrent"]
    });
    assert!(
        pu_shards::HfModelConfig::from_json_bytes(&serde_json::to_vec(&bad_cfg).unwrap()).is_err()
    );
}

/// F3 compatibility regression test: standard dense and MoE base V1 JSON manifests omitting
/// optional frontier fields (`storage_total_bytes`, `active_vram_weight_bytes`,
/// `state_width_multiplier`, `attn_res_blocks`, `recurrent_state_bytes_per_layer`,
/// `csa_window_size`, `per_layer_stats[*].engram_bytes`, `per_layer_stats[*].active_vram_bytes`,
/// `shared_tensors.engram`) MUST validate, verify, reassemble byte-for-byte, and encode to V1
/// binary headers cleanly, while contradictory supplied values MUST still be rejected.
#[test]
fn base_v1_manifest_compatibility_omitting_optional_frontier_fields() {
    for is_moe in [false, true] {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        fs::create_dir_all(&hf_dir).unwrap();

        let original = if is_moe {
            build_sharded_moe_hf_fixture(&hf_dir)
        } else {
            build_dense_hf_fixture(&hf_dir)
        };

        let mut opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 2).unwrap(),
                LayerRange::new(2, 4).unwrap(),
            ],
        );
        opts.chunk_size = 512;
        let full_manifest = split_model(&opts).unwrap();
        let base_json: serde_json::Value =
            serde_json::from_slice(&fs::read(store_dir.join("manifest.json")).unwrap()).unwrap();

        // 1. Omit `active_vram_weight_bytes` alone.
        let mut omit_active = base_json.clone();
        omit_active
            .as_object_mut()
            .unwrap()
            .remove("active_vram_weight_bytes");
        let p_active = store_dir.join("omit_active.json");
        fs::write(&p_active, serde_json::to_vec_pretty(&omit_active).unwrap()).unwrap();
        verify_manifest_file(&p_active).unwrap();

        // 2. Omit `storage_total_bytes` alone.
        let mut omit_storage = base_json.clone();
        omit_storage
            .as_object_mut()
            .unwrap()
            .remove("storage_total_bytes");
        let p_storage = store_dir.join("omit_storage.json");
        fs::write(
            &p_storage,
            serde_json::to_vec_pretty(&omit_storage).unwrap(),
        )
        .unwrap();
        verify_manifest_file(&p_storage).unwrap();

        // 3. Omit ALL optional frontier fields simultaneously (minimal base V1 manifest).
        let mut minimal = base_json.clone();
        let obj = minimal.as_object_mut().unwrap();
        for key in [
            "state_width_multiplier",
            "attn_res_blocks",
            "recurrent_state_bytes_per_layer",
            "csa_window_size",
            "storage_total_bytes",
            "active_vram_weight_bytes",
        ] {
            obj.remove(key);
        }
        if let Some(stats) = obj
            .get_mut("per_layer_stats")
            .and_then(|v| v.as_array_mut())
        {
            for stat in stats {
                if let Some(sobj) = stat.as_object_mut() {
                    sobj.remove("engram_bytes");
                    sobj.remove("active_vram_bytes");
                }
            }
        }
        if let Some(shared) = obj
            .get_mut("shared_tensors")
            .and_then(|v| v.as_object_mut())
        {
            shared.remove("engram");
        }

        let minimal_path = store_dir.join("minimal_v1.json");
        fs::write(&minimal_path, serde_json::to_vec_pretty(&minimal).unwrap()).unwrap();

        let loaded = load_manifest_file(&minimal_path).unwrap();
        assert_eq!(loaded.storage_total_bytes, None);
        assert_eq!(loaded.active_vram_weight_bytes, None);
        assert_eq!(loaded.state_width_multiplier, 1);
        assert_eq!(loaded.recurrent_state_bytes_per_layer, 0);
        assert!(loaded
            .per_layer_stats
            .iter()
            .all(|s| s.active_vram_bytes.is_none() && s.engram_bytes == 0));

        let vrep = verify_manifest_file(&minimal_path).unwrap();
        assert_eq!(vrep.verified_tensors, original.len());
        let srep = verify_stage_range(&minimal_path, LayerRange::new(0, 2).unwrap()).unwrap();
        assert_eq!(srep.verified_shards, 1);

        let (mbin, sbins) = loaded.to_binary_v1().unwrap();
        assert_eq!(mbin.pack().unwrap().len(), MODEL_MANIFEST_V1_BYTES);
        assert_eq!(sbins.len(), full_manifest.shards.len());
        for sb in &sbins {
            assert_eq!(sb.pack().unwrap().len(), SHARD_MANIFEST_V1_BYTES);
        }

        let reassembled = tmp.path().join("minimal_reassembled.safetensors");
        reassemble_model(&minimal_path, &reassembled).unwrap();
        assert_safetensors_matches_original(&reassembled, &original);

        // 4. Contradictory supplied values MUST still be rejected fail-closed.
        let mut bad_storage = minimal.clone();
        bad_storage
            .as_object_mut()
            .unwrap()
            .insert("storage_total_bytes".to_string(), serde_json::json!(1));
        let p_bad_storage = store_dir.join("bad_storage.json");
        fs::write(
            &p_bad_storage,
            serde_json::to_vec_pretty(&bad_storage).unwrap(),
        )
        .unwrap();
        assert!(verify_manifest_file(&p_bad_storage).is_err());

        let mut bad_active = minimal.clone();
        bad_active
            .as_object_mut()
            .unwrap()
            .insert("active_vram_weight_bytes".to_string(), serde_json::json!(1));
        let p_bad_active = store_dir.join("bad_active.json");
        fs::write(
            &p_bad_active,
            serde_json::to_vec_pretty(&bad_active).unwrap(),
        )
        .unwrap();
        assert!(verify_manifest_file(&p_bad_active).is_err());

        let mut bad_layer_active = minimal;
        bad_layer_active["per_layer_stats"][0]["active_vram_bytes"] = serde_json::json!(1);
        let p_bad_layer_active = store_dir.join("bad_layer_active.json");
        fs::write(
            &p_bad_layer_active,
            serde_json::to_vec_pretty(&bad_layer_active).unwrap(),
        )
        .unwrap();
        assert!(verify_manifest_file(&p_bad_layer_active).is_err());
    }
}

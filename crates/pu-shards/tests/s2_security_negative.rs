use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

use pu_shards::{
    compute_merkle_root, encode_chunks_index, hash_chunk_leaf, load_manifest_file,
    parse_safetensors_header, reassemble_model, split_model, validate_safe_rel_path,
    verify_manifest_file, verify_stage_range, write_safetensors_from_slices, LayerRange,
    ModelManifest, ShardError, ShardKind, SplitOptions, TensorDtype, MAX_SAFETENSORS_HEADER_BYTES,
};
use tempfile::tempdir;

fn make_small_model(dir: &Path) {
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 16,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "torch_dtype": "float32"
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = BTreeMap::new();
    let mut add = |name: &str, dtype: TensorDtype, shape: Vec<u64>, fill: u8| {
        let len = dtype.checked_byte_len(&shape).unwrap() as usize;
        let data: Vec<u8> = (0..len).map(|i| fill.wrapping_add((i % 251) as u8)).collect();
        tensors.insert(name.to_string(), (dtype, shape, data));
    };

    add("model.embed_tokens.weight", TensorDtype::F32, vec![32, 16], 1);
    add("model.norm.weight", TensorDtype::F32, vec![16], 2);
    add("lm_head.weight", TensorDtype::F32, vec![32, 16], 3);

    for layer in 0..4u8 {
        add(
            &format!("model.layers.{layer}.self_attn.q_proj.weight"),
            TensorDtype::F32,
            vec![16, 16],
            10 + layer,
        );
        add(
            &format!("model.layers.{layer}.mlp.gate_proj.weight"),
            TensorDtype::F32,
            vec![16, 16],
            20 + layer,
        );
    }

    write_safetensors_from_slices(&dir.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();
}

fn split_fixture(chunk_size: u32) -> (tempfile::TempDir, std::path::PathBuf, ModelManifest) {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let out_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_dir).unwrap();
    make_small_model(&hf_dir);

    let ranges = vec![LayerRange::new(0, 2).unwrap(), LayerRange::new(2, 4).unwrap()];
    let mut opts = SplitOptions::new(&hf_dir, &out_dir, ranges);
    opts.chunk_size = chunk_size;
    opts.model_id = Some("s2-test-model".to_string());
    let manifest = split_model(&opts).unwrap();
    (tmp, out_dir, manifest)
}

/// Recompute chunks.idx and chunk_root for a tampered shard on disk (leaving `expected_tensors`
/// pinned in `manifest.json`) to prove that tensor-completeness checks catch tampering even if
/// an attacker re-hashes a modified shard.
fn rehash_tampered_shard_in_manifest(
    store_dir: &Path,
    manifest: &mut ModelManifest,
    shard_idx: usize,
) {
    let chunk_size = manifest.chunk_size as usize;
    let shard = &mut manifest.shards[shard_idx];
    let raw = fs::read(store_dir.join(&shard.relative_path)).unwrap();
    let leaves: Vec<[u8; 32]> = raw
        .chunks(chunk_size)
        .enumerate()
        .map(|(i, c)| hash_chunk_leaf(i as u32, c))
        .collect();
    let root = compute_merkle_root(&leaves).unwrap();
    fs::write(
        store_dir.join(&shard.chunks_index_path),
        encode_chunks_index(&leaves),
    )
    .unwrap();
    shard.total_bytes = raw.len() as u64;
    shard.n_chunks = leaves.len() as u32;
    shard.chunk_root = hex::encode(root);
    fs::write(
        store_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
}

#[test]
fn s2_one_bit_flip_in_header_payload_middle_and_last_byte_fails_immediately() {
    // chunk_size = 512 so layer shard (~4.5 KiB) spans ~9 chunks.
    let (_tmp, store_dir, manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");
    let layer_shard = manifest
        .shards
        .iter()
        .find(|s| s.kind == ShardKind::LayerRange)
        .unwrap();
    let shard_path = store_dir.join(&layer_shard.relative_path);
    let original = fs::read(&shard_path).unwrap();
    let header_len = u64::from_le_bytes(original[0..8].try_into().unwrap()) as usize;
    let first_payload_byte = 8 + header_len;
    let middle_chunk_byte = 512 * 3 + 17;
    let last_byte = original.len() - 1;

    for (label, pos) in [
        ("header_len byte 0", 0usize),
        ("header JSON byte", 12usize),
        ("first payload byte", first_payload_byte),
        ("middle chunk byte", middle_chunk_byte),
        ("last byte", last_byte),
    ] {
        let mut tampered = original.clone();
        tampered[pos] ^= 0x01;
        fs::write(&shard_path, &tampered).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::ChunkHashMismatch { .. }),
            "expected ChunkHashMismatch for {label} (pos {pos}), got: {err}"
        );

        let reassemble_out = store_dir.join("bad_reassemble.safetensors");
        assert!(reassemble_model(&manifest_path, &reassemble_out).is_err());
        assert!(!reassemble_out.exists());

        // Restore clean bytes before next case.
        fs::write(&shard_path, &original).unwrap();
    }

    // Restored shard must verify cleanly again.
    verify_manifest_file(&manifest_path).unwrap();
}

#[test]
fn s2_missing_required_tensor_fails_even_with_recomputed_hash() {
    let (_tmp, store_dir, mut manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");
    let shard_idx = manifest
        .shards
        .iter()
        .position(|s| s.kind == ShardKind::LayerRange)
        .unwrap();
    let stage_range = manifest.shards[shard_idx].layer_range.unwrap();
    let shard_path = store_dir.join(&manifest.shards[shard_idx].relative_path);

    // Rebuild shard file omitting its first tensor.
    let mut f = File::open(&shard_path).unwrap();
    let hdr = parse_safetensors_header(&mut f, &shard_path).unwrap();
    let raw = fs::read(&shard_path).unwrap();
    let mut reduced = BTreeMap::new();
    for (idx, (name, desc)) in hdr.tensors.iter().enumerate() {
        if idx == 0 {
            continue; // drop first required tensor
        }
        let s = (hdr.data_start + desc.data_offsets.0) as usize;
        let e = (hdr.data_start + desc.data_offsets.1) as usize;
        reduced.insert(name.clone(), (desc.dtype, desc.shape.clone(), raw[s..e].to_vec()));
    }
    write_safetensors_from_slices(&shard_path, &reduced, &BTreeMap::new()).unwrap();

    // Case A: pinned manifest (stale hash/size) fails immediately.
    assert!(verify_manifest_file(&manifest_path).is_err());

    // Case B: even if chunks.idx + chunk_root + total_bytes are updated, pinned expected_tensors rejects it!
    rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);
    let err = verify_manifest_file(&manifest_path).unwrap_err();
    assert!(
        matches!(err, ShardError::TensorListMismatch { .. }),
        "expected TensorListMismatch, got: {err}"
    );
    let stage_err = verify_stage_range(&manifest_path, stage_range).unwrap_err();
    assert!(matches!(stage_err, ShardError::TensorListMismatch { .. }));
}

#[test]
fn s2_unexpected_extra_tensor_and_wrong_shape_or_dtype_fail_verification() {
    // 1. Unexpected extra tensor inside shard
    {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let shard_idx = manifest
            .shards
            .iter()
            .position(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        let shard_path = store_dir.join(&manifest.shards[shard_idx].relative_path);

        let mut f = File::open(&shard_path).unwrap();
        let hdr = parse_safetensors_header(&mut f, &shard_path).unwrap();
        let raw = fs::read(&shard_path).unwrap();
        let mut with_extra = BTreeMap::new();
        for (name, desc) in &hdr.tensors {
            let s = (hdr.data_start + desc.data_offsets.0) as usize;
            let e = (hdr.data_start + desc.data_offsets.1) as usize;
            with_extra.insert(
                name.clone(),
                (desc.dtype, desc.shape.clone(), raw[s..e].to_vec()),
            );
        }
        with_extra.insert(
            "model.layers.0.smuggled.weight".to_string(),
            (TensorDtype::F32, vec![4], vec![0u8; 16]),
        );
        write_safetensors_from_slices(&shard_path, &with_extra, &BTreeMap::new()).unwrap();
        rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::TensorListMismatch { .. }),
            "expected TensorListMismatch for extra tensor, got: {err}"
        );
    }

    // 2. Wrong tensor shape preserving identical byte length ([16, 16] -> [8, 32])
    {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let shard_idx = manifest
            .shards
            .iter()
            .position(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        let shard_path = store_dir.join(&manifest.shards[shard_idx].relative_path);

        let mut f = File::open(&shard_path).unwrap();
        let hdr = parse_safetensors_header(&mut f, &shard_path).unwrap();
        let raw = fs::read(&shard_path).unwrap();
        let mut reshaped = BTreeMap::new();
        for (idx, (name, desc)) in hdr.tensors.iter().enumerate() {
            let s = (hdr.data_start + desc.data_offsets.0) as usize;
            let e = (hdr.data_start + desc.data_offsets.1) as usize;
            let shape = if idx == 0 {
                vec![8, 32]
            } else {
                desc.shape.clone()
            };
            reshaped.insert(name.clone(), (desc.dtype, shape, raw[s..e].to_vec()));
        }
        write_safetensors_from_slices(&shard_path, &reshaped, &BTreeMap::new()).unwrap();
        rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::TensorListMismatch { .. }),
            "expected TensorListMismatch for wrong shape, got: {err}"
        );
    }

    // 3. Wrong tensor dtype preserving identical byte length (F32 [16, 16] -> BF16 [16, 32])
    {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let shard_idx = manifest
            .shards
            .iter()
            .position(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        let shard_path = store_dir.join(&manifest.shards[shard_idx].relative_path);

        let mut f = File::open(&shard_path).unwrap();
        let hdr = parse_safetensors_header(&mut f, &shard_path).unwrap();
        let raw = fs::read(&shard_path).unwrap();
        let mut retyped = BTreeMap::new();
        for (idx, (name, desc)) in hdr.tensors.iter().enumerate() {
            let s = (hdr.data_start + desc.data_offsets.0) as usize;
            let e = (hdr.data_start + desc.data_offsets.1) as usize;
            let (dtype, shape) = if idx == 0 {
                (TensorDtype::BF16, vec![16, 32])
            } else {
                (desc.dtype, desc.shape.clone())
            };
            retyped.insert(name.clone(), (dtype, shape, raw[s..e].to_vec()));
        }
        write_safetensors_from_slices(&shard_path, &retyped, &BTreeMap::new()).unwrap();
        rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::TensorListMismatch { .. }),
            "expected TensorListMismatch for wrong dtype, got: {err}"
        );
    }
}

#[test]
fn s2_path_traversal_and_unsafe_manifest_paths_rejected_before_open() {
    let malicious_paths = [
        "../escape.safetensors",
        "a/../../b.safetensors",
        "/etc/passwd",
        r"sub\evil.safetensors",
        "CON.safetensors",
        "shards/nul.safetensors",
        "shards/COM1.safetensors",
        "shards/LPT9.chunks.idx",
        "shards/./layers_0000_0002.safetensors",
        "shards/bad\0name.safetensors",
        "shards/bad\nname.safetensors",
        "C:/windows/system32/evil.safetensors",
        "shards//double.safetensors",
        "",
    ];

    for bad in malicious_paths {
        assert!(
            matches!(validate_safe_rel_path(bad), Err(ShardError::UnsafePath { .. })),
            "validate_safe_rel_path must reject {bad:?}"
        );
    }

    // Inject each malicious path into a real manifest.json and verify fail-closed rejection.
    let (_tmp, store_dir, base_manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");

    for bad in [
        "../escape.safetensors",
        "a/../../b.safetensors",
        "/etc/passwd",
        r"sub\evil.safetensors",
        "CON.safetensors",
    ] {
        let mut m = base_manifest.clone();
        m.shards[0].relative_path = bad.to_string();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::UnsafePath { .. }),
            "expected UnsafePath for relative_path={bad:?}, got: {err}"
        );

        let mut m2 = base_manifest.clone();
        m2.shards[0].chunks_index_path = bad.to_string();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m2).unwrap()).unwrap();
        let err2 = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err2, ShardError::UnsafePath { .. }),
            "expected UnsafePath for chunks_index_path={bad:?}, got: {err2}"
        );
    }

    // Duplicate shard path in manifest must also fail.
    let mut dup = base_manifest;
    dup.shards[1].relative_path = dup.shards[0].relative_path.clone();
    fs::write(&manifest_path, serde_json::to_vec_pretty(&dup).unwrap()).unwrap();
    let err = verify_manifest_file(&manifest_path).unwrap_err();
    assert!(matches!(err, ShardError::DuplicateShardPath(_)));
}

#[cfg(unix)]
#[test]
fn s2_symlink_attacks_rejected_immediately() {
    use std::os::unix::fs::symlink;

    // 1. Shard file is a symlink pointing to a valid file OUTSIDE the store
    {
        let (tmp, store_dir, manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let shard_path = store_dir.join(&manifest.shards[0].relative_path);
        let outside_copy = tmp.path().join("outside_valid.safetensors");
        fs::copy(&shard_path, &outside_copy).unwrap();
        fs::remove_file(&shard_path).unwrap();
        symlink(&outside_copy, &shard_path).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::SymlinkNotAllowed(_)),
            "expected SymlinkNotAllowed for external shard symlink, got: {err}"
        );
    }

    // 2. Shard file is a symlink pointing to a valid file INSIDE the store
    {
        let (_tmp, store_dir, manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let shard_path = store_dir.join(&manifest.shards[0].relative_path);
        let inside_copy = store_dir.join("shards/real_copy.safetensors");
        fs::copy(&shard_path, &inside_copy).unwrap();
        fs::remove_file(&shard_path).unwrap();
        symlink(&inside_copy, &shard_path).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::SymlinkNotAllowed(_)),
            "expected SymlinkNotAllowed for internal shard symlink, got: {err}"
        );
    }

    // 3. Parent directory (`shards/`) is a symlink to a real directory containing valid shards
    {
        let (tmp, store_dir, _manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let real_shards_dir = tmp.path().join("relocated_shards");
        fs::rename(store_dir.join("shards"), &real_shards_dir).unwrap();
        symlink(&real_shards_dir, store_dir.join("shards")).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::SymlinkNotAllowed(_)),
            "expected SymlinkNotAllowed for symlinked parent dir, got: {err}"
        );
    }

    // 4. `chunks.idx` is a symlink
    {
        let (tmp, store_dir, manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let idx_path = store_dir.join(&manifest.shards[0].chunks_index_path);
        let outside_idx = tmp.path().join("outside.chunks.idx");
        fs::copy(&idx_path, &outside_idx).unwrap();
        fs::remove_file(&idx_path).unwrap();
        symlink(&outside_idx, &idx_path).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
    }

    // 5. `manifest.json` itself is a symlink
    {
        let (tmp, store_dir, _manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let outside_manifest = tmp.path().join("outside_manifest.json");
        fs::copy(&manifest_path, &outside_manifest).unwrap();
        fs::remove_file(&manifest_path).unwrap();
        symlink(&outside_manifest, &manifest_path).unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
    }

    // 6. Input model file during `split_model` is a symlink
    {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let out_dir = tmp.path().join("out");
        fs::create_dir_all(&hf_dir).unwrap();
        make_small_model(&hf_dir);
        let real_model = tmp.path().join("real.safetensors");
        fs::rename(hf_dir.join("model.safetensors"), &real_model).unwrap();
        symlink(&real_model, hf_dir.join("model.safetensors")).unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &out_dir,
            vec![LayerRange::new(0, 2).unwrap(), LayerRange::new(2, 4).unwrap()],
        );
        let err = split_model(&opts).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
    }
}

#[test]
fn s2_truncated_oversized_shard_and_corrupt_chunks_idx_rejected() {
    let (_tmp, store_dir, manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");
    let shard = &manifest.shards[0];
    let shard_path = store_dir.join(&shard.relative_path);
    let idx_path = store_dir.join(&shard.chunks_index_path);
    let orig_shard = fs::read(&shard_path).unwrap();
    let orig_idx = fs::read(&idx_path).unwrap();

    // 1. Truncated shard file (-1 byte)
    fs::write(&shard_path, &orig_shard[..orig_shard.len() - 1]).unwrap();
    assert!(matches!(
        verify_manifest_file(&manifest_path),
        Err(ShardError::FileSizeMismatch { .. })
    ));

    // 2. Oversized shard file (+1 byte)
    let mut oversized = orig_shard.clone();
    oversized.push(0x42);
    fs::write(&shard_path, &oversized).unwrap();
    assert!(matches!(
        verify_manifest_file(&manifest_path),
        Err(ShardError::FileSizeMismatch { .. })
    ));
    fs::write(&shard_path, &orig_shard).unwrap();

    // 3. 1-bit flip inside chunks.idx -> MerkleRootMismatch
    let mut bad_idx = orig_idx.clone();
    bad_idx[0] ^= 0x01;
    fs::write(&idx_path, &bad_idx).unwrap();
    assert!(matches!(
        verify_manifest_file(&manifest_path),
        Err(ShardError::MerkleRootMismatch { .. })
    ));

    // 4. Truncated chunks.idx -> ChunksIndexMismatch
    fs::write(&idx_path, &orig_idx[..orig_idx.len() - 1]).unwrap();
    assert!(matches!(
        verify_manifest_file(&manifest_path),
        Err(ShardError::ChunksIndexMismatch { .. })
    ));

    // 5. Oversized chunks.idx -> ChunksIndexMismatch
    let mut over_idx = orig_idx.clone();
    over_idx.extend_from_slice(&[0u8; 32]);
    fs::write(&idx_path, &over_idx).unwrap();
    assert!(matches!(
        verify_manifest_file(&manifest_path),
        Err(ShardError::ChunksIndexMismatch { .. })
    ));
}

#[test]
fn s2_hostile_safetensors_headers_rejected_before_allocation() {
    let tmp = tempdir().unwrap();

    // 1. Oversize header length (MAX + 1 and u64::MAX) rejected before allocation
    for claimed_len in [MAX_SAFETENSORS_HEADER_BYTES + 1, u64::MAX] {
        let p = tmp.path().join(format!("oversize_{claimed_len}.safetensors"));
        let mut f = File::create(&p).unwrap();
        f.write_all(&claimed_len.to_le_bytes()).unwrap();
        f.write_all(b"{}").unwrap();
        let mut rf = File::open(&p).unwrap();
        let err = parse_safetensors_header(&mut rf, &p).unwrap_err();
        assert!(matches!(err, ShardError::HeaderTooLarge { .. }));
    }

    // 2. Overflowing tensor shape [u64::MAX, 2]
    {
        let p = tmp.path().join("overflow_shape.safetensors");
        let hdr = format!(
            r#"{{"t":{{"dtype":"F32","shape":[{},2],"data_offsets":[0,0]}}}}"#,
            u64::MAX
        );
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        let mut rf = File::open(&p).unwrap();
        let err = parse_safetensors_header(&mut rf, &p).unwrap_err();
        assert!(matches!(err, ShardError::ArithmeticOverflow(_)));
    }

    // 3. Overlapping tensor data_offsets
    {
        let p = tmp.path().join("overlap.safetensors");
        let hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#;
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&[0u8; 12]).unwrap();
        let mut rf = File::open(&p).unwrap();
        let err = parse_safetensors_header(&mut rf, &p).unwrap_err();
        assert!(matches!(err, ShardError::OverlappingTensorData { .. }));
    }

    // 4. Out-of-bounds data_offsets
    {
        let p = tmp.path().join("oob.safetensors");
        let hdr = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&[0u8; 8]).unwrap(); // only 8 bytes, claims 16
        let mut rf = File::open(&p).unwrap();
        let err = parse_safetensors_header(&mut rf, &p).unwrap_err();
        assert!(matches!(err, ShardError::InvalidTensorBounds { .. }));
    }

    // 5. Trailing unreferenced garbage bytes
    {
        let p = tmp.path().join("trailing.safetensors");
        let hdr = r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        f.write_all(&[0u8; 12]).unwrap(); // 4 trailing garbage bytes
        let mut rf = File::open(&p).unwrap();
        let err = parse_safetensors_header(&mut rf, &p).unwrap_err();
        assert!(matches!(err, ShardError::InvalidSafetensorsHeader(_)));
    }
}

#[test]
fn s2_invalid_layer_ranges_and_unclassified_tensors_rejected() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    fs::create_dir_all(&hf_dir).unwrap();
    make_small_model(&hf_dir);

    let bad_range_sets = [
        vec![],                                                           // empty
        vec![LayerRange { start: 0, end: 1 }, LayerRange { start: 2, end: 4 }], // gap
        vec![LayerRange { start: 0, end: 3 }, LayerRange { start: 2, end: 4 }], // overlap
        vec![LayerRange { start: 1, end: 4 }],                            // missing start 0
        vec![LayerRange { start: 0, end: 3 }],                            // missing tail
        vec![LayerRange { start: 2, end: 4 }, LayerRange { start: 0, end: 2 }], // out of order
        vec![LayerRange { start: 0, end: 2 }, LayerRange { start: 2, end: 5 }], // exceeds num_layers
        vec![LayerRange { start: 2, end: 2 }],                            // empty span
        vec![LayerRange { start: 3, end: 1 }],                            // reversed span
    ];

    for (i, ranges) in bad_range_sets.into_iter().enumerate() {
        let out_dir = tmp.path().join(format!("bad_ranges_{i}"));
        let opts = SplitOptions::new(&hf_dir, &out_dir, ranges);
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidLayerRanges(_)),
            "case {i} expected InvalidLayerRanges, got: {err}"
        );
    }

    // Unclassified tensor in source model must be rejected rather than silently dropped.
    let hf_unclassified = tmp.path().join("hf_unclassified");
    fs::create_dir_all(&hf_unclassified).unwrap();
    make_small_model(&hf_unclassified);
    let mut f = File::open(hf_unclassified.join("model.safetensors")).unwrap();
    let hdr = parse_safetensors_header(&mut f, &hf_unclassified.join("model.safetensors")).unwrap();
    let raw = fs::read(hf_unclassified.join("model.safetensors")).unwrap();
    let mut tensors = BTreeMap::new();
    for (name, desc) in &hdr.tensors {
        let s = (hdr.data_start + desc.data_offsets.0) as usize;
        let e = (hdr.data_start + desc.data_offsets.1) as usize;
        tensors.insert(name.clone(), (desc.dtype, desc.shape.clone(), raw[s..e].to_vec()));
    }
    tensors.insert(
        "mystery.unknown.weight".to_string(),
        (TensorDtype::F32, vec![4], vec![0u8; 16]),
    );
    write_safetensors_from_slices(
        &hf_unclassified.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let opts = SplitOptions::new(
        &hf_unclassified,
        tmp.path().join("out_unclassified"),
        vec![LayerRange::new(0, 2).unwrap(), LayerRange::new(2, 4).unwrap()],
    );
    let err = split_model(&opts).unwrap_err();
    assert!(matches!(err, ShardError::UnclassifiedTensor(_)));

    // Sanity check load_manifest_file rejects corrupted JSON gracefully.
    let bad_manifest = tmp.path().join("corrupt.json");
    fs::write(&bad_manifest, b"{not valid json").unwrap();
    assert!(matches!(
        load_manifest_file(&bad_manifest),
        Err(ShardError::Json { .. })
    ));
}

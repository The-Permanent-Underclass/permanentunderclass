use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::Command;

use pu_shards::{
    compute_merkle_root, encode_chunks_index, hash_chunk_leaf, load_manifest_file,
    parse_safetensors_header, reassemble_model, split_model, validate_safe_rel_path,
    verify_manifest_file, verify_shard_entry, verify_stage_range, write_safetensors_from_slices,
    ExpectedTensor, HfModelConfig, LayerRange, ModelManifest, ShardEntry, ShardError, ShardKind,
    SplitOptions, TensorDtype, MAX_CHUNK_SIZE, MAX_CONFIG_ARCHITECTURES, MAX_CONFIG_JSON_BYTES,
    MAX_INDEX_JSON_BYTES, MAX_MANIFEST_EXPANDED_BYTES, MAX_MANIFEST_JSON_BYTES,
    MAX_METADATA_ENTRIES, MAX_METADATA_EXPANDED_BYTES, MAX_MODEL_LAYERS, MAX_PATH_COMPONENT_BYTES,
    MAX_REL_PATH_BYTES, MAX_REL_PATH_DEPTH, MAX_SAFETENSORS_HEADER_BYTES, MAX_TENSOR_RANK,
};
use tempfile::tempdir;

fn make_small_model(dir: &Path) {
    make_small_model_with_seed(dir, 0);
}

fn make_small_model_with_seed(dir: &Path, seed: u8) {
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
        let data: Vec<u8> = (0..len)
            .map(|i| fill.wrapping_add(seed).wrapping_add((i % 251) as u8))
            .collect();
        tensors.insert(name.to_string(), (dtype, shape, data));
    };

    add(
        "model.embed_tokens.weight",
        TensorDtype::F32,
        vec![32, 16],
        1,
    );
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

    let ranges = vec![
        LayerRange::new(0, 2).unwrap(),
        LayerRange::new(2, 4).unwrap(),
    ];
    let mut opts = SplitOptions::new(&hf_dir, &out_dir, ranges);
    opts.chunk_size = chunk_size;
    opts.model_id = Some("s2-test-model".to_string());
    let manifest = split_model(&opts).unwrap();
    (tmp, out_dir, manifest)
}

/// Make a disposable published store file in `tempdir()` writable before an intentional
/// corruption test mutates it (immutable stores are published read-only `0o444 & !umask`).
fn make_writable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut perms = meta.permissions();
            perms.set_mode(perms.mode() | 0o200);
            fs::set_permissions(path, perms).unwrap();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = path;
    }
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
    let idx_path = store_dir.join(&shard.chunks_index_path);
    make_writable(&idx_path);
    fs::write(&idx_path, encode_chunks_index(&leaves)).unwrap();
    shard.total_bytes = raw.len() as u64;
    shard.n_chunks = leaves.len() as u32;
    shard.chunk_root = hex::encode(root);
    let manifest_path = store_dir.join("manifest.json");
    make_writable(&manifest_path);
    fs::write(
        &manifest_path,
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
    make_writable(&shard_path);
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
        reduced.insert(
            name.clone(),
            (desc.dtype, desc.shape.clone(), raw[s..e].to_vec()),
        );
    }
    fs::remove_file(&shard_path).unwrap();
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

    // Case C: pad the reduced JSON header with legal whitespace to restore
    // the original file size. Only the authenticated inventory reveals the omission.
    let mut padded = fs::read(&shard_path).unwrap();
    let header_len = u64::from_le_bytes(padded[..8].try_into().unwrap()) as usize;
    let padding = raw.len() - padded.len();
    padded.splice(
        8 + header_len..8 + header_len,
        std::iter::repeat_n(b' ', padding),
    );
    padded[..8].copy_from_slice(&((header_len + padding) as u64).to_le_bytes());
    fs::write(&shard_path, padded).unwrap();
    rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);
    manifest.validate().unwrap();
    let missing = hdr.tensors.keys().next().unwrap();
    for err in [
        verify_manifest_file(&manifest_path).unwrap_err(),
        verify_stage_range(&manifest_path, stage_range).unwrap_err(),
    ] {
        assert!(
            matches!(err, ShardError::TensorListMismatch { shard_id, details }
            if shard_id == manifest.shards[shard_idx].shard_id
            && details == format!("missing required tensor '{missing}'"))
        );
    }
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
        fs::remove_file(&shard_path).unwrap();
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
        fs::remove_file(&shard_path).unwrap();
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
        fs::remove_file(&shard_path).unwrap();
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
            matches!(
                validate_safe_rel_path(bad),
                Err(ShardError::UnsafePath { .. })
            ),
            "validate_safe_rel_path must reject {bad:?}"
        );
    }

    // Inject each malicious path into a real manifest.json and verify fail-closed rejection.
    let (_tmp, store_dir, base_manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");

    make_writable(&manifest_path);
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
            vec![
                LayerRange::new(0, 2).unwrap(),
                LayerRange::new(2, 4).unwrap(),
            ],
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
    make_writable(&shard_path);
    make_writable(&idx_path);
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
        let p = tmp
            .path()
            .join(format!("oversize_{claimed_len}.safetensors"));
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
        vec![], // empty
        vec![
            LayerRange { start: 0, end: 1 },
            LayerRange { start: 2, end: 4 },
        ], // gap
        vec![
            LayerRange { start: 0, end: 3 },
            LayerRange { start: 2, end: 4 },
        ], // overlap
        vec![LayerRange { start: 1, end: 4 }], // missing start 0
        vec![LayerRange { start: 0, end: 3 }], // missing tail
        vec![
            LayerRange { start: 2, end: 4 },
            LayerRange { start: 0, end: 2 },
        ], // out of order
        vec![
            LayerRange { start: 0, end: 2 },
            LayerRange { start: 2, end: 5 },
        ], // exceeds num_layers
        vec![LayerRange { start: 2, end: 2 }], // empty span
        vec![LayerRange { start: 3, end: 1 }], // reversed span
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
        tensors.insert(
            name.clone(),
            (desc.dtype, desc.shape.clone(), raw[s..e].to_vec()),
        );
    }
    tensors.insert(
        "mystery.unknown.weight".to_string(),
        (TensorDtype::F32, vec![4], vec![0u8; 16]),
    );
    fs::remove_file(hf_unclassified.join("model.safetensors")).unwrap();
    write_safetensors_from_slices(
        &hf_unclassified.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let opts = SplitOptions::new(
        &hf_unclassified,
        tmp.path().join("out_unclassified"),
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
        ],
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

#[test]
fn s2_swapped_layer_ranges_incomplete_layers_and_contradictory_metadata_rejected() {
    // 1. Swapping layer_range labels between two valid shards without modifying any shard bytes
    //    or hashes must fail full verify, stage verify, AND direct verify_shard_entry.
    {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let layer_indices: Vec<usize> = manifest
            .shards
            .iter()
            .enumerate()
            .filter(|(_, s)| s.kind == ShardKind::LayerRange)
            .map(|(i, _)| i)
            .collect();
        assert_eq!(layer_indices.len(), 2);
        let r0 = manifest.shards[layer_indices[0]].layer_range;
        let r1 = manifest.shards[layer_indices[1]].layer_range;
        manifest.shards[layer_indices[0]].layer_range = r1;
        manifest.shards[layer_indices[1]].layer_range = r0;
        make_writable(&manifest_path);
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_shard_entry(&store_dir, &manifest, &manifest.shards[layer_indices[0]]),
            Err(ShardError::ManifestValidation(_))
        ));
    }

    // 2. Contradictory metadata (zeroed per_layer_bytes, empty per_layer_stats, invalid dtype,
    //    mismatched shared_tensors) must be rejected before accepting a manifest.
    {
        let (_tmp, store_dir, base) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        make_writable(&manifest_path);

        // Zeroed per_layer_bytes
        let mut m = base.clone();
        m.per_layer_bytes = vec![0; m.num_layers as usize];
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));

        // Empty per_layer_stats
        let mut m = base.clone();
        m.per_layer_stats.clear();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));

        // Invalid model dtype
        let mut m = base.clone();
        m.dtype = "NOT_A_REAL_DTYPE".to_string();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));

        // Mismatched shared_tensors boundary summary
        let mut m = base;
        m.shared_tensors.embed.clear();
        fs::write(&manifest_path, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));
    }

    // 3. Incomplete source model (2 layers configured, only layer 0 present) rejected during split.
    {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("incomplete_hf");
        let out_dir = tmp.path().join("incomplete_out");
        fs::create_dir_all(&hf_dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0u8; 256]),
        );
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let opts = SplitOptions::new(&hf_dir, &out_dir, vec![LayerRange::new(0, 2).unwrap()]);
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidConfig(_)),
            "expected InvalidConfig for missing layer 1 tensors, got: {err}"
        );
        assert!(!out_dir.exists());
    }
}

#[test]
fn s2_bounded_resource_checks_reject_oversize_index_metadata_and_layer_counts() {
    // 1. Huge sparse chunks.idx (2 GiB when 32 B expected) rejected BEFORE reading/allocation.
    {
        let (_tmp, store_dir, manifest) = split_fixture(1_048_576);
        let manifest_path = store_dir.join("manifest.json");
        let idx_path = store_dir.join(&manifest.shards[0].chunks_index_path);
        make_writable(&idx_path);
        let expected_idx_bytes = u64::from(manifest.shards[0].n_chunks) * 32;
        let sparse_len = 2 * 1024 * 1024 * 1024u64; // 2 GiB sparse file
        let f = File::create(&idx_path).unwrap();
        f.set_len(sparse_len).unwrap();
        drop(f);

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(
                err,
                ShardError::ChunksIndexMismatch {
                    expected_bytes,
                    actual_bytes,
                    ..
                } if expected_bytes == expected_idx_bytes && actual_bytes == sparse_len
            ),
            "expected ChunksIndexMismatch before reading 2 GiB sparse index, got: {err}"
        );

        // Also confirm CLI reports ChunksIndexMismatch cleanly (not OOM).
        let bin = env!("CARGO_BIN_EXE_pu-shards");
        let out = Command::new(bin)
            .args(["verify", "--manifest", manifest_path.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!out.status.success());
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("chunks index size mismatch"),
            "unexpected CLI stderr: {stderr}"
        );
    }

    // 2. Oversize sparse manifest.json, config.json, and model.safetensors.index.json rejected
    //    BEFORE allocation with FileTooLarge.
    {
        let tmp = tempdir().unwrap();
        let big_manifest = tmp.path().join("manifest.json");
        File::create(&big_manifest)
            .unwrap()
            .set_len(MAX_MANIFEST_JSON_BYTES + 1)
            .unwrap();
        assert!(matches!(
            load_manifest_file(&big_manifest),
            Err(ShardError::FileTooLarge { .. })
        ));

        let hf_cfg = tmp.path().join("hf_big_cfg");
        fs::create_dir_all(&hf_cfg).unwrap();
        File::create(hf_cfg.join("config.json"))
            .unwrap()
            .set_len(MAX_CONFIG_JSON_BYTES + 1)
            .unwrap();
        let opts = SplitOptions::new(
            &hf_cfg,
            tmp.path().join("out_big_cfg"),
            vec![LayerRange::new(0, 1).unwrap()],
        );
        assert!(matches!(
            split_model(&opts),
            Err(ShardError::FileTooLarge { .. })
        ));

        let hf_idx = tmp.path().join("hf_big_idx");
        fs::create_dir_all(&hf_idx).unwrap();
        make_small_model(&hf_idx);
        File::create(hf_idx.join("model.safetensors.index.json"))
            .unwrap()
            .set_len(MAX_INDEX_JSON_BYTES + 1)
            .unwrap();
        let opts = SplitOptions::new(
            &hf_idx,
            tmp.path().join("out_big_idx"),
            vec![LayerRange::new(0, 4).unwrap()],
        );
        assert!(matches!(
            split_model(&opts),
            Err(ShardError::FileTooLarge { .. })
        ));
    }

    // 3. Unbounded num_hidden_layers (> MAX_MODEL_LAYERS) rejected BEFORE vector allocation.
    {
        let tmp = tempdir().unwrap();
        for bad_layers in [MAX_MODEL_LAYERS + 1, u32::MAX] {
            let hf_dir = tmp.path().join(format!("hf_layers_{bad_layers}"));
            fs::create_dir_all(&hf_dir).unwrap();
            let config = serde_json::json!({
                "model_type": "llama",
                "num_hidden_layers": bad_layers,
                "hidden_size": 16,
                "vocab_size": 32
            });
            fs::write(
                hf_dir.join("config.json"),
                serde_json::to_vec_pretty(&config).unwrap(),
            )
            .unwrap();
            let opts = SplitOptions::new(
                &hf_dir,
                tmp.path().join(format!("out_layers_{bad_layers}")),
                vec![LayerRange::new(0, bad_layers).unwrap()],
            );
            assert!(matches!(
                split_model(&opts),
                Err(ShardError::InvalidConfig(_))
            ));
        }
    }

    // 4. Direct public verify_shard_entry validates chunk_size fail-closed.
    {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let shard = manifest.shards[0].clone();
        for bad_chunk_size in [0u32, MAX_CHUNK_SIZE + 1] {
            manifest.chunk_size = bad_chunk_size;
            assert!(matches!(
                verify_shard_entry(&store_dir, &manifest, &shard),
                Err(ShardError::InvalidChunkSize { .. })
            ));
        }
    }

    // 5. Exact official safetensors 0.6.2 header limit (100,000,000 bytes, not 104,857,600).
    {
        assert_eq!(MAX_SAFETENSORS_HEADER_BYTES, 100_000_000);
        let tmp = tempdir().unwrap();
        let p = tmp.path().join("over_100mb.safetensors");
        let mut f = File::create(&p).unwrap();
        f.write_all(&100_000_001u64.to_le_bytes()).unwrap();
        f.write_all(b"{}").unwrap();
        let mut rf = File::open(&p).unwrap();
        assert!(matches!(
            parse_safetensors_header(&mut rf, &p),
            Err(ShardError::HeaderTooLarge {
                size: 100_000_001,
                max: 100_000_000
            })
        ));
    }
}

#[cfg(unix)]
#[test]
fn s2_symlink_ancestor_directories_rejected_for_input_store_and_output() {
    use std::os::unix::fs::symlink;

    let tmp = tempdir().unwrap();
    let real_root = tmp.path().join("real");
    let alias_root = tmp.path().join("alias");
    let hf_dir = real_root.join("hf");
    let store_dir = real_root.join("store");
    fs::create_dir_all(&hf_dir).unwrap();
    make_small_model(&hf_dir);
    symlink(&real_root, &alias_root).unwrap();

    // Create a valid store under real_root/store.
    let ranges = vec![
        LayerRange::new(0, 2).unwrap(),
        LayerRange::new(2, 4).unwrap(),
    ];
    let opts = SplitOptions::new(&hf_dir, &store_dir, ranges.clone());
    split_model(&opts).unwrap();

    // 1. Verification & reassembly through symlinked ancestor `alias/store/manifest.json` must fail.
    let alias_manifest = alias_root.join("store/manifest.json");
    assert!(matches!(
        verify_manifest_file(&alias_manifest),
        Err(ShardError::SymlinkNotAllowed(_))
    ));
    assert!(matches!(
        verify_stage_range(&alias_manifest, LayerRange::new(0, 2).unwrap()),
        Err(ShardError::SymlinkNotAllowed(_))
    ));
    let reassemble_target = tmp.path().join("never_written.safetensors");
    assert!(matches!(
        reassemble_model(&alias_manifest, &reassemble_target),
        Err(ShardError::SymlinkNotAllowed(_))
    ));
    assert!(!reassemble_target.exists());

    // 2. Splitting to `alias/other-store` must reject with SymlinkNotAllowed and write NOTHING in `real/`.
    let alias_out = alias_root.join("other-store");
    let err = split_model(&SplitOptions::new(&hf_dir, &alias_out, ranges.clone())).unwrap_err();
    assert!(
        matches!(err, ShardError::SymlinkNotAllowed(_)),
        "expected SymlinkNotAllowed for symlinked output ancestor, got: {err}"
    );
    assert!(
        !real_root.join("other-store").exists(),
        "split through symlink ancestor must not create directories in linked tree"
    );

    // 3. Reassembling to `alias/nested/out.safetensors` must reject and create NOTHING in `real/`.
    let alias_reassemble_out = alias_root.join("nested/out.safetensors");
    let err =
        reassemble_model(&store_dir.join("manifest.json"), &alias_reassemble_out).unwrap_err();
    assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
    assert!(!real_root.join("nested").exists());

    // 4. Splitting from `alias/hf` (symlinked input ancestor) must reject.
    let err = split_model(&SplitOptions::new(
        alias_root.join("hf"),
        tmp.path().join("out_from_alias_input"),
        ranges.clone(),
    ))
    .unwrap_err();
    assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
    assert!(!tmp.path().join("out_from_alias_input").exists());

    // 5. CLI verification and split through relative symlink paths must also fail with zero writes.
    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let cli_verify = Command::new(bin)
        .current_dir(tmp.path())
        .args(["verify", "--manifest", "alias/store/manifest.json"])
        .output()
        .unwrap();
    assert!(!cli_verify.status.success());

    let cli_split = Command::new(bin)
        .current_dir(tmp.path())
        .args([
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            "alias/cli-other-store",
            "--ranges",
            "0-2,2-4",
        ])
        .output()
        .unwrap();
    assert!(!cli_split.status.success());
    assert!(!real_root.join("cli-other-store").exists());

    // 6. Broken symlink `model.safetensors.index.json` inside input dir must fail (never fall through).
    let broken_hf = tmp.path().join("broken_idx_hf");
    fs::create_dir_all(&broken_hf).unwrap();
    make_small_model(&broken_hf);
    symlink(
        tmp.path().join("does_not_exist.json"),
        broken_hf.join("model.safetensors.index.json"),
    )
    .unwrap();
    let err = split_model(&SplitOptions::new(
        &broken_hf,
        tmp.path().join("broken_idx_out"),
        ranges,
    ))
    .unwrap_err();
    assert!(matches!(err, ShardError::SymlinkNotAllowed(_)));
}

#[test]
fn s2_failed_or_repeat_split_preserves_existing_immutable_store_without_part_files() {
    let tmp = tempdir().unwrap();
    let hf_a = tmp.path().join("hf_a");
    let hf_b_bad_kv = tmp.path().join("hf_b_bad_kv");
    let hf_b_valid = tmp.path().join("hf_b_valid");
    let store_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_a).unwrap();
    fs::create_dir_all(&hf_b_bad_kv).unwrap();
    fs::create_dir_all(&hf_b_valid).unwrap();

    make_small_model_with_seed(&hf_a, 0);
    make_small_model_with_seed(&hf_b_bad_kv, 17);
    make_small_model_with_seed(&hf_b_valid, 42);

    // Set KV heads/head_dim in hf_b_bad_kv so kv_bytes exceeds u32::MAX.
    let bad_cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 4,
        "hidden_size": 16,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 1_000_000,
        "head_dim": 10_000,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_b_bad_kv.join("config.json"),
        serde_json::to_vec_pretty(&bad_cfg).unwrap(),
    )
    .unwrap();

    let ranges = vec![
        LayerRange::new(0, 2).unwrap(),
        LayerRange::new(2, 4).unwrap(),
    ];
    let manifest_a = split_model(&SplitOptions::new(&hf_a, &store_dir, ranges.clone())).unwrap();

    // Snapshot every published file in `store_dir`.
    let manifest_path = store_dir.join("manifest.json");
    let orig_manifest_bytes = fs::read(&manifest_path).unwrap();
    let mut orig_files = BTreeMap::new();
    for s in &manifest_a.shards {
        orig_files.insert(
            s.relative_path.clone(),
            fs::read(store_dir.join(&s.relative_path)).unwrap(),
        );
        orig_files.insert(
            s.chunks_index_path.clone(),
            fs::read(store_dir.join(&s.chunks_index_path)).unwrap(),
        );
    }

    // Attempt 1: split with unencodable KV size into the existing store -> must fail!
    assert!(split_model(&SplitOptions::new(&hf_b_bad_kv, &store_dir, ranges.clone())).is_err());

    // Attempt 2: split valid changed model into the existing store -> must refuse clobber!
    let err = split_model(&SplitOptions::new(&hf_b_valid, &store_dir, ranges)).unwrap_err();
    assert!(
        matches!(err, ShardError::AlreadyExists(_)),
        "expected AlreadyExists on repeat split into published store, got: {err}"
    );

    // Original manifest and every shard + index file must remain byte-identical and verifiable.
    assert_eq!(fs::read(&manifest_path).unwrap(), orig_manifest_bytes);
    for (rel, expected_bytes) in &orig_files {
        assert_eq!(fs::read(store_dir.join(rel)).unwrap(), *expected_bytes);
    }
    verify_manifest_file(&manifest_path).unwrap();

    // Zero `.part` files left behind in store or shards/.
    for dir in [&store_dir, &store_dir.join("shards")] {
        for entry in fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(!name.ends_with(".part"), "leftover .part file: {name}");
        }
    }
}

#[test]
fn s2_duplicate_source_tensors_and_duplicate_json_keys_rejected() {
    let tmp = tempdir().unwrap();

    // 1. Two referenced sharded files physically containing the same tensor name with conflicting bytes.
    {
        let hf_dir = tmp.path().join("dup_sharded_hf");
        fs::create_dir_all(&hf_dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut f1 = BTreeMap::new();
        f1.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0xAAu8; 256]),
        );
        let mut f2 = BTreeMap::new();
        // Conflicting duplicate of layer 0 tensor inside file 2!
        f2.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0xBBu8; 256]),
        );
        f2.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0xCCu8; 256]),
        );

        write_safetensors_from_slices(&hf_dir.join("part1.safetensors"), &f1, &BTreeMap::new())
            .unwrap();
        write_safetensors_from_slices(&hf_dir.join("part2.safetensors"), &f2, &BTreeMap::new())
            .unwrap();

        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "part1.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "part2.safetensors"
            }
        });
        fs::write(
            hf_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&index).unwrap(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            tmp.path().join("dup_sharded_out"),
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::DuplicateTensor(_)),
            "expected DuplicateTensor for conflicting physical tensor across files, got: {err}"
        );
    }

    // 2. Duplicate tensor key inside a safetensors header JSON (both malformed-first and valid-first).
    for (label, hdr_json) in [
        (
            "malformed first duplicate",
            r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"BAD"},"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ),
        (
            "valid duplicate tensor keys",
            r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ),
        (
            "duplicate __metadata__ key",
            r#"{"__metadata__":{"a":"1"},"__metadata__":{"b":"2"},"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ),
        (
            "duplicate key inside __metadata__",
            r#"{"__metadata__":{"a":"1","a":"2"},"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        ),
    ] {
        let p = tmp
            .path()
            .join(format!("{}.safetensors", label.replace(' ', "_")));
        let mut f = File::create(&p).unwrap();
        f.write_all(&(hdr_json.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_json.as_bytes()).unwrap();
        f.write_all(&[0u8; 8]).unwrap();
        drop(f);

        let mut rf = File::open(&p).unwrap();
        let res = parse_safetensors_header(&mut rf, &p);
        assert!(
            res.is_err(),
            "expected error for duplicate JSON header key ({label}), got Ok"
        );
    }

    // 3. Duplicate key inside `model.safetensors.index.json` `weight_map` rejected on an
    //    otherwise complete, valid index (so silent key collapse would have succeeded).
    {
        let hf_dir = tmp.path().join("dup_index_json_hf");
        fs::create_dir_all(&hf_dir).unwrap();
        make_small_model(&hf_dir);
        let dup_index = r#"{"weight_map":{
            "lm_head.weight":"model.safetensors",
            "model.embed_tokens.weight":"model.safetensors",
            "model.layers.0.mlp.gate_proj.weight":"model.safetensors",
            "model.layers.0.self_attn.q_proj.weight":"model.safetensors",
            "model.layers.0.self_attn.q_proj.weight":"model.safetensors",
            "model.layers.1.mlp.gate_proj.weight":"model.safetensors",
            "model.layers.1.self_attn.q_proj.weight":"model.safetensors",
            "model.layers.2.mlp.gate_proj.weight":"model.safetensors",
            "model.layers.2.self_attn.q_proj.weight":"model.safetensors",
            "model.layers.3.mlp.gate_proj.weight":"model.safetensors",
            "model.layers.3.self_attn.q_proj.weight":"model.safetensors",
            "model.norm.weight":"model.safetensors"
        }}"#;
        fs::write(hf_dir.join("model.safetensors.index.json"), dup_index).unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            tmp.path().join("dup_index_json_out"),
            vec![LayerRange::new(0, 4).unwrap()],
        );
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::Json { .. })
                && err.to_string().contains("duplicate JSON key"),
            "expected duplicate JSON key error on complete weight_map, got: {err}"
        );
    }
}

#[test]
fn s2_stage_verification_covers_exact_and_overlapping_supplemental_shards() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_dir).unwrap();

    // Build a 2-layer model where each layer has attention + MLP tensors.
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.embed_tokens.weight".to_string(),
        (TensorDtype::F32, vec![16, 8], vec![0x01u8; 512]),
    );
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x10u8; 256]),
    );
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x11u8; 256]),
    );
    tensors.insert(
        "model.layers.1.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x20u8; 256]),
    );
    tensors.insert(
        "model.layers.1.mlp.gate_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x21u8; 256]),
    );
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let mut opts = SplitOptions::new(
        &hf_dir,
        &store_dir,
        vec![
            LayerRange::new(0, 1).unwrap(),
            LayerRange::new(1, 2).unwrap(),
        ],
    );
    opts.chunk_size = 64;
    let mut manifest = split_model(&opts).unwrap();

    // Repackage layer 0 and layer 1 so:
    // - `layers_0000_0001` (LayerRange [0, 1)) holds layer 0 MLP only,
    // - `layers_0001_0002` (LayerRange [1, 2)) holds layer 1 MLP only,
    // - `attn_0000_0002` (supplemental Attn [0, 2)) holds BOTH layer 0 & layer 1 attention tensors
    //   (testing overlapping supplemental ranges across stages 0-1 and 1-2!).
    let write_hashed_shard =
        |rel_path: &str,
         idx_path: &str,
         shard_tensors: &BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
         chunk_size: usize| {
            let dst = store_dir.join(rel_path);
            if dst.exists() {
                fs::remove_file(&dst).unwrap();
            }
            write_safetensors_from_slices(&dst, shard_tensors, &BTreeMap::new()).unwrap();
            let raw = fs::read(store_dir.join(rel_path)).unwrap();
            let leaves: Vec<[u8; 32]> = raw
                .chunks(chunk_size)
                .enumerate()
                .map(|(i, c)| hash_chunk_leaf(i as u32, c))
                .collect();
            let root = compute_merkle_root(&leaves).unwrap();
            let full_idx_path = store_dir.join(idx_path);
            make_writable(&full_idx_path);
            fs::write(&full_idx_path, encode_chunks_index(&leaves)).unwrap();
            let expected: Vec<ExpectedTensor> = shard_tensors
                .iter()
                .map(|(name, (dtype, shape, data))| ExpectedTensor {
                    name: name.clone(),
                    dtype: *dtype,
                    shape: shape.clone(),
                    byte_len: data.len() as u64,
                })
                .collect();
            (
                raw.len() as u64,
                leaves.len() as u32,
                hex::encode(root),
                expected,
            )
        };

    let mut l0_mlp = BTreeMap::new();
    l0_mlp.insert(
        "model.layers.0.mlp.gate_proj.weight".to_string(),
        tensors["model.layers.0.mlp.gate_proj.weight"].clone(),
    );
    let mut l1_mlp = BTreeMap::new();
    l1_mlp.insert(
        "model.layers.1.mlp.gate_proj.weight".to_string(),
        tensors["model.layers.1.mlp.gate_proj.weight"].clone(),
    );
    let mut attn_both = BTreeMap::new();
    attn_both.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        tensors["model.layers.0.self_attn.q_proj.weight"].clone(),
    );
    attn_both.insert(
        "model.layers.1.self_attn.q_proj.weight".to_string(),
        tensors["model.layers.1.self_attn.q_proj.weight"].clone(),
    );

    let l0_idx = manifest
        .shards
        .iter()
        .position(|s| s.shard_id == "layers_0000_0001")
        .unwrap();
    let (tb0, nc0, rt0, exp0) = write_hashed_shard(
        &manifest.shards[l0_idx].relative_path,
        &manifest.shards[l0_idx].chunks_index_path,
        &l0_mlp,
        64,
    );
    manifest.shards[l0_idx].total_bytes = tb0;
    manifest.shards[l0_idx].n_chunks = nc0;
    manifest.shards[l0_idx].chunk_root = rt0;
    manifest.shards[l0_idx].expected_tensors = exp0;

    let l1_idx = manifest
        .shards
        .iter()
        .position(|s| s.shard_id == "layers_0001_0002")
        .unwrap();
    let (tb1, nc1, rt1, exp1) = write_hashed_shard(
        &manifest.shards[l1_idx].relative_path,
        &manifest.shards[l1_idx].chunks_index_path,
        &l1_mlp,
        64,
    );
    manifest.shards[l1_idx].total_bytes = tb1;
    manifest.shards[l1_idx].n_chunks = nc1;
    manifest.shards[l1_idx].chunk_root = rt1;
    manifest.shards[l1_idx].expected_tensors = exp1;

    let attn_rel = "shards/attn_0000_0002.safetensors";
    let attn_idx_rel = "shards/attn_0000_0002.chunks.idx";
    let (tba, nca, rta, expa) = write_hashed_shard(attn_rel, attn_idx_rel, &attn_both, 64);
    manifest.shards.push(ShardEntry {
        shard_id: "attn_0000_0002".to_string(),
        kind: ShardKind::Attn,
        layer_range: Some(LayerRange::new(0, 2).unwrap()),
        relative_path: attn_rel.to_string(),
        chunks_index_path: attn_idx_rel.to_string(),
        total_bytes: tba,
        n_chunks: nca,
        chunk_root: rta,
        expected_tensors: expa,
    });

    let manifest_path = store_dir.join("manifest.json");
    make_writable(&manifest_path);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // Baseline: full verify and both stage verifications must pass and include the supplemental Attn shard.
    verify_manifest_file(&manifest_path).unwrap();
    let stage0 = verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
    assert_eq!(stage0.verified_shards, 2);
    let stage1 = verify_stage_range(&manifest_path, LayerRange::new(1, 2).unwrap()).unwrap();
    assert_eq!(stage1.verified_shards, 2);

    // 1. Flip 1 bit in the overlapping supplemental Attn shard -> BOTH stage 0-1 and stage 1-2 MUST fail!
    let attn_path = store_dir.join(attn_rel);
    let orig_attn = fs::read(&attn_path).unwrap();
    let mut corrupted_attn = orig_attn.clone();
    let last = corrupted_attn.len() - 1;
    corrupted_attn[last] ^= 0x01;
    fs::write(&attn_path, &corrupted_attn).unwrap();

    let err0 = verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap_err();
    assert!(
        matches!(err0, ShardError::ChunkHashMismatch { ref shard_id, .. } if shard_id == "attn_0000_0002"),
        "expected ChunkHashMismatch on corrupt supplemental Attn shard for stage 0-1, got: {err0}"
    );
    let err1 = verify_stage_range(&manifest_path, LayerRange::new(1, 2).unwrap()).unwrap_err();
    assert!(
        matches!(err1, ShardError::ChunkHashMismatch { ref shard_id, .. } if shard_id == "attn_0000_0002"),
        "expected ChunkHashMismatch on corrupt supplemental Attn shard for stage 1-2, got: {err1}"
    );

    // 2. Delete the supplemental Attn shard -> stage 0-1 MUST fail!
    fs::remove_file(&attn_path).unwrap();
    let err_missing =
        verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap_err();
    assert!(
        matches!(err_missing, ShardError::Io { .. }),
        "expected I/O NotFound error on missing supplemental Attn shard, got: {err_missing}"
    );
}

#[test]
fn s2_reassemble_refuses_to_clobber_immutable_store_files_and_aliases() {
    let (_tmp, store_dir, manifest) = split_fixture(512);
    let manifest_path = store_dir.join("manifest.json");

    // Snapshot every file in the verified store.
    let orig_manifest_bytes = fs::read(&manifest_path).unwrap();
    let mut orig_files = BTreeMap::new();
    for s in &manifest.shards {
        orig_files.insert(
            s.relative_path.clone(),
            fs::read(store_dir.join(&s.relative_path)).unwrap(),
        );
        orig_files.insert(
            s.chunks_index_path.clone(),
            fs::read(store_dir.join(&s.chunks_index_path)).unwrap(),
        );
    }

    let embed_shard = manifest
        .shards
        .iter()
        .find(|s| s.kind == ShardKind::Embed)
        .unwrap();

    // Target all three immutable store file types plus a dot-dot path alias.
    let targets = [
        store_dir.join(&embed_shard.relative_path),
        store_dir.join(&embed_shard.chunks_index_path),
        manifest_path.clone(),
        store_dir.join("shards/../shards/embed.safetensors"),
    ];

    for target in &targets {
        let err = reassemble_model(&manifest_path, target).unwrap_err();
        assert!(
            matches!(err, ShardError::AlreadyExists(_)),
            "expected AlreadyExists when reassembling onto '{}', got: {err}",
            target.display()
        );
    }

    // Store must remain 100% byte-identical and pass full verification.
    assert_eq!(fs::read(&manifest_path).unwrap(), orig_manifest_bytes);
    for (rel, expected) in &orig_files {
        assert_eq!(fs::read(store_dir.join(rel)).unwrap(), *expected);
    }
    verify_manifest_file(&manifest_path).unwrap();

    // Zero leftover staging directories or `.part` files.
    for dir in [&store_dir, &store_dir.join("shards")] {
        for entry in fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".pu-stage") && !name.ends_with(".part"),
                "leftover staging artifact: {name}"
            );
        }
    }
}

#[cfg(unix)]
#[test]
fn s2_unix_fifo_nonregular_files_rejected_immediately_without_blocking() {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::sync::mpsc;
    use std::time::Duration;

    fn make_fifo(path: &Path) {
        let c = CString::new(path.as_os_str().as_bytes()).unwrap();
        // SAFETY: `c` is a valid NUL-terminated path.
        let rc = unsafe { libc::mkfifo(c.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed: {}", std::io::Error::last_os_error());
    }

    for target_kind in ["shard", "chunks_idx", "manifest"] {
        let (_tmp, store_dir, manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let target = match target_kind {
            "shard" => store_dir.join(&manifest.shards[0].relative_path),
            "chunks_idx" => store_dir.join(&manifest.shards[0].chunks_index_path),
            "manifest" => manifest_path.clone(),
            _ => unreachable!(),
        };
        fs::remove_file(&target).unwrap();
        make_fifo(&target);

        let (tx, rx) = mpsc::channel();
        let mp = manifest_path.clone();
        std::thread::spawn(move || {
            let res = verify_manifest_file(&mp);
            let _ = tx.send(res);
        });

        let res = rx
            .recv_timeout(Duration::from_secs(2))
            .unwrap_or_else(|_| panic!("verify_manifest_file hung on FIFO ({target_kind})"));
        let err = res.unwrap_err();
        assert!(
            matches!(err, ShardError::NotARegularFile(_)),
            "expected NotARegularFile for FIFO ({target_kind}), got: {err}"
        );
    }
}

#[test]
fn s2_unicode_control_characters_rejected_in_shard_and_index_paths() {
    // Direct unit checks on ASCII + Unicode C1 control characters (`U+0085` NEXT LINE, etc.).
    for bad in [
        "shards/a\u{0085}b.safetensors",
        "shards/a\u{0080}b.safetensors",
        "shards/a\u{009f}b.safetensors",
        "shards/a\u{0085}b.chunks.idx",
    ] {
        let err = validate_safe_rel_path(bad).unwrap_err();
        assert!(
            matches!(err, ShardError::UnsafePath { .. }),
            "expected UnsafePath for '{bad:?}', got: {err}"
        );
    }

    // End-to-end verification rejects renamed shard AND renamed chunks.idx containing U+0085.
    for field in ["relative_path", "chunks_index_path"] {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        let orig_rel = if field == "relative_path" {
            manifest.shards[0].relative_path.clone()
        } else {
            manifest.shards[0].chunks_index_path.clone()
        };
        let bad_rel = if field == "relative_path" {
            "shards/a\u{0085}b.safetensors".to_string()
        } else {
            "shards/a\u{0085}b.chunks.idx".to_string()
        };
        fs::rename(store_dir.join(&orig_rel), store_dir.join(&bad_rel)).unwrap();
        if field == "relative_path" {
            manifest.shards[0].relative_path = bad_rel;
        } else {
            manifest.shards[0].chunks_index_path = bad_rel;
        }
        let manifest_path = store_dir.join("manifest.json");
        make_writable(&manifest_path);
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();

        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(
            matches!(err, ShardError::UnsafePath { .. }),
            "expected UnsafePath for U+0085 in {field}, got: {err}"
        );
    }
}

#[test]
fn s2_aggregate_source_metadata_exceeding_manifest_limit_rejected_before_publish() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("large_meta_hf");
    let store_dir = tmp.path().join("large_meta_out");
    fs::create_dir_all(&hf_dir).unwrap();

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    // Two valid safetensors source files, each with a distinct 50,000,000-byte metadata value.
    // Each file's own header is strictly <= MAX_SAFETENSORS_HEADER_BYTES (100,000,000),
    // but their merged manifest would exceed MAX_MANIFEST_JSON_BYTES (100,000,000).
    let half_val = "A".repeat(50_000_000);
    let mut meta1 = BTreeMap::new();
    meta1.insert("k1".to_string(), half_val.clone());
    let mut t1 = BTreeMap::new();
    t1.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x11u8; 256]),
    );
    write_safetensors_from_slices(&hf_dir.join("part1.safetensors"), &t1, &meta1).unwrap();
    drop(meta1);

    let mut meta2 = BTreeMap::new();
    meta2.insert("k2".to_string(), half_val);
    let mut t2 = BTreeMap::new();
    t2.insert(
        "model.layers.1.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![8, 8], vec![0x22u8; 256]),
    );
    write_safetensors_from_slices(&hf_dir.join("part2.safetensors"), &t2, &meta2).unwrap();
    drop(meta2);

    let index = serde_json::json!({
        "weight_map": {
            "model.layers.0.self_attn.q_proj.weight": "part1.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "part2.safetensors"
        }
    });
    fs::write(
        hf_dir.join("model.safetensors.index.json"),
        serde_json::to_vec_pretty(&index).unwrap(),
    )
    .unwrap();

    let opts = SplitOptions::new(
        &hf_dir,
        &store_dir,
        vec![
            LayerRange::new(0, 1).unwrap(),
            LayerRange::new(1, 2).unwrap(),
        ],
    );
    let err = split_model(&opts).unwrap_err();
    assert!(
        matches!(
            err,
            ShardError::FileTooLarge {
                max: MAX_MANIFEST_JSON_BYTES,
                ..
            }
        ),
        "expected FileTooLarge when merged metadata exceeds MAX_MANIFEST_JSON_BYTES, got: {err}"
    );
    assert!(
        !store_dir.exists(),
        "output store must not be created when aggregate metadata exceeds manifest limit"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn s2_split_streams_chunk_index_under_tight_rlimit_as_without_abort_or_leftover_parts() {
    use std::os::unix::process::CommandExt;

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("small_hf");
    let store_dir = tmp.path().join("small_store");
    fs::create_dir_all(&hf_dir).unwrap();

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 16,
        "vocab_size": 32,
        "num_attention_heads": 4,
        "torch_dtype": "uint8"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    // 256 KiB tensor with chunk_size=1 -> >262,000 chunks (>8 MiB chunks.idx if buffered once,
    // >16 MiB if buffered twice, and 2 MiB under 64 MiB RLIMIT_AS previously SIGABRT'd).
    // Use 1 MiB tensor with chunk_size=1 (>1,048,576 chunks = >32 MiB raw leaves, >64 MiB double-buffered)
    // under a strict 64 MiB virtual address space limit (`RLIMIT_AS`).
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::U8, vec![1024, 1024], vec![0x5Au8; 1024 * 1024]),
    );
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let mut cmd = Command::new(bin);
    cmd.args([
        "split",
        "--input",
        hf_dir.to_str().unwrap(),
        "--output",
        store_dir.to_str().unwrap(),
        "--ranges",
        "0-1",
        "--chunk-size",
        "1",
    ]);

    // Enforce a strict 64 MiB RLIMIT_AS and disable core dumps in the child process.
    // SAFETY: `setrlimit` is async-signal-safe and called inside `pre_exec` right before `exec`.
    unsafe {
        cmd.pre_exec(|| {
            let as_lim = libc::rlimit {
                rlim_cur: 64 * 1024 * 1024,
                rlim_max: 64 * 1024 * 1024,
            };
            if libc::setrlimit(libc::RLIMIT_AS, &as_lim) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let core_lim = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            let _ = libc::setrlimit(libc::RLIMIT_CORE, &core_lim);
            Ok(())
        });
    }

    let output = cmd.output().unwrap();
    // Must NEVER be killed by a signal (e.g. SIGABRT on OOM).
    assert!(
        output.status.code().is_some(),
        "child process terminated by signal {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.status.success(),
        "expected streaming split to succeed under 64 MiB RLIMIT_AS, got {:?}; stderr: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );

    // Zero leftover staging directories or `.part` files.
    for dir in [&store_dir, &store_dir.join("shards")] {
        for entry in fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".pu-stage") && !name.ends_with(".part"),
                "leftover staging artifact: {name}"
            );
        }
    }

    // Store produced under tight memory cap must pass full fail-closed verification.
    let report = verify_manifest_file(&store_dir.join("manifest.json")).unwrap();
    assert_eq!(report.verified_shards, 1);
    assert!(report.verified_chunks > 1_048_576);
}

#[cfg(target_os = "linux")]
#[test]
fn s2_reassemble_drops_per_shard_metadata_under_64mb_rlimit_as() {
    use std::os::unix::process::CommandExt;

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store");
    let out_path = tmp.path().join("withmetadata.safetensors");
    fs::create_dir_all(&hf_dir).unwrap();

    let num_layers = 16u32;
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": num_layers,
        "hidden_size": 2,
        "vocab_size": 16,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut original_tensors = BTreeMap::new();
    for layer in 0..num_layers {
        let name = format!("model.layers.{layer}.self_attn.q_proj.weight");
        let bytes = vec![(layer as u8).wrapping_add(1); 16];
        original_tensors.insert(name, (TensorDtype::F32, vec![2, 2], bytes));
    }
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &original_tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let ranges: Vec<LayerRange> = (0..num_layers)
        .map(|l| LayerRange::new(l, l + 1).unwrap())
        .collect();
    let mut opts = SplitOptions::new(&hf_dir, &store_dir, ranges);
    // 8 MiB chunk size -> 1 chunk per shard even with 4 MiB __metadata__.
    opts.chunk_size = 8 * 1024 * 1024;
    let mut manifest = split_model(&opts).unwrap();

    // Rewrite every one of the 16 shards with a valid 4 MiB `__metadata__` string
    // (64 MiB aggregate metadata across 16 shards, while manifest.json remains ~11 KiB).
    let mut meta = BTreeMap::new();
    meta.insert("pad".to_string(), "A".repeat(4 * 1024 * 1024));
    for shard_idx in 0..manifest.shards.len() {
        let shard_path = store_dir.join(&manifest.shards[shard_idx].relative_path);
        let tname = manifest.shards[shard_idx].expected_tensors[0].name.clone();
        let mut single = BTreeMap::new();
        single.insert(tname.clone(), original_tensors[&tname].clone());
        fs::remove_file(&shard_path).unwrap();
        write_safetensors_from_slices(&shard_path, &single, &meta).unwrap();
        rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, shard_idx);
    }

    let manifest_path = store_dir.join("manifest.json");
    let bin = env!("CARGO_BIN_EXE_pu-shards");

    let run_under_64mb = |args: &[&str]| {
        let mut cmd = Command::new(bin);
        cmd.args(args);
        // SAFETY: `setrlimit` is async-signal-safe and runs right before `exec`.
        unsafe {
            cmd.pre_exec(|| {
                let as_lim = libc::rlimit {
                    rlim_cur: 64 * 1024 * 1024,
                    rlim_max: 64 * 1024 * 1024,
                };
                if libc::setrlimit(libc::RLIMIT_AS, &as_lim) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let core_lim = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                let _ = libc::setrlimit(libc::RLIMIT_CORE, &core_lim);
                Ok(())
            });
        }
        cmd.output().unwrap()
    };

    let verify_out = run_under_64mb(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
    assert!(
        verify_out.status.success(),
        "verify under 64 MiB RLIMIT_AS failed ({:?}): {}",
        verify_out.status,
        String::from_utf8_lossy(&verify_out.stderr)
    );

    let reassemble_out = run_under_64mb(&[
        "reassemble",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--output",
        out_path.to_str().unwrap(),
    ]);
    assert!(
        reassemble_out.status.code().is_some(),
        "reassemble killed by signal {:?}; stderr: {}",
        reassemble_out.status,
        String::from_utf8_lossy(&reassemble_out.stderr)
    );
    assert!(
        reassemble_out.status.success(),
        "reassemble under 64 MiB RLIMIT_AS failed ({:?}): {}",
        reassemble_out.status,
        String::from_utf8_lossy(&reassemble_out.stderr)
    );

    // Reassembled tensors must match original byte-for-byte with zero leftover staging artifacts.
    let raw = fs::read(&out_path).unwrap();
    let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
    assert_eq!(st.len(), original_tensors.len());
    for (name, (_, _, expected_bytes)) in &original_tensors {
        assert_eq!(st.tensor(name).unwrap().data(), expected_bytes.as_slice());
    }
    for entry in fs::read_dir(tmp.path()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(
            !name.starts_with(".pu-stage") && !name.ends_with(".part"),
            "leftover staging artifact: {name}"
        );
    }
}

#[test]
fn s2_tensor_rank_boundary_enforced_in_safetensors_and_manifest() {
    let tmp = tempdir().unwrap();

    // Rank == MAX_TENSOR_RANK (16) is accepted.
    let max_rank_path = tmp.path().join("rank_ok.safetensors");
    let mut ok_tensors = BTreeMap::new();
    ok_tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![1u64; MAX_TENSOR_RANK], vec![0u8; 4]),
    );
    write_safetensors_from_slices(&max_rank_path, &ok_tensors, &BTreeMap::new()).unwrap();
    let mut f = File::open(&max_rank_path).unwrap();
    let hdr = parse_safetensors_header(&mut f, &max_rank_path).unwrap();
    assert_eq!(
        hdr.tensors["model.layers.0.self_attn.q_proj.weight"]
            .shape
            .len(),
        MAX_TENSOR_RANK
    );

    // Rank == MAX_TENSOR_RANK + 1 (17) is rejected directly during safetensors deserialization.
    let over_rank_path = tmp.path().join("rank_too_high.safetensors");
    let dims = vec!["1"; MAX_TENSOR_RANK + 1].join(",");
    let hdr_json = format!(
        r#"{{"model.layers.0.self_attn.q_proj.weight":{{"dtype":"F32","shape":[{dims}],"data_offsets":[0,4]}}}}"#
    );
    let mut bad_f = File::create(&over_rank_path).unwrap();
    bad_f
        .write_all(&(hdr_json.len() as u64).to_le_bytes())
        .unwrap();
    bad_f.write_all(hdr_json.as_bytes()).unwrap();
    bad_f.write_all(&[0u8; 4]).unwrap();
    let mut bad_rf = File::open(&over_rank_path).unwrap();
    let err = parse_safetensors_header(&mut bad_rf, &over_rank_path).unwrap_err();
    assert!(
        err.to_string().contains("tensor rank exceeds maximum"),
        "expected rank limit error, got: {err}"
    );
}

#[cfg(target_os = "linux")]
#[test]
fn s2_excessive_tensor_rank_rejected_in_safetensors_and_manifest_under_64mb_rlimit_as() {
    use std::os::unix::process::CommandExt;

    let tmp = tempdir().unwrap();
    let bin = env!("CARGO_BIN_EXE_pu-shards");

    let run_under_64mb = |args: &[&str]| {
        let mut cmd = Command::new(bin);
        cmd.args(args);
        // SAFETY: `setrlimit` is async-signal-safe and runs right before `exec`.
        unsafe {
            cmd.pre_exec(|| {
                let as_lim = libc::rlimit {
                    rlim_cur: 64 * 1024 * 1024,
                    rlim_max: 64 * 1024 * 1024,
                };
                if libc::setrlimit(libc::RLIMIT_AS, &as_lim) != 0 {
                    return Err(std::io::Error::last_os_error());
                }
                let core_lim = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                let _ = libc::setrlimit(libc::RLIMIT_CORE, &core_lim);
                Ok(())
            });
        }
        cmd.output().unwrap()
    };

    // Build 1,200,000 dimensions of `1` (~2.4 MB JSON array).
    let mut huge_shape = String::with_capacity(2_400_000);
    for i in 0..1_200_000usize {
        if i > 0 {
            huge_shape.push(',');
        }
        huge_shape.push('1');
    }

    // 1. Excessive-rank safetensors input under 64 MiB RLIMIT_AS -> clean non-zero exit (no SIGABRT).
    {
        let hf_dir = tmp.path().join("hf_huge_rank");
        let store_dir = tmp.path().join("store_huge_rank");
        fs::create_dir_all(&hf_dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 2,
            "vocab_size": 16,
            "num_attention_heads": 1,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let hdr_json = format!(
            r#"{{"model.layers.0.self_attn.q_proj.weight":{{"dtype":"F32","shape":[{huge_shape}],"data_offsets":[0,4]}}}}"#
        );
        let mut st_file = File::create(hf_dir.join("model.safetensors")).unwrap();
        st_file
            .write_all(&(hdr_json.len() as u64).to_le_bytes())
            .unwrap();
        st_file.write_all(hdr_json.as_bytes()).unwrap();
        st_file.write_all(&[0u8; 4]).unwrap();

        let out = run_under_64mb(&[
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            store_dir.to_str().unwrap(),
            "--ranges",
            "0-1",
        ]);
        assert!(
            out.status.code().is_some(),
            "split terminated by signal {:?}; stderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "expected excessive rank split to fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("tensor rank exceeds maximum"),
            "expected rank error in stderr, got: {stderr}"
        );
        assert!(
            !store_dir.exists(),
            "store_dir must not be created on reject"
        );
    }

    // 2. Excessive-rank manifest.json under 64 MiB RLIMIT_AS -> clean non-zero exit (no SIGABRT).
    {
        let (_tmp_base, store_dir, manifest) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        let base_json = serde_json::to_string(&manifest).unwrap();
        // Replace the first tensor's shape array with 1,200,000 ones.
        let marker = r#""shape":[32,16]"#;
        assert!(
            base_json.contains(marker),
            "expected shape marker in base manifest"
        );
        let bad_manifest = base_json.replacen(marker, &format!(r#""shape":[{huge_shape}]"#), 1);
        make_writable(&manifest_path);
        fs::write(&manifest_path, bad_manifest).unwrap();

        let out = run_under_64mb(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
        assert!(
            out.status.code().is_some(),
            "verify terminated by signal {:?}; stderr: {}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            !out.status.success(),
            "expected excessive rank manifest verify to fail"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("tensor rank exceeds maximum"),
            "expected rank error in stderr, got: {stderr}"
        );
    }
}

#[test]
fn s2_verify_shard_entry_binds_entry_strictly_to_manifest_two_store_ab() {
    let tmp = tempdir().unwrap();
    let hf_a = tmp.path().join("hf_a");
    let hf_b = tmp.path().join("hf_b");
    let store_a = tmp.path().join("store_a");
    let store_b = tmp.path().join("store_b");
    fs::create_dir_all(&hf_a).unwrap();
    fs::create_dir_all(&hf_b).unwrap();

    // Two models A and B with identical layout/names/shapes/dtypes and distinct payloads.
    make_small_model_with_seed(&hf_a, 0x01);
    make_small_model_with_seed(&hf_b, 0x99);

    let ranges = vec![
        LayerRange::new(0, 2).unwrap(),
        LayerRange::new(2, 4).unwrap(),
    ];
    let mut opts_a = SplitOptions::new(&hf_a, &store_a, ranges.clone());
    opts_a.chunk_size = 512;
    let manifest_a = split_model(&opts_a).unwrap();

    let mut opts_b = SplitOptions::new(&hf_b, &store_b, ranges);
    opts_b.chunk_size = 512;
    let manifest_b = split_model(&opts_b).unwrap();

    assert_eq!(manifest_a.shards[0].shard_id, manifest_b.shards[0].shard_id);
    assert_ne!(
        manifest_a.shards[0].chunk_root,
        manifest_b.shards[0].chunk_root
    );

    // Valid call: store_a + manifest_a + manifest_a.shards[0] passes.
    verify_shard_entry(&store_a, &manifest_a, &manifest_a.shards[0]).unwrap();

    // Store B checked against manifest_A + A's entry fails with hash/root mismatch.
    let err_a_on_b = verify_shard_entry(&store_b, &manifest_a, &manifest_a.shards[0]).unwrap_err();
    assert!(
        matches!(
            err_a_on_b,
            ShardError::MerkleRootMismatch { .. } | ShardError::ChunkHashMismatch { .. }
        ),
        "expected MerkleRootMismatch or ChunkHashMismatch, got: {err_a_on_b}"
    );

    // Store B checked against manifest_A + B's entry MUST fail with ManifestValidation because
    // B.shards[0] does not match manifest_A's pinned entry for that shard_id!
    let err_mismatched =
        verify_shard_entry(&store_b, &manifest_a, &manifest_b.shards[0]).unwrap_err();
    assert!(
        matches!(err_mismatched, ShardError::ManifestValidation(_)),
        "expected ManifestValidation for cross-model shard entry, got: {err_mismatched}"
    );

    // Rejection MUST occur BEFORE opening store_root (even when store_root does not exist).
    let err_missing_dir = verify_shard_entry(
        &tmp.path().join("nonexistent_store"),
        &manifest_a,
        &manifest_b.shards[0],
    )
    .unwrap_err();
    assert!(
        matches!(err_missing_dir, ShardError::ManifestValidation(_)),
        "expected ManifestValidation before opening store_root, got: {err_missing_dir}"
    );
}

#[test]
fn s2_contradictory_kv_capacity_metadata_rejected_in_full_and_stage_verify() {
    // 1. Non-MLA model: contradictory kv_bytes_per_token_per_layer, zero num_kv_heads,
    //    zero head_dim, and overflowing dimensions must fail full, stage, AND shard verification.
    {
        let (_tmp, store_dir, base) = split_fixture(512);
        let manifest_path = store_dir.join("manifest.json");
        make_writable(&manifest_path);
        assert!(!base.has_mla);
        // Base fixture is F32 (4 B), num_kv_heads=2, head_dim=4 -> 2*2*4*4 = 64 B/tok/layer.
        assert_eq!(base.kv_bytes_per_token_per_layer, 64);

        // Tamper kv_bytes_per_token_per_layer to 1.
        let mut bad_kv = base.clone();
        bad_kv.kv_bytes_per_token_per_layer = 1;
        fs::write(&manifest_path, serde_json::to_vec_pretty(&bad_kv).unwrap()).unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_shard_entry(&store_dir, &bad_kv, &bad_kv.shards[0]),
            Err(ShardError::ManifestValidation(_))
        ));

        // Tamper num_kv_heads = 0.
        let mut zero_heads = base.clone();
        zero_heads.num_kv_heads = 0;
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&zero_heads).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_shard_entry(&store_dir, &zero_heads, &zero_heads.shards[0]),
            Err(ShardError::ManifestValidation(_))
        ));

        // Tamper head_dim = 0.
        let mut zero_dim = base.clone();
        zero_dim.head_dim = 0;
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&zero_dim).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ManifestValidation(_))
        ));
        assert!(matches!(
            verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()),
            Err(ShardError::ManifestValidation(_))
        ));

        // Overflowing non-MLA KV product (u32::MAX * u32::MAX * 2 * 4 overflows u64).
        let mut overflow_kv = base.clone();
        overflow_kv.num_kv_heads = u32::MAX;
        overflow_kv.head_dim = u32::MAX;
        fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&overflow_kv).unwrap(),
        )
        .unwrap();
        assert!(matches!(
            verify_manifest_file(&manifest_path),
            Err(ShardError::ArithmeticOverflow(_))
        ));
        assert!(matches!(
            verify_stage_range(&manifest_path, LayerRange::new(0, 2).unwrap()),
            Err(ShardError::ArithmeticOverflow(_))
        ));
    }

    // 2. MLA model (`has_mla = true`) continues to verify cleanly on its MLA formula even though
    //    `kv_bytes_per_token_per_layer != 2 * num_kv_heads * head_dim * dtype_bytes`.
    {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("mla_hf");
        let store_dir = tmp.path().join("mla_store");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
            "num_hidden_layers": 2,
            "hidden_size": 16,
            "vocab_size": 32,
            "num_attention_heads": 4,
            "kv_lora_rank": 64,
            "qk_rope_head_dim": 16,
            "torch_dtype": "bfloat16"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut tensors = BTreeMap::new();
        for l in 0..2 {
            tensors.insert(
                format!("model.layers.{l}.self_attn.q_proj.weight"),
                (TensorDtype::BF16, vec![16, 16], vec![0x22u8; 512]),
            );
        }
        write_safetensors_from_slices(
            &hf_dir.join("model.safetensors"),
            &tensors,
            &BTreeMap::new(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let manifest = split_model(&opts).unwrap();
        let manifest_path = store_dir.join("manifest.json");
        assert!(manifest.has_mla);
        assert_eq!(manifest.kv_lora_rank, Some(64));
        assert_eq!(manifest.qk_rope_head_dim, Some(16));
        assert_eq!(manifest.kv_bytes_per_token_per_layer, 160);
        verify_manifest_file(&manifest_path).unwrap();
        verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
        verify_shard_entry(&store_dir, &manifest, &manifest.shards[0]).unwrap();

        // F4 negatives on MLA manifest: impossible/contradictory kv_bytes_per_token_per_layer
        // (1 and u64::MAX), missing/zero MLA operands, and V1 u32 overflow must ALL fail across
        // full verify, stage verify, and direct verify_shard_entry.
        let mut cases: Vec<(&str, ModelManifest)> = Vec::new();

        let mut kv_1 = manifest.clone();
        kv_1.kv_bytes_per_token_per_layer = 1;
        cases.push(("mla kv_bytes=1", kv_1));

        let mut kv_max = manifest.clone();
        kv_max.kv_bytes_per_token_per_layer = u64::MAX;
        cases.push(("mla kv_bytes=u64::MAX", kv_max));

        let mut missing_rank = manifest.clone();
        missing_rank.kv_lora_rank = None;
        cases.push(("mla missing kv_lora_rank", missing_rank));

        let mut zero_rank = manifest.clone();
        zero_rank.kv_lora_rank = Some(0);
        cases.push(("mla zero kv_lora_rank", zero_rank));

        let mut missing_rope = manifest.clone();
        missing_rope.qk_rope_head_dim = None;
        cases.push(("mla missing qk_rope_head_dim", missing_rope));

        let mut v1_overflow = manifest.clone();
        v1_overflow.kv_lora_rank = Some(u32::MAX);
        v1_overflow.qk_rope_head_dim = Some(0);
        v1_overflow.kv_bytes_per_token_per_layer = u64::from(u32::MAX) * 2;
        cases.push(("mla kv_bytes exceeds V1 u32", v1_overflow));

        let mut non_mla_with_operands = manifest.clone();
        non_mla_with_operands.has_mla = false;
        non_mla_with_operands.kv_bytes_per_token_per_layer = 2
            * u64::from(non_mla_with_operands.num_kv_heads)
            * u64::from(non_mla_with_operands.head_dim)
            * 2;
        cases.push(("non-mla with MLA operands", non_mla_with_operands));

        make_writable(&manifest_path);
        for (label, tampered) in cases {
            fs::write(
                &manifest_path,
                serde_json::to_vec_pretty(&tampered).unwrap(),
            )
            .unwrap();
            assert!(
                matches!(
                    verify_manifest_file(&manifest_path),
                    Err(ShardError::ManifestValidation(_))
                ),
                "full verify must reject {label}"
            );
            assert!(
                matches!(
                    verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()),
                    Err(ShardError::ManifestValidation(_))
                ),
                "stage verify must reject {label}"
            );
            assert!(
                matches!(
                    verify_shard_entry(&store_dir, &tampered, &tampered.shards[0]),
                    Err(ShardError::ManifestValidation(_))
                ),
                "direct verify_shard_entry must reject {label}"
            );
        }
    }
}

#[test]
fn s2_published_files_respect_umask_077_and_fixture_writer_preserves_symlinks() {
    let tmp = tempdir().unwrap();

    // 1. Hardened `write_safetensors_from_slices` enforces no-clobber on regular files.
    {
        let existing = tmp.path().join("existing.safetensors");
        let sentinel = b"immutable-existing-file-sentinel";
        fs::write(&existing, sentinel).unwrap();

        let mut t = BTreeMap::new();
        t.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![2, 2], vec![0xAAu8; 16]),
        );
        let err = write_safetensors_from_slices(&existing, &t, &BTreeMap::new()).unwrap_err();
        assert!(
            matches!(err, ShardError::AlreadyExists(_)),
            "expected AlreadyExists, got: {err}"
        );
        assert_eq!(fs::read(&existing).unwrap(), sentinel);
    }

    // 2. Unix: `write_safetensors_from_slices` rejects target symlinks and ancestor symlinks
    //    without modifying symlink targets.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let target = tmp.path().join("victim.txt");
        let sentinel = b"victim-must-remain-untouched";
        fs::write(&target, sentinel).unwrap();

        let link_file = tmp.path().join("symlink.safetensors");
        symlink(&target, &link_file).unwrap();

        let mut t = BTreeMap::new();
        t.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![2, 2], vec![0xBBu8; 16]),
        );
        let err = write_safetensors_from_slices(&link_file, &t, &BTreeMap::new()).unwrap_err();
        assert!(
            matches!(err, ShardError::SymlinkNotAllowed(_)),
            "expected SymlinkNotAllowed for symlink file, got: {err}"
        );
        assert_eq!(
            fs::read(&target).unwrap(),
            sentinel,
            "symlink target must never be modified"
        );

        let real_dir = tmp.path().join("real_dir");
        fs::create_dir_all(&real_dir).unwrap();
        let link_dir = tmp.path().join("link_dir");
        symlink(&real_dir, &link_dir).unwrap();
        let err_dir =
            write_safetensors_from_slices(&link_dir.join("out.safetensors"), &t, &BTreeMap::new())
                .unwrap_err();
        assert!(
            matches!(err_dir, ShardError::SymlinkNotAllowed(_)),
            "expected SymlinkNotAllowed for symlink parent dir, got: {err_dir}"
        );
        assert!(!real_dir.join("out.safetensors").exists());
    }

    // 3. Unix: Under `umask 077`, split (into new dir AND pre-existing dir) and reassemble
    //    must NEVER widen permissions to 0o644 — zero group/other bits on every published file.
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::process::CommandExt;

        let hf_dir = tmp.path().join("hf_umask");
        fs::create_dir_all(&hf_dir).unwrap();
        make_small_model(&hf_dir);

        let bin = env!("CARGO_BIN_EXE_pu-shards");
        let run_umask_077 = |args: &[&str]| {
            let mut cmd = Command::new(bin);
            cmd.args(args);
            // SAFETY: `umask` is async-signal-safe and only affects the child process before `exec`.
            unsafe {
                cmd.pre_exec(|| {
                    libc::umask(0o077);
                    Ok(())
                });
            }
            cmd.output().unwrap()
        };

        // Case A: new output store directory + reassembled file.
        let new_store = tmp.path().join("store_new_umask");
        let split_a = run_umask_077(&[
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            new_store.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
            "--chunk-size",
            "512",
        ]);
        assert!(
            split_a.status.success(),
            "umask 077 split (new dir) failed: {}",
            String::from_utf8_lossy(&split_a.stderr)
        );

        let reassembled = tmp.path().join("reassembled_umask.safetensors");
        let re_a = run_umask_077(&[
            "reassemble",
            "--manifest",
            new_store.join("manifest.json").to_str().unwrap(),
            "--output",
            reassembled.to_str().unwrap(),
        ]);
        assert!(
            re_a.status.success(),
            "umask 077 reassemble failed: {}",
            String::from_utf8_lossy(&re_a.stderr)
        );

        // Case B: pre-existing output store directory.
        let existing_store = tmp.path().join("store_existing_umask");
        fs::create_dir_all(&existing_store).unwrap();
        fs::set_permissions(&existing_store, fs::Permissions::from_mode(0o700)).unwrap();
        let split_b = run_umask_077(&[
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            existing_store.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
            "--chunk-size",
            "512",
        ]);
        assert!(
            split_b.status.success(),
            "umask 077 split (existing dir) failed: {}",
            String::from_utf8_lossy(&split_b.stderr)
        );

        let check_store_readonly_umask_077 = |p: &Path| {
            let mode = fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode & 0o077,
                0,
                "store file '{}' widened permissions under umask 077: mode 0o{:03o}",
                p.display(),
                mode
            );
            assert_eq!(
                mode & 0o222,
                0,
                "immutable store file '{}' must not have write bits: mode 0o{:03o}",
                p.display(),
                mode
            );
            assert_eq!(
                mode,
                0o400,
                "expected 0o400 under umask 077 for immutable store file '{}', got 0o{:03o}",
                p.display(),
                mode
            );
        };

        let check_output_umask_077 = |p: &Path| {
            let mode = fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode & 0o077,
                0,
                "file '{}' widened permissions under umask 077: mode 0o{:03o}",
                p.display(),
                mode
            );
            assert_eq!(
                mode,
                0o600,
                "expected 0o600 under umask 077 for '{}', got 0o{:03o}",
                p.display(),
                mode
            );
        };

        for store in [&new_store, &existing_store] {
            let manifest = load_manifest_file(&store.join("manifest.json")).unwrap();
            check_store_readonly_umask_077(&store.join("manifest.json"));
            for shard in &manifest.shards {
                check_store_readonly_umask_077(&store.join(&shard.relative_path));
                check_store_readonly_umask_077(&store.join(&shard.chunks_index_path));
            }
        }
        check_output_umask_077(&reassembled);

        // Case C: Under `umask 022`, immutable store artifacts are published `0o444` (zero write
        // bits) and opening any published artifact for writing without chmod fails with PermissionDenied.
        let run_umask_022 = |args: &[&str]| {
            let mut cmd = Command::new(bin);
            cmd.args(args);
            // SAFETY: `umask` is async-signal-safe and only affects the child process before `exec`.
            unsafe {
                cmd.pre_exec(|| {
                    libc::umask(0o022);
                    Ok(())
                });
            }
            cmd.output().unwrap()
        };

        let store_022 = tmp.path().join("store_umask_022");
        let split_022 = run_umask_022(&[
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            store_022.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
            "--chunk-size",
            "512",
        ]);
        assert!(
            split_022.status.success(),
            "umask 022 split failed: {}",
            String::from_utf8_lossy(&split_022.stderr)
        );

        let check_store_readonly_umask_022 = |p: &Path| {
            let mode = fs::metadata(p).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                mode,
                0o444,
                "expected 0o444 under umask 022 for immutable store file '{}', got 0o{:03o}",
                p.display(),
                mode
            );
            // Non-root processes cannot open a 0o444 file for writing without chmod.
            if unsafe { libc::geteuid() } != 0 {
                let open_err = fs::OpenOptions::new().write(true).open(p).unwrap_err();
                assert_eq!(
                    open_err.kind(),
                    std::io::ErrorKind::PermissionDenied,
                    "expected PermissionDenied opening read-only store file '{}' for write, got: {open_err}",
                    p.display()
                );
            }
        };

        let m_022 = load_manifest_file(&store_022.join("manifest.json")).unwrap();
        check_store_readonly_umask_022(&store_022.join("manifest.json"));
        for shard in &m_022.shards {
            check_store_readonly_umask_022(&store_022.join(&shard.relative_path));
            check_store_readonly_umask_022(&store_022.join(&shard.chunks_index_path));
        }
    }
}

#[cfg(target_os = "linux")]
fn run_cli_under_64mb_rlimit_as(args: &[&str]) -> std::process::Output {
    use std::os::unix::process::CommandExt;

    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let mut cmd = Command::new(bin);
    cmd.args(args);
    // SAFETY: `setrlimit` is async-signal-safe and called inside `pre_exec` right before `exec`.
    unsafe {
        cmd.pre_exec(|| {
            let as_lim = libc::rlimit {
                rlim_cur: 64 * 1024 * 1024,
                rlim_max: 64 * 1024 * 1024,
            };
            if libc::setrlimit(libc::RLIMIT_AS, &as_lim) != 0 {
                return Err(std::io::Error::last_os_error());
            }
            let core_lim = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            let _ = libc::setrlimit(libc::RLIMIT_CORE, &core_lim);
            Ok(())
        });
    }
    cmd.output().unwrap()
}

/// Retained metadata fits by itself, but not alongside 20,000 layer tables,
/// expected tensors and validation scratch. Reject before staging any of 10 ranges.
#[cfg(target_os = "linux")]
#[test]
fn s2_split_combined_live_budget_under_64mb_rlimit_as() {
    let tmp = tempdir().unwrap();
    let hf = tmp.path();
    let store = hf.join("store");
    fs::write(hf.join("config.json"), br#"{"model_type":"llama","num_hidden_layers":20000,"hidden_size":4,"vocab_size":16,"num_attention_heads":1,"torch_dtype":"float32"}"#).unwrap();
    let tensors = (0..20_000)
        .map(|i| {
            (
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                (TensorDtype::F32, vec![4, 4], vec![0x3a; 64]),
            )
        })
        .collect();
    let metadata = (0..10)
        .map(|i| (format!("key{i}"), "a".repeat(4 * 1024 * 1024)))
        .collect();
    write_safetensors_from_slices(&hf.join("model.safetensors"), &tensors, &metadata).unwrap();
    let ranges = (0..10)
        .map(|i| format!("{}-{}", i * 2000, (i + 1) * 2000))
        .collect::<Vec<_>>()
        .join(",");
    let args = [
        "split",
        "--input",
        hf.to_str().unwrap(),
        "--output",
        store.to_str().unwrap(),
        "--ranges",
        &ranges,
    ];
    let out = run_cli_under_64mb_rlimit_as(&args);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("memory budget") && stderr.contains("split"),
        "{stderr}"
    );
    assert!(
        !store.exists(),
        "must reject before staging any .part files"
    );

    // The same input is valid with enough address space.
    let ok = Command::new(env!("CARGO_BIN_EXE_pu-shards"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    assert_eq!(
        verify_manifest_file(&store.join("manifest.json"))
            .unwrap()
            .verified_tensors,
        20_000
    );
}

#[cfg(target_os = "linux")]
#[test]
fn s2_duplicate_16mib_source_metadata_key_under_64mb_rlimit_as() {
    let tmp = tempdir().unwrap();
    let hf = tmp.path();
    let store = hf.join("store");
    fs::write(hf.join("config.json"), br#"{"model_type":"llama","num_hidden_layers":1,"hidden_size":1,"vocab_size":1,"torch_dtype":"float32"}"#).unwrap();
    let marker = "PRIVATE_KEY_CANARY";
    for (key, expected) in [
        (
            format!("{marker}{}", "x".repeat(16 * 1024 * 1024 - marker.len())),
            "key length",
        ),
        (
            format!("{marker}{}", "\\u0061".repeat(4097 - marker.len())),
            "key length",
        ),
        (marker.to_owned(), "duplicate JSON key"),
    ] {
        let header = format!(
            r#"{{"__metadata__":{{"{key}":"1","{key}":"2"}},"model.layers.0.self_attn.q_proj.weight":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#
        );
        let mut file = File::create(hf.join("model.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&1f32.to_le_bytes()).unwrap();
        drop(file);
        let out = run_cli_under_64mb_rlimit_as(&[
            "split",
            "--input",
            hf.to_str().unwrap(),
            "--output",
            store.to_str().unwrap(),
            "--ranges",
            "0-1",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.code(), Some(1));
        assert!(stderr.len() < 512 && !stderr.contains(marker));
        assert!(stderr.contains(expected), "{stderr}");
        assert!(!store.exists());
    }
}

/// F1 regression test: flipping 1 bit in the 8-byte header length prefix (106 -> 67,108,970)
/// on a valid 67,108,978-byte `[4096, 4096]` F32 shard with `chunk_size = 64 MiB` MUST fail
/// with a normal `ChunkHashMismatch` exit (code 1), NEVER aborting with SIGABRT under `RLIMIT_AS = 64 MiB`.
#[cfg(target_os = "linux")]
#[test]
fn s2_f1_one_bit_header_length_flip_at_64mb_chunk_under_64mb_rlimit_as() {
    use std::fs::OpenOptions;
    use std::io::{Read, Seek, SeekFrom};

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store_64m");
    fs::create_dir_all(&hf_dir).unwrap();

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4096,
        "vocab_size": 16,
        "num_attention_heads": 32,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    // Stream-write a genuine 1-layer `[4096, 4096]` F32 safetensors file (67,108,864 payload bytes)
    // without holding a 64 MiB buffer in the test process.
    let header_json = r#"{"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[4096,4096],"data_offsets":[0,67108864]}}"#;
    assert_eq!(header_json.len(), 106);
    {
        let mut f = File::create(hf_dir.join("model.safetensors")).unwrap();
        f.write_all(&(header_json.len() as u64).to_le_bytes())
            .unwrap();
        f.write_all(header_json.as_bytes()).unwrap();
        let block = vec![0x3Cu8; 1024 * 1024];
        for _ in 0..64 {
            f.write_all(&block).unwrap();
        }
        f.sync_all().unwrap();
    }

    let mut opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 1).unwrap()]);
    opts.chunk_size = MAX_CHUNK_SIZE; // 67,108,864 (64 MiB)
    let manifest = split_model(&opts).unwrap();
    let manifest_path = store_dir.join("manifest.json");
    assert_eq!(manifest.shards.len(), 1);
    assert_eq!(manifest.shards[0].total_bytes, 67_108_978);
    assert_eq!(manifest.shards[0].n_chunks, 2);

    // Baseline: unmodified 64 MiB-chunk shard verifies cleanly under 64 MiB RLIMIT_AS.
    let ok_out =
        run_cli_under_64mb_rlimit_as(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
    assert_eq!(
        ok_out.status.code(),
        Some(0),
        "baseline verify failed ({:?}): {}",
        ok_out.status,
        String::from_utf8_lossy(&ok_out.stderr)
    );

    // Flip bit 2 of byte 3: header length 106 -> 67,108,970 (8 + 67,108,970 == total_bytes).
    let shard_path = store_dir.join(&manifest.shards[0].relative_path);
    make_writable(&shard_path);
    {
        let mut f = OpenOptions::new()
            .read(true)
            .write(true)
            .open(&shard_path)
            .unwrap();
        let mut prefix = [0u8; 8];
        f.read_exact(&mut prefix).unwrap();
        assert_eq!(u64::from_le_bytes(prefix), 106);
        prefix[3] ^= 1 << 2;
        assert_eq!(u64::from_le_bytes(prefix), 67_108_970);
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&prefix).unwrap();
        f.sync_all().unwrap();
    }

    // Under 64 MiB RLIMIT_AS: MUST exit cleanly with code 1 and report ChunkHashMismatch for chunk 0
    // (never SIGABRT / -6).
    let fail_out =
        run_cli_under_64mb_rlimit_as(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&fail_out.stderr);
    assert_eq!(
        fail_out.status.code(),
        Some(1),
        "expected normal exit code 1 (no SIGABRT) on flipped header length at 64 MiB chunk_size, got {:?}; stderr: {stderr}",
        fail_out.status
    );
    assert!(
        stderr.contains("chunk hash mismatch") && stderr.contains("chunk 0"),
        "expected ChunkHashMismatch for chunk 0 in stderr, got: {stderr}"
    );

    // Library verification also returns exact ChunkHashMismatch for chunk 0.
    let err = verify_manifest_file(&manifest_path).unwrap_err();
    assert!(
        matches!(err, ShardError::ChunkHashMismatch { chunk_index: 0, .. }),
        "expected ChunkHashMismatch for chunk 0, got: {err}"
    );
}

/// F2 regression test: high-cardinality JSON maps (600,000 keys in ~7.09 MB files) MUST be
/// rejected by count and expanded-memory budgets during deserialization under `RLIMIT_AS = 64 MiB`
/// without aborting or creating output/staging artifacts, covering HF `weight_map`, manifest
/// `source_metadata`, and both retained & discarded safetensors `__metadata__`.
#[test]
fn s2_f2_high_cardinality_json_maps_rejected_before_unbounded_growth() {
    // 1. Retained AND discarded safetensors `__metadata__` exceeding MAX_METADATA_ENTRIES rejected.
    {
        let tmp = tempdir().unwrap();
        let mut meta_json = String::from(r#"{"__metadata__":{"#);
        for i in 0..=MAX_METADATA_ENTRIES {
            if i > 0 {
                meta_json.push(',');
            }
            meta_json.push_str(&format!("\"k{i}\":\"\""));
        }
        meta_json.push_str(
            r#"},"model.layers.0.self_attn.q_proj.weight":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#,
        );

        let sf_path = tmp.path().join("many_meta.safetensors");
        {
            let mut f = File::create(&sf_path).unwrap();
            f.write_all(&(meta_json.len() as u64).to_le_bytes())
                .unwrap();
            f.write_all(meta_json.as_bytes()).unwrap();
            f.write_all(&[0u8; 8]).unwrap();
        }

        // Retained metadata path (`parse_safetensors_header`).
        let mut rf = File::open(&sf_path).unwrap();
        let err = parse_safetensors_header(&mut rf, &sf_path).unwrap_err();
        assert!(
            matches!(err, ShardError::Json { .. })
                && err.to_string().contains("metadata entry count exceeds"),
            "expected metadata entry count rejection on retained __metadata__, got: {err}"
        );

        // Discarded metadata path (`verify_manifest_file` on a shard whose header has >MAX_METADATA_ENTRIES).
        let (_store_tmp, store_dir, mut manifest) = split_fixture(512);
        let shard_path = store_dir.join(&manifest.shards[0].relative_path);
        make_writable(&shard_path);
        fs::copy(&sf_path, &shard_path).unwrap();
        rehash_tampered_shard_in_manifest(&store_dir, &mut manifest, 0);
        let err_discard = verify_manifest_file(&store_dir.join("manifest.json")).unwrap_err();
        assert!(
            matches!(err_discard, ShardError::Json { .. })
                && err_discard
                    .to_string()
                    .contains("metadata entry count exceeds"),
            "expected metadata entry count rejection on discarded __metadata__, got: {err_discard}"
        );
    }

    // 2. Linux `RLIMIT_AS = 64 MiB`: exact 600,000-entry F2 inputs for BOTH HF `weight_map`
    //    (empty values AND non-empty repeated filename) and manifest `source_metadata`.
    #[cfg(target_os = "linux")]
    {
        use std::io::BufWriter;

        let tmp = tempdir().unwrap();

        // Build HF model with 600,000 distinct decimal keys in `model.safetensors.index.json`.
        for (case_name, val_str) in [
            ("empty_values", ""),
            ("valid_filename", "model.safetensors"),
        ] {
            let hf_dir = tmp.path().join(format!("hf_f2_{case_name}"));
            let out_dir = tmp.path().join(format!("out_f2_{case_name}"));
            fs::create_dir_all(&hf_dir).unwrap();
            make_small_model(&hf_dir);

            let idx_path = hf_dir.join("model.safetensors.index.json");
            {
                let f = File::create(&idx_path).unwrap();
                let mut w = BufWriter::new(f);
                w.write_all(br#"{"weight_map":{"#).unwrap();
                for i in 0..600_000u32 {
                    if i > 0 {
                        w.write_all(b",").unwrap();
                    }
                    write!(w, "\"{i}\":\"{val_str}\"").unwrap();
                }
                w.write_all(b"}}").unwrap();
                w.flush().unwrap();
            }

            let out = run_cli_under_64mb_rlimit_as(&[
                "split",
                "--input",
                hf_dir.to_str().unwrap(),
                "--output",
                out_dir.to_str().unwrap(),
                "--ranges",
                "0-4",
            ]);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(1),
                "F2 split ({case_name}) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr}",
                out.status
            );
            assert!(
                stderr.contains("weight_map")
                    && (stderr.contains("budget") || stderr.contains("exceeds")),
                "expected weight_map budget/count error for {case_name}, got: {stderr}"
            );
            assert!(
                !out_dir.exists(),
                "F2 split ({case_name}) must leave zero output or staging artifacts"
            );
        }

        // Build a valid split store, then inject 600,000 entries into `source_metadata` in a
        // ~7.09 MB manifest and verify under 64 MiB RLIMIT_AS.
        let (_store_tmp, store_dir, manifest) = split_fixture(512);
        let meta_manifest_path = store_dir.join("metadata.json");
        {
            let mut val = serde_json::to_value(&manifest).unwrap();
            val.as_object_mut().unwrap().remove("source_metadata");
            let base_json = serde_json::to_string(&val).unwrap();
            let prefix = base_json.strip_suffix('}').unwrap();

            let f = File::create(&meta_manifest_path).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(prefix.as_bytes()).unwrap();
            w.write_all(br#","source_metadata":{"#).unwrap();
            for i in 0..600_000u32 {
                if i > 0 {
                    w.write_all(b",").unwrap();
                }
                write!(w, "\"{i}\":\"\"").unwrap();
            }
            w.write_all(b"}}").unwrap();
            w.flush().unwrap();
        }

        let out = run_cli_under_64mb_rlimit_as(&[
            "verify",
            "--manifest",
            meta_manifest_path.to_str().unwrap(),
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "F2 verify (600k source_metadata) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr}",
            out.status
        );
        assert!(
            stderr.contains("metadata entry count exceeds"),
            "expected metadata entry count error in stderr, got: {stderr}"
        );
    }
}

/// F3 regression test: deep and oversized relative paths (including `"x/"` repeated 2,200,000
/// times + `"y"` in both `chunks_index_path` and `relative_path`) MUST be rejected with a normal
/// `UnsafePath` error under `RLIMIT_AS = 64 MiB` without aborting.
#[test]
fn s2_f3_deep_and_oversize_relative_paths_rejected_cleanly() {
    // 1. Direct boundary checks on bytes, component length, and depth.
    let ok_comp = "a".repeat(MAX_PATH_COMPONENT_BYTES);
    assert!(validate_safe_rel_path(&ok_comp).is_ok());

    let too_long_comp = "a".repeat(MAX_PATH_COMPONENT_BYTES + 1);
    assert!(matches!(
        validate_safe_rel_path(&too_long_comp),
        Err(ShardError::UnsafePath { .. })
    ));

    let ok_depth = format!("{}y", "x/".repeat(MAX_REL_PATH_DEPTH - 1));
    assert!(validate_safe_rel_path(&ok_depth).is_ok());

    let too_deep = format!("{}y", "x/".repeat(MAX_REL_PATH_DEPTH));
    assert!(matches!(
        validate_safe_rel_path(&too_deep),
        Err(ShardError::UnsafePath { .. })
    ));

    // Path exceeding MAX_REL_PATH_BYTES even with valid component lengths and depth <= 64.
    let too_long_total = (0..20)
        .map(|_| "a".repeat(250))
        .collect::<Vec<_>>()
        .join("/");
    assert!(too_long_total.len() > MAX_REL_PATH_BYTES);
    assert!(matches!(
        validate_safe_rel_path(&too_long_total),
        Err(ShardError::UnsafePath { .. })
    ));

    // 2. End-to-end F3 case (`"x/"` * 2,200,000 + `"y"`, ~4.4 MB) for BOTH `chunks_index_path`
    //    and `relative_path`, checked both in-process and under Linux `RLIMIT_AS = 64 MiB`.
    let deep_path = format!("{}y", "x/".repeat(2_200_000));
    for field in ["chunks_index_path", "relative_path"] {
        let (_tmp, store_dir, mut manifest) = split_fixture(512);
        if field == "chunks_index_path" {
            manifest.shards[0].chunks_index_path = deep_path.clone();
        } else {
            manifest.shards[0].relative_path = deep_path.clone();
        }
        let path_manifest = store_dir.join(format!("deep_{field}.json"));
        fs::write(&path_manifest, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let err = verify_manifest_file(&path_manifest).unwrap_err();
        assert!(
            matches!(err, ShardError::UnsafePath { .. }),
            "expected UnsafePath for deep {field}, got: {err}"
        );

        #[cfg(target_os = "linux")]
        {
            let out = run_cli_under_64mb_rlimit_as(&[
                "verify",
                "--manifest",
                path_manifest.to_str().unwrap(),
            ]);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(1),
                "F3 verify (deep {field}) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr}",
                out.status
            );
            assert!(
                stderr.contains("unsafe relative path"),
                "expected 'unsafe relative path' error for deep {field}, got: {stderr}"
            );
        }
    }
}

/// F1 (cycle 3) regression test: oversized `expected_tensors` descriptor lists (both duplicate/
/// unsorted 500,001-entry single array AND strictly sorted unique single-array + multi-array
/// aggregate across shards and `shared_tensors.{embed,norm,lm_head}`) MUST be rejected during
/// manifest deserialization with normal exit code 1 under Linux `RLIMIT_AS = 64 MiB` (never
/// SIGABRT / -6) across `verify`, `verify --stage-range`, and `reassemble` (`INV-7`, `S2`).
#[test]
fn s2_manifest_oversized_and_multi_array_descriptor_lists_rejected_under_64mb_rlimit_as() {
    use std::io::BufWriter;

    let (_tmp, store_dir, base_manifest) = split_fixture(512);
    let base_manifest_path = store_dir.join("manifest.json");
    let reassemble_out = store_dir.join("should_not_exist.safetensors");

    // Baseline sanity check under 64 MiB RLIMIT_AS.
    #[cfg(target_os = "linux")]
    {
        let ok = run_cli_under_64mb_rlimit_as(&[
            "verify",
            "--manifest",
            base_manifest_path.to_str().unwrap(),
        ]);
        assert_eq!(
            ok.status.code(),
            Some(0),
            "baseline verify failed ({:?}): {}",
            ok.status,
            String::from_utf8_lossy(&ok.stderr)
        );
    }

    // Helper: serialize `base_manifest` with a placeholder marker replaced via streaming write
    // so we never materialize a huge JSON string in test memory.
    let write_manifest_with_streamed_shards =
        |out_path: &Path, shared_counts: [usize; 3], shard_specs: &[(usize, bool)]| {
            let mut val = serde_json::to_value(&base_manifest).unwrap();
            let obj = val.as_object_mut().unwrap();
            obj.remove("shared_tensors");
            obj.remove("shards");
            let prefix = serde_json::to_string(&val).unwrap();
            let prefix = prefix.strip_suffix('}').unwrap();

            let template_shard = &base_manifest.shards[0];
            let f = File::create(out_path).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(prefix.as_bytes()).unwrap();

            // Write `shared_tensors` arrays.
            w.write_all(br#","shared_tensors":{"#).unwrap();
            let shared_names = ["embed", "norm", "lm_head"];
            for (arr_idx, &count) in shared_counts.iter().enumerate() {
                if arr_idx > 0 {
                    w.write_all(b",").unwrap();
                }
                write!(w, "\"{}\":[", shared_names[arr_idx]).unwrap();
                for i in 0..count {
                    if i > 0 {
                        w.write_all(b",").unwrap();
                    }
                    write!(
                        w,
                        r#"{{"name":"s{arr_idx}_{i:07}","dtype":"F32","shape":[1],"byte_len":4}}"#
                    )
                    .unwrap();
                }
                w.write_all(b"]").unwrap();
            }
            w.write_all(b"}").unwrap();

            // Write `shards` array.
            w.write_all(br#","shards":["#).unwrap();
            for (s_idx, &(count, identical_x)) in shard_specs.iter().enumerate() {
                if s_idx > 0 {
                    w.write_all(b",").unwrap();
                }
                let shard_id = format!("shard_{s_idx}");
                let rel_path = format!("shards/shard_{s_idx}.safetensors");
                let idx_path = format!("shards/shard_{s_idx}.chunks.idx");
                write!(
                    w,
                    r#"{{"shard_id":"{shard_id}","kind":"Embed","layer_range":null,"relative_path":"{rel_path}","chunks_index_path":"{idx_path}","total_bytes":{},"n_chunks":{},"chunk_root":"{}","expected_tensors":["#,
                    template_shard.total_bytes,
                    template_shard.n_chunks,
                    template_shard.chunk_root
                )
                .unwrap();
                for i in 0..count {
                    if i > 0 {
                        w.write_all(b",").unwrap();
                    }
                    if identical_x {
                        w.write_all(br#"{"name":"x","dtype":"F32","shape":[1],"byte_len":4}"#)
                            .unwrap();
                    } else {
                        write!(
                            w,
                            r#"{{"name":"p{s_idx:02}_{i:07}","dtype":"F32","shape":[1],"byte_len":4}}"#
                        )
                        .unwrap();
                    }
                }
                w.write_all(b"]}").unwrap();
            }
            w.write_all(b"]}").unwrap();
            w.flush().unwrap();
        };

    // Case 1: Exact F1 repro — 500,001 identical one-element F32 descriptors (`name: "x"`, 4 B)
    // in shard 0 (~26 MB JSON, below MAX_MANIFEST_JSON_BYTES). Must fail immediately on entry #2
    // with early ordering/duplicate rejection.
    let dup_manifest = store_dir.join("invalid_dup_500001.json");
    write_manifest_with_streamed_shards(&dup_manifest, [0, 0, 0], &[(500_001, true)]);
    let err = load_manifest_file(&dup_manifest).unwrap_err();
    assert!(
        matches!(err, ShardError::ManifestValidation(_))
            && err.to_string().contains("strictly sorted by unique name"),
        "expected early ManifestValidation duplicate/order rejection, got: {err}"
    );

    // Case 2: Single-array strictly-sorted unique descriptors exceeding expanded memory budget
    // (250,000 unique ascending names -> > MAX_MANIFEST_EXPANDED_BYTES).
    let sorted_single_manifest = store_dir.join("invalid_sorted_250k.json");
    write_manifest_with_streamed_shards(&sorted_single_manifest, [0, 0, 0], &[(250_000, false)]);
    let err = load_manifest_file(&sorted_single_manifest).unwrap_err();
    assert!(
        matches!(err, ShardError::ManifestValidation(_))
            && err.to_string().contains("manifest expanded memory budget"),
        "expected ManifestValidation expanded memory budget error on single 250k array, got: {err}"
    );
    assert!(
        err.to_string()
            .contains(&MAX_MANIFEST_EXPANDED_BYTES.to_string()),
        "error should cite MAX_MANIFEST_EXPANDED_BYTES: {err}"
    );

    // Case 3: Multi-array aggregate case — each individual array has only 25,000 strictly-sorted
    // unique descriptors (well under any single-array cap), spread across `shared_tensors.embed`,
    // `shared_tensors.norm`, `shared_tensors.lm_head`, and 7 shards (250,000 cumulative descriptors).
    let multi_array_manifest = store_dir.join("invalid_multi_array_250k.json");
    write_manifest_with_streamed_shards(
        &multi_array_manifest,
        [25_000, 25_000, 25_000],
        &[
            (25_000, false),
            (25_000, false),
            (25_000, false),
            (25_000, false),
            (25_000, false),
            (25_000, false),
            (25_000, false),
        ],
    );
    let err = load_manifest_file(&multi_array_manifest).unwrap_err();
    assert!(
        matches!(err, ShardError::ManifestValidation(_))
            && err.to_string().contains("manifest expanded memory budget"),
        "expected cumulative ManifestValidation budget error on multi-array manifest, got: {err}"
    );

    // Subprocess regressions under Linux `RLIMIT_AS = 64 MiB` requiring exact exit code 1 (never SIGABRT).
    #[cfg(target_os = "linux")]
    {
        for (label, path, expected_substr) in [
            (
                "dup_500001",
                &dup_manifest,
                "strictly sorted by unique name",
            ),
            (
                "sorted_single_250k",
                &sorted_single_manifest,
                "manifest expanded memory budget",
            ),
            (
                "multi_array_250k",
                &multi_array_manifest,
                "manifest expanded memory budget",
            ),
        ] {
            let verify_out =
                run_cli_under_64mb_rlimit_as(&["verify", "--manifest", path.to_str().unwrap()]);
            let stderr = String::from_utf8_lossy(&verify_out.stderr);
            assert_eq!(
                verify_out.status.code(),
                Some(1),
                "F1 verify ({label}) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr}",
                verify_out.status
            );
            assert!(
                stderr.contains(expected_substr),
                "F1 verify ({label}) expected '{expected_substr}' in stderr, got: {stderr}"
            );

            let stage_out = run_cli_under_64mb_rlimit_as(&[
                "verify",
                "--manifest",
                path.to_str().unwrap(),
                "--stage-range",
                "0-2",
            ]);
            let stage_stderr = String::from_utf8_lossy(&stage_out.stderr);
            assert_eq!(
                stage_out.status.code(),
                Some(1),
                "F1 verify --stage-range ({label}) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stage_stderr}",
                stage_out.status
            );

            let reassem_out = run_cli_under_64mb_rlimit_as(&[
                "reassemble",
                "--manifest",
                path.to_str().unwrap(),
                "--output",
                reassemble_out.to_str().unwrap(),
            ]);
            let reassem_stderr = String::from_utf8_lossy(&reassem_out.stderr);
            assert_eq!(
                reassem_out.status.code(),
                Some(1),
                "F1 reassemble ({label}) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {reassem_stderr}",
                reassem_out.status
            );
            assert!(
                !reassemble_out.exists(),
                "F1 reassemble ({label}) must not create output file"
            );
        }
    }
}

/// F2 (cycle 3) regression test: `config.json` `architectures` array is strictly bounded during
/// streaming deserialization before growing any vector. Under Linux `RLIMIT_AS = 64 MiB`, a
/// 6.3 MB `config.json` with 2,100,000 empty architecture strings MUST exit cleanly with code 1
/// (never SIGABRT / -6) and leave zero published or staged output (`INV-7`, `S2`).
#[test]
fn s2_config_architectures_array_bounded_under_64mb_rlimit_as() {
    use std::io::BufWriter;

    // 1. Direct boundary checks on MAX_CONFIG_ARCHITECTURES.
    {
        let ok_archs: Vec<String> = (0..MAX_CONFIG_ARCHITECTURES)
            .map(|i| format!("Arch{i}"))
            .collect();
        let ok_cfg = serde_json::json!({
            "architectures": ok_archs,
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        let parsed = HfModelConfig::from_json_bytes(&serde_json::to_vec(&ok_cfg).unwrap()).unwrap();
        assert_eq!(parsed.architecture_name(), "Arch0");

        let too_many_archs: Vec<String> = (0..=MAX_CONFIG_ARCHITECTURES)
            .map(|i| format!("Arch{i}"))
            .collect();
        let bad_cfg = serde_json::json!({
            "architectures": too_many_archs,
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        let err =
            HfModelConfig::from_json_bytes(&serde_json::to_vec(&bad_cfg).unwrap()).unwrap_err();
        assert!(
            matches!(err, ShardError::Json { .. })
                && err
                    .to_string()
                    .contains("architectures array length exceeds"),
            "expected architectures length bound error, got: {err}"
        );

        // In-memory validate() also rejects over-limit architectures.
        let mut mutated = parsed;
        mutated.architectures = Some(too_many_archs);
        let val_err = mutated.validate().unwrap_err();
        assert!(
            matches!(val_err, ShardError::InvalidConfig(_))
                && val_err.to_string().contains("architectures array length"),
            "expected InvalidConfig from validate(), got: {val_err}"
        );
    }

    // 2. Exact F2 repro (2,100,000 empty architecture strings in ~6.3 MB config.json) plus
    //    oversized single architecture string, tested both in-process and under 64 MiB RLIMIT_AS.
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf_f2_config");
    let out_dir = tmp.path().join("store_f2_config");
    fs::create_dir_all(&hf_dir).unwrap();
    make_small_model(&hf_dir);

    // Overwrite config.json with 2,100,000 empty architecture strings (~6,300,142 bytes).
    {
        let f = File::create(hf_dir.join("config.json")).unwrap();
        let mut w = BufWriter::new(f);
        w.write_all(
            br#"{"model_type":"llama","num_hidden_layers":4,"hidden_size":16,"vocab_size":32,"num_attention_heads":4,"num_key_value_heads":2,"torch_dtype":"float32","architectures":["#,
        )
        .unwrap();
        for i in 0..2_100_000u32 {
            if i > 0 {
                w.write_all(b",").unwrap();
            }
            w.write_all(br#""""#).unwrap();
        }
        w.write_all(b"]}").unwrap();
        w.flush().unwrap();
    }

    // Library call rejects cleanly and leaves no output or staging directory.
    let opts = SplitOptions::new(
        &hf_dir,
        &out_dir,
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
        ],
    );
    let err = split_model(&opts).unwrap_err();
    assert!(
        matches!(err, ShardError::Json { .. })
            && err
                .to_string()
                .contains("architectures array length exceeds"),
        "expected architectures array length error from split_model, got: {err}"
    );
    assert!(
        !out_dir.exists(),
        "split_model must not create output or staging dir on hostile config.json"
    );

    #[cfg(target_os = "linux")]
    {
        let out = run_cli_under_64mb_rlimit_as(&[
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            out_dir.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "F2 split (2.1M empty architectures) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr}",
            out.status
        );
        assert!(
            stderr.contains("architectures array length exceeds"),
            "expected architectures length error in stderr, got: {stderr}"
        );
        assert!(
            !out_dir.exists(),
            "F2 split must leave zero published or staged output"
        );

        // Oversized single architecture string (~4 MiB) also rejected cleanly under 64 MiB.
        let hf_big_str = tmp.path().join("hf_f2_big_arch_str");
        let out_big_str = tmp.path().join("store_f2_big_arch_str");
        fs::create_dir_all(&hf_big_str).unwrap();
        make_small_model(&hf_big_str);
        {
            let f = File::create(hf_big_str.join("config.json")).unwrap();
            let mut w = BufWriter::new(f);
            w.write_all(
                br#"{"model_type":"llama","num_hidden_layers":4,"hidden_size":16,"vocab_size":32,"num_attention_heads":4,"num_key_value_heads":2,"torch_dtype":"float32","architectures":[""#,
            )
            .unwrap();
            let block = vec![b'A'; 64 * 1024];
            for _ in 0..64 {
                w.write_all(&block).unwrap();
            }
            w.write_all(br#""]}"#).unwrap();
            w.flush().unwrap();
        }
        let out2 = run_cli_under_64mb_rlimit_as(&[
            "split",
            "--input",
            hf_big_str.to_str().unwrap(),
            "--output",
            out_big_str.to_str().unwrap(),
            "--ranges",
            "0-2,2-4",
        ]);
        let stderr2 = String::from_utf8_lossy(&out2.stderr);
        assert_eq!(
            out2.status.code(),
            Some(1),
            "F2 split (4 MiB architecture string) must exit cleanly with code 1 under 64 MiB RLIMIT_AS, got {:?}; stderr: {stderr2}",
            out2.status
        );
        assert!(
            stderr2.contains("string length") && stderr2.contains("exceeds maximum"),
            "expected bounded string length error in stderr, got: {stderr2}"
        );
        assert!(
            !out_big_str.exists(),
            "F2 split (big arch string) must leave zero published or staged output"
        );
    }
}

/// F3 (cycle 3) regression test: source metadata merging, `ModelManifest::validate`, and
/// streaming deserialization share ONE expanded-metadata accounting rule (`128 + key.len() + val.len()`),
/// so `split` rejects any unrepresentable merge BEFORE publication, and any successful `split`
/// loads, verifies, and reassembles byte-for-byte without modification (`INV-2`, `S2`).
#[test]
fn s2_merged_metadata_budget_consistent_across_split_validate_verify_reassemble() {
    let build_two_file_meta_model = |hf_dir: &Path, val_len: usize| {
        fs::create_dir_all(hf_dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let val_str = "x".repeat(val_len);
        let mut meta0 = BTreeMap::new();
        for i in 0..2_048usize {
            meta0.insert(format!("a{i:04}"), val_str.clone());
        }
        let mut t0 = BTreeMap::new();
        t0.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0x11u8; 64]),
        );
        write_safetensors_from_slices(&hf_dir.join("part0.safetensors"), &t0, &meta0).unwrap();
        drop(meta0);

        let mut meta1 = BTreeMap::new();
        for i in 0..2_048usize {
            meta1.insert(format!("b{i:04}"), val_str.clone());
        }
        let mut t1 = BTreeMap::new();
        t1.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0x22u8; 64]),
        );
        write_safetensors_from_slices(&hf_dir.join("part1.safetensors"), &t1, &meta1).unwrap();
        drop(meta1);

        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "part0.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "part1.safetensors"
            }
        });
        fs::write(
            hf_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&index).unwrap(),
        )
        .unwrap();
    };

    let tmp = tempdir().unwrap();

    // 1. Exact F3 two-file over-budget case: 2 files x 2,048 entries (5-byte keys, 24,335-byte values).
    //    Each file is ~49.86 MB; combined serialized JSON would be ~99.75 MB, but expanded cost is
    //    4,096 * (128 + 5 + 24,335) = 100,220,928 > MAX_METADATA_EXPANDED_BYTES (100,000,000).
    //    `split` MUST reject BEFORE creating or publishing into `over_store`.
    {
        let hf_over = tmp.path().join("meta_over_hf");
        let store_over = tmp.path().join("meta_over_store");
        build_two_file_meta_model(&hf_over, 24_335);

        let opts = SplitOptions::new(
            &hf_over,
            &store_over,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(
                err,
                ShardError::FileTooLarge {
                    max,
                    ..
                } if max == MAX_METADATA_EXPANDED_BYTES as u64
            ),
            "expected FileTooLarge rejecting over-budget expanded metadata merge, got: {err}"
        );
        assert!(
            !store_over.exists(),
            "over-budget merge must be rejected before creating output store"
        );

        // Also confirm CLI exits with code 1 and creates no store.
        let cli_out = Command::new(env!("CARGO_BIN_EXE_pu-shards"))
            .args([
                "split",
                "--input",
                hf_over.to_str().unwrap(),
                "--output",
                store_over.to_str().unwrap(),
                "--ranges",
                "0-1,1-2",
            ])
            .output()
            .unwrap();
        assert_eq!(
            cli_out.status.code(),
            Some(1),
            "CLI split must exit 1 on over-budget metadata merge, got {:?}",
            cli_out.status
        );
        assert!(
            !store_over.exists(),
            "CLI split must leave zero published or staged artifacts on over-budget merge"
        );
    }

    // 2. Direct in-memory `ModelManifest::validate()` check: 4,096 entries with 5-byte keys and
    //    24,335-byte values (valid entry count, over expanded budget) MUST fail `validate()`.
    {
        let (_m_tmp, _m_store, mut manifest) = split_fixture(512);
        let val_str = "y".repeat(24_335);
        for i in 0..MAX_METADATA_ENTRIES {
            manifest
                .source_metadata
                .insert(format!("k{i:04}"), val_str.clone());
        }
        let err = manifest.validate().unwrap_err();
        assert!(
            matches!(err, ShardError::ManifestValidation(_))
                && err.to_string().contains("expanded memory budget"),
            "ModelManifest::validate() must enforce the shared expanded-metadata budget, got: {err}"
        );
    }

    // 3. Just-under-budget two-file round trip: 2 files x 2,048 entries (5-byte keys, 24,280-byte
    //    values -> expanded cost = 4,096 * (128 + 5 + 24,280) = 99,995,648 <= 100,000,000;
    //    serialized manifest ~99.52 MB <= 100,000,000; reassembled header ~99.50 MB <= 100,000,000).
    //    MUST split, load, verify, and reassemble byte-for-byte without modification!
    {
        let hf_ok = tmp.path().join("meta_ok_hf");
        let store_ok = tmp.path().join("meta_ok_store");
        let reassembled_ok = tmp.path().join("meta_ok_reassembled.safetensors");
        build_two_file_meta_model(&hf_ok, 24_280);

        let opts = SplitOptions::new(
            &hf_ok,
            &store_ok,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let split_manifest = split_model(&opts).unwrap();
        assert_eq!(split_manifest.source_metadata.len(), 4_096);

        let manifest_path = store_ok.join("manifest.json");
        let loaded = load_manifest_file(&manifest_path).unwrap();
        assert_eq!(loaded.source_metadata.len(), 4_096);

        let report = verify_manifest_file(&manifest_path).unwrap();
        assert_eq!(report.verified_shards, 2);
        assert_eq!(report.verified_tensors, 2);

        let reassem = reassemble_model(&manifest_path, &reassembled_ok).unwrap();
        assert_eq!(reassem.tensor_count, 2);

        let mut rf = File::open(&reassembled_ok).unwrap();
        let hdr = parse_safetensors_header(&mut rf, &reassembled_ok).unwrap();
        assert_eq!(hdr.metadata.len(), 4_096);
        assert_eq!(hdr.metadata["a0000"].len(), 24_280);
        assert_eq!(hdr.metadata["b2047"].len(), 24_280);

        let raw = fs::read(&reassembled_ok).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        assert_eq!(
            st.tensor("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            vec![0x11u8; 64].as_slice()
        );
        assert_eq!(
            st.tensor("model.layers.1.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            vec![0x22u8; 64].as_slice()
        );
    }
}

/// F1 (cycle 4) regression test: 33 MiB single JSON string tokens (including `relative_path`,
/// `model_id`, escaped keys/strings, arbitrary JSON keys, `source_metadata` values, HF
/// `weight_map` filenames/keys, and oversize `config.json` strings) MUST be rejected before
/// `serde_json` allocates the full token, exiting cleanly with code 1 (never SIGABRT / -6)
/// and a specific rejection error under Linux `RLIMIT_AS = 64 MiB` (`INV-7`, `S2`).
#[cfg(target_os = "linux")]
#[test]
fn s2_f1_33mb_single_json_tokens_rejected_under_64mb_rlimit_as() {
    use std::io::BufWriter;

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_dir).unwrap();

    // Build a 2-layer model and split with `--ranges 0-2 --chunk-size 29` matching the F1 repro.
    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 4,
        "vocab_size": 8,
        "num_attention_heads": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "lm_head.weight".to_string(),
        (TensorDtype::F32, vec![8, 4], vec![0x11u8; 128]),
    );
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![4, 4], vec![0x22u8; 64]),
    );
    tensors.insert(
        "model.layers.1.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![4, 4], vec![0x33u8; 64]),
    );
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let mut opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 2).unwrap()]);
    opts.chunk_size = 29;
    let base_manifest = split_model(&opts).unwrap();
    let base_manifest_path = store_dir.join("manifest.json");

    // Confirm baseline verifies cleanly under 64 MiB RLIMIT_AS.
    let ok = run_cli_under_64mb_rlimit_as(&[
        "verify",
        "--manifest",
        base_manifest_path.to_str().unwrap(),
    ]);
    assert_eq!(
        ok.status.code(),
        Some(0),
        "baseline verify failed ({:?}): {}",
        ok.status,
        String::from_utf8_lossy(&ok.stderr)
    );

    let write_repeated = |w: &mut BufWriter<File>, unit: &[u8], count: usize| {
        let block = unit.repeat(1024);
        let full_blocks = count / 1024;
        let rem = count % 1024;
        for _ in 0..full_blocks {
            w.write_all(&block).unwrap();
        }
        for _ in 0..rem {
            w.write_all(unit).unwrap();
        }
    };

    let base_json = serde_json::to_string(&base_manifest).unwrap();
    let reassemble_out = tmp.path().join("reassembled_should_not_exist.safetensors");

    // 1. 33 MiB `shards[0].relative_path` -> UnsafePath on verify, stage verify, and reassemble.
    let rel_manifest = store_dir.join("big_relpath_33mb.json");
    {
        let needle = format!(
            "\"relative_path\":\"{}\"",
            base_manifest.shards[0].relative_path
        );
        let (before, after) = base_json.split_once(&needle).unwrap();
        let mut w = BufWriter::new(File::create(&rel_manifest).unwrap());
        w.write_all(before.as_bytes()).unwrap();
        w.write_all(br#""relative_path":""#).unwrap();
        write_repeated(&mut w, b"a", 33 << 20);
        w.write_all(br#"""#).unwrap();
        w.write_all(after.as_bytes()).unwrap();
        w.flush().unwrap();
    }

    // 2. 33 MiB `model_id` -> ManifestValidation on verify, stage verify, and reassemble.
    let model_id_manifest = store_dir.join("big_model_id_33mb.json");
    {
        let needle = format!("\"model_id\":\"{}\"", base_manifest.model_id);
        let (before, after) = base_json.split_once(&needle).unwrap();
        let mut w = BufWriter::new(File::create(&model_id_manifest).unwrap());
        w.write_all(before.as_bytes()).unwrap();
        w.write_all(br#""model_id":""#).unwrap();
        write_repeated(&mut w, b"a", 33 << 20);
        w.write_all(br#"""#).unwrap();
        w.write_all(after.as_bytes()).unwrap();
        w.flush().unwrap();
    }

    // 3. Escaped key `\u0072elative_path` with 6M `\u0061` escapes (36 MiB raw, 6 MiB decoded) -> UnsafePath.
    let escaped_manifest = store_dir.join("big_escaped_relpath.json");
    {
        let needle = format!(
            "\"relative_path\":\"{}\"",
            base_manifest.shards[0].relative_path
        );
        let (before, after) = base_json.split_once(&needle).unwrap();
        let mut w = BufWriter::new(File::create(&escaped_manifest).unwrap());
        w.write_all(before.as_bytes()).unwrap();
        w.write_all(br#""\u0072elative_path":""#).unwrap();
        write_repeated(&mut w, br"\u0061", 6 << 20);
        w.write_all(br#"""#).unwrap();
        w.write_all(after.as_bytes()).unwrap();
        w.flush().unwrap();
    }

    // 4. 33 MiB arbitrary JSON object key -> ManifestValidation.
    let big_key_manifest = store_dir.join("big_json_key_33mb.json");
    {
        let mut w = BufWriter::new(File::create(&big_key_manifest).unwrap());
        w.write_all(br#"{"#).unwrap();
        w.write_all(br#"""#).unwrap();
        write_repeated(&mut w, b"k", 33 << 20);
        w.write_all(br#"":1,"#).unwrap();
        w.write_all(&base_json.as_bytes()[1..]).unwrap();
        w.flush().unwrap();
    }

    // 5. 33 MiB `source_metadata` value -> ManifestValidation (capped at MAX_METADATA_VALUE_BYTES).
    let big_meta_manifest = store_dir.join("big_source_metadata_33mb.json");
    {
        let needle = "\"source_metadata\":{}";
        let (before, after) = base_json.split_once(needle).unwrap();
        let mut w = BufWriter::new(File::create(&big_meta_manifest).unwrap());
        w.write_all(before.as_bytes()).unwrap();
        w.write_all(br#""source_metadata":{"pad":""#).unwrap();
        write_repeated(&mut w, b"m", 33 << 20);
        w.write_all(br#""}"#).unwrap();
        w.write_all(after.as_bytes()).unwrap();
        w.flush().unwrap();
    }

    for (label, path, expected_substr) in [
        ("33mb_relative_path", &rel_manifest, "unsafe relative path"),
        (
            "33mb_model_id",
            &model_id_manifest,
            "manifest validation failed",
        ),
        ("escaped_relpath", &escaped_manifest, "unsafe relative path"),
        ("33mb_json_key", &big_key_manifest, "JSON key"),
        (
            "33mb_source_metadata",
            &big_meta_manifest,
            "source_metadata value",
        ),
    ] {
        for (cmd_label, args) in [
            (
                "verify",
                vec!["verify", "--manifest", path.to_str().unwrap()],
            ),
            (
                "verify_stage",
                vec![
                    "verify",
                    "--manifest",
                    path.to_str().unwrap(),
                    "--stage-range",
                    "0-2",
                ],
            ),
            (
                "reassemble",
                vec![
                    "reassemble",
                    "--manifest",
                    path.to_str().unwrap(),
                    "--output",
                    reassemble_out.to_str().unwrap(),
                ],
            ),
        ] {
            let out = run_cli_under_64mb_rlimit_as(&args);
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert_eq!(
                out.status.code(),
                Some(1),
                "F1 {label} ({cmd_label}) must exit cleanly with code 1 (no SIGABRT), got {:?}; stderr: {stderr}",
                out.status
            );
            assert!(
                stderr.contains(expected_substr),
                "F1 {label} ({cmd_label}) expected '{expected_substr}' in stderr, got: {stderr}"
            );
            assert!(
                !reassemble_out.exists(),
                "F1 {label} ({cmd_label}) must not publish output"
            );
        }
    }

    // 6. 33 MiB filename AND 33 MiB key in HF `model.safetensors.index.json` `weight_map` -> split exits 1.
    for (case_label, is_key, expected_substr) in [
        ("weight_map_33mb_filename", false, "unsafe relative path"),
        ("weight_map_33mb_key", true, "weight_map tensor name"),
    ] {
        let bad_hf = tmp.path().join(format!("hf_{case_label}"));
        let bad_out = tmp.path().join(format!("out_{case_label}"));
        fs::create_dir_all(&bad_hf).unwrap();
        fs::copy(hf_dir.join("config.json"), bad_hf.join("config.json")).unwrap();
        fs::copy(
            hf_dir.join("model.safetensors"),
            bad_hf.join("model.safetensors"),
        )
        .unwrap();

        let mut w =
            BufWriter::new(File::create(bad_hf.join("model.safetensors.index.json")).unwrap());
        if is_key {
            w.write_all(br#"{"weight_map":{""#).unwrap();
            write_repeated(&mut w, b"t", 33 << 20);
            w.write_all(br#"":"model.safetensors"}}"#).unwrap();
        } else {
            w.write_all(br#"{"weight_map":{"lm_head.weight":""#)
                .unwrap();
            write_repeated(&mut w, b"a", 33 << 20);
            w.write_all(br#""}}"#).unwrap();
        }
        w.flush().unwrap();

        let out = run_cli_under_64mb_rlimit_as(&[
            "split",
            "--input",
            bad_hf.to_str().unwrap(),
            "--output",
            bad_out.to_str().unwrap(),
            "--ranges",
            "0-2",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "F1 {case_label} split must exit 1 (no SIGABRT), got {:?}; stderr: {stderr}",
            out.status
        );
        assert!(
            stderr.contains(expected_substr),
            "F1 {case_label} expected '{expected_substr}' in stderr, got: {stderr}"
        );
        assert!(
            !bad_out.exists(),
            "F1 {case_label} must not create output directory or staging artifacts"
        );
    }

    // 7. 15 MiB string in `config.json` `model_type` (under MAX_CONFIG_JSON_BYTES=16 MiB) -> split exits 1.
    {
        let bad_hf = tmp.path().join("hf_config_15mb_str");
        let bad_out = tmp.path().join("out_config_15mb_str");
        fs::create_dir_all(&bad_hf).unwrap();
        fs::copy(
            hf_dir.join("model.safetensors"),
            bad_hf.join("model.safetensors"),
        )
        .unwrap();

        let mut w = BufWriter::new(File::create(bad_hf.join("config.json")).unwrap());
        w.write_all(br#"{"model_type":""#).unwrap();
        write_repeated(&mut w, b"z", 15 << 20);
        w.write_all(br#"","num_hidden_layers":2,"hidden_size":4,"vocab_size":8,"num_attention_heads":2,"torch_dtype":"float32"}"#)
            .unwrap();
        w.flush().unwrap();

        let out = run_cli_under_64mb_rlimit_as(&[
            "split",
            "--input",
            bad_hf.to_str().unwrap(),
            "--output",
            bad_out.to_str().unwrap(),
            "--ranges",
            "0-2",
        ]);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "F1 config 15 MiB string split must exit 1 (no SIGABRT), got {:?}; stderr: {stderr}",
            out.status
        );
        assert!(
            stderr.contains("invalid model config"),
            "F1 config 15 MiB string expected 'invalid model config', got: {stderr}"
        );
        assert!(!bad_out.exists());
    }
}

/// F2 (cycle 4) regression test: rehashed shard header containing 200,000 extra descriptors
/// (`model.layers.0.t000000..t199999`, ~16.38 MiB header) while `expected_tensors` has 1 entry
/// MUST be rejected on the first unknown entry under Linux `RLIMIT_AS = 64 MiB` across full
/// `verify`, `verify --stage-range`, and `reassemble` with capped diagnostics and exit code 1
/// (never SIGABRT / -6); splitting the same 200,001-tensor source file under `RLIMIT_AS = 64 MiB`
/// MUST also exit 1 without signal, published output, or leftover `.part` files (`INV-7`, `S2`).
#[cfg(target_os = "linux")]
#[test]
fn s2_f2_rehashed_200k_extra_descriptors_and_source_split_under_64mb_rlimit_as() {
    use std::io::BufWriter;

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf");
    let store_dir = tmp.path().join("store");
    fs::create_dir_all(&hf_dir).unwrap();

    let cfg = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "vocab_size": 8,
        "num_attention_heads": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut base_tensors = BTreeMap::new();
    base_tensors.insert(
        "model.layers.0.a".to_string(),
        (TensorDtype::F32, vec![1], vec![0x11u8; 4]),
    );
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &base_tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let mut opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 1).unwrap()]);
    opts.chunk_size = MAX_CHUNK_SIZE; // 67,108,864
    let mut manifest = split_model(&opts).unwrap();
    let manifest_path = store_dir.join("manifest.json");

    // Baseline verifies cleanly under 64 MiB RLIMIT_AS.
    let ok =
        run_cli_under_64mb_rlimit_as(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
    assert_eq!(ok.status.code(), Some(0));

    // Stream-write the exact 200,001-tensor safetensors file (1 expected + 200,000 extra U8 [1])
    // without allocating the full 16.58 MiB file in test memory.
    let extra_count: usize = 200_000;
    let build_200k_safetensors = |out_path: &Path| -> u64 {
        let mut header = String::new();
        header.push_str(r#"{"model.layers.0.a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#);
        for i in 0..extra_count {
            use std::fmt::Write as _;
            let start = 4 + i;
            let end = start + 1;
            let _ = write!(
                header,
                r#","model.layers.0.t{i:06}":{{"dtype":"U8","shape":[1],"data_offsets":[{start},{end}]}}"#
            );
        }
        header.push('}');
        let hdr_len = header.len() as u64;

        let mut w = BufWriter::new(File::create(out_path).unwrap());
        w.write_all(&hdr_len.to_le_bytes()).unwrap();
        w.write_all(header.as_bytes()).unwrap();
        w.write_all(&[0x11u8; 4]).unwrap();
        let pad = vec![0x22u8; 4096];
        let mut rem = extra_count;
        while rem > 0 {
            let take = rem.min(pad.len());
            w.write_all(&pad[..take]).unwrap();
            rem -= take;
        }
        w.flush().unwrap();
        8 + hdr_len + 4 + (extra_count as u64)
    };

    // Overwrite shard 0 with the 200,001-tensor file and recompute 1-leaf chunks.idx + chunk_root
    // while keeping `expected_tensors` unchanged (1 entry).
    let shard_path = store_dir.join(&manifest.shards[0].relative_path);
    let idx_path = store_dir.join(&manifest.shards[0].chunks_index_path);
    fs::remove_file(&shard_path).unwrap();
    let total_bytes = build_200k_safetensors(&shard_path);

    let mut hasher = pu_shards::StreamingChunkHasher::new(manifest.chunk_size).unwrap();
    {
        let mut rf = File::open(&shard_path).unwrap();
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = std::io::Read::read(&mut rf, &mut buf).unwrap();
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]).unwrap();
        }
    }
    let (hashed_bytes, leaves, root) = hasher.finalize().unwrap();
    assert_eq!(hashed_bytes, total_bytes);
    assert_eq!(leaves.len(), 1);
    make_writable(&idx_path);
    fs::write(&idx_path, pu_shards::encode_chunks_index(&leaves)).unwrap();
    manifest.shards[0].total_bytes = total_bytes;
    manifest.shards[0].n_chunks = 1;
    manifest.shards[0].chunk_root = hex::encode(root);
    make_writable(&manifest_path);
    fs::write(
        &manifest_path,
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();

    // 1. Full verify, stage verify, and reassemble under 64 MiB RLIMIT_AS -> exit code 1,
    //    specific unexpected-extra-tensor rejection, compact diagnostic (< 1 KiB), zero output.
    let reassemble_out = tmp.path().join("reassembled_200k.safetensors");
    for (label, args) in [
        (
            "verify",
            vec!["verify", "--manifest", manifest_path.to_str().unwrap()],
        ),
        (
            "verify_stage",
            vec![
                "verify",
                "--manifest",
                manifest_path.to_str().unwrap(),
                "--stage-range",
                "0-1",
            ],
        ),
        (
            "reassemble",
            vec![
                "reassemble",
                "--manifest",
                manifest_path.to_str().unwrap(),
                "--output",
                reassemble_out.to_str().unwrap(),
            ],
        ),
    ] {
        let out = run_cli_under_64mb_rlimit_as(&args);
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.code(),
            Some(1),
            "F2 {label} must exit cleanly with code 1 (no SIGABRT), got {:?}; stderr: {stderr}",
            out.status
        );
        assert!(
            stderr.contains("unexpected extra tensor"),
            "F2 {label} expected 'unexpected extra tensor' in stderr, got: {stderr}"
        );
        assert!(
            stderr.len() < 1024,
            "F2 {label} diagnostic must be bounded (< 1 KiB), got {} bytes",
            stderr.len()
        );
        assert!(
            !reassemble_out.exists(),
            "F2 {label} must not publish reassembled output"
        );
    }

    // 2. Splitting the exact same 200,001-tensor source file under 64 MiB RLIMIT_AS -> exit code 1,
    //    no signal, zero output directory or leftover `.part` files.
    let split_src = tmp.path().join("hf_200k");
    let split_out = tmp.path().join("store_200k");
    fs::create_dir_all(&split_src).unwrap();
    fs::copy(hf_dir.join("config.json"), split_src.join("config.json")).unwrap();
    fs::copy(&shard_path, split_src.join("model.safetensors")).unwrap();

    let out = run_cli_under_64mb_rlimit_as(&[
        "split",
        "--input",
        split_src.to_str().unwrap(),
        "--output",
        split_out.to_str().unwrap(),
        "--ranges",
        "0-1",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(1),
        "F2 split (200k descriptors) must exit cleanly with code 1 (no SIGABRT), got {:?}; stderr: {stderr}",
        out.status
    );
    assert!(
        stderr.contains("memory budget") || stderr.contains("exceeds"),
        "F2 split expected bounded memory/budget error, got: {stderr}"
    );
    assert!(
        !split_out.exists(),
        "F2 split must not publish output or leave .part files"
    );
}

/// F3 (cycle 4) regression test: contradictory MoE declarations (out-of-range expert ID vs
/// `num_routed_experts`, `num_experts_per_tok` > pool, routed experts in `first_k_dense_replace`
/// dense prefix) MUST be rejected across `split`, full `verify`, and `verify --stage-range`,
/// while valid MoE controls (including omitted optional fields and frontier `top_k=32 / 512`
/// experts) MUST continue to pass (`INV-2`).
#[test]
fn s2_f3_contradictory_moe_declarations_rejected_and_controls_accepted() {
    let tmp = tempdir().unwrap();

    // 1. Valid 1-layer DeepSeek-style MoE control (experts 0, 1; num_routed_experts=2; top_k=2; first_k=0).
    let hf_dir = tmp.path().join("hf_moe_ctrl");
    let store_dir = tmp.path().join("store_moe_ctrl");
    fs::create_dir_all(&hf_dir).unwrap();
    let valid_cfg = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "vocab_size": 8,
        "num_attention_heads": 2,
        "num_routed_experts": 2,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 0,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&valid_cfg).unwrap(),
    )
    .unwrap();

    let mut moe_tensors = BTreeMap::new();
    moe_tensors.insert(
        "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
        (TensorDtype::F32, vec![1, 1], vec![0x11u8; 4]),
    );
    moe_tensors.insert(
        "model.layers.0.mlp.experts.1.gate_proj.weight".to_string(),
        (TensorDtype::F32, vec![1, 1], vec![0x22u8; 4]),
    );
    write_safetensors_from_slices(
        &hf_dir.join("model.safetensors"),
        &moe_tensors,
        &BTreeMap::new(),
    )
    .unwrap();

    let opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 1).unwrap()]);
    let base_manifest = split_model(&opts).unwrap();
    let report = verify_manifest_file(&store_dir.join("manifest.json")).unwrap();
    assert_eq!(report.verified_tensors, 2);
    let stage_report = verify_stage_range(
        &store_dir.join("manifest.json"),
        LayerRange::new(0, 1).unwrap(),
    )
    .unwrap();
    assert_eq!(stage_report.verified_tensors, 2);
    let _ = base_manifest.to_binary_v1().unwrap();

    // 2. Three independent contradictions mutated one field at a time in `manifest.json`,
    //    verified in BOTH full verify and stage verify.
    type ManifestMutator = fn(&mut ModelManifest);
    let cases: [(&str, ManifestMutator, &str); 5] = [
        (
            "num_routed_experts_1_only",
            |m: &mut ModelManifest| m.num_routed_experts = 1,
            "num_routed_experts",
        ),
        (
            "num_routed_experts_1_isolated_oob_id",
            |m: &mut ModelManifest| {
                m.num_routed_experts = 1;
                m.num_experts_per_tok = 1;
            },
            "out of range for num_routed_experts",
        ),
        (
            "top_k_u32_max",
            |m: &mut ModelManifest| m.num_experts_per_tok = u32::MAX,
            "num_experts_per_tok",
        ),
        (
            "top_k_3_gt_2",
            |m: &mut ModelManifest| m.num_experts_per_tok = 3,
            "num_experts_per_tok",
        ),
        (
            "first_k_dense_replace_1",
            |m: &mut ModelManifest| m.first_k_dense_replace = 1,
            "first_k_dense_replace",
        ),
    ];

    for (label, mutate, expected_substr) in &cases {
        let mut bad = base_manifest.clone();
        mutate(&mut bad);
        let bad_manifest_path = store_dir.join(format!("manifest_{label}.json"));
        fs::write(&bad_manifest_path, serde_json::to_vec_pretty(&bad).unwrap()).unwrap();

        let err_full = verify_manifest_file(&bad_manifest_path).unwrap_err();
        assert!(
            matches!(err_full, ShardError::ManifestValidation(_))
                && err_full.to_string().contains(expected_substr),
            "full verify ({label}) expected ManifestValidation containing '{expected_substr}', got: {err_full}"
        );

        let err_stage =
            verify_stage_range(&bad_manifest_path, LayerRange::new(0, 1).unwrap()).unwrap_err();
        assert!(
            matches!(err_stage, ShardError::ManifestValidation(_))
                && err_stage.to_string().contains(expected_substr),
            "stage verify ({label}) expected ManifestValidation containing '{expected_substr}', got: {err_stage}"
        );
    }

    // 3. Same three contradictions in `config.json` rejected by `split_model` BEFORE creating output dir.
    for (label, cfg_patch) in [
        (
            "split_routed_1_oob",
            serde_json::json!({
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "hidden_size": 4,
                "vocab_size": 8,
                "num_attention_heads": 2,
                "num_routed_experts": 1,
                "num_experts_per_tok": 1,
                "first_k_dense_replace": 0,
                "torch_dtype": "float32"
            }),
        ),
        (
            "split_top_k_u32_max",
            serde_json::json!({
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "hidden_size": 4,
                "vocab_size": 8,
                "num_attention_heads": 2,
                "num_routed_experts": 2,
                "num_experts_per_tok": u32::MAX,
                "first_k_dense_replace": 0,
                "torch_dtype": "float32"
            }),
        ),
        (
            "split_first_k_dense_1",
            serde_json::json!({
                "architectures": ["DeepseekV3ForCausalLM"],
                "model_type": "deepseek_v3",
                "num_hidden_layers": 1,
                "hidden_size": 4,
                "vocab_size": 8,
                "num_attention_heads": 2,
                "num_routed_experts": 2,
                "num_experts_per_tok": 2,
                "first_k_dense_replace": 1,
                "torch_dtype": "float32"
            }),
        ),
    ] {
        let bad_hf = tmp.path().join(format!("hf_{label}"));
        let bad_out = tmp.path().join(format!("out_{label}"));
        fs::create_dir_all(&bad_hf).unwrap();
        fs::write(
            bad_hf.join("config.json"),
            serde_json::to_vec_pretty(&cfg_patch).unwrap(),
        )
        .unwrap();
        fs::copy(
            hf_dir.join("model.safetensors"),
            bad_hf.join("model.safetensors"),
        )
        .unwrap();

        let err = split_model(&SplitOptions::new(
            &bad_hf,
            &bad_out,
            vec![LayerRange::new(0, 1).unwrap()],
        ))
        .unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidConfig(_)),
            "split ({label}) expected InvalidConfig, got: {err}"
        );
        assert!(
            !bad_out.exists(),
            "split ({label}) must not create output dir on invalid MoE config"
        );
    }

    // 4. Multi-layer dense prefix contradiction: 2-layer MoE with `first_k_dense_replace=1`,
    //    layer 0 has routed experts AND layer 1 has routed experts -> rejected in split & verify.
    {
        let bad_hf = tmp.path().join("hf_multilayer_dense_prefix_violation");
        let bad_out = tmp.path().join("out_multilayer_dense_prefix_violation");
        fs::create_dir_all(&bad_hf).unwrap();
        let cfg = serde_json::json!({
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "num_routed_experts": 2,
            "num_experts_per_tok": 2,
            "first_k_dense_replace": 1,
            "torch_dtype": "float32"
        });
        fs::write(
            bad_hf.join("config.json"),
            serde_json::to_vec_pretty(&cfg).unwrap(),
        )
        .unwrap();
        let mut t = BTreeMap::new();
        t.insert(
            "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            (TensorDtype::F32, vec![1, 1], vec![0x11u8; 4]),
        );
        t.insert(
            "model.layers.1.mlp.experts.0.gate_proj.weight".to_string(),
            (TensorDtype::F32, vec![1, 1], vec![0x22u8; 4]),
        );
        write_safetensors_from_slices(&bad_hf.join("model.safetensors"), &t, &BTreeMap::new())
            .unwrap();
        let err = split_model(&SplitOptions::new(
            &bad_hf,
            &bad_out,
            vec![LayerRange::new(0, 2).unwrap()],
        ))
        .unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidConfig(_))
                && err.to_string().contains("first_k_dense_replace"),
            "expected dense-prefix contradiction error, got: {err}"
        );
        assert!(!bad_out.exists());
    }

    // 5. Optional absent MoE fields control (all MoE config fields omitted; and frontier top_k=32 / 512).
    {
        let opt_hf = tmp.path().join("hf_moe_optional_absent");
        let opt_out = tmp.path().join("out_moe_optional_absent");
        fs::create_dir_all(&opt_hf).unwrap();
        let opt_cfg = serde_json::json!({
            "architectures": ["DeepseekV3ForCausalLM"],
            "model_type": "deepseek_v3",
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            opt_hf.join("config.json"),
            serde_json::to_vec_pretty(&opt_cfg).unwrap(),
        )
        .unwrap();
        fs::copy(
            hf_dir.join("model.safetensors"),
            opt_hf.join("model.safetensors"),
        )
        .unwrap();

        let m = split_model(&SplitOptions::new(
            &opt_hf,
            &opt_out,
            vec![LayerRange::new(0, 1).unwrap()],
        ))
        .unwrap();
        assert!(m.is_moe);
        assert_eq!(m.num_routed_experts, 0);
        assert_eq!(m.num_experts_per_tok, 0);
        assert_eq!(m.first_k_dense_replace, 0);
        verify_manifest_file(&opt_out.join("manifest.json")).unwrap();
        verify_stage_range(
            &opt_out.join("manifest.json"),
            LayerRange::new(0, 1).unwrap(),
        )
        .unwrap();
        let _ = m.to_binary_v1().unwrap();
    }

    // 6. Frontier 2026+ MoE control: 512 routed experts, top_k=32, first_k_dense_replace=1.
    {
        let f_hf = tmp.path().join("hf_frontier_moe");
        let f_out = tmp.path().join("out_frontier_moe");
        fs::create_dir_all(&f_hf).unwrap();
        let f_cfg = serde_json::json!({
            "architectures": ["FrontierMoeForCausalLM"],
            "model_type": "frontier_moe",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "num_routed_experts": 512,
            "num_experts_per_tok": 32,
            "first_k_dense_replace": 1,
            "torch_dtype": "bfloat16"
        });
        fs::write(
            f_hf.join("config.json"),
            serde_json::to_vec_pretty(&f_cfg).unwrap(),
        )
        .unwrap();
        let mut ft = BTreeMap::new();
        ft.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            (TensorDtype::BF16, vec![2, 2], vec![0x10u8; 8]),
        );
        ft.insert(
            "model.layers.1.mlp.gate.weight".to_string(),
            (TensorDtype::BF16, vec![512, 4], vec![0x20u8; 4096]),
        );
        // Exactly enough distinct experts, including both ends of the ID space.
        for expert in (0..31).chain([511]) {
            ft.insert(
                format!("model.layers.1.mlp.experts.{expert}.gate_proj.weight"),
                (TensorDtype::BF16, vec![2, 4], vec![0x30u8; 16]),
            );
        }
        write_safetensors_from_slices(&f_hf.join("model.safetensors"), &ft, &BTreeMap::new())
            .unwrap();

        let m = split_model(&SplitOptions::new(
            &f_hf,
            &f_out,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        ))
        .unwrap();
        assert_eq!(m.num_routed_experts, 512);
        assert_eq!(m.num_experts_per_tok, 32);
        assert_eq!(m.per_layer_stats[1].num_routed_experts_present, 32);
        assert_eq!(m.first_k_dense_replace, 1);
        verify_manifest_file(&f_out.join("manifest.json")).unwrap();
        verify_stage_range(&f_out.join("manifest.json"), LayerRange::new(1, 2).unwrap()).unwrap();
        let _ = m.to_binary_v1().unwrap();
    }
}

/// Large valid descriptor-count control: 90,305-tensor, 61-layer DeepSeek-V3-scale MoE model
/// MUST continue to split and verify cleanly across single-stage (`0-61`), two-stage (`0-31,31-61`),
/// and per-layer (`0-1,...,60-61`) partitions without hitting memory or descriptor limits.
#[test]
fn s2_large_90305_tensor_61_layer_moe_roundtrip_control() {
    use std::fmt::Write as _;
    use std::io::BufWriter;

    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf_90k");
    fs::create_dir_all(&hf_dir).unwrap();

    let cfg = serde_json::json!({
        "architectures": ["DeepseekV3ForCausalLM"],
        "model_type": "deepseek_v3",
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "vocab_size": 129280,
        "num_attention_heads": 128,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "num_routed_experts": 256,
        "num_experts_per_tok": 8,
        "first_k_dense_replace": 3,
        "torch_dtype": "bfloat16"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    // Build exact 90,305 tensors:
    // - 3 shared boundary tensors (embed, norm, lm_head)
    // - 3 dense layers (0..3) x 4 tensors = 12
    // - 58 MoE layers (3..61) x (256 experts x 6 tensors + 21 attn/router/shared) = 58 * 1557 = 90,306?
    //   Use 256 experts x 6 + 20 = 1,556 * 58 = 90,248 + 3 + 3*18 (54) = 90,305 tensors!
    let mut header = String::with_capacity(11 * 1024 * 1024);
    header.push('{');
    let mut offset: u64 = 0;
    let mut count: usize = 0;
    let mut add_tensor = |name: &str| {
        if count > 0 {
            header.push(',');
        }
        let next = offset + 2;
        let _ = write!(
            header,
            r#""{name}":{{"dtype":"BF16","shape":[1],"data_offsets":[{offset},{next}]}}"#
        );
        offset = next;
        count += 1;
    };

    add_tensor("lm_head.weight");
    add_tensor("model.embed_tokens.weight");
    add_tensor("model.norm.weight");

    for layer in 0..3u32 {
        for k in 0..18u32 {
            add_tensor(&format!("model.layers.{layer}.self_attn.p{k}.weight"));
        }
    }
    for layer in 3..61u32 {
        add_tensor(&format!("model.layers.{layer}.mlp.gate.weight"));
        for k in 0..19u32 {
            add_tensor(&format!("model.layers.{layer}.self_attn.p{k}.weight"));
        }
        for e in 0..256u32 {
            for proj in ["g", "u", "d", "gs", "us", "ds"] {
                add_tensor(&format!("model.layers.{layer}.mlp.experts.{e}.{proj}"));
            }
        }
    }
    header.push('}');
    assert_eq!(count, 90_305);

    {
        let mut w = BufWriter::new(File::create(hf_dir.join("model.safetensors")).unwrap());
        w.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        w.write_all(header.as_bytes()).unwrap();
        let payload = vec![0x5Au8; 4096];
        let mut rem = offset as usize;
        while rem > 0 {
            let take = rem.min(payload.len());
            w.write_all(&payload[..take]).unwrap();
            rem -= take;
        }
        w.flush().unwrap();
    }
    drop(header);

    let partitions: [(&str, Vec<LayerRange>); 3] = [
        ("single_0_61", vec![LayerRange::new(0, 61).unwrap()]),
        (
            "two_stage",
            vec![
                LayerRange::new(0, 31).unwrap(),
                LayerRange::new(31, 61).unwrap(),
            ],
        ),
        (
            "per_layer_61",
            (0..61u32)
                .map(|l| LayerRange::new(l, l + 1).unwrap())
                .collect(),
        ),
    ];

    for (label, ranges) in partitions {
        let store_dir = tmp.path().join(format!("store_{label}"));
        let opts = SplitOptions::new(&hf_dir, &store_dir, ranges);
        let manifest = split_model(&opts).unwrap();
        assert_eq!(manifest.num_layers, 61);
        let report = verify_manifest_file(&store_dir.join("manifest.json")).unwrap();
        assert_eq!(report.verified_tensors, 90_305);
    }
}

/// F1 regression test (cycle 4): exact mixed-size splitter output (1 F32 [4,4] tensor with
/// 55 x 1 MiB metadata values `0000`..`0054` + 1 x 4 MiB value `"last"`, ~61.87 MiB manifest)
/// MUST NEVER abort with SIGABRT under Linux `RLIMIT_AS = 64 MiB`:
/// - `verify` and `verify --stage-range 0-1` stream-validate `source_metadata` without retaining
///   values in RAM and succeed (exit 0).
/// - `reassemble` detects memory exhaustion cleanly via fallible allocation + next-token headroom
///   probing, exiting with code 1 (never SIGABRT), leaving zero output and zero staging files.
/// - Under normal resources, all three consumers succeed and round-trip byte-for-byte.
#[cfg(target_os = "linux")]
#[test]
fn s2_f1_mixed_size_splitter_metadata_under_64mb_rlimit_as() {
    let tmp = tempdir().unwrap();
    let hf_dir = tmp.path().join("hf_mixed_meta");
    let store_dir = tmp.path().join("store_mixed_meta");
    fs::create_dir_all(&hf_dir).unwrap();

    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "torch_dtype": "float32"
    });
    fs::write(
        hf_dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let tensor_bytes = vec![0x7Au8; 64];
    let mut tensors = BTreeMap::new();
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".to_string(),
        (TensorDtype::F32, vec![4, 4], tensor_bytes.clone()),
    );

    let one_mib = "a".repeat(1024 * 1024);
    let four_mib = "z".repeat(4 * 1024 * 1024);
    let mut meta = BTreeMap::new();
    for i in 0..55u32 {
        meta.insert(format!("{i:04}"), one_mib.clone());
    }
    meta.insert("last".to_string(), four_mib);
    write_safetensors_from_slices(&hf_dir.join("model.safetensors"), &tensors, &meta).unwrap();
    drop(meta);

    let bin = env!("CARGO_BIN_EXE_pu-shards");
    let split_out = Command::new(bin)
        .args([
            "split",
            "--input",
            hf_dir.to_str().unwrap(),
            "--output",
            store_dir.to_str().unwrap(),
            "--ranges",
            "0-1",
        ])
        .output()
        .unwrap();
    assert!(
        split_out.status.success(),
        "normal split failed: {}",
        String::from_utf8_lossy(&split_out.stderr)
    );

    let manifest_path = store_dir.join("manifest.json");
    let manifest_len = fs::metadata(&manifest_path).unwrap().len();
    assert!(
        manifest_len > 59 * 1024 * 1024,
        "expected >59 MiB manifest, got {manifest_len}"
    );

    // 1. Under `RLIMIT_AS = 64 MiB`: `verify` and `verify --stage-range 0-1` MUST succeed (exit 0),
    //    because verification stream-validates `source_metadata` without retaining values in RAM.
    let v_64 =
        run_cli_under_64mb_rlimit_as(&["verify", "--manifest", manifest_path.to_str().unwrap()]);
    assert_eq!(
        v_64.status.code(),
        Some(0),
        "64 MiB verify must succeed (never SIGABRT), got {:?}; stderr: {}",
        v_64.status,
        String::from_utf8_lossy(&v_64.stderr)
    );

    let vs_64 = run_cli_under_64mb_rlimit_as(&[
        "verify",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--stage-range",
        "0-1",
    ]);
    assert_eq!(
        vs_64.status.code(),
        Some(0),
        "64 MiB verify --stage-range must succeed (never SIGABRT), got {:?}; stderr: {}",
        vs_64.status,
        String::from_utf8_lossy(&vs_64.stderr)
    );

    // 2. Under `RLIMIT_AS = 64 MiB`: `reassemble` CANNOT hold 59 MiB of retained metadata + header
    //    inside 64 MiB virtual address space, so it MUST return a clean bounded exit code 1 (NEVER
    //    a signal / SIGABRT), leaving zero output file and zero staging artifacts.
    let out_64_dir = tmp.path().join("out_64");
    fs::create_dir_all(&out_64_dir).unwrap();
    let out_64 = out_64_dir.join("reassembled_64.safetensors");
    let r_64 = run_cli_under_64mb_rlimit_as(&[
        "reassemble",
        "--manifest",
        manifest_path.to_str().unwrap(),
        "--output",
        out_64.to_str().unwrap(),
    ]);
    assert_eq!(
        r_64.status.code(),
        Some(1),
        "64 MiB reassemble must exit cleanly with code 1 (never SIGABRT), got {:?}; stderr: {}",
        r_64.status,
        String::from_utf8_lossy(&r_64.stderr)
    );
    let r_64_stderr = String::from_utf8_lossy(&r_64.stderr);
    assert!(
        r_64_stderr.contains("memory allocation of") && r_64_stderr.contains("failed"),
        "expected typed MemoryLimitExceeded error in stderr, got: {r_64_stderr}"
    );
    assert!(
        !out_64.exists(),
        "failed 64 MiB reassemble must not publish output"
    );
    for entry in fs::read_dir(&out_64_dir).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().to_string();
        assert!(
            !name.starts_with(".pu-stage") && !name.ends_with(".part"),
            "leftover staging artifact after 64 MiB reassemble failure: {name}"
        );
    }

    // 3. Under normal resources, `reassemble` succeeds and matches original tensor + all 56 metadata keys.
    let out_normal = tmp.path().join("reassembled_normal.safetensors");
    let r_ok = Command::new(bin)
        .args([
            "reassemble",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--output",
            out_normal.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        r_ok.status.success(),
        "normal reassemble failed: {}",
        String::from_utf8_lossy(&r_ok.stderr)
    );
    let mut rf = File::open(&out_normal).unwrap();
    let hdr = parse_safetensors_header(&mut rf, &out_normal).unwrap();
    assert_eq!(hdr.metadata.len(), 56);
    assert_eq!(hdr.metadata["0000"].len(), 1024 * 1024);
    assert_eq!(hdr.metadata["last"].len(), 4 * 1024 * 1024);
    let raw = fs::read(&out_normal).unwrap();
    let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
    assert_eq!(
        st.tensor("model.layers.0.self_attn.q_proj.weight")
            .unwrap()
            .data(),
        tensor_bytes.as_slice()
    );
}

/// F2 regression test (cycle 4): unified metadata key-set policy across `split`, `manifest.validate`,
/// `verify`, `verify --stage-range`, and `reassemble` — NO store accepted by `split`/`verify` can
/// ever fail `reassemble`. Tests 1,024 x 4 KiB keys (single file), 4,096 x 4 KiB keys merged
/// across 2 source files (at exact `MAX_METADATA_ENTRIES` cap), and rejects 4,097 merged keys and
/// 4,097-byte keys BEFORE publishing any store.
#[test]
fn s2_f2_unified_metadata_key_policy_1024x4k_and_merged_boundaries() {
    let tmp = tempdir().unwrap();

    // 1. Exact F2 reproducer: 5 F32 tensors + 1,024 unique 4,096-byte keys and 1-byte values.
    {
        let hf_dir = tmp.path().join("hf_1024x4k");
        let store_dir = tmp.path().join("store_1024x4k");
        let out_path = tmp.path().join("reassembled_1024x4k.safetensors");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (TensorDtype::F32, vec![8, 4], vec![0x11u8; 128]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0x22u8; 64]),
        );
        tensors.insert(
            "model.layers.0.mlp.gate_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0x33u8; 64]),
        );
        tensors.insert(
            "model.norm.weight".to_string(),
            (TensorDtype::F32, vec![4], vec![0x44u8; 16]),
        );
        tensors.insert(
            "lm_head.weight".to_string(),
            (TensorDtype::F32, vec![8, 4], vec![0x55u8; 128]),
        );

        let mut meta = BTreeMap::new();
        for i in 0..1_024u32 {
            meta.insert(format!("{i:04096}"), "x".to_string());
        }
        write_safetensors_from_slices(&hf_dir.join("model.safetensors"), &tensors, &meta).unwrap();

        let mut opts = SplitOptions::new(&hf_dir, &store_dir, vec![LayerRange::new(0, 1).unwrap()]);
        opts.chunk_size = 29;
        let manifest = split_model(&opts).unwrap();
        assert_eq!(manifest.source_metadata.len(), 1_024);

        let manifest_path = store_dir.join("manifest.json");
        verify_manifest_file(&manifest_path).unwrap();
        verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
        let report = reassemble_model(&manifest_path, &out_path).unwrap();
        assert_eq!(report.tensor_count, 5);

        let mut rf = File::open(&out_path).unwrap();
        let hdr = parse_safetensors_header(&mut rf, &out_path).unwrap();
        assert_eq!(hdr.metadata.len(), 1_024);
        assert_eq!(hdr.metadata[&format!("{:04096}", 0)], "x");
        assert_eq!(hdr.metadata[&format!("{:04096}", 1023)], "x");

        let raw = fs::read(&out_path).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        for (name, (_, _, expected_bytes)) in &tensors {
            assert_eq!(st.tensor(name).unwrap().data(), expected_bytes.as_slice());
        }
    }

    // Helper for 2-file merged key-count boundary fixtures with 4,096-byte keys.
    let build_merged_4k_key_fixture = |hf_dir: &Path, count_a: usize, count_b: usize| {
        fs::create_dir_all(hf_dir).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut meta0 = BTreeMap::new();
        for i in 0..count_a {
            meta0.insert(format!("a{i:04095}"), "1".to_string());
        }
        let mut t0 = BTreeMap::new();
        t0.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0xAAu8; 64]),
        );
        write_safetensors_from_slices(&hf_dir.join("part0.safetensors"), &t0, &meta0).unwrap();

        let mut meta1 = BTreeMap::new();
        for i in 0..count_b {
            meta1.insert(format!("b{i:04095}"), "2".to_string());
        }
        let mut t1 = BTreeMap::new();
        t1.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0xBBu8; 64]),
        );
        write_safetensors_from_slices(&hf_dir.join("part1.safetensors"), &t1, &meta1).unwrap();

        let index = serde_json::json!({
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "part0.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "part1.safetensors"
            }
        });
        fs::write(
            hf_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&index).unwrap(),
        )
        .unwrap();
    };

    // 2. Merged 2-file boundary AT exact cap: 2,048 + 2,048 = 4,096 unique 4 KiB keys (~16.8 MiB key bytes).
    //    MUST pass split, verify, verify --stage-range, AND reassemble byte-for-byte.
    {
        let hf_at = tmp.path().join("hf_merged_4096");
        let store_at = tmp.path().join("store_merged_4096");
        let out_at = tmp.path().join("reassembled_merged_4096.safetensors");
        build_merged_4k_key_fixture(&hf_at, 2_048, 2_048);

        let opts = SplitOptions::new(
            &hf_at,
            &store_at,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let manifest = split_model(&opts).unwrap();
        assert_eq!(manifest.source_metadata.len(), MAX_METADATA_ENTRIES);

        let manifest_path = store_at.join("manifest.json");
        verify_manifest_file(&manifest_path).unwrap();
        verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
        verify_stage_range(&manifest_path, LayerRange::new(1, 2).unwrap()).unwrap();
        let report = reassemble_model(&manifest_path, &out_at).unwrap();
        assert_eq!(report.tensor_count, 2);

        let raw = fs::read(&out_at).unwrap();
        let st = safetensors::SafeTensors::deserialize(&raw).unwrap();
        assert_eq!(
            st.tensor("model.layers.0.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            vec![0xAAu8; 64].as_slice()
        );
        assert_eq!(
            st.tensor("model.layers.1.self_attn.q_proj.weight")
                .unwrap()
                .data(),
            vec![0xBBu8; 64].as_slice()
        );
    }

    // 3. Merged 2-file boundary JUST ABOVE entry cap (2,048 + 2,049 = 4,097 keys) -> rejected BEFORE publish.
    {
        let hf_over = tmp.path().join("hf_merged_4097");
        let store_over = tmp.path().join("store_merged_4097");
        build_merged_4k_key_fixture(&hf_over, 2_048, 2_049);

        let opts = SplitOptions::new(
            &hf_over,
            &store_over,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::InvalidSafetensorsHeader(_))
                && err.to_string().contains("entry count exceeds"),
            "expected entry count rejection on 4,097 merged keys, got: {err}"
        );
        assert!(
            !store_over.exists(),
            "store must not be created when merged metadata exceeds MAX_METADATA_ENTRIES"
        );
    }

    // 4. Single-file boundary JUST ABOVE key-length cap (4,097-byte key) -> rejected BEFORE publish.
    {
        let hf_key = tmp.path().join("hf_key_4097");
        let store_key = tmp.path().join("store_key_4097");
        fs::create_dir_all(&hf_key).unwrap();
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 1,
            "hidden_size": 4,
            "vocab_size": 8,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_key.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![4, 4], vec![0xCCu8; 64]),
        );
        let mut meta = BTreeMap::new();
        meta.insert("k".repeat(4_097), "v".to_string());
        write_safetensors_from_slices(&hf_key.join("model.safetensors"), &tensors, &meta).unwrap();

        let opts = SplitOptions::new(&hf_key, &store_key, vec![LayerRange::new(0, 1).unwrap()]);
        let err = split_model(&opts).unwrap_err();
        assert!(
            matches!(err, ShardError::ManifestValidation(_))
                && err.to_string().contains("key length"),
            "expected ManifestValidation key length error for 4,097-byte key, got: {err}"
        );
        assert!(
            !store_key.exists(),
            "store must not be created when key length exceeds MAX_METADATA_KEY_BYTES"
        );
    }
}

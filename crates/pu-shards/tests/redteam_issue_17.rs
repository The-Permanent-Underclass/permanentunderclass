//! Adversarial red-team regression suite for Issue #17 (`pu-shards`).
//!
//! Every test here attacks a boundary from SECURITY.md `S1`/`S2`/`S7`, INV-2/INV-7, or
//! the wire/binary manifests: malformed safetensors framing, path-escape parsing,
//! symlink races/aliases, Merkle width confusion, exact chunk boundaries, zero-sized
//! tensors, duplicate JSON keys via escapes, poisoned MoE accounting, binary codec
//! single-byte mutations, and CLI refusal paths.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::process::Command;

use pu_shards::binary_manifest::{
    MANIFEST_BINARY_VERSION_V1, MODEL_FLAG_HAS_MLA, MODEL_FLAG_IS_MOE, NONE_U16,
};
use pu_shards::safetensors_io::{
    build_canonical_safetensors_header, WriteTensorSpec,
};
use pu_shards::{
    compute_merkle_root, encode_chunks_index, hash_chunk_leaf, parse_safetensors_header,
    proof_for_chunk, reassemble_model, split_model, validate_safe_rel_path, verify_chunk_proof,
    verify_manifest_file, verify_stage_range, write_safetensors_from_slices, ExpectedTensor,
    LayerRange, ModelManifest, ModelManifestV1, ShardError, ShardKind, ShardManifestV1,
    SplitOptions, TensorDtype, DEFAULT_CHUNK_SIZE, MODEL_MANIFEST_V1_BYTES,
    SHARD_MANIFEST_V1_BYTES,
};
use tempfile::tempdir;

type TensorMap = BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>;

fn det(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0xff) as u8
        })
        .collect()
}

fn write_raw_safetensors(path: &Path, header_json: &[u8], data: &[u8]) -> Vec<u8> {
    let _ = fs::remove_file(path);
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    raw.extend_from_slice(header_json);
    raw.extend_from_slice(data);
    fs::write(path, &raw).unwrap();
    raw
}

fn read_tensor_payloads(path: &Path) -> BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)> {
    let raw = fs::read(path).unwrap();
    let mut f = File::open(path).unwrap();
    let hdr = parse_safetensors_header(&mut f, path).unwrap();
    let mut out = BTreeMap::new();
    for (name, desc) in hdr.tensors {
        let start = (hdr.data_start + desc.data_offsets.0) as usize;
        let end = (hdr.data_start + desc.data_offsets.1) as usize;
        out.insert(name, (desc.dtype, desc.shape, raw[start..end].to_vec()));
    }
    out
}

fn install_index(path: &Path, raw_json: &str) {
    let _ = fs::remove_file(path);
    fs::write(path, raw_json).unwrap();
}

fn make_llama_fixture(dir: &Path, layers: u32) -> TensorMap {
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": layers,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "torch_dtype": "float32"
    });
    fs::write(
        dir.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = TensorMap::new();
    tensors.insert(
        "model.embed_tokens.weight".into(),
        (TensorDtype::F32, vec![16, 8], det(1, 512)),
    );
    tensors.insert(
        "model.norm.weight".into(),
        (TensorDtype::F32, vec![8], det(2, 32)),
    );
    tensors.insert(
        "lm_head.weight".into(),
        (TensorDtype::F32, vec![16, 8], det(3, 512)),
    );
    for l in 0..layers {
        tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            (
                TensorDtype::F32,
                vec![8, 8],
                det(100 + u64::from(l), 256),
            ),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.gate_proj.weight"),
            (
                TensorDtype::F32,
                vec![8, 8],
                det(200 + u64::from(l), 256),
            ),
        );
    }
    write_safetensors_from_slices(&dir.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();
    tensors
}

fn split_store(dir: &Path, chunk_size: u32, ranges: Vec<LayerRange>) -> (std::path::PathBuf, ModelManifest) {
    let hf = dir.join("hf");
    let store = dir.join("store");
    fs::create_dir_all(&hf).unwrap();
    make_llama_fixture(&hf, 4);
    let mut opts = SplitOptions::new(&hf, &store, ranges);
    opts.chunk_size = chunk_size;
    opts.model_id = Some("redteam-i17".into());
    let manifest = split_model(&opts).unwrap();
    (store, manifest)
}

fn make_writable(path: &Path) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(meta) = fs::metadata(path) {
            let mut p = meta.permissions();
            p.set_mode(p.mode() | 0o200);
            fs::set_permissions(path, p).unwrap();
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// 1. Merkle width-confusion: raw `verify_chunk_proof` is intentionally wide-malleable
/// (promoted right edge), while `ShardEntry::verify_chunk` pins the requested width/index.
/// Exhaustively prove every alternate `(index,total_chunks)` fails at the shard boundary,
/// plus truncated/extra/swapped sibling paths.
#[test]
fn rt_merkle_width_confusion_is_rejected_by_shard_entry_binding() {
    // Standalone raw proof malleability demo: a 3-leaf root also accepts the same path
    // labelled as width 4 for chunk 0 because verification only folds the provided path.
    let chunks3 = [b"a".as_slice(), b"b", b"c"];
    let leaves3: Vec<[u8; 32]> = chunks3
        .iter()
        .enumerate()
        .map(|(i, c)| hash_chunk_leaf(i as u32, c))
        .collect();
    let root3 = compute_merkle_root(&leaves3).unwrap();
    let mut wide = proof_for_chunk(&leaves3, 0).unwrap();
    wide.total_chunks = 4;
    verify_chunk_proof(chunks3[0], &wide, &root3).unwrap();

    // Real store: chunk_size 37 spans multiple chunks so every leaf/proof shape is exercised.
    let tmp = tempdir().unwrap();
    let (store, manifest) = split_store(
        tmp.path(),
        37,
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
        ],
    );
    let manifest_path = store.join("manifest.json");
    verify_manifest_file(&manifest_path).unwrap();

    for entry in &manifest.shards {
        let idx_path = store.join(&entry.chunks_index_path);
        let leaves = pu_shards::decode_chunks_index(
            &fs::read(&idx_path).unwrap(),
            entry.n_chunks,
            &idx_path,
        )
        .unwrap();
        let raw = fs::read(store.join(&entry.relative_path)).unwrap();
        let chunks: Vec<&[u8]> = raw.chunks(manifest.chunk_size as usize).collect();
        assert_eq!(chunks.len(), entry.n_chunks as usize);

        for (i, chunk) in chunks.iter().enumerate() {
            let i = i as u32;
            let proof = proof_for_chunk(&leaves, i).unwrap();
            verify_chunk_proof(chunk, &proof, &entry.chunk_root_bytes().unwrap()).unwrap();
            entry
                .verify_chunk(manifest.chunk_size, i, chunk, &proof)
                .unwrap();

            // Wrong index / wrong width / out-of-range index.
            for alt_total in 1..=(entry.n_chunks + 5) {
                for alt_idx in 0..alt_total {
                    if alt_idx == i && alt_total == entry.n_chunks {
                        continue;
                    }
                    let mut p = proof.clone();
                    p.chunk_index = alt_idx;
                    p.total_chunks = alt_total;
                    assert!(
                        entry
                            .verify_chunk(manifest.chunk_size, i, chunk, &p)
                            .is_err(),
                        "shard {} chunk {i} accepted forged index={alt_idx} width={alt_total}",
                        entry.shard_id
                    );
                }
            }
            // Truncated / extra sibling / swapped siblings must fail.
            if let Some((first, rest)) = proof.siblings.split_first() {
                let mut trunc = proof.clone();
                trunc.siblings = rest.to_vec();
                assert!(verify_chunk_proof(chunk, &trunc, &entry.chunk_root_bytes().unwrap()).is_err());

                let mut extra = proof.clone();
                extra.siblings.push(*first);
                assert!(verify_chunk_proof(chunk, &extra, &entry.chunk_root_bytes().unwrap()).is_err());

                if !rest.is_empty() {
                    let mut swapped = proof.clone();
                    swapped.siblings.swap(0, 1);
                    assert!(verify_chunk_proof(chunk, &swapped, &entry.chunk_root_bytes().unwrap()).is_err());
                }
            }
            // Last chunk length differs from full chunk on partial shard.
            if chunk.len() as u64 == u64::from(manifest.chunk_size) {
                assert!(entry
                    .verify_chunk(manifest.chunk_size, i, &chunk[..chunk.len() - 1], &proof)
                    .is_err());
            }
            // 1-bit flip in chunk always fails.
            let mut bad = chunk.to_vec();
            bad[0] ^= 0x80;
            assert!(verify_chunk_proof(&bad, &proof, &entry.chunk_root_bytes().unwrap()).is_err());
        }
    }
}

/// 2. Zero-length tensors + exact/offset-one chunk boundaries + chunk_size=1.
/// Exercises tight-interval zero offsets, single-leaf root == leaf, and partial final chunk.
#[test]
fn rt_zero_length_tensors_and_exact_chunk_boundaries_roundtrip() {
    let tmp = tempdir().unwrap();
    let hf = tmp.path().join("hf_zero");
    fs::create_dir_all(&hf).unwrap();
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 1,
        "hidden_size": 4,
        "vocab_size": 8,
        "num_attention_heads": 1,
        "head_dim": 4,
        "torch_dtype": "float32"
    });
    fs::write(
        hf.join("config.json"),
        serde_json::to_vec_pretty(&config).unwrap(),
    )
    .unwrap();

    let mut tensors = TensorMap::new();
    // Deliberately no shared boundary tensors: the single LayerRange shard is the entire file.
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        (TensorDtype::F32, vec![0, 4], vec![]),
    );
    tensors.insert(
        "model.layers.0.mlp.up_proj.weight".into(),
        (TensorDtype::F32, vec![4, 0], vec![]),
    );
    tensors.insert(
        "model.layers.0.input_layernorm.weight".into(),
        (TensorDtype::F32, vec![], det(9, 4)),
    );
    tensors.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        (TensorDtype::F32, vec![4, 4], det(10, 64)),
    );
    write_safetensors_from_slices(&hf.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();

    let specs: Vec<WriteTensorSpec> = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| WriteTensorSpec {
            name: name.clone(),
            dtype: *dtype,
            shape: shape.clone(),
            byte_len: bytes.len() as u64,
        })
        .collect();
    let (hdr, data_len) = build_canonical_safetensors_header(&specs, &BTreeMap::new()).unwrap();
    assert_eq!(data_len, 68);
    let exact_total = 8 + hdr.len() as u64 + data_len;

    for (label, chunk_size, expected_chunks) in [
        ("exact-single-chunk", exact_total as u32, 1u32),
        ("offset-one-two-chunks", (exact_total - 1) as u32, 2u32),
        ("byte-per-chunk", 1u32, exact_total as u32),
        ("max-allowed-chunk-size", pu_shards::MAX_CHUNK_SIZE, 1u32),
    ] {
        let store = tmp.path().join(format!("store_{label}"));
        let mut opts = SplitOptions::new(
            &hf,
            &store,
            vec![LayerRange::new(0, 1).unwrap()],
        );
        opts.chunk_size = chunk_size;
        opts.model_id = Some(format!("zero-{label}"));
        let manifest = split_model(&opts).unwrap();
        assert_eq!(manifest.shards.len(), 1, "{label}");
        let shard = &manifest.shards[0];
        assert_eq!(shard.n_chunks, expected_chunks, "{label}");
        assert_eq!(shard.total_bytes, exact_total, "{label}");

        let raw = fs::read(store.join(&shard.relative_path)).unwrap();
        let leaves: Vec<[u8; 32]> = raw
            .chunks(chunk_size as usize)
            .enumerate()
            .map(|(i, c)| hash_chunk_leaf(i as u32, c))
            .collect();
        let root = compute_merkle_root(&leaves).unwrap();
        assert_eq!(shard.chunk_root, hex::encode(root), "{label}");
        if expected_chunks == 1 {
            // Single-chunk shard root is the leaf itself (no internal-node wrapping).
            assert_eq!(shard.chunk_root, hex::encode(leaves[0]), "{label}");
        }
        assert_eq!(
            fs::read(store.join(&shard.chunks_index_path)).unwrap(),
            encode_chunks_index(&leaves),
            "{label}"
        );

        let manifest_path = store.join("manifest.json");
        verify_manifest_file(&manifest_path).unwrap();
        verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();

        let out = tmp.path().join(format!("reassembled_{label}.safetensors"));
        reassemble_model(&manifest_path, &out).unwrap();
        let restored = read_tensor_payloads(&out);
        assert_eq!(restored, tensors, "{label}: byte mismatch");
        // Reassembly header/data frame is self-consistent and has zero trailing bytes.
        assert_eq!(
            fs::read(&out).unwrap().len() as u64,
            exact_total,
            "{label}: reassembled size"
        );
    }

    // All-zero-payload layer: safetensors data section is exactly 0 bytes.
    let hf_zero_only = tmp.path().join("hf_zero_only");
    fs::create_dir_all(&hf_zero_only).unwrap();
    fs::write(
        hf_zero_only.join("config.json"),
        fs::read(hf.join("config.json")).unwrap(),
    )
    .unwrap();
    let mut only_zero = TensorMap::new();
    only_zero.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        (TensorDtype::F32, vec![0, 4], vec![]),
    );
    only_zero.insert(
        "model.layers.0.mlp.up_proj.weight".into(),
        (TensorDtype::F32, vec![4, 0], vec![]),
    );
    write_safetensors_from_slices(
        &hf_zero_only.join("model.safetensors"),
        &only_zero,
        &BTreeMap::new(),
    )
    .unwrap();
    let store = tmp.path().join("store_zero_only");
    let mut opts = SplitOptions::new(
        &hf_zero_only,
        &store,
        vec![LayerRange::new(0, 1).unwrap()],
    );
    opts.chunk_size = 1;
    let manifest = split_model(&opts).unwrap();
    assert_eq!(manifest.per_layer_bytes, vec![0]);
    let mp = store.join("manifest.json");
    verify_manifest_file(&mp).unwrap();
    verify_stage_range(&mp, LayerRange::new(0, 1).unwrap()).unwrap();
    let out = tmp.path().join("zero_only_out.safetensors");
    reassemble_model(&mp, &out).unwrap();
    assert_eq!(read_tensor_payloads(&out), only_zero);
}

/// 3. Hostile safetensors wire frames: OOM length bombs, bad UTF-8/surrogates, field fuzz,
/// tight-interval violations, sub-byte misalignment, duplicate escaped metadata keys.
#[test]
fn rt_hostile_safetensors_wire_frames_rejected_without_panic() {
    let tmp = tempdir().unwrap();

    // Length-prefix bombs must fail before allocating/reading payload.
    for (name, len_prefix, tail) in [
        ("zero_len", 0u64, &b"{}"[..]),
        ("huge_len", u64::MAX, b"{}"),
        ("max_plus_one", 100_000_001, b"{}"),
        ("past_eof", 4096, b"{}"),
    ] {
        let p = tmp.path().join(format!("prefix_{name}.safetensors"));
        let mut raw = Vec::new();
        raw.extend_from_slice(&len_prefix.to_le_bytes());
        raw.extend_from_slice(tail);
        fs::write(&p, raw).unwrap();
        let res = catch_unwind(AssertUnwindSafe(|| {
            parse_safetensors_header(&mut File::open(&p).unwrap(), &p)
        }));
        let err = res.unwrap_or_else(|_| panic!("panic on {name}")).unwrap_err();
        assert!(
            matches!(
                err,
                ShardError::InvalidSafetensorsHeader(_) | ShardError::HeaderTooLarge { .. }
            ),
            "{name}: unexpected {err}"
        );
    }

    // Invalid UTF-8 byte inside a string token.
    {
        let p = tmp.path().join("hdr_invalid_utf8.safetensors");
        write_raw_safetensors(&p, b"{\"__metadata__\":{\"\xff\":\"1\"}}", &[]);
        let err = parse_safetensors_header(&mut File::open(&p).unwrap(), &p).unwrap_err();
        assert!(matches!(err, ShardError::InvalidSafetensorsHeader(_)), "{err}");
    }
    // "{}" parses as a 0-tensor header (caller/splitter must reject empty source).
    {
        let p = tmp.path().join("hdr_empty_ok.safetensors");
        write_raw_safetensors(&p, b"{}", &[]);
        let hdr = parse_safetensors_header(&mut File::open(&p).unwrap(), &p).unwrap();
        assert!(hdr.tensors.is_empty());
    }

    let valid_entry = r#""ok":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}"#;
    let hostile: Vec<(&str, String, usize)> = vec![
        ("lone_high_surrogate",
            "{\"\\ud800\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".into(), 4),
        ("lone_low_surrogate",
            "{\"\\udc00\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".into(), 4),
        ("bad_pair",
            "{\"\\ud800\\u0041\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".into(), 4),
        ("raw_control_in_key",
            "{\"a\nb\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}".into(), 4),
        ("duplicate_dtype",
            r#"{"t":{"dtype":"F32","dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.into(), 4),
        ("duplicate_shape",
            r#"{"t":{"dtype":"F32","shape":[1],"shape":[1],"data_offsets":[0,4]}}"#.into(), 4),
        ("duplicate_offsets",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"data_offsets":[0,4]}}"#.into(), 4),
        ("missing_shape",
            r#"{"t":{"dtype":"F32","data_offsets":[0,4]}}"#.into(), 4),
        ("missing_offsets",
            r#"{"t":{"dtype":"F32","shape":[1]}}"#.into(), 4),
        ("unknown_field",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"evil":1}}"#.into(), 4),
        ("negative_dim",
            r#"{"t":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}}"#.into(), 4),
        ("fraction_dim",
            r#"{"t":{"dtype":"F32","shape":[1.0],"data_offsets":[0,4]}}"#.into(), 4),
        ("exponent_dim",
            r#"{"t":{"dtype":"F32","shape":[1e1],"data_offsets":[0,4]}}"#.into(), 4),
        ("leading_zero_dim",
            r#"{"t":{"dtype":"F32","shape":[01],"data_offsets":[0,4]}}"#.into(), 4),
        ("overflow_dim",
            r#"{"t":{"dtype":"F32","shape":[18446744073709551616],"data_offsets":[0,4]}}"#.into(), 4),
        ("overflow_offset",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[18446744073709551616,4]}}"#.into(), 4),
        ("negative_offset",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[-1,4]}}"#.into(), 4),
        ("start_gt_end",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#.into(), 4),
        ("out_of_bounds",
            r#"{"t":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#.into(), 4),
        ("gap_before_tensor",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#.into(), 8),
        ("trailing_data",
            r#"{"t":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#.into(), 8),
        ("overlap_two",
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[4,12]}}"#.into(), 12),
        ("f4_misaligned",
            r#"{"t":{"dtype":"F4","shape":[3],"data_offsets":[0,2]}}"#.into(), 2),
        ("f6_misaligned",
            r#"{"t":{"dtype":"F6_E2M3","shape":[1],"data_offsets":[0,1]}}"#.into(), 1),
        ("rank_17",
            r#"{"t":{"dtype":"F32","shape":[1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1],"data_offsets":[0,4]}}"#.into(), 4),
        ("trailing_comma",
            format!(r#"{{{valid_entry},}}"#), 4),
        ("trailing_garbage",
            format!(r#"{{{valid_entry}}} x"#), 4),
        ("metadata_not_object",
            format!(r#"{{"__metadata__":[],{valid_entry}}}"#), 4),
        ("metadata_value_not_string",
            format!(r#"{{"__metadata__":{{"k":1}},{valid_entry}}}"#), 4),
        ("metadata_duplicate_escaped_key",
            format!(r#"{{"__metadata__":{{"a":"1","\u0061":"2"}},{valid_entry}}}"#), 4),
        ("duplicate_escaped_metadata_key",
            format!(r#"{{"\u005f_metadata__":{{}},"__metadata__":{{}},{valid_entry}}}"#), 4),
        ("oversize_tensor_name",
            format!(r#"{{"{}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#, "n".repeat(4097)), 4),
    ];

    for (name, header, data_len) in hostile {
        let p = tmp.path().join(format!("hdr_{name}.safetensors"));
        write_raw_safetensors(&p, header.as_bytes(), &vec![0u8; data_len]);
        let res = catch_unwind(AssertUnwindSafe(|| {
            parse_safetensors_header(&mut File::open(&p).unwrap(), &p)
        }));
        let err = res
            .unwrap_or_else(|_| panic!("parser panicked on {name}"))
            .err()
            .unwrap_or_else(|| panic!("hostile header accepted: {name}"));
        assert!(
            !err.to_string().is_empty(),
            "empty diagnostic for {name}: {err:?}"
        );
    }

    // Valid escapes, unicode tensor names, scalar shape [], and zero-length tensor offsets.
    let p = tmp.path().join("valid_unicode_escaped.safetensors");
    let header = r#"{"__metadata__":{"m\u0075":""},"\u03c0":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"empty":{"dtype":"F32","shape":[0],"data_offsets":[4,4]}}"#;
    write_raw_safetensors(&p, header.as_bytes(), &[1, 2, 3, 4]);
    let mut f = File::open(&p).unwrap();
    let parsed = parse_safetensors_header(&mut f, &p).unwrap();
    assert_eq!(parsed.metadata.get("mu").map(String::as_str), Some(""));
    assert_eq!(parsed.tensors["π"].shape, Vec::<u64>::new());
    assert_eq!(parsed.tensors["empty"].byte_len(), 0);
}

/// 4. Path parser matrix + JSON-escaped traversal / duplicate-path alias + deep symlinks.
#[test]
fn rt_path_escape_matrix_and_escaped_manifest_paths() {
    let must_reject = [
        "", ".", "..", "a/../b", "a/./b", "./a", "a/.", "a/..", "/etc/passwd", "a/",
        "a//b", "//server/share", "sub\\evil.safetensors", "C:evil", "a:b",
        "a\0b", "a\nb", "a\tb", "a\u{007f}b", "a\u{0085}b", "a\u{009f}b",
        "CON", "con.safetensors", "NuL.x", "PRN", "AUX.tar.gz", "COM1.txt", "com9",
        "LPT1", "lpt9.x", "COM¹.txt", "LPT³", "CON .txt", "shards/CON", "a/b/NUL.bin",
        "a/b/", "trailing ./x", "trailing /x", "a/b./c", "a/b /c",
    ];
    for bad in must_reject {
        assert!(
            matches!(validate_safe_rel_path(bad), Err(ShardError::UnsafePath { .. })),
            "path must be rejected: {bad:?}"
        );
    }
    for good in [
        "manifest.json", "shards/x.safetensors", "a/b/c.chunks.idx",
        "shards/模型_π.safetensors", "a-b_c.d", "shards/.hidden.chunks.idx",
    ] {
        validate_safe_rel_path(good).unwrap_or_else(|e| panic!("valid path {good:?}: {e}"));
    }
    // Component / total / depth bounds.
    assert!(validate_safe_rel_path(&"a".repeat(255)).is_ok());
    assert!(validate_safe_rel_path(&"a".repeat(256)).is_err());
    let deep64 = format!("{}z", "a/".repeat(63));
    assert!(validate_safe_rel_path(&deep64).is_ok());
    let deep65 = format!("{}z", "a/".repeat(64));
    assert!(validate_safe_rel_path(&deep65).is_err());

    let tmp = tempdir().unwrap();
    let (store, manifest) = split_store(
        tmp.path(),
        128,
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
        ],
    );
    let manifest_path = store.join("manifest.json");

    // 4a. Traversal hidden behind `\u002f`: must decode then reject UnsafePath.
    {
        let mut m = manifest.clone();
        m.shards[0].relative_path = "../escape.safetensors".into();
        let json = serde_json::to_string(&m).unwrap();
        let escaped = json.replace(
            "\"../escape.safetensors\"",
            "\"..\\u002fescape.safetensors\"",
        );
        assert_ne!(json, escaped);
        make_writable(&manifest_path);
        fs::write(&manifest_path, escaped).unwrap();
        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(matches!(err, ShardError::UnsafePath { .. }), "{err}");
    }

    // 4b. Duplicate shard path where second uses JSON unicode escape for first char.
    {
        let p0 = manifest.shards[0].relative_path.clone();
        let p1 = manifest.shards[1].relative_path.clone();
        let mut m = manifest.clone();
        m.shards[1].relative_path = p0.clone();
        let json = serde_json::to_string(&m).unwrap();
        let quoted = serde_json::to_string(&p0).unwrap();
        let mut escaped = String::with_capacity(quoted.len() + 5);
        escaped.push_str("\"\\u00");
        escaped.push_str(&format!("{:02x}", p0.as_bytes()[0]));
        escaped.push_str(&quoted[2..]);
        // Replace the second occurrence of `quoted` only (original p1 still unique if present).
        let first = json.find(&quoted).unwrap();
        let second = json[first + quoted.len()..].find(&quoted).unwrap() + first + quoted.len();
        let mut raw = String::new();
        raw.push_str(&json[..second]);
        raw.push_str(&escaped);
        raw.push_str(&json[second + quoted.len()..]);
        assert_ne!(p0, p1);
        make_writable(&manifest_path);
        fs::write(&manifest_path, raw).unwrap();
        let err = verify_manifest_file(&manifest_path).unwrap_err();
        assert!(matches!(err, ShardError::DuplicateShardPath(_)), "{err}");
    }

    // Restore clean manifest before symlink tests.
    make_writable(&manifest_path);
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    verify_manifest_file(&manifest_path).unwrap();

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        // 4c. Nested shard path under a directory symlink -> SymlinkNotAllowed.
        let mut m = manifest.clone();
        let old_rel = m.shards[0].relative_path.clone();
        let sub_rel = "shards/nested/deep.safetensors".to_string();
        let nested = store.join("shards/nested");
        fs::create_dir_all(&nested).unwrap();
        fs::copy(store.join(&old_rel), store.join(&sub_rel)).unwrap();
        let relocated = tmp.path().join("relocated_shards");
        fs::rename(&nested, &relocated).unwrap();
        symlink(&relocated, &nested).unwrap();
        m.shards[0].relative_path = sub_rel;
        let nested_manifest = store.join("nested_manifest.json");
        fs::write(&nested_manifest, serde_json::to_vec_pretty(&m).unwrap()).unwrap();
        let err = verify_manifest_file(&nested_manifest).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)), "{err}");
        // Reassembly also rejects the same store.
        let out_bad = tmp.path().join("should_not_exist.safetensors");
        assert!(reassemble_model(&nested_manifest, &out_bad).is_err());
        assert!(!out_bad.exists());

        // 4d. Dangling symlink as reassembly output target must be rejected and left untouched.
        let dangling = tmp.path().join("dangling_out.safetensors");
        symlink(tmp.path().join("missing_target"), &dangling).unwrap();
        let err = reassemble_model(&manifest_path, &dangling).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)), "{err}");
        assert!(fs::symlink_metadata(&dangling).unwrap().file_type().is_symlink());
        assert!(!tmp.path().join("missing_target").exists());

        // 4e. Symlinked output parent directory must be rejected.
        let real_parent = tmp.path().join("real_parent");
        fs::create_dir_all(&real_parent).unwrap();
        let link_parent = tmp.path().join("link_parent");
        symlink(&real_parent, &link_parent).unwrap();
        let out_via_link = link_parent.join("reassembled.safetensors");
        let err = reassemble_model(&manifest_path, &out_via_link).unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)), "{err}");
        assert!(!real_parent.join("reassembled.safetensors").exists());
    }
}

/// 5. Manifest schema poisoning: per-layer accounting/stat swap, cut bounds, duplicate paths,
/// wrong shard kind, bad hex, chunk sizes, token list mismatches.
#[test]
fn rt_manifest_schema_poison_matrix_rejected() {
    let tmp = tempdir().unwrap();
    let (store, base) = split_store(
        tmp.path(),
        128,
        vec![
            LayerRange::new(0, 2).unwrap(),
            LayerRange::new(2, 4).unwrap(),
        ],
    );
    let good_path = store.join("manifest.json");
    let write_m = |name: &str, m: &ModelManifest| -> std::path::PathBuf {
        let p = store.join(name);
        fs::write(&p, serde_json::to_vec_pretty(m).unwrap()).unwrap();
        p
    };

    let mut cases: Vec<(String, ModelManifest)> = Vec::new();
    macro_rules! push_case {
        ($name:expr, $body:expr) => {{
            let mut m = base.clone();
            $body(&mut m);
            cases.push(($name.to_string(), m));
        }};
    }

    push_case!("empty_shard_id", |m: &mut ModelManifest| {
        m.shards[0].shard_id = "   ".into();
    });
    push_case!("duplicate_shard_id", |m: &mut ModelManifest| {
        m.shards[1].shard_id = m.shards[0].shard_id.clone();
    });
    push_case!("duplicate_relative_path", |m: &mut ModelManifest| {
        m.shards[1].relative_path = m.shards[0].relative_path.clone();
    });
    push_case!("relative_path_equals_index_path", |m: &mut ModelManifest| {
        m.shards[0].relative_path = m.shards[0].chunks_index_path.clone();
    });
    push_case!("chunk_root_63_hex", |m: &mut ModelManifest| {
        m.shards[0].chunk_root = "a".repeat(63);
    });
    push_case!("chunk_root_non_hex", |m: &mut ModelManifest| {
        m.shards[0].chunk_root = "z".repeat(64);
    });
    push_case!("chunk_size_zero", |m: &mut ModelManifest| {
        m.chunk_size = 0;
    });
    push_case!("chunk_size_over_max", |m: &mut ModelManifest| {
        m.chunk_size = 64 * 1024 * 1024 + 1;
    });
    push_case!("wrong_n_chunks", |m: &mut ModelManifest| {
        m.shards[0].n_chunks = m.shards[0].n_chunks.saturating_add(1);
    });
    push_case!("total_bytes_zero", |m: &mut ModelManifest| {
        m.shards[0].total_bytes = 0;
    });
    push_case!("total_bytes_too_small_for_payload", |m: &mut ModelManifest| {
        m.shards[0].total_bytes = 16;
        m.shards[0].n_chunks = 1;
    });
    push_case!("per_layer_bytes_shifted", |m: &mut ModelManifest| {
        m.per_layer_bytes[0] += 4;
        m.per_layer_bytes[1] -= 4;
    });
    push_case!("per_layer_stats_shifted_dense_attn", |m: &mut ModelManifest| {
        m.per_layer_stats[0].attention_bytes += 4;
        m.per_layer_stats[0].dense_bytes -= 4;
    });
    push_case!("legal_cut_drops_used_boundary", |m: &mut ModelManifest| {
        m.legal_cut_indices.retain(|&c| c != 2);
    });
    push_case!("storage_total_mismatch", |m: &mut ModelManifest| {
        m.storage_total_bytes = Some(m.storage_total_bytes.unwrap() + 1);
    });
    push_case!("active_vram_mismatch", |m: &mut ModelManifest| {
        m.active_vram_weight_bytes = Some(m.active_vram_weight_bytes.unwrap().saturating_sub(1));
    });
    push_case!("shared_embed_summary_altered", |m: &mut ModelManifest| {
        m.shared_tensors.embed[0].byte_len += 4;
    });
    push_case!("expected_byte_len_mismatch", |m: &mut ModelManifest| {
        m.shards[0].expected_tensors[0].byte_len += 4;
    });
    push_case!("expected_unsorted", |m: &mut ModelManifest| {
        let s = m
            .shards
            .iter_mut()
            .find(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        assert!(s.expected_tensors.len() >= 2);
        s.expected_tensors.reverse();
    });
    push_case!("tensor_in_wrong_shard_kind", |m: &mut ModelManifest| {
        // Move an embed tensor descriptor into a LayerRange shard's expected list.
        let embed = m.shared_tensors.embed[0].clone();
        m.shards[2].expected_tensors.insert(0, embed);
    });
    push_case!("duplicate_tensor_across_shards", |m: &mut ModelManifest| {
        let dup = m.shards[0].expected_tensors[0].clone();
        let shard = m
            .shards
            .iter_mut()
            .find(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        shard.expected_tensors.push(dup);
        shard.expected_tensors.sort_by(|a, b| a.name.cmp(&b.name));
    });
    push_case!("layer_range_null_on_layer_shard", |m: &mut ModelManifest| {
        m.shards
            .iter_mut()
            .find(|s| s.kind == ShardKind::LayerRange)
            .unwrap()
            .layer_range = None;
    });
    push_case!("layer_range_out_of_bounds", |m: &mut ModelManifest| {
        let s = m
            .shards
            .iter_mut()
            .find(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        s.layer_range = Some(LayerRange { start: 0, end: 5 });
    });
    push_case!("gap_in_published_layer_ranges", |m: &mut ModelManifest| {
        // Remove one LayerRange shard from the manifest (leaves gap / missing tensors).
        let pos = m
            .shards
            .iter()
            .position(|s| s.kind == ShardKind::LayerRange)
            .unwrap();
        m.shards.remove(pos);
    });
    push_case!("non_mla_with_mla_operand", |m: &mut ModelManifest| {
        m.has_mla = false;
        m.kv_lora_rank = Some(16);
    });

    for (name, m) in cases {
        let p = write_m(&format!("poison_{name}.json"), &m);
        let res = catch_unwind(AssertUnwindSafe(|| verify_manifest_file(&p)));
        let err = res
            .unwrap_or_else(|_| panic!("verify panicked on manifest poison {name}"))
            .expect_err(&format!("manifest poison accepted: {name}"));
        assert!(!matches!(err, ShardError::Io { .. }), "{name}: unexpected IO error before validation: {err}");
        // Stage verification must reject the same poisoned manifest too.
        assert!(
            verify_stage_range(&p, LayerRange::new(0, 2).unwrap()).is_err(),
            "stage verify accepted poison {name}"
        );
    }

    // Clean manifest still verifies (control).
    verify_manifest_file(&good_path).unwrap();

    // Unknown kind through JSON deserialization.
    #[derive(serde::Serialize)]
    struct JsonManifest(ModelManifest);
    let _ = JsonManifest(base);
    // Raw string field swap keeps JSON valid while breaking enum decoding.
    let json = fs::read_to_string(&good_path).unwrap();
    let tampered = json.replacen("\"kind\": \"Embed\"", "\"kind\": \"Embedd\"", 1);
    if tampered != json {
        let p = tmp.path().join("poison_unknown_kind.json");
        fs::write(&p, tampered).unwrap();
        assert!(verify_manifest_file(&p).is_err());
    }
}

/// 6. Source/index path attacks, missing/extra mappings, index directory, CLI chunk/range refusal.
#[test]
fn rt_split_index_path_matrix_and_cli_refusals() {
    let tmp = tempdir().unwrap();
    let valid_hf = tmp.path().join("valid_hf");
    fs::create_dir_all(&valid_hf).unwrap();
    let tensors = make_llama_fixture(&valid_hf, 2);
    let weight_map: BTreeMap<String, String> = tensors
        .keys()
        .map(|k| (k.clone(), "part1.safetensors".to_string()))
        .collect();
    let make_index = |target: &str| -> String {
        let map: BTreeMap<String, String> = tensors
            .keys()
            .map(|k| (k.clone(), target.to_string()))
            .collect();
        serde_json::json!({"weight_map": map}).to_string()
    };

    // Base: a valid index that references a copied part1 file works as control.
    let base_hf = tmp.path().join("base_hf");
    fs::create_dir_all(&base_hf).unwrap();
    make_llama_fixture(&base_hf, 2);
    fs::copy(base_hf.join("model.safetensors"), base_hf.join("part1.safetensors")).unwrap();
    install_index(
        &base_hf.join("model.safetensors.index.json"),
        &serde_json::json!({"weight_map": weight_map}).to_string(),
    );
    let base_out = tmp.path().join("base_out");
    let mut opts = SplitOptions::new(&base_hf, &base_out, vec![LayerRange::new(0, 2).unwrap()]);
    opts.chunk_size = 128;
    split_model(&opts).unwrap();
    verify_manifest_file(&base_out.join("manifest.json")).unwrap();

    // Bad path syntax variants must fail before creating the output directory.
    let bad_targets = [
        "../outside.safetensors",
        "/etc/evil.safetensors",
        "sub\\evil.safetensors",
        "CON.safetensors",
        "shards/../../evil.safetensors",
    ];
    for (i, target) in bad_targets.iter().enumerate() {
        let hf = tmp.path().join(format!("bad_idx_hf_{i}"));
        let out = tmp.path().join(format!("bad_idx_out_{i}"));
        fs::create_dir_all(&hf).unwrap();
        make_llama_fixture(&hf, 2);
        install_index(&hf.join("model.safetensors.index.json"), &make_index(target));
        let err = split_model(&SplitOptions::new(&hf, &out, vec![LayerRange::new(0, 2).unwrap()]))
            .unwrap_err();
        assert!(matches!(err, ShardError::UnsafePath { .. }), "{target}: {err}");
        assert!(!out.exists(), "{target}: output dir leaked");
    }

    // Non-.safetensors extension, missing referenced file, symlinked referenced shard.
    for (i, target) in ["evil.bin", "plain", "missing.safetensors"].iter().enumerate() {
        let hf = tmp.path().join(format!("idx_target_hf_{i}"));
        let out = tmp.path().join(format!("idx_target_out_{i}"));
        fs::create_dir_all(&hf).unwrap();
        make_llama_fixture(&hf, 2);
        install_index(&hf.join("model.safetensors.index.json"), &make_index(target));
        let err = split_model(&SplitOptions::new(&hf, &out, vec![LayerRange::new(0, 2).unwrap()]))
            .unwrap_err();
        if target.ends_with(".safetensors") && *target == "missing.safetensors" {
            assert!(matches!(err, ShardError::Io { .. }), "{target}: {err}");
        } else {
            assert!(matches!(err, ShardError::InvalidConfig(_)), "{target}: {err}");
        }
        assert!(!out.exists(), "{target}: output dir leaked");
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let hf = tmp.path().join("idx_symlink_hf");
        let out = tmp.path().join("idx_symlink_out");
        fs::create_dir_all(&hf).unwrap();
        make_llama_fixture(&hf, 2);
        let real = tmp.path().join("real_part.safetensors");
        fs::rename(hf.join("model.safetensors"), &real).unwrap();
        symlink(&real, hf.join("part1.safetensors")).unwrap();
        install_index(
            &hf.join("model.safetensors.index.json"),
            &make_index("part1.safetensors"),
        );
        let err = split_model(&SplitOptions::new(&hf, &out, vec![LayerRange::new(0, 2).unwrap()]))
            .unwrap_err();
        assert!(matches!(err, ShardError::SymlinkNotAllowed(_)), "{err}");
        assert!(!out.exists());

        // Index path itself is a directory -> NotARegularFile.
        let hf2 = tmp.path().join("idx_dir_hf");
        fs::create_dir_all(&hf2).unwrap();
        make_llama_fixture(&hf2, 2);
        fs::create_dir(hf2.join("model.safetensors.index.json")).unwrap();
        let out2 = tmp.path().join("idx_dir_out");
        let err = split_model(&SplitOptions::new(&hf2, &out2, vec![LayerRange::new(0, 2).unwrap()]))
            .unwrap_err();
        assert!(matches!(err, ShardError::NotARegularFile(_)), "{err}");
        assert!(!out2.exists());
    }

    // Index maps a tensor to the wrong file (file exists but lacks that tensor).
    {
        let hf = tmp.path().join("idx_wrong_map_hf");
        let out = tmp.path().join("idx_wrong_map_out");
        fs::create_dir_all(&hf).unwrap();
        let tensors = make_llama_fixture(&hf, 2);
        let part2 = TensorMap::new();
        write_safetensors_from_slices(&hf.join("part2.safetensors"), &part2, &BTreeMap::new())
            .unwrap_or_else(|_| {
                // Empty safetensors may be rejected by writer; use a harmless extra local tensor.
                let mut extra = TensorMap::new();
                extra.insert(
                    "model.layers.0.self_attn.q_proj.weight".into(),
                    (TensorDtype::F32, vec![8, 8], det(77, 256)),
                );
                write_safetensors_from_slices(&hf.join("part2.safetensors"), &extra, &BTreeMap::new())
                    .unwrap();
            });
        let mut map = BTreeMap::new();
        for (idx, name) in tensors.keys().enumerate() {
            map.insert(
                name.clone(),
                if idx == 0 { "part2.safetensors" } else { "part2.safetensors" }.to_string(),
            );
        }
        // part2 contains only one duplicated tensor while weight_map claims all -> mismatch.
        install_index(
            &hf.join("model.safetensors.index.json"),
            &serde_json::json!({"weight_map": map}).to_string(),
        );
        assert!(split_model(&SplitOptions::new(&hf, &out, vec![LayerRange::new(0, 2).unwrap()])).is_err());
        assert!(!out.exists());
    }

    // API rejects chunk_size 0 / > 64 MiB before creating the output directory.
    for bad_chunk in [0u32, pu_shards::MAX_CHUNK_SIZE + 1, u32::MAX] {
        let out = tmp.path().join(format!("api_bad_chunk_{bad_chunk}"));
        let mut opts = SplitOptions::new(&base_hf, &out, vec![LayerRange::new(0, 1).unwrap()]);
        opts.chunk_size = bad_chunk;
        let err = split_model(&opts).unwrap_err();
        assert!(matches!(err, ShardError::InvalidChunkSize { .. }), "{bad_chunk}: {err}");
        assert!(!out.exists(), "bad chunk {bad_chunk} created output dir");
    }

    // CLI refuses invalid chunk sizes / ranges and never creates output or prints untrusted text.
    let cli = env!("CARGO_BIN_EXE_pu-shards");
    for (i, args) in [
        vec!["--chunk-size", "0", "--ranges", "0-2"],
        vec!["--chunk-size", "67108865", "--ranges", "0-2"],
        vec!["--ranges", "0-2,3-4"],
        vec!["--ranges", "0-2,2-2"],
        vec!["--ranges", "2-0"],
        vec!["--ranges", "0-2,2-4,4-5"],
        vec!["--ranges", "0-2,0-2"],
        vec!["--ranges", ""],
        vec!["--ranges", "0-2-3"],
        vec!["--ranges", "+0-2"],
    ]
    .iter()
    .enumerate()
    {
        let out = tmp.path().join(format!("cli_reject_{i}"));
        let mut cmd = Command::new(cli);
        cmd.arg("split")
            .arg("--input")
            .arg(&base_hf)
            .arg("--output")
            .arg(&out);
        cmd.args(args);
        let res = cmd.output().unwrap();
        assert_eq!(res.status.code(), Some(1), "args {args:?}");
        assert!(res.stdout.is_empty(), "args {args:?}");
        assert!(
            String::from_utf8_lossy(&res.stderr).starts_with("pu-shards error:"),
            "args {args:?}: {}",
            String::from_utf8_lossy(&res.stderr)
        );
        assert!(!out.exists(), "args {args:?} created output");
    }

    // CLI verify --stage-range invalid values refuse cleanly.
    for bad_stage in ["0-99", "2-2", "5-1", "abc", "0-2-3", ""] {
        let res = Command::new(cli)
            .args([
                "verify",
                "--manifest",
                base_out.join("manifest.json").to_str().unwrap(),
                "--stage-range",
                bad_stage,
            ])
            .output()
            .unwrap();
        assert_eq!(res.status.code(), Some(1), "stage {bad_stage:?}");
        assert!(res.stdout.is_empty());
    }
    // Valid stage verifies.
    let ok = Command::new(cli)
        .args([
            "verify",
            "--manifest",
            base_out.join("manifest.json").to_str().unwrap(),
            "--stage-range",
            "0-2",
        ])
        .output()
        .unwrap();
    assert!(ok.status.success(), "{}", String::from_utf8_lossy(&ok.stderr));
}

/// 7. Binary codec single-byte exhaustive mutations: never panic, and any accepted 176/160-byte
/// record is canonical (`pack(unpack(mutated)) == mutated`). Also validates field offsets.
#[test]
fn rt_binary_manifest_single_byte_fuzz_and_canonical_roundtrip() {
    assert_eq!(MODEL_MANIFEST_V1_BYTES, 176);
    assert_eq!(SHARD_MANIFEST_V1_BYTES, 160);

    let model = ModelManifestV1 {
        version: MANIFEST_BINARY_VERSION_V1,
        arch_id: 4,
        dtype_id: 2,
        flags: MODEL_FLAG_IS_MOE | MODEL_FLAG_HAS_MLA,
        num_layers: 61,
        hidden_size: 7168,
        vocab_size: 129_280,
        num_kv_heads: 128,
        head_dim: 128,
        num_routed_experts: 256,
        num_experts_per_tok: 8,
        first_k_dense_replace: 3,
        chunk_size: DEFAULT_CHUNK_SIZE,
        shard_count: 16,
        kv_bytes_per_token_per_layer: 1152,
        total_model_bytes: 671_000_000_000,
        model_id_hash: [0x11; 32],
        config_digest: [0x22; 32],
        shards_root: [0x33; 32],
    };
    let mp = model.pack().unwrap();
    // Independent field-offset assertions (little-endian).
    assert_eq!(&mp[0..4], b"PUM1");
    assert_eq!(u16::from_le_bytes(mp[4..6].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(mp[6..8].try_into().unwrap()), 4);
    assert_eq!(u16::from_le_bytes(mp[8..10].try_into().unwrap()), 2);
    assert_eq!(u16::from_le_bytes(mp[10..12].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(mp[12..16].try_into().unwrap()), 61);
    assert_eq!(u32::from_le_bytes(mp[16..20].try_into().unwrap()), 7168);
    assert_eq!(u32::from_le_bytes(mp[20..24].try_into().unwrap()), 129_280);
    assert_eq!(u32::from_le_bytes(mp[24..28].try_into().unwrap()), 128);
    assert_eq!(u32::from_le_bytes(mp[28..32].try_into().unwrap()), 128);
    assert_eq!(u32::from_le_bytes(mp[32..36].try_into().unwrap()), 256);
    assert_eq!(u32::from_le_bytes(mp[36..40].try_into().unwrap()), 8);
    assert_eq!(u32::from_le_bytes(mp[40..44].try_into().unwrap()), 3);
    assert_eq!(u32::from_le_bytes(mp[44..48].try_into().unwrap()), DEFAULT_CHUNK_SIZE);
    assert_eq!(u32::from_le_bytes(mp[48..52].try_into().unwrap()), 16);
    assert_eq!(u32::from_le_bytes(mp[52..56].try_into().unwrap()), 1152);
    assert_eq!(u64::from_le_bytes(mp[56..64].try_into().unwrap()), 671_000_000_000);
    assert_eq!(&mp[64..96], &[0x11; 32]);
    assert_eq!(&mp[96..128], &[0x22; 32]);
    assert_eq!(&mp[128..160], &[0x33; 32]);
    assert_eq!(&mp[160..176], &[0; 16]);

    for offset in 0..MODEL_MANIFEST_V1_BYTES {
        let orig = mp[offset];
        for v in 0u16..=255 {
            let v = v as u8;
            if v == orig {
                continue;
            }
            let mut raw = mp;
            raw[offset] = v;
            let res = catch_unwind(AssertUnwindSafe(|| ModelManifestV1::unpack(&raw)));
            let unpacked = res.unwrap_or_else(|_| panic!("ModelManifestV1::unpack panicked at {offset}={v}"));
            if let Ok(m) = unpacked {
                let repacked = m.pack().unwrap_or_else(|e| {
                    panic!("accepted model bytes failed repack at {offset}={v}: {e}")
                });
                assert_eq!(
                    repacked, raw,
                    "non-canonical accepted ModelManifestV1 at offset {offset} value {v}"
                );
            }
        }
    }
    // Reserved trailing bytes must be zero; unknown flags rejected; unknown kind rejected.
    for reserved_off in 160..176 {
        let mut raw = mp;
        raw[reserved_off] = 1;
        assert!(ModelManifestV1::unpack(&raw).is_err());
    }

    let shard = ShardManifestV1 {
        version: MANIFEST_BINARY_VERSION_V1,
        kind: ShardKind::RoutedExpert,
        layer_start: 1,
        layer_end: 2,
        expert_id: 7,
        flags: 0,
        chunk_size: DEFAULT_CHUNK_SIZE,
        n_chunks: 5,
        total_bytes: 4 * u64::from(DEFAULT_CHUNK_SIZE) + 42,
        model_id_hash: [0xA1; 32],
        shard_id_hash: [0xB2; 32],
        chunk_root: [0xC3; 32],
        tensor_list_digest: [0xD4; 32],
    };
    let sp = shard.pack().unwrap();
    assert_eq!(&sp[0..4], b"PUS1");
    assert_eq!(u16::from_le_bytes(sp[6..8].try_into().unwrap()), ShardKind::RoutedExpert.to_u16());
    assert_eq!(u16::from_le_bytes(sp[8..10].try_into().unwrap()), 1);
    assert_eq!(u16::from_le_bytes(sp[10..12].try_into().unwrap()), 2);
    assert_eq!(u16::from_le_bytes(sp[12..14].try_into().unwrap()), 7);
    assert_eq!(u16::from_le_bytes(sp[14..16].try_into().unwrap()), 0);
    assert_eq!(u32::from_le_bytes(sp[16..20].try_into().unwrap()), DEFAULT_CHUNK_SIZE);
    assert_eq!(u32::from_le_bytes(sp[20..24].try_into().unwrap()), 5);
    assert_eq!(
        u64::from_le_bytes(sp[24..32].try_into().unwrap()),
        4 * u64::from(DEFAULT_CHUNK_SIZE) + 42
    );

    for offset in 0..SHARD_MANIFEST_V1_BYTES {
        let orig = sp[offset];
        for v in 0u16..=255 {
            let v = v as u8;
            if v == orig {
                continue;
            }
            let mut raw = sp;
            raw[offset] = v;
            let res = catch_unwind(AssertUnwindSafe(|| ShardManifestV1::unpack(&raw)));
            let unpacked = res.unwrap_or_else(|_| panic!("ShardManifestV1::unpack panicked at {offset}={v}"));
            if let Ok(s) = unpacked {
                let repacked = s
                    .pack()
                    .unwrap_or_else(|e| panic!("accepted shard bytes failed repack at {offset}={v}: {e}"));
                assert_eq!(
                    repacked, raw,
                    "non-canonical accepted ShardManifestV1 at offset {offset} value {v}"
                );
            }
        }
    }
    // Shared boundary kind must require NONE layer bounds/expert id; non-routed layer kind must reject expert_id.
    let mut shared = sp;
    shared[6..8].copy_from_slice(&ShardKind::Embed.to_u16().to_le_bytes());
    shared[8..10].copy_from_slice(&NONE_U16.to_le_bytes());
    shared[10..12].copy_from_slice(&NONE_U16.to_le_bytes());
    shared[12..14].copy_from_slice(&NONE_U16.to_le_bytes());
    ShardManifestV1::unpack(&shared).unwrap();
    let mut bad_exp = sp;
    bad_exp[6..8].copy_from_slice(&ShardKind::Attn.to_u16().to_le_bytes());
    bad_exp[12..14].copy_from_slice(&7u16.to_le_bytes());
    assert!(ShardManifestV1::unpack(&bad_exp).is_err());
}

/// 8. Poisoned MoE / supplemental layout: split a layer shard into Attn + DenseMlp supplementals,
/// verify stage overlap covers them, detect byte flips and ledger swaps, plus out-of-range expert IDs.
#[test]
fn rt_moe_poisoned_ledgers_and_stage_supplemental_attack() {
    let tmp = tempdir().unwrap();
    let hf = tmp.path().join("moe_hf");
    let store = tmp.path().join("moe_store");
    fs::create_dir_all(&hf).unwrap();
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "vocab_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "num_routed_experts": 4,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "torch_dtype": "float32"
    });
    fs::write(hf.join("config.json"), serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let mut tensors = TensorMap::new();
    tensors.insert(
        "model.embed_tokens.weight".into(),
        (TensorDtype::F32, vec![16, 8], det(1, 512)),
    );
    tensors.insert(
        "model.layers.0.self_attn.q_proj.weight".into(),
        (TensorDtype::F32, vec![8, 8], det(2, 256)),
    );
    tensors.insert(
        "model.layers.0.mlp.gate_proj.weight".into(),
        (TensorDtype::F32, vec![8, 8], det(3, 256)),
    );
    tensors.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        (TensorDtype::F32, vec![8, 8], det(4, 256)),
    );
    for l in [1u32] {
        tensors.insert(
            format!("model.layers.{l}.self_attn.q_proj.weight"),
            (TensorDtype::F32, vec![8, 8], det(10, 256)),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.down_proj.weight"),
            (TensorDtype::F32, vec![8, 8], det(11, 256)),
        );
        tensors.insert(
            format!("model.layers.{l}.mlp.gate.weight"),
            (TensorDtype::F32, vec![4, 8], det(12, 128)),
        );
        for e in 0..2u32 {
            tensors.insert(
                format!("model.layers.{l}.mlp.experts.{e}.up_proj.weight"),
                (TensorDtype::F32, vec![8, 8], det(100 + u64::from(e), 256)),
            );
        }
        tensors.insert(
            format!("model.layers.{l}.mlp.shared_experts.up_proj.weight"),
            (TensorDtype::F32, vec![8, 8], det(13, 256)),
        );
    }
    write_safetensors_from_slices(&hf.join("model.safetensors"), &tensors, &BTreeMap::new()).unwrap();

    let mut opts = SplitOptions::new(
        &hf,
        &store,
        vec![
            LayerRange::new(0, 1).unwrap(),
            LayerRange::new(1, 2).unwrap(),
        ],
    );
    opts.chunk_size = 64;
    let mut manifest = split_model(&opts).unwrap();
    let manifest_path = store.join("manifest.json");
    verify_manifest_file(&manifest_path).unwrap();
    verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
    verify_stage_range(&manifest_path, LayerRange::new(1, 2).unwrap()).unwrap();

    // Poison ledger: swap per_layer_stats routed/shared while preserving total (same layer 1).
    let mut poison = manifest.clone();
    let stat = &mut poison.per_layer_stats[1];
    let routed = stat.moe_routed_bytes;
    let shared = stat.moe_shared_bytes;
    stat.moe_routed_bytes = shared;
    stat.moe_shared_bytes = routed;
    let p = tmp.path().join("poison_moe_stats.json");
    fs::write(&p, serde_json::to_vec_pretty(&poison).unwrap()).unwrap();
    assert!(verify_manifest_file(&p).is_err());
    assert!(verify_stage_range(&p, LayerRange::new(1, 2).unwrap()).is_err());

    // Poison bytes between layers while keeping overall totals equal: move 4 bytes from layer1 to layer2.
    let mut poison2 = manifest.clone();
    poison2.per_layer_bytes[0] += 4;
    poison2.per_layer_bytes[1] -= 4;
    fs::write(&p, serde_json::to_vec_pretty(&poison2).unwrap()).unwrap();
    assert!(verify_manifest_file(&p).is_err());

    // Out-of-range routed expert id >= declared pool must be rejected at split time.
    let bad_hf = tmp.path().join("moe_bad_expert_hf");
    fs::create_dir_all(&bad_hf).unwrap();
    fs::write(bad_hf.join("config.json"), serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let mut bad = tensors.clone();
    bad.insert(
        "model.layers.1.mlp.experts.4.up_proj.weight".into(),
        (TensorDtype::F32, vec![8, 8], det(999, 256)),
    );
    write_safetensors_from_slices(&bad_hf.join("model.safetensors"), &bad, &BTreeMap::new())
        .unwrap();
    let err = split_model(&SplitOptions::new(
        &bad_hf,
        tmp.path().join("moe_bad_expert_store"),
        vec![
            LayerRange::new(0, 1).unwrap(),
            LayerRange::new(1, 2).unwrap(),
        ],
    ))
    .unwrap_err();
    assert!(matches!(err, ShardError::InvalidConfig(_)), "{err}");

    // Repackage layer shards into Attn [0,2) + DenseMlp [0,2) supplementals and verify stage coverage.
    let write_hashed = |rel: &str, idx_rel: &str, map: &TensorMap| {
        let dst = store.join(rel);
        let _ = fs::remove_file(&dst);
        write_safetensors_from_slices(&dst, map, &BTreeMap::new()).unwrap();
        let raw = fs::read(&dst).unwrap();
        let leaves: Vec<[u8; 32]> = raw
            .chunks(manifest.chunk_size as usize)
            .enumerate()
            .map(|(i, c)| hash_chunk_leaf(i as u32, c))
            .collect();
        let root = compute_merkle_root(&leaves).unwrap();
        let idx_p = store.join(idx_rel);
        make_writable(&idx_p);
        fs::write(&idx_p, encode_chunks_index(&leaves)).unwrap();
        let exp: Vec<ExpectedTensor> = map
            .iter()
            .map(|(name, (dtype, shape, bytes))| ExpectedTensor {
                name: name.clone(),
                dtype: *dtype,
                shape: shape.clone(),
                byte_len: bytes.len() as u64,
            })
            .collect();
        (raw.len() as u64, leaves.len() as u32, hex::encode(root), exp)
    };

    let mut attn = TensorMap::new();
    let mut dense = TensorMap::new();
    let mut remainder = TensorMap::new();
    for (name, val) in &tensors {
        let layer = name
            .split('.')
            .nth(2)
            .and_then(|s| s.parse::<u32>().ok());
        if layer.is_some() {
            if name.contains(".self_attn.") {
                attn.insert(name.clone(), val.clone());
            } else if name.ends_with(".mlp.gate_proj.weight") || name.contains(".experts.") || name.contains(".shared_experts.") {
                dense.insert(name.clone(), val.clone());
            } else {
                remainder.insert(name.clone(), val.clone());
            }
        }
    }
    // For simplicity: keep one dense down_proj per layer in LayerRange shards, move attn to Attn
    // and all remaining non-attn layer tensors to DenseMlp, except experts/shared into RoutedExpert too.
    let mut routed = TensorMap::new();
    let mut shared_experts = TensorMap::new();
    let mut dense_final = TensorMap::new();
    for (name, val) in dense {
        if name.contains(".shared_experts.") {
            shared_experts.insert(name, val);
        } else if name.contains(".experts.") {
            routed.insert(name, val);
        } else {
            dense_final.insert(name, val);
        }
    }
    let dense_final = if dense_final.is_empty() { remainder.clone() } else { dense_final };

    let mut new_shards = Vec::new();
    let mut replace_layer = |sid: &str, map: &TensorMap| {
        let pos = manifest.shards.iter().position(|s| s.shard_id == sid).unwrap();
        let rel = format!("shards/{sid}.safetensors");
        let idx_rel = format!("shards/{sid}.chunks.idx");
        let (tb, nc, root, exp) = write_hashed(&rel, &idx_rel, map);
        manifest.shards[pos].total_bytes = tb;
        manifest.shards[pos].n_chunks = nc;
        manifest.shards[pos].chunk_root = root;
        manifest.shards[pos].expected_tensors = exp;
    };
    let mut l0_rem = TensorMap::new();
    let mut l1_rem = TensorMap::new();
    for (name, val) in &remainder {
        if name.contains(".layers.0.") {
            l0_rem.insert(name.clone(), val.clone());
        } else {
            l1_rem.insert(name.clone(), val.clone());
        }
    }
    replace_layer("layers_0000_0001", &l0_rem);
    replace_layer("layers_0001_0002", &l1_rem);

    let add_shard = |sid: &str, kind: ShardKind, range: LayerRange, map: &TensorMap, shards: &mut Vec<pu_shards::ShardEntry>| {
        let rel = format!("shards/{sid}.safetensors");
        let idx_rel = format!("shards/{sid}.chunks.idx");
        let (tb, nc, root, exp) = write_hashed(&rel, &idx_rel, map);
        shards.push(pu_shards::ShardEntry {
            shard_id: sid.into(),
            kind,
            layer_range: Some(range),
            relative_path: rel,
            chunks_index_path: idx_rel,
            total_bytes: tb,
            n_chunks: nc,
            chunk_root: root,
            expected_tensors: exp,
        });
    };
    add_shard("attn_0000_0002", ShardKind::Attn, LayerRange::new(0, 2).unwrap(), &attn, &mut manifest.shards);
    add_shard("dense_0000_0002", ShardKind::DenseMlp, LayerRange::new(0, 2).unwrap(), &dense_final, &mut manifest.shards);
    add_shard("routed_0001_0002", ShardKind::RoutedExpert, LayerRange::new(1, 2).unwrap(), &routed, &mut manifest.shards);
    add_shard("shared_0001_0002", ShardKind::SharedExpert, LayerRange::new(1, 2).unwrap(), &shared_experts, &mut manifest.shards);
    new_shards.extend(manifest.shards.clone());
    manifest.shards = new_shards;

    make_writable(&manifest_path);
    fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    manifest.validate().unwrap();
    verify_manifest_file(&manifest_path).unwrap();
    let st0 = verify_stage_range(&manifest_path, LayerRange::new(0, 1).unwrap()).unwrap();
    let st1 = verify_stage_range(&manifest_path, LayerRange::new(1, 2).unwrap()).unwrap();
    assert!(st0.verified_shards >= 3, "stage0 shards {}", st0.verified_shards);
    assert!(st1.verified_shards >= 5, "stage1 shards {}", st1.verified_shards);

    // Flip a byte in the Attn supplemental -> BOTH stages reject; reassemble rejects and prints nothing.
    let attn_path = store.join("shards/attn_0000_0002.safetensors");
    let raw = fs::read(&attn_path).unwrap();
    make_writable(&attn_path);
    let mut bad = raw.clone();
    let last = bad.len() - 1;
    bad[last] ^= 1;
    fs::write(&attn_path, &bad).unwrap();
    for stage in [LayerRange::new(0, 1).unwrap(), LayerRange::new(1, 2).unwrap()] {
        let err = verify_stage_range(&manifest_path, stage).unwrap_err();
        assert!(matches!(err, ShardError::ChunkHashMismatch { .. }), "{err}");
    }
    let out = tmp.path().join("moe_bad_out.safetensors");
    assert!(reassemble_model(&manifest_path, &out).is_err());
    assert!(!out.exists());

    // Restore Attn; reassemble must match source tensor bytes exactly.
    fs::write(&attn_path, &raw).unwrap();
    reassemble_model(&manifest_path, &out).unwrap();
    let restored = read_tensor_payloads(&out);
    assert_eq!(restored, tensors);
}

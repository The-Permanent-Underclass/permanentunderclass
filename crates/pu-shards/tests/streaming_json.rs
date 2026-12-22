use std::fs;
use std::path::Path;
use std::process::Command;

use pu_shards::{
    load_manifest_file, reassemble_model, split_model, verify_manifest_file, verify_stage_range,
    HfModelConfig, LayerRange, ShardError, SplitOptions,
};
use safetensors::tensor::{serialize, Dtype, SafeTensors, TensorView};
use serde_json::json;
use tempfile::tempdir;

const INDEX: &str = "model.safetensors.index.json";
const A: &str = r#""gpt_neox.layers.0.attention.dense.weight":"a.safetensors""#;
const B: &str = r#""gpt_neox.layers.1.attention.dense.weight":"b.safetensors""#;

fn index(first: &str, second: &str) -> String {
    format!(r#"{{"metadata":{{"total_size":32}},"weight_map":{{{first},{second}}}}}"#)
}

fn fixture(dir: &Path, conflict: bool) -> SplitOptions {
    let config = json!({
        "architectures":["GPTNeoXForCausalLM"], "hidden_size":2, "num_hidden_layers":2,
        "num_attention_heads":1, "vocab_size":8, "torch_dtype":"float32"
    });
    fs::write(dir.join("config.json"), config.to_string()).unwrap();
    for (i, file) in ["a", "b"].into_iter().enumerate() {
        let metadata = [
            ("format".into(), "pt".into()),
            ("file".into(), if conflict { file } else { "both" }.into()),
            (format!("key-{file}"), format!("value-{file}")),
        ]
        .into();
        let data = [i as u8; 16];
        let tensor = TensorView::new(Dtype::F32, vec![2, 2], &data).unwrap();
        let name = format!("gpt_neox.layers.{i}.attention.dense.weight");
        let bytes = serialize([(name, tensor)], Some(metadata)).unwrap();
        fs::write(dir.join(format!("{file}.safetensors")), bytes).unwrap();
    }
    fs::write(dir.join(INDEX), index(A, B)).unwrap();
    SplitOptions::new(dir, dir.join("store"), vec![LayerRange::new(0, 2).unwrap()])
}

#[test]
fn metadata_union_is_canonical_and_conflicts_fail_before_staging() {
    for conflict in [true, false] {
        let dir = tempdir().unwrap();
        let mut options = fixture(dir.path(), conflict);
        let mut previous = None;
        for (i, mapping) in [index(A, B), index(B, A)].into_iter().enumerate() {
            fs::write(dir.path().join(INDEX), mapping).unwrap();
            options.output_dir = dir.path().join(format!("store-{i}"));
            let result = split_model(&options);
            if conflict {
                assert!(
                    matches!(result, Err(ShardError::InvalidSafetensorsHeader(msg))
                    if msg == "conflicting source metadata values")
                );
                assert!(!options.output_dir.exists());
                continue;
            }
            let manifest = result.unwrap();
            assert_eq!(manifest.source_metadata.len(), 4);
            assert_eq!(manifest.source_metadata["file"], "both");
            assert_eq!(manifest.source_metadata["key-a"], "value-a");
            assert_eq!(manifest.source_metadata["key-b"], "value-b");
            let path = options.output_dir.join("manifest.json");
            let output = dir.path().join(format!("out-{i}.safetensors"));
            reassemble_model(&path, &output).unwrap();
            let bytes = fs::read(output).unwrap();
            let (_, header) = SafeTensors::read_metadata(&bytes).unwrap();
            assert_eq!(header.metadata().as_ref().unwrap()["file"], "both");
            let snapshot = (fs::read(path).unwrap(), bytes);
            if let Some(first) = &previous {
                assert_eq!(first, &snapshot);
            }
            previous = Some(snapshot);
        }
    }
}

// Put the first byte of the scalar at the end of the 64 KiB input buffer.
fn with_ignored_string(object: &[u8], scalar: &[u8]) -> Vec<u8> {
    let prefix = br#"{"unknown":{"nested":[""#;
    let mut bytes = vec![b' '; 65535 - prefix.len()];
    bytes.extend_from_slice(prefix);
    bytes.extend_from_slice(scalar);
    bytes.extend_from_slice(br#""]},"#);
    bytes.extend_from_slice(&object[1..]);
    bytes
}

#[test]
fn split_requires_named_weight_map_and_valid_utf8_even_in_unknown_fields() {
    let dir = tempdir().unwrap();
    let options = fixture(dir.path(), false);
    let config = dir.path().join("config.json");
    let cfg = fs::read(&config).unwrap();
    let idx = dir.path().join(INDEX);
    for invalid in [
        format!("[{{{A},{B}}}]"),
        format!("{{\"other\":{{{A},{B}}}}}"),
        format!("{{\"weight_map\":[{{{A},{B}}}]}}"),
        format!("{{\"weight_map\":{{{A},{B}}},\"weight_map\":{{{A},{B}}}}}"),
    ] {
        fs::write(&idx, invalid).unwrap();
        assert!(matches!(
            split_model(&options),
            Err(ShardError::Json { .. })
        ));
        assert!(!options.output_dir.exists());
    }
    let mapping = index(A, B);
    fs::write(&idx, with_ignored_string(mapping.as_bytes(), b"\xff")).unwrap();
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg)) if msg.contains("UTF-8"))
    );
    assert!(!options.output_dir.exists());
    fs::write(
        &idx,
        with_ignored_string(mapping.as_bytes(), "🦀".as_bytes()),
    )
    .unwrap();
    let invalid = with_ignored_string(&cfg, b"\xf0\x80\x80\x80");
    fs::write(&config, &invalid).unwrap();
    assert!(HfModelConfig::from_json_bytes(&invalid).is_err());
    assert!(
        matches!(split_model(&options), Err(ShardError::InvalidConfig(msg)) if msg.contains("UTF-8"))
    );
    assert!(!options.output_dir.exists());
    let valid = with_ignored_string(&cfg, "水".as_bytes());
    fs::write(&config, &valid).unwrap();
    let model = split_model(&options).unwrap();
    assert_eq!(
        model.config_digest,
        blake3::hash(&valid).to_hex().to_string()
    );
}

#[test]
fn invalid_ignored_manifest_strings_fail_all_consumers_without_output() {
    let dir = tempdir().unwrap();
    let options = fixture(dir.path(), false);
    let manifest = split_model(&options).unwrap();
    let original = serde_json::to_vec(&manifest).unwrap();
    let path = options.output_dir.join("PRIVATE_MARKER.json");
    let output = dir.path().join("PRIVATE_MARKER.safetensors");
    let range = options.ranges[0];
    for invalid in [
        &b"\xff"[..],
        b"\xe2\x82",
        b"\xed\xa0\x80",
        b"\xf4\x90\x80\x80",
    ] {
        fs::write(&path, with_ignored_string(&original, invalid)).unwrap();
        for err in [
            load_manifest_file(&path).unwrap_err(),
            verify_manifest_file(&path).unwrap_err(),
            verify_stage_range(&path, range).unwrap_err(),
            reassemble_model(&path, &output).unwrap_err(),
        ] {
            assert!(
                matches!(err, ShardError::ManifestValidation(msg) if msg.contains("invalid UTF-8"))
            );
        }
        for args in [
            vec!["verify"],
            vec!["verify", "--stage-range", "0-2"],
            vec!["reassemble", "--output", output.to_str().unwrap()],
        ] {
            let result = Command::new(env!("CARGO_BIN_EXE_pu-shards"))
                .args(args)
                .arg("--manifest")
                .arg(&path)
                .output()
                .unwrap();
            assert_eq!(result.status.code(), Some(1));
            assert!(result.stdout.is_empty());
            assert_eq!(result.stderr, b"pu-shards error: invalid UTF-8 in JSON\n");
            assert!(!output.exists());
        }
    }
    fs::write(&path, with_ignored_string(&original, "🦀".as_bytes())).unwrap();
    assert_eq!(load_manifest_file(&path).unwrap(), manifest);
    verify_manifest_file(&path).unwrap();
    verify_stage_range(&path, range).unwrap();
    reassemble_model(&path, &output).unwrap();
    assert!(output.is_file());
}

#[test]
fn split_does_not_log_untrusted_tensor_names() {
    let dir = tempdir().unwrap();
    let options = fixture(dir.path(), false);
    fs::remove_file(dir.path().join(INDEX)).unwrap();
    let tensor = TensorView::new(Dtype::F32, vec![1], &[0; 4]).unwrap();
    let bytes = serialize([("PRIVATE_MARKER\n\x1b[2J", tensor)], None).unwrap();
    fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
    let result = Command::new(env!("CARGO_BIN_EXE_pu-shards"))
        .args(["split", "--ranges", "0-2", "--input"])
        .arg(dir.path())
        .arg("--output")
        .arg(&options.output_dir)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(result.stdout.is_empty());
    assert_eq!(result.stderr, b"pu-shards error: unclassified tensor\n");
    assert!(!options.output_dir.exists());
}

#[test]
fn manifest_kind_and_dtype_require_canonical_strings_for_all_consumers() {
    let dir = tempdir().unwrap();
    let options = fixture(dir.path(), false);
    let model = split_model(&options).unwrap();
    let path = options.output_dir.join("candidate.json");
    let output = dir.path().join("out.safetensors");
    let original = serde_json::to_value(&model).unwrap();
    for (field, canonical) in [
        ("/shards/0/kind", "LayerRange"),
        ("/shards/0/expected_tensors/0/dtype", "F32"),
    ] {
        assert_eq!(original.pointer(field).unwrap(), canonical);
        for invalid in [
            json!({(canonical):null}),
            json!([canonical]),
            json!(null),
            json!(true),
            json!(1),
            json!(canonical.to_lowercase()),
            json!("X".repeat(64)),
        ] {
            let mut value = original.clone();
            *value.pointer_mut(field).unwrap() = invalid;
            fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
            for err in [
                load_manifest_file(&path).unwrap_err(),
                verify_manifest_file(&path).unwrap_err(),
                verify_stage_range(&path, options.ranges[0]).unwrap_err(),
                reassemble_model(&path, &output).unwrap_err(),
            ] {
                assert!(matches!(err, ShardError::Json { .. }), "{field}: {err}");
            }
            assert!(!output.exists());
        }
    }
    fs::write(&path, serde_json::to_vec(&model).unwrap()).unwrap();
    assert_eq!(load_manifest_file(&path).unwrap(), model);
    verify_manifest_file(&path).unwrap();
    verify_stage_range(&path, options.ranges[0]).unwrap();
    reassemble_model(&path, &output).unwrap();
    assert!(output.is_file());
}

#[test]
fn manifest_records_are_not_positional_arrays() {
    let dir = tempdir().unwrap();
    let options = fixture(dir.path(), false);
    let model = split_model(&options).unwrap();
    let path = options.output_dir.join("bad.json");
    let tensor = &model.shards[0].expected_tensors[0];
    let stats = &model.per_layer_stats[0];
    for (field, array) in [
        (
            "/per_layer_stats/0",
            json!([
                stats.layer_index,
                stats.total_bytes,
                stats.attention_bytes,
                stats.dense_bytes,
                stats.moe_routed_bytes,
                stats.moe_shared_bytes,
                stats.moe_router_bytes,
                stats.engram_bytes,
                stats.active_vram_bytes,
                stats.is_moe,
                stats.num_routed_experts_present
            ]),
        ),
        ("/shards/0/layer_range", json!([0, 2])),
        (
            "/shards/0/expected_tensors/0",
            json!([tensor.name, tensor.dtype, tensor.shape, tensor.byte_len]),
        ),
    ] {
        let mut value = serde_json::to_value(&model).unwrap();
        *value.pointer_mut(field).unwrap() = array;
        fs::write(&path, value.to_string()).unwrap();
        assert!(matches!(
            verify_manifest_file(&path),
            Err(ShardError::Json { .. })
        ));
    }
}

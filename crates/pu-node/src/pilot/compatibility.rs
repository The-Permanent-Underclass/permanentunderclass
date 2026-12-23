//! Use the same HF model and span as the pilot, not a mock worker ABI.
use super::*;
use crate::{model, tests::meta, worker, Common};
use pu_proto::SessionMeta;
use std::{collections::BTreeSet, sync::atomic::AtomicBool};

#[test]
fn recovery_requires_evidence_for_the_rotated_generation_and_complete_prefix() {
    let rows = PROMPT.len() + FAULT_AT;
    let mut sample = report::Sample::new(Trial::SilentOutage);
    assert!(sample.check_replay(1, 4).is_err());
    for cursor in 1..=FAULT_AT + 1 {
        let replay = (cursor > FAULT_AT).then_some(json!({
            "generation":1, "rows": rows, "layer_outputs":4 * rows
        }));
        sample
            .record(
                Duration::from_secs(cursor as u64),
                json!({
                    "cursor":cursor, "token":1, "linf":0., "injected":false, "replay":replay
                }),
            )
            .unwrap();
    }
    assert!(sample.check_replay(0, 4).is_err());
    assert!(sample.check_replay(1, 5).is_err());
    sample.check_replay(1, 4).unwrap();
}

#[test]
fn cpu_span_imports_only_packaged_modules_and_checks_each_layer_cursor() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    build(root).unwrap();
    let model = Model::load(&Common {
        manifest: root.join("store/manifest.json"),
        config: None,
        identity_key: PathBuf::new(),
        tor_socks: pu_net::LoopbackProxyAddr::new(9050).unwrap(),
        worker_python: "python3".into(),
    })
    .unwrap();
    let span = STAGES[TARGET as usize].parse().unwrap();
    let assignment =
        worker::Assignment::prepare_span(&model, span, Path::new("python3"), root, 4 << 30, 60_000)
            .unwrap();
    let weights = &assignment.stage.root;
    let runtime = weights.parent().unwrap().join("runtime/pu_worker");
    let mut expected =
        BTreeSet::from(["__init__.py", "cpu.py", "model.py", "wire.py", "worker.py"]);
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../python/pu_worker");
    if source.join("execution.py").is_file() {
        expected.insert("execution.py");
    }
    let files = fs::read_dir(&runtime)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(files, expected.into_iter().map(str::to_owned).collect());
    for shard in &model.manifest.shards {
        let assigned = shard.layer_range == Some(span);
        for name in [&shard.relative_path, &shard.chunks_index_path] {
            assert_eq!(weights.join(name).exists(), assigned);
            assert!(!runtime.join(name).exists());
        }
    }
    let (mut process, _) = assignment
        .launch_unless_stopped(&AtomicBool::new(false))
        .unwrap()
        .unwrap();
    let mut m = SessionMeta {
        stage_id: span.start.try_into().unwrap(),
        deadline_ms: worker::now() + 10_000,
        ..meta()
    };
    worker::reserve(&mut process, span, m, 3).unwrap();
    let mut anchors = vec![[0; 32]; span.len() as usize];
    let input = 0.25f32.to_le_bytes().repeat(model.width as usize);
    for pos in 0..2 {
        m.seq_pos = pos;
        let mut row = worker::Row::new(m, &model::row(&input, pos, model.width));
        for anchor in &mut anchors {
            let previous = *anchor;
            let (layer, _) = row.step(&mut process, &model, anchor).unwrap();
            assert_eq!(*anchor, worker::anchor(previous, layer));
        }
    }
    // Correct position, wrong layer's chain. The execution-aware worker must
    // reject at header admission, the older worker at dispatch.
    m.seq_pos = 2;
    let mut bad = model::row(&input, m.seq_pos, model.width);
    assert_ne!(anchors[0], anchors[1]);
    bad.kv_anchor = anchors[1];
    assert!(worker::forward(&mut process, &model, m, bad).is_err());
    let _ = process.shutdown();
    assert_eq!(process.supervisor().active_reservations(), 0);
}

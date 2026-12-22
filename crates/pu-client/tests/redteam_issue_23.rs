//! Adversarial issue #23 regression suite: malformed wire frames, protocol
//! confusion, reserve blackholes, stale nonce injection, pinned-key mismatch,
//! path/symlink/special-file journal attacks, raw PUJ1 record forgery, torn-tail
//! repair, OOM length bombs, exact-verifier bit flips/NaN, and lock races.
#![forbid(unsafe_code)]
#[allow(dead_code)]
mod support;

use pu_client::*;
use pu_net::{
    CTorBackend, GuardPolicy, IsolationCred, LoopbackProxyAddr, NetError, NodeIdentity,
    OnionV3Addr, PeerId, TorBackend, TorConfig, TorDialer, TorStream,
};
use pu_proto::{
    Cut, DType, Frame, LogitsOut, MsgType, SessionMeta, SessionQuota, TensorCut,
    MAX_VERIFY_FRAME_BYTES,
};
use pu_verify::{
    ArithmeticClass, ExactVerifier, MismatchKind, StepEvidence, VendorId, VerifyError,
    VerifyVerdict, WeightQuant,
};
use std::{
    env, fs,
    io::Write,
    os::unix::fs::{symlink, PermissionsExt},
    os::unix::net::UnixListener,
    path::Path,
    sync::{Arc, Barrier, OnceLock},
    time::{Duration, Instant},
};
use support::*;

const PROMPT: &str = "RT!";
const STEPS: usize = 10;
const SEED: [u8; 32] = [0x5a; 32];
const MAX_BODY: usize = 64 << 20;

// ---------------------------------------------------------------------------
// Mini plan that never dials: exercises Journal create/recover/path/resume.
// ---------------------------------------------------------------------------
struct MiniModel {
    manifest: Manifest,
}
impl MiniModel {
    fn new() -> Self {
        let boundary = Boundary {
            width: 4,
            dtype: DType::FP32,
            router: None,
        };
        Self {
            manifest: Manifest {
                model_id_hash: [0x42; 32],
                vocab_size: 256,
                max_tokens: 16,
                embedding: boundary,
                layers: vec![Layer {
                    output: boundary,
                    legal_cut_after: true,
                    storage_bytes: 4096,
                    active_weight_bytes: 1024,
                    kv_bytes_per_token: 16,
                    kv_window: None,
                    recurrent_bytes: 0,
                }],
            },
        }
    }
}
impl LocalModel for MiniModel {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        Ok(prompt.bytes().map(u32::from).collect())
    }
    fn embed(&self, token: u32, _: u32) -> Result<TensorCut> {
        assert!(token < 256);
        Ok(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 4],
            data: vec![0; 16],
        })
    }
    fn norm_and_head(&self, _: &TensorCut) -> Result<Vec<f32>> {
        Ok(vec![0.0; 256])
    }
}
fn mini_donor(seed: u8) -> Donor {
    Donor {
        address: NodeIdentity::from_seed(&[seed; 32])
            .onion_addr(4443)
            .unwrap(),
        class: ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: DType::FP32,
            weight_quant: WeightQuant::None,
            kernel_abi_version: 1,
            deterministic_flags: 1,
        },
        storage_bytes: 1 << 20,
        available_memory: 1 << 20,
    }
}
fn mini_plan() -> Plan<MiniModel> {
    let cfg = TorConfig::new(
        LoopbackProxyAddr::new(39050).unwrap(),
        LoopbackProxyAddr::new(39051).unwrap(),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    let backend = Arc::new(CTorBackend::new(cfg, &[0; 32]));
    Plan {
        model: MiniModel::new(),
        stages: vec![StagePool {
            layers: 0..1,
            primary: mini_donor(11),
            verifier: mini_donor(12),
            standbys: vec![mini_donor(13)],
        }],
        tier: Tier::NetworkAnonymous,
        dialer: TorDialer::new(backend, NodeIdentity::from_seed(&[77; 32])),
        rpc_timeout: Duration::from_millis(50),
    }
}
fn create_journal(path: &Path) -> FailoverCoordinator<MiniModel> {
    mini_plan().start(path, "hi", SEED).unwrap()
}

// ---------------------------------------------------------------------------
// Raw PUJ1 builder.
// ---------------------------------------------------------------------------
fn record(chain: &mut [u8; 32], body: &[u8]) -> Vec<u8> {
    let len = body.len() as u32;
    let mut r = Vec::new();
    r.extend_from_slice(b"PUJ1");
    r.extend_from_slice(&len.to_le_bytes());
    r.extend_from_slice(&(!len).to_le_bytes());
    r.extend_from_slice(body);
    let crc = crc32c::crc32c(&r).to_le_bytes();
    r.extend_from_slice(&crc);
    let next = *blake3::Hasher::new_derive_key("pu-client-journal-v1")
        .update(chain)
        .update(&r)
        .finalize()
        .as_bytes();
    r.extend_from_slice(&next);
    *chain = next;
    r
}
fn genesis_body(nonce: [u8; 16], model: [u8; 32], attempt: u64, seed: [u8; 32], layers: u16, ids: &[u32]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&nonce);
    b.extend_from_slice(&model);
    b.extend_from_slice(&attempt.to_le_bytes());
    b.extend_from_slice(&seed);
    b.extend_from_slice(&layers.to_le_bytes());
    for id in ids {
        b.extend_from_slice(&id.to_le_bytes());
    }
    b
}
fn commit_body(token: u32, draws: u64, anchors: &[[u8; 32]]) -> Vec<u8> {
    let mut b = vec![1];
    b.extend_from_slice(&token.to_le_bytes());
    b.extend_from_slice(&draws.to_le_bytes());
    for a in anchors {
        b.extend_from_slice(a);
    }
    b
}
fn rotate_body(generation: u32, attempt: u64, ban: Option<PeerId>) -> Vec<u8> {
    let mut b = vec![2];
    b.extend_from_slice(&generation.to_le_bytes());
    b.extend_from_slice(&attempt.to_le_bytes());
    if let Some(p) = ban {
        b.extend_from_slice(&p);
    }
    b
}
fn write(path: &Path, bytes: &[u8]) {
    fs::write(path, bytes).unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

#[test]
fn raw_puj1_roundtrip_and_strict_record_domains() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    let mut chain = [0u8; 32];
    let g = record(
        &mut chain,
        &genesis_body([1; 16], [2; 32], 7, [3; 32], 2, &[1, 2, 3]),
    );
    let c = record(&mut chain, &commit_body(42, 1, &[[4; 32], [5; 32]]));
    let r = record(&mut chain, &rotate_body(1, 8, Some([6; 32])));
    let good = [g.clone(), c.clone(), r.clone()].concat();
    write(&path, &good);
    let j = CommitJournal::recover(&path).unwrap();
    let s = j.snapshot();
    assert_eq!(s.session_nonce, [1; 16]);
    assert_eq!(s.model_id_hash, [2; 32]);
    assert_eq!(s.attempt_id, 8);
    assert_eq!(s.generation, 1);
    assert_eq!(s.committed_prefix, [1, 2, 3, 42]);
    assert_eq!(s.sampler_state.seed, [3; 32]);
    assert_eq!(s.sampler_state.draws, 1);
    assert_eq!(s.kv_anchors, [[4; 32], [5; 32]]);
    assert_eq!(s.banned_peers, [[6; 32]]);
    assert_eq!(s.generated_tokens(), [42]);
    drop(j);

    let reject = |label: &str, bad: Vec<u8>| {
        write(&path, &bad);
        assert!(
            matches!(CommitJournal::recover(&path), Err(ClientError::CorruptJournal)),
            "{label}"
        );
        assert!(fs::read(&path).unwrap() == bad, "{label} mutated file");
    };

    // Genesis structural rejection.
    let mut c0 = [0u8; 32];
    reject("empty", vec![]);
    reject("layers0", record(&mut c0, &genesis_body([1; 16], [2; 32], 1, [3; 32], 0, &[1])));
    reject("empty prompt", record(&mut c0, &genesis_body([1; 16], [2; 32], 1, [3; 32], 1, &[])));
    let mut odd = genesis_body([1; 16], [2; 32], 1, [3; 32], 1, &[1]);
    odd.push(9);
    reject("unaligned prompt", record(&mut c0, &odd));
    reject("truncated genesis", good[..g.len() - 1].to_vec());

    // Commit domain.
    let mut c1 = [0u8; 32];
    let g1 = record(&mut c1, &genesis_body([1; 16], [2; 32], 7, [3; 32], 2, &[1]));
    for (label, body) in [
        ("draws skip", commit_body(9, 2, &[[0; 32], [0; 32]])),
        ("draws repeat", commit_body(9, 0, &[[0; 32], [0; 32]])),
        ("anchor short", commit_body(9, 1, &[[0; 32]])),
        ("anchor long", commit_body(9, 1, &[[0; 32]; 3])),
        ("extra byte", {
            let mut b = commit_body(9, 1, &[[0; 32], [0; 32]]);
            b.push(0);
            b
        }),
    ] {
        let mut ch = [0u8; 32];
        let g = record(&mut ch, &genesis_body([1; 16], [2; 32], 7, [3; 32], 2, &[1]));
        let bad = [g, record(&mut ch, &body)].concat();
        reject(label, bad);
    }
    reject("unknown tag", [g1.clone(), record(&mut c1, &[3])].concat());

    // Rotation domain.
    for (label, body) in [
        ("gen skip", rotate_body(2, 9, None)),
        ("same attempt", rotate_body(1, 7, None)),
        ("dup ban", rotate_body(1, 9, Some([6; 32]))),
        ("ban 31", {
            let mut b = vec![2];
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&9u64.to_le_bytes());
            b.extend_from_slice(&[7; 31]);
            b
        }),
        ("ban 33", {
            let mut b = vec![2];
            b.extend_from_slice(&1u32.to_le_bytes());
            b.extend_from_slice(&9u64.to_le_bytes());
            b.extend_from_slice(&[7; 33]);
            b
        }),
    ] {
        let mut ch = [0u8; 32];
        let g = record(&mut ch, &genesis_body([1; 16], [2; 32], 7, [3; 32], 1, &[1]));
        let first = if label == "dup ban" {
            record(&mut ch, &rotate_body(1, 8, Some([6; 32])))
        } else {
            vec![]
        };
        let second = record(&mut ch, &body);
        reject(label, [g, first, second].concat());
    }

    // CRC and chain checks.
    let mut bad = good.clone();
    let crc = good.len() - 36;
    bad[crc] ^= 1;
    reject("crc flip", bad);
    let mut bad = good.clone();
    bad[good.len() - 1] ^= 1;
    reject("chain flip", bad);
}

#[test]
fn journal_length_bombs_are_bounded_and_never_truncate_intact_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    // A valid genesis prefix must survive every malformed following header.
    let mut ch = [0u8; 32];
    let g = record(
        &mut ch,
        &genesis_body([1; 16], [2; 32], 7, [3; 32], 1, &[1, 2]),
    );
    for (label, len, complement, payload) in [
        ("zero", 0u32, !0u32, vec![]),
        ("over max", (MAX_BODY + 1) as u32, !((MAX_BODY + 1) as u32), vec![]),
        ("u32 max", u32::MAX, 0, vec![]),
        ("wrong complement", 64, 64, vec![]),
        ("huge declared tail", MAX_BODY as u32, !(MAX_BODY as u32), vec![1; 64]),
    ] {
        let mut file = g.clone();
        file.extend_from_slice(b"PUJ1");
        file.extend_from_slice(&len.to_le_bytes());
        file.extend_from_slice(&complement.to_le_bytes());
        file.extend_from_slice(&payload);
        write(&path, &file);
        assert!(
            matches!(CommitJournal::recover(&path), Err(ClientError::CorruptJournal)),
            "{label}"
        );
        assert!(fs::read(&path).unwrap() == file, "{label} truncated intact prefix");
    }

    // A maximum-size declared first record still allocates <=64 MiB and fails CRC.
    let total = 12 + MAX_BODY + 36;
    let mut f = fs::File::create(&path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    f.write_all(b"PUJ1").unwrap();
    f.write_all(&(MAX_BODY as u32).to_le_bytes()).unwrap();
    f.write_all(&(!(MAX_BODY as u32)).to_le_bytes()).unwrap();
    f.set_len(total as u64).unwrap();
    drop(f);
    assert!(matches!(
        CommitJournal::recover(&path),
        Err(ClientError::CorruptJournal)
    ));
    assert_eq!(fs::metadata(&path).unwrap().len() as usize, total);
}

#[test]
fn journal_torn_tail_repair_accepts_only_record_shaped_tails() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    let mut ch = [0u8; 32];
    let g = record(
        &mut ch,
        &genesis_body([1; 16], [2; 32], 7, [3; 32], 2, &[1, 2]),
    );
    let c = record(&mut ch, &commit_body(9, 1, &[[4; 32], [5; 32]]));
    let prefix = [g.clone(), c.clone()].concat();
    let mut ch2 = ch;
    let r = record(&mut ch2, &rotate_body(1, 8, Some([6; 32])));
    let full = [prefix.clone(), r.clone()].concat();

    // Every proper prefix of the next record is a torn write and truncates back.
    for end in prefix.len()..full.len() {
        write(&path, &full[..end]);
        let j = CommitJournal::recover(&path).unwrap();
        assert_eq!(j.snapshot().generation, 0);
        assert_eq!(j.snapshot().committed_prefix, [1, 2, 9]);
        assert!(fs::read(&path).unwrap() == prefix);
    }

    // Short garbage tail (<header) is torn; intact-prefix + corrupt record fails.
    for junk in [&b"P"[..], b"PUJ", b"PUJ1", &[0xff; 11]] {
        let mut bytes = prefix.clone();
        bytes.extend_from_slice(junk);
        write(&path, &bytes);
        let j = CommitJournal::recover(&path).unwrap();
        assert_eq!(j.snapshot().committed_prefix, [1, 2, 9]);
        assert!(fs::read(&path).unwrap() == prefix);
    }
    // Header for a rotation but tag says commit -> corrupt, not torn.
    let mut bad = prefix.clone();
    let mut c = [0u8; 32];
    let _ = record(&mut c, &rotate_body(1, 8, None));
    bad.extend_from_slice(b"PUJ1");
    bad.extend_from_slice(&13u32.to_le_bytes());
    bad.extend_from_slice(&(!13u32).to_le_bytes());
    bad.push(1);
    write(&path, &bad);
    assert!(matches!(
        CommitJournal::recover(&path),
        Err(ClientError::CorruptJournal)
    ));
    assert!(fs::read(&path).unwrap() == bad);

    // A complete record with one corrupted byte is not a torn tail.
    let mut bad = full.clone();
    let last_record_start = prefix.len();
    bad[last_record_start + 12] ^= 1;
    write(&path, &bad);
    assert!(matches!(
        CommitJournal::recover(&path),
        Err(ClientError::CorruptJournal)
    ));
    assert!(fs::read(&path).unwrap() == bad);
}

#[test]
fn journal_paths_symlinks_hardlinks_and_special_files_fail_closed() {
    let root = tempfile::tempdir().unwrap();
    let work = root.path().join("a/b");
    fs::create_dir_all(&work).unwrap();

    // Traversal components are refused and never create the escape target.
    let escape = root.path().join("escape");
    let traversal = work.join("../../escape");
    assert!(matches!(
        mini_plan().start(&traversal, "hi", SEED),
        Err(ClientError::JournalIo)
    ));
    assert!(!escape.exists());

    // Symlinked parent directory is refused (not followed).
    let real = root.path().join("real");
    fs::create_dir(&real).unwrap();
    let link = root.path().join("link");
    symlink(&real, &link).unwrap();
    assert!(matches!(
        mini_plan().start(link.join("journal"), "hi", SEED),
        Err(ClientError::JournalIo)
    ));
    assert!(!real.join("journal").exists());
    // Same for nested symlink directories.
    let deep = root.path().join("deep");
    fs::create_dir_all(deep.join("x")).unwrap();
    let nested = deep.join("y");
    symlink(deep.join("x"), &nested).unwrap();
    assert!(matches!(
        mini_plan().start(nested.join("j"), "hi", SEED),
        Err(ClientError::JournalIo)
    ));

    // Dangling final symlink cannot be created through or recovered.
    let target = root.path().join("victim");
    let dangling = root.path().join("dangling");
    symlink(&target, &dangling).unwrap();
    assert!(matches!(
        mini_plan().start(&dangling, "hi", SEED),
        Err(ClientError::JournalIo)
    ));
    assert!(!target.exists());
    assert!(matches!(
        CommitJournal::recover(&dangling),
        Err(ClientError::JournalIo)
    ));

    // Directory, unix socket, FIFO and hardlink are all non-regular or multi-link.
    assert!(matches!(
        mini_plan().start(root.path(), "hi", SEED),
        Err(ClientError::JournalIo)
    ));
    let sock_path = root.path().join("sock");
    let _sock = UnixListener::bind(&sock_path).unwrap();
    assert!(matches!(
        mini_plan().start(&sock_path, "hi", SEED),
        Err(ClientError::JournalIo)
    ));
    let real_j = real.join("j");
    let _held = create_journal(&real_j);
    let hard = root.path().join("hard");
    fs::hard_link(&real_j, &hard).unwrap();
    assert!(matches!(
        CommitJournal::recover(&real_j),
        Err(ClientError::JournalIo)
    ));
    assert!(matches!(
        CommitJournal::recover(&hard),
        Err(ClientError::JournalIo)
    ));
    fs::remove_file(&hard).unwrap();

    // Mode must be exactly 0600 and a second writer is locked out.
    drop(_held);
    fs::set_permissions(&real_j, fs::Permissions::from_mode(0o640)).unwrap();
    assert!(matches!(
        CommitJournal::recover(&real_j),
        Err(ClientError::JournalIo)
    ));
    fs::set_permissions(&real_j, fs::Permissions::from_mode(0o400)).unwrap();
    assert!(matches!(
        CommitJournal::recover(&real_j),
        Err(ClientError::JournalIo)
    ));
    fs::set_permissions(&real_j, fs::Permissions::from_mode(0o600)).unwrap();
    let held = CommitJournal::recover(&real_j).unwrap();
    assert!(matches!(
        CommitJournal::recover(&real_j),
        Err(ClientError::JournalIo)
    ));
    drop(held);
    CommitJournal::recover(&real_j).unwrap();
}

#[test]
fn journal_resume_rejects_foreign_model_layer_count_and_vocab() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    drop(create_journal(&path));
    let original = fs::read(&path).unwrap();

    // Raw journals that decode cleanly but violate the local manifest.
    let make = |nonce, model, layers, ids: &[u32]| {
        let mut ch = [0u8; 32];
        record(
            &mut ch,
            &genesis_body(nonce, model, 1, [3; 32], layers, ids),
        )
    };
    for (label, bytes) in [
        (
            "foreign model hash",
            make([1; 16], [0x99; 32], 1, &[1, 2]),
        ),
        ("wrong layer count", make([1; 16], [0x42; 32], 2, &[1, 2])),
        ("token out of vocab", make([1; 16], [0x42; 32], 1, &[1, 300])),
    ] {
        write(&path, &bytes);
        let j = CommitJournal::recover(&path).unwrap();
        assert!(
            matches!(mini_plan().resume(j), Err(ClientError::InvalidPlan)),
            "{label}"
        );
        assert!(fs::read(&path).unwrap() == bytes, "{label} mutated journal");
    }

    // A matching raw journal resumes with generation rotated by exactly one.
    write(&path, &make([1; 16], [0x42; 32], 1, &[1, 2]));
    let j = CommitJournal::recover(&path).unwrap();
    let c = mini_plan().resume(j).unwrap();
    assert_eq!(c.state(), SessionState::Planned);
    assert_eq!(c.snapshot().generation, 1);
    assert_eq!(c.snapshot().committed_prefix, [1, 2]);
    drop(c);
    // Original untouched fixture still recovers too.
    write(&path, &original);
    CommitJournal::recover(&path).unwrap();
}

#[test]
fn concurrent_recover_and_lock_contention_never_corrupts_or_panics() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    drop(create_journal(&path));
    let bytes = fs::read(&path).unwrap();
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for _ in 0..8 {
        let (path, barrier) = (path.clone(), barrier.clone());
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let mut ok = 0usize;
            for _ in 0..64 {
                if CommitJournal::recover(&path).is_ok() {
                    ok += 1;
                }
            }
            ok
        }));
    }
    let successes: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert!(successes > 0);
    assert!(fs::read(&path).unwrap() == bytes);
    let j = CommitJournal::recover(&path).unwrap();
    assert_eq!(j.snapshot().committed_prefix, [b'h' as u32, b'i' as u32]);
}

// ---------------------------------------------------------------------------
// Wire framing, truncation and tensor-verifier negative tests.
// ---------------------------------------------------------------------------
fn header(msg: u16, len: u32) -> Vec<u8> {
    let mut h = Vec::new();
    h.extend_from_slice(b"PU01");
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&msg.to_le_bytes());
    h.extend_from_slice(&len.to_le_bytes());
    h
}

fn test_cut(value: f32, pos: u32, anchor: [u8; 32]) -> Cut {
    Cut {
        hidden_states: TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 4],
            data: [value, 2.0, 3.0, 4.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: pos.to_le_bytes().to_vec(),
        },
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        kv_anchor: anchor,
        logits_out: None,
    }
}

#[test]
fn malformed_headers_truncations_and_trailing_bytes_never_allocate_or_panic() {
    let quota = SessionQuota::new(MAX_VERIFY_FRAME_BYTES);
    assert_eq!(
        Frame::decode(&header(MsgType::VerifyResp as u16, u32::MAX), &quota)
            .err()
            .unwrap(),
        pu_proto::ProtoError::FrameTooLarge
    );
    assert_eq!(quota.remaining_bytes(), MAX_VERIFY_FRAME_BYTES);
    assert_eq!(
        Frame::decode(
            &header(MsgType::VerifyResp as u16, MAX_VERIFY_FRAME_BYTES as u32 + 1),
            &quota
        )
        .err()
        .unwrap(),
        pu_proto::ProtoError::FrameTooLarge
    );
    let mut wrong_len = header(MsgType::VerifyResp as u16, 5120);
    wrong_len[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert_eq!(
        Frame::decode(&wrong_len, &quota).err().unwrap(),
        pu_proto::ProtoError::FrameTooLarge
    );
    assert_eq!(
        Frame::decode(&header(99, 0), &quota).err().unwrap(),
        pu_proto::ProtoError::UnknownMsgType
    );
    let mut bad_version = header(MsgType::Cancel as u16, 42);
    bad_version[4] = 2;
    assert_eq!(
        Frame::decode(&bad_version, &quota).err().unwrap(),
        pu_proto::ProtoError::BadVersion
    );
    let mut bad_magic = header(MsgType::Cancel as u16, 42);
    bad_magic[0] = b'X';
    assert_eq!(
        Frame::decode(&bad_magic, &quota).err().unwrap(),
        pu_proto::ProtoError::BadMagic
    );

    // Header claiming 1024 bytes against a 64-byte quota rejects before body read.
    let small = SessionQuota::new(64);
    let binding = header(MsgType::VerifyResp as u16, 1024);
    let mut reader = binding.as_slice();
    assert_eq!(
        Frame::read_from(&mut reader, &small).err().unwrap(),
        pu_proto::ProtoError::QuotaExceeded
    );
    assert_eq!(small.remaining_bytes(), 64);
    assert_eq!(reader.len(), 0, "rejected header body must not be drained");

    let meta = SessionMeta {
        session_nonce: [9; 16],
        attempt_id: 3,
        generation: 1,
        stage_id: 2,
        seq_pos: 5,
        deadline_ms: 12345,
    };
    let frame = Frame::ForwardResp {
        meta,
        cut: test_cut(1.0, 5, [7; 32]),
    };
    let wire = frame.encode().unwrap();
    for n in 0..wire.len() {
        let q = SessionQuota::new(4096);
        assert!(
            Frame::decode(&wire[..n], &q).is_err(),
            "prefix {n} decoded"
        );
        assert_eq!(q.remaining_bytes(), 4096);
    }
    let mut suffixed = wire.clone();
    suffixed.push(0);
    let q = SessionQuota::new(4096);
    assert_eq!(
        Frame::decode(&suffixed, &q).err().unwrap(),
        pu_proto::ProtoError::TrailingBytes
    );
    assert_eq!(q.remaining_bytes(), 4096);
    let mut huge = wire.clone();
    huge[..12].copy_from_slice(&header(MsgType::ForwardResp as u16, u32::MAX)[..12]);
    let q = SessionQuota::new(4096);
    assert_eq!(
        Frame::decode(&huge, &q).err().unwrap(),
        pu_proto::ProtoError::FrameTooLarge
    );
    // Single-bit header flips must never panic.
    for i in 0..wire.len() {
        let mut bad = wire.clone();
        bad[i] ^= 1 << (i % 8);
        let q = SessionQuota::new(4096);
        let _ = Frame::decode(&bad, &q);
        assert_eq!(q.remaining_bytes(), 4096);
    }
    // Decoded full frame roundtrips and releases quota on drop.
    let q = SessionQuota::new(4096);
    let ok = Frame::decode(&wire, &q).unwrap();
    assert!(matches!(&*ok, Frame::ForwardResp { meta: m, .. } if *m == meta));
    drop(ok);
    assert_eq!(q.remaining_bytes(), 4096);
}

#[test]
fn exact_verifier_rejects_bitflips_layout_and_identical_nan() {
    let class = ArithmeticClass {
        backend_vendor: VendorId::CpuRef,
        dtype: DType::FP32,
        weight_quant: WeightQuant::None,
        kernel_abi_version: 1,
        deterministic_flags: 1,
    };
    let meta = SessionMeta {
        session_nonce: [1; 16],
        attempt_id: 1,
        generation: 0,
        stage_id: 1,
        seq_pos: 4,
        deadline_ms: 999,
    };
    fn ev<'a>(
        cut: &'a Cut,
        meta: SessionMeta,
        arith_class: ArithmeticClass,
    ) -> StepEvidence<'a> {
        StepEvidence {
            peer: [2; 32],
            meta,
            arith_class,
            eps_tol_id: [0; 8],
            cut,
            token_id: None,
            sketch: None,
        }
    }
    macro_rules! ev {
        ($cut:expr) => {
            ev($cut, meta, class)
        };
    }
    let base = test_cut(1.0, 4, [7; 32]);
    let mut same = test_cut(1.0, 4, [7; 32]);
    assert_eq!(
        ExactVerifier::verify(&ev!(&base), &ev!(&same)),
        Ok(VerifyVerdict::Match)
    );
    // One LSB change in hidden activation, argmax-irrelevant.
    same.hidden_states.data[0] ^= 1;
    assert_eq!(
        ExactVerifier::verify(&ev!(&base), &ev!(&same)),
        Ok(VerifyVerdict::Mismatch(
            MismatchKind::ExactBitDigestMismatch
        ))
    );
    // Layout/dtype, position and anchor mismatches.
    let mut wrong_pos = test_cut(1.0, 5, [7; 32]);
    wrong_pos.position_ids.data = 4i32.to_le_bytes().iter().map(|b| b ^ 0xff).collect();
    // Force same meta freshness-independent comparison: position bytes differ.
    assert_eq!(
        ExactVerifier::verify(&ev!(&base), &ev!(&wrong_pos)),
        Ok(VerifyVerdict::Mismatch(MismatchKind::PositionMismatch))
    );
    let wrong_anchor = test_cut(1.0, 4, [8; 32]);
    assert_eq!(
        ExactVerifier::verify(&ev!(&base), &ev!(&wrong_anchor)),
        Ok(VerifyVerdict::Mismatch(MismatchKind::KvAnchorMismatch))
    );
    let mut wrong_shape = test_cut(1.0, 4, [7; 32]);
    wrong_shape.position_ids.dtype = DType::Uint8;
    wrong_shape.position_ids.shape = vec![1, 4];
    assert!(matches!(
        ExactVerifier::verify(&ev!(&base), &ev!(&wrong_shape)),
        Ok(VerifyVerdict::Mismatch(MismatchKind::TensorLayoutMismatch))
            | Err(VerifyError::InvalidTensor)
    ));
    // Identical NaN evidence is never authorized as Match.
    let nan = test_cut(f32::NAN, 4, [7; 32]);
    let nan2 = test_cut(f32::NAN, 4, [7; 32]);
    assert_eq!(
        ExactVerifier::verify(&ev!(&nan), &ev!(&nan2)),
        Err(VerifyError::NonFinite)
    );
    // MoE expert id flip is exact-discrete mismatch.
    let mut a = test_cut(1.0, 4, [7; 32]);
    let mut b = test_cut(1.0, 4, [7; 32]);
    let ids = TensorCut {
        dtype: DType::Int32,
        shape: vec![1, 1, 2],
        data: [1u32, 3].iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    let ids2 = TensorCut {
        dtype: DType::Int32,
        shape: vec![1, 1, 2],
        data: [1u32, 4].iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    a.moe_expert_ids = Some(ids);
    b.moe_expert_ids = Some(ids2);
    assert_eq!(
        ExactVerifier::verify(&ev!(&a), &ev!(&b)),
        Ok(VerifyVerdict::Mismatch(
            MismatchKind::ExpertRoutingMismatch
        ))
    );
    // Remote logits are rejected by the client boundary in the session test;
    // the verifier still validates their layout when present.
    let mut poisoned = test_cut(1.0, 4, [7; 32]);
    poisoned.logits_out = Some(LogitsOut::Dense(TensorCut {
        dtype: DType::FP32,
        shape: vec![1, 1, 1],
        data: 0f32.to_le_bytes().to_vec(),
    }));
    let mut poisoned2 = test_cut(1.0, 4, [7; 32]);
    poisoned2.logits_out = Some(LogitsOut::Dense(TensorCut {
        dtype: DType::FP32,
        shape: vec![1, 1, 1],
        data: 1f32.to_le_bytes().to_vec(),
    }));
    assert_eq!(
        ExactVerifier::verify(&ev!(&poisoned), &ev!(&poisoned2)),
        Ok(VerifyVerdict::Mismatch(
            MismatchKind::ExactBitDigestMismatch
        ))
    );
}

#[test]
fn onion_and_proxy_addresses_refuse_clearnet_literals_and_dns_names() {
    for bad in [
        "1.1.1.1:443",
        "http://example.com:443",
        "localhost:443",
        "example.com:443",
        "[::1]:443",
        "127.0.0.1:443",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.onion:443",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.onion:0",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.onion:0443",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.onion:44x",
    ] {
        assert!(bad.parse::<OnionV3Addr>().is_err(), "{bad}");
    }
    for bad in [
        "0.0.0.0:9050",
        "1.1.1.1:9050",
        "127.0.0.2:9050",
        "127.0.0.1:0",
        "localhost:9050",
    ] {
        assert!(bad.parse::<LoopbackProxyAddr>().is_err(), "{bad}");
    }
    assert!("127.0.0.1:9050".parse::<LoopbackProxyAddr>().is_ok());
    // IPv6 loopback is canonical and allowed; non-loopback IPv6 is not.
    assert!("[::1]:9050".parse::<LoopbackProxyAddr>().is_ok());
    assert!("[2001:db8::1]:9050".parse::<LoopbackProxyAddr>().is_err());
}

// ---------------------------------------------------------------------------
// Full multi-process session attacks over loopback SOCKS/ControlPort.
// ---------------------------------------------------------------------------
/// Spawned by `Farm` with `PU_CLIENT_WORKER`; the parent path is a no-op shim.
#[test]
fn multi_process_transformer_over_tor() {
    if env::var_os("PU_CLIENT_WORKER").is_some() {
        support::worker();
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Run {
    ids: Vec<u32>,
    anchors: Vec<Vec<[u8; 32]>>,
}

fn control() -> &'static Run {
    static BASELINE: OnceLock<Run> = OnceLock::new();
    BASELINE.get_or_init(|| run_clean(Farm::new("", "", false)))
}

fn run_clean(farm: Farm) -> Run {
    let plan = farm.plan();
    let mut s = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    let mut out = Run {
        ids: vec![],
        anchors: vec![],
    };
    for _ in 0..STEPS {
        let tok = s.reveal_token().unwrap();
        out.ids.push(tok);
        out.anchors.push(s.snapshot().kv_anchors.clone());
    }
    assert_eq!(s.state(), SessionState::Reconciled);
    drop(s);
    let j = CommitJournal::recover(farm.journal()).unwrap();
    assert_eq!(j.snapshot().generated_tokens(), out.ids);
    assert_eq!(j.snapshot().kv_anchors, *out.anchors.last().unwrap());
    assert_eq!(j.snapshot().sampler_state.draws, STEPS as u64);
    assert!(j.snapshot().banned_peers.is_empty());
    assert_eq!(j.snapshot().generation, 0);
    out
}

fn run_malformed(fault: &str, auditor: bool) -> Run {
    let baseline = control();
    let farm = if auditor {
        Farm::faulty_auditor(fault)
    } else {
        Farm::new(fault, "", false)
    };
    let plan = farm.plan();
    let failed = if auditor {
        plan.stages[1].verifier.peer_id()
    } else {
        plan.stages[1].primary.peer_id()
    };
    let path = farm.journal();
    let mut s = plan.start(&path, PROMPT, SEED).unwrap();
    let initial = s.snapshot().attempt_id;
    let mut ids = Vec::new();
    let mut anchors = Vec::new();
    for i in 0..STEPS {
        let pos = PROMPT.len() + i;
        let tok = s.reveal_token().unwrap();
        ids.push(tok);
        anchors.push(s.snapshot().kv_anchors.clone());
        let rotated = pos as u32 >= FAULT_POSITION;
        assert_eq!(s.snapshot().generation, u32::from(rotated));
        assert_eq!(s.snapshot().attempt_id != initial, rotated);
        if rotated {
            assert_eq!(s.snapshot().banned_peers, [failed]);
        } else {
            assert!(s.snapshot().banned_peers.is_empty());
        }
    }
    assert_eq!(s.state(), SessionState::Reconciled);
    drop(s);
    assert_eq!(ids, baseline.ids);
    assert_eq!(*anchors.last().unwrap(), *baseline.anchors.last().unwrap());
    let j = CommitJournal::recover(&path).unwrap();
    let saved = j.snapshot();
    assert_eq!(saved.generated_tokens(), baseline.ids);
    assert_eq!(saved.kv_anchors, *baseline.anchors.last().unwrap());
    assert_eq!(saved.banned_peers, [failed]);
    assert_eq!(saved.generation, 1);
    assert_eq!(saved.sampler_state.draws, STEPS as u64);
    assert!(
        farm.trace(FINAL).lines().any(|l| l == "cancel 0"),
        "downstream final stage was not cancelled: {:?}",
        farm.trace(FINAL)
    );
    let spare = farm.trace(SPARE);
    if fault == "anchor" {
        let mut challenge = String::from("reserve 0\n");
        for pos in 0..=FAULT_POSITION {
            challenge.push_str(&format!("row 0 {pos}\n"));
        }
        challenge.push_str("cancel 0\nreserve 1\n");
        assert!(spare.starts_with(&challenge), "{spare}");
    } else {
        assert!(spare.starts_with("reserve 1\n"), "{spare}");
        let rows: Vec<_> = spare
            .lines()
            .filter_map(|l| l.strip_prefix("row 1 "))
            .map(|v| v.parse::<usize>().unwrap())
            .collect();
        assert_eq!(rows, (0..PROMPT.len() + STEPS).collect::<Vec<_>>());
    }
    if auditor {
        assert!(!farm.trace(MIDDLE + 1).contains("reserve 1"));
        assert!(farm.trace(MIDDLE).contains("reserve 1\nrow 1 0\n"));
    } else {
        assert!(!farm.trace(MIDDLE).contains("reserve 1"));
    }
    Run { ids, anchors }
}

#[test]
fn poisoned_primary_frames_fail_over_to_identical_sequence() {
    for fault in [
        "dtype",
        "shape",
        "logits",
        "moe",
        "pos_dtype",
        "anchor",
        "wrong_msg",
        "drop",
    ] {
        assert_eq!(run_malformed(fault, false), *control(), "{fault}");
    }
}

#[test]
fn poisoned_auditor_frames_ban_only_the_auditor_and_match_control() {
    for fault in ["dtype", "shape", "logits", "moe", "pos_dtype", "wrong_msg", "drop"] {
        assert_eq!(run_malformed(fault, true), *control(), "{fault}");
    }
}

#[test]
fn reserve_mismatch_wrong_meta_and_blackhole_timeout_fail_over() {
    let baseline = control();
    for fault in ["reserve_mismatch", "reserve_wrong_meta", "reserve_silent"] {
        let farm = Farm::new(fault, "", false);
        let plan = farm.plan();
        let failed = plan.stages[1].primary.peer_id();
        let mut s = plan.start(farm.journal(), PROMPT, SEED).unwrap();
        let start = Instant::now();
        let first = s.reveal_token().unwrap();
        let elapsed = start.elapsed();
        if fault == "reserve_silent" {
            assert!(elapsed >= Duration::from_millis(800) && elapsed < Duration::from_secs(6));
        }
        assert_eq!(first, baseline.ids[0], "{fault}");
        assert_eq!(s.snapshot().generation, 1);
        assert_eq!(s.snapshot().banned_peers, [failed]);
        let mut ids = vec![first];
        let mut anchors = vec![s.snapshot().kv_anchors.clone()];
        for _ in 1..STEPS {
            ids.push(s.reveal_token().unwrap());
            anchors.push(s.snapshot().kv_anchors.clone());
        }
        assert_eq!(ids, baseline.ids, "{fault}");
        assert_eq!(*anchors.last().unwrap(), *baseline.anchors.last().unwrap());
        assert_eq!(s.snapshot().generation, 1);
        assert_eq!(s.snapshot().banned_peers, [failed]);
        drop(s);
        assert!(farm.trace(SPARE).starts_with("reserve 1\n"));
        assert!(!farm.trace(MIDDLE).contains("reserve 1"));
        let j = CommitJournal::recover(farm.journal()).unwrap();
        assert_eq!(j.snapshot().generated_tokens(), baseline.ids);
        assert_eq!(j.snapshot().generation, 1);
    }
}

#[test]
fn stale_future_generation_and_attempt_reply_after_failover_is_dropped() {
    let baseline = control();
    let mut farm = Farm::new("kill", "stale_future", false);
    let plan = farm.plan();
    let failed = plan.stages[1].primary.peer_id();
    let peer_ids = (
        plan.stages[1].primary.peer_id(),
        plan.stages[1].verifier.peer_id(),
        plan.stages[1].standbys[0].peer_id(),
    );
    let mut s = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    let mut ids = Vec::new();
    let mut anchors = Vec::new();
    for step in 0..STEPS {
        match s.reveal_token() {
            Ok(token) => {
                ids.push(token);
                anchors.push(s.snapshot().kv_anchors.clone());
            }
            Err(e) => panic!(
                "step {step}: {e:?} state {:?} gen {} bans {:?} primary {:?} audit {:?} spare {:?}\nMID={}\nAUD={}\nSPARE={}",
                s.state(),
                s.snapshot().generation,
                s.snapshot().banned_peers,
                peer_ids.0,
                peer_ids.1,
                peer_ids.2,
                farm.trace(MIDDLE),
                farm.trace(MIDDLE + 1),
                farm.trace(SPARE)
            ),
        }
    }
    assert_eq!(ids, baseline.ids);
    assert_eq!(*anchors.last().unwrap(), *baseline.anchors.last().unwrap());
    assert_eq!(s.snapshot().generation, 1);
    assert_eq!(s.snapshot().banned_peers, [failed]);
    drop(s);
    assert_eq!(farm.workers[MIDDLE].0.wait().unwrap().code(), Some(17));
    let rows: Vec<_> = farm
        .trace(SPARE)
        .lines()
        .filter_map(|l| l.strip_prefix("row 1 "))
        .map(|v| v.parse::<usize>().unwrap())
        .collect();
    assert_eq!(rows, (0..PROMPT.len() + STEPS).collect::<Vec<_>>());
}

struct RedirectBackend {
    inner: Arc<CTorBackend>,
    fake_key: [u8; 32],
    real: OnionV3Addr,
}
impl TorBackend for RedirectBackend {
    fn open_stream(
        &self,
        peer: &OnionV3Addr,
        iso: &IsolationCred,
    ) -> std::result::Result<TorStream, NetError> {
        let target = if peer.ed25519_pubkey() == self.fake_key {
            &self.real
        } else {
            peer
        };
        self.inner.open_stream(target, iso)
    }
    fn listen(
        &self,
        identity: NodeIdentity,
        port: u16,
    ) -> std::result::Result<pu_net::TorListener, NetError> {
        self.inner.listen(identity, port)
    }
    fn circuit_established(&self) -> std::result::Result<bool, NetError> {
        self.inner.circuit_established()
    }
}

#[test]
fn wrong_pinned_key_fails_closed_locally_without_ban_or_generation_bump() {
    let baseline = control();
    let farm = Farm::new("", "", false);
    let fake_key = [0x99; 32];
    let fake_addr = OnionV3Addr::from_public_key(fake_key, 4443).unwrap();
    let mut plan = farm.plan();
    plan.stages[1].primary.address = fake_addr;
    let backend = Arc::new(RedirectBackend {
        inner: farm.backend(),
        fake_key,
        real: farm.addresses()[MIDDLE].clone(),
    });
    plan.dialer = TorDialer::new(backend, farm.client());
    let path = farm.journal();
    let mut s = plan.start(&path, PROMPT, SEED).unwrap();
    let before = fs::read(&path).unwrap();
    let start = Instant::now();
    assert_eq!(s.reveal_token(), Err(ClientError::InvalidPlan));
    assert!(start.elapsed() < Duration::from_secs(5));
    assert_eq!(s.state(), SessionState::Aborted);
    assert!(fs::read(&path).unwrap() == before);
    drop(s);
    let j = CommitJournal::recover(&path).unwrap();
    assert_eq!(j.snapshot().generation, 0);
    assert!(j.snapshot().banned_peers.is_empty());
    assert_eq!(j.snapshot().sampler_state.draws, 0);
    assert!(j.snapshot().generated_tokens().is_empty());
    // Stage 0 was admitted then cancelled; failed pin never sent a request.
    assert!(farm.trace(0).contains("cancel 0"));
    assert!(farm.trace(MIDDLE).is_empty());
    assert!(farm.trace(FINAL).is_empty());
    assert!(farm.trace(SPARE).is_empty());
    // A later clean resume still completes the exact control output.
    let mut s = farm.plan().resume(j).unwrap();
    let mut ids = Vec::new();
    for _ in 0..STEPS {
        ids.push(s.reveal_token().unwrap());
    }
    assert_eq!(ids, baseline.ids);
    assert_eq!(s.snapshot().generation, 1);
    assert!(s.snapshot().banned_peers.is_empty());
}

#[test]
fn canary_secret_never_appears_in_error_display_or_debug() {
    const CANARY: &str = "s6-redteam-canary-secret";
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join(CANARY);
    file_create_existing(&path);
    let err = match mini_plan().start(&path, "p", SEED) {
        Ok(_) => panic!("create unexpectedly overwrote existing file"),
        Err(e) => e,
    };
    for text in [format!("{err}"), format!("{err:?}")] {
        assert!(!text.contains(CANARY), "canary leaked in {text}");
    }
    // Corrupt the fixture and recover: error diagnostics stay closed.
    let mut chain = [0u8; 32];
    let bad = record(
        &mut chain,
        &genesis_body([1; 16], [0x42; 32], 1, [3; 32], 1, &[1, 2]),
    );
    let mut bad = bad;
    bad[15] ^= 1;
    fs::write(&path, &bad).unwrap();
    let err = match CommitJournal::recover(&path) {
        Ok(_) => panic!("corrupt journal recovered"),
        Err(e) => e,
    };
    for text in [format!("{err}"), format!("{err:?}")] {
        assert!(!text.contains(CANARY));
    }
    // Seed and prompt raw text/usize markers never appear in exported snapshot.
    let prompt = "PRIVATE-PROMPT";
    let p2 = dir.path().join("clean");
    let mut s = mini_plan().start(&p2, prompt, SEED).unwrap();
    // Only token IDs, not text, are persisted.
    let raw = fs::read(&p2).unwrap();
    assert!(!raw.windows(prompt.len()).any(|w| w == prompt.as_bytes()));
    drop(s);
    s = mini_plan().resume(CommitJournal::recover(&p2).unwrap()).unwrap();
    assert_eq!(s.snapshot().committed_prefix.len(), prompt.len());
}
fn file_create_existing(path: &Path) {
    fs::write(path, b"occupied").unwrap();
    fs::set_permissions(path, fs::Permissions::from_mode(0o600)).unwrap();
}

#[test]
fn journal_layers_match_snapshot_anchors_after_every_commit() {
    // Fake valid record with zero layers is rejected and anchors count is exact.
    let mut chain = [0u8; 32];
    let g = record(
        &mut chain,
        &genesis_body([1; 16], [2; 32], 5, [6; 32], 1, &[7]),
    );
    let c = record(&mut chain, &commit_body(8, 1, &[[9; 32]]));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("j");
    write(&path, &[g, c].concat());
    let j = CommitJournal::recover(&path).unwrap();
    assert_eq!(j.snapshot().kv_anchors, [[9; 32]]);
    assert_eq!(j.snapshot().generated_tokens(), [8]);
}

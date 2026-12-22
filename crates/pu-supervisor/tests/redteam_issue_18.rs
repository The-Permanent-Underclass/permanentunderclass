//! Adversarial regression tests for Issue #18 local supervisor <-> worker IPC.
//! Uses a synthetic verified `pu-shards` store and a stdlib-only fake worker so
//! every wire/state attack is reproducible without PyTorch.

use pu_proto::{
    Cut, DType, Frame, LogitsOut, SessionMeta, SessionQuota, TensorCut, MAX_LOGICAL_FRAME_BYTES,
};
use pu_shards::{
    split_model, write_safetensors_from_slices, LayerRange, SplitOptions, TensorDtype,
};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tempfile::TempDir;

const WIDTH: u32 = 8;
const HIDDEN: u32 = 8;
const HEADS: u32 = 2;
const KV_HEADS: u32 = 1;
const HEAD_DIM: u32 = 4;
const INNER: u32 = 16;
const VOCAB: u32 = 16;
const LAYERS: u32 = 2;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

fn meta(nonce: u8, attempt: u64, generation: u32, seq_pos: u32, ttl: u64) -> SessionMeta {
    SessionMeta {
        session_nonce: [nonce; 16],
        attempt_id: attempt,
        generation,
        stage_id: 0,
        seq_pos,
        deadline_ms: now_ms().saturating_add(ttl),
    }
}

fn zeros_tensor(shape: &[u64]) -> (TensorDtype, Vec<u64>, Vec<u8>) {
    let n: usize = shape.iter().map(|&d| d as usize).product();
    (TensorDtype::F32, shape.to_vec(), vec![0u8; n * 4])
}

fn make_store(root: &Path) {
    let hf = root.join("hf");
    let store = root.join("store");
    fs::create_dir_all(&hf).unwrap();
    let config = serde_json::json!({
        "model_type": "llama",
        "hidden_size": HIDDEN,
        "intermediate_size": INNER,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "vocab_size": VOCAB,
        "max_position_embeddings": 16,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "rope_theta": 10000.0,
        "tie_word_embeddings": false,
        "is_causal": true,
    });
    fs::write(hf.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
    let mut tensors: BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)> = BTreeMap::new();
    let mut add = |name: String, shape: &[u64]| {
        tensors.insert(name, zeros_tensor(shape));
    };
    add(
        "model.embed_tokens.weight".into(),
        &[VOCAB as u64, HIDDEN as u64],
    );
    add("model.norm.weight".into(), &[HIDDEN as u64]);
    add("lm_head.weight".into(), &[VOCAB as u64, HIDDEN as u64]);
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}.");
        add(format!("{p}input_layernorm.weight"), &[HIDDEN as u64]);
        add(
            format!("{p}post_attention_layernorm.weight"),
            &[HIDDEN as u64],
        );
        add(
            format!("{p}self_attn.q_proj.weight"),
            &[(HEADS * HEAD_DIM) as u64, HIDDEN as u64],
        );
        add(
            format!("{p}self_attn.k_proj.weight"),
            &[(KV_HEADS * HEAD_DIM) as u64, HIDDEN as u64],
        );
        add(
            format!("{p}self_attn.v_proj.weight"),
            &[(KV_HEADS * HEAD_DIM) as u64, HIDDEN as u64],
        );
        add(
            format!("{p}self_attn.o_proj.weight"),
            &[HIDDEN as u64, (HEADS * HEAD_DIM) as u64],
        );
        add(
            format!("{p}mlp.gate_proj.weight"),
            &[INNER as u64, HIDDEN as u64],
        );
        add(
            format!("{p}mlp.up_proj.weight"),
            &[INNER as u64, HIDDEN as u64],
        );
        add(
            format!("{p}mlp.down_proj.weight"),
            &[HIDDEN as u64, INNER as u64],
        );
    }
    write_safetensors_from_slices(&hf.join("model.safetensors"), &tensors, &BTreeMap::new())
        .unwrap();
    let ranges = vec![
        LayerRange::new(0, 1).unwrap(),
        LayerRange::new(1, LAYERS).unwrap(),
    ];
    split_model(&SplitOptions::new(&hf, &store, ranges)).unwrap();
}

const WORKER_SCRIPT: &str = r#"
import json, os, socket, struct, sys, time
MODE = @MODE@
ESCAPE = @ESCAPE@
SITE = sys.argv[1]
ROOT = sys.argv[2]
STAGE = os.path.basename(ROOT)
sys.path.append(SITE)

def readn(n):
    out = bytearray()
    while len(out) < n:
        b = os.read(0, n - len(out))
        if not b:
            raise EOFError
        out += b
    return bytes(out)

def read_frame():
    hdr = readn(12)
    magic, ver, kind, size = struct.unpack('<4sHHI', hdr)
    assert magic == b'PU01' and ver == 1, (magic, ver)
    return bytearray(hdr + readn(size)), kind

def write_frame(buf, kind=None):
    if kind is not None:
        struct.pack_into('<H', buf, 6, kind)
    os.write(0, buf)

def error_reply():
    os.write(0, struct.pack('<4sHHI', b'PU01', 1, 10, 2) + struct.pack('<H', 2))

def probe_sandbox():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.close()
        raise RuntimeError('AF_INET socket allowed')
    except OSError:
        pass
    for host in ('127.0.0.1',):
        try:
            socket.create_connection((host, 9), timeout=0.2).close()
            raise RuntimeError('clearnet connect allowed')
        except OSError:
            pass
    try:
        socket.getaddrinfo('example.invalid', 80)
        raise RuntimeError('DNS allowed')
    except OSError:
        pass
    try:
        with open('/etc/passwd', 'rb') as f:
            f.read(1)
        raise RuntimeError('read outside runtime allowed')
    except OSError:
        pass
    try:
        with open(ESCAPE, 'wb') as f:
            f.write(b'escape')
        raise RuntimeError('write outside scratch allowed')
    except OSError:
        pass
    with open('scratch_probe', 'wb') as f:
        f.write(b'ok')

def advance(anchor, pos, start, end):
    from blake3 import blake3
    return blake3(anchor + struct.pack('<III', pos, start, end)).digest()

while True:
    try:
        opraw = readn(4)
    except EOFError:
        break
    version, op = struct.unpack('<HH', opraw)
    frame, kind = read_frame()
    if op == 2:  # LoadStage / Hello
        if MODE == 'network':
            probe_sandbox()
        write_frame(frame)
        continue
    if MODE == 'b_reject_reserve' and STAGE == 'b' and op == 3:
        error_reply()
        continue
    if MODE == 'b_reject_reserve' and STAGE == 'b' and op == 8:
        error_reply()
        continue
    if op in (3, 8):  # ReserveKv / FreeSession echo
        write_frame(frame)
        continue
    if op == 7:  # RewindKv is KV frame echo, metadata is returned to supervisor
        write_frame(frame)
        continue
    assert op == 4, op
    if MODE == 'error':
        error_reply(); continue
    if MODE == 'b_reject_forward' and STAGE == 'b':
        error_reply(); continue
    if MODE == 'b_close_forward' and STAGE == 'b':
        os.close(0); time.sleep(2); continue
    if MODE == 'hang':
        time.sleep(10)
    if MODE == 'huge':
        os.write(0, struct.pack('<4sHHI', b'PU01', 1, 4, 0xFFFFFFFF) + b'\0' * 5)
        time.sleep(10); continue
    # Build a well-formed ForwardResp from the ForwardReq.
    meta = struct.unpack_from('<16sQIHIQ', frame, 12)
    cut = 12 + 42
    anchor = bytes(frame[cut + 1:cut + 33])
    b, n, w = struct.unpack_from('<3I', frame, cut + 37)
    data_start = cut + 33 + 96
    start, end = json.load(open(os.path.join(ROOT, 'stage.json')))['layer_start'], \
                 json.load(open(os.path.join(ROOT, 'stage.json')))['layer_end']
    pos = meta[4]
    out_anchor = anchor
    for p in range(pos, pos + n):
        out_anchor = advance(out_anchor, p, start, end)
    frame[cut + 1:cut + 33] = out_anchor
    if MODE == 'bad_anchor':
        frame[cut + 1] ^= 1
    if MODE == 'nan':
        struct.pack_into('<I', frame, data_start, 0x7FC00000)
    if MODE == 'bad_meta':
        frame[12 + 16] ^= 1
    if MODE == 'trailing':
        frame.append(0)
        struct.pack_into('<I', frame, 8, len(frame) - 12)
    write_frame(frame, 4)
"#;

fn worker_script(mode: &str, escape: &Path) -> String {
    WORKER_SCRIPT
        .replace("@MODE@", &format!("{mode:?}"))
        .replace("@ESCAPE@", &format!("{:?}", escape.to_str().unwrap()))
}

fn python3() -> (PathBuf, PathBuf) {
    let py = std::env::var_os("PYTHON")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("python3"));
    let out = Command::new(&py)
        .args([
            "-c",
            "import sys,sysconfig;print(sys.executable);print(sysconfig.get_path('purelib'))",
        ])
        .output()
        .expect("python3 available for IPC integration test");
    assert!(out.status.success());
    let text = String::from_utf8(out.stdout).unwrap();
    let mut lines = text.lines();
    (lines.next().unwrap().into(), lines.next().unwrap().into())
}

struct Harness {
    _dir: TempDir,
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    pids: Vec<u32>,
}

impl Harness {
    fn new(mode: &str) -> Self {
        let dir = tempfile::tempdir().unwrap();
        make_store(dir.path());
        let pkg = dir.path().join("fake_worker");
        fs::create_dir_all(&pkg).unwrap();
        let escape = dir.path().join("escape_probe");
        fs::write(pkg.join("worker.py"), worker_script(mode, &escape)).unwrap();
        let (python, site) = python3();
        let manifest = dir.path().join("store/manifest.json");
        let config = dir.path().join("hf/config.json");
        let out = spawn_supervisor(&manifest, &config, &pkg, &python, &site);
        let mut harness = Self {
            _dir: dir,
            child: out.0,
            stdin: out.1,
            stdout: BufReader::new(out.2),
            pids: Vec::new(),
        };
        let mut line = String::new();
        harness.stdout.read_line(&mut line).unwrap();
        if line.is_empty() {
            let _ = harness.child.kill();
            let mut err = String::new();
            let _ = harness
                .child
                .stderr
                .take()
                .unwrap()
                .read_to_string(&mut err);
            panic!("no readiness line: stderr={err:?}");
        }
        let ready: serde_json::Value = serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("no readiness line ({e}): {line:?}"));
        harness.pids = ready["pids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_u64().unwrap() as u32)
            .collect();
        assert_eq!(harness.pids.len(), 2);
        harness
    }

    fn rpc(&mut self, version: u16, op: u16, frame: &Frame) -> (Reply, [u8; 3]) {
        let bytes = frame.encode().unwrap();
        self.stdin.write_all(&version.to_le_bytes()).unwrap();
        self.stdin.write_all(&op.to_le_bytes()).unwrap();
        self.stdin.write_all(&bytes).unwrap();
        self.stdin.flush().unwrap();
        self.read_reply()
    }

    fn read_reply(&mut self) -> (Reply, [u8; 3]) {
        let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
        let reply = Frame::read_from(&mut self.stdout, &quota).unwrap();
        let reply = reply_of(&reply);
        let mut receipt = [0u8; 3];
        self.stdout.read_exact(&mut receipt).unwrap();
        (reply, receipt)
    }

    fn close_and_wait(mut self) -> std::process::ExitStatus {
        let _ = self.stdin.write_all(&[]);
        drop(self.stdin);
        let status = self.child.wait().unwrap();
        for pid in &self.pids {
            assert!(
                !Path::new(&format!("/proc/{pid}")).exists(),
                "worker {pid} leaked after supervisor exit"
            );
        }
        status
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Reply {
    Error(u16),
    Hello,
    Reserve(u32),
    Cancel,
    Forward([u8; 32]),
    Other,
}

fn reply_of(frame: &Frame) -> Reply {
    match frame {
        Frame::Error { code } => Reply::Error(*code),
        Frame::Hello { .. } => Reply::Hello,
        Frame::ReserveKv { max_tokens, .. } => Reply::Reserve(*max_tokens),
        Frame::Cancel { .. } => Reply::Cancel,
        Frame::ForwardResp { cut, .. } => Reply::Forward(cut.kv_anchor),
        _ => Reply::Other,
    }
}

fn spawn_supervisor(
    manifest: &Path,
    config: &Path,
    pkg: &Path,
    python: &Path,
    site: &Path,
) -> (Child, ChildStdin, ChildStdout) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_pu-supervisor"))
        .arg(manifest)
        .arg(config)
        .arg("1")
        .arg(python)
        .arg(pkg)
        .arg(site)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    (child, stdin, stdout)
}

fn forward_cut(hidden: Vec<u8>, positions: Vec<u8>, anchor: [u8; 32]) -> Cut {
    Cut {
        hidden_states: TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, WIDTH],
            data: hidden,
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: positions,
        },
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        kv_anchor: anchor,
        logits_out: None,
    }
}

fn valid_forward(meta: SessionMeta, pos: u32) -> Frame {
    Frame::ForwardReq {
        meta: meta_with_pos(meta, pos),
        cut: forward_cut(vec![0; 32], pos.to_le_bytes().to_vec(), [0; 32]),
    }
}

fn meta_with_pos(m: SessionMeta, seq_pos: u32) -> SessionMeta {
    SessionMeta { seq_pos, ..m }
}

fn reserve(h: &mut Harness, m: SessionMeta, n: u32) -> (Reply, [u8; 3]) {
    h.rpc(
        1,
        3,
        &Frame::ReserveKv {
            meta: m,
            max_tokens: n,
        },
    )
}

fn expect_error(frame: &Reply, code: u16) {
    assert!(
        matches!(frame, Reply::Error(c) if *c == code),
        "expected error code {code}, got {frame:?}"
    );
}

#[test]
fn rt18_semantic_rejections_never_mutate_kv_or_accept_optional_tensors() {
    let mut h = Harness::new("ok");
    // Cap / batch / context negatives all reject before any worker reserve.
    for (batch, n) in [(0u32, 8u32), (u32::MAX, 8), (1, 0), (1, 17), (1, 100)] {
        let (r, rec) = reserve(&mut h, meta(0xA2, 7, 3, batch, 10_000), n);
        expect_error(&r, 4);
        assert_eq!(&rec[..2], &[0, 0]);
    }
    let (r, rec) = reserve(&mut h, meta(0xA1, 7, 3, 1, 10_000), 8);
    assert!(matches!(r, Reply::Reserve(8)));
    assert_eq!(&rec[..2], &[1, 0]);
    // Cursor is at position 0. Every malformed request must leave it there.
    let base = meta(0xA1, 7, 3, 0, 10_000);
    let mut nan_hidden = vec![0; 32];
    nan_hidden[..4].copy_from_slice(&0x7fc0_0000u32.to_le_bytes());
    let bad_cases: Vec<(Frame, u16)> = vec![
        (
            Frame::ForwardReq {
                meta: base,
                cut: forward_cut(nan_hidden, 0u32.to_le_bytes().to_vec(), [0; 32]),
            },
            2,
        ),
        // Wrong batch, width, non-consecutive position and stale anchor.
        (
            Frame::ForwardReq {
                meta: base,
                cut: Cut {
                    hidden_states: TensorCut {
                        dtype: DType::FP32,
                        shape: vec![2, 1, WIDTH],
                        data: vec![0; 64],
                    },
                    position_ids: TensorCut {
                        dtype: DType::Int32,
                        shape: vec![2, 1],
                        data: vec![0; 8],
                    },
                    moe_expert_ids: None,
                    moe_router_weights: None,
                    draft_mask: None,
                    kv_anchor: [0; 32],
                    logits_out: None,
                },
            },
            2,
        ),
        (
            Frame::ForwardReq {
                meta: base,
                cut: Cut {
                    hidden_states: TensorCut {
                        dtype: DType::FP32,
                        shape: vec![1, 1, 7],
                        data: vec![0; 28],
                    },
                    position_ids: TensorCut {
                        dtype: DType::Int32,
                        shape: vec![1, 1],
                        data: 0u32.to_le_bytes().to_vec(),
                    },
                    moe_expert_ids: None,
                    moe_router_weights: None,
                    draft_mask: None,
                    kv_anchor: [0; 32],
                    logits_out: None,
                },
            },
            2,
        ),
        (
            Frame::ForwardReq {
                meta: base,
                cut: forward_cut(vec![0; 32], 1u32.to_le_bytes().to_vec(), [0; 32]),
            },
            2,
        ),
        (valid_forward_with_anchor(base, [1; 32]), 3),
        // Optional logits_out must not be tolerated in a stage boundary cut.
        (
            Frame::ForwardReq {
                meta: base,
                cut: {
                    let mut c = forward_cut(vec![0; 32], 0u32.to_le_bytes().to_vec(), [0; 32]);
                    c.logits_out = Some(LogitsOut::Dense(TensorCut {
                        dtype: DType::FP32,
                        shape: vec![1, 1, 1],
                        data: vec![0; 4],
                    }));
                    c
                },
            },
            2,
        ),
        // Stale metadata variants.
        (
            valid_forward(
                SessionMeta {
                    attempt_id: 6,
                    ..base
                },
                0,
            ),
            3,
        ),
        (
            valid_forward(
                SessionMeta {
                    generation: 2,
                    ..base
                },
                0,
            ),
            3,
        ),
        (
            valid_forward(
                SessionMeta {
                    generation: 4,
                    ..base
                },
                0,
            ),
            3,
        ),
        (
            valid_forward(
                SessionMeta {
                    session_nonce: [0xB2; 16],
                    ..base
                },
                0,
            ),
            3,
        ),
        (
            valid_forward(
                SessionMeta {
                    stage_id: 1,
                    ..base
                },
                0,
            ),
            3,
        ),
        (
            valid_forward(
                SessionMeta {
                    deadline_ms: now_ms(),
                    ..base
                },
                0,
            ),
            3,
        ),
        (valid_forward(base, 1), 3),
    ];
    for (frame, code) in bad_cases {
        let (r, rec) = h.rpc(1, 4, &frame);
        expect_error(&r, code);
        assert_eq!(&rec[..2], &[1, 0], "rejection must keep session alive");
    }
    // Closed op/version/msg-type mismatches.
    let (r, rec) = h.rpc(0, 4, &valid_forward(base, 0));
    expect_error(&r, 1);
    assert_eq!(&rec[..2], &[1, 0]);
    let (r, rec) = h.rpc(1, 4, &Frame::Cancel { meta: base });
    expect_error(&r, 1);
    assert_eq!(&rec[..2], &[1, 0]);
    let (r, rec) = h.rpc(1, 2, &Frame::Hello { nonce: [0; 16] });
    expect_error(&r, 1);
    assert_eq!(&rec[..2], &[1, 0]);
    // Rewind beyond cursor rejects, equal cursor bumps generation, old gen stale.
    let (r, _) = h.rpc(
        1,
        7,
        &Frame::ReserveKv {
            meta: meta_with_pos(base, 1),
            max_tokens: 8,
        },
    );
    expect_error(&r, 3); // stale cursor
    let (r, _) = h.rpc(
        1,
        7,
        &Frame::ReserveKv {
            meta: base,
            max_tokens: 1,
        },
    );
    expect_error(&r, 2); // new_pos > current pos
    let (r, rec) = h.rpc(
        1,
        7,
        &Frame::ReserveKv {
            meta: base,
            max_tokens: 0,
        },
    );
    assert!(matches!(r, Reply::Reserve(0)));
    assert_eq!(&rec[..2], &[1, 0]);
    let (r, _) = h.rpc(1, 4, &valid_forward(base, 0));
    expect_error(&r, 3); // old generation after rewind
    let (r, _) = h.rpc(1, 8, &Frame::Cancel { meta: base });
    expect_error(&r, 3);
    let (r, rec) = h.rpc(
        1,
        8,
        &Frame::Cancel {
            meta: SessionMeta {
                generation: 4,
                ..base
            },
        },
    );
    assert!(matches!(r, Reply::Cancel));
    assert_eq!(&rec[..2], &[0, 3]);
    // Retired tuple is fenced: same pair stale, strictly greater pair accepted.
    let (r, _) = reserve(&mut h, meta(0xA1, 7, 3, 1, 10_000), 8);
    expect_error(&r, 3);
    let (r, _) = reserve(&mut h, meta(0xA1, 6, 4, 1, 10_000), 8);
    expect_error(&r, 3);
    let (r, rec) = reserve(&mut h, meta(0xA1, 8, 4, 1, 10_000), 8);
    assert!(matches!(r, Reply::Reserve(_)));
    assert_eq!(&rec[..2], &[1, 0]);
    let status = h.close_and_wait();
    assert!(status.success());
}

fn valid_forward_with_anchor(meta: SessionMeta, anchor: [u8; 32]) -> Frame {
    Frame::ForwardReq {
        meta,
        cut: forward_cut(vec![0; 32], 0u32.to_le_bytes().to_vec(), anchor),
    }
}

#[test]
fn rt18_poisoned_or_dishonest_worker_reply_fails_closed_and_reaps() {
    for (mode, expected) in [
        ("nan", 5u16),
        ("bad_anchor", 5),
        ("bad_meta", 5),
        ("trailing", 5),
        ("huge", 5),
        ("error", 5),
        ("b_reject_forward", 5),
        ("b_close_forward", 5),
    ] {
        let mut h = Harness::new(mode);
        let m = meta(0xB1, 1, 0, 0, 10_000);
        let (r, rec) = reserve(&mut h, SessionMeta { seq_pos: 1, ..m }, 8);
        assert!(matches!(r, Reply::Reserve(_)), "mode {mode}: {r:?}");
        assert_eq!(&rec[..2], &[1, 0]);
        let (r, rec) = h.rpc(1, 4, &valid_forward(m, 0));
        expect_error(&r, expected);
        assert_eq!(rec[0], 0, "mode {mode}: active session leaked");
        assert_eq!(rec[2], 0, "mode {mode}: worker reservation leaked");
        if mode == "b_reject_forward" {
            assert_eq!(rec[1], 3, "both live stages must ack FreeSession");
        } else if mode == "b_close_forward" {
            assert_eq!(rec[1], 1, "only surviving A acks FreeSession");
        }
        let status = h.close_and_wait();
        assert_eq!(status.code(), Some(0), "mode {mode}");
    }
}

#[test]
fn rt18_hanging_worker_is_cancelled_at_deadline_without_hanging_supervisor() {
    let mut h = Harness::new("hang");
    let m = meta(0xC1, 1, 0, 0, 400);
    let (r, _) = reserve(&mut h, SessionMeta { seq_pos: 1, ..m }, 4);
    assert!(matches!(r, Reply::Reserve(_)));
    let started = Instant::now();
    let (r, rec) = h.rpc(1, 4, &valid_forward(m, 0));
    expect_error(&r, 5);
    assert!(started.elapsed() < Duration::from_secs(4));
    assert_eq!(rec, [0, 2, 0]);
    assert!(h.close_and_wait().success());
}

#[test]
fn rt18_partial_reserve_b_failure_frees_a_and_reports_terminal_failure() {
    let mut h = Harness::new("b_reject_reserve");
    let m = meta(0xD1, 1, 0, 0, 10_000);
    let (r, rec) = reserve(&mut h, SessionMeta { seq_pos: 1, ..m }, 8);
    expect_error(&r, 5);
    assert_eq!(rec, [0, 1, 0]);
    assert!(h.close_and_wait().success());
}

#[test]
fn rt18_python_runtime_blocks_sockets_dns_and_outside_writes() {
    let mut h = Harness::new("network");
    let m = meta(0xE1, 1, 0, 0, 10_000);
    let (r, rec) = reserve(&mut h, SessionMeta { seq_pos: 1, ..m }, 4);
    assert!(matches!(r, Reply::Reserve(_)));
    assert_eq!(&rec[..2], &[1, 0]);
    let (r, rec) = h.rpc(1, 8, &Frame::Cancel { meta: m });
    assert!(matches!(r, Reply::Cancel));
    assert_eq!(&rec[..2], &[0, 3]);
    // Worker package dir is inside the harness tempdir; escape_probe sits beside it.
    let escape = h._dir.path().join("escape_probe");
    assert!(
        !escape.exists(),
        "worker escaped scratch into {}",
        escape.display()
    );
    assert!(h.close_and_wait().success());
}

#[test]
fn rt18_oversize_and_truncated_wire_frames_exit_clean_without_reply_or_leak() {
    // Oversize ForwardReq header bound (2^32 - 1) with tiny body.
    for header in [
        {
            let mut v = b"PU01".to_vec();
            v.extend_from_slice(&1u16.to_le_bytes());
            v.extend_from_slice(&3u16.to_le_bytes());
            v.extend_from_slice(&u32::MAX.to_le_bytes());
            v.extend_from_slice(&[0u8; 5]);
            v
        },
        // Descriptor declares 64 MiB payload but stream truncates mid-descriptor.
        {
            let mut v = b"PU01".to_vec();
            v.extend_from_slice(&1u16.to_le_bytes());
            v.extend_from_slice(&3u16.to_le_bytes());
            v.extend_from_slice(&(pu_proto::MAX_LOGICAL_FRAME_BYTES as u32).to_le_bytes());
            v.extend_from_slice(&[0u8; 50]);
            v
        },
    ] {
        let mut h = Harness::new("ok");
        h.stdin.write_all(&1u16.to_le_bytes()).unwrap();
        // opcode StageFwd
        h.stdin.write_all(&4u16.to_le_bytes()).unwrap();
        h.stdin.write_all(&header).unwrap();
        h.stdin.flush().unwrap();
        drop(h.stdin);
        let status = h.child.wait().unwrap();
        assert_eq!(status.code(), Some(1));
        let mut stderr = String::new();
        h.child
            .stderr
            .take()
            .unwrap()
            .read_to_string(&mut stderr)
            .unwrap();
        assert_eq!(stderr, "ERR_SUPERVISOR\n");
        for pid in &h.pids {
            assert!(!Path::new(&format!("/proc/{pid}")).exists());
        }
    }
}

#[test]
fn rt18_nonce_table_caps_at_4096_without_eviction_and_reuse_needs_strictly_greater() {
    let mut h = Harness::new("ok");
    let nonce = |i: u32| {
        let mut n = [0u8; 16];
        n[..4].copy_from_slice(&i.to_le_bytes());
        n[4] = 0x5A;
        n
    };
    for i in 0..4096u32 {
        let n = nonce(i);
        let r_meta = SessionMeta {
            session_nonce: n,
            attempt_id: 1,
            generation: 0,
            stage_id: 0,
            seq_pos: 1,
            deadline_ms: now_ms() + 10_000,
        };
        let (r, rec) = reserve(&mut h, r_meta, 1);
        assert!(matches!(r, Reply::Reserve(1)), "reserve {i}: {r:?}");
        assert_eq!(&rec[..2], &[1, 0]);
        let free_meta = SessionMeta {
            seq_pos: 0,
            ..r_meta
        };
        let (r, rec) = h.rpc(1, 8, &Frame::Cancel { meta: free_meta });
        assert!(matches!(r, Reply::Cancel), "free {i}: {r:?}");
        assert_eq!(&rec[..2], &[0, 3]);
    }
    // 4097th distinct nonce is rejected with CAP and does not evict.
    let extra = SessionMeta {
        session_nonce: nonce(4096),
        attempt_id: 1,
        generation: 0,
        stage_id: 0,
        seq_pos: 1,
        deadline_ms: now_ms() + 10_000,
    };
    let (r, rec) = reserve(&mut h, extra, 1);
    expect_error(&r, 4);
    assert_eq!(&rec[..2], &[0, 3]); // active=0; free_acks retains last successful free mask

    // Existing nonce with equal/lower tuple still stale; strictly greater pair works.
    let stale = SessionMeta {
        session_nonce: nonce(123),
        attempt_id: 1,
        generation: 0,
        stage_id: 0,
        seq_pos: 1,
        deadline_ms: now_ms() + 10_000,
    };
    let (r, _) = reserve(&mut h, stale, 1);
    expect_error(&r, 3);
    let higher = SessionMeta {
        session_nonce: nonce(123),
        attempt_id: 0,
        generation: 1,
        stage_id: 0,
        seq_pos: 1,
        deadline_ms: now_ms() + 10_000,
    };
    let (r, rec) = reserve(&mut h, higher, 1);
    assert!(matches!(r, Reply::Reserve(1)));
    assert_eq!(&rec[..2], &[1, 0]);
    let free = SessionMeta {
        session_nonce: nonce(123),
        attempt_id: 0,
        generation: 1,
        stage_id: 0,
        seq_pos: 0,
        deadline_ms: now_ms() + 10_000,
    };
    let (r, rec) = h.rpc(1, 8, &Frame::Cancel { meta: free });
    assert!(matches!(r, Reply::Cancel));
    assert_eq!(&rec[..2], &[0, 3]);
    assert!(h.close_and_wait().success());
}

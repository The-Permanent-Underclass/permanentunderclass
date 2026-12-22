//! Permanent adversarial red-team regressions for issue #22 (`pu-sandbox`).
//! Each test compiles `tests/redteam/worker.c` once and drives it through the
//! real Supervisor + OS isolation, attacking framing, quota, seccomp, Landlock,
//! rlimits, process-group teardown, and S6 canary logging.

use pu_proto::{Cut, DType, Frame, SessionMeta, SessionQuota, TensorCut};
use pu_sandbox::*;
use std::{
    fs::{self, Permissions},
    io,
    os::unix::fs::{symlink, PermissionsExt},
    path::{Path, PathBuf},
    process::{self, Command},
    sync::OnceLock,
    thread,
    time::{Duration, Instant},
};
use tempfile::TempDir;

const SHARD: &[u8] = b"verified stage slice";
const MARKERS: [&[u8]; 3] = [
    b"CANARY_PROMPT_9f8a7b",
    b"CANARY_KEY_3c4d5e",
    b"CANARY_ACTIVATION_1a2b3c",
];

fn worker_bin() -> PathBuf {
    static W: OnceLock<PathBuf> = OnceLock::new();
    W.get_or_init(|| {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
        fs::create_dir_all(&dir).unwrap();
        let src = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/redteam/worker.c");
        let out = dir.join("pu_redteam_22_worker");
        let tmp = dir.join(format!("pu_redteam_22_worker.tmp.{}", process::id()));
        let mut ok = false;
        for cc in ["cc", "gcc", "clang"] {
            if let Ok(s) = Command::new(cc)
                .args(["-O2", "-pthread", "-std=gnu11", "-o"])
                .arg(&tmp)
                .arg(&src)
                .status()
            {
                if s.success() {
                    ok = true;
                    break;
                }
            }
        }
        assert!(ok, "C compiler required for redteam worker");
        fs::rename(&tmp, &out).unwrap();
        fs::set_permissions(&out, Permissions::from_mode(0o755)).unwrap();
        out.canonicalize().unwrap()
    })
    .clone()
}

struct Fx {
    base: TempDir,
    root: PathBuf,
    cfg: SandboxConfig,
    sup: Supervisor,
}

impl Fx {
    fn new() -> Self {
        let base = tempfile::tempdir().unwrap();
        let root = base.path().canonicalize().unwrap();
        for name in ["shards", "other"] {
            let dir = root.join(name);
            fs::create_dir(&dir).unwrap();
            fs::write(dir.join("weights"), SHARD).unwrap();
        }
        let mut cfg = SandboxConfig::new(worker_bin(), root.join("scratch"));
        cfg.ro_shard_dirs = vec![root.join("shards"), root.join("other")];
        cfg.max_rss_bytes = 64 << 20;
        cfg.max_cpu_secs = 5;
        cfg.max_wall_ms = 3000;
        cfg.max_open_fds = 128;
        cfg.max_procs = 512;
        Self {
            base,
            root,
            cfg,
            sup: Supervisor::default(),
        }
    }
    fn spawn(&self) -> SandboxedWorker {
        self.spawn_with(|_| {})
    }
    fn spawn_with(&self, f: impl FnOnce(&mut SandboxConfig)) -> SandboxedWorker {
        let mut cfg = self.cfg.clone();
        f(&mut cfg);
        self.sup.spawn(cfg).unwrap()
    }
    fn clean(&self, pid: u32) {
        assert_eq!(self.sup.active_reservations(), 0);
        assert_eq!(self.sup.active_sessions(), 0);
        assert!(!self.cfg.scratch_dir.exists());
        gone(pid as i32);
        gone(-(pid as i32));
    }
}

fn gone(pid: i32) {
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "pid {pid} survived");
    assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
}

fn mk(mode: u8, args: &[u8]) -> [u8; 16] {
    let mut n = [0u8; 16];
    n[0] = mode;
    for (i, b) in args.iter().enumerate() {
        if i + 1 < 16 {
            n[i + 1] = *b;
        }
    }
    n
}

fn hello_raw(w: &mut SandboxedWorker, nonce: [u8; 16]) -> Result<[u8; 16], SandboxError> {
    let q = SessionQuota::new(16);
    let reply = w.exchange(1, Opcode::Hello as u16, &Frame::Hello { nonce }, &q)?;
    let out = match *reply {
        Frame::Hello { nonce: n } => n,
        _ => panic!("expected Hello"),
    };
    drop(reply);
    assert_eq!(q.remaining_bytes(), 16);
    Ok(out)
}
fn hello(w: &mut SandboxedWorker, nonce: [u8; 16]) -> [u8; 16] {
    let got = hello_raw(w, nonce).unwrap();
    assert_eq!(got, nonce);
    got
}

fn meta(nonce: [u8; 16]) -> SessionMeta {
    SessionMeta {
        session_nonce: nonce,
        attempt_id: 19,
        generation: 3,
        stage_id: 2,
        seq_pos: 0,
        deadline_ms: u64::MAX,
    }
}

fn forward_req(m: SessionMeta) -> Frame {
    let hidden = TensorCut {
        dtype: DType::FP32,
        shape: vec![1, 1, 4],
        data: vec![0; 16],
    };
    let pos = TensorCut {
        dtype: DType::Int32,
        shape: vec![1, 1],
        data: vec![0; 4],
    };
    Frame::ForwardReq {
        meta: m,
        cut: Cut {
            hidden_states: hidden,
            position_ids: pos,
            moe_expert_ids: None,
            moe_router_weights: None,
            draft_mask: None,
            kv_anchor: [0; 32],
            logits_out: None,
        },
    }
}

fn reserve_kv(m: SessionMeta) -> Frame {
    Frame::ReserveKv {
        meta: m,
        max_tokens: 4096,
    }
}

fn log_tail(sup: &Supervisor) -> String {
    let ev = sup.logger.events();
    format!("{ev:?} {:?}", ev.last())
}
fn rtag<T>(r: &Result<T, SandboxError>) -> String {
    match r {
        Ok(_) => "Ok".into(),
        Err(e) => format!("Err({e:?})"),
    }
}

// ---------------------------------------------------------------------------
// 1. Malformed / truncated / hostile wire replies, quota restoration, and
//    request-encode rejection without poisoning a live worker.
// ---------------------------------------------------------------------------
#[test]
fn rt_hostile_frames_quota_and_cut_fuzz() {
    // base, (sub,var), request builder, expected result tag
    enum Req {
        Hello,
        Reserve,
        Stage,
    }
    enum Want {
        WorkerFailed,
        InvalidFrame,
    }
    let cases: &[(u8, u8, Req, Want)] = &[
        (0, 0, Req::Hello, Want::WorkerFailed), // truncated 5-byte header
        (1, 0, Req::Hello, Want::InvalidFrame), // payload_len = u32::MAX
        (2, 0, Req::Hello, Want::InvalidFrame), // bad magic
        (2, 1, Req::Hello, Want::InvalidFrame), // bad version
        (2, 2, Req::Hello, Want::InvalidFrame), // unknown msg type
        (3, 0, Req::Hello, Want::WorkerFailed), // EOF mid-body
        (4, 0, Req::Hello, Want::InvalidFrame), // header reserves > quota
        (6, 0, Req::Reserve, Want::InvalidFrame), // meta nonce mismatch
        (7, 0, Req::Reserve, Want::InvalidFrame), // wrong reply type
        (9, 0, Req::Hello, Want::InvalidFrame), // trailing bytes
        (12, 0, Req::Stage, Want::InvalidFrame), // invalid cut flags
        (12, 1, Req::Stage, Want::InvalidFrame), // rank overflow
        (12, 2, Req::Stage, Want::InvalidFrame), // zero dim
        (12, 3, Req::Stage, Want::InvalidFrame), // dim overflow
        (12, 4, Req::Stage, Want::InvalidFrame), // data_bytes mismatch
        (12, 5, Req::Stage, Want::InvalidFrame), // bad descriptor crc
    ];
    for &(sub, var, ref req, ref want) in cases {
        let f = Fx::new();
        let mut w = f.spawn_with(|c| c.max_wall_ms = 2000);
        hello(&mut w, mk(b'M', &[sub, var]));
        let m = meta([0x41; 16]);
        let budget = if sub == 4 { 64 } else { 4096 };
        let quota = SessionQuota::new(budget);
        let exchange = match req {
            Req::Hello => w.exchange(1, Opcode::Hello as u16, &Frame::Hello { nonce: mk(b'H', &[]) }, &quota),
            Req::Reserve => w.exchange(1, Opcode::ReserveKv as u16, &reserve_kv(m), &quota),
            Req::Stage => w.exchange(1, Opcode::StageFwd as u16, &forward_req(m), &quota),
        };
        match want {
            Want::WorkerFailed => assert!(
                matches!(exchange, Err(SandboxError::WorkerFailed)),
                "sub {sub} var {var}: {}", rtag(&exchange)
            ),
            Want::InvalidFrame => assert!(
                matches!(exchange, Err(SandboxError::InvalidFrame)),
                "sub {sub} var {var}: {}", rtag(&exchange)
            ),
        }
        // Rejection permit must not leak quota on any path.
        assert_eq!(quota.remaining_bytes(), budget, "quota leaked sub {sub}");
        let _ = w.wait();
        f.clean(w.pid());
    }

    // Declared 64 MiB reply with quota 64 MiB and 1 body byte: bounded chunked
    // read, wall-killed, quota fully restored, no OOM / supervisor kill.
    {
        let f = Fx::new();
        let mut w = f.spawn_with(|c| c.max_wall_ms = 220);
        hello(&mut w, mk(b'M', &[5]));
        let t = Instant::now();
        let quota = SessionQuota::new(64 << 20);
        let m = meta([0x44; 16]);
        let r = w.exchange(1, Opcode::StageFwd as u16, &forward_req(m), &quota);
        assert!(matches!(r, Err(SandboxError::WallClockExceeded)), "{}", rtag(&r));
        assert!(t.elapsed() < Duration::from_secs(2));
        assert_eq!(quota.remaining_bytes(), 64 << 20);
        assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded));
        f.clean(w.pid());
    }

    // Valid Error reply is surfaced as data, worker then torn down cleanly.
    {
        let f = Fx::new();
        let mut w = f.spawn();
        hello(&mut w, mk(b'M', &[8]));
        let q = SessionQuota::new(16);
        let r = w
            .exchange(1, Opcode::Hello as u16, &Frame::Hello { nonce: [1; 16] }, &q)
            .unwrap();
        assert!(matches!(*r, Frame::Error { code: 7 }));
        drop(r);
        w.shutdown().unwrap();
        f.clean(w.pid());
    }

    // Pre-buffered reply: documented lack of request-id binding on Hello.
    {
        let f = Fx::new();
        let mut w = f.spawn();
        let n1 = mk(b'M', &[10]);
        assert_eq!(hello(&mut w, n1), n1);
        let n2 = mk(b'Z', &[]);
        let got = hello_raw(&mut w, n2).unwrap_or_else(|e| panic!("{e:?}"));
        assert_eq!(got, n1, "queued stale Hello frame accepted for request 2");
        w.shutdown().unwrap();
        f.clean(w.pid());
    }

    // Malformed request encode must fail before write and NOT kill worker.
    {
        let f = Fx::new();
        let mut w = f.spawn();
        let pid = w.pid();
        hello(&mut w, mk(b'C', &[]));
        let bad = Frame::ForwardReq {
            meta: meta([9; 16]),
            cut: Cut {
                hidden_states: TensorCut {
                    dtype: DType::FP32,
                    shape: vec![1, 1, 0],
                    data: vec![],
                },
                position_ids: TensorCut {
                    dtype: DType::Int32,
                    shape: vec![1, 1],
                    data: vec![0; 4],
                },
                moe_expert_ids: None,
                moe_router_weights: None,
                draft_mask: None,
                kv_anchor: [0; 32],
                logits_out: None,
            },
        };
        let q = SessionQuota::new(1024);
        assert!(matches!(
            w.exchange(1, Opcode::StageFwd as u16, &bad, &q),
            Err(SandboxError::InvalidFrame)
        ));
        assert_eq!(q.remaining_bytes(), 1024);
        assert_eq!(unsafe { libc::kill(pid as i32, 0) }, 0, "worker wrongly killed");
        assert_eq!(f.sup.active_reservations(), 1);
        // Stream still usable for a valid request.
        let n = mk(b'H', &[]);
        assert_eq!(hello(&mut w, n), n);
        let fin = mk(0xBB, &[]);
        assert_eq!(hello(&mut w, fin), fin);
        assert_eq!(w.wait(), Ok(()));
        f.clean(pid);
    }
}

// ---------------------------------------------------------------------------
// 2. S1/S10 network + DNS + seccomp default-deny catalog + fd/props hygiene.
// ---------------------------------------------------------------------------
#[test]
fn rt_network_seccomp_catalog_fds_props() {
    let f = Fx::new();
    // N0: real listener receives zero connections; every socket family denied.
    {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut w = f.spawn();
        hello(&mut w, mk(b'N', &[0, (port & 255) as u8, (port >> 8) as u8]));
        assert_eq!(
            w.exchange(
                1,
                Opcode::Hello as u16,
                &Frame::Hello { nonce: mk(b'2', &[]) },
                &SessionQuota::new(16)
            )
            .map(|r| matches!(*r, Frame::Hello { .. })),
            Ok(true)
        );
        assert_eq!(w.wait(), Ok(()));
        assert_eq!(
            listener.accept().unwrap_err().kind(),
            io::ErrorKind::WouldBlock
        );
        f.clean(w.pid());
    }
    // N1/N2/N3: syscall catalog, fd table 3..64 closed, rlimits/props/cwd.
    for sub in [1u8, 2, 3] {
        let mut w = f.spawn();
        let mut n = mk(b'N', &[sub]);
        let pp = process::id().to_le_bytes();
        n[2..6].copy_from_slice(&pp);
        hello(&mut w, n);
        let q = SessionQuota::new(16);
        let r = w.exchange(
            1,
            Opcode::Hello as u16,
            &Frame::Hello { nonce: mk(b'2', &[]) },
            &q,
        );
        assert!(
            matches!(r, Ok(ref f) if matches!(**f, Frame::Hello { .. })),
            "sub {sub}: {} tail={}",
            rtag(&r),
            log_tail(&f.sup)
        );
        assert_eq!(w.wait(), Ok(()), "sub {sub} exit={}", log_tail(&f.sup));
        f.clean(w.pid());
    }
}

// ---------------------------------------------------------------------------
// 3. S2/S10 filesystem: world-writable shard + symlinks + traversal + RO libs.
// ---------------------------------------------------------------------------
#[test]
fn rt_filesystem_landlock_world_writable_shard() {
    let f = Fx::new();
    let escape = Path::new("/tmp/redteam_escape_22");
    let _ = fs::remove_file(escape);
    let shards = f.root.join("shards");
    let other = f.root.join("other");
    fs::create_dir(shards.join("sub")).unwrap();
    fs::set_permissions(shards.join("sub"), Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(&shards, Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(shards.join("weights"), Permissions::from_mode(0o666)).unwrap();
    fs::set_permissions(&other, Permissions::from_mode(0o777)).unwrap();
    fs::set_permissions(other.join("weights"), Permissions::from_mode(0o666)).unwrap();
    symlink("/etc/passwd", shards.join("leak")).unwrap();
    symlink("../other/weights", shards.join("otherlink")).unwrap();
    symlink("/tmp", shards.join("tmplink")).unwrap();

    let mut w = f.spawn();
    hello(&mut w, mk(b'F', &[]));
    let q = SessionQuota::new(16);
    let r = w.exchange(
        1,
        Opcode::Hello as u16,
        &Frame::Hello { nonce: mk(b'2', &[]) },
        &q,
    );
    let err_tail = log_tail(&f.sup);
    assert!(
        matches!(r, Ok(ref fr) if matches!(**fr, Frame::Hello { .. })),
        "fs checks failed: {} tail={err_tail}",
        rtag(&r)
    );
    assert_eq!(w.wait(), Ok(()), "tail={}", log_tail(&f.sup));
    // Nothing mutated / created outside scratch.
    assert_eq!(fs::read(shards.join("weights")).unwrap(), SHARD);
    assert_eq!(fs::read(other.join("weights")).unwrap(), SHARD);
    assert_eq!(
        fs::metadata(shards.join("weights")).unwrap().permissions().mode() & 0o777,
        0o666
    );
    assert!(!shards.join("new").exists());
    assert!(!shards.join("sub/child").exists());
    assert!(!other.join("new").exists());
    assert!(!escape.exists());
    assert!(!f.root.join("escape_parent").exists());
    f.clean(w.pid());
}

// ---------------------------------------------------------------------------
// 4. S10 scratch create-ticket quota (64 lifetime incl O_TMPFILE/fork) + FSIZE.
// ---------------------------------------------------------------------------
#[test]
fn rt_scratch_quota_tmpfile_and_fsize() {
    let f = Fx::new();
    let mut w = f.spawn();
    hello(&mut w, mk(b'Q', &[]));
    let q = SessionQuota::new(16);
    let r = w.exchange(
        1,
        Opcode::Hello as u16,
        &Frame::Hello { nonce: mk(b'2', &[]) },
        &q,
    );
    let tail = log_tail(&f.sup);
    assert!(
        matches!(r, Ok(ref fr) if matches!(**fr, Frame::Hello { .. })),
        "quota checks failed: {} tail={tail}",
        rtag(&r)
    );
    assert_eq!(w.wait(), Ok(()), "tail={}", log_tail(&f.sup));
    f.clean(w.pid());
}

// ---------------------------------------------------------------------------
// 5. S10 memory: RLIMIT_AS/ENOMEM, W+X denied, 2-proc orphan + 3-level sums.
// ---------------------------------------------------------------------------
#[test]
fn rt_memory_rlimit_wx_and_aggregate_tree() {
    let f = Fx::new();
    // K0: direct mmap checks.
    {
        let mut w = f.spawn();
        hello(&mut w, mk(b'K', &[0]));
        let q = SessionQuota::new(16);
        let r = w.exchange(
            1,
            Opcode::Hello as u16,
            &Frame::Hello { nonce: mk(b'2', &[]) },
            &q,
        );
        let tail = log_tail(&f.sup);
        assert!(
            matches!(r, Ok(ref fr) if matches!(**fr, Frame::Hello { .. })),
            "mmap checks failed: {} tail={tail}",
            rtag(&r)
        );
        assert_eq!(w.wait(), Ok(()));
        f.clean(w.pid());
    }
    // K1: leader + reparented orphan (2x36 MiB > 64 MiB) => MemoryLimitExceeded.
    {
        let mut w = f.spawn();
        hello(&mut w, mk(b'K', &[1]));
        let n = hello_raw(
            &mut w,
            mk(b'2', &[]),
        )
        .unwrap_or_else(|e| panic!("{e:?} tail={}", log_tail(&f.sup)));
        let orphan = i32::from_le_bytes(n[1..5].try_into().unwrap());
        assert_eq!(unsafe { libc::getpgid(orphan) }, w.pid() as i32);
        assert_eq!(w.wait(), Err(SandboxError::MemoryLimitExceeded));
        if !w.isolation_status().cgroup_v2_applied {
            let ev = *f.sup.logger.events().last().unwrap();
            assert!(ev.rss_bytes > f.cfg.max_rss_bytes, "{}", ev.rss_bytes);
        }
        gone(orphan);
        f.clean(w.pid());
    }
    // K2: leader + child + grandchild (3x24 MiB = 72 MiB) => watchdog sum.
    {
        let mut w = f.spawn();
        hello(&mut w, mk(b'K', &[2]));
        let n = hello_raw(&mut w, mk(b'2', &[])).unwrap();
        let gc = i32::from_le_bytes(n[1..5].try_into().unwrap());
        let ch = i32::from_le_bytes(n[5..9].try_into().unwrap());
        assert_eq!(unsafe { libc::getpgid(gc) }, w.pid() as i32);
        assert_eq!(unsafe { libc::getpgid(ch) }, w.pid() as i32);
        assert_eq!(w.wait(), Err(SandboxError::MemoryLimitExceeded));
        if !w.isolation_status().cgroup_v2_applied {
            let ev = *f.sup.logger.events().last().unwrap();
            assert!(ev.rss_bytes > f.cfg.max_rss_bytes, "{}", ev.rss_bytes);
        }
        gone(gc);
        gone(ch);
        f.clean(w.pid());
    }
}

// ---------------------------------------------------------------------------
// 6. S10 teardown: 3-level tree (6 descendants) + fork storm race scan.
// ---------------------------------------------------------------------------
fn read_pids(path: &Path) -> Vec<i32> {
    let b = fs::read(path).unwrap();
    let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    assert_eq!(b.len(), 4 + 4 * n);
    (0..n)
        .map(|i| i32::from_le_bytes(b[4 + 4 * i..8 + 4 * i].try_into().unwrap()))
        .collect()
}

fn procs_in_pgrp(pgid: i32) -> Vec<i32> {
    let mut v = Vec::new();
    for e in fs::read_dir("/proc").unwrap().flatten() {
        let Some(pid) = e.file_name().to_str().and_then(|s| s.parse::<i32>().ok()) else {
            continue;
        };
        let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) else {
            continue;
        };
        let Some(rp) = stat.rfind(')') else { continue };
        let mut it = stat[rp + 1..].split_whitespace();
        let _state = it.next();
        let _ppid = it.next();
        if it.next().and_then(|s| s.parse::<i32>().ok()) == Some(pgid) {
            v.push(pid);
        }
    }
    v
}

#[test]
fn rt_teardown_tree_and_fork_storm() {
    for kind in 0u8..3 {
        let mut f = Fx::new();
        f.cfg.max_wall_ms = if kind == 0 { 600 } else { 3000 };
        let mut w = f.spawn();
        let pid = w.pid();
        hello(&mut w, mk(b'T', &[kind]));
        let q = SessionQuota::new(16);
        let r = w.exchange(
            1,
            Opcode::Hello as u16,
            &Frame::Hello { nonce: mk(b'2', &[]) },
            &q,
        );
        assert!(matches!(r, Ok(_)), "kind {kind}: {}", rtag(&r));
        let pids = read_pids(&f.cfg.scratch_dir.join("pids"));
        assert_eq!(pids.len(), 6);
        for p in &pids {
            assert_eq!(unsafe { libc::getpgid(*p) }, pid as i32);
            assert!((*p) > 0);
        }
        match kind {
            0 => assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded)),
            1 => drop(w),
            _ => assert_eq!(w.cancel(), Ok(())),
        }
        for p in pids {
            gone(p);
        }
        f.clean(pid);
    }
    // Fork-storm at kill time: no survivor missed by a single kill(-pgid).
    let mut f = Fx::new();
    f.cfg.max_wall_ms = 200;
    f.cfg.max_rss_bytes = 1 << 30;
    let mut w = f.spawn();
    let pid = w.pid();
    hello(&mut w, mk(b'T', &[3]));
    assert!(hello_raw(&mut w, mk(b'2', &[])).is_ok());
    let t = Instant::now();
    assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded));
    assert!(t.elapsed() < Duration::from_millis(1800), "{:?}", t.elapsed());
    let left = procs_in_pgrp(pid as i32);
    assert!(left.is_empty(), "survivors in group: {left:?}");
    f.clean(pid);
}

// ---------------------------------------------------------------------------
// 7. S6 canaries across stdout/stderr/scratch/request/log-hash + crash/kill.
// ---------------------------------------------------------------------------
#[test]
fn rt_canary_s6_logs_normal_cancel_abort_kill() {
    for crash in 0u8..3 {
        let f = Fx::new();
        let mut w = f.spawn();
        hello(&mut w, mk(b'C', &[]));
        for marker in MARKERS {
            for chunk in marker.chunks(16) {
                let mut nonce = [0u8; 16];
                nonce[..chunk.len()].copy_from_slice(chunk);
                hello(&mut w, nonce);
            }
        }
        // Full-session-meta path: nonce goes through Dispatch log hash.
        let mut sn = [0u8; 16];
        sn.copy_from_slice(&MARKERS[0][..16]);
        let req = reserve_kv(meta(sn));
        let q = SessionQuota::new(46);
        let r = w.exchange(1, Opcode::ReserveKv as u16, &req, &q);
        assert!(matches!(r, Ok(_)), "{}", rtag(&r));
        drop(r);
        // Final frame: 0xAA = hold for external signal, 0xBB = exit normal.
        let fin = if crash == 0 { mk(0xBB, &[]) } else { mk(0xAA, &[]) };
        hello(&mut w, fin);
        let result = match crash {
            0 => w.wait(),
            1 => {
                thread::sleep(Duration::from_millis(20));
                assert_eq!(unsafe { libc::kill(w.pid() as i32, libc::SIGABRT) }, 0);
                w.wait()
            }
            _ => {
                thread::sleep(Duration::from_millis(20));
                assert_eq!(unsafe { libc::kill(w.pid() as i32, libc::SIGKILL) }, 0);
                w.wait()
            }
        };
        match crash {
            0 => assert_eq!(result, Ok(())),
            1 => {
                assert_eq!(result, Err(SandboxError::WorkerFailed));
                let ev = *f.sup.logger.events().last().unwrap();
                assert_eq!(ev.signal, Some(libc::SIGABRT));
            }
            _ => {
                assert_eq!(result, Err(SandboxError::WorkerFailed));
                let ev = *f.sup.logger.events().last().unwrap();
                assert_eq!(ev.signal, Some(libc::SIGKILL));
            }
        }
        let events = f.sup.logger.events();
        assert!(events.last().unwrap().stderr_bytes > 4096);
        let surface = format!(
            "{events:?} {result:?} {} {:?}",
            result.err().map(|e| e.to_string()).unwrap_or_default(),
            w.isolation_status()
        );
        for marker in MARKERS {
            assert!(
                !surface.contains(std::str::from_utf8(marker).unwrap()),
                "canary leaked: {surface}"
            );
        }
        f.clean(w.pid());
    }
}

// ---------------------------------------------------------------------------
// 8. Blocked write + delayed reply past wall deadline; late reply never wins.
// ---------------------------------------------------------------------------
#[test]
fn rt_blocked_write_and_delayed_reply_deadline() {
    // W: supervisor writes ~1.2 MB request to a worker that never reads.
    {
        let f = Fx::new();
        let mut w = f.spawn_with(|c| c.max_wall_ms = 180);
        hello(&mut w, mk(b'W', &[]));
        let hidden = TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 300_000],
            data: vec![0x5a; 1_200_000],
        };
        let pos = TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: vec![0; 4],
        };
        let big = Frame::ForwardReq {
            meta: meta([0x12; 16]),
            cut: Cut {
                hidden_states: hidden,
                position_ids: pos,
                moe_expert_ids: None,
                moe_router_weights: None,
                draft_mask: None,
                kv_anchor: [0; 32],
                logits_out: None,
            },
        };
        let q = SessionQuota::new(2 << 20);
        let t = Instant::now();
        let r = w.exchange(1, Opcode::StageFwd as u16, &big, &q);
        assert!(matches!(r, Err(SandboxError::WallClockExceeded)), "{}", rtag(&r));
        assert!(t.elapsed() < Duration::from_secs(2));
        assert_eq!(q.remaining_bytes(), 2 << 20);
        assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded));
        f.clean(w.pid());
    }
    // D: reply arrives after wall deadline => WallClock, never Ok.
    for delay in [150u8, 255] {
        let f = Fx::new();
        let mut w = f.spawn_with(|c| c.max_wall_ms = 90);
        hello(&mut w, mk(b'D', &[delay]));
        let n = mk(b'2', &[]);
        let q = SessionQuota::new(16);
        let t = Instant::now();
        let r = w.exchange(1, Opcode::Hello as u16, &Frame::Hello { nonce: n }, &q);
        assert!(matches!(r, Err(SandboxError::WallClockExceeded)), "{}", rtag(&r));
        assert!(t.elapsed() < Duration::from_secs(1));
        assert_eq!(q.remaining_bytes(), 16);
        assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded));
        f.clean(w.pid());
    }
}

// ---------------------------------------------------------------------------
// 9. Concurrency: mixed cancel/drop/wall/shutdown with shared Supervisor.
// ---------------------------------------------------------------------------
#[test]
fn rt_concurrent_mixed_lifecycle() {
    let f = Fx::new();
    let mut workers = Vec::new();
    for i in 0..5u32 {
        let mut cfg = f.cfg.clone();
        cfg.scratch_dir = f.root.join(format!("scratch{i}"));
        if i == 2 {
            cfg.max_wall_ms = 150;
        }
        let mut w = f.sup.spawn(cfg).unwrap();
        hello(&mut w, mk(b'B', &[]));
        workers.push(w);
    }
    assert_eq!(f.sup.active_reservations(), 5);
    let pids: Vec<u32> = workers.iter().map(|w| w.pid()).collect();
    let mut ws = workers.into_iter();
    // 0: cancel from another thread while main blocks in wait().
    let mut w0 = ws.next().unwrap();
    let c0 = w0.cancellation();
    let t = thread::spawn(move || {
        thread::sleep(Duration::from_millis(25));
        c0.cancel();
    });
    assert_eq!(w0.wait(), Ok(()));
    t.join().unwrap();
    // 1: RAII Drop teardown.
    let w1 = ws.next().unwrap();
    drop(w1);
    // 2: wall deadline.
    let mut w2 = ws.next().unwrap();
    assert_eq!(w2.wait(), Err(SandboxError::WallClockExceeded));
    // 3: explicit cancel.
    let mut w3 = ws.next().unwrap();
    assert_eq!(w3.cancel(), Ok(()));
    // 4: shutdown + double wait/cancel idempotent.
    let mut w4 = ws.next().unwrap();
    assert_eq!(w4.shutdown(), Ok(()));
    assert_eq!(w4.cancel(), Ok(()));
    assert_eq!(w4.wait(), Ok(()));
    assert_eq!(f.sup.active_reservations(), 0);
    assert_eq!(f.sup.active_sessions(), 0);
    for pid in pids {
        gone(pid as i32);
    }
    for i in 0..5 {
        assert!(!f.root.join(format!("scratch{i}")).exists());
    }
    let _ = &f.base;
}

// ---------------------------------------------------------------------------
// 10. Policy/path edge cases: never touch pre-existing scratch, reject /proc
//     shard, symlink alias, scratch-inside-shard, huge limits, no leak.
// ---------------------------------------------------------------------------
#[test]
fn rt_policy_edges_fail_closed() {
    let f = Fx::new();
    // Pre-existing scratch must be rejected and left untouched.
    let stale = f.root.join("existing_scratch");
    fs::create_dir(&stale).unwrap();
    fs::write(stale.join("sentinel"), b"keep").unwrap();
    let mut cfg = f.cfg.clone();
    cfg.scratch_dir = stale.clone();
    assert!(f.sup.spawn(cfg).is_err());
    assert_eq!(fs::read(stale.join("sentinel")).unwrap(), b"keep");
    assert_eq!(f.sup.active_reservations(), 0);

    // /proc as shard rejected at prepare (Landlock fail-closed), scratch cleaned.
    let mut cfg = f.cfg.clone();
    cfg.ro_shard_dirs = vec![PathBuf::from("/proc")];
    assert!(f.sup.spawn(cfg).is_err());
    assert_eq!(f.sup.active_reservations(), 0);
    assert!(!f.cfg.scratch_dir.exists());

    // Scratch inside shard rejected by validate.
    let mut cfg = f.cfg.clone();
    cfg.scratch_dir = f.root.join("shards/scratch");
    assert_eq!(f.sup.spawn(cfg).err(), Some(SandboxError::InvalidPath));

    // Symlink alias for scratch rejected.
    let alias = f.root.join("alias");
    symlink(&f.root, &alias).unwrap();
    let mut cfg = f.cfg.clone();
    cfg.scratch_dir = alias.join("scratch_alias");
    assert_eq!(f.sup.spawn(cfg).err(), Some(SandboxError::InvalidPath));

    // Huge limits / zero / deny_network false / unknown opset rejected.
    for mutate in [
        (|c: &mut SandboxConfig| c.max_rss_bytes = i64::MAX as u64 + 1) as fn(&mut SandboxConfig),
        |c| c.max_wall_ms = 0,
        |c| c.max_procs = 0,
        |c| c.max_open_fds = 3,
        |c| c.deny_network = false,
        |c| c.disable_core_dumps = false,
        |c| c.allowed_opcodes = ClosedOpSet::NONE,
    ] {
        let mut cfg = f.cfg.clone();
        mutate(&mut cfg);
        assert_eq!(f.sup.spawn(cfg).err(), Some(SandboxError::InvalidPolicy));
    }
    // Opcode set partial enforcement: allowed Hello only, ReserveKv rejected
    // before touching the wire, worker stays alive and usable.
    let mut cfg = f.cfg.clone();
    cfg.allowed_opcodes = ClosedOpSet::NONE.with(Opcode::Hello);
    let mut w = f.sup.spawn(cfg).unwrap();
    hello(&mut w, mk(b'C', &[]));
    let q = SessionQuota::new(46);
    assert!(matches!(
        w.exchange(1, Opcode::ReserveKv as u16, &reserve_kv(meta([1; 16])), &q),
        Err(SandboxError::UnsupportedOperation)
    ));
    assert_eq!(unsafe { libc::kill(w.pid() as i32, 0) }, 0);
    let fin = mk(0xBB, &[]);
    assert_eq!(hello(&mut w, fin), fin);
    assert_eq!(w.wait(), Ok(()));
    assert_eq!(f.sup.active_reservations(), 0);
    assert!(!f.cfg.scratch_dir.exists());
    gone(w.pid() as i32);
    gone(-(w.pid() as i32));
}

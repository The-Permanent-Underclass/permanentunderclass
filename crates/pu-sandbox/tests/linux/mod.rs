use pu_proto::{Frame, SessionQuota};
use pu_sandbox::*;
use std::{
    fs::{self, File, Permissions},
    io::{self, Read, Write},
    net::{TcpListener, TcpStream, UdpSocket},
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::fs::{symlink, PermissionsExt},
    },
    path::{Path, PathBuf},
    process, thread,
    time::{Duration, Instant},
};

const SHARD: &[u8] = b"verified stage slice";
const ESCAPE: &str = "/tmp/pu_escape_probe";
const MARKERS: [&[u8]; 3] = [
    b"CANARY_PROMPT_9f8a7b",
    b"CANARY_KEY_3c4d5e",
    b"CANARY_ACTIVATION_1a2b3c",
];

fn recv(ipc: &mut File) -> [u8; 16] {
    let mut prefix = [0; 4];
    ipc.read_exact(&mut prefix).unwrap();
    assert_eq!(prefix, [1, 0, 1, 0]);
    let quota = SessionQuota::new(16);
    let frame = Frame::read_from(ipc, &quota).unwrap();
    match *frame {
        Frame::Hello { nonce } => nonce,
        _ => panic!(),
    }
}
fn reply(ipc: &mut File, nonce: [u8; 16]) {
    ipc.write_all(&Frame::Hello { nonce }.encode().unwrap())
        .unwrap();
}
fn hang() -> ! {
    loop {
        thread::sleep(Duration::from_secs(60));
    }
}
fn reap_success(child: i32) {
    let mut status = 0;
    assert_eq!(unsafe { libc::waitpid(child, &mut status, 0) }, child);
    assert!(libc::WIFEXITED(status));
    assert_eq!(libc::WEXITSTATUS(status), 0);
}

fn denied<T>(r: io::Result<T>) {
    assert!(matches!(
        r.err().and_then(|e| e.raw_os_error()),
        Some(libc::EACCES | libc::EPERM | libc::EROFS)
    ));
}

pub fn worker() {
    let mut ipc = unsafe { File::from_raw_fd(0) };
    let root = PathBuf::from(std::env::args_os().nth(1).unwrap());
    let shard = root.join("weights");
    let mut nonce = recv(&mut ipc);
    match nonce[0] {
        b'h' => {
            assert_eq!(unsafe { libc::getsid(0) }, process::id() as i32);
            assert_eq!(unsafe { libc::getpgid(0) }, process::id() as i32);
            assert_eq!(
                unsafe { libc::prctl(libc::PR_GET_NO_NEW_PRIVS, 0, 0, 0, 0) },
                1
            );
            assert_eq!(unsafe { libc::prctl(libc::PR_GET_SECCOMP, 0, 0, 0, 0) }, 2);
            let mut signal = 0i32;
            assert_eq!(
                unsafe { libc::prctl(libc::PR_GET_PDEATHSIG, &mut signal, 0, 0, 0) },
                0
            );
            assert_eq!(signal, libc::SIGKILL);
            assert_eq!(std::env::vars_os().count(), 2);
            let inherited = i32::from_le_bytes(nonce[1..5].try_into().unwrap());
            assert_eq!(unsafe { libc::fcntl(inherited, libc::F_GETFD) }, -1);
            for (resource, expected) in [
                (libc::RLIMIT_CORE, 0),
                (libc::RLIMIT_AS, 64 << 20),
                (libc::RLIMIT_DATA, 64 << 20),
                (libc::RLIMIT_CPU, 5),
                (libc::RLIMIT_NOFILE, 128),
                (libc::RLIMIT_NPROC, 512),
            ] {
                let mut cap = libc::rlimit {
                    rlim_cur: 0,
                    rlim_max: 0,
                };
                assert_eq!(unsafe { libc::getrlimit(resource, &mut cap) }, 0);
                assert_eq!((cap.rlim_cur, cap.rlim_max), (expected, expected));
            }
            let bytes = fs::read(&shard).unwrap();
            assert_eq!(blake3::hash(&bytes), blake3::hash(SHARD));
            assert_eq!(
                fs::metadata(".").unwrap().permissions().mode() & 0o777,
                0o700
            );
            fs::write("buffer", &bytes).unwrap();
            assert_eq!(fs::read("buffer").unwrap(), SHARD);
            reply(&mut ipc, nonce);
            let mut prefix = [0; 4];
            ipc.read_exact(&mut prefix).unwrap();
            assert_eq!(prefix, [1, 0, 3, 0]);
            let quota = SessionQuota::new(46);
            let request = Frame::read_from(&mut ipc, &quota).unwrap();
            assert!(matches!(
                *request,
                Frame::ReserveKv {
                    max_tokens: 4096,
                    ..
                }
            ));
            ipc.write_all(&request.encode().unwrap()).unwrap();
            hang();
        }
        b'n' => {
            let port = u16::from_le_bytes(nonce[1..3].try_into().unwrap());
            for err in [
                TcpStream::connect(("127.0.0.1", port)).unwrap_err(),
                TcpStream::connect("1.1.1.1:80").unwrap_err(),
                UdpSocket::bind("0.0.0.0:0").unwrap_err(),
                TcpStream::connect("[::1]:443").unwrap_err(),
            ] {
                assert_eq!(err.raw_os_error(), Some(libc::EPERM));
            }
            unsafe {
                // Even reusing the launch descriptor must not allow a
                // second executable or interpreter invocation.
                let argv = [std::ptr::null::<libc::c_char>()];
                for fd in 0..128 {
                    assert_eq!(
                        libc::syscall(
                            libc::SYS_execveat,
                            fd,
                            c"/not-a-worker".as_ptr(),
                            argv.as_ptr(),
                            argv.as_ptr(),
                            0
                        ),
                        -1
                    );
                    assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::EPERM));
                }
                for ret in [
                    libc::socket(libc::AF_NETLINK, libc::SOCK_RAW, 0),
                    libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0),
                    libc::connect(0, std::ptr::null(), 0),
                    libc::bind(0, std::ptr::null(), 0),
                    libc::sendto(0, std::ptr::null(), 0, 0, std::ptr::null(), 0) as i32,
                    libc::memfd_create(c"no".as_ptr(), 0),
                    libc::setsid(),
                    libc::setpgid(0, 0),
                ] {
                    assert_eq!(ret, -1);
                }
            }
        }
        b'f' => {
            denied(fs::write(&shard, b"changed"));
            denied(fs::write(root.join("new"), b"bad"));
            denied(fs::set_permissions(&shard, Permissions::from_mode(0o600)));
            denied(fs::remove_file(&shard));
            denied(fs::write(ESCAPE, b"bad"));
            denied(fs::read("/etc/passwd"));
            denied(fs::read("/proc/self/environ"));
            denied(fs::write(
                root.parent().unwrap().join("other/weights"),
                b"changed",
            ));
            denied(fs::write(root.parent().unwrap().join("other/new"), b"bad"));
        }
        b'q' => {
            for i in 0..64 {
                fs::write(format!("s{i}"), [1]).unwrap();
            }
            assert_eq!(
                fs::write("extra", [1]).unwrap_err().raw_os_error(),
                Some(libc::EDQUOT)
            );
        }
        b'm' => {
            let address = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    128 << 20,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_ANONYMOUS | libc::MAP_PRIVATE,
                    -1,
                    0,
                )
            };
            assert_eq!(address, libc::MAP_FAILED);
            assert_eq!(
                io::Error::last_os_error().raw_os_error(),
                Some(libc::ENOMEM)
            );
            reply(&mut ipc, nonce);
            process::exit(MEMORY_LIMIT_EXIT);
        }
        b'o' => {
            let intermediate = unsafe { libc::fork() };
            assert!(intermediate >= 0);
            if intermediate == 0 {
                let orphan = unsafe { libc::fork() };
                assert!(orphan >= 0);
                if orphan != 0 {
                    fs::write("orphan", orphan.to_le_bytes()).unwrap();
                    unsafe { libc::_exit(0) };
                }
                // The donor releases us only after checking the adoption.
                assert_eq!(recv(&mut ipc), cmd(b'o'));
            } else {
                reap_success(intermediate);
                nonce[1..5].copy_from_slice(&fs::read("orphan").unwrap());
                nonce[5..9].copy_from_slice(&intermediate.to_le_bytes());
                reply(&mut ipc, nonce);
            }
            // Private, touched pages in each surviving process. Neither
            // allocation individually reaches the 64 MiB address-space cap.
            let pages = vec![0x73u8; 36 << 20];
            std::hint::black_box(&pages);
            hang();
        }
        b'j' => {
            for _ in 0..64 {
                let child = unsafe { libc::fork() };
                assert!(child >= 0);
                if child == 0 {
                    unsafe { libc::_exit(0) };
                }
                reap_success(child);
            }
        }
        b'k' => {
            fs::write("in-flight", []).unwrap();
            hang();
        }
        b'w' | b'r' => {
            let child = unsafe { libc::fork() };
            assert!(child >= 0);
            if nonce[0] == b'r' {
                let pages = vec![0x73u8; 36 << 20];
                std::hint::black_box(&pages);
                hang();
            }
            if child == 0 {
                hang();
            }
            nonce[1..5].copy_from_slice(&child.to_le_bytes());
            reply(&mut ipc, nonce);
            hang();
        }
        b'c' => {
            reply(&mut ipc, nonce);
            for marker in MARKERS {
                let mut data = Vec::new();
                let mut last = [0; 16];
                for _ in marker.chunks(16) {
                    last = recv(&mut ipc);
                    data.extend(last);
                    if data.len() < marker.len() {
                        reply(&mut ipc, last);
                    }
                }
                data.truncate(marker.len());
                assert_eq!(data, marker);
                io::stdout().write_all(&data).unwrap();
                io::stderr().write_all(&data.repeat(512)).unwrap();
                reply(&mut ipc, last);
            }
            if nonce[1] != 0 {
                hang();
            }
            return;
        }
        b'b' => hang(),
        b't' => {
            reply(&mut ipc, nonce);
            loop {
                std::hint::spin_loop();
            }
        }
        b'x' => {
            ipc.write_all(b"PU01\x01\x00\x01\x00\xff\xff\xff\xff")
                .unwrap();
            hang();
        }
        _ => panic!(),
    }
    reply(&mut ipc, nonce);
}

struct Fixture {
    base: tempfile::TempDir,
    cfg: SandboxConfig,
    supervisor: Supervisor,
}
impl Fixture {
    fn new() -> Self {
        let base = tempfile::tempdir().unwrap();
        let mut cfg = SandboxConfig::new(
            std::env::current_exe().unwrap(),
            base.path().join("scratch"),
        );
        for name in ["shards", "other"] {
            let root = base.path().join(name);
            fs::create_dir(&root).unwrap();
            let shard = root.join("weights");
            fs::write(&shard, SHARD).unwrap();
            if name == "shards" {
                fs::set_permissions(&shard, Permissions::from_mode(0o400)).unwrap();
                fs::set_permissions(&root, Permissions::from_mode(0o500)).unwrap();
            }
            cfg.ro_shard_dirs.push(root);
        }
        cfg.max_rss_bytes = 64 << 20;
        cfg.max_cpu_secs = 5;
        cfg.max_wall_ms = 4000;
        cfg.max_procs = 512;
        Self {
            base,
            cfg,
            supervisor: Supervisor::default(),
        }
    }
    fn spawn(&self) -> SandboxedWorker {
        self.supervisor.spawn(self.cfg.clone()).unwrap()
    }
    fn clean(&self, pid: u32) {
        assert_eq!(self.supervisor.active_reservations(), 0);
        assert_eq!(self.supervisor.active_sessions(), 0);
        assert!(!self.cfg.scratch_dir.exists());
        gone(pid as i32);
        gone(-(pid as i32));
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        fs::set_permissions(
            self.base.path().join("shards"),
            Permissions::from_mode(0o700),
        )
        .unwrap();
    }
}
fn gone(pid: i32) {
    assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
    assert_eq!(io::Error::last_os_error().raw_os_error(), Some(libc::ESRCH));
}
fn cmd(kind: u8) -> [u8; 16] {
    let mut n = [0; 16];
    n[0] = kind;
    n
}
fn send(worker: &mut SandboxedWorker, n: [u8; 16]) -> [u8; 16] {
    let q = SessionQuota::new(16);
    let reply = worker
        .exchange(1, Opcode::Hello as u16, &Frame::Hello { nonce: n }, &q)
        .unwrap_or_else(|e| panic!("{e}: {:?}", worker.supervisor().logger.events()));
    assert_eq!(q.remaining_bytes(), 0);
    let Frame::Hello { nonce } = *reply else {
        panic!()
    };
    drop(reply);
    assert_eq!(q.remaining_bytes(), 16);
    nonce
}

fn happy() {
    let f = Fixture::new();
    let file = File::open("/etc/passwd").unwrap();
    let fd = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD, 40) };
    assert!(fd >= 40);
    let mut w = f.spawn();
    unsafe {
        libc::close(fd);
    }
    let status = w.isolation_status();
    println!("{status:?}");
    assert!(status.rlimits_applied && status.landlock_fs_enforced && status.seccomp_net_denied);
    assert_eq!(f.supervisor.active_sessions(), 1);
    let mut n = cmd(b'h');
    n[1..5].copy_from_slice(&fd.to_le_bytes());
    assert_eq!(send(&mut w, n), n);
    assert_eq!(fs::read(f.cfg.scratch_dir.join("buffer")).unwrap(), SHARD);
    let meta = pu_proto::SessionMeta {
        session_nonce: [0xab; 16],
        attempt_id: 19,
        generation: 3,
        stage_id: 2,
        seq_pos: 0,
        deadline_ms: u64::MAX,
    };
    let request = Frame::ReserveKv {
        meta,
        max_tokens: 4096,
    };
    let quota = SessionQuota::new(46);
    let reply = w
        .exchange(OPSET_VERSION, Opcode::ReserveKv as u16, &request, &quota)
        .unwrap();
    assert!(*reply == request);
    let hash = blake3::derive_key("pu-sandbox session log v1", &meta.session_nonce);
    assert_eq!(
        f.supervisor
            .logger
            .events()
            .last()
            .unwrap()
            .session_id_hash_prefix
            .unwrap(),
        hash[..8]
    );
    w.shutdown().unwrap();
    w.cancel().unwrap();
    f.clean(w.pid());
}

fn network() {
    let f = Fixture::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut n = cmd(b'n');
    n[1..3].copy_from_slice(&listener.local_addr().unwrap().port().to_le_bytes());
    let mut w = f.spawn();
    assert_eq!(send(&mut w, n), n);
    w.wait().unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    f.clean(w.pid());
}

fn filesystem() {
    let f = Fixture::new();
    assert!(!Path::new(ESCAPE).exists());
    for &mode in b"fq" {
        let mut w = f.spawn();
        assert_eq!(send(&mut w, cmd(mode)), cmd(mode));
        w.wait().unwrap();
        f.clean(w.pid());
    }
    assert!(!Path::new(ESCAPE).exists());
    for root in &f.cfg.ro_shard_dirs {
        assert!(!root.join("new").exists());
        assert_eq!(fs::read(root.join("weights")).unwrap(), SHARD);
    }
}

fn policy() {
    let f = Fixture::new();
    let alias = f.base.path().join("alias");
    symlink(&f.cfg.worker_bin, &alias).unwrap();
    let reject = |cfg| {
        assert!(f.supervisor.spawn(cfg).is_err());
        assert_eq!(f.supervisor.active_reservations(), 0);
    };
    reject(SandboxConfig {
        deny_network: false,
        ..f.cfg.clone()
    });
    reject(SandboxConfig {
        disable_core_dumps: false,
        ..f.cfg.clone()
    });
    for p in [
        alias,
        "worker".into(),
        f.base.path().join("shards/../other/weights"),
        f.base.path().join("other/weights"),
    ] {
        reject(SandboxConfig {
            worker_bin: p,
            ..f.cfg.clone()
        });
    }
    let alias = f.base.path().join("linked");
    symlink(f.base.path(), &alias).unwrap();
    reject(SandboxConfig {
        ro_shard_dirs: vec![alias.join("shards")],
        ..f.cfg.clone()
    });
    reject(SandboxConfig {
        scratch_dir: alias.join("escape"),
        ..f.cfg.clone()
    });
    reject(SandboxConfig {
        scratch_dir: f.base.path().join("other"),
        ..f.cfg.clone()
    });
    assert_eq!(
        fs::read(f.base.path().join("other/weights")).unwrap(),
        SHARD
    );
    let bad = f.base.path().join("invalid");
    fs::write(&bad, b"not an ELF").unwrap();
    fs::set_permissions(&bad, Permissions::from_mode(0o700)).unwrap();
    reject(SandboxConfig {
        worker_bin: bad,
        ..f.cfg.clone()
    });
    assert!(!f.cfg.scratch_dir.exists());
}

fn opcodes() {
    let mut f = Fixture::new();
    f.cfg.allowed_opcodes = ClosedOpSet::NONE.with(Opcode::Hello);
    let mut w = f.spawn();
    let q = SessionQuota::new(16);
    for (version, op) in [(2, 1), (1, 2), (1, 17), (1, u16::MAX)] {
        assert!(matches!(
            w.exchange(version, op, &Frame::Hello { nonce: [0; 16] }, &q),
            Err(SandboxError::UnsupportedOperation)
        ));
    }
    for data in [b"\x80\x05pickle".as_slice(), b"exec(code)"] {
        let frame = Frame::ShardFetch {
            shard_digest: [0; 32],
            offset: 0,
            data: data.to_vec(),
        };
        assert!(matches!(
            w.exchange(1, 1, &frame, &q),
            Err(SandboxError::UnsupportedOperation)
        ));
    }
    // The first bytes the worker sees must be this valid op, then it
    // returns an oversized header with no body. Rejection must not block.
    assert!(matches!(
        w.exchange(1, 1, &Frame::Hello { nonce: cmd(b'x') }, &q),
        Err(SandboxError::InvalidFrame)
    ));
    assert_eq!(q.remaining_bytes(), 16);
    assert_eq!(w.wait(), Err(SandboxError::InvalidFrame));
    let event = *f.supervisor.logger.events().last().unwrap();
    assert_eq!(event.event_kind, EventKind::Exited);
    assert_eq!(event.err_code, Some(SandboxError::InvalidFrame));
    f.clean(w.pid());
}

fn memory() {
    for &mode in b"mr" {
        let f = Fixture::new();
        let mut w = f.spawn();
        if mode == b'm' {
            assert_eq!(send(&mut w, cmd(mode)), cmd(mode));
        } else {
            let q = SessionQuota::new(16);
            assert!(matches!(
                w.exchange(1, 1, &Frame::Hello { nonce: cmd(mode) }, &q),
                Err(SandboxError::MemoryLimitExceeded)
            ));
        }
        assert_eq!(w.wait(), Err(SandboxError::MemoryLimitExceeded));
        f.clean(w.pid());
    }
}

fn orphan_memory() {
    let f = Fixture::new();
    let mut w = f.spawn();
    let info = send(&mut w, cmd(b'o'));
    let orphan = i32::from_le_bytes(info[1..5].try_into().unwrap());
    let intermediate = i32::from_le_bytes(info[5..9].try_into().unwrap());
    gone(intermediate);
    assert_eq!(unsafe { libc::getpgid(orphan) }, w.pid() as i32);
    let status = fs::read_to_string(format!("/proc/{orphan}/status")).unwrap();
    let parent = format!("PPid:\t{}", w.pid());
    assert!(status.lines().any(|s| s == parent));
    let q = SessionQuota::new(16);
    assert!(matches!(
        w.exchange(1, 1, &Frame::Hello { nonce: cmd(b'o') }, &q),
        Err(SandboxError::MemoryLimitExceeded)
    ));
    assert_eq!(w.wait(), Err(SandboxError::MemoryLimitExceeded));
    if !w.isolation_status().cgroup_v2_applied {
        let event = *f.supervisor.logger.events().last().unwrap();
        assert!(event.rss_bytes > f.cfg.max_rss_bytes);
    }
    gone(orphan);
    f.clean(w.pid());
}

fn child_churn() {
    let f = Fixture::new();
    let mut w = f.spawn();
    assert_eq!(send(&mut w, cmd(b'j')), cmd(b'j'));
    w.wait().unwrap();
    f.clean(w.pid());
}

fn kill_during_exchange() {
    let f = Fixture::new();
    for _ in 0..8 {
        let mut w = f.spawn();
        let pid = w.pid();
        let ready = f.cfg.scratch_dir.join("in-flight");
        let killer = thread::spawn(move || {
            let start = Instant::now();
            while !ready.exists() {
                assert!(start.elapsed() < Duration::from_secs(2));
                thread::yield_now();
            }
            assert_eq!(unsafe { libc::kill(pid as i32, libc::SIGKILL) }, 0);
        });
        let q = SessionQuota::new(16);
        let result = w.exchange(1, 1, &Frame::Hello { nonce: cmd(b'k') }, &q);
        killer.join().unwrap();
        assert!(matches!(result, Err(SandboxError::WorkerFailed)));
        assert_eq!(w.wait(), Err(SandboxError::WorkerFailed));
        let event = *f.supervisor.logger.events().last().unwrap();
        assert_eq!(event.event_kind, EventKind::Exited);
        assert_eq!(event.signal, Some(libc::SIGKILL));
        assert_eq!(event.err_code, Some(SandboxError::WorkerFailed));
        f.clean(pid);
    }
}

fn late_cancel() {
    let f = Fixture::new();
    let mut w = f.spawn();
    let pid = w.pid();
    // Observe the exit without reaping. The monitor may also have seen it
    // and won the wait; neither ordering permits cancel to mask SIGKILL.
    unsafe {
        assert_eq!(libc::kill(pid as i32, libc::SIGKILL), 0);
        let mut info = std::mem::zeroed();
        if libc::waitid(libc::P_PID, pid, &mut info, libc::WEXITED | libc::WNOWAIT) < 0 {
            assert_eq!(
                io::Error::last_os_error().raw_os_error(),
                Some(libc::ECHILD)
            );
        } else {
            assert_eq!(info.si_pid(), pid as i32);
        }
    }
    assert_eq!(w.cancel(), Err(SandboxError::WorkerFailed));
    let event = *f.supervisor.logger.events().last().unwrap();
    assert_eq!(event.event_kind, EventKind::Exited);
    assert_eq!(event.err_code, Some(SandboxError::WorkerFailed));
    f.clean(pid);
}

fn cpu() {
    let mut f = Fixture::new();
    f.cfg.max_cpu_secs = 1;
    f.cfg.max_wall_ms = 10_000;
    let mut w = f.spawn();
    assert_eq!(send(&mut w, cmd(b't')), cmd(b't'));
    assert_eq!(w.wait(), Err(SandboxError::CpuLimitExceeded));
    f.clean(w.pid());
}

fn teardown() {
    for mode in [0, 1, 2] {
        let mut f = Fixture::new();
        f.cfg.max_wall_ms = 350;
        let mut w = f.spawn();
        let pid = w.pid();
        let n = send(&mut w, cmd(b'w'));
        let grandchild = i32::from_le_bytes(n[1..5].try_into().unwrap());
        assert_eq!(unsafe { libc::getpgid(grandchild) }, pid as i32);
        match mode {
            0 => {
                let start = Instant::now();
                while f.supervisor.active_sessions() != 0
                    && start.elapsed() < Duration::from_secs(2)
                {
                    thread::sleep(Duration::from_millis(5));
                }
                f.clean(pid);
                assert_eq!(w.wait(), Err(SandboxError::WallClockExceeded));
            }
            1 => drop(w),
            _ => w.cancel().unwrap(),
        }
        gone(grandchild);
        f.clean(pid);
    }
}

fn canaries() {
    let f = Fixture::new();
    for mode in 0..3 {
        let mut w = f.spawn();
        let mut n = cmd(b'c');
        n[1] = mode;
        assert_eq!(send(&mut w, n), n);
        for marker in MARKERS {
            for chunk in marker.chunks(16) {
                let mut block = [0; 16];
                block[..chunk.len()].copy_from_slice(chunk);
                assert_eq!(send(&mut w, block), block);
            }
        }
        let result = match mode {
            0 => w.wait(),
            1 => w.cancel(),
            _ => {
                assert_eq!(unsafe { libc::kill(w.pid() as i32, libc::SIGKILL) }, 0);
                w.wait()
            }
        };
        if mode == 2 {
            assert_eq!(result, Err(SandboxError::WorkerFailed));
        } else {
            result.unwrap();
        }
        let logs = f.supervisor.logger.events();
        assert!(logs.last().unwrap().stderr_bytes > 4096);
        let output = format!(
            "{logs:?} {result:?} {}",
            result.err().map(|e| e.to_string()).unwrap_or_default()
        );
        for marker in MARKERS {
            assert!(!output.contains(std::str::from_utf8(marker).unwrap()));
        }
        f.clean(w.pid());
    }
}

fn concurrent_cancel() {
    let f = Fixture::new();
    let mut w = f.spawn();
    let mut sibling = f
        .supervisor
        .spawn(SandboxConfig {
            scratch_dir: f.base.path().join("second"),
            ..f.cfg.clone()
        })
        .unwrap();
    assert_eq!(f.supervisor.active_reservations(), 2);
    let cancel = w.cancellation();
    let pid = w.pid();
    let task = thread::spawn(move || {
        let q = SessionQuota::new(16);
        assert!(w
            .exchange(1, 1, &Frame::Hello { nonce: cmd(b'b') }, &q)
            .is_err());
        w.wait().unwrap();
    });
    let start = Instant::now();
    while !f
        .supervisor
        .logger
        .events()
        .iter()
        .any(|event| event.event_kind == EventKind::Dispatch)
    {
        assert!(start.elapsed() < Duration::from_secs(2));
        thread::yield_now();
    }
    cancel.cancel();
    task.join().unwrap();
    assert!(start.elapsed() < Duration::from_secs(2));
    assert_eq!(f.supervisor.active_reservations(), 1);
    let event = *f.supervisor.logger.events().last().unwrap();
    assert_eq!(event.event_kind, EventKind::Cancelled);
    assert_eq!(event.signal, Some(libc::SIGKILL));
    assert_eq!(event.err_code, None);
    gone(-(pid as i32));
    assert_eq!(send(&mut sibling, cmd(b'q')), cmd(b'q'));
    sibling.wait().unwrap();
    f.clean(sibling.pid());
}

pub fn suite() {
    let fds = || fs::read_dir("/proc/self/fd").unwrap().count();
    let initial = fds();
    for (name, test) in [
        ("happy", happy as fn()),
        ("policy", policy),
        ("S10 network", network),
        ("S10 filesystem", filesystem),
        ("S10 opcodes", opcodes),
        ("S10 memory", memory),
        ("S10 orphan memory", orphan_memory),
        ("S10 child churn", child_churn),
        ("S10 external kill during exchange", kill_during_exchange),
        ("S10 late cancel", late_cancel),
        ("S10 CPU", cpu),
        ("S10 teardown", teardown),
        ("S10 concurrent cancel", concurrent_cancel),
        ("S6 canaries", canaries),
    ] {
        test();
        assert_eq!(fds(), initial, "fd leak: {name}");
        println!("test {name} ... ok");
    }
}

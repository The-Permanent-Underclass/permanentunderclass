# `pu-sandbox`: OS-Level Sandboxed Worker Subprocess Supervisor

`pu-sandbox` is the fail-closed Rust supervisor that launches, isolates, monitors, and tears down untrusted ML worker subprocesses on Permanent Underclass donor nodes. It enforces zero outbound network access, read-only model weight directories, hard memory/CPU/wall-clock/disk caps, clean process-group teardown, and secret-free structured logging (`INV-7`, `S6`, `S10`).

---

## 1. Plain-English Overview

### The problem it solves

When you volunteer your computer as a Permanent Underclass donor, your machine runs neural-network math for strangers over Tor. Even when the network protocol (`pu-proto`) filters every incoming packet, the ML worker process itself is a large, complex runtime handling untrusted activations, gradients, and control commands. If a bug or exploit compromises that worker, an unconfined process could:

- **Deanonymize the host:** Dial a clearnet IP address or trigger a DNS lookup outside Tor, exposing the donor's real home IP address (`INV-3`, `S1`, `S10`).
- **Corrupt or steal host files:** Overwrite verified model shards, read `/etc/passwd` or SSH keys, or drop malware into `/tmp` (`INV-7`, `S10`).
- **Exhaust the machine (DoS):** Allocate gigabytes of RAM, fork a tree of hidden background processes, fill the disk with temp files, or hang forever holding a session reservation (`S10`).
- **Leak user secrets into logs:** Crash or flood `stderr` with prompt text, activation vectors, or session keys that end up written to disk or telemetry (`S6`).

### The everyday mental model

Think of `pu-sandbox` as a **sealed laboratory glovebox with a dead-man's switch**:

1. **Sealed walls (`seccomp-BPF` + optional `CLONE_NEWNET`):** Before the worker runs a single line of code, the supervisor seals off the OS network stack and dangerous syscalls. The worker has no telephone, no internet, and no ability to open new sockets—it can only talk through one pre-wired speaking tube (`fd 0`) back to the supervisor.
2. **Glass-covered reference books + a tiny whiteboard (`Landlock` + optional RO bind mounts):** The worker can *read* verified model shards and system libraries, and can *write* only inside a brand-new, private `0700` scratch directory (capped at 64 lifetime file creations of at most 1 MiB each). Everything else on the computer—including `/tmp`, `/etc`, and `/proc/self/environ`—is inaccessible. Even if a shard file is `0666` world-writable on disk, the kernel blocks every write.
3. **Strict receptionist (`ClosedOpSet` + `pu-proto`):** The supervisor never forwards arbitrary code, pickle blobs, or raw sockets. Every request must match one of 16 numbered operations (`OPSET_VERSION = 1`) and pass `pu-proto` framing and quota checks before a byte hits the speaking tube.
4. **Watchdog and demolition charge (`pu-watch` + process-group `SIGKILL`):** The worker runs in its own OS session and process group. Every 5 ms, a supervisor watchdog checks total wall time and sums resident memory (`VmRSS`) across the worker and *every* child or orphaned grandchild it spawned. On timeout, memory breach, CPU exhaustion, cancellation, or handle drop, the supervisor kills the entire process group, reaps every survivor, deletes the scratch directory, and returns active reservations to zero.
5. **Redacted logbook (`SupervisorLogger`):** The supervisor records only fixed numeric and enum telemetry (PID, opcode, exit code, signal, peak RSS, elapsed ms, byte count of `stderr`, and an 8-byte BLAKE3 hash prefix of the session nonce). Raw `stdout`, `stderr`, prompts, and tensors never enter logs or error strings.

---

## 2. Where It Fits in the System

`pu-sandbox` lives in the **Rust Control & Transport Plane** of a donor node, forming the hard OS boundary between the networked Rust daemon (`pu-node` / `pu-net` / `pu-proto`) and the unnetworked ML execution plane. See [ARCHITECTURE.md](../../ARCHITECTURE.md) and [docs/PROTOCOL.md](../PROTOCOL.md#6-local-supervisor--ml-worker-ipc-inv-7) for full node topology.

```mermaid
flowchart LR
    subgraph NetPlane["Rust Control & Transport Plane (Holds Tor & Sockets)"]
        Net["pu-net\nTor v3 + Pinned TLS 1.3"]
        Proto["pu-proto\nHeader-First Framing &\nSessionQuota"]
        Sup["pu-sandbox::Supervisor\nClosedOpSet, Active Reservations,\nSanitized SupervisorLogger"]
        Watch["pu-watch Thread\n5 ms RSS/Wall Watchdog,\nStderr Ring, PGID Reaper"]
        Broker["pu-quota Thread\nseccomp user-notif:\n1 exec, 64 creates, N tasks"]
    end

    subgraph Kernel["Linux Isolation Boundary (Fail-Closed)"]
        Seccomp["seccomp-BPF\nDefault EPERM, No Sockets,\nW^X, Exact AUDIT_ARCH"]
        Landlock["Landlock LSM (ABI 1+)\nRO Shards & Libs,\nRW Scratch Only"]
        Optional["Optional Layers\nCLONE_NEWNET, RO Bind Mounts,\nDelegated cgroup v2"]
        Rlimits["rlimits & Process Group\nCORE=0, AS/DATA, CPU,\nNOFILE, NPROC, FSIZE=1 MiB"]
    end

    subgraph WorkerPlane["Isolated ML Execution Plane (Zero Network)"]
        Worker["Worker Process Group\nfd 0 = IPC, fd 1 = /dev/null,\nfd 2 = stderr pipe, cwd = scratch"]
        Shards[("Verified RO Shard Dirs\n(Read-Only)")]
        Scratch[("Private 0700 Scratch Dir\n(64 Creates × 1 MiB Max)")]
    end

    Net <-->|"PU01 Frames"| Proto
    Proto <-->|"Validated Frame +\nSessionQuota"| Sup
    Sup <-->|"version:u16 | opcode:u16 | PU01\n(Pre-connected AF_UNIX fd 0)"| Worker
    Sup --> Watch
    Watch -.->|"waitid, /proc VmRSS,\nkill(-pgid, SIGKILL)"| Worker
    Broker -.->|"SECCOMP_IOCTL_NOTIF\nCONTINUE / EPERM / EDQUOT / EAGAIN"| Seccomp
    Seccomp --- Worker
    Landlock --- Worker
    Optional --- Worker
    Rlimits --- Worker
    Worker -->|"Read-only"| Shards
    Worker <-->|"Bounded RW"| Scratch
```

### Design boundaries

- **What `pu-sandbox` owns:** Policy and canonical path validation, pinned `openat2` inode resolution, multi-layer Linux kernel confinement (`seccomp-BPF`, `Landlock`, `rlimits`, optional namespaces and delegated cgroup v2), closed-opcode IPC dispatch over an inherited `AF_UNIX` socketpair, aggregate process-tree RSS and wall-clock/CPU supervision, atomic process-group teardown, scratch cleanup, and sanitized logging.
- **What `pu-sandbox` intentionally delegates to callers:** Downloading and BLAKE3-verifying model shards (`pu-shards`), deriving resource caps (`max_rss_bytes`, `max_cpu_secs`, `max_wall_ms`) from signed model manifests (`pu-planner` / `pu-node`) rather than guessing from filenames, checking `SessionMeta` freshness across failover attempts (`pu-node`), and comparing echoed `Frame::Hello` nonces (since `Hello` carries no `SessionMeta`).

---

## 3. How It Works (Building Blocks & Design)

### 3.1 Platform support & kernel prerequisites

Full worker launching (`platform` module, re-exported at the crate root) targets **64-bit little-endian Linux** on `x86_64`, `aarch64`, and `riscv64`. Other operating systems compile and export the policy, opcode, error, and logging types (`SandboxConfig`, `Opcode`, `ClosedOpSet`, `IsolationStatus`, `SandboxError`, `SanitizedLogEvent`, `SupervisorLogger`) without a launcher.

Linux launch is strictly **fail-closed** and requires:

- **Landlock LSM ABI 1+** (all filesystem access rights supported by the running ABI are handled).
- **Seccomp-BPF with user notification** (`SECCOMP_FILTER_FLAG_NEW_LISTENER`).
- **`openat2`** (`RESOLVE_NO_SYMLINKS`) and **`close_range`** (`CLOSE_RANGE_CLOEXEC`).
- **`procfs`** mounted at `/proc` (including `/proc/thread-self/children` whenever `max_procs > 1` and no delegated cgroup v2 subtree is available).

If any mandatory control is unavailable, `spawn()` fails with `SandboxError::IsolationFailed` and leaves zero leaked processes, file descriptors, or scratch directories.

> **Subreaper note:** `monitor::run` enables `PR_SET_CHILD_SUBREAPER` on the supervisor process so orphaned worker descendants are adopted and reaped synchronously by group-specific `waitpid(-pgid, ..., __WALL)`. Do not run competing process-wide `wait(-1)` loops in the same daemon process.

> **Non-Linux backend contract (documented in `src/lib.rs`):** A future macOS backend must apply a deny-default Seatbelt profile (`sandbox-exec`), inherited IPC only, `rlimits`, and process-group teardown. A future Windows backend must use an AppContainer without network capabilities, explicit handle and filesystem ACLs, and suspended launch into a memory/CPU-limited kill-on-close Job Object before resume.

### 3.2 `SandboxConfig` policy & path validation

`SandboxConfig::new(worker_bin, scratch_dir)` initializes safe defaults:

| Field | Default | Validation rule |
| --- | --- | --- |
| `worker_bin` | caller-supplied | Absolute, canonical (no symlinks/`..`), regular file, executable (`mode & 0o111 != 0`), no SUID/SGID (`mode & 0o6000 == 0`), not an ancestor of `scratch_dir`. |
| `ro_shard_dirs` | `vec![]` | Each entry absolute, canonical directory, not an ancestor of `scratch_dir`; Landlock preparation also rejects `/dev`, `/proc`, `/sys`, and `/run`. |
| `scratch_dir` | caller-supplied | Must **not exist** yet (`symlink_metadata().is_err()`), parent must be canonical, created as `0700` and never reused across launches. |
| `max_rss_bytes` | `4 GiB` (`4 << 30`) | `1..=i64::MAX as u64`. |
| `max_cpu_secs` | `60` | `1..=i64::MAX as u64`. |
| `max_wall_ms` | `120_000` (120 s) | `1..=i64::MAX as u64`. |
| `max_open_fds` | `128` | `4..=i64::MAX as u64`. |
| `max_procs` | `64` | `1..=i64::MAX as u64`. |
| `disable_core_dumps` | `true` | Must be `true` (`RLIMIT_CORE = 0`). |
| `deny_network` | `true` | Must be `true` (cannot be disabled). |
| `allowed_opcodes` | `ClosedOpSet::ALL` | Must not be `ClosedOpSet::NONE`. |

Violations return `SandboxError::InvalidPolicy` (unsafe or out-of-range limits) or `SandboxError::InvalidPath` (non-canonical, symlinked, pre-existing scratch, non-executable, or SUID/SGID binary) *before* creating any directory or spawning any thread.

### 3.3 Closed opcode table (`OPSET_VERSION = 1`) & local IPC wire format

Workers never receive raw network streams, Python scripts, pickle blobs, or shard uploads (`INV-7`). Every call to `SandboxedWorker::exchange(version, opcode, request, quota)` validates the operation against `ClosedOpSet` (a `u16` bitmask) and encodes the full `PU01` frame *before* writing a single byte to the IPC socket.

#### Local IPC framing on `fd 0`

```text
Request (Supervisor -> Worker):
+--------------------+--------------------+-----------------------------------+
| version: u16 (LE)  | opcode: u16 (LE)   | PU01 Frame (12 B header + body)   |
| (must be 1)        | (1..=16)           | (validated & encoded by pu-proto) |
+--------------------+--------------------+-----------------------------------+
       2 bytes              2 bytes                    12 + N bytes

Reply (Worker -> Supervisor):
+-----------------------------------+
| PU01 Frame (12 B header + body)   |
| (decoded with Frame::read_from)   |
+-----------------------------------+
```

#### The 16 closed opcodes (`src/ops.rs`)

| Code | `Opcode` variant | Required request `MsgType` | Expected non-error reply `MsgType` |
| ---: | --- | --- | --- |
| `1` | `Hello` | `MsgType::Hello` | `MsgType::Hello` |
| `2` | `LoadStage` | `MsgType::Hello` | `MsgType::Hello` |
| `3` | `ReserveKv` | `MsgType::ReserveKv` | `MsgType::ReserveKv` |
| `4` | `StageFwd` | `MsgType::ForwardReq` | `MsgType::ForwardResp` |
| `5` | `JlSketchM64` | `MsgType::VerifyReq` | `MsgType::VerifyResp` |
| `6` | `QuantizeAct` | `MsgType::ForwardReq` | `MsgType::ForwardResp` |
| `7` | `RewindKv` | `MsgType::ReserveKv` | `MsgType::ReserveKv` |
| `8` | `FreeSession` | `MsgType::Cancel` | `MsgType::Cancel` |
| `9` | `Verify` | `MsgType::VerifyReq` | `MsgType::VerifyResp` |
| `10` | `TrainStep` | `MsgType::TrainRound` | `MsgType::TrainRound` |
| `11` | `StageBwd` | `MsgType::ForwardReq` | `MsgType::ForwardResp` |
| `12` | `ExpertFwd` | `MsgType::ForwardReq` | `MsgType::ForwardResp` |
| `13` | `DraftFwd` | `MsgType::ForwardReq` | `MsgType::ForwardResp` |
| `14` | `VerifyDraft` | `MsgType::VerifyReq` | `MsgType::VerifyResp` |
| `15` | `CommitCheckpoint` | `MsgType::TrainRound` | `MsgType::TrainRound` |
| `16` | `Cancel` | `MsgType::Cancel` | `MsgType::Cancel` |

Key wire-level rules:

- **No upload or opaque code opcodes:** `MsgType::ShardFetch`, `ForwardResp`, `VerifyResp`, and `Error` are never accepted as outbound requests (`SandboxError::UnsupportedOperation`).
- **Reply verification (`valid_reply`):** `MsgType::Error` is returned to the caller as data. Every other reply must match the expected `MsgType` **and** satisfy `request.session_meta() == response.session_meta()`. Because `Frame::Hello` has no `SessionMeta`, callers using `Opcode::Hello` must verify the echoed 16-byte nonce themselves.
- **No stream resynchronization:** If a worker sends a malformed header, violates `SessionQuota`, mismatches `SessionMeta`, or returns trailing bytes, `exchange()` never drains the broken body—it immediately triggers `StopRequest::IpcError`, kills and reaps the worker process group, restores the `SessionQuota` permit, and returns `SandboxError::InvalidFrame` (or `SandboxError::WorkerFailed` on EOF/I/O drop).
- **Bad caller requests don't kill healthy workers:** If `ClosedOpSet::check` or `Frame::encode()` fails before writing to `fd 0`, `exchange()` returns `UnsupportedOperation` or `InvalidFrame` while leaving the live worker untouched.

#### Worker execution environment at `execveat`

| Property | Exact value provided to worker |
| --- | --- |
| `fd 0` | Pre-connected duplex `AF_UNIX` `UnixStream` (`read`/`write`) |
| `fd 1` | `/dev/null` (`Stdio::null()`) |
| `fd 2` | Pipe read non-blockingly by supervisor into a 4,096 B ring buffer (counted, never logged) |
| `fd 3..` | Closed on `execveat` via `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` |
| Environment | Cleared, then strictly 2 vars: `PU_WORKER_FD=0` and `TMPDIR=.` |
| Working directory | Private `0700` scratch directory (`fchdir`) |
| `argv` | `[worker_bin, ro_shard_dirs[0], ro_shard_dirs[1], ...]` |
| Allocation failure contract | Exit with `MEMORY_LIMIT_EXIT` (`71`) when `mmap`/`malloc` returns `ENOMEM`, so the supervisor classifies it as `MemoryLimitExceeded` |

### 3.4 Multi-layer Linux launch sequence (`launch.rs`, `filesystem.rs`, `filter.rs`, `cgroup.rs`)

Launching a worker executes a strict two-phase sequence to eliminate TOCTOU path swaps, inherited descriptor leaks, and half-confined workers:

#### Phase 1 — Parent preparation (before `fork`)

1. **Subreaper & scratch pinning (`filesystem.rs`):** Enables `PR_SET_CHILD_SUBREAPER = 1`. Pins `scratch_dir.parent()` via `openat2(..., O_PATH | O_CLOEXEC, RESOLVE_NO_SYMLINKS)`, creates the `0700` scratch directory through `/proc/self/fd/<parent>/<name>`, pins the new scratch directory with `openat2`, and verifies `(dev, ino)` and mode `0700`.
2. **Optional delegated cgroup v2 (`cgroup.rs`):** Reads `/proc/self/cgroup` (`0::/<rel>`). If `/sys/fs/cgroup/<rel>` is writable and exposes `memory.max`, creates `pu-<daemon_pid>-<seq>`, writes `memory.max = max_rss_bytes`, `memory.oom.group = 1`, and (if present) `pids.max = max_procs`. Permission errors (`EROFS`, `EACCES`, `EPERM`) gracefully fall back to the procfs watchdog without altering the daemon's own cgroup.
3. **Executable pinning & Landlock ruleset (`filesystem.rs`):** Pins `worker_bin` via `openat2(RESOLVE_NO_SYMLINKS)` and re-checks regular executable / non-SUID-SGID metadata on the pinned inode. Queries the kernel's Landlock ABI version (`SYS_landlock_create_ruleset`, flag `1`), enables *all* filesystem access rights for the running ABI (13 bits for ABI 1, 14 for ABI 2, 15 for ABI 3–4, 16 for ABI 5+), and grants `LANDLOCK_RULE_PATH_BENEATH` rules strictly to:
   - `worker_bin`: `READ | EXEC`
   - Architecture ELF loader (`/lib64/ld-linux-x86-64.so.2`, `/lib/ld-linux-aarch64.so.1`, or `/lib/ld-linux-riscv64-lp64d.so.1`, if present): `READ | EXEC`
   - `scratch_dir`: `RO | WRITE | MAKE_REG | REMOVE_FILE | TRUNCATE` (no `MAKE_DIR`, `MAKE_SYM`, `REFER`, device nodes, or `EXEC`)
   - System runtime library dirs (`/lib`, `/lib64`, `/usr/lib`, `/usr/lib64`) as `RO` and `/etc/ld.so.cache` as `READ` (no `EXEC`)
   - Each verified `ro_shard_dirs`: `RO` (plus `fstatvfs` capture to compute read-only remount flags)
4. **Seccomp-BPF compilation & quota broker thread (`filter.rs`):** Compiles the classic BPF filter for the exact host `AUDIT_ARCH` (`x86_64: 0xc000003e`, `aarch64: 0xc00000b7`, `riscv64: 0xc00000f3`) and spawns the dedicated `pu-quota` thread listening on a `control`/`report` `AF_UNIX` pair.

#### Phase 2 — Child `pre_exec` (async-signal-safe, zero heap allocations)

1. `setsid()` — starts a fresh session and process group (`sid == pgid == child_pid`).
2. `prctl(PR_SET_NO_NEW_PRIVS, 1)` — prevents setuid/capability reacquisition and unlocks unprivileged seccomp/Landlock.
3. `close_range(3, u32::MAX, CLOSE_RANGE_CLOEXEC)` — marks all inherited descriptors `>= 3` close-on-exec.
4. Writes `"0"` to the optional cgroup v2 `cgroup.procs` fd.
5. `fchdir(scratch.root)` — enters the pinned scratch directory.
6. **Optional namespaces & RO bind mounts:** Attempts `unshare` in order:
   `CLONE_NEWNET | CLONE_NEWNS` -> `CLONE_NEWNET | CLONE_NEWNS | CLONE_NEWUSER` -> `CLONE_NEWNET` -> `CLONE_NEWNET | CLONE_NEWUSER`.
   When `CLONE_NEWUSER` succeeds, writes `/proc/self/setgroups = "deny"`, `uid_map`, and `gid_map`. When `CLONE_NEWNS` succeeds and shard dirs exist, marks `/` `MS_REC | MS_PRIVATE` and bind-remounts each shard dir with `MS_BIND | MS_REMOUNT | MS_RDONLY | MS_NOSUID | MS_NODEV | MS_NOEXEC` plus preserved locked mount flags (`MS_STRICTATIME`/`MS_RELATIME`/`MS_NOATIME`, `MS_NODIRATIME`, `MS_NOSYMFOLLOW`, `MS_SYNCHRONOUS`, `MS_MANDLOCK`). If any mount call is denied (e.g., inside a restricted container), it stops cleanly while keeping `netns_isolated = true` and `readonly_bind_mounts = false`.
7. `capset` (`_LINUX_CAPABILITY_VERSION_3`, `0x20080522`) with zero masks — drops every capability (including any granted by a new user namespace or inherited from a privileged donor).
8. `prctl(PR_SET_CHILD_SUBREAPER, 1)` — traps double-forked orphans inside the worker leader's `/proc` subtree so aggregate RSS accounting never loses them.
9. `prctl(PR_SET_PDEATHSIG, SIGKILL)` + `getppid() == parent` verification — guarantees death if the supervisor dies during fork.
10. `setrlimit` for `RLIMIT_CORE = 0`, `RLIMIT_DATA = max_rss_bytes`, `RLIMIT_AS = max_rss_bytes`, `RLIMIT_CPU = max_cpu_secs`, `RLIMIT_NPROC = max_procs`, and `RLIMIT_FSIZE = 1 MiB (1 << 20)`.
11. `landlock_restrict_self(rules_fd, 0)` — **mandatory** filesystem lock.
12. `seccomp(SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_NEW_LISTENER, &program)` — **mandatory** syscall/network lock. Sends the listener fd and a 1-byte `layers` bitmask over `report` (`SCM_RIGHTS`) to `pu-quota`, then closes the child's copy of the listener fd.
13. `prlimit64(0, RLIMIT_NOFILE, &nofile, NULL)` — installed *after* creating the temporary seccomp listener so a donor holding more open fds than `max_open_fds` still launches cleanly.
14. `execveat(worker_fd, "", argv, env, AT_EMPTY_PATH)` — executes the pinned executable inode directly (zero path re-lookup).

`IsolationStatus` reports the exact active layers for every spawned worker:

| Field | Mandatory? | Meaning |
| --- | --- | --- |
| `seccomp_net_denied` | **Yes** (always `true`) | Default-`EPERM` seccomp-BPF filter installed; all socket/network syscalls blocked. |
| `landlock_fs_enforced` | **Yes** (always `true`) | Landlock LSM ruleset applied covering all rights of the running kernel ABI. |
| `rlimits_applied` | **Yes** (always `true`) | `CORE`, `AS`, `DATA`, `CPU`, `NOFILE`, `NPROC`, and `FSIZE` limits applied. |
| `netns_isolated` | Optional (defense-in-depth) | `CLONE_NEWNET` succeeded (isolated network namespace with zero interfaces). |
| `readonly_bind_mounts` | Optional (defense-in-depth) | `CLONE_NEWNS` + read-only `MS_BIND`/`MS_REMOUNT` applied to all `ro_shard_dirs`. |
| `cgroup_v2_applied` | Optional (defense-in-depth) | Delegated cgroup v2 subtree created with `memory.max`, `memory.oom.group=1`, and optional `pids.max`. |

### 3.5 Seccomp-BPF filter & lifetime ticket broker (`filter.rs`)

The BPF filter is **default-deny (`SECCOMP_RET_ERRNO | EPERM`)** after an `AUDIT_ARCH` check (`SECCOMP_RET_KILL_PROCESS` on mismatch, also blocking x32 ABI syscalls on x86-64):

- **Blocked entirely (`EPERM`):** All socket creation and networking (`socket`, `socketpair`, `connect`, `bind`, `sendto`, `recvmsg`), process/namespace/kernel escapes (`ptrace`, `mount`, `umount2`, `pivot_root`, `chroot`, `unshare`, `setns`, `memfd_create`, `openat2`, `open_by_handle_at`, `process_vm_readv/writev`, `pidfd_*`, `bpf`, `userfaultfd`, `keyctl`, `perf_event_open`, `io_uring_*`, `execve`), privilege/group escapes (`setuid`, `setgid`, `capset`, `setsid`, `setpgid`, `kill`, `tgkill`), fd duplication (`dup`, `dup2`, `dup3`), metadata/tree mutation (`chmod`, `fchmod`, `fchown`, `linkat`, `symlinkat`, `renameat*`, `mkdirat`, `mknodat`, `chdir`, `fchdir`, `setrlimit`).
- **Narrowly filtered syscalls:**
  - `mmap` / `mprotect`: **W^X enforced** — rejects any call requesting both `PROT_WRITE` and `PROT_EXEC` (`EPERM`).
  - `fcntl`: only `F_GETFD` and `F_GETFL`.
  - `prctl`: only read-only `PR_GET_PDEATHSIG`, `PR_GET_NO_NEW_PRIVS`, `PR_GET_SECCOMP`.
  - `prlimit64`: self (`pid == 0`) only, either `RLIMIT_NOFILE` (lowering/restoring within hard limit) or read-only query (`new_limit == NULL`).
  - `sendmsg`: only on the `CLOEXEC` pre-exec `status_fd` (gone after `execveat`).
  - `clone3`: returns `ENOSYS` so glibc falls back to `clone`.
  - `clone`: allows only standard thread/fork flags (rejects namespace/unshare/ptrace flags with `EPERM`), then sends a user notification.
  - `openat`: on Landlock ABI < 3 (before `LANDLOCK_ACCESS_FS_TRUNCATE`), rejects `O_TRUNC` without `O_WRONLY | O_RDWR`; routes `O_CREAT` or `O_TMPFILE` to user notification.
- **Non-replenishing lifetime tickets (`pu-quota` broker):**

| Syscall routed to `SECCOMP_RET_USER_NOTIF` | Lifetime budget | Error when exhausted | Purpose |
| --- | --- | --- | --- |
| `execveat` (matching launcher fd) | `1` | `-EPERM` | Authorizes the launcher's single `execveat`; blocks any subsequent `execveat` even if the worker opens a new file onto the same fd number. |
| `openat` (`O_CREAT` or `O_TMPFILE`) | `64` (`CREATE_TICKETS`) | `-EDQUOT` | Bounds scratch file creation across the entire process tree (combined with `RLIMIT_FSIZE = 1 MiB` -> `<= 64 MiB` total scratch footprint). Tickets never replenish after `unlink`. Landlock still enforces path access *after* `CONTINUE`, eliminating TOCTOU path-inspection races. |
| `clone` (and `fork` on x86-64) | `max_procs - 1` | `-EAGAIN` | Bounds total lifetime forks and threads across the process tree even when running as `uid 0` (which Linux exempts from `RLIMIT_NPROC`). |

### 3.6 Watchdog, error attribution & teardown (`monitor.rs`)

Each worker has a dedicated `pu-watch` thread that keeps Linux's per-thread `PR_SET_PDEATHSIG` parent alive even when the caller moves `SandboxedWorker` across threads or async executors.

```text
Spawned -> [5 ms Watchdog Loop]
             |-- 1. Read state.stop (Cancel / IpcError)
             |-- 2. waitid(P_PID, pid, WEXITED | WNOHANG | WNOWAIT)  <-- pins leader zombie
             |-- 3. Check wall clock >= max_wall_ms ------------------> WallClockExceeded
             |-- 4. Sum /proc/<tree>/status VmRSS > max_rss_bytes ----> MemoryLimitExceeded
             +-- 5. Drain up to 32 chunks from non-blocking stderr pipe
                            |
                            v
           [Teardown: Group::reap()]
             |-- 1. kill(-pgid, SIGKILL) while leader zombie pins PGID
             |-- 2. clock_gettime(CPUCLOCK_PROF) for accurate RLIMIT_CPU check
             |-- 3. child.wait() + waitpid(-pgid, NULL, __WALL) until ECHILD
             |-- 4. Join pu-quota broker + final stderr drain
             |-- 5. Verify scratch (dev, ino, 0700) & remove_dir_all + rmdir cgroup
             +-- 6. Record SanitizedLogEvent + shutdown IPC + active.fetch_sub(1)
```

#### Error attribution precedence

Kernel limit evidence always takes precedence over a secondary IPC EOF caused by the kill:

1. `exit_code == Some(71)` (`MEMORY_LIMIT_EXIT`) or `cgroup.oom()` -> `SandboxError::MemoryLimitExceeded`
2. Watchdog limit trigger (`WallClockExceeded`, `MemoryLimitExceeded`, or procfs read failure)
3. `signal == Some(SIGXCPU)` or (`signal == Some(SIGKILL)` and `CPUCLOCK_PROF >= max_cpu_secs`) -> `SandboxError::CpuLimitExceeded`
4. `StopRequest::IpcError(err)` (`InvalidFrame` or `WorkerFailed`)
5. `StopRequest::Cancel` while leader was still alive before `SIGKILL` -> `EventKind::Cancelled`, returns `Ok(())`
6. Any non-zero exit status, unexpected signal, or broker failure -> `SandboxError::WorkerFailed`
7. Scratch or cgroup cleanup failure overrides the final result to `SandboxError::CleanupFailed`.

### 3.7 Sanitized structured logging (`SupervisorLogger`)

`SupervisorLogger` stores up to `256` fixed-layout `SanitizedLogEvent` records in a thread-safe ring buffer. Every field is numeric or an enum—there are **no free-form strings, paths, OS error messages, payloads, or raw `stderr` bytes**:

| Field | Type | Content |
| --- | --- | --- |
| `event_kind` | `EventKind` | `Started`, `Dispatch`, `Cancelled`, or `Exited` |
| `worker_id` | `u32` | Leader PID |
| `session_id_hash_prefix` | `Option<[u8; 8]>` | First 8 bytes of `blake3::derive_key("pu-sandbox session log v1", &meta.session_nonce)` on `Dispatch` |
| `opcode` | `Option<Opcode>` | Dispatched closed opcode |
| `exit_code` | `Option<i32>` | Normal exit code on `Exited`/`Cancelled` |
| `signal` | `Option<i32>` | Terminating signal number (e.g., `SIGKILL = 9`, `SIGABRT = 6`) |
| `rss_bytes` | `u64` | Peak aggregate `VmRSS` observed by watchdog |
| `wall_ms` | `u64` | Total wall time from spawn to reap |
| `stderr_bytes` | `u64` | Total bytes drained from worker `stderr` (contents discarded in 4 KiB ring) |
| `err_code` | `Option<SandboxError>` | Final supervisor error enum variant, if any |

---

## 4. Quick Start & Real Usage Examples

### 4.1 Run the full test suite

```sh
# Unit tests (7) + Linux integration suite (14 cases) + permanent red-team suite (10 tests)
cargo test -p pu-sandbox

# Run the integration suite directly with stdout visible (prints active IsolationStatus)
cargo test -p pu-sandbox --test isolation -- --nocapture

# Run only the permanent adversarial red-team regression suite
cargo test -p pu-sandbox --test redteam_issue_22
```

### 4.2 Spawning, dispatching closed-op `PU01` frames, and tearing down a worker (Rust)

Every method and type below is verified directly against `crates/pu-sandbox/src/lib.rs`, `crates/pu-sandbox/src/ops.rs`, and `crates/pu-sandbox/src/linux/mod.rs`:

```rust
use pu_proto::{Frame, SessionMeta, SessionQuota};
use pu_sandbox::{
    ClosedOpSet, Opcode, SandboxConfig, SandboxError, Supervisor, OPSET_VERSION,
};
use std::path::PathBuf;

fn run_stage_worker(
    worker_bin: PathBuf,
    ro_shard_dir: PathBuf,
    fresh_scratch_dir: PathBuf,
) -> Result<(), SandboxError> {
    // 1. Build a strict manifest-derived policy (all paths must be absolute & canonical,
    //    and fresh_scratch_dir must NOT exist yet).
    let mut cfg = SandboxConfig::new(worker_bin, fresh_scratch_dir);
    cfg.ro_shard_dirs = vec![ro_shard_dir];
    cfg.max_rss_bytes = 512 << 20; // 512 MiB
    cfg.max_cpu_secs = 30;
    cfg.max_wall_ms = 60_000;      // 60 s
    cfg.max_open_fds = 128;
    cfg.max_procs = 64;
    cfg.allowed_opcodes = ClosedOpSet::NONE
        .with(Opcode::Hello)
        .with(Opcode::ReserveKv)
        .with(Opcode::StageFwd);

    // 2. Spawn under a shared Supervisor that tracks reservations & sanitized logs.
    let supervisor = Supervisor::default();
    let mut worker = supervisor.spawn(cfg)?;
    let status = worker.isolation_status();
    assert!(status.seccomp_net_denied && status.landlock_fs_enforced && status.rlimits_applied);
    assert_eq!(supervisor.active_reservations(), 1);

    // 3. Exchange a validated PU01 frame under a bounded SessionQuota.
    let meta = SessionMeta {
        session_nonce: [0xab; 16],
        attempt_id: 1,
        generation: 1,
        stage_id: 0,
        seq_pos: 0,
        deadline_ms: u64::MAX,
    };
    let req = Frame::ReserveKv {
        meta,
        max_tokens: 4096,
    };
    let quota = SessionQuota::new(46);
    let reply = worker.exchange(OPSET_VERSION, Opcode::ReserveKv as u16, &req, &quota)?;
    assert_eq!(*reply, req);
    drop(reply); // releases SessionQuota permit immediately

    // 4. Optional cross-thread cancellation handle for interrupting a blocked exchange/wait.
    let cancel_handle = worker.cancellation();
    let _ = cancel_handle; // call cancel_handle.cancel() from another thread if needed

    // 5. Explicit teardown (also enforced automatically on Drop via RAII).
    worker.shutdown()?;
    assert_eq!(supervisor.active_reservations(), 0);
    assert!(!supervisor.logger.events().is_empty());
    Ok(())
}
```

### 4.3 Minimal worker-side IPC loop contract

A native worker binary launched by `pu-sandbox` receives:

- `fd 0`: duplex `AF_UNIX` stream (`PU_WORKER_FD=0`)
- `argv[1..]`: canonical paths to each verified read-only shard directory
- `cwd` and `TMPDIR=.`: its private `0700` scratch directory

```rust
// Pseudocode matching crates/pu-sandbox/tests/linux/mod.rs:
// 1. Read 4-byte prefix: version (u16 LE) || opcode (u16 LE).
// 2. Read one PU01 Frame via Frame::read_from(&mut fd0, &local_quota).
// 3. Execute the closed opcode using only read-only files in argv[1..] and scratch in ".".
// 4. Write one PU01 reply Frame to fd 0.
// 5. If mmap/malloc fails with ENOMEM, exit(pu_sandbox::MEMORY_LIMIT_EXIT) (71).
```

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

### 5.1 Threat & invariant mapping

| Attack or failure mode | Invariant / Test ID | Enforcement mechanism in `pu-sandbox` |
| --- | --- | --- |
| Worker dials clearnet IP, localhost port, DNS, Unix/Netlink/Packet socket | `INV-3`, `INV-7`, `S1`, `S10` | Mandatory seccomp-BPF blocks `socket`, `socketpair`, `connect`, `bind`, `sendto`, `recvmsg` (`EPERM`); optional `CLONE_NEWNET` removes network interfaces entirely. |
| Worker mutates read-only weights (even `0666`/`0777` files) or writes to `/tmp` / parent / `/usr/lib` | `INV-7`, `S2`, `S10` | Mandatory Landlock LSM (all rights of running ABI) + optional private `MS_BIND`/`MS_REMOUNT`/`MS_RDONLY` mounts. Symlinks pointing outside allowed roots and `../../` traversals are rejected by the kernel. |
| Symlink / path-traversal / pre-existing scratch / SUID binary passed at launch | `INV-7`, `S2`, `S10` | `SandboxConfig::validate()` rejects non-canonical, symlinked, pre-existing, or SUID/SGID paths; `openat2(..., RESOLVE_NO_SYMLINKS)` pins inodes across policy construction and `execveat`. |
| Arbitrary code upload, pickle deserialization, or unknown opcode | `INV-7`, `S10` | `ClosedOpSet::check()` enforces `OPSET_VERSION == 1`, closed 16-op enum, and exact `MsgType` match before any bytes are written; seccomp denies `W+X` (`mmap`/`mprotect`), `memfd_create`, `execve`, and second `execveat`. |
| Scratch disk-fill bomb (including via `O_TMPFILE` or forked children) | `INV-7`, `S10` | `pu-quota` seccomp user-notif broker enforces 64 non-replenishing lifetime create tickets (`EDQUOT`) across the entire tree; `RLIMIT_FSIZE` caps each file at 1 MiB (`EFBIG`). |
| Memory bomb (single process, forked tree, or double-forked orphan) | `INV-7`, `S10` | `RLIMIT_AS` + `RLIMIT_DATA` cap single-process virtual memory (`ENOMEM` -> exit `71`); worker leader uses `PR_SET_CHILD_SUBREAPER` so 5 ms watchdog sums `/proc` `VmRSS` across all descendants (plus optional cgroup v2 `memory.max` + `memory.oom.group = 1`) -> `SIGKILL` & `MemoryLimitExceeded`. |
| Hostile / oversized / truncated / spliced `PU01` worker reply | `INV-7`, `S2`, `S5` | `Frame::read_from` enforces header-first bounds, `SessionQuota`, CRC32C, and `SessionMeta` matching; damaged streams are killed immediately without draining and quota permits are restored. |
| CPU spin loop, hang, blocked write, or late reply after wall deadline | `INV-7`, `S5`, `S10` | `RLIMIT_CPU` + `CPUCLOCK_PROF` returns `CpuLimitExceeded`; 5 ms watchdog enforces `max_wall_ms` (`WallClockExceeded`) and rejects late buffered replies via `check_live()`. |
| Fork bomb or hidden grandchild surviving teardown | `INV-7`, `S10` | `setsid()`, seccomp blocks `setsid`/`setpgid`, `pu-quota` caps lifetime `clone`/`fork` to `max_procs - 1` (`EAGAIN`), and `Group::reap()` sends `kill(-pgid, SIGKILL)` while leader zombie pins PGID, then drains `waitpid(-pgid, ..., __WALL)` until `ECHILD`. |
| Secret prompts, keys, or activations leaking into logs on normal run, cancel, or crash | `INV-3`, `S6` | `SupervisorLogger` records only fixed numeric/enum fields and an 8-byte BLAKE3 hash prefix of `session_nonce`; `stdout` goes to `/dev/null`; `stderr` is drained into a 4 KiB ring and only `stderr_bytes` is recorded; `RLIMIT_CORE = 0` disables core dumps. |

### 5.2 Permanent adversarial red-team coverage (`tests/redteam_issue_22.rs`)

Issue #22 ships 10 permanent red-team regression tests backed by a raw-syscall C attack worker (`crates/pu-sandbox/tests/redteam/worker.c`), in addition to 7 crate unit tests and 14 Linux integration scenarios in `crates/pu-sandbox/tests/linux/mod.rs`:

| Red-team test | Attack vector verified |
| --- | --- |
| `rt_hostile_frames_quota_and_cut_fuzz` | 16 malformed reply variants (5-byte truncated header, `u32::MAX` length, bad magic/version/type, mid-body EOF, over-quota header, `SessionMeta` nonce mismatch, wrong reply type, trailing byte, and 6 recomputed-CRC `TensorCut` mutations), 64 MiB trickle wall-kill with zero quota leak, valid `Error` frame pass-through, and malformed request rejection without killing a live worker. |
| `rt_network_seccomp_catalog_fds_props` | Real local TCP listener gets 0 connections; all 6 socket families (`AF_INET`, `AF_INET6`, `AF_UNIX`, `AF_NETLINK`, `AF_PACKET`), `socketpair`, `connect`, `bind`, `sendto`, `sendmsg` return `EPERM`/`EBADF`; 50+ dangerous syscalls return `EPERM`; `clone3` returns `ENOSYS`; fds `3..64` are `EBADF`; exact rlimits, `NNP=1`, `seccomp=2`, `PDEATHSIG=SIGKILL`, and `cwd=.../scratch` verified. |
| `rt_filesystem_landlock_world_writable_shard` | Sets shard dirs `0777` and files `0666`, plants symlinks to `/etc/passwd` and `/tmp`, and attempts `O_WRONLY`, `O_RDWR`, `O_TRUNC`, `O_APPEND`, `O_RDONLY\|O_TRUNC`, `O_CREAT`, `O_TMPFILE`, `unlink`, `chmod`, `truncate`, `ftruncate`, `pwrite`, `fchmod`, `rmdir`, `mkdir`, `rename`, `link`, `symlink`, and `/tmp`/`../`/`/usr/lib`/`/proc/self/environ`/`/dev/null` access — all denied while read-only shard reads succeed. |
| `rt_scratch_quota_tmpfile_and_fsize` | Exhausts 64 lifetime create tickets across parent (40), forked child (23), and `O_TMPFILE` (1); verifies 65th create and post-`unlink` recreate both return `EDQUOT`; writes past 1 MiB with `SIGXFSZ` ignored and verifies `EFBIG` with file size `<= 1 MiB`. |
| `rt_memory_rlimit_wx_and_aggregate_tree` | Verifies 128 MiB `mmap` -> `ENOMEM`, `W+X` `mmap`/`mprotect` -> `EPERM`, `R+X` `mprotect` allowed, 2×36 MiB leader + reparented double-fork orphan -> `MemoryLimitExceeded`, and 3×24 MiB 3-level live tree -> `MemoryLimitExceeded` with all descendants reaped. |
| `rt_teardown_tree_and_fork_storm` | Spawns 3 children + 3 grandchildren under wall timeout, RAII `Drop`, and explicit `cancel()` (0 survivors); runs an active 2 ms/fork storm across a 200 ms wall deadline and scans `/proc` to prove zero surviving PIDs in the worker's process group. |
| `rt_canary_s6_logs_normal_cancel_abort_kill` | Injects `CANARY_PROMPT_9f8a7b`, `CANARY_KEY_3c4d5e`, and `CANARY_ACTIVATION_1a2b3c` through `Hello` nonces, `ReserveKv` `session_nonce` log hashing, `stdout`, >4 KiB `stderr` floods, and scratch files across normal exit, `SIGABRT`, and `SIGKILL` — asserts zero canary bytes appear in events, error `Display`, or `IsolationStatus`. |
| `rt_blocked_write_and_delayed_reply_deadline` | Blocks supervisor writing a 1.2 MB `ForwardReq` to a non-reading worker and delays replies past `max_wall_ms` (150 ms / 255 ms vs. 90 ms wall) — verifies `WallClockExceeded`, full quota restoration, and zero accepted late replies. |
| `rt_concurrent_mixed_lifecycle` | Runs 5 concurrent workers on one `Supervisor` ending via cross-thread `Cancellation`, RAII `Drop`, wall timeout, explicit `cancel()`, and idempotent `shutdown()`/`cancel()`/`wait()` — asserts exact `0` active reservations/sessions, zero surviving PIDs, and zero remaining scratch directories. |
| `rt_policy_edges_fail_closed` | Verifies pre-existing scratch is rejected and left untouched, `/proc` shard rejects cleanly without leaking scratch, scratch-inside-shard and symlink aliases return `InvalidPath`, invalid limits/`deny_network=false`/`disable_core_dumps=false`/`ClosedOpSet::NONE` return `InvalidPolicy`, and partial `ClosedOpSet` rejects disallowed ops before touching the wire. |

---

## 6. File & Test Map

| File | Responsibility |
| --- | --- |
| `crates/pu-sandbox/Cargo.toml` | Crate manifest (`pu-sandbox`, depends on `pu-proto`, `blake3`, `thiserror`, Linux `libc`) and `isolation` custom-harness integration test target. |
| `crates/pu-sandbox/src/lib.rs` | Public policy (`SandboxConfig`), `IsolationStatus`, `SandboxError`, `MEMORY_LIMIT_EXIT` (`71`), `SanitizedLogEvent`, `SupervisorLogger`, platform gating, and policy/log unit tests. |
| `crates/pu-sandbox/src/ops.rs` | `OPSET_VERSION` (`1`), 16-variant `Opcode` enum, `ClosedOpSet` bitmask validator, and closed-op unit tests. |
| `crates/pu-sandbox/src/linux/mod.rs` | Linux `Supervisor`, `SandboxedWorker`, `Cancellation`, single-flight `exchange()`, `valid_reply()`, and RAII `Drop`. |
| `crates/pu-sandbox/src/linux/launch.rs` | Pre-exec confinement pipeline (`setsid`, `NO_NEW_PRIVS`, `close_range`, optional namespaces & RO bind mounts, `capset`, `PR_SET_CHILD_SUBREAPER`, `PDEATHSIG`, `rlimits`, Landlock, seccomp, `execveat`) and mount-layer unit test. |
| `crates/pu-sandbox/src/linux/filter.rs` | Default-`EPERM` classic BPF seccomp compiler, `SCM_RIGHTS` listener handoff, `pu-quota` user-notification broker (`1` exec, `64` creates, `max_procs - 1` tasks), and ticket-budget unit test. |
| `crates/pu-sandbox/src/linux/filesystem.rs` | `openat2(RESOLVE_NO_SYMLINKS)` inode pinning, `0700` `Scratch` lifecycle with `(dev, ino)` verification, Landlock ABI 1+ ruleset builder, read-only remount flag translation, and remount-flag unit test. |
| `crates/pu-sandbox/src/linux/cgroup.rs` | Optional delegated cgroup v2 subtree (`memory.max`, `memory.oom.group = 1`, `pids.max`), OOM detection, and cleanup. |
| `crates/pu-sandbox/src/linux/monitor.rs` | `pu-watch` 5 ms watchdog, `/proc` aggregate tree `VmRSS` walker, `CPUCLOCK_PROF` attribution, non-blocking 4 KiB `stderr` ring, `Group::reap()`, `Reservation` accounting, and proc-entry unit test. |
| `crates/pu-sandbox/tests/isolation.rs` | Harness-free entry point acting as both the donor test runner and the real sandboxed worker executable (`PU_WORKER_FD`). |
| `crates/pu-sandbox/tests/linux/mod.rs` | 14 Linux integration scenarios (`happy`, `policy`, `S10` network/filesystem/opcodes/memory/orphan memory/child churn/kill during exchange/late cancel/CPU/teardown/concurrent cancel, `S6` canaries) plus parent fd-leak verification. |
| `crates/pu-sandbox/tests/redteam_issue_22.rs` | 10 permanent adversarial red-team regression tests covering framing, quota, seccomp, Landlock, memory, teardown, `S6` canaries, deadlines, concurrency, and fail-closed policies. |
| `crates/pu-sandbox/tests/redteam/worker.c` | Multi-mode raw-syscall C attack worker compiled once per run by `redteam_issue_22.rs`. |

### Exact test commands

```sh
cargo test -p pu-sandbox                         # All unit, integration, and red-team tests
cargo test -p pu-sandbox --lib                   # 7 unit tests
cargo test -p pu-sandbox --test isolation        # 14 Linux integration scenarios (with fd-leak check)
cargo test -p pu-sandbox --test redteam_issue_22 # 10 permanent adversarial red-team tests
python3 check.py                                 # Repo Python tests + offline Markdown link & parity check
git diff --check                                 # Whitespace and conflict-marker hygiene
```

[Architecture](../../ARCHITECTURE.md) · [Invariants](../../INVARIANTS.md) · [Security](../../SECURITY.md) · [Protocol](../PROTOCOL.md) · [Roadmap](../../ROADMAP.md)

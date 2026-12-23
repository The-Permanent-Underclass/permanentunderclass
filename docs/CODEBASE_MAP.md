# Codebase Map

Permanent Underclass splits every node into two planes:

1. **Rust Control & Transport Plane (`crates/`)** — owns networking (Tor v3 only), wire framing, BLAKE3 shard verification, worker sandboxing, session routing, and failover.
2. **Python ML Execution Plane (`python/`)** — owns real PyTorch transformer layer math, `safetensors` loading, model planning, and DiLoCo training loops inside network-isolated worker processes.

## At a Glance

| Module | Language | What it does | Start reading here | Fast test command |
| --- | --- | --- | --- | --- |
| `crates/pu-node` | Rust | **Runnable CLI binary** (`donor`, `client`, `pilot`) wiring all crates together into a live Tor inference node. | [`src/main.rs`](../crates/pu-node/src/main.rs) | `cargo test -p pu-node --bin pu-node` |
| `crates/pu-proto` | Rust | Bounded binary wire protocol (`PU01`). Validates headers and reserves quotas before allocating payload bytes. | [`src/frame.rs`](../crates/pu-proto/src/frame.rs) | `cargo test -p pu-proto` |
| `crates/pu-net` | Rust | Tor v3 `.onion` dialer/listener with per-session stream isolation and mutually pinned Ed25519 TLS 1.3. Zero clearnet fallback. | [`src/stream.rs`](../crates/pu-net/src/stream.rs) | `cargo test -p pu-net` |
| `crates/pu-shards` | Rust | BLAKE3 content-addressed `safetensors` shard splitter, Merkle manifest verifier, and reassembler. | [`src/lib.rs`](../crates/pu-shards/src/lib.rs) | `cargo test -p pu-shards` |
| `crates/pu-sandbox` | Rust | Linux worker isolation: no-network namespace, Landlock read-only weights, seccomp-BPF allowlist, cgroup limits, opt-in NVIDIA device pass-through. | [`src/lib.rs`](../crates/pu-sandbox/src/lib.rs) | `cargo test -p pu-sandbox` |
| `crates/pu-supervisor` | Rust | Launches sandboxed Python workers over local IPC and enforces memory/runtime bounds. | [`src/launcher/mod.rs`](../crates/pu-supervisor/src/launcher/mod.rs) | `cargo test -p pu-supervisor` |
| `crates/pu-verify` | Rust | Verifies donor outputs via exact replay or probabilistic spot-checking with calibrated tolerances. | [`src/lib.rs`](../crates/pu-verify/src/lib.rs) | `cargo test -p pu-verify` |
| `crates/pu-client` | Rust | Client session state machine, durable commit-before-reveal journal, and standby failover on donor crash/timeout. | [`src/route.rs`](../crates/pu-client/src/route.rs) | `cargo test -p pu-client` |
| `python/pu_worker` | Python | Real PyTorch transformer stage worker (CPU FP32 default, opt-in CUDA BF16/FP16) with KV cache and zero network access. | [`worker.py`](../python/pu_worker/worker.py) | `pytest python/pu_worker/tests` |
| `python/pu_planner` | Python | Computes model weight/KV memory budgets and plans layer splits across heterogeneous consumer machines. | [`planner.py`](../python/pu_planner/planner.py) | `pytest python/pu_planner/tests tests/test_planner*.py` |
| `python/pu_diloco` | Python | WAN-tolerant DiLoCo outer-step training prototype with Byzantine-robust aggregation and BLAKE3 checkpoint lineage. | [`runner.py`](../python/pu_diloco/runner.py) | `pytest python/pu_diloco/tests` |
| `contracts/fixtures` | JSON | Shared model-config fixtures tested by both Rust (`pu-shards`) and Python (`pu_planner`). | [`planner-v1.json`](../contracts/fixtures/planner-v1.json) | `cargo test -p pu-shards --test planner_contract` |
| `site/concepts/welcome` | HTML/CSS/JS | Source for the public website (`permanentunderclass.me`), packaged via `python3 site/concepts/publish.py`. | [`index.html`](../site/concepts/welcome/index.html) | `python3 site/concepts/publish.py` |

## Key Project Docs

- **[INVARIANTS.md](../INVARIANTS.md)** — The 8 non-negotiable rules (`INV-1`–`INV-8`) every PR must respect.
- **[ARCHITECTURE.md](../ARCHITECTURE.md)** — How the Rust control plane and Python ML plane talk to each other.
- **[ROADMAP.md](../ROADMAP.md)** — Milestones `M0`–`M4` and exact pass criteria.
- **[SECURITY.md](../SECURITY.md)** — Threat model and negative security tests (`S1`–`S10`).
- **[docs/PROTOCOL.md](PROTOCOL.md)** & **[docs/TRAINING.md](TRAINING.md)** — Wire format and distributed training specifications.
- **[docs/agent-docs/](agent-docs/README.md)** — Deep long-form per-crate reference manuals (useful for coding agents and maintainers digging into a specific crate).

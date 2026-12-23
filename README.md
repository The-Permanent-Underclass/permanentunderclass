<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/readme-dark.svg">
    <img src="docs/brand/readme-light.svg" alt="Permanent Underclass" width="420">
  </picture>
</h1>

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference and training.

**Permanent Underclass** is an open-source, Tor-native distributed inference and training network for open-weight AI models. Instead of renting centralized cloud clusters, volunteers pool ordinary computers — each machine holds a slice of a model's layers inside a network-isolated sandbox, while your own machine keeps your prompt, tokenizer, and final sampling local.

## What works today vs. what's next

We keep status strictly honest — everything listed as working is backed by automated tests in this repo:

| Area | Status | What exists today |
| --- | --- | --- |
| **Core Transport & Framing (`pu-proto`, `pu-net`)** | **Working** | Bounded binary `PU01` framing, Tor v3 `.onion` dialer/listener, per-session stream isolation, pinned Ed25519 TLS 1.3, zero clearnet fallback (`S1`, `S2`). |
| **Content-Addressed Shards (`pu-shards`)** | **Working** | BLAKE3 Merkle manifests and `safetensors` layer splitter/verifier with strict bounds checks. |
| **Isolated Worker Sandbox (`pu-sandbox`, `pu-supervisor`, `pu_worker`)** | **Working (Linux CPU)** | Linux Landlock + seccomp + no-network namespace sandbox running real PyTorch transformer layer splits. Opt-in NVIDIA CUDA/BF16 pass-through is implemented and CPU-tested (awaiting live multi-host GPU pilot). |
| **End-to-End Node & Live Tor Pilot (`pu-node`)** | **Working (single-host Tor CPU)** | Runnable `pu-node donor` / `client` / `pilot` binary. Verified single-host private C-Tor pilot matching single-process PyTorch reference token-for-token with crash, timeout, and fault failover (`INV-5`, `S5`, `S10`). |
| **Distributed Training Prototype (`pu_diloco`)** | **Working (local prototype)** | WAN-tolerant DiLoCo outer-step training loop with Byzantine filtering and BLAKE3 `parent -> child` checkpoint lineage. |
| **Decentralized Discovery & Multi-Host MoE Network (`M2`)** | **Next up** | Onion DHT / peer discovery, two-host+ real GPU pilots, Apple Silicon / MLX & llama.cpp backends, sparse MoE routing, and a local OpenAI-compatible API. |
| **Confidential Compute Tier (`Tier 1`)** | **Fail-closed stub** | Requests for Tier 1 fail closed locally (`CONFIDENTIAL_UNAVAILABLE`, 0 bytes sent) until attested enclave routing is built. |

## 5-Minute Quickstart

```sh
git clone https://github.com/The-Permanent-Underclass/permanentunderclass.git
cd permanentunderclass

# 1. Run fast repo & planner checks (works on Linux, macOS, and Windows)
python3 check.py

# 2. Build & test all Rust crates (Linux required for sandbox/Tor integration tests)
cargo test --workspace

# 3. Run Python worker & training tests (requires PyTorch + safetensors + pytest)
pytest

# 4. Run the real end-to-end private C-Tor split-inference pilot (Linux + tor installed)
PU_NODE_LIVE_TOR=1 cargo test -p pu-node --test pilot
```

Or use the helper script: `./scripts/dev.sh check | rust | python | pilot | site`.

## Where to Start Contributing

Whether you are contributing directly or pairing with a coding agent:

1. **Read the 2-minute [Codebase Map](docs/CODEBASE_MAP.md)** to see what each Rust crate and Python package owns.
2. **Skim [INVARIANTS.md](INVARIANTS.md)** (the 8 non-negotiable rules: Tor-only transport, verified shards, honest privacy tiers, isolated workers, etc.).
3. **Read [CONTRIBUTING.md](CONTRIBUTING.md)** (and [AGENTS.md](AGENTS.md) if you are using an AI coding agent).
4. **Claim an open [`good first issue`](https://github.com/The-Permanent-Underclass/permanentunderclass/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/The-Permanent-Underclass/permanentunderclass/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) issue**, comment with your short plan, and open a small, focused PR.

## Key Documents

| Document | Purpose |
| --- | --- |
| [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md) | 2-minute tour of every crate, Python package, entry file, and test command. |
| [INVARIANTS.md](INVARIANTS.md) | The 8 non-negotiable architectural invariants and Tier 0 / Tier 1 privacy model. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System topology and Rust control plane ↔ Python ML worker boundary. |
| [ROADMAP.md](ROADMAP.md) | Milestones (`M0`–`M4`) and exact pass criteria. |
| [SECURITY.md](SECURITY.md) | Threat model and negative security test suite (`S1`–`S10`). |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to claim an issue, run tests, and submit a clean PR. |
| [AGENTS.md](AGENTS.md) | Guardrails for AI coding agents contributing to this repository. |

---

Apache-2.0 · Website: [permanentunderclass.me](https://permanentunderclass.me/) · [Protocol Spec](docs/PROTOCOL.md) · [Training Spec](docs/TRAINING.md) · [Prior Art](docs/PRIOR_ART.md) · [ADRs](docs/ADR.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/readme-dark.svg">
    <img src="docs/brand/readme-light.svg" alt="Permanent Underclass" width="420">
  </picture>
</h1>

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference and training.

Permanent Underclass is a permissionless, Tor-native distributed inference and distributed training network for frontier open-weight models. It evolves the Petals paradigm to run modern 200 GB–1 TB+ dense and MoE models across consumer hardware, and extends the same donor pool into collective distributed pretraining and fine-tuning.

## Why this exists

1. **Weights outgrew single consumer machines.** Frontier open-weight MoE models require 500 GB–1 TB of weights plus KV cache. No single laptop or desktop GPU holds them; pooling consumer machines across WAN links is the only way individuals run or train them without renting centralized cloud clusters.
2. **Centralized model access is closing.** Regulatory gates (e.g., TRACE Act identity/IP logging for downloads) and frontier-lab pretraining restrictions turn "open weights" into a gated API. Weights, checkpoints, and public datasets must move as content-addressed shards over anonymous transport with zero accounts and zero hub dependency.
3. **Distributed training must catch up to distributed inference.** Running existing weights is half the problem. Pooling consumer GPUs and high-RAM desktops with WAN-tolerant training (DiLoCo / Local-SGD + pipeline parallelism + Byzantine-robust aggregation) lets the community train and refine new frontier models independently.

## Architecture at a glance

- **Control & Transport Plane (Rust):** Tor v3 onion transport with per-session stream isolation, pinned Ed25519 peer identities, bounded wire framing, BLAKE3 content-addressed shard store, peer discovery, session state machine, and worker subprocess supervision.
- **ML Execution Plane (Python / PyTorch, optional llama.cpp / Candle inference workers):** Real model layer execution (`safetensors` / GGUF), KV-cache management, speculative decoding, and DiLoCo / pipeline-parallel training loops running inside network-isolated worker processes.
- **Dual Workloads, Shared Substrate:**
  - **Distributed Inference:** Pipeline-parallel layer stages across donor nodes, local client tokenization/sampling, verified execution (arithmetic-class exact replay or optimistic spot-checking), and committed-prefix failover on peer drops.
  - **Distributed Training:** WAN-tolerant outer-step training (DiLoCo / Local-SGD) and pipeline microbatching over public datasets, content-addressed `parent -> child` checkpoint lineage, Byzantine-robust aggregation, and probabilistic replay audits.

## Read first

| Document | What it defines |
| --- | --- |
| [INVARIANTS.md](INVARIANTS.md) | The 8 non-negotiable architectural invariants, Tier 0/Tier 1 confidentiality model, and explicit non-goals. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | System topology, Rust daemon vs. ML worker IPC boundary, shard store, and execution flow. |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | Wire framing, tensor cut formats, session state machine, verification, and failover. |
| [docs/TRAINING.md](docs/TRAINING.md) | Distributed pretraining and fine-tuning protocol, Byzantine aggregation, and checkpoint lineage. |
| [ROADMAP.md](ROADMAP.md) | Concrete engineering milestones (`M0` through `M4`) and exact pass criteria. |
| [SECURITY.md](SECURITY.md) | Adversary model, cryptographic/process boundaries, and negative security test suite (`S1`–`S10`). |
| [CONTRIBUTING.md](CONTRIBUTING.md) | How to claim an `M0`/`M1` issue, build, verify, and ship PRs. |

## Current status & build order

The repository specification, invariants, and milestone issues are locked and ready for implementation. **We are starting `M0` (Two-Node Tensor Split) and `M1` (Tor v3 Transport & Isolation) now.**

- **Next up (`M0`):** Wire framing + bounded parser, BLAKE3 `safetensors` shard splitter/verifier, 2-process real model layer cut over local IPC/loopback, and first DiLoCo outer-step prototype.
- **Next up (`M1`):** Rust Tor v3 onion dialer/listener with strict stream isolation, pinned peer keys, and `S1` zero-leak negative tests.
- **Jump in:** Browse open [help wanted issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22), read [INVARIANTS.md](INVARIANTS.md) and [ARCHITECTURE.md](ARCHITECTURE.md), and claim a module.

## Verification

```sh
python check.py
```

Runs the repository test suite and offline Markdown link/anchor checks.

---

Apache-2.0. Prior art references: [docs/PRIOR_ART.md](docs/PRIOR_ART.md). Additional references: [docs/ADR.md](docs/ADR.md) · [docs/glossary.md](docs/glossary.md) · [AGENTS.md](AGENTS.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

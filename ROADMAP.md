# Roadmap

Build order for Permanent Underclass. Every milestone ends with runnable software and automated verification tests, not paper reports. Milestones stack cleanly so contributors can claim independent modules in parallel.

## M0: Two-Node Tensor Split & Core Foundations

**Goal:** Prove real frontier-architecture model execution split across two separate processes/hosts with content-addressed shards, bounded wire framing, and a working DiLoCo outer-step prototype—zero toy integer math.

| Module | Deliverable | Pass criteria |
| --- | --- | --- |
| **Wire Framing (`pu-proto`)** | Length-prefixed binary protocol for typed tensor cuts (`FP32`/`BF16`/`int32`), control messages, and pre-allocation bounds checks. | Round-trip serialization tests pass; oversize/malformed headers reject before payload allocation (`S2`). |
| **Shard Store (`pu-shards`)** | CLI + library splitting a real Hugging Face `safetensors` model into layer-range shards with a BLAKE3 Merkle manifest. | Split -> verify -> reassemble matches original weights byte-for-byte; 1 flipped bit rejects shard load (`S2`). |
| **Worker IPC & Two-Process Split** | Rust supervisor ↔ isolated Python/PyTorch worker IPC executing real transformer layers (e.g., Qwen/Llama small-to-medium test model) split `[0, k)` and `[k, L)` across two worker processes. | Multi-token generation + KV cache matches single-process reference within documented backend tolerance; killed worker triggers clean error. |
| **Real Model Sizing CLI** | Tool reading real Hugging Face `config.json` + `model.safetensors.index.json` to compute exact per-layer weights, KV cache at target context, and feasible consumer-fleet cuts. | Produces exact memory plans for real dense and MoE manifests (e.g., 70B dense, ~671B–1T MoE); exits non-zero on infeasible fleets. |
| **DiLoCo Prototype** | Multi-worker local training loop running `H` inner AdamW steps on disjoint public data slices, computing outer pseudo-gradients, applying coordinate-wise trimmed mean, and advancing a BLAKE3-pinned checkpoint. | Loss decreases over multiple outer rounds; injecting a 100× poisoned worker gradient is filtered without diverging; duplicate round submission is rejected (`S9`). |

**Exit gate:** Two separate processes execute real transformer layer cuts over bounded frames with BLAKE3-verified shards, and the DiLoCo prototype survives a Byzantine worker injection.

---

## M1: Tor v3 Transport & Host Isolation

**Goal:** Move all node-to-node traffic onto Tor v3 onion circuits with strict stream isolation, pinned peer keys, and sandboxed worker execution.

| Module | Deliverable | Pass criteria |
| --- | --- | --- |
| **Onion Transport (`pu-net`)** | Rust Tor v3 dialer/listener (Arti or local Tor SOCKS5/control integration), fresh stream isolation per session, mutually pinned TLS 1.3 + Ed25519 peer identities. | Two hosts exchange M0 tensor cuts over Tor onion services; `S1` test suite proves zero clearnet fallback, zero external DNS, and immediate refusal on wrong pinned key or dead proxy. |
| **Worker Sandbox (`pu-sandbox`)** | Subprocess isolation for ML workers: no-network namespace, read-only weight mounts, hard RSS/CPU/time limits, clean cancellation + resource teardown. | `strace`/`netstat` confirms zero outbound network syscalls from worker; OOM/timeout kills worker cleanly with zero leaked KV reservations (`S6`, `S10`). |
| **Session State Machine & Failover** | Client commit journal `(prefix, sampler_state, kv_anchors)`, attempt/generation tracking, and single-stage replacement recovery over Tor. | Killing a middle donor mid-generation triggers replacement draw + committed-prefix replay with identical continuation; late reply from killed peer is rejected (`S5`). |

**Exit gate:** Two real hosts run multi-token split inference over live Tor v3 onion circuits, survive a mid-generation worker kill, and pass `S1`, `S2`, `S5`, `S6`, and `S10`.

---

## M2: Frontier MoE Inference Network

**Goal:** Scale from two manual hosts to a multi-node decentralized inference network serving frontier ≥200 GB–1T MoE open-weight models across heterogeneous consumer hardware.

| Module | Deliverable | Pass criteria |
| --- | --- | --- |
| **Decentralized Discovery & Placement** | Onion DHT / multi-authority bootstrap directory publishing signed peer capability records; scarce-block placement advisor + unbiased randomized client route selection. | Dropping any single bootstrap/directory node keeps fresh clients discovering routes (`S7`); peer advertising 10× fake speed does not skew draw probability (`S4`). |
| **MoE & Speculative Decoding Support** | Sparse MoE expert-sharded cuts (preserving exact `int32` expert IDs + router weights), chunked prefill, and fixed-width speculative decoding with verified prefix rewind. | Frontier MoE architecture executes split across ≥4 heterogeneous consumer boxes; rejected draft tokens cleanly rewind KV cache (`S3`). |
| **Verification Layer** | Same-arithmetic-class deterministic replay mode + optimistic probabilistic spot-checking (bounded FP tolerance + exact discrete index checks). | Corrupted logit or expert index injected by a malicious donor is caught before commit or on spot-check, blacklisting the peer for the session (`S3`). |
| **OpenAI-Compatible Local API** | Loopback-only (`127.0.0.1`) HTTP API with local capability token, `Host`/`Origin` CSRF checks, and streaming token output. | Standard local coding agents / CLI tools run real multi-turn tasks against the distributed network. |

**Exit gate:** A frontier open-weight model (≥200 GB at 4-bit) runs end-to-end across independent consumer machines over Tor with verified failover and local API streaming.

---

## M3: Distributed WAN Training Network

**Goal:** Run real collaborative pretraining and fine-tuning across voluntary consumer GPUs and high-RAM desktops over Tor WAN links.

| Module | Deliverable | Pass criteria |
| --- | --- | --- |
| **WAN DiLoCo + Pipeline Workers** | Production training coordinator/peer protocol supporting both data-parallel DiLoCo (models fitting 1 node) and pipeline-parallel DiLoCo groups (frontier models split across nodes) with 8-bit/Top-K pseudo-gradient compression. | Multi-host Tor training run converges on a public dataset (e.g., FineWeb/code subset) matching centralized baseline loss within expected DiLoCo efficiency bounds. |
| **Byzantine Aggregation & Replay Audits** | Commit-reveal pseudo-gradient submission, norm clipping + coordinate trimmed mean / geometric median, public validation-loss gating, and random deterministic replay audits of contributor outer steps. | Simulated 20% Byzantine worker coalition injecting poisoned/random updates fails to degrade validation loss; audited cheaters are caught and evicted (`S9`). |
| **Checkpoint Distribution & Resume** | Content-addressed `parent -> child` checkpoint torrent/onion swarm with atomic step advancement and churn-resilient joining. | New donor joins mid-run by fetching latest BLAKE3 checkpoint from peers and contributes valid outer steps with zero central server. |

**Exit gate:** Independent consumer machines collaboratively advance a public model checkpoint over Tor while filtering Byzantine updates and tolerating continuous node churn.

---

## M4: Tier 1 Confidential Execution & Optional Incentives

**Goal:** Add hardware-attested confidential routes for private prompts/data (`INV-4` Tier 1) and a decoupled anonymous incentive plugin (`INV-8`).

| Module | Deliverable | Pass criteria |
| --- | --- | --- |
| **Tier 1 Attested Routes** | Remote attestation verification for confidential GPU/CPU TEEs (e.g., NVIDIA Confidential Computing / Intel TDX / AMD SEV-SNP) integrated into client admission, with strict fail-closed refusal if unavailable. | Client verifies enclave attestation locally before sending encrypted inputs; missing/invalid attestation aborts locally with zero downgrade to Tier 0 (`S8`). |
| **Cryptographic Privacy Benchmarks** | Reproducible benchmark harness evaluating viable MPC/HE schemes as hardware/algorithms mature against the Tier 1 latency/memory gate. | Clear pass/fail numbers published against real cut shapes. |
| **Pluggable Anonymous Settlement** | Decoupled non-custodial incentive interface (e.g., Monero / blind e-cash) that settles verified work without linking client sessions or leaking route topology. | Core network continues working unchanged with settlement disabled; enabled plugin passes double-spend and route-unlinkability audits. |

[Invariants](INVARIANTS.md) · [Architecture](ARCHITECTURE.md) · [Protocol](docs/PROTOCOL.md) · [Training](docs/TRAINING.md) · [Contributing](CONTRIBUTING.md)

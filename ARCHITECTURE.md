# System Architecture

Permanent Underclass splits every node into two strictly separated planes: a **Rust control & transport daemon** and an **isolated ML execution worker**. Only the Rust daemon touches sockets, Tor, peer identities, and disk-level shard verification; the ML worker holds read-only weight shards, executes closed tensor operations, and has zero network access.

```mermaid
flowchart LR
    subgraph ClientNode["Client Node (Requester)"]
        UI["Local API / CLI\n(127.0.0.1 + cap token)"]
        Tok["Local Tokenizer & Sampler"]
        Coord["Rust Session Orchestrator\n(Plan, Route, Commit Journal, Failover)"]
        CTor["Rust Tor v3 Transport\n(Stream-Isolated Onion Circuits)"]
        UI --> Tok --> Coord --> CTor
    end

    subgraph DonorNode["Donor Node (Worker)"]
        DTor["Rust Tor v3 Listener\n(Pinned Ed25519 + Bounded Framer)"]
        Sup["Rust Supervisor & Shard Store\n(BLAKE3 Verified, Read-Only Mount)"]
        Worker["Isolated ML Worker Process\n(PyTorch / llama.cpp, No-Net, rlimits)"]
        DTor --> Sup -->|Local IPC / Shared Mem| Worker
    end

    CTor <-->|"Tor v3 Onion + Pinned TLS 1.3\n(Per-Session Isolated Streams)"| DTor
```

## Two-plane architecture

### 1. Control & Transport Plane (Rust)

Owns all untrusted network input, cryptography, routing, and process supervision:

| Component | Responsibility |
| --- | --- |
| **Transport (`pu-net`)** | Tor v3 onion dialer/listener (Arti or local Tor SOCKS5/control port), fresh stream isolation per assignment, mutually pinned TLS 1.3 with Ed25519 peer keys, zero direct IP / clearnet DNS (`INV-3`, `S1`). |
| **Wire Framer (`pu-proto`)** | Header-first bounded frame decoding: validates magic, version, message type, tensor shape/dtype, and byte quotas *before* allocating payload buffers (`S2`). |
| **Shard Store (`pu-shards`)** | Content-addressed BLAKE3 Merkle manifests over `safetensors` / GGUF layer slices and dataset shards. Verifies chunk digests on download and before mapping read-only into workers (`INV-2`). |
| **Discovery & Planner (`pu-route`)** | Decentralized peer discovery over onion (Kademlia DHT / signed seed authorities), aggregate capacity planning (EXO pending-allocation accounting + Petals scarce-block placement), randomized peer selection without speed-bias capture. |
| **Supervisor & Session Engine (`pu-node`)** | Spawns isolated ML worker subprocesses, enforces RAM/CPU/wall-clock caps, maintains durable client commit journals, drives mid-stream failover and spot-check verification. |

### 2. ML Execution Plane (Python / PyTorch, optional llama.cpp / Candle)

Owns real tensor math for modern frontier models:

| Backend | Role |
| --- | --- |
| **PyTorch + `safetensors` worker** | Primary backend for both **day-0 frontier model inference** (DeepSeek, Qwen, Llama, sparse MoE routing, custom architectures) and **distributed training** (autograd, DiLoCo inner loops, gradient accumulation, activation checkpointing, 8-bit/FP8 optimizers). |
| **Native inference worker (`llama.cpp` / `candle`, optional)** | Lightweight low-overhead worker for CPU/consumer-GPU quantized inference once wire cut contracts stabilize. |

The worker speaks a minimal typed local IPC protocol (Unix domain socket / named pipe + optional shared memory for large activations) to the Rust supervisor. It receives `(op, tensor_buffers, kv_handle, attempt_id)` and returns `(output_tensors, router_indices, digest)`. It never parses network packets, never dials sockets, and never sees peer routes or wallets (`INV-7`).

### Local split inference (`pu-supervisor` + `python/pu_worker`)

On 64-bit little-endian Linux (x86_64, aarch64, riscv64), [pu-supervisor](crates/pu-supervisor/src/main.rs) launches two CPU workers through `pu-sandbox`. On other targets, the binary reports `ERR_UNSUPPORTED_PLATFORM` and exits with status 1 before reading arguments, opening weights or starting Python.

Each worker has a private Unix socketpair, read-only access to its own verified stage, a 4 GiB address-space cap, 60 CPU seconds and 120 seconds of wall time. The [local client](python/pu_worker/client.py) handles tokenization, embeddings, final RMSNorm, logits and sampling. This is a local Tier 0 execution boundary, not a network listener or a Tier 1 route.

Use a CPython virtual environment with CPU PyTorch, NumPy, safetensors and blake3. Install Transformers and pytest for the independent HF reference. Run `cargo build -p pu-supervisor -p pu-shards` and `pytest python/pu_worker/tests`. The tests build local models without a hub download. For an existing [split store](docs/agent-docs/pu-shards.md), choose a published shard boundary `k` and supply the original digest-bound HF config:

```python
from python.pu_worker import SplitModel

with SplitModel("store/manifest.json", "hf/config.json", k,
                supervisor="target/debug/pu-supervisor") as model:
    completion = model.generate(text, local_tokenizer, count=8)
```

`k` must be a positive Python `int` naming a legal cut. `reserve(max_tokens, batch_size)`, `forward(token_ids)`, `rewind(new_pos)` and `free()` expose the single-flight API. `forward` returns FP32 logits even under CPU autocast. `Rejected` leaves the current cursor unchanged. `AttemptFailed` closes the assignment, including when local processing fails after a worker acknowledgement. See the [local wire contract](docs/PROTOCOL.md#6-local-supervisor--ml-worker-ipc-inv-7).

## Core data flows

### Distributed inference (Petals-successor for frontier MoEs)

1. **Plan & Route:** Client loads the signed model manifest (layer byte sizes, legal cut boundaries, KV-cache footprint at target context, architecture metadata). Client selects a pipeline of donor nodes covering `[0, L)` with randomized selection over eligible peers hosting the needed stages, plus standby replacements.
2. **Client Boundary:** Client always runs tokenization and final sampling locally. For models where `embed` + `lm_head` exceed lightweight client RAM (e.g., 256k vocab × 32k hidden = ~16–32 GB), the client may either hold them locally (high-RAM client) or delegate them as pinned boundary stages (Tier 0: explicitly disclosed; Tier 1: inside attested TEE/protected route).
3. **Pipeline Forward + KV Reservation:** Client streams typed activation cuts (`[tokens, hidden]`, `int32` positions, MoE `int32` expert IDs + router weights, speculative draft masks) across stages over isolated onion streams. Each stage reserves bounded per-session KV cache up front.
4. **Verification:** Depending on stage policy, outputs are checked via same-arithmetic-class deterministic replay or optimistic probabilistic spot-checking (replaying a random fraction of steps/cuts on an independent donor and comparing discrete indices exactly + FP activations within bounded tolerance). See [docs/PROTOCOL.md](docs/PROTOCOL.md).
5. **Commit Before Reveal:** Client samples the next token locally, writes `(committed_prefix, sampler_state, kv_anchors)` to its local decision journal, then streams the token to the caller.
6. **Failover & Recovery:** If any donor stalls past deadline, drops, or fails a verification check, the client freezes the attempt, excludes the peer for the session, draws a replacement for the failed stage span, replays the committed prefix to rebuild KV state, increments `generation`, and resumes. Late packets from dead attempts are discarded (`S5`).

### Distributed training (collective pretraining & fine-tuning)

Training reuses the exact same Tor transport, BLAKE3 shard store, and isolated worker sandbox, but uses **WAN-tolerant outer-step synchronization (DiLoCo / Local-SGD)** combined with **pipeline parallelism** when a model exceeds single-node memory:

1. **Round Pinning:** A training round pins `(parent_checkpoint_digest, dataset_manifest_digest, round_id, inner_steps H, optimizer_config)`.
2. **Local / Pipeline Inner Steps:** Donor workers (or small pipeline groups for models larger than one node's VRAM) fetch disjoint public data shards by BLAKE3 digest and run `H` local optimization steps (e.g., `H = 50–500`), dramatically amortizing Tor WAN latency.
3. **Pseudo-Gradient Commit & Aggregation:** Workers compute their outer pseudo-gradient (`theta_parent - theta_local`), compress it (8-bit / Top-K / DeMo), and submit a signed hash commitment before opening.
4. **Byzantine Filtering & Audit:** Aggregators apply norm clipping and coordinate-wise trimmed mean / geometric median, gate the candidate child checkpoint on a public held-out validation shard, and randomly audit a fraction of contributor pseudo-gradients via deterministic replay from `(parent_checkpoint, shard_slice, seed)`.
5. **Idempotent Lineage Commit:** Accepted rounds publish a new content-addressed `child_checkpoint_digest`. Replayed or duplicate submissions for an already-applied `(parent, round_id)` are rejected (`INV-6`, `S9`).

Full training specification: [docs/TRAINING.md](docs/TRAINING.md).

## Engineering lessons baked into the design

Key operational constraints carried forward from prior prototypes and upstream systems ([docs/PRIOR_ART.md](docs/PRIOR_ART.md)):

- **Header-first bounded framing:** Validate message length, tensor dimensions, and memory quotas before allocating buffers so a malformed peer cannot OOM a donor or client.
- **FP32 bit-drift reality:** Different execution paths can pick the same argmax token even when >99% of FP32 logits differ in low bits. Verification must explicitly distinguish *exact arithmetic-class replay* from *bounded-tolerance cross-backend spot checks*, and never rely solely on matching top-1 argmax.
- **Strict Tor stream isolation:** Every role and assignment gets a fresh SOCKS isolation credential and pinned Ed25519 identity; disconnect paths must aggressively reclaim KV reservations and worker memory to prevent leaks under churn.
- **Placement != Peer Selection:** Capacity planning (layer byte sizes, pending memory accounting, scarce-block balancing) runs on aggregate hardware classes without peer IDs. Individual peer assignment uses unbiased randomized draws so malicious peers cannot game selection by advertising fake speed.

## Key boundary numbers (frontier scale anchors)

| Quantity | Frontier MoE (~1T, 256k vocab, 32k hidden) | Implication |
| --- | ---: | --- |
| 4-bit / 8-bit weights | ~500 GB / ~1 TB | Requires multi-node pipeline + expert sharding across consumer boxes. |
| Single hidden vector (FP32 / BF16) | 32 KiB / 16 KiB per token | Cheap per hop; latency is dominated by Tor RTT (`100–350 ms/hop`), favoring speculative decoding and batched/prefill chunking. |
| Full vocab logits (256k FP32) | 1 MiB per sampled position | Expensive to ship uncompressed over Tor; use top-K/top-P filtered return or BF16/quantized logit transport where appropriate. |
| Shared attention keys + positions | 24 KiB + 8 KiB/row | Must be explicitly typed in cut schemas, including sparse attention past 2,048 tokens. |

[Invariants](INVARIANTS.md) · [Protocol](docs/PROTOCOL.md) · [Training](docs/TRAINING.md) · [Roadmap](ROADMAP.md) · [Prior Art](docs/PRIOR_ART.md)

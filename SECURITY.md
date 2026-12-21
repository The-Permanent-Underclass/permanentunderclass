# Security

## Reporting a vulnerability

Report security or privacy issues privately first: use GitHub's **Report a vulnerability** button on the Security tab, or email `support@permanentunderclass.me` with subject `report` and no sensitive details to open an encrypted channel.

Never post private keys, real user prompts, network captures, or live onion addresses in issues, PRs, commits, or CI logs.

## Adversary model

The design explicitly separates four adversary tiers:

| Tier | Capability | Network stance |
| --- | --- | --- |
| **A1 — Network / Censor / Hub** | Blocks model hubs, logs IPs, demands downloader accounts, inspects ISP clearnet traffic. | **Defended (`INV-2`, `INV-3`).** Content-addressed peer shards over Tor v3 onion circuits; zero accounts, zero clearnet fallback, zero external DNS. |
| **A2 — Malicious / Byzantine Donor** | Runs up to a bounded fraction of donor nodes; returns corrupted logits, skips layers, drops mid-generation, sends poisoned training gradients, or attempts host/client DoS. | **Defended (`INV-5`, `INV-6`, `INV-7`).** Bounded header-first framing, verification/spot-checking, failover from committed prefix, Byzantine-robust training aggregation + replay audits, strict worker sandboxing. |
| **A3 — Curious / Colluding Route Operators** | Logs everything their nodes see (activations, router indices, gradients, session metadata) and attempts text/data inversion. | **Tier-dependent (`INV-4`).** Tier 0 explicitly does *not* hide content from colluding route operators (protects identity/IP only). Tier 1 defends content via attested TEEs or approved cryptographic schemes and fails closed if unavailable. |
| **A4 — Global Passive Adversary / Compromised Client** | Observes both ends of Tor circuits for end-to-end timing correlation, or owns the requester's local OS. | **Explicit non-goal.** Documented honestly in [INVARIANTS.md](INVARIANTS.md#explicit-non-goals). |

## Hard security boundaries

### 1. Transport (`INV-3`)

- Every production peer-to-peer connection uses Tor v3 onion circuits: discovery, shard fetch, inference/training RPCs, verification, and repair.
- Zero clearnet IP dials, zero external DNS resolution, zero LAN mDNS/UPnP/NAT-traversal fallbacks in production binaries. Localhost/LAN harnesses are compile-time test-only (`#[cfg(test)]` / dedicated dev-test feature flag disabled in release builds).
- Client dials out only; local HTTP/RPC API binds strictly to `127.0.0.1` with a local capability token and `Host`/`Origin` CSRF enforcement.
- Fresh Tor SOCKS stream isolation per assignment/role. Mutually pinned TLS 1.3 with Ed25519 peer keys inside onion circuits.
- Logs record counters and error codes only—never prompts, activations, raw tensors, keys, or peer route graphs.

### 2. Wire framing & resource bounds (`INV-7`)

- All wire decoding happens in memory-safe Rust (`pu-proto`) using strict header-first validation: check protocol version, message type, tensor shape/dtype, and per-session byte/memory quotas *before* allocating payload buffers.
- Every RPC carries `(session_nonce, attempt_id, generation, stage_id, position, deadline)`. Stale, duplicate, or out-of-order frames are dropped before reaching the ML worker.

### 3. Donor host isolation (`INV-7`)

- Workers execute only a closed, versioned set of model/tensor operations. Arbitrary user-uploaded code, pickle deserialization, or untrusted custom Python kernels are forbidden (`safetensors` / verified formats only).
- Worker subprocesses run with read-only weight mounts, hard RSS/CPU/wall-clock limits, and **no network namespace** (`CLONE_NEWNET` / OS equivalent). Only the Rust supervisor holds sockets and Tor credentials.
- **GPU boundary note:** When delegating to a GPU (`/dev/nvidia*`, Vulkan, Metal), kernel-level GPU driver isolation is weaker than pure CPU `seccomp`. Donors must still enforce closed-op dispatch, bounded VRAM allocations, zero host-filesystem write access, and zero outbound network access from the worker process.

### 4. Verification & recovery (`INV-5`, `INV-6`)

- **Inference:** Verification checks discrete outputs (token IDs, MoE expert indices) exactly and floating-point activations/logits via either (a) exact replay within identical `arithmetic_class` hardware profiles, or (b) bounded numerical tolerance (`L_inf` + cosine + Top-K checks) on cross-backend optimistic spot-checks. Never rely on argmax-only equality.
- **Client commit order:** Persist `(committed_prefix, sampler_state, kv_anchors)` to the local journal *before* revealing output tokens. Recovery replays only from committed state and increments `generation`.
- **Training:** Parent checkpoint, dataset shard digests, and round parameters are cryptographically pinned. Aggregators enforce norm bounds, coordinate-wise trimmed mean / geometric median, held-out validation gating, and probabilistic deterministic replay audits before advancing the checkpoint lineage.

## Negative security test suite (`S1`–`S10`)

Every security-sensitive module must ship automated negative tests covering the relevant IDs below. A test suite that only checks happy paths is incomplete.

| ID | Fault / Attack injected | Required observed behavior |
| --- | --- | --- |
| `S1` | Dead Tor proxy, external DNS trap, wrong pinned Ed25519 key, dropped stream isolation, clearnet IP peer address | Immediate stop; zero direct sockets, zero external DNS queries, zero clearnet fallback. |
| `S2` | Oversize frame header, malformed tensor dims, corrupted shard byte (1-bit flip), symlink/path traversal in manifest | Bounded rejection before payload allocation or shard mount; zero implicit downloads. |
| `S3` | Flipped logit bit (even preserving argmax), wrong MoE expert index, missing layer range, corrupted KV/draft rewind | Rejected by exact/tolerance verifier; step does not commit; peer excluded for session. |
| `S4` | Peer advertises 10× fake speed, duplicate peer IDs in directory, exhausted eligible pool | Randomized draw distribution unchanged by fake speed; duplicates excluded; clean refusal on pool exhaustion. |
| `S5` | Worker dies pre-commit or post-commit, late reply from killed attempt arrives after replacement, client crashes mid-turn | Attempt closed, KV reservations freed, replacement replays committed prefix cleanly, late reply dropped, zero duplicate token commits. |
| `S6` | Canary secret/prompt/route markers injected across normal run, cancel, and crash | Zero canary markers in logs, crash dumps, or telemetry; all sockets and memory reservations released. |
| `S7` | Kill any single bootstrap/directory authority or seed mirror | Fresh client still verifies manifests, discovers peers, fetches shards, and completes inference/training. |
| `S8` | Tier 1 confidential request when no attested TEE / approved private route exists (or invalid attestation quote) | Local refusal before opening any request-shaped packet; zero silent downgrade to Tier 0. |
| `S9` | Malicious training worker submits 100× poisoned gradient, random noise, duplicate `(parent, round_id)` update, or fails replay audit | Poisoned update filtered by Byzantine aggregator / validation gate; duplicate rejected; cheating peer evicted without corrupting child checkpoint. |
| `S10` | Worker attempts outbound socket connect, filesystem write outside scratch, memory bomb beyond cap, or unsupported op | Blocked by OS sandbox / rlimits / closed op table; supervisor kills worker cleanly and frees resources. |

[Invariants](INVARIANTS.md) · [Architecture](ARCHITECTURE.md) · [Protocol](docs/PROTOCOL.md) · [Training](docs/TRAINING.md)

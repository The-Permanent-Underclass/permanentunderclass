# Wire Protocol, Verification & Failover

Interface contract between clients, donor nodes, and local ML worker subprocesses. All network parsing runs in memory-safe Rust (`pu-proto` / `pu-net`) before any bytes reach a worker (`INV-7`).

## 1. Bounded wire framing

Every message over a Tor v3 + pinned TLS 1.3 stream uses a fixed-size header decoded and validated **before** allocating payload memory (`S2`):

| Field | Size | Validation rule |
| --- | ---: | --- |
| `magic` | 4 B | Fixed protocol magic (`PU01`). Reject immediately on mismatch. |
| `version` | 2 B | Exact supported protocol major/minor version. |
| `msg_type` | 2 B | Closed enum (`Hello`, `ReserveKv`, `ForwardReq`, `ForwardResp`, `VerifyReq`, `VerifyResp`, `Cancel`, `TrainRound`, `ShardFetch`, `Error`). |
| `payload_len` | 4 B | Must be `<= MAX_FRAME_BYTES` for `msg_type` and within session memory quota before allocation. |
| `header_mac` / context | — | Protected by TLS 1.3 record authentication bound to pinned Ed25519 peer keys. |

Per-message session metadata binds `(session_nonce, attempt_id, generation, stage_id, seq_pos, deadline_ms)` so frames cannot be replayed across sessions, spliced across attempts, or delivered late after failover (`S5`).

## 2. Typed tensor cut contract

Tensors crossing a pipeline stage boundary are explicitly typed (no pickle, no untyped blobs):

| Tensor | Dtype | Shape | Notes |
| --- | --- | --- | --- |
| `hidden_states` | `BF16` or `FP32` | `[batch, seq_len, hidden_dim]` | At `hidden_dim = 32,768`, 1 token = 16 KiB (`BF16`) or 32 KiB (`FP32`). |
| `position_ids` | `int32` | `[batch, seq_len]` | Explicit RoPE / positional indices; 8 KiB/row at 2,048 positions. |
| `moe_expert_ids` | `int32` | `[batch, seq_len, top_k]` | Exact discrete expert picks for sparse MoE layers; verified bit-exact. |
| `moe_router_weights` | `FP32` | `[batch, seq_len, top_k]` | Router gating weights accompanying `moe_expert_ids`. |
| `draft_mask` | `uint8` / `int32` | `[batch, draft_len]` | Optional fixed-width speculative decoding tree/mask. |
| `kv_anchor` | `BLAKE3` (32 B) | scalar | Rolling digest of committed KV positions for cache-state consistency. |
| `logits_out` | `FP32` / `BF16` or Top-K sparse | `[batch, sample_pos, V]` or `[batch, sample_pos, K]` | Full 256k FP32 vocab = 1 MiB/position; Top-K/Top-P filtered return reduces downlink overhead over Tor. |

## 3. Content-addressed shard format (`pu-shards`)

Weights and datasets are split into immutable layer-range or chunked `safetensors` files indexed by a signed manifest:

- **Chunking:** Deterministic chunk size (e.g., 16–64 MiB) hashed into a **BLAKE3 Merkle tree** per shard.
- **Manifest fields:** `model_id`, `architecture`, `dtype`, `num_layers`, exact per-layer byte sizes, legal cut indices, per-layer KV bytes/token, shared tensors (`embed`, `norm`, `lm_head`), and expected tensor names/shapes per stage (`INV-2`).
- **Verification:** Donors verify BLAKE3 digests on fetch and verify exact expected tensor list per assigned range before marking a stage ready. One flipped bit or missing tensor rejects load (`S2`).

## 4. Inference session state machine

Every inference step moves strictly forward through six states:

| Transition | Requirement |
| --- | --- |
| `Idle -> Planned` | Local capacity/cut plan validated against signed model manifest; Tier 0 vs. Tier 1 policy checked locally (`S8`). |
| `Planned -> Admitted` | Donors selected via unbiased randomized draw (excluding session-banned peers); per-session KV cache reserved at every stage. |
| `Admitted -> Provisional` | Input cut sent with `(attempt_id, generation, seq_pos)`; worker computes stage slice and returns output + digest. |
| `Provisional -> Verified` | Output satisfies the active verification policy (exact replay or spot-check pass). |
| `Verified -> Committed` | Client samples token locally and **journals `(committed_prefix, sampler_state, kv_anchors)` to disk before revealing the token**. |
| `Committed -> Reconciled` | Speculative rejected tail rows are rewound on workers; KV anchors advance; next step starts. |

### Failover and recovery (`S5`)

- **Worker drop / timeout / verification failure:** Client immediately freezes the current attempt, cancels downstream in-flight work, frees local reservations, adds the failed peer to the session exclusion set, increments `generation`, draws a replacement donor for the failed stage span, and replays only the **committed prefix** to rebuild KV cache.
- **Late responses:** Any frame arriving with a stale `attempt_id` or `generation` is silently dropped. Provisionals from different attempts are never spliced.
- **Client crash:** On restart, client recovers strictly from its durable commit journal—never resampling or emitting a conflicting token for an already-committed position.

## 5. Inference verification modes (`INV-5`)

Because cross-backend floating-point kernels (CPU AVX2, Apple Metal, NVIDIA Tensor Cores) are not bit-for-bit identical, verification explicitly distinguishes two modes:

| Mode | When used | Acceptance rule |
| --- | --- | --- |
| **Same-arithmetic-class exact replay** | High-assurance verification or dispute resolution between nodes running identical pinned hardware/kernel profiles (`arithmetic_class`). | Bit-for-bit identical output tensor digest + exact discrete indices (`S3`). |
| **Optimistic probabilistic spot-checking** | Default production mode across heterogeneous consumer GPUs/CPUs. | A randomized fraction `p` of steps/stages are replayed asynchronously or inline on an independent donor. Discrete outputs (`token_id`, `moe_expert_ids`) must match exactly; FP activations/logits must satisfy bounded numerical tolerance (`L_inf <= eps_abs`, `cosine_sim >= 1 - eps_cos`, Top-K rank overlap). Any violation immediately aborts the attempt and bans the peer for the session (`S3`). |

## 6. Local supervisor ↔ ML worker IPC (`INV-7`)

The Rust supervisor communicates with the isolated ML worker over a local Unix domain socket (Linux/macOS) or named pipe (Windows), optionally backed by bounded shared-memory ring buffers for zero-copy tensor passing:

- Worker starts with: read-only shard directory, explicit VRAM/RAM/CPU/time caps, closed op table, and **no network namespace**.
- Supervisor sends `LoadStage(manifest_slice, ro_paths)`, `ReserveKv(session_id, max_tokens)`, `Forward(attempt_id, tensors)`, `RewindKv(session_id, pos)`, `TrainStep(...)`, `FreeSession(session_id)`.
- On cancel, timeout, or cap breach (`S10`), supervisor kills the worker process group immediately and reclaims all state.

### Local inference opset 1

Each request is `version:u16 = 1`, `opcode:u16`, then one `pu-proto` PU01 frame, all little-endian. A worker returns one PU01 frame. This local subset has five operations. The worker receives no peer-selected paths or source code.

| Op | Request and successful reply |
| --- | --- |
| 2 `LoadStage` | `Hello` echoes the first 16 bytes of BLAKE3 over `stage.json`. Rust creates this private manifest slice with model ID, stage ID, half-open layer range, verified read-only shard paths and execution parameters. Both snapshots and shared weights pass `pu-shards` before launch. |
| 3 `ReserveKv` | `ReserveKv` echoes `max_tokens` and metadata. Before the cursor exists, `seq_pos` carries `batch_size`. One assignment has one live session, capped at 256 MiB of state per stage. |
| 4 `Forward` | `ForwardReq` → `ForwardResp`. Zero optional flags. FP32 `[batch, tokens, boundary_width]` and consecutive int32 positions. `boundary_width = hidden_size * state_width_multiplier`. Before embedding lookup the client checks the 64 MiB PU01 payload limit, 2²⁵ attention scores and 256 MiB of local FP32 logits per call. |
| 7 `RewindKv` | `ReserveKv` echoes current cursor in `seq_pos`, new cursor in `max_tokens`. After acknowledgement all endpoints use `generation + 1` and the new logical cursor. Reject generation overflow with code 4. |
| 8 `FreeSession` | `Cancel` is echoed only after dropping session state. |

A rewind never copies KV rows. Advancing the generation prevents replay at an identical cursor and anchor. After `FreeSession`, the supervisor and workers retain only a replay high-water mark per nonce for the channel lifetime. Reuse requires a strictly greater `(generation, attempt_id)` pair in lexicographic order. A channel accepts at most 4,096 distinct nonces; it rejects further ones with code 4 rather than evicting replay protection.

Each stage starts with 32 zero bytes. For every appended zero-based position `p`, its next anchor is `BLAKE3(previous || p:u32 || layer_start:u32 || layer_end:u32)`. The supervisor tracks both chains and checks the full echoed metadata and Unix millisecond deadline. Rewind restores the anchor at the new cursor. The client checks the last stage's chain. Anchors bind position, not activation correctness.

The private client pipes start with one JSON readiness line containing worker PIDs and verified client weight locations. Subsequent requests use the same opset except `LoadStage`. Responses append three `u8` counters: active sessions, `FreeSession` acknowledgement bitmask (A=1, B=2), live sandbox reservations. `Error` codes are 1 unsupported op, 2 invalid input, 3 stale metadata or anchor, 4 cap exceeded, 5 terminal attempt failure. A partial stage transition never returns an activation. The supervisor frees surviving sessions and reaps both process groups before reporting code 5.

The closed kernels implement causal Llama/Qwen2-style default RoPE, RMSNorm, GQA/MHA and SwiGLU. The supervisor checks `is_causal` in the digest-bound HF config and its optional `text_config` before worker launch. An omitted flag defaults to `true`. An explicit flag must be Boolean `true`.

Before launch, Rust resolves `rope_parameters` and `rope_scaling` independently against the top-level `rope_theta` (default 10,000). Conflicting declarations, unsupported scaling and invalid FP32 bases fail admission. Both stage snapshots contain only the resolved `rope_theta`, never the HF aliases.

Layouts separate growing and fixed state, storage bytes and active VRAM. Weights support FP32/BF16/FP16 and explicit row-wise MXFP4/MXFP8 blocks with one E8M0 scale per 32 values. Routed SwiGLU accepts up to 32 experts per token. An unimplemented residual mixer or recurrent transition fails stage load rather than running dense attention in its place.

[Architecture](../ARCHITECTURE.md) · [Invariants](../INVARIANTS.md) · [Training](TRAINING.md) · [Security](../SECURITY.md)

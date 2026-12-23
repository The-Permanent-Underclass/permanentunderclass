# `pu-verify`: Inference Verification Engine (Exact Replay & Calibrated Spot-Checking)

`pu-verify` is the client-side Rust verification engine for Permanent Underclass distributed inference. It sits in the control plane (`#![forbid(unsafe_code)]`) and decides whether intermediate activations, sparse MoE routing choices, and output logits returned by untrusted volunteer donors are honest—or whether a peer is cheating and must be evicted before a single token is committed.

---

## 1. Plain-English Overview

### The problem it solves

In Permanent Underclass, a single frontier AI model (200 GB–1 TB) is split across multiple volunteer computers ("donors") over Tor. Each donor runs a slice of layers and forwards intermediate numbers ("tensor cuts") to the next donor.

Because anyone can join this permissionless network, a donor may be buggy, lazy, or actively malicious:

- **Silent sabotage:** A donor skips layers, injects noise, or subtly flips a single bit in a tail logit—changing the probability distribution without even changing the top-1 argmax token.
- **Routing hijacks:** On a sparse Mixture-of-Experts (MoE) model, a donor swaps which experts were selected for a token while keeping output magnitudes looking plausible.
- **Compression hiding:** When activations are quantized down to 8-bit (`Int8B32`) or 4-bit (`Int4B32`) to save Tor bandwidth, a donor could tamper with sub-bin values before quantization hoping the compression error masks the attack.
- **Poisoning and crash bombs:** A donor returns `NaN`/`Inf` values, duplicate Top-K token IDs, negative block scales, or malformed tensor shapes.
- **Cross-hardware reality:** Honest GPUs and CPUs (NVIDIA Ampere/Ada, AMD RDNA3, Apple Metal, CPU reference) execute floating-point math in slightly different accumulation orders. Naive bit-for-bit equality fails on honest heterogeneous hardware, while naive "check only the winning token" lets subtle tampering walk right through.

### The everyday mental model

Think of `pu-verify` as an **independent quality-control lab with two inspection protocols** sitting at the client's receiving dock:

1. **Identical-Factory Exact Blueprint Audit (`ExactVerifier`):**
   When two donors run the *exact same* hardware, dtype, weight quantization, kernel ABI, and deterministic flags (same `ArithmeticClass`), their outputs must match down to the last bit. The lab takes a cryptographic BLAKE3 fingerprint of every tensor's shape, type, and raw bytes—even a 1-bit flip in the lowest-ranked logit fails immediately.
2. **Cross-Factory Calibrated Random Audit (`ToleranceVerifier` + `SpotCheckPolicy`):**
   When donors use *different* hardware (for example, an Apple Metal GPU vs. a CPU reference worker), tiny floating-point rounding differences are normal. Checking every step on a second machine would double compute cost, so the lab runs **unpredictable random spot checks** (or wave-shared stage audits) *after* the primary donor has already committed its answer:
   - **Discrete decisions get zero wiggle room:** The sampled `token_id`, sparse `moe_expert_ids`, `position_ids`, and `draft_mask` must still match *exactly*.
   - **Continuous numbers must stay inside a pinned calibration box:** Floating-point residuals (`L_inf`, relative `L2`, cosine loss, and Top-K logit rank overlap) are checked against a locally pinned, tamper-evident `CalibEntryV1` bound—never a loose fallback or a donor-chosen threshold.
   - **Sealed pre-packaging sample (`JlSketch`):** Before compressing activations into 8-bit or 4-bit wire packets, each worker projects the full pre-quantization vector into a tiny **256-byte** Johnson–Lindenstrauss sketch seeded by the session, step, and stage. Tampering before quantization shows up immediately in the 256-byte sidecar even if the quantized wire bytes look identical.
3. **One-Strike Session Enforcement (`VerificationEngine`):**
   If a donor fails *any* check, the lab immediately freezes the current attempt generation, permanently bans that peer ID for the rest of the session, drops any late packets from dead attempts, and signals the orchestrator to fail over to a fresh replacement donor from the last committed prefix.

---

## 2. Where It Fits in the System

`pu-verify` runs exclusively on the **Client Node** inside the **Rust Control & Transport Plane**, consuming quota-backed `PU01` frames decoded by [`pu-proto`](pu-proto.md) and driving session abort/failover decisions in the orchestrator (`pu-node`). See [ARCHITECTURE.md](../../ARCHITECTURE.md) and [docs/PROTOCOL.md](../PROTOCOL.md) for the full node architecture.

```mermaid
flowchart LR
    subgraph Primary["Primary Donor (Untrusted)"]
        PWork["ML Worker\n(Computes Cut + 256 B JlSketch)"]
    end

    subgraph Replay["Independent Replay Donor"]
        RWork["ML Worker\n(Replays on Spot-Check Draw)"]
    end

    subgraph Client["Client Node (Rust Control Plane)"]
        Proto["pu-proto\nBounded PU01 Frame Decode\n(SessionQuota Permit)"]
        Plan["StepPlan & CalibTableV1\n(Local Pinned Classes & eps_tol_id)"]
        Engine["pu-verify :: VerificationEngine\n1. PeerBanList & Freshness Fence\n2. Keyed SpotCheckPolicy Draw\n3. ExactVerifier / ToleranceVerifier\n4. Counters & Generation Freeze"]
        Journal["Client Commit Journal\n(prefix, sampler_state, kv_anchors)"]
    end

    PWork -->|"ForwardResp + 256 B JlSketch\n(Tor v3 + Pinned TLS 1.3)"| Proto
    Proto -->|"Borrowed StepEvidence"| Engine
    Plan -->|"Trusted OpParamsV1 &\nCalibEntryV1"| Engine
    Engine -->|"If selected():\nStepPlan::verify_request(input)"| RWork
    RWork -->|"VerifyResp + 256 B JlSketch"| Proto
    Engine -->|"Verified / NotSelected\n(Advance Provisional)"| Journal
    Engine -->|"AbortAttempt { failed_peer, reason }\n(Freeze Gen + Ban Peer + Failover)"| Plan
```

### Trust & ownership boundaries

- **What `pu-verify` owns:** Canonical `ArithmeticClass` fingerprinting, non-circular `CalibEntryV1`/`CalibTableV1` pinning and sample-based calibration, bit-exact BLAKE3 tensor digests, streaming zero-allocation `f64` decoding across all 6 numeric `PU01` codecs, dense/sparse logit rank verification, 256-byte pre-quantization `JlSketch` projection, cryptographically keyed independent and wave spot-check selection, and session-level peer banning / freshness fencing / counter accounting.
- **What callers (`pu-node`) own:** Holding the `SessionQuota` guard alive while `StepEvidence` borrows a `Cut`, binding `StepEvidence.peer` from the authenticated TLS 1.3 stream (never from payload bytes), keeping `session_secret` client-private and distinct from `session_nonce`, querying `selected()` only *after* primary commitment, journaling `(prefix, sampler_state, kv_anchors)` *before* revealing tokens to the user (`INV-5`), and executing donor replacement + prefix replay after `AbortAttempt` (`S5`).

---

## 3. How It Works (Building Blocks & Design)

Every module in `pu-verify` compiles with `#![forbid(unsafe_code)]`. All multi-byte integers hashed or serialized are **little-endian (LE)**, and all floating-point residual metrics are accumulated in **`f64`** without allocating expanded float buffers from compressed wire cuts.

### 3.1 `ArithmeticClass` & Canonical Hardware Fingerprints

An `ArithmeticClass` ([`crates/pu-verify/src/calibration.rs`](../../crates/pu-verify/src/calibration.rs)) pins the exact execution profile of a worker:

| Field | Type | Wire / Hash Encoding |
| --- | --- | --- |
| `backend_vendor` | `VendorId` | 1-byte tag + 2-byte LE extension (`0` for built-ins): `NvidiaAmpere = 1`, `NvidiaAda = 2`, `AmdRdna3 = 3`, `AppleMetal = 4`, `CpuRef = 5`, `Custom(u16) = 255` + `id` |
| `dtype` | `pu_proto::DType` | 1 byte (`BF16=1`, `FP32=2`, `Int32=3`, `Uint8=4`, `FP16=5`, `Int8B32=6`, `Int4B32=7`, `Fp8B32=8`) |
| `weight_quant` | `WeightQuant` | 1 byte (`None=0`, `Int4=1`, `Int8=2`, `Fp8=3`, `Mxfp4=4`, `Mxfp8=5`) |
| `kernel_abi_version` | `u32` | 4 bytes LE |
| `deterministic_flags` | `u32` | 4 bytes LE |

`ArithmeticClass::class_id()` produces a 32-byte BLAKE3 digest over a 30-byte canonical preimage:

```text
class_id = BLAKE3(
    "pu-arith-class-v1"        // 17 B domain tag
 || vendor_tag                 //  1 B
 || vendor_ext_le              //  2 B
 || dtype_u8                   //  1 B
 || weight_quant_u8            //  1 B
 || kernel_abi_version_le      //  4 B
 || deterministic_flags_le     //  4 B
)
```

### 3.2 Non-Circular Calibration Table (`CalibEntryV1` & `CalibTableV1`)

A `CalibEntryV1` binds an unordered pair of arithmetic classes `(class_a, class_b)` (canonicalized as `(min(id_a, id_b), max(id_a, id_b))`) to five `f32` tolerance bounds:

| Field | Valid Domain | Meaning |
| --- | --- | --- |
| `eps_abs` | finite, `>= 0.0` | Maximum element-wise absolute difference (`L_inf`) |
| `eps_rel_l2` | finite, `>= 0.0` | Maximum relative L2 norm error (`||a - b||_2 / max(||b||_2, 1e-12)`) |
| `eps_cos` | finite, `0.0..=1.0` | Maximum cosine distance (`1 - cosine_similarity`) |
| `min_topk_overlap` | finite, `0.0..=1.0` | Minimum rank-exact Top-K logit agreement fraction |
| `jl_eps_rel_l2` | finite, `>= 0.0` | Maximum relative L2 error on the pre-quantization 256 B `JlSketch` |

Integrity is sealed non-circularly (neither `entry_hash` nor `eps_tol_id` is fed into the hash):

```text
entry_hash = BLAKE3(
    "pu-calib-entry-v1"        // 17 B domain tag
 || class_a                    // 32 B (class_a <= class_b)
 || class_b                    // 32 B
 || eps_abs_le                 //  4 B IEEE-754 f32
 || eps_rel_l2_le              //  4 B IEEE-754 f32
 || eps_cos_le                 //  4 B IEEE-754 f32
 || min_topk_overlap_le        //  4 B IEEE-754 f32
 || jl_eps_rel_l2_le           //  4 B IEEE-754 f32
)                              // Total preimage: 101 B -> 32 B digest
eps_tol_id = entry_hash[0..8]  // 8 B selector matching OpParamsV1.eps_tol_id
```

- **Fail-closed lookup (`CalibTableV1`):** Keyed by `(class_a, class_b, eps_tol_id)`. `insert()` runs `entry.validate()` and rejects tampered fields, tampered hashes, or key collisions (`VerifyError::InvalidCalibration`). `lookup()` returns `Err(VerifyError::CalibrationMissing)` on any miss—there is **zero silent fallback** to uncalibrated thresholds.
- **Explicit opt-in conservative profiles (`CalibEntryV1::conservative`):** Callers can opt into built-in V1 profiles before inserting them into `CalibTableV1` (never used automatically on lookup misses):

| Pair Condition | `eps_abs` | `eps_rel_l2` | `eps_cos` | `min_topk_overlap` | `jl_eps_rel_l2` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Same class (`a == b`) | `0.0` | `0.0` | `0.0` | `1.0` | `0.0` |
| Built-in hetero `FP32` (ABI 1, same quant & flags) | `1e-4` | `1e-5` | `1e-8` | `1.0` | `2e-5` |
| Built-in hetero `BF16` (ABI 1, same quant & flags) | `0.015625` | `0.003` | `5e-6` | `0.95` | `0.004` |
| Built-in hetero `Int8B32` (ABI 1, same quant & flags) | `0.03125` | `0.01` | `5e-5` | `0.95` | `0.004` |
| Any `VendorId::Custom(_)`, other dtypes, or mismatched ABI/quant/flags | — | — | — | — | `Err(CalibrationMissing)` |

Notice that `Int8B32` keeps `jl_eps_rel_l2 = 0.004` (same as `BF16`) because the JL sketch is computed **before** wire quantization.

- **Empirical sample calibration (`calibrate_from_samples`):** Given honest `(primary, replay)` evidence pairs (all sharing the same class pair and carrying pre-quantization sketches) and `safety_margin >= 1.0`, `calibrate_from_samples` computes worst-case `f64` residuals across all samples, scales errors by `safety_margin`, and **rounds outwards** (`f.next_up()` for upper bounds, `lower.next_down()` for `min_topk_overlap`) so `f64 -> f32` truncation never tightens a pin against its own calibration samples.

### 3.3 Cut Layout Validation & Streaming 6-Codec Decoding

Before comparing values, `validate_layout(&Cut)` checks every tensor (even locally constructed evidence that never crossed the wire framer):

| Cut Field | Required Rank | Allowed `DType` | Shape Constraint |
| --- | ---: | --- | --- |
| `hidden_states` | 3 | `FP32`, `BF16`, `FP16`, `Int8B32`, `Int4B32`, `Fp8B32` | `[batch, seq_len, hidden]` (non-zero axes, valid byte length) |
| `position_ids` | 2 | `Int32` | Prefix `[batch, seq_len]` |
| `moe_expert_ids` *(opt)* | 3 | `Int32` | Prefix `[batch, seq_len]`, `top_k <= 32` |
| `moe_router_weights` *(opt)* | 3 | `FP32` | Requires `moe_expert_ids = Some`, exact shape match |
| `draft_mask` *(opt)* | 2 | `Uint8`, `Int32` | Prefix `[batch]` |
| `logits_out::Dense` *(opt)* | 3 | `FP32`, `BF16` | Prefix `[batch]` |
| `logits_out::TopK` *(opt)* | 3 | `indices: Int32`, `values: FP32 \| BF16` | `indices` prefix `[batch]`; `values.shape == indices.shape` |

In [`crates/pu-verify/src/numeric.rs`](../../crates/pu-verify/src/numeric.rs), `values(&TensorCut)` streams elements directly from the quota-backed byte slice into `f64` with **zero expanded-tensor heap allocation**:

- **`FP32`:** 4-byte LE IEEE-754 float.
- **`BF16`:** 2-byte LE shifted into upper 16 bits of `f32`.
- **`FP16`:** 2-byte LE IEEE binary16 (exponent mask `0x7c00 == 0x7c00` immediately returns `Err(VerifyError::NonFinite)`).
- **`Int8B32` / `Int4B32` / `Fp8B32`:** 32-element padded blocks followed by a trailing array of LE `BF16` scales (1 scale per 32 elements). Scales must be finite (`NonFinite`) and `>= 0.0` (`InvalidTensor`). `Int4B32` unpacks low-nibble first as signed two's-complement 4-bit integers (`[-8, 7]`). `Fp8B32` decodes E4M3FN (bias 7, max finite 448; `0x7f` and `0xff` immediately return `Err(VerifyError::NonFinite)`). Logical padding elements beyond `product(shape)` are skipped during tolerance decoding, while `exact_tensor_digest` covers every raw byte including padding and scales.

### 3.4 Mode 1: Same-Arithmetic-Class Exact Replay (`ExactVerifier`)

`ExactVerifier::verify(primary, replay)` enforces bit-for-bit equality between two donors sharing an identical `ArithmeticClass`:

1. Rejects cross-class evidence immediately (`Err(VerifyError::ArithmeticClassMismatch)`).
2. Runs `check_pair`: exact `SessionMeta` match (`SessionMismatch`), exact `token_id` (`TokenMismatch`), valid layouts (`InvalidTensor`), exact `moe_expert_ids` (`ExpertRoutingMismatch`), exact `position_ids` (`PositionMismatch`), exact `draft_mask` (`DraftMismatch`), exact `kv_anchor` (`KvAnchorMismatch`), and identical presence/shape/dtype across all optional tensors (`TensorLayoutMismatch`).
3. Hashes `hidden_states`, `moe_router_weights`, `logits_out` values, and `TopK` indices using `exact_tensor_digest`:
   ```text
   exact_tensor_digest = BLAKE3(
       "pu-exact-tensor-v1"    // 18 B domain tag
    || dtype_u8                //  1 B
    || rank_u8                 //  1 B
    || shape[0..rank]          //  4 B LE per axis
    || raw_data_bytes          //  exact data + block padding + scales
   )
   ```
   Any single-bit difference returns `Ok(VerifyVerdict::Mismatch(MismatchKind::ExactBitDigestMismatch))`.
4. Checks finiteness of all float tensors and sketch *after* digest comparison—so two distinct `NaN` bit patterns report `ExactBitDigestMismatch`, while identical `NaN`/`Inf` poison still fails closed with `Err(VerifyError::NonFinite)`.
5. Compares encoded 256-byte `JlSketch` bytes if present (`MismatchKind::SketchMismatch`).

### 3.5 Mode 2: Tolerance-Aware Spot-Checking (`ToleranceVerifier`)

`ToleranceVerifier::verify(primary, replay, calib)` checks cross-hardware (or same-hardware) pairs against a pinned `CalibEntryV1`:

1. Requires `primary.eps_tol_id == replay.eps_tol_id` (`InvalidCalibration`) and an exact match in `calib` (`CalibrationMissing`).
2. Runs `check_pair`: **discrete fields (`token_id`, `moe_expert_ids`, `position_ids`, `draft_mask`) still require zero-tolerance exact equality**. `kv_anchor` is required to match when `primary.arith_class == replay.arith_class` and intentionally relaxed across heterogeneous backends.
3. Requires `Some(JlSketch)` on both sides (`MissingSketch`).
4. Computes worst-case `f64` residuals across `hidden_states`, `moe_router_weights`, `logits_out`, and `JlSketch`:
   - `L_inf = max_i |a_i - b_i|`: must be `<= entry.eps_abs` (`AbsoluteError`).
   - `rel_l2 = ||a - b||_2 / max(||b||_2, 1e-12)`: must be `<= entry.eps_rel_l2` (`RelativeL2`).
   - `cos_loss = 1.0 - (a · b) / (||a||_2 * ||b||_2)` (defined as `0.0` if `||a - b||_2 == 0`, `1.0` if only one vector is zero, clamped to `[0.0, 2.0]`): must be `<= entry.eps_cos` (`Cosine`).
   - `rank_loss`: must be `<= 1.0 - entry.min_topk_overlap` (`TopKOverlap`):
     - **Dense logits:** Maintains the top `min(vocab, 32)` ranks per row (ties favor smaller token IDs) and measures the fraction of rank slots with differing token IDs.
     - **Sparse `TopK` logits:** Storage-order independent (all `k!` permutations of identical `(id, score)` pairs yield zero error). Rejects duplicate token IDs (`InvalidTensor`), measures rank-exact agreement `wrong / k`, and pairs shared token IDs by identity when computing `L_inf`/`rel_l2`/`cos_loss` (so swapping scores of two top tokens cannot evade `L_inf`), then pairs any unmatched tail entries by rank.
   - `jl_rel_l2`: relative `L2` distance between the two 64-element `JlSketch` vectors: must be `<= entry.jl_eps_rel_l2` (`SketchMismatch`).
5. Checks thresholds in strict order: `AbsoluteError` -> `RelativeL2` -> `Cosine` -> `TopKOverlap` -> `SketchMismatch`.

### 3.6 Pre-Quantization Johnson–Lindenstrauss Sketch (`JlSketch`)

`JlSketch` ([`crates/pu-verify/src/sketch.rs`](../../crates/pu-verify/src/sketch.rs)) is a fixed **256-byte** sidecar (`64 × f32` LE, `JlSketch::SIZE == 256`) computed by each worker on the flattened **pre-quantization** `f32` activation tensor:

```text
seed = BLAKE3(
    "pu-jl-sketch-v1"          // 15 B domain tag
 || session_nonce              // 16 B
 || step_idx_le                //  8 B (use seq_pos)
 || stage_id_le                //  2 B
) -> XOF stream (64-bit LE sign column per input element, LSB first)

sketch[i] = (1 / 8.0) * sum_j ( (+1 if bit_i(col_j) == 0 else -1) * pre_quant[j] )
            for i in 0..64   (accumulated in f64, rounded to f32; sqrt(64) = 8)
```

Because `JlSketch` is projected *before* `Int8B32`/`Int4B32`/`Fp8B32` compression, a donor who perturbs pre-quantization activations while producing identical compressed wire bytes is still caught by `SketchMismatch`. `project()`, `encode()`, and `decode()` all reject empty inputs (`InvalidTensor`) or non-finite values (`NonFinite`).

### 3.7 Keyed Spot-Check Selection (`SpotCheckPolicy`)

`SpotCheckPolicy` ([`crates/pu-verify/src/policy.rs`](../../crates/pu-verify/src/policy.rs)) drives unpredictable, audit-reproducible replay selection using a fresh **client-only** 32-byte `session_secret` (never the public `session_nonce`):

```text
key = blake3::derive_key("pu-spot-selection-v1", session_secret)
```

- **Independent Bernoulli mode (`SpotCheckPolicy::new(p)`):** Requires `0.0 < p <= 1.0` (`InvalidPolicy`). Feeds `step_idx_le || 0u8 || stage_id_le` into keyed BLAKE3 XOF and compares successive base-`2^32` digits against `p`, preserving even tiny probabilities (such as `p = 2^-32`) without floating-point rounding bias.
- **Wave-shared stage mode (`SpotCheckPolicy::wave(stages, shadows)`):** Requires `0 < shadows <= stages` (`InvalidPolicy`). Feeds `step_idx_le || 1u8 || stages_le` into keyed BLAKE3 XOF and runs rejection-sampled partial Fisher–Yates without replacement, tracking only the queried `stage_id`'s slot in `O(shadows)` time. Guarantees **exact `shadows` distinct stages selected out of `0..stages`** on every step (and returns `false` for `stage_id >= stages`).

### 3.8 Session Enforcement, Failover Fences & Diagnostics (`VerificationEngine`)

`VerificationEngine` ([`crates/pu-verify/src/session.rs`](../../crates/pu-verify/src/session.rs)) enforces protocol state transitions per session:

```text
Incoming (StepPlan, primary, replay, now_ms, AuditLabel)
  │
  ├─(1) PeerBanList contains primary.peer or replay.peer? ──> PeerBanned (banned_rejections += 1)
  │
  ├─(2) Metadata mismatch, wrong nonce, now_ms >= deadline_ms,
  │     generation < current, frozen generation, wrong attempt_id,
  │     or seq_pos <= last_position[stage_id]?            ──> Stale (stale_drops += 1; no ban)
  │     (Strictly higher generation unfreezes & clears last_position,
  │      allowing committed-prefix replay while KEEPING PeerBanList.)
  │
  ├─(3) steps += 1; draw = selected(plan); update selections / selected_{honest,corrupt}
  │
  ├─(4) Validate primary class, policy stage admittance, eps_tol_id:
  │     • If !draw (OptimisticSpotCheck): still verify calib pin exists,
  │       cut layout is valid, sketch is present, and all floats are finite!
  │     • If draw: require independent replay (replay.peer != primary.peer)
  │       matching plan.replay_class; run ExactVerifier or ToleranceVerifier.
  │
  ├─(5a) On ANY Err(reason):
  │     • Insert primary.peer into PeerBanList
  │     • Freeze entire current generation (frozen = true)
  │     • aborts += 1; update true_positives / false_alarms (selected + Mismatch/NonFinite/InvalidTensor only)
  │     └─> AbortAttempt { failed_peer: primary.peer, reason }
  │
  └─(5b) On Ok(()):
        • last_position[stage_id] = seq_pos
        └─> Verified (if draw) | NotSelected (if !draw)
```

#### Closed Error & Mismatch Reference (`S6` Sanitized)

Every `VerifyError` displays a short static string containing **zero raw tensor bytes, peer IDs, positions, or scores**. `SessionVerificationOutcome`'s custom `Debug` implementation also redacts `failed_peer` bytes in `AbortAttempt`.

| `VerifyError` Variant | Display String | Trigger |
| --- | --- | --- |
| `Mismatch(MismatchKind)` | `verification mismatch: <Kind>` | Any of the 12 `MismatchKind` variants (`ExactBitDigestMismatch`, `TensorLayoutMismatch`, `TokenMismatch`, `ExpertRoutingMismatch`, `KvAnchorMismatch`, `PositionMismatch`, `DraftMismatch`, `AbsoluteError`, `RelativeL2`, `Cosine`, `TopKOverlap`, `SketchMismatch`) |
| `ArithmeticClassMismatch` | `arithmetic class mismatch` | Exact replay across differing classes, or evidence class disagrees with `StepPlan` |
| `CalibrationMissing` | `missing calibration` | No pinned `CalibEntryV1` for `(class_a, class_b, eps_tol_id)`, or unsupported `conservative()` pair |
| `InvalidCalibration` | `invalid calibration` | Out-of-domain tolerance, tampered hash/`eps_tol_id`, mismatched `eps_tol_id`, hash collision, or `safety_margin < 1.0` |
| `InvalidTensor` | `invalid tensor` | Bad rank/dtype/shape/byte length, `top_k > 32`, negative block scale, duplicate Top-K IDs, or empty JL input |
| `NonFinite` | `non-finite value` | Any `NaN` or `±Inf` in hidden states, router weights, logits, block scales, or `JlSketch` |
| `InvalidPolicy` | `invalid policy` | `p` outside `(0.0, 1.0]`, invalid wave `(stages, shadows)`, or `stage_id >= stages` |
| `SessionMismatch` | `session or operation mismatch` | Non-response frame in `from_response()`, or `primary.meta != replay.meta` |
| `MissingSketch` | `missing pre-quantization sketch` | `sketch: None` in optimistic mode or during `calibrate_from_samples` |
| `MissingReplay` | `missing independent replay` | Selected step missing replay evidence, or `replay.peer == primary.peer` |

---

## 4. Quick Start & Real Usage Examples

### Running the test & lint suite

```sh
# Run all 40 tests in pu-verify (13 unit, 3 replay, 12 security, 12 red-team)
cargo test -p pu-verify --all-targets

# Lint with strict warnings-as-errors
cargo clippy -p pu-verify --all-targets -- -D warnings

# Verify formatting and rustdoc
cargo fmt -p pu-verify --check
RUSTDOCFLAGS='-D warnings' cargo doc -p pu-verify --no-deps
```

### Example 1: Exact Same-Class Replay Verification

```rust
use pu_proto::{registry::OpParamsV1, Cut, DType, Frame, SessionQuota};
use pu_verify::{
    ArithmeticClass, AuditLabel, CalibTableV1, SessionVerificationOutcome,
    StepEvidence, StepPlan, VendorId, VerificationEngine, VerificationMode,
    WeightQuant,
};

fn verify_exact_step(
    nonce: [u8; 16],
    session_secret: [u8; 32],
    primary_peer: [u8; 32],
    replay_peer: [u8; 32],
    input_cut: Cut,
    primary_wire: &[u8],
    replay_wire: &[u8],
    sampled_token: u32,
    now_ms: u64,
) -> SessionVerificationOutcome {
    let class = ArithmeticClass {
        backend_vendor: VendorId::NvidiaAmpere,
        dtype: DType::BF16,
        weight_quant: WeightQuant::Mxfp8,
        kernel_abi_version: 1,
        deterministic_flags: 1,
    };

    let plan = StepPlan {
        op: OpParamsV1 {
            session_nonce: nonce,
            attempt_id: 1,
            generation: 1,
            eps_tol_id: [0; 8],
            seq_pos: 4,
            max_tokens: 2048,
            stage_id: 0,
            flags: 0,
            req_id: 4,
            deadline_unix_ms: now_ms + 5_000,
        },
        primary_class: class,
        replay_class: class,
    };

    // Build outbound PU01 VerifyReq frame for the independent replay peer.
    let _verify_req_frame: Frame = plan.verify_request(input_cut);

    // Decode both peer responses under a bounded SessionQuota (kept alive while borrowing).
    let quota = SessionQuota::new(4 * 1024 * 1024);
    let primary_frame = Frame::decode(primary_wire, &quota).expect("valid primary frame");
    let replay_frame = Frame::decode(replay_wire, &quota).expect("valid replay frame");

    let primary = StepEvidence::from_response(
        &primary_frame, primary_peer, class, [0; 8], Some(sampled_token), None,
    ).expect("response frame");
    let replay = StepEvidence::from_response(
        &replay_frame, replay_peer, class, [0; 8], Some(sampled_token), None,
    ).expect("response frame");

    let mut engine = VerificationEngine::new(
        nonce,
        session_secret,
        VerificationMode::Exact,
        CalibTableV1::default(),
    );

    engine.process_step(&plan, &primary, Some(&replay), now_ms, AuditLabel::Unknown)
}
```

### Example 2: Optimistic Cross-Hardware Spot-Checking with Pre-Quant JL Sketch

```rust
use pu_proto::DType;
use pu_verify::{
    ArithmeticClass, CalibEntryV1, CalibTableV1, JlSketch, SpotCheckPolicy,
    VendorId, VerificationEngine, VerificationMode, WeightQuant,
};

// 1. Pin a conservative cross-vendor BF16 profile locally (or fit one via calibrate_from_samples).
let primary_class = ArithmeticClass {
    backend_vendor: VendorId::AppleMetal,
    dtype: DType::BF16,
    weight_quant: WeightQuant::Mxfp8,
    kernel_abi_version: 1,
    deterministic_flags: 1,
};
let replay_class = ArithmeticClass {
    backend_vendor: VendorId::CpuRef,
    ..primary_class
};

let pin = CalibEntryV1::conservative(primary_class, replay_class).unwrap();
let mut calib = CalibTableV1::default();
calib.insert(pin).unwrap();

// 2. Worker computes the 256-byte pre-quantization JL sketch before wire quantization.
let session_nonce = [43u8; 16];
let pre_quant_activations = vec![0.25f32; 64];
let sketch = JlSketch::project(&session_nonce, /*seq_pos=*/ 4, /*stage_id=*/ 2, &pre_quant_activations).unwrap();
let sidecar_bytes: [u8; 256] = sketch.encode().unwrap();
let decoded_sketch = JlSketch::decode(&sidecar_bytes).unwrap();
assert!(decoded_sketch == sketch);

// 3. Configure wave-shared spot-checking (2 shadow replays out of 4 pipeline stages per step).
let session_secret = [117u8; 32]; // Client-only CSPRNG secret, never the public nonce.
let policy = SpotCheckPolicy::wave(/*stages=*/ 4, /*shadows=*/ 2).unwrap();
let engine = VerificationEngine::new(
    session_nonce,
    session_secret,
    VerificationMode::OptimisticSpotCheck(policy),
    calib,
);

// After primary commits, query `engine.selected(&plan)` to decide whether to send VerifyReq,
// then pass `(plan, primary_evidence, replay_evidence_if_selected, now_ms, AuditLabel::Unknown)`
// into `engine.process_step(...)`. On `AbortAttempt`, increment `generation` and replace the peer.
assert_eq!(engine.counters().steps, 0);
```

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

`pu-verify` enforces [`INV-5`](../../INVARIANTS.md) and covers negative security tests [`S2`, `S3`, `S5`, and `S6`](../../SECURITY.md#negative-security-test-suite-s1s10). Every attack path below is guarded by automated regression tests in `tests/security.rs` and `tests/redteam_issue_24.rs`.

| Threat / Failure Mode | Invariant / Test ID | How `pu-verify` Defends | Permanent Regression Proof |
| --- | --- | --- | --- |
| **1-bit logit flip preserving argmax** | `INV-5`, `S3` | `ExactVerifier` hashes full descriptor + raw bytes (`exact_tensor_digest`), never trusting top-1 argmax alone. | `s3_tail_bit_flip_preserves_argmax_and_token_but_aborts_and_bans` flips LSB of lowest-ranked logit (confirming identical argmax & `token_id`) and proves `ExactBitDigestMismatch` + abort + session ban. |
| **Corrupted MoE expert routing or token ID** | `INV-5`, `S3` | `check_pair` enforces zero-tolerance exact equality on `moe_expert_ids` (up to `top_k = 32`), `token_id`, `position_ids`, and `draft_mask` even on heterogeneous hardware. | `s3_every_discrete_route_is_exact_even_with_honest_drift`, `rt_tolerance_metadata_and_optional_tensor_matrix`. |
| **Activation perturbation & pre-quant tampering** | `INV-5`, `S3` | `ToleranceVerifier` checks `L_inf`, `rel_l2`, `cos_loss`, Top-K rank overlap, and the 256-byte pre-quantization `JlSketch` independently—loose magnitude limits cannot bypass cosine/rank gates, and quantized wire bytes cannot hide pre-quant tampering. | `s3_relative_noise_and_pre_quant_only_tampering_are_independent` (0.5%, 1%, 2%, 5% noise + byte-identical `Int8B32` wire cuts with tampered sketch), `s3_rank_and_cosine_gates_cannot_be_bypassed_with_loose_magnitude_limits`, `rt_jl_sketch_tamper_and_domain_binding`. |
| **NaN / Inf poisoning & NaN bit payloads** | `INV-5`, `S3` | Every float tensor, block scale, and `JlSketch` is checked for finiteness; distinct NaN payloads fail exact digest first, identical NaNs still fail `NonFinite`; negative block scales fail `InvalidTensor`. | `s3_nonfinite_either_side_including_nan_payload_bits`, `rt_codec_boundaries_nonfinite_and_padding_strictness` (FP16 `0x7c00..0xffff`, Int8B32 BF16 NaN/negative scale, Fp8B32 `0x7f`/`0xff`). |
| **Uncalibrated / tampered tolerance downgrade** | `INV-5`, `S3` | `CalibTableV1` verifies non-circular BLAKE3 `entry_hash` + `eps_tol_id` on insert and fails closed (`CalibrationMissing`) on any unknown pair or ID; unselected steps still require a valid pinned profile. | `s3_no_fallback_on_unknown_or_tampered_calibration`, `rt_calibration_tamper_outward_rounding_and_negative_zero`, `rt_unselected_primary_still_validated_and_counts_are_separated`. |
| **Self-replay / unverified unselected cuts** | `INV-5`, `S3` | Selected steps require `replay.peer != primary.peer` (`MissingReplay`); unselected steps still validate layout, mandatory sketch presence, pinned calibration, and finiteness. | `s3_selection_requires_an_independent_pinned_replay`, `s3_unselected_primary_still_requires_finite_data_and_a_pinned_profile`. |
| **Wire length bombs, truncation & malformed shapes** | `S2`, `INV-7` | `pu-proto` rejects oversize frames (`u32::MAX`, `4 MiB + 1`), truncated prefixes, and quota breaches pre-allocation; `validate_layout` rejects shape overflows, zero axes, `top_k = 33`, duplicate Top-K IDs, and bad dtypes with zero panics. | `rt_s2_wire_length_bombs_truncation_and_exhaustive_payload_bitflip` (exhaustive single-bit flip of every payload bit), `rt_s2_malformed_layout_overflow_and_truncation_matrix`, `rt_sparse_topk_permutations_duplicates_and_compaction_edges`, `rt_fuzz_mutated_cuts_never_panic_and_exact_never_matches` (300 seeded mutations). |
| **Late replies from killed attempts & ban evasion** | `INV-5`, `S5` | Abort freezes the entire generation; late replies (old generation, frozen attempt, expired `now_ms >= deadline_ms`, duplicate/regressed `seq_pos`, wrong nonce) drop as `Stale` without banning replacements; `PeerBanList` persists across replacement generations. | `s5_abort_freezes_generation_rejects_late_replies_and_retains_bans`, `rt_session_failover_bans_late_replies_and_deadline_boundary`. |
| **Secret / peer / tensor leakage in diagnostics** | `S6` | Closed `VerifyError` enum and redacted `SessionVerificationOutcome` `Debug` emit zero raw bytes, token IDs, scores, or peer identities. | `rt_s6_closed_errors_never_embed_evidence`, `rt_session_failover_bans_late_replies_and_deadline_boundary`. |

---

## 6. File & Test Map

| File | Role / Ownership |
| --- | --- |
| [`crates/pu-verify/Cargo.toml`](../../crates/pu-verify/Cargo.toml) | Crate manifest (`blake3`, `pu-proto`, `thiserror`; dev-dep `safetensors`) |
| [`crates/pu-verify/src/lib.rs`](../../crates/pu-verify/src/lib.rs) | Crate root (`#![forbid(unsafe_code)]`), `StepEvidence`, `MismatchKind`, `VerifyVerdict`, `VerifyError`, `exact_tensor_digest`, `validate_layout`, `ExactVerifier`, `ToleranceVerifier` |
| [`crates/pu-verify/src/calibration.rs`](../../crates/pu-verify/src/calibration.rs) | `VendorId`, `WeightQuant`, `ArithmeticClass`, `CalibEntryV1`, `CalibTableV1`, built-in conservative profiles, `calibrate_from_samples` |
| [`crates/pu-verify/src/numeric.rs`](../../crates/pu-verify/src/numeric.rs) | Streaming zero-alloc decoders for `FP32`/`BF16`/`FP16`/`Int8B32`/`Int4B32`/`Fp8B32`, `f64` residual norms, dense Top-32 & order-independent sparse Top-K rank/identity checks + 5 unit tests |
| [`crates/pu-verify/src/policy.rs`](../../crates/pu-verify/src/policy.rs) | `SpotCheckPolicy` (keyed BLAKE3 XOF independent Bernoulli draw & partial Fisher–Yates wave draw) |
| [`crates/pu-verify/src/sketch.rs`](../../crates/pu-verify/src/sketch.rs) | `JlSketch` (`256 B` pre-quantization Rademacher projection, LE encode/decode) |
| [`crates/pu-verify/src/session.rs`](../../crates/pu-verify/src/session.rs) | `PeerId`, `PeerBanList`, `VerificationMode`, `StepPlan`, `AuditLabel`, `VerificationCounters`, `SessionVerificationOutcome`, `VerificationEngine` |
| [`crates/pu-verify/src/tests.rs`](../../crates/pu-verify/src/tests.rs) | 8 unit tests covering class pins, calibration hashing, conservative profiles, tolerance bounds, tensor digests, keyed/wave selection, and JL sketch binding |
| [`crates/pu-verify/tests/common/mod.rs`](../../crates/pu-verify/tests/common/mod.rs) | Integration test helpers (offline fixture slicing, BF16 drift simulation, codec encoding, `StepPlan`/`Output` builders) |
| [`crates/pu-verify/tests/fixtures/generate.py`](../../crates/pu-verify/tests/fixtures/generate.py) | Deterministic PyTorch generator for dense + 48-expert/32-routed MoE prefill (4 tokens) + 8 cached decode steps |
| `crates/pu-verify/tests/fixtures/cuts.fixture` | 14,392-byte offline `safetensors` fixture used by integration and red-team suites |
| [`crates/pu-verify/tests/replay.rs`](../../crates/pu-verify/tests/replay.rs) | 3 multi-token integration tests (PU01 exact wire round-trip, calibrated heterogeneous spot-checking with zero false alarms, wave counter separation) |
| [`crates/pu-verify/tests/security.rs`](../../crates/pu-verify/tests/security.rs) | 12 negative `S3`/`S5` security tests (tail-bit flip, MoE routing, 0.5%–5% noise, pre-quant JL tamper, NaN payloads, calibration tampering, generation freeze & bans) |
| [`crates/pu-verify/tests/redteam_issue_24.rs`](../../crates/pu-verify/tests/redteam_issue_24.rs) | 12 permanent adversarial regression tests (S2 wire bombs/exhaustive bit-flips, malformed layout matrix, 6-codec boundaries, 24 Top-K permutations & K=1..32 sweep, outward rounding, JL/policy/failover edges, 300-case mutation fuzz, S6 sanitization) |

### Verification commands

```sh
cargo test -p pu-verify --all-targets
cargo clippy -p pu-verify --all-targets -- -D warnings
python3 check.py
git diff --check
```

---

[Architecture](../../ARCHITECTURE.md) · [Invariants](../../INVARIANTS.md) · [Protocol](../PROTOCOL.md) · [Security](../../SECURITY.md) · [Roadmap](../../ROADMAP.md) · [`pu-proto`](pu-proto.md)

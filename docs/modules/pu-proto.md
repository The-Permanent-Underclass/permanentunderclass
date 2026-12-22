# `pu-proto`: Bounded Wire Framing & Typed Tensor Cuts

`pu-proto` is the memory-safe Rust wire codec for Permanent Underclass. Every control message, AI tensor cut, shard chunk, and training-round commitment sent between nodes passes through `pu-proto` before any payload memory is allocated or handed to an ML worker.

---

## 1. Plain-English Overview

### The problem it solves

In Permanent Underclass, no single consumer computer holds an entire 200 GB–1 TB frontier AI model. Instead, a client splits a model across several volunteer machines ("donors") over Tor, passing intermediate math arrays ("tensors") from one machine to the next like a relay race.

Because anyone can join this permissionless network, any peer on the other end of a connection might be buggy or actively hostile. If a node blindly trusts incoming network messages, a malicious peer can trivially attack it:

- **Memory bombs:** Claim a message is 4 GB long, send 10 bytes, and force the receiver to allocate gigabytes of RAM until the OS kills it.
- **Shape & overflow tricks:** Send a tensor claiming dimensions `65536 × 65536 × 65536` so naive `width * height * depth` multiplication wraps around to a tiny number and corrupts buffers.
- **Arbitrary code / untyped blobs:** Sneak pickled Python objects or unexpected data formats straight into the ML worker.
- **Replay & frame splicing:** Re-send an old response from a dead worker after failover, corrupting an active conversation.

### The everyday mental model

Think of `pu-proto` as a **strict airport customs desk** sitting in front of the warehouse (the ML worker):

1. **Check the passport first (`FrameHeader`).** Every shipment starts with a 12-byte label showing the exact protocol stamp (`PU01`), version (`1`), shipment category (one of 10 allowed types), and total weight (`payload_len`). Unknown categories or overweight labels are rejected immediately—no warehouse space is touched.
2. **Reserve floor space up front (`SessionQuota`).** Before unloading a single box, customs reserves the shipment's declared byte count from the session's shared memory budget. If the budget is full, the shipment is turned away. When the shipment is processed or fails inspection, the reservation is released automatically.
3. **Inspect the full manifest before opening any crate (`TensorDescV1` + `Cut` schema).** For tensor shipments, every 48-byte tensor descriptor (data type, dimensions, exact byte count, and CRC32C checksum) arrives *before* the raw numbers. Customs checks every descriptor—and checks that related tensors agree on batch size and sequence length—before allocating a single byte of tensor memory.
4. **Unload in small wheelbarrows (`read_data`).** Even after a 64 MiB shipment passes inspection, customs never reserves all 64 MiB up front on a peer's promise. It reads in 16 KiB chunks and grows the buffer only as real bytes actually arrive.

Because `pu-proto` compiles with `#![forbid(unsafe_code)]`, has zero pickle/dynamic-code support, and rejects malformed inputs before allocating payload buffers, untrusted network bytes never reach the Python/PyTorch worker raw.

---

## 2. Where It Fits in the System

`pu-proto` sits in the **Rust Control & Transport Plane** directly above the Tor v3 + pinned TLS 1.3 transport (`pu-net`) and below the session orchestrator / worker supervisor (`pu-node`). See [ARCHITECTURE.md](../../ARCHITECTURE.md) and [docs/PROTOCOL.md](../PROTOCOL.md) for full node topology.

```mermaid
flowchart LR
    subgraph Peer["Remote Peer (Client or Donor)"]
        PeerNet["Tor v3 Onion + Pinned TLS 1.3"]
    end

    subgraph LocalNode["Local Node (Rust Control & Transport Plane)"]
        Net["pu-net\nTor v3 Stream & Pinned TLS 1.3"]
        Proto["pu-proto\n1. Header & Cap Validation\n2. Atomic SessionQuota Reserve\n3. Descriptor CRC & Schema Check\n4. 16 KiB Chunked Decode"]
        Node["pu-node\nSessionMeta Freshness,\nRouter, Failover & Supervisor"]
        Shards["pu-shards\nBLAKE3 Merkle Store"]
    end

    subgraph Sandbox["Isolated ML Execution Plane (No Network)"]
        Worker["Python / PyTorch Worker\n(Closed Ops, Read-Only Weights)"]
    end

    PeerNet <-->|"PU01 Frames\n(Tor 514 B cells / 498 B payload)"| Net
    Net -->|"Byte stream\n(Frame::read_from)"| Proto
    Proto -->|"Encoded bytes\n(Frame::encode)"| Net
    Proto -->|"ReceivedFrame<'a>\n(holds QuotaPermit)"| Node
    Node -->|"ShardFetch chunks"| Shards
    Node <-->|"Validated Cut & OpParamsV1\n(Local IPC / Shared Mem)"| Worker
```

### Design boundaries

- **What `pu-proto` owns:** Canonical binary encoding/decoding of `PU01` frames, pre-allocation size and memory-quota enforcement, typed tensor cut schema validation, fixed-width V1 control/flow/IPC records, domain-separated BLAKE3 hashing, and Tor v3 cell budgeting math.
- **What `pu-proto` intentionally delegates to callers:** TLS 1.3 transport authentication (`pu-net`), checking `SessionMeta::validate_freshness` and matching `(stage_id, seq_pos)` against an active RPC (`pu-node`), BLAKE3 verification of fetched shard bytes (`pu-shards`), and discarding the underlying stream whenever `Frame::read_from` returns an error (rejected bodies are never drained).

---

## 3. How It Works (Building Blocks & Design)

All multi-byte integers across `pu-proto` are **little-endian (LE)** and packed with **zero Rust ABI padding**. Wire sizes are explicit constants and identical across 32-bit/64-bit platforms.

### 3.1 Four-stage header-first decode pipeline

When `Frame::read_from(reader, &quota)` reads from a stream, it executes four strict gates in order:

```text
[12 B FrameHeader] -> (1) Validate magic, version, msg_type, payload_len <= cap
                            |
                            v
                      (2) Atomically reserve payload_len in SessionQuota -> QuotaPermit
                            |
                            v
[Body: take(len)]  -> (3) Decode SessionMeta (42 B) + Cut flags (1 B) + kv_anchor (32 B)
                          + all TensorDescV1 (48 B each, CRC32C + cross-tensor schema)
                          + verify exact remaining byte count == sum(tensor sizes)
                            |
                            v
                      (4) Stream tensor/shard bytes via 16 KiB stack buffer,
                          growing Vec<u8> geometrically with try_reserve_exact
                            |
                            v
                      Return ReceivedFrame<'a> (holds Frame + QuotaPermit<'a>)
```

If **any** gate fails, `QuotaPermit` drops immediately and returns the reserved bytes to `SessionQuota`. If failure happens in gates (1)–(3), or while reading the very first 16 KiB chunk in gate (4), **zero heap allocations** occur.

### 3.2 `FrameHeader`, `MsgType`, and `Frame` (`src/frame.rs`)

Every `PU01` frame starts with a fixed **12-byte header** (`FrameHeader::SIZE == 12`):

| Byte offset | Width | Field | Validation rule |
| --- | ---: | --- | --- |
| `0..4` | 4 B | `magic` | Must equal ASCII `b"PU01"` (`ProtoError::BadMagic`). |
| `4..6` | 2 B | `version` | `u16` LE, must equal `1` (`ProtoError::BadVersion`). |
| `6..8` | 2 B | `msg_type` | `u16` LE, closed enum `1..=10` (`ProtoError::UnknownMsgType`). |
| `8..12` | 4 B | `payload_len` | `u32` LE payload length excluding header; must be `<= msg_type.max_frame_bytes()` (`ProtoError::FrameTooLarge`). |

#### Closed message set & payload limits

Payload limits include `SessionMeta` and tensor descriptors, excluding the 12-byte `FrameHeader`:

- `MAX_CONTROL_FRAME_BYTES` = **4,096 B** (4 KiB)
- `MAX_VERIFY_FRAME_BYTES` = **4,194,304 B** (4 MiB)
- `MAX_LOGICAL_FRAME_BYTES` = **67,108,864 B** (64 MiB)

| Tag (`u16`) | `MsgType` / `Frame` variant | Cap | Starts with `SessionMeta` (42 B)? | Payload fields (in exact wire order) |
| ---: | --- | ---: | :---: | --- |
| `1` | `Hello` | 4 KiB | No | `nonce: [u8; 16]` (16 B total) |
| `2` | `ReserveKv` | 4 KiB | Yes | `meta` (42 B), `max_tokens: u32` (46 B total) |
| `3` | `ForwardReq` | 64 MiB | Yes | `meta` (42 B), `cut: Cut` |
| `4` | `ForwardResp` | 64 MiB | Yes | `meta` (42 B), `cut: Cut` |
| `5` | `VerifyReq` | 4 MiB | Yes | `meta` (42 B), `cut: Cut` |
| `6` | `VerifyResp` | 4 MiB | Yes | `meta` (42 B), `cut: Cut` |
| `7` | `Cancel` | 4 KiB | Yes | `meta` (42 B total) |
| `8` | `TrainRound` | 64 MiB | Yes | `meta` (42 B), `parent_checkpoint_digest: [u8; 32]`, `data_manifest_digest: [u8; 32]`, `round_id: u64`, `hyperparams_digest: [u8; 32]` (146 B total) |
| `9` | `ShardFetch` | 64 MiB | No | `shard_digest: [u8; 32]`, `offset: u64`, `data_len: u32`, `data: [u8; data_len]` (max `data_len` = 67,108,820 B; empty `data` requests a chunk) |
| `10` | `Error` | 4 KiB | No | `code: u16` (2 B total) |

`Frame::decode` requires the input slice to match `12 + payload_len` bytes exactly (`UnexpectedEof` if short, `TrailingBytes` if long). `Frame::read_from` reads exactly `12 + payload_len` bytes from any `std::io::Read` stream and leaves the next frame's header untouched.

### 3.3 Session memory quota & freshness metadata (`src/session.rs`)

#### `SessionQuota` and `QuotaPermit<'a>`

`SessionQuota` holds an `AtomicUsize` byte budget shared across all concurrent streams of a session:

- `SessionQuota::new(bytes)` initializes the budget (`const fn`).
- `try_reserve(len)` atomically subtracts `len` via lock-free compare-and-swap (`checked_sub`), returning `Err(ProtoError::QuotaExceeded)` if insufficient.
- The returned `QuotaPermit<'a>` is `#[must_use]` and restores `len` bytes automatically on `Drop`.
- `ReceivedFrame<'a>` wraps `(Frame, QuotaPermit<'a>)` and implements `Deref<Target = Frame>`, keeping the session budget charged until the caller drops the decoded frame and its buffers.

#### `SessionMeta` (42 bytes)

Every session-scoped message (`MsgType` `2..=8`) begins with `SessionMeta` (`SessionMeta::SIZE == 42`), with no optional tag:

| Byte offset | Width | Field | Type | Purpose |
| --- | ---: | --- | --- | --- |
| `0..16` | 16 B | `session_nonce` | `[u8; 16]` | Ephemeral per-session identifier. |
| `16..24` | 8 B | `attempt_id` | `u64` LE | Active execution attempt ID; changes on failover. |
| `24..28` | 4 B | `generation` | `u32` LE | Monotonic failover counter. |
| `28..30` | 2 B | `stage_id` | `u16` LE | Pipeline stage index. |
| `30..34` | 4 B | `seq_pos` | `u32` LE | Token sequence position. |
| `34..42` | 8 B | `deadline_ms` | `u64` LE | Expiration timestamp (milliseconds). |

Callers invoke `meta.validate_freshness(expected_nonce, expected_attempt, min_generation, now_ms)` before dispatch. It checks in strict order:

1. `session_nonce != expected_nonce || attempt_id != expected_attempt` → `ProtoError::SessionMismatch`
2. `generation < min_generation` → `ProtoError::StaleGeneration`
3. `now_ms >= deadline_ms` → `ProtoError::Expired`

### 3.4 Typed tensor cuts & block-quantized dtypes (`src/tensor.rs`)

#### `DType` (closed 1-byte tags `1..=8`)

Tensor payloads are contiguous, row-major, little-endian bytes. Block-quantized formats pack elements into **padded 32-element blocks** (`blocks = ceil(elements / 32)`) followed by a trailing array of **2-byte LE `BF16` scales** (one scale per block):

| Tag | `DType` | Element / Block layout | `data_bytes` | `scale_bytes` | Total bytes for `N` elements |
| ---: | --- | --- | --- | --- | --- |
| `1` | `BF16` | 2 B scalar | `2 * N` | `0` | `2 * N` |
| `2` | `FP32` | 4 B scalar | `4 * N` | `0` | `4 * N` |
| `3` | `Int32` | 4 B scalar | `4 * N` | `0` | `4 * N` |
| `4` | `Uint8` | 1 B scalar | `N` | `0` | `N` |
| `5` | `FP16` | 2 B scalar | `2 * N` | `0` | `2 * N` |
| `6` | `Int8B32` | 32-elem block (32 B data + 2 B scale) | `32 * ceil(N / 32)` | `2 * ceil(N / 32)` | `34 * ceil(N / 32)` |
| `7` | `Int4B32` | 32-elem block (16 B data + 2 B scale) | `16 * ceil(N / 32)` | `2 * ceil(N / 32)` | `18 * ceil(N / 32)` |
| `8` | `Fp8B32` | 32-elem block (32 B data + 2 B scale) | `32 * ceil(N / 32)` | `2 * ceil(N / 32)` | `34 * ceil(N / 32)` |

**Worked size examples:**
- `Int8B32` with shape `[1]` or `[2, 16]` (1 or 32 elements): `1` block → `32 B` data + `2 B` scale = **34 B**.
- `Int8B32` with shape `[33]` (33 elements): `2` blocks → `64 B` data + `4 B` scale = **68 B**.
- `Int4B32` with shape `[33]`: `2` blocks → `32 B` data + `4 B` scale = **36 B**.
- `Int8B32` with shape `[1, 896, 32768]` (29,360,128 elements = 917,504 blocks): `29,360,128 B` data + **`1,835,008 B`** scales = **31,195,136 B**.

Shape validation requires `1 <= rank <= 4`, all dimensions `> 0`, no `u32` arithmetic overflow (`SizeOverflow`), and total byte size `<= 67,108,864` (`FrameTooLarge`).

#### `Cut` wire layout and schema rules

A `Cut` carries the typed tensors crossing a pipeline stage boundary:

```text
+-----------+--------------------+-----------------------------+----------------------+
| flags (1B)| kv_anchor (32 B)   | TensorDescV1 × M (48 B ea)  | Raw tensor bytes × M |
+-----------+--------------------+-----------------------------+----------------------+
```

The `flags` byte selects optional fields:

| Bit | Mask | Field selected | Constraint |
| ---: | --- | --- | --- |
| `0` | `0x01` | `moe_expert_ids` | Optional |
| `1` | `0x02` | `moe_router_weights` | Requires bit `0` (`moe_expert_ids`) to also be set (`InvalidShape`) |
| `2` | `0x04` | `draft_mask` | Optional |
| `3` | `0x08` | `logits_out = Dense(T)` | Mutually exclusive with bit `4` (`InvalidFlags`) |
| `4` | `0x10` | `logits_out = TopK { indices, values }` | Mutually exclusive with bit `3`; emits `indices` descriptor/data before `values` |
| `5..7` | `0xe0` | Reserved | Must be `0` (`InvalidFlags`) |

All descriptors precede all payload bytes, in fixed order (`hidden_states`, `position_ids`, `moe_expert_ids`, `moe_router_weights`, `draft_mask`, `logits_out`). Before reading the first tensor data byte, `Cut::validate_schema` enforces every role and cross-tensor shape invariant:

| Field | Allowed `DType`s | Required rank | Shape rule (relative to `hidden_states = [B, S, H]`) |
| --- | --- | ---: | --- |
| `hidden_states` | `BF16`, `FP32`, `Int8B32`, `Int4B32`, `Fp8B32` | 3 | `[B, S, H]` (note: `FP16` is rejected here) |
| `position_ids` | `Int32` | 2 | `[B, S]` (exact match to `hidden_states.dims[..2]`) |
| `moe_expert_ids` | `Int32` | 3 | `[B, S, top_k]` (matches `[B, S]`) |
| `moe_router_weights` | `FP32` | 3 | Exact match to `moe_expert_ids.dims` (rejected if `moe_expert_ids` absent) |
| `draft_mask` | `Uint8`, `Int32` | 2 | `[B, draft_len]` (matches `[B]`) |
| `logits_out` (`Dense`) | `FP32`, `BF16` | 3 | `[B, sample_pos, vocab]` (matches `[B]`) |
| `logits_out` (`TopK.indices`) | `Int32` | 3 | `[B, sample_pos, K]` (matches `[B]`) |
| `logits_out` (`TopK.values`) | `FP32`, `BF16` | 3 | Exact match to `TopK.indices.dims` |

### 3.5 Fixed-width V1 registry records & domain hashing (`src/registry.rs`)

`pu_proto::registry` defines packed, fixed-width binary records for flow control, piggyback reciprocity/commit control, tensor descriptors, and supervisor-to-worker IPC. CRC-protected records end with a 4-byte LE `CRC32C` over all preceding bytes (framing integrity check, **not** a substitute for TLS 1.3 authentication).

Also exported: `MAX_KV_SNAPSHOT_BYTES = 67_108_864` (64 MiB), `ERR_CREDIT_NAMESPACE: u16 = 0x11`, and `domain_hash(domain: &str, canonical_bytes: &[u8]) -> [u8; 32]`, which calls `blake3::derive_key(domain, canonical_bytes)` so domain tags cannot collide across variable-length prefix boundaries.

| Record | Size | CRC32C? | Field layout (byte offsets, all integers LE) & validation |
| --- | ---: | :---: | --- |
| `PiggybackCtrlV1` | 16 B | No | `0`: `accepted_len: u8`; `1`: `ctrl_flags: u8`; `2..4`: `tft_epoch: u16`; `4..8`: `tft_credit_delta_st_i32: i32`; `8..16`: `commitment_root_hi64: u64`. Bit `0x02` in `ctrl_flags` returns `CreditNamespaceViolation` (`0x11`); bits `0xfc` must be `0`; if bit `0x01` is `0`, `tft_credit_delta_st_i32` must be `0` (`InvalidFlags`). |
| `FlowCreditV1` | 48 B | Yes (`44..48`) | `0..16`: `session_nonce`; `16..24`: `stream_id: u64`; `24..32`: `credit_seq: u64`; `32..40`: `granted_bytes: u64`; `40..44`: `granted_cells: u32`; `44..48`: `crc32c`. |
| `FlowChunkHeaderV1` | 16 B | Yes (`12..16`) | `0..8`: `stream_id: u64`; `8..10`: `chunk_seq: u16`; `10..12`: `chunk_cells: u16` (must be in `1..=480`, else `InvalidChunkCells`); `12..16`: `crc32c`. |
| `TensorDescV1` | 48 B | Yes (`44..48`) | `0`: `dtype: u8`; `1`: `rank: u8`; `2..4`: reserved zeros; `4..20`: `dims: [u32; 4]` (unused axes zero); `20..36`: 16 reserved zeros; `36..40`: `data_bytes: u32`; `40..44`: `scale_bytes: u32`; `44..48`: `crc32c`. Recomputes `(data_bytes, scale_bytes)` from `(dtype, shape)` even if CRC matches (`LengthMismatch`). |
| `OpParamsV1` | 64 B | No | `0..16`: `session_nonce`; `16..24`: `attempt_id: u64`; `24..28`: `generation: u32`; `28..36`: `eps_tol_id: [u8; 8]`; `36..40`: `seq_pos: u32`; `40..44`: `max_tokens: u32`; `44..46`: `stage_id: u16`; `46..48`: `flags: u16`; `48..56`: `req_id: u64`; `56..64`: `deadline_unix_ms: u64`. |

### 3.6 Tor v3 cell math (`src/tor_cell.rs`)

Tor v3 splits traffic into fixed 514-byte cells carrying 498 application bytes each, with stream-level `SENDME` flow control every 500 cells. `pu_proto::tor_cell` provides `const` constants and helpers so flow-control chunks stay cleanly below a single `SENDME` window:

| Symbol | Value / Formula | Meaning |
| --- | ---: | --- |
| `TOR_CELL_BYTES` | `514` | Wire size of one Tor v3 relay cell. |
| `TOR_APP_BYTES_PER_CELL` | `498` | Usable application payload bytes per cell. |
| `TOR_SENDME_STREAM_CELLS` | `500` | Tor stream-level SENDME window. |
| `TOR_SENDME_CIRC_CELLS` | `1000` | Tor circuit-level SENDME window. |
| `TOR_MAX_FLOW_CHUNK_CELLS` | `480` | Max cells per `FlowChunkHeaderV1` chunk. |
| `TOR_MAX_FLOW_CHUNK_PAYLOAD` | `239_024` | `480 * 498 - 16` B (excludes the 16-byte `FlowChunkHeaderV1`). |
| `tor_cells_for_bytes(n)` | `n.div_ceil(498)` | Number of Tor cells required for `n` app bytes (`0` for `n == 0`). |
| `tor_wire_bytes(n)` | `tor_cells_for_bytes(n).saturating_mul(514)` | Total Tor wire bytes (saturates to `usize::MAX` on overflow). |

**Worked example:** Sending `243,728` application bytes consumes `ceil(243,728 / 498) = 490` cells = `490 × 514 = 251,860` wire bytes on the Tor circuit.

### 3.7 Error taxonomy (`ProtoError` in `src/lib.rs`)

`ProtoError` intentionally carries **zero peer-provided strings, session nonces, or payload bytes** so logging any error cannot leak canary secrets (`S6`):

| Variant | Display message | Trigger condition |
| --- | --- | --- |
| `UnexpectedEof` | `unexpected end of frame` | Input or stream ended before expected bytes arrived. |
| `Io(io::ErrorKind)` | `stream error: {0}` | Non-EOF `std::io::Error` from the underlying reader. |
| `TrailingBytes` | `trailing bytes` | Extra bytes after a frame (`decode`) or record, or unconsumed bytes inside `payload_len`. |
| `BadMagic` | `bad PU01 magic` | Bytes `0..4` != `b"PU01"`. |
| `BadVersion` | `unsupported protocol version` | Bytes `4..6` != `1u16` LE. |
| `UnknownMsgType` | `unknown message type` | Bytes `6..8` outside `1..=10`. |
| `FrameTooLarge` | `frame exceeds message limit` | `payload_len > msg_type.max_frame_bytes()` or tensor exceeds `64 MiB`. |
| `QuotaExceeded` | `session quota exceeded` | `SessionQuota::try_reserve` lacked `payload_len` bytes. |
| `AllocationFailed` | `payload allocation failed` | `Vec::try_reserve_exact` failed under OOM. |
| `SessionMismatch` | `session or attempt mismatch` | `session_nonce` or `attempt_id` mismatch in `validate_freshness`. |
| `StaleGeneration` | `stale generation` | `generation < min_generation` in `validate_freshness`. |
| `Expired` | `deadline expired` | `now_ms >= deadline_ms` in `validate_freshness`. |
| `InvalidDType` | `invalid tensor dtype` | Unknown `DType` tag or dtype disallowed for that `Cut` field. |
| `InvalidShape` | `invalid tensor shape` | Rank outside `1..=4`, zero dim, nonzero unused axis, or cross-tensor mismatch. |
| `SizeOverflow` | `tensor size overflow` | `u32` overflow computing elements, data bytes, or scale bytes. |
| `LengthMismatch` | `inconsistent byte count` | Descriptor `data_bytes`/`scale_bytes`, tensor buffer len, or body length disagrees. |
| `InvalidFlags` | `invalid flags or reserved bits` | Reserved bits nonzero, `Dense | TopK` both set, or nonzero TFT delta with flag bit 0 clear. |
| `CreditNamespaceViolation` | `credit namespace violation (0x11)` | Bit `0x02` set in `PiggybackCtrlV1::ctrl_flags`. |
| `InvalidChunkCells` | `invalid flow chunk cell count` | `FlowChunkHeaderV1::chunk_cells` outside `1..=480`. |
| `BadCrc` | `CRC32C mismatch` | Trailing 4-byte LE CRC32C check failed on a sealed V1 record. |

---

## 4. Quick Start & Real Usage Examples

### Run the crate tests

```sh
# Run all unit tests, integration tests, allocation tests, red-team tests, and doctests
cargo test -p pu-proto

# Run only the zero-allocation red-team harness
cargo test -p pu-proto --test redteam_allocation

# Run only the Issue #16 adversarial regression suite
cargo test -p pu-proto --test redteam_issue_16
```

### Example 1: Encode, stream-decode, and validate a `ForwardReq` tensor cut

```rust
use pu_proto::registry::domain_hash;
use pu_proto::{Cut, DType, Frame, LogitsOut, ProtoError, SessionMeta, SessionQuota, TensorCut};

fn roundtrip_moe_forward() -> Result<(), ProtoError> {
    let meta = SessionMeta {
        session_nonce: [0xab; 16],
        attempt_id: 42,
        generation: 3,
        stage_id: 1,
        seq_pos: 128,
        deadline_ms: 1_800_000_000_000,
    };

    let make_tensor = |dtype: DType, shape: &[u32]| -> Result<TensorCut, ProtoError> {
        let len = dtype.expected_bytes(shape)?;
        Ok(TensorCut {
            dtype,
            shape: shape.to_vec(),
            data: vec![0u8; len],
        })
    };

    let cut = Cut {
        hidden_states: make_tensor(DType::BF16, &[1, 4, 32])?,
        position_ids: make_tensor(DType::Int32, &[1, 4])?,
        moe_expert_ids: Some(make_tensor(DType::Int32, &[1, 4, 2])?),
        moe_router_weights: Some(make_tensor(DType::FP32, &[1, 4, 2])?),
        draft_mask: None,
        kv_anchor: domain_hash("pu-proto kv v1", b"kv-step-128"),
        logits_out: Some(LogitsOut::TopK {
            indices: make_tensor(DType::Int32, &[1, 1, 8])?,
            values: make_tensor(DType::BF16, &[1, 1, 8])?,
        }),
    };

    // 1. Encode into canonical PU01 wire bytes
    let wire = Frame::ForwardReq { meta, cut }.encode()?;

    // 2. Decode from any std::io::Read stream under a shared SessionQuota
    let quota = SessionQuota::new(1024 * 1024);
    let mut stream = wire.as_slice();
    let received = Frame::read_from(&mut stream, &quota)?;
    assert!(stream.is_empty());

    // 3. Validate freshness before dispatching to the ML worker
    if let Some(rx_meta) = received.session_meta() {
        rx_meta.validate_freshness(&[0xab; 16], 42, 3, 1_799_999_999_000)?;
    }

    // 4. Quota is automatically released when `received` is dropped
    drop(received);
    assert_eq!(quota.remaining_bytes(), 1024 * 1024);
    Ok(())
}
```

### Example 2: Fixed-width registry records, domain hashing, and Tor cell math

```rust
use pu_proto::registry::{domain_hash, FlowChunkHeaderV1, FlowCreditV1};
use pu_proto::tor_cell::{
    tor_cells_for_bytes, tor_wire_bytes, TOR_MAX_FLOW_CHUNK_CELLS, TOR_MAX_FLOW_CHUNK_PAYLOAD,
};
use pu_proto::ProtoError;

fn flow_and_tor_example() -> Result<(), ProtoError> {
    // Budget a single Tor flow chunk under the 500-cell SENDME window
    assert_eq!(TOR_MAX_FLOW_CHUNK_PAYLOAD, 239_024);
    assert_eq!(tor_cells_for_bytes(243_728), 490);
    assert_eq!(tor_wire_bytes(243_728), 251_860);

    // Encode and verify CRC32C-sealed flow credit & chunk header
    let credit = FlowCreditV1 {
        session_nonce: [7; 16],
        stream_id: 1,
        credit_seq: 10,
        granted_bytes: TOR_MAX_FLOW_CHUNK_PAYLOAD as u64,
        granted_cells: TOR_MAX_FLOW_CHUNK_CELLS as u32,
    };
    let credit_wire: [u8; 48] = credit.encode();
    assert!(FlowCreditV1::decode(&credit_wire)? == credit);

    let chunk = FlowChunkHeaderV1 {
        stream_id: 1,
        chunk_seq: 0,
        chunk_cells: TOR_MAX_FLOW_CHUNK_CELLS as u16,
    };
    let chunk_wire: [u8; 16] = chunk.encode()?;
    assert!(FlowChunkHeaderV1::decode(&chunk_wire)? == chunk);

    // Domain-separated BLAKE3 digest
    let anchor = domain_hash("pu-proto kv v1", b"committed-prefix");
    assert_eq!(anchor.len(), 32);
    Ok(())
}
```

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

`pu-proto` directly enforces the wire-layer halves of `INV-2`, `INV-3`, `INV-5`, `INV-6`, and `INV-7` (see [INVARIANTS.md](../../INVARIANTS.md)) and provides automated negative coverage for `S2`, `S5`, and `S6` (see [SECURITY.md](../../SECURITY.md)).

### Attack-to-defense mapping

| Attack / Failure | Invariant / Test ID | How `pu-proto` blocks it |
| --- | --- | --- |
| **Oversize header / memory bomb** (e.g., declaring 4 GiB or 64 MiB+1) | `INV-7`, `S2` | `FrameHeader::decode` validates `payload_len <= msg_type.max_frame_bytes()` before touching `SessionQuota` or allocating heap memory. |
| **Slow-loris / phantom-body OOM** (declaring 63 MiB valid cut, sending 10 bytes) | `INV-7`, `S2` | `read_data` reads into a fixed 16 KiB stack buffer first and only grows the `Vec<u8>` via `try_reserve_exact` after a full chunk arrives. Partial first-chunk EOF makes **0 heap allocations**. |
| **Concurrent session memory exhaustion** | `INV-7`, `S2`, `S5` | Lock-free `SessionQuota::try_reserve` bounds total in-flight payload bytes across all streams; `QuotaPermit` guarantees rollback on error or drop. |
| **Tensor dimension integer overflow / zero dims / bogus lengths** | `INV-7`, `S2` | Checked `u32` arithmetic in `DType::byte_counts`, closed rank `1..=4`, non-zero dims, and `TensorDescV1::validate` recomputing `(data_bytes, scale_bytes)` even when CRC32C is valid. |
| **Pickle / untyped payload smuggling / mismatched MoE or TopK tensors** | `INV-5`, `INV-7`, `S2` | Closed `MsgType` (`1..=10`), closed `DType` (`1..=8`), and full cross-tensor schema checks (`validate_schema`) before the first data byte is read. |
| **Cross-attempt frame splicing, stale failover replies, expired RPCs** | `INV-5`, `S5` | Mandatory 42-byte `SessionMeta` on all session-scoped frames (`2..=8`) plus `validate_freshness` checking `(session_nonce, attempt_id, generation, deadline_ms)`. |
| **Training round lineage tampering** | `INV-6` | `Frame::TrainRound` explicitly binds `(meta, parent_checkpoint_digest, data_manifest_digest, round_id, hyperparams_digest)`. |
| **Single-bit wire corruption in headers or V1 records** | `S2` | Closed header bit checks plus trailing 4-byte LE `CRC32C` on `FlowCreditV1`, `FlowChunkHeaderV1`, and `TensorDescV1`. |
| **Credit-namespace confusion in piggyback control** | `INV-8` | `PiggybackCtrlV1` rejects bit `0x02` with `CreditNamespaceViolation` (`ERR_CREDIT_NAMESPACE = 0x11`) and forbids non-zero deltas when bit `0x01` is clear. |
| **Non-canonical encodings (parser differentials)** | `S2` | Reserved bytes/bits must be zero, unused `dims` axes must be zero, and trailing bytes are rejected; every accepted frame re-encodes byte-for-byte identically. |
| **Secret / prompt / route canary leaks in error logs** | `S6` | `ProtoError` formats only static messages and `io::ErrorKind`, never peer bytes or session identifiers. |

### What the permanent `redteam_*` regression suites prove

Issue #16 ships two dedicated adversarial test targets that stay in CI permanently:

1. **`crates/pu-proto/tests/redteam_allocation.rs` (`rt_allocation_hostile_frames_zero_heap_before_failure`)**
   - Installs a process-wide `stats_alloc` global allocator and asserts **`allocations == 0` and `reallocations == 0`** (plus 100% `SessionQuota` restoration) across 9 hostile scenarios:
     1. Valid 63 MiB cut descriptors followed by 0 data bytes (`UnexpectedEof`).
     2. Valid 63 MiB cut descriptors followed by 10 data bytes (`UnexpectedEof`).
     3. Quota 1 byte short of `payload_len` (`QuotaExceeded`).
     4. Declared `payload_len` 1 byte short of descriptor sum (`LengthMismatch`).
     5. `VerifyReq` exceeding the 4 MiB cap (`FrameTooLarge`), even with `usize::MAX` quota.
     6. `ShardFetch` declaring 200,000 bytes but EOFing after 10 bytes (`UnexpectedEof`).
     7. `ShardFetch` internal `len` disagreeing with remaining body length (`LengthMismatch`).
     8. Valid headers with a flipped CRC32C byte in a `TensorDescV1` (`BadCrc`).
     9. Schema-invalid cut (`moe_router_weights` without `moe_expert_ids`) rejected before data read (`InvalidShape`).

2. **`crates/pu-proto/tests/redteam_issue_16.rs` (15 deterministic adversarial tests)**
   - **Header & stream boundaries:** Flips every single bit across all 12 header bytes (`rt_s2_header_every_single_byte_and_bit_is_closed`), verifies no `Read` call ever requests more than 16 KiB and rejected headers consume exactly 12 bytes (`rt_s2_stream_reader_never_reads_past_header_or_16k_chunk`), and round-trips an exact 64 MiB `ShardFetch` while rejecting `64 MiB + 1` (`rt_s2_exact_cap_boundaries_and_shard_64mib_roundtrip`).
   - **Quantized descriptors & schema matrix:** Exhaustively probes all 256 `DType` tags × ranks `0..=6` × edge dimensions (`0`, `31`, `32`, `33`, `65536`, `u32::MAX - 31`, `u32::MAX`) plus forged CRC-valid descriptors (`rt_s2_descriptor_quantized_padding_and_overflows`), and tests the full cross-tensor and `TopK`/flags rejection matrix (`rt_s2_cut_schema_cross_tensor_matrix`, `rt_s2_topk_and_flags_matrix`, `rt_s2_payload_length_mismatch_and_trailing_inside_stream`).
   - **Session & concurrency invariants:** Tests `SessionMeta` width and boundary freshness including `u64::MAX` (`rt_meta_exact_width_and_freshness_boundaries`), hammers `SessionQuota` across 12 threads × 4,000 iterations proving zero overcommit (`rt_s5_quota_thread_race_never_overcommits`), and churns 8 threads decoding valid + CRC-corrupted frames under a tight 2-frame quota (`rt_quota_shared_across_decoders_releases_on_error_and_drop`).
   - **Registry, CRC, Tor math, & deterministic fuzzing:** Sweeps every bit of `FlowCreditV1`, `FlowChunkHeaderV1`, and `TensorDescV1` (`rt_registry_crc_every_bit_and_semantics`), checks all 256 `PiggybackCtrlV1` flag values × delta edge cases, validates 512 randomized `OpParamsV1` records and `domain_hash` boundary separation (`rt_registry_op_params_and_domain_hash_width`), checks Tor cell rounding across `0..10_000` and `usize::MAX` (`rt_tor_cell_rounding_invariants_and_r10_vector`), runs 12,000 deterministic structured + random fuzz inputs (`rt_fuzz_structured_headers_descriptors_and_random_bytes_no_panic`), and sweeps every single bit of all frame types verifying canonical round-trip equivalence (`rt_deterministic_mutation_all_frames_full_bit_sweep`).

---

## 6. File & Test Map

| File | Role / Ownership |
| --- | --- |
| [`Cargo.toml`](../../Cargo.toml) | Rust workspace root registering `crates/*`. |
| [`crates/pu-proto/Cargo.toml`](../../crates/pu-proto/Cargo.toml) | Crate manifest (`blake3`, `crc32c`, `thiserror`; dev-dep `stats_alloc`). |
| [`crates/pu-proto/src/lib.rs`](../../crates/pu-proto/src/lib.rs) | `#![forbid(unsafe_code)]`, public re-exports, `ProtoError`, exact/array readers, 16 KiB chunked `read_data`, doctest (1 test). |
| [`crates/pu-proto/src/frame.rs`](../../crates/pu-proto/src/frame.rs) | `MAGIC`, `VERSION`, frame caps, `MsgType`, `FrameHeader`, `Frame`, `ReceivedFrame`, `encode`/`decode`/`read_from`. |
| [`crates/pu-proto/src/session.rs`](../../crates/pu-proto/src/session.rs) | `SessionQuota`, `QuotaPermit`, `SessionMeta` (42 B) + `validate_freshness`, and unit tests (2 tests). |
| [`crates/pu-proto/src/tensor.rs`](../../crates/pu-proto/src/tensor.rs) | `DType` (including 32-element block codecs), `TensorCut`, `LogitsOut`, `Cut` wire codec & schema validator, and unit tests (2 tests). |
| [`crates/pu-proto/src/registry.rs`](../../crates/pu-proto/src/registry.rs) | `PiggybackCtrlV1`, `FlowCreditV1`, `FlowChunkHeaderV1`, `TensorDescV1`, `OpParamsV1`, `domain_hash`, `ERR_CREDIT_NAMESPACE`, `MAX_KV_SNAPSHOT_BYTES`. |
| [`crates/pu-proto/src/tor_cell.rs`](../../crates/pu-proto/src/tor_cell.rs) | Tor v3 cell constants (`514`/`498`/`480`/`239_024`), `tor_cells_for_bytes`, `tor_wire_bytes`, and unit test (1 test). |
| [`crates/pu-proto/tests/allocation.rs`](../../crates/pu-proto/tests/allocation.rs) | Instrumented `stats_alloc` `S2` test proving zero heap allocation on untrusted lengths or partial first chunks (1 test). |
| [`crates/pu-proto/tests/frames.rs`](../../crates/pu-proto/tests/frames.rs) | Full round-trip, dense/MoE cuts, fragmented stream reads, truncation/trailing bytes, descriptor/schema rejections, and mutation smoke tests (10 tests). |
| [`crates/pu-proto/tests/registry.rs`](../../crates/pu-proto/tests/registry.rs) | Fixed-width record layouts, `PiggybackCtrlV1` credit namespace, CRC32C bit-flips, `TensorDescV1` scale checks, `OpParamsV1` offsets, and `domain_hash` separation (5 tests). |
| [`crates/pu-proto/tests/redteam_allocation.rs`](../../crates/pu-proto/tests/redteam_allocation.rs) | Permanent adversarial `stats_alloc` zero-heap-allocation regression suite (1 test covering 9 hostile scenarios). |
| [`crates/pu-proto/tests/redteam_issue_16.rs`](../../crates/pu-proto/tests/redteam_issue_16.rs) | Permanent adversarial regression suite covering headers, caps, quantized overflow, schema matrix, concurrency, CRC sweeps, Tor math, and deterministic fuzzing (15 tests). |

### Verification commands

```sh
# Run all 38 tests in pu-proto (5 unit + 1 doctest + 32 integration/red-team tests)
cargo test -p pu-proto

# Run repo-wide documentation link/anchor checks and Python checks
python3 check.py
```

[Architecture](../../ARCHITECTURE.md) · [Invariants](../../INVARIANTS.md) · [Protocol](../PROTOCOL.md) · [Security](../../SECURITY.md) · [Roadmap](../../ROADMAP.md) · [Glossary](../glossary.md)

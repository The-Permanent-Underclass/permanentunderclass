# `pu-client`: verified inference that can survive a lost donor

[Overview](#1-plain-english-overview) · [System diagram](#2-where-it-fits-in-the-system) · [Design](#3-how-it-works-building-blocks--design) · [Quick start](#4-quick-start--real-usage-examples) · [Defenses](#5-security--failure-defenses) · [Files and tests](#6-file--test-map)

## 1. Plain-English Overview

Imagine dictating a sentence to a team. Two people independently check each part of the work. Before you read the next word aloud, you write it in a notebook. If someone leaves halfway through, a replacement can use the notebook to reconstruct the sentence instead of choosing different words. A separate bookmark tells you how far the listener got.

Permanent Underclass needs that notebook because a model can be too large for any one volunteer computer. Each computer, or **donor**, runs a range of model layers called a **stage**. A donor can disappear, stall, or give the wrong answer while the model is generating text. A restart must not change the part the reader has already seen.

`pu-client` is the Rust library on the requester's machine that coordinates those stages. The unit of output is a **token**, a numbered piece of text, not necessarily a whole word. For each call to `reveal_token()`, the client checks the remote computations, chooses the token locally, checks the work needed to continue from it, and saves that decision to disk. **Only then does it return the token ID.** A failed attempt can cost more computation, but it does not consume another sampling draw.

Two boundaries matter from the start:

- **A saved token is not necessarily a delivered token.** If the app crashes between saving and displaying it, the app must catch up from the journal using its own acknowledgement count. [The restart example](#restart-without-skipping-an-undelivered-token) shows how.
- **Anonymous transport is not confidential computation.** Donors see intermediate numbers that can reveal prompt content. Only `Tier::NetworkAnonymous` is available. `Tier::Confidential` stops locally; it never falls back. The journal itself is private **plaintext**.

## 2. Where It Fits in the System

This is the requester-side session engine for the [M1 failover milestone](../../ROADMAP.md). It belongs to the Rust control plane in the [system architecture](../../ARCHITECTURE.md), not the donor's model worker. The caller supplies a trusted model boundary and an already selected set of peers. The client opens the connections; donors do not have to reach the requester or relay work to one another.

```text
Requester                                        Donor machines
---------                                        --------------
App: prompt, seed, plan, journal path
           |
           v
LocalModel: tokenize and embed one row
           |
           v                                     For each stage in order:
pu-client: FailoverCoordinator  -- ForwardReq --> primary  (activation stream)
           |                    -- VerifyReq ---> verifier (audit stream)
           |                    <-- one response per layer from each --
           v                         PU01 over Tor v3 + pinned TLS 1.3
pu-verify: compare each pair
           |-- mismatch --> stop route; if needed, ask a standby to replay
           |-- more stages --> use only the verified final row as next input
           v
LocalModel: final norm + output scores --> local sampler
           |
           v
Run the chosen token through the same verified stages
           |
           v
CommitJournal: append, sync, recheck --> return token ID to app
           |
           +--> on restart: restore decisions and replay to rebuild caches
```

The diagram shows the first draw. After that, the verified last row is already available for the next draw. [pu-net](pu-net.md) owns Tor, authentication and stream cancellation. [pu-proto](pu-proto.md) owns the bounded frame and tensor codecs. [pu-verify](pu-verify.md) compares the results. `pu-client` decides **when a result is usable, when to retry, and what survives a crash**. It does not discover donors, verify manifest signatures, train models, or provide a CLI or HTTP server.

## 3. How It Works (Building Blocks & Design)

### The inputs: a local model and a route plan

`Plan<M>` contains `model: M`, `stages: Vec<StagePool>`, `tier: Tier`, `dialer: pu_net::TorDialer` and `rpc_timeout: Duration`. Both `start` and `resume` consume the plan. Use a fresh plan on restart. Keep the model, tokenizer and execution settings pinned and deterministic across retries.

The caller implements `LocalModel`. In the signatures below, `Result<T>` means `pu_client::Result<T>` and `TensorCut` comes from `pu_proto`.

| Method on `&self` | What the caller supplies |
| --- | --- |
| `manifest() -> &Manifest` | Trusted description of the model, layer boundaries and resource costs. |
| `tokenize(prompt: &str) -> Result<Vec<u32>>` | Local prompt IDs. `start` requires at least one ID, fewer than `max_tokens`, all below `vocab_size`. |
| `embed(token: u32, position: u32) -> Result<TensorCut>` | One hidden row at a zero-based position. The client supplies the position tensor. |
| `norm_and_head(hidden: &TensorCut) -> Result<Vec<f32>>` | Final normalization and one finite score (logit) per vocabulary entry. No donor chooses the token. |

**What makes a plan valid?**

- `Manifest` carries a 32-byte `model_id_hash` covering the pinned model, tokenizer, boundaries and execution parameters. The caller supplies this digest. `vocab_size` must be nonzero, `max_tokens` must be `1..=2,147,483,647`, and `layers` must contain `1..=65,535` entries. The `embedding` boundary cannot have a router.
- A `Layer` declares its `output: Boundary`, `legal_cut_after` and byte costs. A `Boundary` specifies `width`, `dtype` and an optional `Router { experts, top_k }`. Width can change between layers. Every row must fit a verification frame. For routed layers, `1 <= top_k <= 32` and `top_k <= experts <= 2,147,483,647`.
- `StagePool { layers: Range<u16>, primary, verifier, standbys }` covers a nonempty half-open span. In order, spans must cover every layer exactly once, starting at zero. The last layer in each span must allow a cut. `1..3` means **layers 1 and 2**, not 3.
- Each `Donor` has an `OnionV3Addr`, `ArithmeticClass`, `storage_bytes` and `available_memory`. Within a pool, the primary, verifier and every standby must share the same vendor, dtype, weight quantization, kernel ABI version and deterministic flags. Across **all** pools and roles, identities must be unique. `Donor::peer_id()` is the 32-byte BLAKE3 hash of `b"pu-peer-id-v1"` followed by the onion Ed25519 public key. A different port does not make a new peer.
- The RPC timeout is inclusive from **1 ms to 120 s**. This is not a time limit on the entire `reveal_token()` call; admission, multiple stages, cache replay and retries can each require multiple operations.

Every donor in a pool must independently fit the whole span. The client sums in `u128` and compares disk and resident memory separately:

```text
rows(layer) = min(max_tokens, kv_window if present else max_tokens)
disk        = sum(storage_bytes)
resident    = sum(active_weight_bytes + recurrent_bytes + rows * kv_bytes_per_token)
```

`active_weight_bytes` cannot exceed `storage_bytes`; `Some(0)` is not a valid window. This separates weights stored on disk from weights needed in memory, the moving key/value (KV) cache used by attention, and fixed recurrent state. In the [test decoder](../../crates/pu-client/tests/support/transformer.rs), one layer stores `(4 × 16 × 16 + 3 × 48 × 16) × 4 = 13,312` weight bytes. With 64 rows of `2 × 16 × 4 = 128` KV bytes each and no recurrent state, the middle two-layer span needs **26,624 B disk and 43,008 B resident memory per donor**.

### One token, from plan to return

`FailoverCoordinator<M>` is synchronous and has one writer. `state()` returns a `SessionState`; `snapshot()` borrows the last durable `Snapshot`. There is no public provisional token accessor. These are the legal edges of `SessionState::transition`, including the retry loop:

| Transition | What happens |
| --- | --- |
| `Idle → Planned` | `Plan::start(path, prompt, seed)` validates locally, tokenizes and creates a journal. `Plan::resume(journal)` validates the recovered state and rotates the attempt. Both return **before dialing**. |
| `Planned → Admitted` or `FailoverRecovering → Admitted` | Remove banned peers, connect both roles for every span and require an exact `ReserveKv` echo on each stream. |
| `Admitted → Provisional` or `Reconciled → Provisional` | Rebuild any missing cache, compute scores locally, sample a candidate and run its row through all stages. This work is not yet durable. |
| `Provisional → Verified` | Every required layer result and anchor passed verification, including the candidate's own row. |
| `Verified → Committed` | Append and sync the token, new draw count and every layer anchor. Only a successful write and recheck advance the snapshot. |
| `Committed → Reconciled` | Save the verified last hidden row in memory for the next call. Return `Ok(token)` to the caller. |
| `Provisional → FailoverRecovering` or `Verified → FailoverRecovering` | Freeze an admitted attempt, discard the cached row and cancel the route. Failed reservations have no admitted attempt; they retry from `Planned` or `FailoverRecovering`. |
| Any nonterminal state `→ Aborted` | A failure that escapes `reveal_token()` ends this coordinator. It clears the row and cancels open links. `Aborted` has no outgoing edge. |

Any other transition returns `InvalidStateTransition` without changing the state. The coordinator drives its own transitions. Dropping it also attempts cancellation. A normal stop just means the caller stops requesting tokens; there is no automatic end-of-text policy. Calling again at `max_tokens` yields `ContextLimit` and aborts.

**Why run a token before showing it?** A cache is the donor's working memory of earlier rows. An **anchor** is a 32-byte fingerprint of that state, not the state itself. If the client saved a new token with the previous row's fingerprints, it could not check that a replacement had processed the new token. Here each commit includes the anchors **after** processing its new token. The first call processes the prompt from position 0, computes the next token from the last row, then verifies the new row. In steady state only the new row needs to travel. On a restart or retry, the cached row is gone, so the client embeds and verifies the entire committed prefix again, starting with zero anchors. After at least one draw, the last replayed position must reproduce every stored layer anchor, even if both current peers agree on a different answer.

**How the draw repeats.** `SamplerState { seed: [u8; 32], draws: u64 }` counts committed output tokens, not attempts or prompt tokens. The internal sampler takes a keyed BLAKE3 hash of the little-endian draw count using the seed. It reads the first 8 bytes as a little-endian `u64`, shifts right by 11, and divides by `2^53` to get `u` in `[0, 1)`. For each logit `x`, it computes `exp(x − max_logit)` in `f64`. It walks vocabulary order until cumulative weight exceeds `u × total_weight`, retaining the last positive weight as a rounding fallback. With the same logits, seed and committed count, a retry makes the same choice. Empty, wrong-length or non-finite scores fail locally.

### What goes over the wire

The client uses the [inference protocol](../PROTOCOL.md) with **one row at a time and exact replay at every layer**. It does not use optimistic spot checks, draft masks, remote logits or a remote sampler. The full byte codec is in [pu-proto](pu-proto.md); the following is the subset a compatible stage needs. Integers are little-endian.

```text
PU01 header  12 B   "PU01" (4) | version = 1 (2) | type (2) | payload length (4)
SessionMeta  42 B   nonce (16) | attempt_id (8) | generation (4) | stage_id (2)
                    | seq_pos (4) | deadline_ms (8)
Cut                 flags (1) | kv_anchor (32) | all descriptors (48 each)
                    | all tensor data in descriptor order
```

| Tag | Message | Payload and behavior |
| --- | --- | --- |
| 2 | `ReserveKv` | Metadata at position 0 plus `max_tokens: u32` = 46 B. The donor must echo the **entire** request. |
| 3 / 5 | `ForwardReq` / `VerifyReq` | Metadata plus the same input cut to the primary and verifier respectively. `stage_id` names the span's first layer. |
| 4 / 6 | `ForwardResp` / `VerifyResp` | Metadata plus one cut **per layer**, streamed in order. Each response sets `stage_id` to that layer's index. No additional per-layer request. |
| 7 | `Cancel` | Metadata only, 42 B. Names the original assignment and the committed prefix length. No acknowledgement required. |

For a span `1..3`, the request names layer 1 and each peer sends responses for 1, then 2. The request anchor is that span's **previous layer-2 anchor**, not the upstream stage's anchor. The client updates one anchor per verified layer. Only layer 2's verified output becomes the next span's input, and the client replaces the input anchor with the next span's own prior anchor.

The mandatory tensors are `hidden_states [1, 1, width]` and `position_ids Int32 [1, 1]` containing `seq_pos`. Hidden rows use `BF16` (2 B/element), `FP32` (4 B), or padded 32-element blocks: `Int4B32` (18 B/block), `Int8B32` or `Fp8B32` (34 B/block), including BF16 scales. A dense cut has flags `0`. A routed cut has flags `3`: it adds both `Int32` expert IDs and `FP32` weights shaped `[1, 1, top_k]` in that order. IDs must be in `[0, experts)`. No other optional fields are accepted.

**Size check.** For the width-16 FP32 test model, a forward or audit payload is `42 + 1 + 32 + 2 × 48 + 16 × 4 + 4 = 239 B` or **251 B with the header**, before TLS/Tor overhead. Routing adds `2 × 48 + 8 × top_k` bytes. `FrameLimits` caps payloads at **4,194,304 B** even on forward streams. All links share **8,388,608 B** of in-flight payload quota; both response permits stay charged during comparison. This is not a total process memory cap.

### Isolation, freshness and exact comparison

The durable nonce identifies the journal session. The wire nonce identifies a particular assignment. The client takes the first 16 bytes of BLAKE3 in derive-key context `pu-client-assignment-v1` over the durable nonce, generation, attempt ID, span start and scope, in that order. Scope is empty for ordinary work and `b"dispute"` for a challenge. `IsolationCred::new` uses that nonce, slot `0` and distinct `Activation` and `Audit` roles. `TorDialer` pins the Ed25519 key from the v3 onion address inside TLS 1.3.

1. **Check the envelope.** `pu-net` binds a stream to its nonce. For a decoded reply, `Link::receive` requires exact `SessionMeta` equality and `now_ms < deadline_ms` (Unix milliseconds). An old **or future** generation, wrong attempt, layer, position or altered deadline cannot count as evidence. Noncurrent metadata is skipped within the existing budget. A stream-level nonce failure, missing metadata or wrong message type for a current reply fails the link.
2. **Keep the deadline fixed.** A reservation has its own budget. A span's two sends, stale drops and per-layer replies share one monotonic deadline. A watchdog uses `CancelHandle` to interrupt blocked I/O. Sending junk or extending the timestamp cannot buy another timeout.
3. **Check the work.** `StepEvidence::from_response` uses the locally pinned peer and arithmetic class, tolerance ID `[0; 8]`, no token ID and no sketch. Each cut must match the manifest and any replay target. `ExactVerifier` compares layouts, positions, expert choices, anchors and exact floating tensor digests, including padding and scales. Equal NaNs are still invalid. A matching top score alone would miss a one-bit change.

### When a donor fails or two answers disagree

A disconnect, timeout, malformed reply or attributable verification fault stops the attempt. A **disagreement between two otherwise valid answers** is different: it does not say which donor is wrong.

1. **Freeze and cancel.** Discard the in-memory last row. Send `Cancel` directly to open links in reverse order, downstream first, rather than through the failed donor. Cancellation is best effort with a shared budget of `min(rpc_timeout, 1 s)`. Drop the links without waiting for acknowledgements.
2. **Identify the failed peer.** Bad layout, non-finite data or a mismatch with a required durable anchor can identify the sender directly. On disagreement the verifier also checks each result against itself for invalid evidence. Self-comparison can disqualify a result; it cannot authorize one.
3. **If both answers are valid but differ, ask a witness.** Keep only the original span input and the two disputed cuts, plus layer and position. A randomly selected same-class standby gets an isolated audit stream. Fresh upstream pairs replay the committed rows **before** the disputed position to rebuild its input history. The rebuilt span anchor must match the original request. The witness then runs that exact request. A unique match identifies the *other* peer as the outlier. The client cancels the temporary reservations. It never forwards, samples from or commits a disputed result or the witness's answer.
4. **Handle a lost witness separately.** A disconnect is not a vote. Record that peer's ban and a new attempt, keep the original evidence frozen, and retry with an eligible standby. A three-way disagreement, inconsistent rebuild or another upstream dispute ends in `UnresolvedDispute`, not repeated voting. No eligible witness or replacement means `StandbysExhausted`.
5. **Rotate and rebuild.** For an identified fault, append a rotation with the failed `PeerId`, increment `generation` by exactly one and choose a random `u64` attempt ID different from the previous one. Remove banned standbys and replace only banned roles. Reopen **all** pairs, reserve again and replay the committed prefix. Only then retry the draw. A successful witness is still eligible as a replacement.

The planner supplies the initial pair. Replacement selection ignores speed. For `n` eligible spares it draws a random `u64`, rejects values below `n.wrapping_neg() % n` to avoid modulo bias, then uses `draw % n`. `swap_remove` takes a replacement out of the pool. Bans are session-wide and survive restart.

**Worked failure at position 7.** The [session tests](../../crates/pu-client/tests/session.rs) use the byte tokenizer on `"PU!"` (IDs `80, 85, 33`) and seed `[29; 32]`. Positions 0–2 are the prompt. After four outputs, positions 0–6 are durable, `draws = 4`, and the next row is 7. If the middle primary dies on row 7, generation 0 is cancelled. The replacement in generation 1 rebuilds rows 0–6, then processes the candidate at 7 using draw 4. Committing that row advances `draws` to 5. Killing the donor *after* the preceding commit likewise never re-emits position 6. The tests compare all 12 output IDs and each set of layer anchors with the uninterrupted run.

### The `PUJ1` journal on disk

`CommitJournal` is an exclusive writer. Its `Snapshot` reconstructs `session_nonce`, `model_id_hash`, `generation`, `attempt_id`, `committed_prefix`, `sampler_state`, `kv_anchors` and `banned_peers`. The prefix includes the prompt. `generated_tokens()` borrows just its final `draws` IDs. The journal saves decisions, not model weights, cache tensors, connections or the caller's delivery count.

Each record is little-endian and adds **48 B** to its body. The body length must be `1..=67,108,864` bytes. This is a per-record bound, not a limit on file size.

```text
12 B header    "PUJ1" (4) | body_len: u32 (4) | bitwise NOT of body_len (4)
     body      one of the three layouts below
36 B trailer   CRC32C(header || body) (4) | BLAKE3 chain value (32)
```

The chain uses derive-key context `pu-client-journal-v1` over `previous_chain || header || body || CRC32C`. The first previous value is 32 zero bytes. Let `P` be the number of prompt IDs and `L` the layer count.

| Record | Body in order (sizes in bytes) | Total including header and trailer |
| --- | --- | ---: |
| Genesis, record 0 only, no tag | Random session nonce (16), model hash (32), random attempt ID (8), seed (32), layer count (2), prompt IDs (`4P`) | `138 + 4P` B |
| Commit, tag `1` | Tag (1), token (4), new draw count (8), one anchor per layer (`32L`) | `61 + 32L` B |
| Rotation, tag `2` | Tag (1), new generation (4), new attempt ID (8), optional single banned peer (32) | 61 B or 93 B |

Genesis starts at generation 0, zero draws, zeroed anchors and no bans. The test run with `P = 3`, `L = 4` uses **150 B** for genesis and **189 B** per token: `150 + 12 × 189 = 2,418 B` without retries. One ban adds 93 B. A clean `resume` adds 61 B without changing any token or banning anyone.

**Write path.** Use an existing owner-only directory on durable storage and a new filename. The client walks directories by descriptor with `NOFOLLOW`, rejects `..`, creates exclusively, syncs the parent on creation and takes a nonblocking exclusive lock. It requires a regular file owned by the effective user, mode exactly `0600`, link count 1. It checks the path, device, inode, size, permissions and modification time, and rehashes the entire sealed extent before and after appending. `write_all` alone is not enough: `sync_all` and the post-write checks must succeed. A failed append leaves that writer unusable. Storage grows by deltas, but the integrity recheck reads the existing history on every append.

**Recovery path.** `CommitJournal::recover(path)` locks the file and reads from record 0. It checks lengths before allocating, then CRC, chain and allowed state changes. A commit must advance draws by one with exactly `L` anchors. A rotation must advance generation by one, change the attempt ID and never repeat a ban.

- A missing or incomplete genesis is corruption. After a valid prefix, **fewer than 12 trailing bytes** are treated as a torn header. With a full header, a short last record is repairable only if the header is valid, its length is possible for a delta, and any available tag fits that length.
- Recovery truncates a repairable tail to the last complete record. A complete bad record, impossible length or bad chain is `CorruptJournal`, not permission to erase history. Recovery syncs and rechecks the retained bytes, including any complete record left by a crashed writer.
- `Plan::resume` checks policy and plan again, then matches the model hash, anchor count, context length and every token's vocabulary range. It rotates without a ban before returning `Planned`. `recover` alone neither rotates nor dials.

### Errors the caller can handle

`ClientError` is a closed Rust enum. There are **no numeric client error codes or CLI exit codes**. A `reveal_token()` error is terminal for that coordinator. Use the journal, not the failed attempt's in-memory candidate, to decide what survived.

| `ClientError` variant | Meaning and next step |
| --- | --- |
| `InvalidStateTransition` | Illegal state edge or another call after abort. Do not reuse that coordinator. |
| `InvalidPlan` | Invalid manifest, placement, capacity, timeout, incompatible recovery, bad address/configuration or pin mismatch. Correct the plan. |
| `ConfidentialRouteUnavailable` | Tier 1 requested. Stop; do not retry as Tier 0. |
| `LocalModel` | Invalid prompt IDs, embedding or output scores. Check the local implementation. |
| `ContextLimit` | Full context, prompt too large for genesis, or exhausted generation counter. Do not wrap counters. |
| `JournalIo` | Unsafe path, lock conflict, changed file, failed write, sync or recheck. Stop writing and investigate storage. |
| `CorruptJournal` | Invalid record structure, integrity or sequence. Preserve the file; do not treat it as a fresh session. |
| `StandbysExhausted` | No eligible replacement or witness. A new plan needs suitable, unbanned peers. |
| `TorUnavailable` | Local Tor unavailable. Restore Tor; never dial the peer directly. |
| `MissingStreamIsolation` | Isolation refused or reused at dial time. Fix Tor isolation before retrying. |
| `UnresolvedDispute` | No safe attribution. No disputed output is returned. |
| `Runtime` | Local randomness, watchdog setup, identity or control failure. Check the local runtime. |

Internally `Fault::Local` stops the operation, `Fault::Peer` identifies a peer for exclusion and `Fault::Dispute` freezes evidence. In particular, dial-time `SocksProtocol`, `TlsHandshake`, `Closed` and `Frame` errors are attributed to the destination. A dead local proxy, failed isolation or `PinnedKeyMismatch` instead stops locally without spending a standby or recording a ban for that error.

## 4. Quick Start & Real Usage Examples

### See a real split run and a failed donor

Run from the repository root on a Unix host with a current Rust toolchain. No downloaded weights, Python worker, Tor network access or running proxy are needed for the default tests. Leave the `PU_NET_TEST_*` variables unset for this run.

```sh
cargo test -p pu-client --test session multi_process_transformer_over_tor -- --exact
cargo test -p pu-client --test session pre_commit_kill -- --exact
cargo test -p pu-client --test session restart_after_eviction_catches_up_an_unacknowledged_commit -- --exact
```

Each command selects one test. Expect `ok`, not generated text. The fixture runs a deterministic FP32 decoder with a 256-entry vocabulary, width 16, feed-forward width 48 and four layers split `0..1`, `1..3`, `3..4`. It computes RMS normalization, rotary positions, causal attention with cached keys and values, and SwiGLU. Six processes serve the three primary/verifier pairs; the usual seventh is the middle standby. The deliberate pre-commit kill exits the **test worker** with status **17**. The test passes only if the client recovers correctly.

### Start a session from Rust

The following helpers fit in a Rust caller with `pu-client` and `pu-net` as dependencies. Supply a `LocalModel`, pinned pools, a configured `TorDialer` and an unused file path in a private directory. See [the fixture's `test_plan`](../../crates/pu-client/tests/support/mod.rs) for a complete construction and [pu-net](pu-net.md) for configuring a real dialer. The seed and prompt below reproduce the fixture inputs, not a suggested production seed.

```rust
use pu_client::{FailoverCoordinator, LocalModel, Plan, Result, StagePool, Tier};
use pu_net::TorDialer;
use std::{path::Path, time::Duration};

pub fn first_token<M: LocalModel>(
    model: M, stages: Vec<StagePool>, dialer: TorDialer, path: &Path,
) -> Result<(FailoverCoordinator<M>, u32)> {
    let plan = Plan {
        model, stages, dialer,
        tier: Tier::NetworkAnonymous,
        rpc_timeout: Duration::from_secs(30),
    };
    let mut session = plan.start(path, "PU!", [29; 32])?;
    let id = session.reveal_token()?;
    assert_eq!(session.snapshot().generated_tokens(), &[id]);
    Ok((session, id))
}
```

Keep the returned session and call `session.reveal_token()?` for each further ID. Decode and deliver IDs locally. Persist how many **generated** IDs the consumer has acknowledged, scoped to this session; do not count prompt IDs. Stop at your application's output or context limit. Drop the coordinator to release the journal lock before recovering in the same process.

### Restart without skipping an undelivered token

Suppose four generated tokens were acknowledged and the fifth was committed just before the app died. `generated_tokens().len()` is 5. Deliver the suffix starting at index 4, **not** the entire prefix and **not** a fresh draw. This helper uses a caller-supplied delivery function that accepts the zero-based output index and token ID. It checks the cursor before rotating, validates the plan via `resume`, and catches up before requesting any new work.

```rust
use pu_client::{CommitJournal, FailoverCoordinator, LocalModel, Plan};
use std::{error::Error, io, path::Path};

pub fn restart<M: LocalModel>(
    plan: Plan<M>, path: &Path, acknowledged: usize,
    mut deliver: impl FnMut(usize, u32) -> io::Result<()>,
) -> std::result::Result<FailoverCoordinator<M>, Box<dyn Error>> {
    let journal = CommitJournal::recover(path)?;
    if acknowledged > journal.snapshot().generated_tokens().len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "cursor ahead of log").into());
    }
    let session = plan.resume(journal)?;
    for (index, &id) in session.snapshot().generated_tokens()
        .iter().enumerate().skip(acknowledged)
    {
        deliver(index, id)?;
    }
    Ok(session)
}
```

Make delivery idempotent by session and index, or atomically save the acknowledgement with the consumer's output. The journal prevents a conflicting new decision for an already committed position. It cannot tell whether an external display, database or network consumer received it.

### Optional live Tor run

The fast suite uses a **test-only** loopback SOCKS5/ControlPort relay with real `pu-net` framing and pinned TLS. If `tor` is on `PATH`, `real_control()` also starts C-Tor with `--DisableNetwork 1` and registers and removes an onion service. That offline check is **not** a live circuit test.

For live onion circuits, use a bootstrapped test Tor instance with isolated SOCKS authentication, a cookie-authenticated ControlPort and permission to publish ephemeral onions. Substitute the instance's cookie file and actual loopback endpoints. Pass the cookie **path**, not its contents.

```sh
PU_NET_TEST_COOKIE=/path/to/service/control_auth_cookie \
PU_NET_TEST_CONTROL=127.0.0.1:9051 \
PU_NET_TEST_SOCKS=127.0.0.1:9050 \
cargo test -p pu-client --test session multi_process_transformer_over_tor -- --exact
```

The presence of `PU_NET_TEST_COOKIE` enables the live branch; it requires both endpoint variables. It checks circuit readiness, waits for service publication, then exercises the control, middle kill, faulty auditor and first-witness refusal. The fixture uses 30 s RPC budgets live versus 900 ms in the usual relay run. Use the `session` test target: the similarly named red-team test is a child-process entry point.

## 5. Security & Failure Defenses

The relevant [invariants](../../INVARIANTS.md) and [negative security tests](../../SECURITY.md) cover different layers. The permanent [red-team suite](../../crates/pu-client/tests/redteam_issue_23.rs) uses both raw bytes and real multi-process sessions. Its clean baseline is 10 generated tokens from `"RT!"` with seed `[0x5a; 32]`. The ordinary [session suite](../../crates/pu-client/tests/session.rs) also tests crashes and disputes against its 12-token control.

| Threat and contract | What the regressions check |
| --- | --- |
| Wrong destination or lost anonymity (`INV-3`, `S1`) | Red-team address tests reject IP/DNS peers, malformed onions and non-loopback proxy endpoints. A redirect to a real donor under the wrong key yields `InvalidPlan`: earlier links are cancelled, the mismatched peer gets no request, the journal stays unchanged and a clean resume works. Session tests cover a dead proxy and refusal of isolation after one greeting. |
| Length bombs and malformed tensors (`INV-7`, `S2`) | Raw `PU01` tests exercise `FrameTooLarge`, `UnknownMsgType`, `BadVersion`, `BadMagic`, `QuotaExceeded` and `TrailingBytes`, every truncated prefix of a valid response and single-bit mutations. The quota is restored. A 1,024 B claim against 64 B of quota fails on the header alone. These are framer errors, not `ClientError` variants. |
| A plausible but wrong answer (`INV-5`, `S3`) | Exact-verifier tests distinguish `ExactBitDigestMismatch`, `PositionMismatch`, `KvAnchorMismatch`, `ExpertRoutingMismatch` and bad layout. Identical NaNs yield `NonFinite`. Process tests inject wrong dtype, width, remote logits, unexpected routing, bad position type, wrong message and disconnects into either role, plus a primary anchor flip. Recovery must ban the responsible identity and reproduce control IDs and anchors. |
| Bad placement or no replacement (`INV-5`, `S4`, `S5`) | Unit tests reject reused identities, wrong arithmetic classes, illegal cuts and a one-byte capacity deficit. Session tests exhaust standbys, retry a disconnected witness and refuse to guess on three-way disagreement. No speed field enters the standby draw. Initial selection and directory-level speed-bias tests belong to the planner. |
| Lost or stale work (`INV-5`, `S5`) | Red-team tests change reservation size or metadata, withhold the echo, and inject a poisoned **future** attempt/generation with a far-future deadline on the replacement stream. Only the correct answer advances state. Session tests inject old replies, kill the donor before and after commit, kill the client in flight and during replay, and check downstream cancellation and durable bans. |
| Corrupt or misleading history (`INV-5`, `S5`) | Hand-built `PUJ1` records exercise bad CRC/chain, skipped draws or generations, malformed anchors, repeated attempts/bans, impossible lengths and incomplete tails. Correctly framed but incompatible model hashes, layer counts and vocabulary IDs fail at `resume`. Unit tests cut commits and bans at every byte offset and force a successful write followed by failed sync. |
| Redirected files and concurrent writers (`INV-5`, `S5`, `S6`) | Red-team tests try `..`, nested and dangling symlinks, directories, a Unix socket, hard links, bad modes, a second lock holder and 8 threads × 64 recovery attempts. Unit/session tests swap the inode, substitute a parent and rewrite bytes while preserving length and modification time. The active writer must not authorize a reveal on changed storage. |
| Sensitive diagnostics or silent downgrade (`INV-3`, `INV-4`, `S6`, `S8`) | Red-team canaries stay out of `Display` and `Debug` errors. Child-process tests scan stdout/stderr for prompt, seed, key and address markers on success, cancellation and crash. `Snapshot` has no `Debug` or `Display`. Confidential requests and invalid spans are rejected before journal creation or stage traffic on `start`. |

**Limits of these defenses.** Distinct keys do not prove independent operators. Two colluding peers can agree on an incorrect fresh result. Anchors check consistency with earlier commits; they are not proofs of computation. The CRC and hash chain detect damage and splicing, not a privileged attacker rewriting a whole valid journal or rolling it back while offline. Protect the directory, backups, token IDs and seed as sensitive data. Best-effort cancellation is not proof that a remote machine erased its cache.

This unit does not test bootstrap loss (`S7`), filter poisoned training gradients (`INV-6`, `S9`; see [training](../TRAINING.md)), or enforce a donor's OS sandbox (`INV-7`, `S10`). Its scope is inference, not the whole network security suite.

## 6. File & Test Map

All 13 files added for Issue #23 are under [`crates/pu-client`](../../crates/pu-client/Cargo.toml).

| File | Responsibility |
| --- | --- |
| [Cargo.toml](../../crates/pu-client/Cargo.toml) | Rust 2021 library, workspace dependencies, journal primitives and test dependency. |
| [src/lib.rs](../../crates/pu-client/src/lib.rs) | Public API, errors, state transitions, start/resume, row replay, commit-before-reveal and cleanup. |
| [src/model.rs](../../crates/pu-client/src/model.rs) | `LocalModel`, manifest, boundaries, capacity checks, donor identity, standby draws and sampler. |
| [src/route.rs](../../crates/pu-client/src/route.rs) | Links, isolation, admission, deadlines, per-layer verification, cancellation and dial-fault attribution test. |
| [src/route/dispute.rs](../../crates/pu-client/src/route/dispute.rs) | Isolated witness replay, outlier decision and retry-scope unit test. |
| [src/journal.rs](../../crates/pu-client/src/journal.rs) | `PUJ1`, locked file binding, append, integrity checks, repair and `Snapshot`. |
| [src/tests.rs](../../crates/pu-client/src/tests.rs) | State matrix, freshness, witness eligibility, hybrid capacity, router fields and sampling tests. |
| [src/journal/tests.rs](../../crates/pu-client/src/journal/tests.rs) | File and lock races, rewrites, torn records, chain splicing and failed sync. |
| [tests/session.rs](../../crates/pu-client/tests/session.rs) | End-to-end control, optional live Tor, fault injection, crash/restart, disputes, privacy and refusal tests. |
| [tests/redteam_issue_23.rs](../../crates/pu-client/tests/redteam_issue_23.rs) | Permanent forged-record, filesystem, wire, verifier, pinning and multi-process regressions. |
| [tests/support/mod.rs](../../crates/pu-client/tests/support/mod.rs) | `Farm` process lifecycle, worker fault scripts, traces, test plans, offline C-Tor and live setup. |
| [tests/support/proxy.rs](../../crates/pu-client/tests/support/proxy.rs) | Test-only registered-target relay, unique SOCKS credential checks and isolation refusal. |
| [tests/support/transformer.rs](../../crates/pu-client/tests/support/transformer.rs) | Deterministic client boundary, FP32 blocks, per-layer KV history and rolling anchors. |

### Verification commands

```sh
# All 63 pu-client tests, including the permanent regressions
cargo test -p pu-client

# Or select a suite: 19 unit, 27 session, 17 red-team entries
cargo test -p pu-client --lib
cargo test -p pu-client --test session
cargo test -p pu-client --test redteam_issue_23

# Whole Rust workspace, client lint, repository tests and Markdown checks
cargo test
cargo clippy -p pu-client --all-targets -- -D warnings
python3 check.py
git diff --check
```

# pu-diloco: training together without trusting every update

[Run the demo](#4-quick-start-and-real-usage-examples) · [Diagnose a rejection](#errors-and-rejection-reasons) · [Find the code and tests](#6-file-and-test-map)

## 1. Plain-English overview

Imagine five editors starting with the same draft. Each works on a different set of examples, then submits a list of changes. One editor might make every change 100 times too large. Another might copy a colleague's work. And if the editor in charge crashes halfway through saving, applying the changes twice could ruin the next draft.

`pu_diloco` applies that idea to a small language model. Each **worker** trains its own copy and commits to its changes before seeing anyone else's. The **aggregator** checks the proposals, repeats a sample of the work, combines the surviving changes and tests the result on text set aside for evaluation. Only then does it record a new **checkpoint**: the model, the state needed for the next update and a verifiable link to the previous version.

The communication saving comes from **DiLoCo**: do several local training steps before exchanging one update. Permanent Underclass needs this because asking every donor to synchronize after every step would make training wait on slow network links. The default demo does eight local steps per worker per exchange. It measures success by **loss**: the lower this number, the better the model predicted the next byte of held-out text.

## 2. Where it fits in the system

This is the [M0 training prototype](../../ROADMAP.md). It runs real PyTorch training **in one Python process**, calling logical workers sequentially. Each worker holds the complete small model. The arrows below are local calls or file operations, not network connections.

```text
                  run_diloco_training / CLI
                   | pins one RoundSpec
                   v
 PublicCorpus --> disjoint slices + seeds     CheckpointStore
                   |                           | verified parent
                   +---------------+-----------+
                                   v
                         DiLoCoWorker x N
                         H local AdamW steps
                                   |
                    1. commitments | 2. compressed updates
                                   v
                     ByzantineResilientAggregator
                       filter -> replay -> trim
                                   |
                          candidate model
                                   v
 held-out bytes ------> compare parent and child
                           |                |
                         fail              pass
                           |                v
                      no new round    checkpoint + edge
                                      + ledger commit
                                            |
                                      next parent
```

In the [node architecture](../../ARCHITECTURE.md), Rust owns transport, peer authentication and process supervision. This package exercises the training logic locally. Its `PUCG` bytes are an update payload, not a [network RPC](../PROTOCOL.md). The [training protocol](../TRAINING.md) describes signed submissions, independent donors and pipeline groups. This runner does not sign messages, contact peers, launch sandboxed subprocesses or distribute checkpoints.

## 3. How it works: building blocks and design

### Pin the starting point and the rules

`run_diloco_training` creates a seeded `TinyCausalLM`, measures its loss and calls `CheckpointStore.save_genesis`. **Genesis** is the starting checkpoint, round 0. Its address is a digest: a fingerprint computed from its contents. Its parent and lineage fields use `GENESIS_DIGEST` (64 zeroes) to mean “no predecessor.” It has no previous momentum or round spec.

For every subsequent round the runner builds a frozen `RoundSpec`:

| Fields | Meaning and constraints |
| --- | --- |
| `run_id`, `worker_roster` | Run and worker IDs are nonempty strings of at most 256 UTF-8 bytes. The roster is copied, sorted and checked for duplicates. A draft can omit it; opening and assigning work require it. The schema allows 1,024 entries; the runner caps participants at 64. |
| `round_id`, `deadline_epoch_ms` | Positive unsigned 64-bit round number, strictly greater than the parent's; absolute unsigned 64-bit Unix time in milliseconds. The runner starts at 1 and adds one per round. |
| `parent_checkpoint_digest`, `dataset_manifest_digest`, `eval_shard_digest` | The exact starting checkpoint, training manifest and held-out bytes. Each BLAKE3-256 digest is 32 bytes, written as 64 lowercase hex characters. |
| `shard_assignment_seed` | Exactly 32 bytes. The runner hashes the UTF-8 string `f"{run_id}:seed:{round_id}"` with BLAKE3. |
| `inner_steps_H`, `inner_optimizer_config`, `outer_optimizer_config` | Positive unsigned 64-bit step count plus closed sets of scalar settings. Local limits still apply. |
| `model_config` | Optional complete `ModelConfig` mapping. The runner supplies it; it must agree with the parent and coordinator. |

`to_canonical_bytes()` emits at most 131,072 bytes of compact, sorted-key UTF-8 JSON with ASCII escapes, hex seed and no NaN or infinity. `RoundSpec.from_canonical_bytes()` requires an exact re-encoding match. Duplicate keys, extra fields and even alternative whitespace fail. Changing the caller's original seed, list or dictionaries cannot change the pinned round.

### Give every worker different practice text

`PublicCorpus()` needs no download. The built-in text yields **18 full 512-byte training chunks** (9,216 bytes) and a separate **2,231-byte** evaluation shard. Only complete chunks are assigned. Custom `train_text` and `eval_text` must be strings; `chunk_size` must be at least 128 bytes, with at least five full training chunks and 256 evaluation bytes.

1. Each `DatasetChunk` has an ID, bytes and a BLAKE3 digest. `DatasetManifest` v1 binds the chunk count, size, total bytes, hash of the little-endian `(u64 ID, u64 length)` pairs and a binary Merkle root. The tree tags leaves, paired parents and unpaired nodes with `00`, `01` and `02` respectively. Its root alone is not the manifest digest.
2. `assign_disjoint_chunk_ids` sorts chunks by a BLAKE3 hash of the assignment domain, manifest digest, seed, round and chunk ID. It deals them round-robin to sorted worker IDs. In the default first round, `worker-0` gets IDs `(12, 0, 11, 16)`; the five workers get 4, 4, 4, 3 and 3 chunks. Chunks can move between workers in later rounds.
3. `derive_worker_assignment` returns a `WorkerAssignment` with worker and round IDs, chunk IDs, concatenated bytes, slice digest and a 63-bit sampling seed derived separately using the worker ID. `verify_worker_assignment` rejects a supplied slice or seed that differs from this assignment.

**Why check chunk boundaries?** The end of one passage joined to the start of another could recreate a test example. The corpus checks for shared 64-byte windows at any offset and across possible shuffled joins. For shorter examples the round also checks complete `seq_len + 1` byte evaluation windows. The extra byte is the final prediction target.

### Train locally and report the difference

`ModelConfig()` uses 256 tokens (one per possible byte), width 64, two blocks, four attention heads, feed-forward width 176 and maximum sequence length 128. `TinyCausalLM` embeds bytes, applies causal attention with rotary positions (`rope_theta=10000`), RMS normalization (`rms_norm_eps=1e-6`) and SwiGLU feed-forward layers, then projects through a separate output head. A causal mask prevents looking ahead. Training minimizes next-byte cross-entropy.

`create_model` uses a private seeded CPU generator. The runner's `model_seed` defaults to 42; standalone `create_model` defaults to 0. `parameter_state_dict()` returns a `ModelStateDict` carrying the configuration and sorted, detached FP32 CPU copies. The default model has **17 tensors, 133,440 parameters and 533,760 raw FP32 bytes**.

`DiLoCoWorker.compute_round_update(spec)` verifies local limits, assignment and committed ancestry before training. `run_local_inner_steps` starts fresh AdamW state, samples windows with the worker's seeded generator and trains on inputs shifted one byte behind the targets. Defaults from `default_inner_optimizer_config()` are `lr=0.003`, `weight_decay=0.01`, `clip_norm=1.0`, `batch_size=8`, `seq_len=64`. A zero clip norm disables local gradient clipping. At `H=8` that is `8 × 64 × 8 = 4,096` prediction targets per worker, sampled with possible repeats.

The worker computes `delta = parent_weights − local_weights` for each parameter. This **pseudo-gradient** summarizes all H steps. The sign matters: the outer optimizer subtracts it. `WorkerPreparedRound` holds the raw delta, mean local loss, worker seed, `Commitment` and `CompressedDelta`. Only the commitment and compressed update go to the aggregator.

### Encode an update: PUCG v1

`compress_delta` writes tensors in sorted name order. All multibyte numbers are little-endian. The **16-byte** header uses Python `struct` format `<4sHBBII`:

| Offset | Bytes | Field |
| ---: | ---: | --- |
| 0 | 4 | ASCII `PUCG` |
| 4 | 2 | Version `1` |
| 6 | 1 | Codec `1` = `fp16`, `2` = `int8` |
| 7 | 1 | Block size `0` for FP16, `32` for INT8 |
| 8 | 4 | Tensor count, 1–4,096 |
| 12 | 4 | Payload length, exactly the remaining bytes |

Each tensor follows immediately: `u16 name_length`, 1–256 UTF-8 name bytes, `u8 rank` (0–8), `rank` positive `u32` dimensions, then the encoded values. Names must be unique. A scalar has rank 0 and one element. A tensor can contain at most 67,108,864 elements; a whole frame at most 268,435,456 bytes.

| Codec | Encoding of N elements in one tensor | Default model, one complete frame |
| --- | --- | ---: |
| `fp16` | `2N` bytes of IEEE binary16. Normal encoding rejects non-finite values and conversion overflow. | 267,466 bytes |
| `int8` | `ceil(N/32)` FP32 scales **first**, then `N` signed bytes. Each block uses `scale = max(abs(values))/127`; round and clamp to `[-127,127]`. Zero-scale blocks encode zeroes. No tail padding is transmitted. | 150,706 bytes |

For a rank-one tensor named `t` with 33 values, INT8 needs `16 + (2 + 1 + 1 + 4) + 2×4 + 33 = 65` bytes. Decoding multiplies each integer by its block scale and produces 132 FP32 bytes. Both codecs are lossy.

`compute_expected_wire_bytes(shapes, codec)` predicts the size. `preflight_delta` walks the full frame without allocating tensors and returns `PreflightInfo` (codec, count, wire length, elements, decoded bytes and shapes). `CompressedDelta.from_wire_bytes` takes an immutable snapshot and computes its digest. `decompress_delta` preflights before decoding. For untrusted inputs, supply `expected_codec`, `expected_shapes`, `max_wire_bytes` and `max_decoded_bytes`, as the aggregator does. **A valid layout does not prove the values are honest.**

### Commit first, reveal second

A `ByzantineResilientAggregator` owns at most one active round. A Byzantine worker is one that may send deliberately misleading data, not just fail to respond.

| Call | State and effect |
| --- | --- |
| `open_round(spec)` | Idle → commit. Check the ledger, deadline, roster, quorum, budgets, model and committed parent. Derive the expected frame schema. |
| `submit_commitment(round_id, commitment)` | Commit only. Verify and retain one commitment per eligible worker. No delta yet. |
| `close_commit_window(round_id)` | Commit → reveal. Freeze the transcript and draw a fresh secret 32-byte audit nonce. No later commitments. |
| `submit_reveal(round_id, worker_id, compressed_delta)` | Reveal only. Check bounds, snapshot the frame, recompute its digest and verify the prior commitment. A malformed or mismatched opening is terminal for that worker in this round. |
| `finalize_round(eval_bytes, corpus=corpus)` | Verify evaluation bytes, take exclusive ownership, then filter, audit, aggregate, evaluate and publish. The owning finalizer releases the active round on success or failure. |
| `abort_round(round_id)` | Drop an uncommitted commit/reveal round and its buffers. Cannot interrupt a finalizer. |

The coordinator clock must be **before** the deadline to open and **no later than** the deadline for subsequent checks, including just before ledger commit. The worker's `timestamp_ms` is validated as a `u64` but does not control admission.

`Commitment.create` binds the worker to one answer before others reveal. Here `B` means BLAKE3-256, `||` concatenates bytes and digest inputs are raw 32-byte values:

```text
commit_digest = B("pu-diloco-commit-v1" || u64_le(round_id) || UTF8(worker_id)
                  || B(complete PUCG frame) || f64_le(local_loss))
```

This is a hash commitment, **not** a signature or proof of training. It does not include the timestamp or full spec. The coordinator enforces the active round and roster separately. The reported loss is bound to the opening, not used as the validation score.

### Decide which proposals count

Think of each update as an arrow: its length measures how big a change the worker proposes, and its direction tells us whether it agrees with other workers. Each number in the update is one coordinate. The coordinator keeps individual vectors (**all-gather**) because a running sum loses the information needed to discard extremes. It stacks at most 1,048,576 FP32 elements per coordinate tile, rather than sorting a second full worker-by-model matrix. Defaults below come from `default_outer_optimizer_config()`.

1. **Check the numbers.** Mark committed workers who never opened as `unrevealed`. Decode valid openings, flatten in sorted parameter order and exclude non-finite values and non-finite or nearly zero L2 lengths (`≤ 1e-12`). Require a quorum: at least `min_quorum=3` valid workers.
2. **Check size and direction.** Compute the median length `M` and the median of each coordinate. PyTorch uses the lower middle value for even counts. Reject lengths outside `[0.10 M, 1.60 M]` (`norm_low_mult`, `norm_high_mult`). With at least three candidates, reject cosine similarity below `min_cosine=0.05` to the coordinate median. A degenerate reference cannot authorize an update. Cap surviving lengths at `norm_clip_mult × M`, default `1.50 M`.
3. **Replay a sample before publishing.** `select_audit_order` ranks workers using BLAKE3, the nonce, full spec digest and sorted commitment transcript. Replay the first `min(audit_sample_count, survivors)` eligible workers; the default is 1 and zero is invalid. `audit_worker_update` repeats the assigned steps from verified parent weights, compresses and decodes the result with the pinned codec, then compares it to the opening. Both maximum absolute error and relative L2 error must be `≤ audit_tol` (0.01); cosine must be `≥ audit_min_cosine` (0.99). `AuditResult` reports `passed`, all three metrics and `reason`.
4. **Recheck after eviction.** Persist failed audits by `run_id`, even if quorum is lost. Refilter the remaining original, unclipped vectors and replace missing audit coverage. Never readmit a filtered worker because the median moved. A concurrent eviction detected at publication also triggers recomputation.
5. **Trim each coordinate independently.** For `m` survivors, sort the clipped values and remove `k = floor(trim_beta × m)` from **each** end. Average the remaining `m − 2k`. Require quorum and `m > 2k`. At `trim_beta=0.2`, five survivors leave the middle three values; four survivors trim none. Reject a non-finite or nearly zero aggregate.
6. **Take one outer step.** For aggregate `g`, update momentum `v = μ × previous_v + g`, then `child = parent − outer_lr × (g + μ × v)`. With `nesterov_momentum=0.9`, `outer_lr=0.7` and no previous momentum, the first step subtracts `1.33 × g`. Persist `v`, not the workers' AdamW state.
7. **Test the child.** `evaluate_validation_gate` measures both models on the same pinned shard and batch geometry. `iter_eval_batches` streams complete windows; `evaluate_loss` weights each batch by its target count. Reject either non-finite loss or `child_loss > parent_loss + max_val_regression` (default 0.05). Passing allows a small regression; it does not promise improvement every round.

`RoundResult` records the round, parent and child digests, lineage hash, both losses, accepted, rejected and audited workers, `median_norm`, `aggregated_norm`, `compressed_bytes_received` and `audit_nonce`. The byte counter includes openings processed before numerical filtering, not just accepted workers. To reproduce the draw, retain the commitments and call `select_audit_order(spec, commitments, nonce=result.audit_nonce)`; the helper's zero nonce is only a reference default.

### Make the result durable exactly once

Three hashes answer different questions:

- **What training was requested?** `hyperparams_hash()` hashes the canonical spec without parent, dataset, round number or deadline. `lineage_hash()` is `B("pu-lineage-v1" || parent_digest || dataset_manifest_digest || u64_le(round_id) || hyperparams_hash)`.
- **What exact agreement was made?** `spec_digest()` hashes the entire canonical spec, **including the deadline**.
- **What was actually saved?** The checkpoint address binds the serialized tensors, model, losses, ancestry, evaluation context and spec. Changing just the deadline preserves the lineage hash but changes the committed child's address.

```text
child_digest = B("pu-checkpoint-v1" || B(weights_bytes) || B(outer_state_bytes)
                 || B(canonical model config) || u64_le(round_id) || f64_le(val_loss)
                 || parent_digest || lineage_hash || B(canonical evaluation context)
                 || spec_binding)
```

The evaluation context contains `parent_val_loss`, `eval_shard_digest`, `eval_seq_len` and `eval_batch_size`. `spec_binding` is empty for genesis, byte `00` for a standalone non-genesis snapshot, or byte `01` followed by the 32-byte spec digest for a round-bound child.

```text
<store-dir>/
  checkpoints/<digest>/manifest.json        CheckpointManifest v1
                       weights.safetensors  or weights.bin
                       outer_state.safetensors  or outer_state.bin; absent at genesis
                       round_spec.json      canonical spec for a committed child
  edges/<parent-digest>_r<round-id>.json     LineageEdge v1
  applied_rounds.json                        authoritative committed pairs
  evicted_workers.json                       run-scoped replay failures, when present
  .commit.lock                               publication lock
  .pending_commit.json                       interrupted/in-progress publication
```

Tensor files contain finite FP32 values. With `safetensors`, an 8-byte little-endian JSON header length precedes the header and data. The reader checks `F32`, names, shapes and contiguous, non-overlapping spans. Without it, `pu-tensors-v1` uses a 10-byte `<4sHI` header (`PUTS`, version 1, tensor count), then sorted name/rank/dimension records like PUCG with raw little-endian FP32 values. No pickle. A store written with `safetensors` needs that package to read it.

**The ledger is the commit point.** Under the store lock, the aggregator rechecks ancestry, evictions and duplicate keys. It stages and syncs the child, writes a v2 pending journal with the staging device and inode, publishes the directory and edge, then reloads and verifies them. It rechecks the ledger and deadline before atomically replacing `applied_rounds.json`. Only one writer can win for `(parent_checkpoint_digest, round_id)`. Changing `run_id` does not change this key.

After an interruption, opening an aggregator reconciles the journal under lock. It verifies and keeps a ledger-backed child, or rolls back matching uncommitted artifacts. Conflicting identities or metadata stop recovery rather than authorizing deletion. **Do not delete the journal or retry blindly after an I/O error**: the ledger rename may already have succeeded.

`load_checkpoint(digest)` verifies one `CheckpointRecord` (manifest, weights, outer state and optional spec). A directory alone does not prove commitment. Use `verify_committed_parent(digest)` to walk back to genesis, or `verify_lineage_chain(digests, specs)` to check a claimed chain. Each committed edge needs its ledger entry, spec, momentum and matching evaluation context. When the parent's evaluation context is unchanged, its recorded loss and the new baseline must agree within `1e-5`.

## 4. Quick start and real usage examples

### Run four rounds on CPU

From the repository root, use a Linux Python environment with PyTorch. These commands were exercised with Python 3.12 and CPU PyTorch. Native `blake3` speeds up hashing; the pure-Python fallback self-tests against the empty and `abc` vectors. Install `safetensors` for the default checkpoint format used below.

```sh
python3 -m pip install torch blake3 safetensors pytest
export PYTHONPATH=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
store=$(mktemp -d)
python3 -m pu_diloco.runner --store-dir "$store" --rounds 4 --workers 5 --inner-steps 8 --compression fp16
printf 'Checkpoint store: %s\n' "$store"
```

The CLI prints `run_id`, `genesis_val_loss`, `final_val_loss` and `tip` (the last checkpoint digest). In a CPU run, FP16 loss fell from **5.5567 to 2.6163**. For comparison, this INT8 run reached **2.6055**:

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pu_diloco.runner \
  --store-dir "$(mktemp -d)" --compression int8
```

Those are example measurements, not fixed targets. `--store-dir` is required. The first command spells out all other defaults. `--rounds` and `--inner-steps` must be positive. `--workers` accepts 1–64 at argument parsing, but the default quorum needs at least 3 and the built-in corpus supports at most 18 disjoint assignments. `--compression` accepts only `fp16` or `int8`.

- Exit **0**: successful run or `-h`/`--help`.
- Exit **2**: `argparse` usage error, including an invalid codec or worker count outside 1–64.
- Exit **1**: Python's normal exit for an uncaught exception, such as `DuplicateRoundError`. The runner has no custom numeric error-code table.

Use a **fresh store** for each independent experiment. The CLI starts from genesis; it is not a resume command. Running the same start twice against the same ledger attempts to apply round 1 again.

### Inject a bad update and verify the result

This local test hook changes a real worker's update **and recomputes its commitment**. The frame therefore passes commit-reveal. The norm filter must catch it. The example also checks that a retry cannot create another child.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 - <<'PY'
from tempfile import TemporaryDirectory
from pu_diloco import (
    CheckpointStore, Commitment, DuplicateRoundError, compress_delta,
    default_outer_optimizer_config, run_diloco_training,
)

def scale_update(spec, worker_id, prepared):
    packet = compress_delta({k: 100 * v for k, v in prepared.raw_delta.items()},
                            codec=spec.outer_optimizer_config['compression'])
    return Commitment.create(round_id=spec.round_id, worker_id=worker_id,
                             compressed_delta_digest=packet.digest,
                             local_loss=prepared.local_loss), packet

with TemporaryDirectory() as path:
    options = dict(store_dir=path, num_rounds=1,
                   worker_ids=('a', 'b', 'c', 'd', 'e', 'bad'),
                   outer_optimizer_config=default_outer_optimizer_config(
                       compression='int8', audit_sample_count=5),
                   byzantine_injectors={'bad': scale_update})
    report = run_diloco_training(**options)
    result = report.round_results[0]
    print(result.accepted_workers, result.rejected_workers)
    assert result.rejected_workers['bad'].startswith('norm_above_threshold')
    store = CheckpointStore(path)
    assert store.verify_lineage_chain(report.checkpoint_chain, report.round_specs)
    tip = store.verify_committed_parent(result.child_checkpoint_digest)
    assert tip.round_spec == report.round_specs[0]
    try:
        run_diloco_training(**options)
    except DuplicateRoundError:
        assert store.read_committed_ledger() == {(report.genesis_digest, 1): tip.digest}
    else:
        raise AssertionError('duplicate round accepted')
PY
```

The five honest IDs survive. Six INT8 openings count toward `compressed_bytes_received` (`6 × 150,706 = 904,236` bytes). `byzantine_injectors` accepts trusted local test callbacks, not code from a peer.

`TrainingRunReport` includes `run_id` (default `pu-diloco-demo`), `genesis_digest`, `genesis_val_loss`, `checkpoint_chain`, `round_specs` and `round_results`. Four rounds produce five addresses. The runner verifies the whole chain before returning. If you pass `outer_optimizer_config`, its `compression` setting takes precedence over the runner's `compression` argument.

**Reproducing addresses:** by default each deadline is the current time plus `round_timeout_ms=300000`. For a second honest run in a different store, pass `round_deadlines_epoch_ms=tuple(s.deadline_epoch_ms for s in report.round_specs)` while those deadlines remain valid. Keep the seeds, roster, data, settings, arithmetic and tensor serialization identical. Fresh audit draws can differ even when the checkpoint chain matches.

## 5. Security and failure defenses

### Where resource checks happen

`ExecutionLimits` are local policy, not promises made by the sender. Workers and coordinators combine applicable store, corpus and caller limits by taking the smallest value for each field. The defaults are:

| Resource | Default maximum |
| --- | --- |
| Batch, sequence, tokens per step | 256, 2,048, 32,768; the model's sequence limit also applies |
| Inner steps and targets per worker round | 1,024 steps; 4,194,304 targets |
| Model geometry | 256 layers, 256 heads, width 65,536 for model or feed-forward layers, vocabulary 524,288 |
| Raw shard, attention, estimated peak activations | 64 MiB, 128 MiB, 256 MiB respectively |
| Parameters and decoded all-gather | 256 MiB each, independently |
| Local work | 300 seconds, checked during corpus work, training and evaluation; separate from the round deadline |
| `CheckpointStore` files | 1 MiB per metadata file, 256 MiB per tensor file by default; model-derived bounds can be tighter |

`estimate_model_parameter_bytes` and `validate_model_limits` check geometry before expanding shapes. `estimate_peak_activation_bytes` accounts for attention, hidden layers, feed-forward work, logits and training's saved activations and backward buffers. Evaluation streams one batch at a time. These are admission checks, **not** process-wide memory or time enforcement.

**Compressed bytes and decoded memory are different budgets.** The round's total limit for retained frames is the smallest of 256 MiB, the expected frame size times the effective participant cap, and any tighter coordinator or spec `max_round_bytes`. The optional spec `max_participants` cannot raise the coordinator cap. The decoded memory check covers the whole roster: five default workers need `5 × 533,760 = 2,668,800` bytes regardless of codec.

`preflight_training_shard` also supports planning other layouts without executing them. `WeightRows` describes stored, resident and trainable rows. FP32 costs 4 bytes per value; FP16/BF16 cost 2. MXFP4 and MXFP8 cost 17 and 33 bytes per 32-value block **rounded up per row**, including a scale. A width-33 MXFP4 row therefore costs 34 bytes. `ShardBudget.active_bytes` adds resident rows, BF16/FP32 boundary buffers, router entries (8 bytes per selected expert per token) and KV/recurrent state. All trainable rows, even paged-out ones, count toward FP32 updates and gather. This planner does not turn the dense demo into a mixture-of-experts or pipeline trainer.

### Errors and rejection reasons

Catch `DiLoCoError` for package-level protocol failures. Inspect `RoundResult.rejected_workers` for worker-specific reasons when a round still succeeds. The runner continues past malformed or mismatched reveals; it does not silently swallow arbitrary worker exceptions.

| Signal | Interpretation and action |
| --- | --- |
| `ValidationError`, `RoundExpiredError` | Wrong phase, round key, pinned data or settings; or the coordinator deadline passed. Correct the inputs or start a valid uncommitted round. |
| `ResourceLimitError` | A local budget was exceeded. Reduce work or roster size. A smaller wire codec cannot fix an oversized decoded gather. |
| `UncommittedWorkerError`, `DuplicateSubmissionError` | No prior commitment, repeated submission or retry after terminal rejection. Do not count it. |
| `MalformedDeltaError`, `CommitmentMismatchError` | Invalid layout/budget or opening differs from the commitment. Reasons include `shape_mismatch`, `round_byte_budget_exceeded` and `commitment_mismatch`. |
| `InsufficientQuorumError` | Too few valid updates, invalid trim count or degenerate aggregate. No new committed child. Look for `non_finite_values`, `degenerate_zero_update`, `norm_above_threshold` or `cosine_below_threshold`. |
| `AuditConfigurationError` | The verifier cannot establish the parent configuration or arithmetic profile. This is not evidence of worker cheating. Replay disables autocast and requires highest FP32 matmul precision and controlled single-thread CPU reductions. |
| `AuditResult.passed == False` | The coordinator records `replay_audit_failed:<reason>` and excludes the worker from this run across restarts. `ReplayAuditError` is defined, but the comparison returns an `AuditResult`. Check `evicted_workers_for_run` and build the next roster with `active_roster_for_run`. |
| `ValidationGateError` | Inspect `parent_val_loss`, `child_val_loss` and `max_val_regression`. The candidate was not published. |
| `DuplicateRoundError`, `CheckpointIntegrityError` | A committed pair already exists, or evidence on disk is inconsistent. For duplicates, read the ledger and verify the recorded child. For integrity failures, preserve the store for inspection. |

### What the tests establish, and what they do not

The scope follows the [architectural invariants](../../INVARIANTS.md) and [negative security tests](../../SECURITY.md).

- **`INV-1`, `INV-6`, `S9` — real training and poisoned proposals.** The convergence test uses five workers, four rounds and eight AdamW steps per round with both codecs. It requires all five honest updates to survive, loss to fall every round and final loss to drop by more than 1.0. A separate 100× attack must finish within 0.15 of the honest baseline. Negated, zero, random, NaN and infinite updates exercise different defenses. Even honest updates with `outer_lr=50.0` can fail the validation gate. Sampling is not proof that every worker trained honestly.
- **`INV-2`, `INV-6`, `S2`, `S9` — corrupted data, retries and crashes.** Hashes bind the training data, spec and checkpoint bytes. Tests flip bits, rewrite deadlines, race coordinators and interrupt rollback in separate processes. A visible ledger commit survives recovery. A failed audit can remain recorded even when the round fails. This protects a local lineage, not consensus across independent stores.
- **`INV-7`, `S2`, `S10` — memory and filesystem attacks.** The decoder rejects truncated, oversized and conflicting frames before tensor allocation. It checks actual buffer layout and snapshots mutable inputs. Store operations use bounded reads, descriptor-relative access, no-follow checks and directory identity checks to prevent symlink substitution and unsafe cleanup. Unsupported codecs and pickle are not execution paths. No OS sandbox is installed here.
- **`INV-3`, `INV-4`, `S1`, `S6` — network and data boundaries.** A full round runs with Python socket and DNS calls trapped. A training-text canary stays out of captured output, logs, reports and JSON metadata on the tested paths. Use public text only, never inference prompts. This is not a Tor anonymity test or Tier 1 confidential execution.
- **Outside this unit:** inference verification and killed-worker replacement (`INV-5`, `S3`, `S5`), peer selection and discovery (`S4`, `S7`), and Tier 1 route admission (`S8`). A missing opening can be excluded if quorum remains; that is not process failover.

## 6. File and test map

All 16 files are under `python/pu_diloco/`. The four permanent red-team suites run alongside the unit and integration tests.

| File | Responsibility or regression coverage |
| --- | --- |
| [`__init__.py`](../../python/pu_diloco/__init__.py) | Public imports and lazy loading of PyTorch-backed components. |
| [runner.py](../../python/pu_diloco/runner.py) | CLI, genesis, multi-round orchestration, local injection hook and report. |
| [spec.py](../../python/pu_diloco/spec.py) | Pinned settings, commitments, results, exceptions, limits and shard budgets. |
| [hash_utils.py](../../python/pu_diloco/hash_utils.py) | Native and pure BLAKE3, canonical JSON, commitment and lineage formulas. |
| [corpus.py](../../python/pu_diloco/corpus.py) | Built-in text, Merkle manifest, overlap checks and assignments. |
| [model.py](../../python/pu_diloco/model.py) | Transformer, shape contract, arithmetic controls and streamed evaluation. |
| [worker.py](../../python/pu_diloco/worker.py) | Verified worker inputs, deterministic batches, AdamW and prepared update. |
| [compression.py](../../python/pu_diloco/compression.py) | PUCG sizing, encoding, bounded preflight and FP32 decoding. |
| [aggregator.py](../../python/pu_diloco/aggregator.py) | Phase guards, filtering, audits, eviction, Nesterov step, gate and publication recovery. |
| [checkpoint.py](../../python/pu_diloco/checkpoint.py) | Tensor formats, safe store operations, manifests, edges and ancestry verification. |
| [`tests/__init__.py`](../../python/pu_diloco/tests/__init__.py) | Test package marker. |
| [tests/test_diloco.py](../../python/pu_diloco/tests/test_diloco.py) | Convergence, attack baselines, duplicate prevention, arithmetic, budgets, concurrent writers and crash recovery. |
| [tests/test_redteam_issue_20.py](../../python/pu_diloco/tests/test_redteam_issue_20.py) | Frame fuzzing, shuffled joins, path attacks, combined poisons, 7% forgery, competing finalizers, network traps and strict round IDs. |
| [tests/test_redteam_issue_20_cycle2.py](../../python/pu_diloco/tests/test_redteam_issue_20_cycle2.py) | Zero extents, truncations, cumulative decode limits, aliases, worker/round swaps, evaluation tampering and replaced directories. |
| [tests/test_redteam_issue_20_cycle3.py](../../python/pu_diloco/tests/test_redteam_issue_20_cycle3.py) | Coordinated spec/manifest/edge deadline edits, malformed fields, INT8 infinities, file symlinks and BLAKE3 parity. |
| [tests/test_redteam_issue_20_cycle4.py](../../python/pu_diloco/tests/test_redteam_issue_20_cycle4.py) | Packed-row rounding and overflow, immutable roster, commitment fields, codec tails, journal ownership, ledger conflicts, eviction and quorum loss. |

Run from the repository root. `check.py` checks repository tests and Markdown links; it does **not** replace the PyTorch suite.

```sh
PYTHONPATH=python OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -m pytest python/pu_diloco/tests -q
python3 check.py
git diff --check
```

# Distributed Training Protocol

Permanent Underclass uses the same consumer donor pool, Tor v3 transport, BLAKE3 shard store, and isolated worker sandbox for both **collective pretraining** and **fine-tuning / post-training** (`INV-1`, `INV-6`).

Standard datacenter synchronous SGD (All-Reduce every micro-step) collapses over consumer broadband and Tor latencies (`100–350 ms` RTT, `10–100 Mbit/s` uplinks). This protocol is built around **low-communication outer-step training (DiLoCo / Local-SGD)** combined with **pipeline parallelism** when a model exceeds single-donor memory.

## 1. Execution topologies

| Model size vs. donor hardware | Topology | Communication frequency |
| --- | --- | --- |
| **Fits on 1 donor** (e.g., 1B–30B pretraining/ablation or LoRA/QLoRA fine-tuning) | **Data-Parallel DiLoCo:** Each donor independently runs `H` inner AdamW steps (`H = 50–500`) on a disjoint public dataset shard, then syncs one outer pseudo-gradient. | Once per `H` inner steps (100×–500× lower WAN traffic than step-wise All-Reduce). |
| **Exceeds 1 donor** (e.g., 70B–1T MoE frontier pretraining) | **Pipeline-Parallel DiLoCo Groups:** Small groups of donors form a pipeline (1F1B microbatching + activation checkpointing) to run `H` inner steps together, then synchronize outer pseudo-gradients across groups. | Activations within pipeline group; compressed pseudo-gradients across groups every `H` steps. |

## 2. Deterministic round pinning & checkpoint lineage (`INV-6`)

Every training round is cryptographically pinned before workers begin:

```text
RoundSpec = {
  run_id,
  round_id,                      // monotonically increasing integer
  parent_checkpoint_digest,      // BLAKE3 Merkle root of parent weights + outer optimizer state
  dataset_manifest_digest,       // BLAKE3 Merkle root of public training shards
  shard_assignment_seed,         // derives disjoint shard slices per contributor
  inner_steps_H,                 // fixed number of local optimization steps
  inner_optimizer_config,        // lr schedule, weight decay, clip norm, batch size, precision
  outer_optimizer_config,        // Nesterov momentum / outer lr / Byzantine aggregation rule
  eval_shard_digest,             // public held-out validation shard for gating
  deadline_epoch_ms
}
```

- **Atomic lineage:** A round produces exactly one content-addressed `child_checkpoint_digest` from `(parent_checkpoint_digest, round_id)`.
- **Idempotency (`S9`):** Applying the same `(parent_checkpoint_digest, round_id)` twice is rejected. Workers reconnecting after a drop fetch the latest committed checkpoint digest and join the next open round.
- **Data provenance:** Public pretraining/fine-tuning runs pin immutable public dataset manifests. Inference user prompts are **never** routed into training datasets (`INV-4`).

## 3. Pseudo-gradient compression & submission

After completing `H` inner steps from `theta_parent` to `theta_local`, each worker (or pipeline group):

1. Computes the outer pseudo-gradient: `delta = theta_parent - theta_local`.
2. Compresses `delta` using a deterministic wire format (`FP16`/`INT8` blockwise quantization, or Top-K / DeMo decoupled momentum sparsification for narrow uplinks) pinned in `RoundSpec`.
3. Submits a **signed hash commitment** `commit = BLAKE3(round_id || worker_pubkey || compressed_delta_digest || local_loss_stats)` before the round commit deadline.
4. Opens `compressed_delta` after the commit window closes so late/malicious workers cannot copy or craft adaptive attacks against honest peers' submissions.

## 4. Byzantine-robust aggregation & replay audits (`INV-6`, `S9`)

Because consumer donors are untrusted and anonymous, raw arithmetic averaging (`mean(deltas)`) is forbidden—a single malicious peer submitting `1e6 * noise` destroys a run. Every outer step applies three layered defenses:

1. **Norm clipping & sanity bounds:** Reject submissions with `NaN`/`Inf`, shape mismatch, or L2 norm exceeding the round's adaptive bound (e.g., `c * median_norm`).
2. **Robust coordinate aggregation:** Combine surviving pseudo-gradients using **coordinate-wise trimmed mean** (dropping top/bottom `beta` fraction per parameter coordinate, e.g., `beta = 0.2`) or **geometric median / Multi-Krum** before applying the outer Nesterov momentum step.
3. **Held-out validation gate + probabilistic replay audit:**
   - **Validation gate:** Compute loss of the candidate `child_checkpoint` on the pinned public `eval_shard_digest`. If validation loss regresses beyond threshold vs. `parent_checkpoint`, reject the round and trigger outlier isolation.
   - **Probabilistic replay audit:** For each round, randomly select `k` submitted updates (or any worker whose cosine similarity to the robust aggregate falls below threshold) and independently replay their `H` inner steps from `(parent_checkpoint, assigned_shard_slice, seed)` on an auditor node. Workers failing replay audit beyond backend numerical tolerance are evicted from the run.

## 5. Failure, churn & scaling targets

- **Peer churn:** DiLoCo tolerates stragglers and dropouts natively. A round advances once `>= quorum_min` valid commitments open before `deadline_epoch_ms` (without waiting on dead peers).
- **Zero central weight server:** New donors joining mid-run download the latest `checkpoint_digest` peer-to-peer as BLAKE3 shards over Tor (`INV-2`).
- **Benchmarking discipline:** Every training milestone reports real wall-clock throughput (tokens/sec across the fleet), WAN bytes uploaded/downloaded per outer step, validation loss curve vs. centralized AdamW control, and survival under a simulated 20% Byzantine worker attack (`S9`).

[Architecture](../ARCHITECTURE.md) · [Invariants](../INVARIANTS.md) · [Protocol](PROTOCOL.md) · [Roadmap](../ROADMAP.md) · [Security](../SECURITY.md)

# Contracts

Interfaces, not implementations. Read [architecture](architecture.md) first. Everything here is testable in-process before any socket exists.

## Fixed across workloads

- **Job** = inputs, dep graph, arithmetic rules, allowed effects, accept predicate, recovery state. Inference commits a prefix, training commits a checkpoint, compute commits a result.
- **Authority**: planner proposes cuts. Directory certifies eligibility. Client admits, draws, commits. Worker proposes. Nobody but the client authorizes a result.
- **Privacy**: no send without an admitted [operator policy](privacy.md) covering job + lineage. Unknown = local stop.
- **One transport**: one onion stack for everything (enroll, shard, dir, check, backup, repair, pay, update). No chaining EXO+Petals+dfin networks.

## Plan + admit

Plan = versioned: workload, deps, per-input op, output schema, limits. Memory per slice = weights + KV at full reserved ctx + workspace + runtime/guest. Peak RSS <= declared cap, disk/swap never counted.

Use EXO's pending-alloc accounting and Petals' scarcity placement offline on aggregates (no peer ids, no prompt, no wallet). Planner answers fit / shortfall; client draws; optimizers never get a vote on the roster.

Admit locally, before any request-shaped packet: plan, epoch, expiry, roster, separation evidence, lineage draws, spares, limits, max cost. Re-admit every turn + retry, even same peers. Roster change or expiry = pause. Unknown = no send. Reconciling old decisions never authorizes new work.

## Who does what

| Piece | in -> out | rejects |
| --- | --- | --- |
| plan builder | manifest + ops + bounds -> full graph | unknown op, changed precision, missing dep, unchecked output |
| capacity planner | candidates + hw classes -> cuts + est | peer ids, gap, whole model on one box, short capacity |
| directory | signed records + history -> period roster | stale, conflicting, bad handoff |
| client admit | policy + roster + lineage -> assignment | unknown control, over cap, weak threshold, stale state, over-budget retry |
| onion transport | pinned peer + isolated session -> bounded frames | wrong dst, peer DNS, fallback, oversize, replay |
| shard store | signed manifest -> read-only owned bytes | wrong rev, shape, alias, post-validate swap |
| worker | checked base + inputs + op -> slice + state | missing prereq, stale attempt, side effect |
| checker | expected graph + own shards -> verdict per dep | missing/dup/disputed, or leaks its view |
| client | evidence + result -> journal + install msgs | ambiguity, gap, bad receipt, inconsistent state |
| wallet | bounded auth + accepted work -> accept/redeem/refund | excess, dup, leak via billing |

Rust for parse + state machines, worker a separate proc (IPC, rlimits, RO shards, no net). A workload never picks peers, signs its own result, or loads user code.

## State and failure order

| Edge | Needs |
| --- | --- |
| local -> admitted | all local checks; feasibility alone isn't admission |
| admitted -> provisional | counters persisted; evidence bound to (plan, pos, rev, input, expiry, prev state) |
| provisional -> checked | full coverage, bytes match, reduction verified |
| checked -> decided | client validates chain, journals output + anchors + tickets before reveal |
| decided -> installed | payer signs cumulative per ticket; worker persists first; install only accepted |
| installed -> reconciled | settle prefixes w/o payer online; retry never revokes/dups |

Drop a role/stream: freeze, close attempt, reconcile, replacement draw, replay from committed prefix, generation++, keep full exposure+draw+spend history. Stall on a live stream: wait to deadline. New conn to same worker = new attempt. Never splice provisionals across attempts.

Cancel = kill outstanding work, can't un-decide. Idle route reuse: same client scope, model, policy, one unambiguous committed prefix (incl. images), inside lifetime. New HTTP request = new reservation, same lineage draw cap. Crash doesn't reset counters.

## Inference controls

A **stage** = consecutive layers. **cut** = state crossing. **replica** = repeat of a stage. **group** = assignments one checker replays.

| | whole-stage | grouped CPU |
| --- | --- | --- |
| job | reference for cost/verify/recover | useful work on the 4-core box |
| boundary | client head+tail (label variants) | token ids out, checked scores in, all layers on volunteers |
| check | signed commitments pre-opening, unanimity, feeder bytes | independent GPU replays group, qualified CPU fallback, full cover |
| bound | capture math for this selector | open, per-group proof (A1) |
| timing | 1 + 2S crossings | from graph: fanout, return, reduce, checker queue |

**Bridge experiment**: toy model, one projection: (a) inside a stage, (b) split 2 rows/`[2:6]`. Checker owns its own copy of the weights, recomputes 6 rows from (plan, vector) not from A/B's op list, compares bytes, then forwards. Add one op at a time. Equality here only proves arithmetic agreement. (`python -m experiments.walkthrough`)

### Candidate checker

Replay whole group from last accepted cut, own shards, commit to hash before seeing workers' hashes, then compare. Must report a branch nobody ran. Worker doesn't pick its checker. Protect: inputs, retained state, commits, compare msgs, receipts, openings. Byte-equal logical result; wire may differ. Widen group -> less sync, more checker RAM + blast radius; measure both.

### One grouped step

1. **Prep**: verify release/dir/plan/eligibility -> reserve window (lab: fake wallet, 0 values). Per-assignment ids. Worker sees neighbors + metadata only.
2. **Pin base**: bind (plan, op, range, pos, attempt, gen, prev state, schema, input, expiry). Wire uses assignment-local ids, never a shared conv id.
3. **Eval**: A `[0,2)`, B `[2,6)`, same vector. Checker derives ranges itself, recomputes 6 rows with own bytes.
4. **Check+combine**: exact roster, disjoint cover, row order, matching bytes, linked evidence. Combiner has no authority. Validate router idx, expert branch, norms, cache writes. No unchecked branch forwards.
5. **Decide**: client checks chain + returned logits, samples local, journals prefix + sampler + anchors + tickets, reveals. Tool calls = untrusted input to a sandbox with its own grant.
6. **Recover**: B dies pre-4 -> discard, reconcile, replacement draw, replay committed. Late B reply rejected. Crash post-5 -> idempotent recover, never resample/pay twice. Unsure -> last verified prefix.

## Costs to measure

| Thing | Bytes | @10 Mbit/s |
| --- | ---: | ---: |
| 256k FP32 scores / sampling pos | 1,048,576 | 839 ms |
| 32k FP32 hidden / row | 32,768 | 26 ms |
| 2048 int32 positions + 6,144 F32 shared keys | 24 KiB + 8 KiB/row | framing |
| 8 stages, R=5, 100 ms one-way | 17 crossings | 1,700 ms |

Prefill: chunk by published size, pipeline checks, count cold vs cached, no cross-user cache reuse. Spec: fixed-width draft, target checks every branch, only verified prefix persists, charge every evaluated pos. Churn: reserve spare cache pre-admission, rebuild only authorized state, diff next logits against uninterrupted run.

Buckets: boundary payloads (count the local down + compute for the fat return variant), prefill, spec accept/rewind, churn recovery.

[Roadmap](roadmap.md) decides when to combine. [Tracks](architecture.md#same-loop-three-workloads) hold per-workload tests.

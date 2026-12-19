# Component contracts

Read [one job](architecture.md) first. These are design constraints for contributors. They do not select a wire format, privacy construction or production implementation. The interface names below describe responsibilities.

## What stays fixed across tracks

- **Workload.** Each track defines its inputs, complete dependency graph, numerical rules, permitted effects, acceptance predicate and recovery state. Inference commits a token prefix, training commits a checkpoint, and compute commits an operation result.
- **Authority.** The public planner can propose work partitions. The directory can certify eligibility. The client alone admits the job, chooses a compliant roster and commits results. A worker can propose a result but cannot authorize it.
- **Privacy.** No real request can leave the requester without an approved [operator policy](privacy.md) covering the job and related history. A proof must cover setup, computation, verification, installation, retry and settlement. Unknowns stop the operation locally. There is no remote path for private work today.
- **One transport.** Use a single reviewed onion transport for every inter-machine operation. Keep calculators and public controls independent of a production client. Do not chain EXO, Petals and dfin networks.

## Planning and admission

Before a job, define a versioned plan for the workload, dependencies and configuration. Identify each required input, deterministic operation, output schema and limit. Count runtime, guest overhead, outstanding allocations, memory for the entire reserved context and device-specific scratch space. Keep a worker’s peak resident use within its declared cap. For models include embeddings, tied weights, attention cache, sparse experts and the output head. Never count disk or swap as available RAM.

Use [EXO's allocation ideas](sources/exo.md) and [Petals' capacity planning](sources/petals.md) offline. The planner consumes aggregates without addresses, peer IDs, real-time routes, prompts or wallets. It reports feasibility or the missing capacity. The client applies the same approved selection rule for everyone. Optimizing layouts never authorizes a faster or less private roster.

Check admission locally **before any request-triggered contact, reservation or charge**. Use previously verified inputs and directory, policy and pricing evidence refreshed independently of the request. Check the plan, authorization, expiry, actual roster, proof of separation, related history, attempts, resource limits and maximum cost. An unsupported minimum or a participant's assurance of independence is insufficient.

Repeat admission for every turn and retry, even with the same participants. Pause when the roster changes or evidence expires. Unknowns, lost history or a failed check mean no dispatch. Reconciliation of prior decisions must never authorize new work.

## Responsibilities

| Component | Takes and returns | Must reject |
| --- | --- | --- |
| Plan builder | Verified artifact manifest, operation definitions and bounds → complete expected graph | Unknown operation, changed precision, missing dependencies or unchecked outputs |
| Capacity planner | Plan candidates and aggregate hardware classes → legal partitions and estimated costs | Identifying data, gaps, whole-model placement or insufficient capacity |
| Directory | Signed records, authority history and test results → certified roster of eligible roles for a period | Expired or conflicting records and invalid handoffs |
| Client admission | Approved protocol, certified roster, authorization and full attempt history → permitted assignments | Unknown operator control, privacy or resource limits, unsupported threshold, stale state or over-budget retry |
| Onion transport | Authorized neighbor, pinned identity and isolated session → bounded authenticated messages | Wrong destination, peer DNS, fallback, oversized frame, unknown tag or replay |
| Artifact store | Authenticated model, checkpoint or fixture manifest → verified read-only owned inputs | Wrong revision, shape, offset, alias, replacement after validation or excessive residency |
| Worker | Exact checked base, permitted inputs and operation → provisional piece and state change | Missing prerequisite, stale attempt, unplanned branch or side effect |
| Checker and receiver | Independent expected plan and protected execution → evidence for every dependency and reduction | Missing, duplicate, disputed or altered work, or exposure to the checker |
| Local client | Complete evidence and checked result → durable decision and installation messages | Ambiguous base, evidence gap, unverified receipt or inconsistent state |
| Wallet | Bounded authorization and accepted work → ticket acceptance, redemption or refund | Excess work, duplicate charge or revealing a protected request |

Begin with in-memory controls. The candidate runtime uses safe Rust for parsing and state machines. Native model execution belongs in a separate worker process with local IPC, restricted resources, read-only artifacts and no network privileges. A workload cannot choose peers, sign for itself or load user-supplied executables.

## State and failure order

| From | To | Required condition |
| --- | --- | --- |
| Local | Admitted | Pass every local admission check. A feasible roster alone is insufficient. |
| Admitted | Provisional | Persist attempt and budget counters. Bind assignment-local evidence to plan, position, revision, input, expiry and previous accepted state. |
| Provisional | Checked | Require exact coverage, matching evidence and verified reduction. Only then may dependent work proceed in the same attempt. |
| Checked | Decided | Client validates the full chain and saves the exact output, accepted state, recovery anchors and ticket decisions before exposure. |
| Decided | Installed | Payer signs cumulative acceptance per worker ticket. A worker persists financial evidence before acknowledging. Install only accepted state. |
| Installed | Reconciled | Settle accepted work independently of future payer availability. Retries cannot revoke or duplicate an accepted result. |

If a required role or stream is lost, freeze dispatch and close the failed attempt. A stall on an intact stream can wait within its deadline. A new connection, even to the same worker, requires a new attempt to resume work. Reconcile durable decisions first. Update the generation on replacement. Retain the complete exposure, draw and spending history. Replay from the last committed state only if authorized sources, qualifying replacements and budgets remain. Otherwise stop. Never merge provisional results across attempts.

Cancellation ends outstanding work. It cannot erase a prior decision. Reuse an idle inference route only for the same authorized client scope, model and policy with one unambiguous exact committed prefix including images, within its lifetime. A fresh HTTP request needs a new reservation but does not reset conversation draw limits. A crash cannot reset counters.

## Public inference controls

The following experiments involve readable, redistributable inputs. Their results must be re-established under any protected design before they support release. A **stage** owns consecutive layers. A **cut** carries the next stage's required state. A **replica** repeats a whole stage. A **group** is a collection of related assignments checked together.

| Property | Whole-stage comparison | Grouped CPU experiment |
| --- | --- | --- |
| Purpose | Reference implementation for cost, verification and recovery experiments | Test useful work on existing machines |
| Boundary | Earlier design has local head and tail. Explicitly label variants. | The harness sends public token IDs and receives checked scores. All language-model layers run on volunteers. |
| Evidence | Independently chosen complete replicas exchange signed commitments before signed openings. Require unanimity and matching feeder bytes. | Workers produce exact pieces. Independently selected GPU checkers replay groups, with qualified CPU fallback. Require exhaustive coverage and independent state checks. |
| Security status | Conditional capture calculation for this selector and its assumptions only | Open. Prove how each piece, checker, reduction and replacement remains covered before real use. |
| Timing | One head crossing plus two sequential crossings per stage in the idealized schedule | Derive from the graph. Include fanout, worker return, aggregation, checker queue, evidence and dependencies. |

**The experiment that connects them.** On a public miniature model run the same projection once inside a complete stage, then divide it across two CPU workers. Reconstruct the same cut with a verifier that owns its own reference weights. Check every row and cache update before forwarding. Expand one operation at a time. A successful equality test establishes arithmetic compatibility only.

### Candidate independent checking

Start with a complete reference evaluator per group on public inputs in the laboratory. A checker independently replays the group's entire dependency graph from the last accepted cut and its own authenticated shards. It must be able to report a missing branch even when every primary worker omits it. Checkers commit to their computations before learning other parties' results. Only after that exchange may they compare worker evidence. A worker cannot select a checker.

Private verification must protect checker inputs, retained state, commitments, comparison messages, receipts, openings and recovery records. No operator may replay the entire route. Check byte equality of the canonical logical results and state under protection. Randomized wire representations may differ. How to achieve that check privately remains open.

For a release candidate, vary group width and checker multiplicity under a reviewed common policy. Larger groups reduce coordination but require more checker memory, widen content exposure and can make one checker critical to many assignments. Smaller groups add synchronization. Count the cost of copying inputs, transmitting results, preserving replay state and waiting for the last checker. Compare with a control that assigns an independent check per operation.

The A1 review must define, for each dependency, exactly which cooperating parties could cause an incorrect acceptance. Include a shared checker going bad, a reducer substituting bytes, and a selective dropout forcing a new roster. Require independent review of the joint risk across groups and the entire retry history. Until then this schedule is for public lab data only.

### One public grouped step

1. **Prepare.** The client verifies release, directory, model plan and eligibility. Only after full local admission can it reserve a bounded window. In the lab a local fake records zero-value events. The future client issues distinct per-assignment identities and private instructions. A worker sees its assigned neighbors and necessary metadata.
2. **Pin the base.** Bind the plan, operator, range, position, attempt, generation, previous accepted state, tensor schema, input and expiry to local evidence. Use assignment-local identifiers on the wire. Never transmit a common conversation ID for every peer to log.
3. **Evaluate.** For a toy six-row projection let CPU A own `[0,2)` and CPU B own `[2,6)`. They receive the same accepted vector. The independent checker derives those ranges from the plan and recomputes all six rows using independently authenticated weights. A worker's list of operations cannot define what the checker checks.
4. **Check and combine.** Require the exact roster and disjoint cover, deterministic row order, matching bytes and linked evidence. A proposed combiner may assemble bytes but has no authority to approve them. Authenticate the combined result and verify reductions, routing indices, expert branches, normalization and cache writes. Continue only when every dependency passes. No unchecked branch may reach the next operator.
5. **Decide.** After the final projection, the client checks the complete chain and returned logits. Sample locally. Journal the accepted prefix, sampler state, recovery anchors and ticket decisions durably before revealing output or signing acceptance. Install only the accepted cache prefix. Treat any model-generated tool call as untrusted input to a separately authorized sandbox.
6. **Recover.** If B disappears before step 4, discard tentative work for the failed attempt. Freeze dispatch, reconcile outstanding decisions, consume a replacement draw and replay the committed prefix from authenticated sources. Reject B's late reply. Never splice a new half into the old attempt. If the client crashed after step 5, recover that decision idempotently. Never resample, display as new or pay twice. If uncertain, stop at the last verified prefix.

In this control a replacement may see the public fixture. A protected implementation must re-evaluate the entire cumulative view. A cold restart is a budgeted event in the same conversation lineage.

### Costs to measure

- **Boundary payloads.** An Ergo sampling position with 262,144 FP32 scores is 1,048,576 bytes. Its 8,192-wide FP32 hidden vector is 32,768 bytes. At a hypothetical 10 Mbit/s the serialization floors for one copy are about 839 ms and 26 ms. [Source dimensions](sources/project.md). Compare the two return variants, counting the additional local download, RAM and computation. The second changes the weight-free client requirement and cannot replace the default silently.
- **Prefill.** Chunk the prompt with a plan-wide size. Pipeline checked chunks across stages. Count cold and cached prefixes separately and prevent cache reuse across users. Measure total bytes including evidence and distribution.
- **Speculation.** Try fixed-width public drafts. The target evaluates every candidate and verifies every branch. Only the verified prefix survives. Charge all evaluated positions according to policy. Measure actual accepted tokens, upload cost and rewind overhead. Use one chunk size and speculation policy per model and no decoy traffic under the existing policy. Review observable timing, shape and acceptance variation separately under G9.
- **Churn.** Reserve cache and replacement capacity before admission. Rebuild only authorized state. Compare recovery time and next logits with an uninterrupted run. Maintain stop conditions for insufficient coverage, custody, latency and resources.

See [the workload guides](architecture.md#what-changes-with-the-job) for independent training and compute tests. The [roadmap](roadmap.md) describes when to combine evidence.

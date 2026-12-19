# How the systems fit together

**Proposal.** Use one Rust implementation of the network boundary. Adapt the parts of dfin that survive review. Use EXO and Petals to design how to divide work and manage memory. Never connect three independent networks to the same conversation.

A **cut** is everything the next piece of the model needs from the previous one. A **stage** owns consecutive layers. A **group** is a set of related worker assignments checked together. A **replica** independently executes a complete stage. Multiple processes on one computer provide capacity under one operator.

The diagram shows logical dependencies. Each connection across machines uses Tor. The acceptance checks are distributed across receivers and the client.

```mermaid
flowchart TD
    P["Offline planner · no peer IDs"] --> D["Certified model plan and directory"]
    D --> C["Client draws participants and authorizes work"]
    C --> B["Accepted input and committed state"]
    B --> W["CPU workers · disjoint assignments"]
    B --> V["Independent replay · separate weights"]
    W --> A{"All evidence and bytes agree?"}
    V --> A
    A -->|No| R["Discard provisional work"]
    R -->|Budgets and history permit| C
    R -->|Otherwise| S["Stop at last committed prefix"]
    A -->|Yes · more operators| B
    A -->|Yes · verified logits| F["Client samples and journals decision"]
    F --> I["Install accepted state"]
    F --> T["Sign receipts for later settlement"]
```

## 1. Decide what to run

Before a request, publish one versioned plan per model and configuration. Use aggregated memory classes, exact publisher tensor sizes and known legal boundaries. Count embeddings, tied weights, output head, sparse experts, maximum context, key/value cache, workspace, buffers, guest overhead and outstanding reservations. Peak resident usage must stay inside the owner's limit. Never count disk or swap as available RAM.

Use [EXO's allocation and boundary ideas](sources/exo.md) and [Petals' block coverage work](sources/petals.md) to compare layouts **offline**. Reject gaps, impossible boundaries and inadequate spare capacity. Estimate the number of sequential exchanges, bytes at each cut, slowest participant and replay work. Keep feasible alternatives for testing. The planner has no access to addresses, IDs, real-time pings, prompts or wallets.

Start with the largest safe consecutive spans. Where a span cannot fit a small volunteer, split a matrix along disjoint output rows. Assign a useful row slice to the small machine. Keep dependent operations together within a single host where permitted. Test whether grouping adjacent operations saves exchanges without hiding unchecked work. A large host may execute multiple local operations, but it may never count as its own checker. No unprotected inter-host fabric.

A directory quorum certifies a plan after review. Only the client chooses participants. The [selection contract](../SECURITY.md) is separate from placement. Neither a scheduler nor a mint receives the full route.

## 2. Define the seams before importing code

These are proposed interfaces and test boundaries. No wire numbers, cryptographic constructions or production adapters have been finalized.

| Component | Required input → output | Reject |
| --- | --- | --- |
| Model compiler | Authenticated revision, tokenizer, tensor inventory, legal cuts, hardware classes → canonical plan and expected dependency graph | Tensors outside the supported schema, changed precision, unknown operator, unrunnable context |
| Planner | Plan candidates and aggregate capacity → feasible partitions and comparison costs | Peer identifiers, location, uncovered range, whole-model placement |
| Directory and client selector | Certified snapshot, plan, funded issuer, budgets and exclusions → sealed assignment instructions | Rollback, incomplete roster, impossible repair budget, unsupported threat assumptions |
| Onion transport | Authorized role, pinned peer, isolated session, framed bytes → authenticated bounded stream | Unapproved destination, protocol mismatch, excess length, unknown tag or out-of-order frame |
| Shard store | Plan, assigned span or slice, verified manifest → immutable resident owned weights | Missing tensor, wrong offset, alias, post-check substitution or excess residency |
| Worker | Owned weights, checked inputs, committed history and position → provisional typed output and cache delta | Unverified predecessor, mismatched history, unplanned branch or capacity excess |
| Independent verifier | Independently derived graph, authenticated weights and same accepted base → comparison evidence for every assigned dependency | Gap, duplicate, overlap, stale attempt, changed byte or missing state update |
| Client coordinator | Complete evidence and final bytes → sampled tokens, durable decision and installation instructions | Any failed check, missing funding, reused decision key or uncertain history |
| Settlement | Bounded authorization and accepted work → issuer-local receipts, refund and payout accounting | Duplicate, out-of-window, wrong generation or proof revealing the route |

The first adapters should run against in-memory fakes. Put parsing and state machines in safe Rust. Isolate patched native model execution behind a narrow worker process with no network privileges. Use versioned schema fixtures across implementations. A model plugin cannot open a socket, download its own dependencies, change a roster or sign receipts.

## 3. Keep the protocols distinct

| | Whole-stage comparison | Grouped CPU execution |
| --- | --- | --- |
| Purpose | Reference implementation for cost, verification and recovery experiments | Product target for existing machines |
| Boundary | Earlier design has local head and tail. Explicitly label variants. | Requester sends token IDs and receives verified logits. All language-model layers run on volunteers. |
| Evidence | Independently chosen complete replicas exchange signed commitments before signed openings. Require unanimity and matching feeder bytes. | Workers produce exact pieces. Independently selected GPU checkers replay groups, with qualified CPU fallback. Require exhaustive coverage and independent state checks. |
| Security status | Conditional capture calculation for this selector and its assumptions only | Open. Prove how each piece, checker, reduction and replacement remains covered before real use. |
| Timing | One head crossing plus two sequential crossings per stage in the idealized schedule | Derive from the graph. Include fanout, worker return, aggregation, checker queue, evidence and dependencies. |

**The experiment that connects them.** On a public miniature model run the same projection once inside a complete stage, then divide it across two CPU workers. Reconstruct the same cut with a verifier that owns its own reference weights. Check every row and cache update before forwarding. Expand one operation at a time. A successful equality test establishes arithmetic compatibility only.

### A candidate design for independent checking

Start with a complete reference evaluator per group in the laboratory. A checker independently replays the group's entire dependency graph from the last accepted cut and its own authenticated shards. It must be able to report a missing branch even when every primary worker omits it. Checkers commit to their computations before learning other parties' results. Only after that exchange may they compare worker evidence. A worker cannot select a checker.

For a release candidate, vary group width and checker multiplicity under a reviewed common policy. Larger groups reduce coordination but require more checker memory, widen content exposure and can make one checker critical to many assignments. Smaller groups add synchronization. Count the cost of copying inputs, transmitting results, preserving replay state and waiting for the last checker. Compare with a control that assigns an independent check per operation.

The A1 review must define, for each dependency, exactly which cooperating parties could cause an incorrect acceptance. Include a shared checker going bad, a reducer substituting bytes, and a selective dropout forcing a new roster. Require independent review of the joint risk across groups and the entire retry history. Until then this schedule is for public lab data only.

## 4. Walk through one grouped step

1. **Prepare.** The client verifies release, directory, model plan and eligibility. It reserves a bounded window before sending input. In the lab a local fake records zero-value events. The client issues distinct per-assignment identities and private instructions. A worker sees its assigned neighbors and necessary metadata.
2. **Pin the base.** Bind the plan, operator, range, position, attempt, generation, previous accepted state, tensor schema, input and expiry to local evidence. Use assignment-local identifiers on the wire. Never transmit a common conversation ID for every peer to log.
3. **Evaluate.** For a toy six-row projection let CPU A own `[0,2)` and CPU B own `[2,6)`. They receive the same accepted vector. The independent checker derives those ranges from the plan and recomputes all six rows using independently authenticated weights. A worker's list of operations cannot define what the checker checks.
4. **Check and combine.** Require the exact roster and disjoint cover, deterministic row order, matching bytes and linked evidence. A proposed combiner may assemble bytes but has no authority to approve them. Authenticate the combined result and verify reductions, routing indices, expert branches, normalization and cache writes. Continue only when every dependency passes. No unchecked branch may reach the next operator.
5. **Decide.** After the final projection, the client checks the complete chain and returned logits. Sample locally. Journal the accepted prefix, sampler state, recovery anchors and ticket decisions durably before revealing output or signing acceptance. Install only the accepted cache prefix. Treat any model-generated tool call as untrusted input to a separately authorized sandbox.
6. **Recover.** If B disappears before step 4, discard tentative work for the failed attempt. Freeze dispatch, reconcile outstanding decisions, consume a replacement draw and replay the committed prefix from authenticated sources. Reject B's late reply. Never splice a new half into the old attempt. If the client crashed after step 5, recover that decision idempotently. Never resample, display as new or pay twice. If uncertain, stop at the last verified prefix.

A replacement increases the set of parties that may see content. Count that exposure. A cold restart is a budgeted event in the same conversation lineage.

## 5. Optimize only after agreement

- **Boundary payloads.** An Ergo sampling position with 262,144 FP32 scores is 1,048,576 bytes. Its 8,192-wide FP32 hidden vector is 32,768 bytes. At a hypothetical 10 Mbit/s the serialization floors for one copy are about 839 ms and 26 ms. [Source dimensions](sources/project.md). Compare the two return variants, counting the additional local download, RAM and computation. The second changes the weight-free client requirement and cannot replace the default silently.
- **Prefill.** Chunk the prompt with a plan-wide size. Pipeline checked chunks across stages. Count cold and cached prefixes separately and prevent cache reuse across users. Measure total bytes including evidence and distribution.
- **Speculation.** Try fixed-width public drafts. The target evaluates every candidate and verifies every branch. Only the verified prefix survives. Charge all evaluated positions according to policy. Measure actual accepted tokens, upload cost and rewind overhead. Keep one policy per model so clients cannot be fingerprinted by their settings.
- **Churn.** Reserve cache and replacement capacity before admission. Rebuild only authorized state. Compare recovery time and next logits with an uninterrupted run. Maintain stop conditions for insufficient coverage, custody, latency and resources.

The [roadmap](roadmap.md) defines when each of these paths is eligible for testing.

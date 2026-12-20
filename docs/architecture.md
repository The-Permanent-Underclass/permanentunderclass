# How it works

You have a laptop and a 1T MoE. You can hold 8 of its 60 stages. The rest is out there on people with spare RAM. Six steps per turn:

```mermaid
flowchart TD
    A["plan locally"] --> B{"admission ok?"}
    B -->|no/unknown| C["stop, nothing sent"]
    B -->|yes| D["send shards over onion"]
    D --> E["workers compute slices"]
    D --> F["checkers replay from their own weights"]
    E --> G{"coverage + bytes match?"}
    F --> G
    G -->|no| H["drop attempt, budgeted retry"]
    H -->|retry| B
    H -->|out of budget| I["keep last committed prefix"]
    G -->|yes| J["commit: journal before reveal"]
    J --> K["sample locally, settle"]

    classDef gate fill:#e6efff,stroke:#345f9d,color:#142e56
    classDef stop fill:#ffede4,stroke:#b85b2a,color:#732d11
    classDef ok fill:#dcf5ea,stroke:#297657,color:#104734
    class B,G gate
    class C,I stop
    class J,K ok
```

1. **Plan.** Public plan: model revision, layer sizes, legal cuts, cache budget, who checks what. No prompt, no roster. Directory says who's eligible this period; the client draws with its own seeded rule.
2. **Admit.** Tensor sizes vs each box's declared RAM, KV at full context, R replicas per stage, spares, the operator view (G9), budget. Any unknown = local refuse. That's the "stop" branch most clients hit today.
3. **Send.** Inputs as protected pieces over onion, one stream per assignment, fresh keys. First stage can be yours (embed + first layers) or a volunteer's.
4. **Compute + check.** Worker returns its slice (rows, or a stage cut). Checker derives the same work from the plan with its own shards and compares bytes. No agreement = no forward.
5. **Commit.** Client merges, samples, journals `(prefix, sampler state, cache anchors, tickets)` before showing a token. Sampler is local, always.
6. **Recover or settle.** Drop = new attempt, replacement draw, replay from committed prefix. Accepted = sign cumulative acceptance per ticket, worker persists before ack.

## Same loop, three workloads

| | Inference | Training | Compute |
| --- | --- | --- | --- |
| Client asks | next token | what should change | what is this op |
| A piece | rows of a matmul / a layer range | grad on a batch slice | number range |
| Commit | token + cache prefix | child checkpoint | one result |
| Replays | logits + selection + cache | grads, order, optimizer state | every partial + reduction |
| First control | [6 scores](tracks/inference.md) | [1 weight](tracks/training.md) | [2 sums](tracks/compute.md) |

`python -m experiments.walkthrough` runs all three in one process, fixed numbers, plus the refusal.

## What crosses a cut

Float32 in, exact integers out. A stage hands the next: hidden vector `[tokens, hidden]`, positions/RoPE params, attention cache slice, sparse expert ids (int32), router weights, draft mask. Sizes for a 32k-hidden model: 32 KiB per F32 row, 8 KiB per int32 position row, 1 MiB per sampling position at 256k vocab. Budget at 10 Mbit/s: 26 ms and 839 ms. [Full table](contracts.md#costs-to-measure)

## Borrowed, not depended on

| From | Take | Leave |
| --- | --- | --- |
| [EXO](sources/exo.md) | pending-allocation accounting, exact layer sizes, contiguous ranges, per-slice missing-weight check | multicast discovery, whole-prompt fanout, fastest-peer rank |
| [Petals](sources/petals.md) | block placement by scarcity, cache reserve + fail-span replace, spec draft rewind | public swarm bootstrap, shortest-path routing, unbounded retry |
| [dfin](sources/dfin.md) | typed shard contract, onion dialer w/ stream isolation, cancel semantics | hub directory, direct TCP test path, client-owns-both-ends assumption |
| [earlier build](sources/project.md) | FP32 cuts, integer indices, signed pledges, capture arithmetic | readable token path as product default |

None of them ship here. We reimplement against [contracts](contracts.md).

## Settled vs open

Settled: 6-step job, ID scheme, byte formats at cuts, directory epoch math, 5-of-7, draw rule, S1-S11, Apache-2.0.

Open: the actual protected arithmetic (Q1/Q2), grouped checker economics (A1), public-Tor latency (T1/T2), where the 10% assumption holds, small-box placement (M1/M2). [Roadmap](roadmap.md) owns the order; [decisions](decisions.md#open-blockers) owns the list.

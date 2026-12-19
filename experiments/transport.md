# T1 · Measure communication without a model

**Question.** How much of the 600-second budget is consumed by messages alone? This is a proposed experiment. The repository currently supplies its [offline comparison](README.md). All cases here use public synthetic inputs. The readable controls omit protection overhead and cannot qualify a private path. No transport harness has been built here.

## Build in three changes

1. **In-memory trace.** Implement a deterministic event queue with a virtual clock, fixed public payloads and role-local contexts. Record only aggregate critical-path times and bytes. Start at eight stages, five replicas, one spare draw, 100 ms per one-way transfer, no queue, no serialization and zero compute. Check 17 sequential crossings and 1,700 ms. A same-stage pledge fanout uses R × (R − 1) directed messages per stage. For R = 5 this is 20, even though it consumes only one ideal crossing.
2. **Local onion harness.** Adapt the isolated [dfin transport tests](../docs/sources/dfin.md) into separate requester, worker and checker processes with public fixtures. Strip direct paths from the candidate transport. Use a dedicated test Tor network and disposable keys. Instrument permitted sockets and attempts at the application boundary. Test failures before moving to multiple machines. Configuration that cannot verify the required Tor protections is ineligible for anonymity evidence.
3. **Several owned hosts.** Preserve the same frames and state transitions. Separate client timing from worker-local durations with monotonic clocks. Verify role placement without publishing host identifiers. Report physical hosts and emulated roles separately. No real prompts, accounts or funds. Independent approval is required before leaving an isolated lab. No public Tor load generation.

## Freeze the inputs

Set a deterministic fixture ID, binary and configuration digests, signed plan version, complete admissible message trace, exact payload lengths, maximum allocation, concurrency, deadlines, lifetime draws, repetitions and stop conditions. Record whether control messages, authentication and journal writes are real or simulated.

| Family | Required shape | Why |
| --- | --- | --- |
| Historical whole-stage | S = 2, 4, 8 where feasible. Include all pledges, openings, feeder data, proof reports, receiver checks and installation. | Compare ideal crossing arithmetic to the slowest required arrival. Never reduce verification to hit a target. |
| Grouped worker | One projection split into 2, 4 and 8 disjoint slices. Include dispatch, all returns, authenticated checker inputs, replay evidence, reduction and the next dependency. | Derive the critical path from the graph. No whole-stage formula or bound applies. |
| Boundary stress | GLM cuts of 24,576 and 32,768 bytes. Ergo return payloads of 1,048,576 and 32,768 bytes per sampling position in separate runs. | Distinguish worker-to-worker activation bandwidth from client receive cost. A smaller return needs a different client. |

Begin with one fixed input position. Then try prompt lengths 512 and 4,096, chunked by the same published policy. Compare draft widths 1 and 4 only after the single-position trace is exact. Charge every proposed row and response. There is no real draft acceptance rate in a transport fixture.

## Execute and inspect

- **Control.** With no model, workers return precomputed public data of the correct size. In the virtual trace, switch serialization and queueing on separately. In the network trial keep real framing, identity checks, pledge and acceptance dependencies. A stubbed signature or receipt is a labeled incomplete trace.
- **Sampling plan.** First prove one successful step. For the steady-state experiment use three fresh sessions per configuration, five warm-up steps and 100 timed steps per session on dedicated infrastructure. Retain setup time and warm-up counts separately. Hold all other settings fixed and rotate case order. These are proposed starting counts, subject to pre-registration.
- **Metrics.** Report cold connection and first-result latency, warm per-step p50, p95 and maximum, failed and timed-out count, bytes by channel including retransmission, slowest required arrival, queue time, journal and verification time. Use nearest-rank quantiles on completed steps. Report all attempts, deadlines, setup and failures separately. No success-only throughput claim.
- **Negative controls.** Block Tor mid-discovery and mid-step, supply a mismatched pinned key, delay a pledge past timeout, withhold a verifier response and deliver a stale result after replacement. Require zero direct attempts, zero leaked markers, no incorrect commit and bounded cleanup. See [S1–S6](../SECURITY.md).
- **Decision.** A failed isolation or correctness check stops the run. If even the optimistic schedule exceeds the task budget, reject that configuration. If it fits, proceed to verified computation. Treat a zero-compute trace as an observed baseline. It cannot establish a universal physical minimum or a release pass.

## Handoff to V2

Replace one response stub at a time with a checked CPU projection and independent replay. Compare the first divergent byte, peak memory, critical path and committed prefix against the in-memory control. Preserve the inputs and failure schedule. Publish only a redacted [result record](result-template.md).

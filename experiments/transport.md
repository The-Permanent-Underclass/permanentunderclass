# T1: message cost without a model

How much of 600 s is just bytes on the wire? Offline numbers exist ([budget](README.md#does-the-schedule-close)); this buys real ones. Question first, harness second, three steps.

## Build order

1. **Virtual clock.** Event queue, fixed payload sizes, role-local ctx. Emit critical path + bytes. Check the anchor: 8 stages, R=5, 1 spare draw, 100 ms one-way, 0 compute -> 17 crossings, 1,700 ms. Pledge fanout = R(R-1) = 20 msgs/stage, still 1 crossing.
2. **Local onion, separate procs.** Requester / worker / checker from [dfin's tor tests](../docs/sources/dfin.md), direct paths stripped, dedicated testnet, throwaway keys. Instrument attempt sites + sockets. Fail cases before multi-host.
3. **3 owned hosts.** Same frames, same states. Monotonic clocks split client vs worker-local. Publish hosts + emulated roles separately.

## Fixtures

| Family | Shape | Why |
| --- | --- | --- |
| whole-stage | S in 2,4,8; pledges, openings, feeder, reports, install | ideal crossing vs slowest required arrival; never drop a check to hit a number |
| grouped | 1 projection -> 2,4,8 slices; dispatch, returns, checker inputs, replay, reduce, next dep | graph-derived; no closed-form bound |
| boundary | cut 24 KiB + 8 KiB/row; return 1 MiB vs 32 KiB/pos | worker-to-worker vs client downlink |

Freeze: fixture id, digests, plan ver, allowed trace, exact lengths, max alloc, concurrency, deadlines, draws, repeats, stop rule. Say what's real vs simulated (auth, journal, control msgs).

Run: 1 pos first, then 512 / 4,096 prompt chunked. Draft width 1 vs 4 only once the 1-pos trace is exact. Charge every proposed row.

## Read it

- **Control.** Precomputed bytes of the right size; toggle serialization and queue separately. Stub sig/receipt = labeled incomplete.
- **Samples.** 1 good step first. Then 3 fresh sessions x (5 warmup + 100 timed). Setup kept separate. Rotate order. Pre-register.
- **Metrics.** cold connect, first result, warm p50/p95/max, timeouts, bytes/channel incl. resend, slowest arrival, queue, journal, verify. Nearest-rank. Report failures next to throughput.
- **Failure cases.** kill Tor in discover + in step, wrong pinned key, late pledge, mute verifier, stale post-swap reply -> 0 direct, 0 marker leak, no bad commit, cleanup (S1-S6).
- **Call.** Isolation fail -> stop. Optimistic > budget -> kill config. Else hand to V2.

## Handoff

Swap one stub at a time for a checked CPU projection + independent replay. Diff first bad byte, peak RSS, critical path, committed prefix vs the 0-compute run. Same inputs, same failure schedule. Publish redacted [result](result-template.md).

[Planner](README.md#does-it-fit) · [Contracts](../docs/contracts.md) · [Roadmap](../docs/roadmap.md)

# Decisions

One row per rule that others build on. Superseded rows stay, marked. New ones get the next ID and a file in `docs/decisions/<issue>-<name>.md`.

## Project

| ID | Decision | Consequence |
| --- | --- | --- |
| D07 | Scope = inference + training + compute on owned boxes. | Three tracks from day one, shared G1/G3-G9, own acceptance test each. |
| D08 | Prompt privacy mandatory, no consent switch. Supersedes D06. | Readable tokens/acts/grads live only in controls. |
| D09 | One operator can't run the route; N follows from the proof. | Group observations by control, across jobs + retries. Unknown N = no admit. |
| D10 | Apache-2.0 outbound. | Matches exo + dfin; keep MIT notices for petals/hivemind/llama.cpp if copied. |
| D11 | Repo owned by the PermanentUnderclass org, public, fork+PR. | Owner holds no unique key to the repo or the directory. |

## Engineering

| ID | Choice, reason | Flips if |
| --- | --- | --- |
| D01 | One stack. Import ideas from EXO/Petals, not their discovery/routing (they leak + bias draws). | a reviewed impl with equal transport+replay+draw tests; speed alone isn't it |
| D02 | dfin = benchmark + small adapters (typed engine, framing, cancel). | a pinned compare at the same interfaces |
| D03 | Publish plan before picking peers; speed/loc/trust out of draws. | new anonymity + selection proof covering failures |
| D04 | Measure whole-stage and grouped separately; 4-core box stays in the product path. | an equivalence proof, or a validated grouped protocol |
| D05 | Transport sim first to kill infeasible schedules; LAN baselines stay out of the binary. | measured route beats the estimate |
| D06 | superseded by D08 (opt-in privacy). | - |

## Changing one

Issue (`decision` label): what breaks, alternatives, strongest counterexample, rollback. Then a file. Then this table. [Review path](../CONTRIBUTING.md#review).

## Open blockers

1. **Q2 arithmetic.** Which protected scheme clears G9's same-distribution test, and what N it forces, incl. checker + retries + billing patterns.
2. **Grouped bound.** Selection with correlated workers/checkers, shared reducers, dropouts; how group evidence is authenticated; how shared checking is priced.
3. **Real numbers per target.** Native revisions, precision profile, stage caps, route lifetime, attempt budget on owned boxes (esp. 4c/8GB).
4. **Public Tor.** Actual p50/p95 per step incl. evidence, pay, retry. Simulation says 2.05 s at 350 ms compute; wire will say more.
5. **Money.** Blind issuance, private claims, reserves, guardian split, recovery, legal read, two mints that don't share an operator.
6. **Training + compute isolation.** Which ops survive rlimits+sandbox and replay in consumer RAM.

Each one closes with a review file and an issue number. Any still open = no release for that workload.

[Charter](../CHARTER.md) · [Security](../SECURITY.md) · [Privacy](privacy.md) · [Roadmap](roadmap.md)

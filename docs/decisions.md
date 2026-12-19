# Decision record

The [charter](../CHARTER.md) is fixed for this work. The decisions below are engineering choices for investigation. No protocol has passed release review.

| ID | Choice and reason | What would change it |
| --- | --- | --- |
| D01 | One network stack. Import concepts from EXO and Petals. Their discovery, request distribution and routing expose information or alter membership probabilities. | A reviewed implementation with equivalent transport, disclosure, replay and selection tests. A throughput gain alone is insufficient. |
| D02 | Treat dfin as a benchmark and source of small adapters. Its boundary, routing, hub and cancellation behavior need qualification. Prefer the archived typed engine contract. | A pinned comparison meeting the same interfaces, tests, licensing and build requirements. |
| D03 | Publish plans before choosing participants. Keep per-client speed, location and trust preferences out of draws. | A new reviewed anonymity argument and selection proof covering actual failures and retries. |
| D04 | Measure whole-stage replicas and grouped CPU verification separately. Keep the small volunteer in the product computation. | A verified equivalence proof or a distinct validated grouped protocol. No transfer by analogy. |
| D05 | Use the transport-only experiment to rule out infeasible schedules before model deployment. Keep isolated LAN baselines out of the shipping binary. | Direct evidence for the fully verified route can replace estimates. |
| D06 | Keep content confidentiality a separate requirement with remote execution disabled when it is needed. | Independently reviewed protection against the actual compute owner, including host, side channels and recovery, on the stated hardware. |

## Changing a decision

Append a record with a stable ID, status, affected goal IDs, alternatives, strongest counterexample, experiment and revision, outcome, independent review, rollback and the IDs it supersedes. Preserve negative results. Do not overwrite a previous decision to make evidence appear consistent.

## Unresolved release blockers

- How to select grouped workers and independent checkers, bound collusion under correlated participation, authenticate group evidence, price shared verification and repair safely.
- Which native revisions, exact numerical profiles, stage caps, route lifetimes and attempt budgets actually work across owned hardware.
- Whether public Tor can carry the full critical path at the required latency and cost, including generation, evidence, payments and retries.
- Whether issuance, private claims, reserves, operational independence and recovery meet the [security requirements](../SECURITY.md).

Failure to resolve any blocker leaves release closed.

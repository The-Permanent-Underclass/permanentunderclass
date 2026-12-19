# Decision record

The [charter](../CHARTER.md) is the authority on outcomes. The [architecture](architecture.md) is the baseline for dividing implementation work. No private protocol, deployment or performance claim is approved.

## Fixed project decisions

| ID | Decision | Consequence |
| --- | --- | --- |
| D07 | The mission includes inference, training and general compute on machines people already own. | Work begins on all three tracks now. Share safety requirements, review each workload separately. |
| D08 | Prompt confidentiality is mandatory. Supersedes D06. | Readable token IDs, activations, gradients and scores belong only in public controls. No private deployment by disclosure or consent. |
| D09 | No one remote operator can run the entire route. The required minimum follows from a privacy proof. | Group observations by actual control, even across linked jobs and retries. No fixed node count is approved. An unknown or unenforceable threshold blocks admission. |

These decisions amend the [earlier inference scope](sources/project.md). The project owner supplied the mission and clarified the privacy and parallel research requirements. The formal proof standard in [the privacy specification](privacy.md) is a proposed way to test D08. Feasibility remains unknown.

## Engineering baseline

| ID | Choice and reason | What would change it |
| --- | --- | --- |
| D01 | One network stack. Import concepts from EXO and Petals. Their discovery, request distribution and routing expose information or alter membership probabilities. | A reviewed implementation with equivalent transport, disclosure, replay and selection tests. A throughput gain alone is insufficient. |
| D02 | Treat dfin as a benchmark and source of small adapters. Its boundary, routing, hub and cancellation behavior need qualification. Prefer the archived typed engine contract. | A pinned comparison meeting the same interfaces, tests, licensing and build requirements. |
| D03 | Publish plans before choosing participants. Keep per-client speed, location and trust preferences out of draws. | A new reviewed anonymity argument and selection proof covering actual failures and retries. |
| D04 | Measure whole-stage replicas and grouped CPU verification separately. Keep the small volunteer in the product computation. | A verified equivalence proof or a distinct validated grouped protocol. No transfer by analogy. |
| D05 | Use the transport-only experiment to rule out infeasible schedules before model deployment. Keep isolated LAN baselines out of the shipping binary. | Direct evidence for the fully verified route can replace estimates. |
| D06 · Superseded | The earlier policy only refused requests that explicitly needed confidentiality. | Replaced by D08. Unavailable for any user request. |

## Changing a decision

Open a decision proposal. Explain the affected goals, alternatives and strongest counterexample. Use the [review process](../GOVERNANCE.md) before changing a shared contract. Once accepted, add a separate file named `docs/decisions/<issue-number>-<short-name>.md`, link it here and mark what it supersedes. Keep the original evidence. Include status, tested revision, outcome, reviewer, rollback and affected IDs. Routine fixes need no decision record.

## Unresolved release blockers

- Which protocol and operator separation evidence satisfy G9 for each complete workload while preserving anonymity. How to cover all retries, shared roles, traffic patterns and billing without weakening the existing no-decoy policy.
- Which protected training and compute operations can be isolated, checked and recovered within consumer resource limits.
- How to select grouped workers and independent checkers, bound collusion under correlated participation, authenticate group evidence, price shared verification and repair safely.
- Which native revisions, exact numerical profiles, stage caps, route lifetimes and attempt budgets actually work across owned hardware.
- Whether public Tor can carry the full critical path at the required latency and cost, including generation, evidence, payments and retries.
- Whether issuance, private claims, reserves, operational independence and recovery meet the [security requirements](../SECURITY.md).

Failure to resolve any blocker leaves release closed.

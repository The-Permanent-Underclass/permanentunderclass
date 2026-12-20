# Charter

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference, training, and compute.

**The promise.** Someone with a 4-core laptop gets to use the big weights. Someone lending spare cores never hands a stranger their box. Someone asking a question never hands a stranger their prompt. If the project owner quits, none of that stops working.

Nine guarantees, three acceptance tests. Each one names the check that can fail it. [Why these](./WHY.md), [how it's structured](docs/architecture.md), [what's still open](docs/decisions.md#open-blockers).

## Guarantees

| ID | What must hold | Fails if |
| --- | --- | --- |
| G1 | A 4-core / 8 GB box with no GPU donates 2 cores + 2 GB and produces part of an accepted job. Peak counted with runtime, guest, weights, cache, buffers. Seeding alone doesn't count. | the small box only ever serves shards |
| G3 | Every machine-to-machine connection is a Tor v3 onion circuit: setup, blob fetch, repair, payment. No account, no stable requester id, no public peer list. | a single clearnet hop appears (S1) |
| G9 | One operator cannot rebuild the prompt from everything they saw: all their machines, roles, saved copies, linked conversations, retries. No consent switch. No prompt reuse for training. | a worker+checker+replacement on one person covers the route (S8, S11) |
| G4 | Every accepted result is derived and replayed independently, byte-exact, full coverage. GPUs check groups of CPU rows; a qualified CPU can take over. Checker must satisfy G9. | a missing or disputed branch advances |
| G5 | Probability a fixed coalition (<=10% of residual feasible weight, every draw) dictates any required result or state change over a whole conversation: <= 0.001. Count setup, failures, repairs, retries. Disclose the 10%. | the number is quoted for a selector it wasn't derived for |
| G6 | Delete any one operator including the owner and their whole fleet, and a new user still verifies a release, finds work, pays, runs, repairs, settles. 7+ directory authorities, owner runs <=1. 3-of-5 release signatures. | one org is on the critical path twice |
| G7 | Monero only. Two independent, usable 5-of-7 mints. Blind notes, bounded prepay, signed acceptance, private claims, refunds, reserves, liabilities. No real funds in dev. | one mint is required, or a refund path needs a human |
| G2 | Exact target: native publisher revisions and precision of the current frontier open-weights, split across owned boxes, nobody holding a whole model. Text client stays weight-free (tokenize + sample locally). Remote math sees protected representations. | a smaller model or readable tokens sneak in to pass |
| G8 | Per turn: correct tested patch within 600 s on a coding task whose baseline is ~300 s, with privacy, public Tor, verification, tools, retries, payment. Resume only when history, spares and budget allow. | the timing run drops the expensive parts |

G2 targets the class, not a fixed list: models whose 4-bit weights are >=200 GB, including ~1T MoE with sparse experts, shared layers and a 256k vocab. Check any two, keep the numbers from the publisher's own revision. [Inference targets](docs/tracks/inference.md)

## Tracks

| | Inference | Training | Compute |
| --- | --- | --- | --- |
| Accepted step | chosen token + prefix | one weight version, exactly once | one bounded result |
| First control | [six scores](docs/tracks/inference.md) | [one weight](docs/tracks/training.md) | [two sums](docs/tracks/compute.md) |
| Own acceptance test | G2, G8 | update replay, no double apply, provenance | operation contract, isolation, no surprise effects |

Training and compute get the same G1, G3-G9 on their own graphs. Inference benchmark numbers don't transfer. [Shared contracts](docs/contracts.md)

## Change control

G IDs, D IDs and S IDs are frozen: issues point at them. Changing a guarantee, a threshold or the mission means a decision issue, a file in `docs/decisions/`, and the owner's sign-off, in that order. New work that doesn't fit gets a new ID and inherits this table.

If two guarantees turn out to contradict each other, publish which one loses and stop release. Don't quietly widen the roster, shrink the model, or add a consent checkbox.

[Roadmap](docs/roadmap.md) · [Decisions](docs/decisions.md) · [Security tests](SECURITY.md) · [Contribute](CONTRIBUTING.md)

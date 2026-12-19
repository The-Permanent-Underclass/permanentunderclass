# Permanent Underclass

Run a frontier open-weight model across computers people already own. Keep both sides' network addresses hidden from peers, check every result independently, and finish a real coding job fast enough to be useful.

**Design and offline experiments only.** No live network, private prompts, real payments or working integration. The [charter](CHARTER.md) defines success. [Address anonymity has limits](SECURITY.md). Workers can read or reconstruct content.

## The first question

Can a verified generation step finish in time **even if every computer calculates instantly**? Measure the communication floor before optimizing kernels. In parallel, test whether enough machines can hold the model and whether honest workers can reproduce each other exactly.

```sh
python check.py
python budget.py
python planner.py
```

Use Python 3.9 or newer from the repository root. These commands use the standard library, run offline and need no model, GPU, key or account. They check the repo, reproduce the timing and capture arithmetic, and find which layer ranges fit a given mix of computers. All supplied inputs are illustrative.

## How the pieces fit

| Source | Take | Leave outside the product |
| --- | --- | --- |
| [EXO](docs/sources/exo.md) | Local memory planning, legal layer cuts and parity tests | Full-request broadcast, discovery, distributed collectives across volunteers |
| [Petals](docs/sources/petals.md) | Balancing consecutive layer ranges, reserving cache, recovering a failed range | Public swarm, fastest-peer selection and open-ended retries |
| [dfin](docs/sources/dfin.md) | Rust stage runtime, onion transport tests and benchmark harness | Direct modes, readable relays, one hub and client-owned transformer layers |
| [Permanent Underclass](docs/sources/project.md) | Typed cuts, independent verification, volunteer budgets, directory and payment rules | Transferring a proof or speed result to a different protocol |

**Optimize the work before choosing the people.** A public model plan defines legal work units. Every client follows the same selection rules. Faster machines may change a future plan. They cannot buy a place on a particular user's route by answering first.

## Where to start

- **Building a component?** Read the [architecture and example transaction](docs/architecture.md), then pick one [work item](docs/roadmap.md).
- **Testing an assumption?** Start with [the experiment protocol](experiments/README.md) and the [first transport trial](experiments/transport.md).
- **Reviewing a claim?** Read the [threat model and failure tests](SECURITY.md) and [decision record](docs/decisions.md). Source reviews link to pinned revisions. A few historical references require access, but the experiments are self-contained.
- **Opening a change?** Follow [the contribution guide](CONTRIBUTING.md). One claim, one controlled change, one reproducible result.

Original material in this repository is under the [MIT license](LICENSE). No upstream runtime or model is bundled.

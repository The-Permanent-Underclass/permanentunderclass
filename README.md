# Permanent Underclass

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference, training, and compute.

A model can be open to download and still be too large for one person to run. We want people to share the work, check each other’s results and keep using the model if a provider disappears.

**Private research repository.** The issue links below require access from the owner. The examples run locally on public numbers. There is no live network. No design here has yet shown that a remote operator cannot reconstruct a prompt. Do not send private data.

[Website](https://permanentunderclass.me/) · [How it works](docs/architecture.md) · [What must be true](CHARTER.md) · [Find a first issue](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22good+first+issue%22) · [Contribute](CONTRIBUTING.md)

## See the idea in a minute

From the repository root, use Python 3.9 or newer. Once you have a checkout, the examples need no packages, accounts, models or GPU.

```sh
python -m experiments.walkthrough
python check.py
```

Two simulated workers each return part of a result. The example checks both pieces against known answers and shows why a missing piece must stop the job.

## Three tracks, one rule

| Track | What one step produces | Start here |
| --- | --- | --- |
| [Inference](docs/tracks/inference.md) | A checked answer from the model the user chose | [Inference issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+inference%22) |
| [Training](docs/tracks/training.md) | A checked update to one model version | [Training issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+training%22) |
| [Compute](docs/tracks/compute.md) | A checked result from a bounded operation | [Compute issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+compute%22) |

**No one remote operator may run the entire route or reconstruct the user’s prompt.** A person may control many machines. The minimum number of independent operators must follow from a reviewed design. It is unknown today. [Why counting machines fails](docs/privacy.md) · [Shared work](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+shared%22)

## Where to work

- **New here?** [Choose an unassigned task](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked), comment with a plan and follow the [short contribution guide](CONTRIBUTING.md).
- **Designing a component?** Read the [contracts](docs/contracts.md), [decisions](docs/decisions.md) and [roadmap](docs/roadmap.md).
- **Testing a claim?** Start with the [experiments](experiments/README.md) and [security requirements](SECURITY.md).

[How decisions are made](GOVERNANCE.md) · [Conduct](CODE_OF_CONDUCT.md) · [Before widening access](docs/public-readiness.md) · [Edit the website](site/README.md)

The project draws on [EXO](docs/sources/exo.md), [Petals](docs/sources/petals.md), [dfin](docs/sources/dfin.md) and [earlier Permanent Underclass work](docs/sources/project.md). No upstream runtime or model ships here. [MIT license](LICENSE).

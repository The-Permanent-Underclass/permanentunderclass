# Permanent Underclass

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference, training, and compute.

A frontier MoE at 8-bit is about 1 TB of weights. Your laptop has 16 GB, so today you rent a GPU from someone who logs every token. Third option: slice the model across boxes people already have, check every piece, route over Tor so no single operator rebuilds your prompt, settle in Monero.

**Runs today:** the offline walkthrough, the memory planner, the latency budget. `python check.py` is green on Python 3.9 with no packages.
**Building next:** two hosts, one real layer cut, onion circuits for every hop.
**Not yet:** live network, real weights on volunteers, private dispatch, payouts. [Order of work](docs/roadmap.md)

## Why now

Three things in one week of December 2026:

- **Anthropic, Dec 18.** Next Opus blocks pretraining: tokenizers, architectures, optimizers, scaling, every model size. Internal models exempt. The assistant you'd ask about the optimizer gets worse exactly where the work is.
- **TRACE Act, Dec 9.** Uploaders show government ID. Downloaders hand over name, country, affiliation, verified email, phone. Platform keeps IP and timestamps. $50k a violation. "Just download it" becomes "log in".
- **The box stopped fitting.** 1 TB of weights against 16 GB of RAM. You're not short 7.9 GPUs, you're short all 8. Pooling is the only way one person runs the thing.

What that forces: no accounts anywhere, weights as content-addressed shards over onion, every claim checkable with stdlib Python, money in Monero. [Full version](WHY.md)

## Try it

```sh
python -m experiments.walkthrough   # three tracks, one refusal
python check.py                     # suite + markdown link check
python -m experiments.planner       # does it fit this fleet?
python -m experiments.budget        # is the schedule inside 600 s?
```

Expect index 2 for inference, weight 2 for training, sum 8 for compute, and a refusal when one piece is missing.

## Three workloads, one rule

| Track | One accepted step | First control |
| --- | --- | --- |
| [Inference](docs/tracks/inference.md) | one token, checked | six scores |
| [Training](docs/tracks/training.md) | one update, applied once | one weight |
| [Compute](docs/tracks/compute.md) | one bounded result | two partial sums |

The rule: **no operator runs the whole route.** Count what one person controls: nodes, roles (worker, checker, replacement), and the history across retries. Machines are cheap, operators are the unit. [How the minimum gets derived](docs/privacy.md)

## Where the work is

| You want | Start |
| --- | --- |
| a task, right now | [help wanted](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked) |
| the design | [architecture](docs/architecture.md), [contracts](docs/contracts.md), [decisions](docs/decisions.md) |
| to be useful in ten minutes | [CONTRIBUTING.md](CONTRIBUTING.md) |
| the words | [glossary](docs/glossary.md) |
| an agent working here | [AGENTS.md](AGENTS.md) |

[Charter](CHARTER.md) · [Roadmap](docs/roadmap.md) · [Security](SECURITY.md) · [Site](site/README.md) · [Conduct](CODE_OF_CONDUCT.md) · [Why](WHY.md)

Apache-2.0. Prior art: [EXO](docs/sources/exo.md), [Petals](docs/sources/petals.md), [dfin](docs/sources/dfin.md), [our earlier inference build](docs/sources/project.md).

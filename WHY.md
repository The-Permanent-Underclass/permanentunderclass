# Why now

Three things moved in one week of December 2026. Each one makes a pool of ordinary machines the cheap answer instead of a nice idea.

## 1. The weights don't fit a box you own

| Model shape | 4-bit weights | 8-bit / FP8 | Box that holds it |
| --- | ---: | ---: | --- |
| 30B dense | 16 GB | 32 GB | one laptop |
| 400B dense / 100B active MoE | 200 GB | 400 GB | 3 machines with 128 GB, or 6 with 64 GB |
| ~1T MoE, 256k vocab | 500 GB | 1 TB | the same, spread wider |

The third row is the target. It is also the row where a single consumer box is 8x short, not 2x short, so nobody fixes it by buying more RAM. KV cache at 128k context and 32k hidden width adds tens of GB on top, and the vocab projection alone is a 1 MiB vector of FP32 scores per sampled position. [Byte math](docs/contracts.md#costs-to-measure)

If the newest big model only runs on an 8-GPU node, then "open weights" is a download link, not access. The demo is one person on one laptop with 60% of the layers; 200 volunteers give it the rest.

## 2. Downloading will need a login

[TRACE Act](https://www.govinfo.gov/content/pkg/BILLS-119hr11301ih/xhtml/BILLS-119hr11301ih.html), introduced Dec 9 2026 by Gottheimer and Moolenaar. Platforms (Hugging Face, GitHub) register you before upload or download of a covered model:

- downloader: name, country, org affiliation, verified email, phone, payment info where applicable
- uploader: government ID; orgs give EIN and beneficial owners
- records: what, when, IP, model identity. Fines $50k a violation. Deletion two years after account last access.
- covered: models from foreign entities of concern, plus derivatives (fine-tune, distill, merge, quantize). Commerce sets the size threshold, updates yearly.

Hugging Face already gates plenty of weights behind a click-through that shares your username and email with the author. TRACE makes that the floor for everything big enough to matter.

So the network can't treat HF as a runtime dependency. Mirror the shards, content-address them, fetch over onion, no account in the path. Same reason the directory is signed by 7+ authorities: if one mirror gets a letter, the fetch still works.

## 3. The assistants are capped exactly where we work

[Anthropic's post](https://www.anthropic.com/news/expanding-safeguards-ai-research), Dec 18. From the next Opus the block hits **LLM pretraining: data, tokenizers, architectures, optimizers, scaling, all sizes**. Visible fallback to an older model. Training-side limits landed in Fable 5.2. Internal research models exempt. RL and kernels mostly still pass; more blocks promised.

Their reason is compute multipliers, and they're right about the shape of it: an optimizer tweak found once halves the chips for everyone. A network of 200 part-time CPUs planting 40B-parameter ablations is a compute-multiplier farm. That's the second thing we're building.

How that changes this repo:

- **the work has a numbers-first shape.** `python check.py` is the contract. A small local model can grade a diff if the diff carries its own expected output.
- **no "ask the frontier model" step.** Budgets and expected results are in files (`experiments/*.json`, fixtures), so a 32B replacement doesn't change the answer.
- **negative results, pre-registered.** Every trial says what would kill it before it runs. A refusal is a result and gets merged.

## What that means in code

| Pressure | Choice |
| --- | --- |
| no accounts, no hub call | shards by digest, fetch and distribute over onion |
| no central mirror | signed directory, 7 authorities, 5-of-7 in an epoch |
| no clearnet fallback | transport refuses without verified isolation (S1) |
| no shared wallet custodian | two independent 5-of-7 mints, issuer-local blind notes |
| a volunteer leaves | spare draw, replay from last decided prefix (S5) |

## What would prove us wrong

- TRACE dies in committee and HF stays anon on the big weights. Pooling is still worth it for speed and price, less for survival.
- A 1T MoE fits a 128 GB unified-memory box and decodes at 20 tok/s there. Then the laptop case gets easy and the pool becomes an option, not the only door.
- Opus unblocks pretraining, or the block is loose enough in practice. The "get help anyway" argument weakens, the distributed compute argument does not.

None of those changes the build order: one checked step, two hosts, onion, checkers, directory, money.

[Architecture](docs/architecture.md) · [Roadmap](docs/roadmap.md) · [Decisions](docs/decisions.md) · [Sources we borrow from](docs/sources/project.md)

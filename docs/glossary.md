# Glossary

One screen. If a word here is doing work in a doc, this is what it means.

| Term | Meaning |
| --- | --- |
| **operator** | One person or org with effective control: owns the box, runs the admin, keeps the records. Not the same as a node or a key. |
| **node** | One process on one machine. One operator can run fifty. |
| **route** | Everything a job touches: plan, workers, checkers, replacement, storage, settle. Privacy counts the route, not a hop. |
| **lineage** | One conversation or job plus every retry, repair and cold restart hanging off it. Draw limits and keep-sets are per lineage. |
| **attempt** | One admission of work: roster, budgets, counters. New socket = new attempt, even to the same worker. |
| **generation** | Which accepted state we're on. Advances when a replacement installs a new prefix; counters carry over. |
| **stage** | Contiguous layers owned by one worker (or one group). |
| **cut** | The tensor set crossing from one stage to the next, typed and sized in the plan. |
| **replica** | A full repeat of a stage. Two replicas that agree are your whole-stage check. |
| **group** | Related assignments one checker replays together (e.g. 6 rows across 2 CPUs). Sizes memory vs coordination. |
| **checked step** | One unit of work plus the evidence that makes it acceptable. Everything ends in a checked step. |
| **control** | The offline version with known answers. `experiments/walkthrough.py` runs three. |
| **fixture** | A small public JSON or synthetic input a test reads. Never real prompts. |
| **admission** | Local, pre-contact decision to send. Checks plan, epoch, roster, separation proof, budget, history. |
| **directory** | Signed record of who is eligible for which role in a period. 7+ authorities; epoch = a period range under one set. |
| **period / epoch** | Directory validity window / a fixed range of periods under one authority set. |
| **draw** | Weighted-random pick of a participant, without replacement, per lineage. Mutually declared families excluded. |
| **residual feasible weight** | Share of eligible weight still available when a draw happens. A fixed coalition must hold <=10% of it at every draw. |
| **family** | Group of nodes declared to share an operator or a host. Drawn or excluded as a unit. |
| **whole-stage** | Replicate the stage, compare openings. Numbers in `experiments/budget.py`. |
| **grouped** | Rows spread across CPUs, checked by fewer GPU/CPU replay slots. Cheaper, needs its own bound. |
| **issuer / mint** | What signs blind notes. Two independent 5-of-7 mints. Issuer-local windows, 2 awaiting finality. |
| **guardian** | Holds a share of a mint's recovery key. Independent of the issuer. |
| **protected execution** | Whatever keeps the operator's view from carrying the prompt. Not chosen yet. [Candidates](sources/privacy.md) |
| **G1-G9** | Guarantees, [charter](../CHARTER.md). Frozen. |
| **D01-D11** | Decisions, [record](decisions.md). Superseded ones stay. |
| **S1-S11** | Negative security tests, [SECURITY.md](../SECURITY.md). |
| **I / TR / C / Q / T / M / A / V / R / P / D / F** | Workstream tags in issues and [roadmap](roadmap.md). Prefix stays once assigned. |
| **600 s / 300 s** | G8: test patch in under 10 min on a task that takes a baseline model about 5. |
| **0.001 / 10% / 7 / 5-of-7 / 3-of-5** | Capture bound / weight share / authorities / epoch sigs / release sigs. Live in the charter, quoted here. |

[Back to README](../README.md)

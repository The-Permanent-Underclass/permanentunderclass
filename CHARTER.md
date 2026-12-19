# The goal

A person with an ordinary computer can use the exact open-weight model they selected through a local API, even if the publisher stops hosting it. Other people contribute bounded portions of computers they already own. No single serving machine holds the whole model, no participant can approve its own computation alone, and no operator is indispensable.

These are the fixed requirements for work in this repository. They follow the [published goals](https://permanentunderclass.me/technical/goals-and-limits) and the [recorded product decisions](docs/sources/project.md). Proposed tests and implementations may change. A contributor cannot change success by changing the test.

## What counts as success

| ID | Requirement | Evidence required before claiming it |
| --- | --- | --- |
| G1 | **Real consumer participation.** A four-core x86-64 machine with 8 GB of RAM and no discrete GPU can offer two cores and 2 GB total. No purchase, enclave, datacenter, special cable or separate accelerator is required of this contributor. | Enforce the cap and report exact bytes including guest overhead, runtime, weights, cache and buffers. Trace a nonempty, necessary CPU result from that host into a verified committed generation. Test install, limiting, restart, withdrawal and removal. |
| G2 | **Exact distributed model.** Primary computation runs on volunteer CPUs, including embedding, first and last blocks, normalization and output projection. The requester tokenizes, samples checked scores and renders locally. | Native publisher revisions and precision of Amazon Ergo-1.0 and Kimi K3.1 Pro, each split across machines. Match publisher behavior and the pinned arithmetic control. Show shards, coverage and no whole-model serving node. GLM-5.3 is a regression case. |
| G3 | **Address anonymity in both directions.** No account, clear peer IP, public lookup, stable requester identity or direct fallback. Every inter-machine product connection uses full Tor v3 onion circuits, including recovery, discovery, downloads and settlement. | Independent review and egress tests across the entire lifecycle. Fail before disclosure when isolation, Tor or pinned authentication cannot be established. |
| G4 | **Every accepted computation is checked.** Independent evaluators reproduce all required results and state transitions byte for byte. Default to qualified independent GPU replay of CPU groups. Independent qualified CPUs can cover unsupported paths. | Complete operator graph, independent inputs and weights, deterministic profiles, fault tests and a reviewed selection and collusion argument for the actual protocol. Missing, disputed or inconclusive work cannot advance. |
| G5 | **Bound the risk honestly.** At most 0.001 probability of complete capture anywhere in one conversation under a stated fixed-coalition assumption of at most 10% of remaining feasible selection weight at every draw. Count setup failures, replacements and cold retries. | Verify the implemented selector against its argument. Disclose the unobservable premise, lineage budget, effects of churn and limits before use. The whole-stage result does not certify grouped replay. |
| G6 | **No central dependency.** Replace any single participant, including the owner. At least seven independent directory authorities, owner at most one. Three of five independent release signatures. | Remove each operator and its dependencies in turn. A fresh user can verify a release, find shards, pay, run, repair and settle. Test expired, rolled-back and conflicting directories and releases. |
| G7 | **Private, bounded Monero settlement.** At least two independent usable five-of-seven mints. Pay in Monero only. Preserve issuer separation, blind notes, bounded prepayment and signed acceptance. | Independently review issuance, custody, private claims, reserves, recovery, legal readiness and grouped pricing. Demonstrate conservation and no double charge through retries. No live funds in research. |
| G8 | **Usable speed and recovery.** For each target model, deliver a correct tested patch in at most ten minutes on a fixed assignment normally taking about five. Include public Tor, checking, tools, retries and payment overhead. | Pair with an equivalent conventional run. Publish all trials, latency distribution, bytes, failures and total cost. Resume exactly when eligible spares, authenticated history and budgets remain. Stop safely otherwise. No token-rate proxy passes this gate. |

All eight apply together to a release. Every open-weight architecture remains in scope. Support is earned per revision and modality, including actual media tests for image and voice. Native model identities, task fixtures and acceptable determinism profiles must be frozen before measurement.

## Precisely what a user can rely on

A peer should learn no network address of another participant from the application connection. The person may still be identifiable. Entry workers can decode token IDs. Intermediate states and scores can expose content to workers and checkers. Timing, payment metadata and identifying text can link activity. A compromised endpoint or an observer of both ends can defeat the intended protection.

There is no demonstrated way in this design to keep arbitrary prompts secret from hostile compute owners. Restrict experiments to public data. If a request requires content confidentiality, refuse the remote operation. Show the exposure before the first request. The [security contract](SECURITY.md) specifies what fails closed.

## What can change

Layer boundaries, block schedules, runtimes, cache layouts, exact encodings and hardware assignments are engineering choices subject to evidence. An alternative return path that projects verified hidden states locally is a separately labeled experiment. The default requester holds no model weights.

Do not replace a necessary CPU contribution with seeding or dummy work. Do not count a fleet of virtual guests as independent homes. The historic 2,048-guest benchmark is a separate scale test. Its guest count is neither a route-size minimum nor a substitute for G1–G8.

If no design satisfies the requirements, publish the limiting assumption and stop that branch. Changes to the goal require a separate, explicit owner decision, preserved prior criteria, revised threat model and new acceptance evidence.

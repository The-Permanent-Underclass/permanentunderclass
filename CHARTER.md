# What success means

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference, training, and compute.

**The promise.** If a provider disappears, people should still be able to use powerful open models together. Donating spare capacity should never mean handing a stranger control of your computer. Asking for help should never mean handing a stranger your prompt.

This charter governs three parallel research tracks. It fixes outcomes while [the architecture](docs/architecture.md) fixes who is responsible for each decision. The mechanisms and their feasibility remain open. **No track is cleared for release.**

## Guarantees shared across workloads

### G1 · Existing hardware does useful work

A contributor with four x86-64 CPU cores, 8 GB of RAM and no dedicated GPU can offer two cores and 2 GB total. No purchase, specialized interconnect or hardware enclave is required. Measure peak bytes including runtime, guest overhead, weights, caches and buffers. Show a necessary result from that machine in an accepted job, plus install, limits, restart, withdrawal and removal. Seeding and idle capacity alone do not count.

### G3 · Network addresses stay hidden from peers

Use full Tor v3 onion circuits for every inter-machine product connection, including setup, distribution, repair and payment. No account, stable requester identity, direct fallback or public peer lookup. Audit every permitted connection. Refuse on loss of isolation or authentication. Tor has [known limits](SECURITY.md), including correlation by an observer of both ends.

### G9 · One operator cannot reconstruct the prompt

One remote operator must be unable to reconstruct the original prompt from **everything they can observe together**. Count all machines, roles, saved copies, conversations in scope, retries and replacements under their control. Protect derived data too. There is no consent switch to weaken this rule, no prompt reuse for training and no reclassification through a compute job.

A single remote operator may never run the whole route. Derive the minimum independent operator count for each approved protocol and verify that the actual assignment satisfies its rules. Extra identities and machines prove nothing about ownership. Unknown thresholds or unverified separation block dispatch. [The privacy specification](docs/privacy.md) explains the unmet proof and admission requirements.

### G4 · Check every accepted result

Derive the required operations and state changes independently of the worker. Require complete coverage and independent byte-exact replay of logical results and state under an approved arithmetic profile. Qualified independent GPUs normally check groups of CPU assignments. Qualified CPUs can take over to the same standard. A checker must meet G9. Missing, disputed or inconclusive work cannot advance.

### G5 · State the limits of the integrity claim

Across an entire conversation, training run or compute job, bound the probability that a fixed coalition can dictate **any required result or state transition** through complete capture to at most 0.001. Assume the coalition holds at most 10% of residual feasible selection weight at every draw. Count every dependency, failed setup, repair and retry together. Disclose this unobservable assumption. Require a reviewed argument for the actual selector, workload and checker arrangement.

The [earlier bound](experiments/README.md) applies only to replicated whole stages. It proves neither grouped verification nor confidentiality. G9 allows no probability of prompt reconstruction to be traded for speed.

### G6 · No indispensable operator

Remove any one operator, including the project owner, and all of their infrastructure. A new user must still be able to verify a release, find work, pay, run, repair and settle. Require at least seven independent directory authorities with the owner running at most one. Require three of five independent release signatures.

### G7 · Bound spending and custody

Use Monero only for paid work, with at least two independent usable five-of-seven mints. Keep issuer-local blind notes, bounded prepayment, signed acceptance, private claims and refunds. Require independent review of custody, recovery, reserves, liabilities, legal readiness and pricing for each workload. No live funds in research.

## Inference acceptance tests

### G2 · Run the exact distributed model

Evaluate the native publisher revisions and precision of Amazon Ergo-1.0 and Kimi K3.1 Pro, each split across ordinary machines. No serving node holds a whole model. GLM-5.3 is a regression case. Other open-weight architectures and modalities qualify separately on their actual inputs and outputs.

The target keeps primary model arithmetic on volunteer CPUs, including both boundaries, and keeps the text requester weight-free. The requester tokenizes and samples locally. Remote arithmetic must operate on protected representations. The older readable token and score path is restricted to public controls. If private execution needs different placement, record the conflict and seek a separate decision. Never substitute a smaller model, weaker arithmetic or readable data to pass.

### G8 · Finish useful work and survive departures

For each target model, produce a correct tested patch within ten minutes on a frozen coding assignment normally taking about five minutes. Include prompt protection, public Tor, independent verification, tools, retries and payment overhead. Report every paired trial, cost and failure. Resume exactly when authorized history, qualifying replacements and budgets remain. Otherwise stop safely.

## Training and compute acceptance tests

[Training](docs/tracks/training.md) starts with one reproducible update. [Compute](docs/tracks/compute.md) starts with a bounded operation and no uploaded executables. Both must meet the shared guarantees and define their own correctness, isolation, recovery and performance tests before release. Inference benchmarks grant neither track credit. An example or successful pilot cannot authorize a live network.

## Change control

The [previous product decisions](docs/sources/project.md) established the original inference targets. This revision adds training, general compute, mandatory prompt privacy and operator separation. The [decision record](docs/decisions.md) preserves the change. A change to the mission, a guarantee or its acceptance bar needs a separate owner decision. If the goals prove incompatible, publish the constraint and hold release.

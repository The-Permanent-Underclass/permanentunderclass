# Security and reporting

**No release is approved.** Use only public synthetic fixtures. Keep private prompts, real datasets, untrusted executables, credentials, participant addresses, captures, live tickets, keys and wallet data out of issues, commits, CI and diagnostics.

**Report privately.** Use the private channel through which the owner gave you access. If you have no such channel, ask the owner for a confidential contact using only a request for contact. The [project site](https://permanentunderclass.me/) lists a support address. Do not send sensitive details to an unverified mailbox. A private repository issue can be read by every collaborator.

## Three claims need three kinds of evidence

| Claim | Required evidence |
| --- | --- |
| Address anonymity · G3 | Verify full onion circuits, peer authentication and isolation through normal operation, failure and recovery. |
| Correctness · G4 and G5 | Verify exact independent work and state, and bound collusion for the actual selection and repair rules. |
| Prompt confidentiality · G9 | Prove protection against the complete view of any single operator. Enforce the required separation without identifying participants. |

A malicious operator may keep every observation, run many nodes, act as a worker and a checker, join a later attempt or trigger failures. Check the union of all its views as required by [the privacy specification](docs/privacy.md). Never rely on machine counts, honest deletion, location guesses or pseudonymous keys as proof of separate control.

Until the minimum safe roster and its enforcement are established, refuse private requests locally before any request-triggered network activity or payment. No fallback to public tests. No exception for prompts described as harmless.

## What needs protection

| Observer | What a readable prototype might expose | Release requirement |
| --- | --- | --- |
| Entry or output worker | Token IDs, scores and likely text | No decodable inputs or answers. The client alone receives the private result. |
| Interior worker, combiner or checker | Activations, selected experts, cache and recovery history | Independently check the work under the approved privacy protocol. No plaintext replay at a remote verifier. |
| Training or compute worker | Examples, gradients, checkpoint changes, payloads and effects | Prove the permitted view per workload. Never accept a prompt relabeled as another job. |
| Directory or mirror | Listing requests, selected shards and timing | No personalized directory, prompt-dependent leak or ordered route. |
| Mint or guardian | Amounts, ticket relationships and timing | No model data, ordered route or billing channel that defeats the privacy proof. |
| ISP, guard or observer of both ends | Network timing and volume | Disclose the limits of Tor. Correlation or compromised endpoints may identify a person. |

Remote owners can observe ordinary local memory. [Activations can reveal prompts](https://arxiv.org/abs/2503.09022). An exposed prompt is a failure even when every arithmetic check passes.

## Transport and endpoint rules

- All connections between machines use [Tor v3 onion services](https://spec.torproject.org/rend-spec/index.html), including enrollment, shard fetch, authority traffic, checking, backups between participants, repair, payment and updates. No direct switches, IP literals as peer destinations, external DNS, NAT traversal, multicast, single-hop services, automatic LAN discovery or relays reading model state. Even machines under one operator follow this rule.
- The requester makes outbound onion connections only. Bind its local API to loopback, authenticate local callers with a local capability, check `Host` and `Origin` and reject cross-origin browser access. Keep tool credentials outside the inference process. Require sandboxed, separately authorized tool execution. Deny tool network access and prevent export of private material.
- Only the transport process may reach a trusted local Tor interface on numeric loopback. Constrain inference processes to local IPC and read-only verified shards. Preserve guards across restarts. At each local endpoint require [Vanguards-Lite or stronger](https://spec.torproject.org/vanguards-spec/index.html), full circuits on both sides and fresh stream isolation per connection. Refuse to transmit if the local configuration cannot be verified. Test both endpoints and stream isolation on controlled machines, including repair. A requester cannot attest a hostile peer’s local Tor configuration.
- Inside Tor require mutually authenticated TLS 1.3 pinned to the expected Ed25519 identities. Use fresh assignment keys, neighbor-specific labels and separate sessions for discovery, downloads, purchase, reservation and payouts. Authenticate model, attempt, direction, position and cache base. Validate lengths, tensor shapes, quotas, deadlines and allowed transitions before allocation.
- Logs and diagnostics contain no prompts, answers, tensors, wallets, signed tickets, peer lists, route IDs or precise timing traces. Keep worker model histories volatile and erase them on retirement. Persist only the required encrypted financial recovery evidence separately. No persistent general chat log. Encrypt the minimum requester recovery journal, persist counters before dispatch and decisions before release, then erase content-bearing recovery data when safe. Retire uncertain state on rollback. A hostile operator can retain its inputs regardless of policy.

## Selection and integrity

Accept at most one certified directory per period. An epoch covers a fixed range of periods under one authority set. With N ≥ 7 authorities and two tolerated faults, require `floor((N + 2) / 2) + 1` distinct final signatures (five of seven), plus at least three supporting ballots per exact record. Persist the highest accepted period. Reject rollback, equivocation, expired records, overlapping or missing handoffs and old signers after rotation. See the [directory design](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/directory.md). A directory certificate attests eligibility only. Check authenticated shards, expected schema, ownership, residency and the exact bytes actually mapped before computing.

1. Freeze the plan, supported arithmetic classes, issuer rules, draw caps, budgets and disclosure before sampling. Choose the first feasible funded issuer in canonical key order subject to explicit issuer restrictions. Keep the issuer and arithmetic class fixed during repair. Switching issuer requires a budgeted cold route. Evaluate all required stage coverage and spare capacity under the approved policy.
2. For **whole-stage** draws, exclude previously sampled IDs throughout the lineage, even failed setups. Choose a feasible determinism class in proportion to total feasible weight and an eligible ID within that class in proportion to positive certified weight. Use unbiased cryptographic integer sampling without replacement. Recompute mutually declared family components and exclude retained and newly chosen families. Test exact completion feasibility after each candidate. Abort on search exhaustion. Use the [specified class and integer-weight rule](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/anonymity.md). No private ranking, location inference, preferred hardware, fastest response or retry shopping.
3. Recheck all feasible pools against the frozen absolute adversary-weight ceilings before every draw or changed membership. Never discard an inconvenient class to pass. A fixed coalition must hold at most 10% of residual feasible weight for every draw. Ownership is unobservable. Keep the route across matching turns within its lifetime. Preserve caps through reconnects, replacement, issuer changes and cold retries.
4. Verify independent signed pledges before any whole-stage openings, then compare all authorized outputs and evidence. Correctness assumes bit-identical honest evaluators and at least one honest replica in every stage. A captured stage can agree on a wrong answer. A malicious participant can stall progress. The [bound](experiments/README.md) applies from first draw to the entire lineage. It gives no guarantee conditioned on selecting a surviving route after seeing outcomes.
5. For **grouped execution**, derive expected dependencies independently, authenticate inputs and histories, require exact coverage and independent replay before use. A worker and checker controlled by one party can agree on a lie. Require a new reviewed selection argument covering this event, reused checkers, correlated assignments, reducers, omissions, adaptive failures, repairs and operator churn. Keep grouped release disabled until this exists. Never count machine IDs, virtual guests or colocated processes as proof of independence.

## Settlement and release

Use [bounded issuer-local windows](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/money.md), with no more than two awaiting finality. Quote the full replicated cost before reserving funds. Charge the project fee once at purchase, 1.00% rounded up to the atomic unit, and disclose the buyer's separate network fee. No worker bond, free serving credits or idle subsidy. Do not transfer whole-stage rates to grouped replay without a reviewed allocation rule.

Bind each ticket and cumulative acceptance to authorized work in its attempt. The payer saves a decision before signing cumulative acceptance for each ticket. The worker saves its financial evidence before acknowledging installation. Settlement cannot choose or roll back a token, checkpoint or result. Settle already accepted prefixes independently of payer availability. Delivery can precede a signature, leaving bounded unsigned work. Bound that exposure across attempts. Require independent review of private claims, double-spend prevention, refunds, lost keys, guardian separation, customer liabilities and reserves. Do not implement custom cryptography in a benchmark. No production money, custody or rollout before independent review and written legal clearance.

Use reproducible builds, audited dependencies, a pinned native toolchain and three of five independent release signatures. Reject rollbacks and compromised signers under the published recovery policy. Exercise loss of each organization and all its infrastructure together. Before any public release review repository history, access, licenses, privacy and automation. Never run untrusted changes on personal or production runners.

## Minimum negative tests

| ID | Inject in an isolated fixture | Required observation |
| --- | --- | --- |
| S1 | Missing proxy, DNS trap, wrong key, circuit isolation loss or unverified guards during each phase | Stop. No direct attempt, peer DNS, alternate transport or content leak. |
| S2 | Oversized frame, expired plan, changed shard after validation, unsupported model script | Bounded rejection before unsafe parsing or execution. No implicit download. |
| S3 | One-bit change, missing branch, overlapping rows, changed expert list, wrong cache or one late receipt | No downstream acceptance, sampling, installation or payment for the invalid result. |
| S4 | Duplicate identity, family overlap, exhausted feasible pool, cheap fabricated speed or repeated failed setup | Deterministic exclusions, immutable draw budget and refusal at the cap. |
| S5 | Required stream drops before or after commit, same worker reconnects, lost acknowledgement, stale restart or missing payer | A dropped stream closes the attempt. Reconcile any prior decision first. Resume work in a fresh attempt from the exact committed state when authorized history, spares and budgets suffice. Otherwise stop. No duplicate issuance, payment, output or new spending authority. |
| S6 | Synthetic canary prompt, key and route markers during cancellation and restart | Zero markers in diagnostics, telemetry or crash artifacts. Release reservations and sockets. |
| S7 | Remove an entire authority, issuer, owner or largest contributor in turn | Demonstrate a fresh end-to-end workflow with remaining independent infrastructure or block release. |
| S8 | One person controls multiple workers, checkers and a replacement, or operator independence is unknown | Combine all observations through every attempt and linked job. Reject an unqualified assignment before disclosure. A new key cannot reset the history. |
| S9 | Unclassified input, private prompt, prompt-derived training record or an attempted downgrade to a public fixture | Refuse locally. No input-dependent request, logging, telemetry, fallback, reservation or charge. |
| S10 | Duplicate update, stale checkpoint, executable payload, oversized job or unsupported operation | No checkpoint advance, unauthorized effect, unbounded allocation or duplicate payout. |
| S11 | Two individually limited jobs expose complementary pieces to the same controller, including after a restart or change of keys | Reject before the second disclosure. Lost evidence of earlier exposure also blocks admission. No whole route may be covered by one operator, including via checker replay. |

Repeat under every supported hardware profile. Require independent human review of the implementation and its assumptions. A test's failure to observe a leak is not a proof of anonymity.

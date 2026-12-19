# Security contract

No release is approved. Use public fixtures and disposable local state only. The following is a review checklist for proposed implementations. Passing local arithmetic tests establishes none of these protections.

**Reporting.** Send a minimal private report to the repository owner through an established private channel. If no channel is established, request one without disclosing details. Never file secrets, captures, real conversations, addresses, keys, wallets or participant information in issues, CI or commits.

## What each party can see

| Observer | Exposure even when the design works | Required limit |
| --- | --- | --- |
| Entry worker or its checker | Decodable token IDs, including generated context | No requester address, durable client identity or unrelated task metadata |
| Intermediate worker, aggregator or checker | Activations, positions, timing and sparse choices may reveal content | Only the prescribed dependencies and neighbor instructions |
| Return worker | Scores can reveal likely text | No downstream tool credentials or authority to act |
| Directory and mirror | Requests for public listings or shards and their timing | No assigned route or prompt, no personalized client directory |
| Mint and guardians | Amounts, reservations, ticket relationships and settlement times | No model state, plaintext prompt or ordered route |
| ISP, guard or two-ended observer | Tor use, timing and volume. Correlation can identify a user or operator. | No promise against observation at both ends, compromised devices or self-identifying text |

[Prompt inversion research](https://arxiv.org/abs/2503.09022) demonstrates why activations are sensitive. More replicas also expose data to more machines. Encrypted transport, local head and tail, weight hashes and signed receipts do not hide computation from its owner. Never offer a confidential mode on this evidence.

## Transport and endpoint rules

- All connections between machines use [Tor v3 onion services](https://spec.torproject.org/rend-spec/index.html), including enrollment, shard fetch, authority traffic, checking, backups between participants, repair, payment and updates. No direct switches, IP literals as peer destinations, external DNS, NAT traversal, multicast, single-hop services, automatic LAN discovery or relays reading model state. Even machines under one operator follow this rule.
- The requester makes outbound onion connections only. Bind its local API to loopback, authenticate local callers with a local capability, check `Host` and `Origin` and reject cross-origin browser access. Keep tool credentials outside the inference process. Require sandboxed, separately authorized tool execution.
- Only the transport process may reach a trusted local Tor interface on numeric loopback. Constrain inference processes to local IPC and read-only verified shards. Preserve guards across restarts. At each local endpoint require [Vanguards-Lite or stronger](https://spec.torproject.org/vanguards-spec/index.html), full circuits on both sides and fresh stream isolation per connection. Refuse to transmit if the local configuration cannot be verified. Test both endpoints and stream isolation on controlled machines, including repair. A requester cannot attest a hostile peer’s local Tor configuration.
- Inside Tor require mutually authenticated TLS 1.3 pinned to the expected Ed25519 identities. Use fresh assignment keys, neighbor-specific labels and separate sessions for discovery, downloads, purchase, reservation and payouts. Authenticate model, attempt, direction, position and cache base. Validate lengths, tensor shapes, quotas, deadlines and allowed transitions before allocation.
- Logs and diagnostics contain no prompts, answers, tensors, wallets, signed tickets, peer lists, route IDs or precise timing traces. Keep worker histories volatile and erase on retirement. No persistent general chat log. Encrypt the minimum requester recovery journal, persist counters before dispatch and decisions before release, then erase content-bearing recovery data when safe. Retire uncertain state on rollback. A hostile operator can retain its inputs regardless of policy.

## Selection and integrity

Use one certified directory per epoch. With seven authorities require five distinct valid signatures and at least three supporting ballots for each exact record. Reject equivocation, stale epochs, invalid membership transitions and expired records. A directory certificate attests eligibility only. Check authenticated shards, expected schema, ownership, residency and the exact bytes actually mapped before computing.

1. Freeze the plan, supported arithmetic classes, issuer rules, draw caps, budgets and disclosure before sampling. Choose the first feasible funded issuer in canonical key order subject to explicit issuer restrictions. Keep the issuer and arithmetic class fixed during repair. Switching issuer requires a budgeted cold route. Evaluate all required stage coverage and spare capacity under the approved policy.
2. For **whole-stage** draws, exclude previously sampled IDs throughout the lineage, even failed setups. Choose a feasible determinism class in proportion to total feasible weight and an eligible ID within that class in proportion to positive certified weight. Use unbiased cryptographic integer sampling without replacement. Recompute mutually declared family components and exclude retained and newly chosen families. Test exact completion feasibility after each candidate. Abort on search exhaustion. Use the [specified class and integer-weight rule](https://permanentunderclass.me/technical/anonymity). No private ranking, location inference, preferred hardware, fastest response or retry shopping.
3. Recheck all feasible pools against the frozen absolute adversary-weight ceilings before every draw or changed membership. Never discard an inconvenient class to pass. A fixed coalition must hold at most 10% of residual feasible weight for every draw. Ownership is unobservable. Keep the route across matching turns within its lifetime. Preserve caps through reconnects, replacement, issuer changes and cold retries.
4. Verify independent signed pledges before any whole-stage openings, then compare all authorized outputs and evidence. Correctness assumes bit-identical honest evaluators and at least one honest replica in every stage. A captured stage can agree on a wrong answer. A malicious participant can stall progress. The [bound](experiments/README.md) applies from first draw to the entire lineage. It gives no guarantee conditioned on selecting a surviving route after seeing outcomes.
5. For **grouped execution**, derive expected dependencies independently, authenticate inputs and histories, require exact coverage and independent replay before use. A worker and checker controlled by one party can agree on a lie. Require a new reviewed selection argument covering this event, reused checkers, correlated assignments, reducers, omissions, adaptive failures, repairs and operator churn. Keep grouped release disabled until this exists. Never count machine IDs, virtual guests or colocated processes as proof of independence.

## Settlement and release

Use [bounded issuer-local windows](https://permanentunderclass.me/technical/money), with no more than two awaiting finality. Quote the full replicated cost before reserving funds. Charge the project fee once at purchase, 1.00% rounded up to the atomic unit, and disclose the buyer's separate network fee. No worker bond, free serving credits or idle subsidy. Do not transfer whole-stage rates to grouped replay without a reviewed allocation rule.

Bind each ticket and cumulative acceptance to authorized work in its attempt. Settle already accepted prefixes independently of payer availability. Delivery can precede a signature, leaving bounded unsigned work. Bound that exposure across attempts. Require independent review of private claims, double-spend prevention, refunds, lost keys, guardian separation, customer liabilities and reserves. Do not implement custom cryptography in a benchmark. No production money, custody or rollout before independent review and written legal clearance.

Use reproducible builds, audited dependencies, a pinned native toolchain and three of five independent release signatures. Reject rollbacks and compromised signers under the published recovery policy. Exercise loss of each organization and all its infrastructure together. Before any public release review repository history, access, licenses, privacy and automation. Never run untrusted changes on personal or production runners.

## Minimum negative tests

| ID | Inject in an isolated fixture | Required observation |
| --- | --- | --- |
| S1 | Missing proxy, DNS trap, wrong key, circuit isolation loss or unverified guards during each phase | Stop. No direct attempt, peer DNS, alternate transport or content leak. |
| S2 | Oversized frame, expired plan, changed shard after validation, unsupported model script | Bounded rejection before unsafe parsing or execution. No implicit download. |
| S3 | One-bit change, missing branch, overlapping rows, changed expert list, wrong cache or one late receipt | No downstream acceptance, sampling, installation or payment for the invalid result. |
| S4 | Duplicate identity, family overlap, exhausted feasible pool, cheap fabricated speed or repeated failed setup | Deterministic exclusions, immutable draw budget and refusal at the cap. |
| S5 | Disconnect before and after commit, lost acknowledgement, restart from stale state, payer disappearance | Resume from the exact committed prefix when authorized history, spares and budgets suffice. Otherwise stop. No duplicate issuance, payment, output or new spending authority. |
| S6 | Synthetic canary prompt, key and route markers during cancellation and restart | Zero markers in diagnostics, telemetry or crash artifacts. Release reservations and sockets. |
| S7 | Remove an entire authority, issuer, owner or largest contributor in turn | Demonstrate a fresh end-to-end workflow with remaining independent infrastructure or block release. |

Repeat under every supported hardware profile. Require independent human review of the implementation and its assumptions. A test's failure to observe a leak is not a proof of anonymity.

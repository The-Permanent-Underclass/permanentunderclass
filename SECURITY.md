# Security

Report privately first: click **Report a vulnerability** on the Security tab (once enabled) or mail `support@permanentunderclass.me` with subject `report` and no details, and we open a channel. Never put prompt contents, keys, wallets, captures or real routes in an issue, a commit, CI or a pasted log. Public fixtures or it didn't happen.

## Three claims, three kinds of evidence

| Claim | Evidence it needs |
| --- | --- |
| Address anonymity (G3) | onion circuit + pinned Ed25519 + stream isolation, walked through normal op, failure, recovery |
| Correctness (G4, G5) | independent replay byte-exact, plus the capture number for *this* selector + repair rule |
| Prompt privacy (G9) | same-distribution view for one operator across every role, retry and saved copy |

Model an attacker who keeps everything, runs 50 nodes, plays worker + checker + replacement, and can force a drop. Union the views. Machine counts, deleted caches, IP geography and pseudonymous keys prove nothing about who owns what. Until the minimum roster and its enforcement exist, the client refuses private work locally, before a socket opens, with no fallback to the public path.

## Who sees what

| Observer | Readable prototype leaks | Release needs |
| --- | --- | --- |
| entry / output worker | token ids, logits, so the text | no decodable input or answer; client only gets the result |
| middle worker, combiner, checker | activations, selected experts, cache + replay history | protected replay; no plaintext at a remote verifier |
| training / compute worker | examples, grads, checkpoint delta, payload | per-workload view proof; a prompt renamed "compute" is still a prompt |
| directory / mirror | who asked, which shards, when | no per-request listing, no prompt-shaped fetch pattern |
| mint / guardian | amounts, ticket links, timing | no model data, no ordered route leaking through billing |
| ISP / guard / both-ends eyeball | timing + volume | say the Tor limit out loud: correlation or a pawned endpoint fingers the person |

Middle-activation leak is real and cheap to demo: [2503.09022](https://arxiv.org/abs/2503.09022). All checks green + readable prompt = fail.

## Transport

- Every hop is a v3 onion circuit: enroll, shard fetch, directory, checker, backup, repair, pay, update. No direct dial, no IP literal as peer dst, no external DNS, no NAT trick, no LAN mDNS, no reading relay. Two boxes on your own desk: still onion.
- Client dials out only. Local API on loopback + local capability token, check `Host`/`Origin`, reject cross-origin browser. Tools get their own sandbox and their own grant; no creds inside the inference proc; no net for tools.
- One process touches the local Tor SOCKS port on numeric loopback. Workers get IPC + read-only shards. Vanguards-Lite or better each side, full circuits both sides, fresh stream isolation per connection, refuse if config won't verify. A requester can't attest the peer's guards, so test both on machines you own.
- Inside Tor: mutually pinned TLS 1.3, per-assignment keys, per-session labels (discovery, download, buy, reserve, payout), bind model + attempt + direction + position + cache base. Check lengths, shapes, quotas, deadlines, allowed transitions *before* allocating.
- Logs carry counts and codes, no payloads/wallets/tickets/peers/route ids/tight timings. Worker history is volatile, dies on retirement. Only the encrypted payout journal persists, separately. Requester keeps a minimal decision journal, counters written before dispatch, decisions before reveal.

## Selection

One certified directory per period; epoch = fixed period range under one authority set. N>=7, tolerate 2 faults: `floor((N+2)/2)+1` final sigs = 5-of-7, plus >=3 ballots per exact record. Persist highest accepted period, reject rollback, equivocation, expiry, overlapping/missing handoff, retired signers. Certificate = eligibility only. Still check the shard bytes you mapped.

1. **Freeze** before sampling: plan, arithmetic classes, issuer, draw cap, budget, disclosure.
2. **Draw** per lineage, exclude seen ids forever (failed setups too). Class by feasible weight, id by certified weight, unbiased crypto integer, no replacement, recompute declared families, test completion feasibility after each pick, abort on exhaustion.
3. **Recheck** residual pools vs absolute ceilings before every draw or membership change. Fixed coalition <=10% residual feasible weight. Never drop an "inconvenient" class.
4. **Whole-stage**: signed pledges before openings, all outputs + evidence compared. Bound = `min(1, S*C(D,R)*0.1^R)`; applies retries whole lineage; says nothing about "we picked the route that survived".
5. **Grouped**: independent expected graph, authenticate history, full coverage, independent replay. Worker+checker under one owner can agree on a lie: needs its own reviewed selection argument before release. Counters != independence.

## Money and release

Blind issuer-local windows, <=2 awaiting finality. Quote replicated cost first. Fee 1.00% once at purchase, rounded up to the atomic unit, buyer's tx fee disclosed separately. No bond, no free credits, no idle subsidy. Whole-stage rates don't transfer to grouped replay without an allocation rule.

Tickets bind to attempt-scoped acceptance; payer journals the decision before signing cumulative acceptance; worker persists before ack. Settlement can't rewind a token/checkpoint/result, and settles accepted prefixes with the payer offline. Delivery may precede signature: bounded unsigned exposure, counted across attempts. Independent review for claims, double-spend, refunds, lost keys, guardian split, reserves, liabilities. No bespoke crypto in a benchmark. No real money before review + legal read.

Release: reproducible build, pinned toolchain, audited deps, 3-of-5 sigs, rollback rejected, S7 exercised per org. Untrusted PRs never touch a personal runner.

## Negative tests

| ID | Inject | Must see |
| --- | --- | --- |
| S1 | dead proxy, DNS trap, wrong key, isolation drop, unverifiable guards, any phase | stop; zero direct / DNS / fallback / leak |
| S2 | oversize frame, expired plan, shard changed after validate, bad script | bounded reject before parse/exec, no implicit download |
| S3 | one flipped bit, missing branch, overlapping rows, wrong expert list, stale cache, late receipt | nothing downstream accepts, samples, installs or pays |
| S4 | dup id, family overlap, exhausted pool, fake speed, repeated setup fail | deterministic exclusion, immutable draw budget, refuse at cap |
| S5 | stream dies pre/post commit, same worker reconnects, lost ack, stale restart, payer gone | attempt closes, reconcile first, resume fresh attempt from exact committed state or stop; no double issue/pay/authorize |
| S6 | canary prompt + key + route markers through cancel/restart | zero markers in logs, telemetry, crash dumps; sockets + reservations freed |
| S7 | delete an authority, a mint, the owner, the biggest contributor | fresh end-to-end by hand or release stays shut |
| S8 | one person = 2 workers + checker + replacement; ownership unknown | union over attempts + linked jobs; reject before reveal; new key doesn't reset |
| S9 | unclassified input, private prompt, prompt-derived training record, "it's really a public fixture" | local refuse, zero request-shaped activity: no log, no telemetry, no reserve, no charge |
| S10 | dup update, old checkpoint, executable payload, huge job, unsupported op | no advance, no effect, no unbounded alloc, no double pay |
| S11 | two small allowed jobs hand one controller complementary halves (incl. after restart/rekey) | reject before second disclosure; lost history blocks too |

Run each on every hardware profile you claim. Failing to see a leak isn't anonymity; a human has to read the union.

[Privacy spec](docs/privacy.md) · [Decisions](docs/decisions.md) · [Money/open blockers](docs/decisions.md#open-blockers)

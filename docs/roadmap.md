# Roadmap

Seven gates, each with a demo that either runs or doesn't. Nothing here needs a GPU, a secret, a real prompt or a funded wallet; where it does, it says so. Issues carry the work, this page carries the order.

Phases stack: **each one ends with a command that passes**. Dates are deliberately absent; the gates are the clock.

## Phase 0: the fixture is honest

| Work | Ship | Passes when |
| --- | --- | --- |
| [I1](tracks/inference.md) | 6-row projection replay, typed state, 1 bad byte that keeps the argmax | expected scores + refusal both printed |
| [TR1](tracks/training.md) | 1 weight, 2 examples, ordered update, restart | replay from parent gives same weight, dup rejected |
| [C1](tracks/compute.md) | 1 op, 2 ranges, receipt | missing range refused even when it sums to 0 |
| [Q1](privacy.md) | view table: who sees what across roles + retries | one row per (role, retry) with a verdict |
| [T1](../experiments/transport.md) | virtual clock, wire sizes, critical path | 17 crossings / 1,700 ms @ 8 stages, and the grouped graph |
| M1 | planner on unequal layers, bad cuts, small box | exit 1 on infeasible, exit 2 on garbage, 0 on the 12-box layout |
| A1 | capture math for the selector actually used | 0.008 / 0.00048 / 0.02016 reproduce from inputs |

Gate 0 = `python check.py` + a review file per row. No release claims.

## Phase 1: one real cut, one box each

V1 strips dfin's range executor out of the network layer; V2 makes a two-process CPU group with a third process replaying it independently. M2 swaps in a real target's first 8 layers and checks the cut bytes.

Done when: host A holds layers 0-3, host B holds 4-7, client holds embed + head, cache anchors match a single-process reference, and one flipped bit in B's reply stops turn N+1. Issue tags: `I1a/I1b`, `M1a/M1b`, `V1`, `V2`, `M2`.

## Phase 2: onion or nothing

T2 moves one role at a time onto its own host with a dedicated Tor. No direct-mode code in the binary. Re-run T1's byte + timing tables on the wire.

Done when: S1 passes on each role, `p50` per step is measured on onion rather than computed, and the planner picks cuts from the measured boundary cost instead of the 100 ms guess. `T1a/T1b`, `T2`.

## Phase 3: directory + draws

A2 freezes one signed test directory: 7 authorities, 5-of-7, rollback/equivocation rejected, family-aware draws, exhaust-refuse. Client admission lands (L1) with a local API and refusal-before-egress.

Done when: S4 + S8 + S9 pass, two clients drawing the same seed pick the same roster, and a node that fakes its speed doesn't move a draw.

## Phase 4: survive a drop

R1: provisional/decided/installed, fake tickets, kill each role at each edge. Verify the continuation is byte-identical or it stops.

Done when: S5 + S11 pass, including client crash between commit and install, and a rekeyed replacement can't reclaim the old attempt.

## Phase 5: Q2, the part that isn't solved

Pick one protected-arithmetic candidate from [sources/privacy](sources/privacy.md) and measure it on one fixed 6-row op: bytes, rounds, setup, peak RSS, view. It either clears G9's same-distribution test with a minimum roster attached, or it's recorded as dead.

Done when: the view table from Q1 has numbers under it, and the admission rule can say "this roster, this N, this proof". Until then private dispatch stays off.

## Phase 6: paid, then a field trial

P1 accounting on zero-value tickets next to R1; P2 blind windows on a private chain; D1 reproducible build + onion mirrors + 3-of-5; F1 the G8 clock: public Tor, both targets, 3-of-5 tools, <=600 s patch on a ~300 s task.

Done when: S7 (delete an org) passes end to end, the F1 table reports cold start separately, and G2's two target revisions both run split. [F1 reporting rule](#f1-reporting-rule).

## Parallel tracks

Training (TR2 round, TR3 real model) and compute (C2 sandbox) follow the same phase order on their own graphs and borrow nothing from inference benchmarks except the phase shape.

## F1 reporting rule

Pre-register before timing: public repo at a commit, issue text, tool perms, test cmd, model revisions, decode policy, run count, timeout, stop rule. Same grader for paired control + distributed.

Report every pair, per model: time, outcome (ok / wrong / timeout / refused), and the failure. Pass = verified correct patch <= 600 s against a ~300 s baseline. Freeze what "~300" means, n, and repeats before the first run. One fast run is an anecdote.

[Charter](../CHARTER.md) · [Decisions](decisions.md) · [Contracts](contracts.md) · [Issues](https://github.com/ethan03805/permanentunderclass-network/issues)

# Offline experiments

Python 3.9+, stdlib only, run from the repo root (`py -3` on Windows).

```sh
python check.py                # suite + link/anchor/mission checks
python -m experiments.walkthrough
python -m experiments.planner  # experiments/placement.json
python -m experiments.budget   # experiments/routes.json
```

Deterministic, no traffic, no weights. Your own inputs go in `local/` (ignored). Both calculators read through [fixtures.py](fixtures.py): UTF-8 JSON <= 128 KiB, unique keys, nope for NaN/Infinity, and each validates its own schema.

## Walkthrough

| Track | Seed | Answer |
| --- | --- | --- |
| [Inference](../docs/tracks/inference.md) | A `[2,-1]`, B `[3,1,3,-4]` | argmax 2, first tie |
| [Training](../docs/tracks/training.md) | grads -2, -4, lr 1/3 | w 1 -> 2 |
| [Compute](../docs/tracks/compute.md) | 2 and 6 | 8 |
| Failure | drop B | refuse |

Roles are labels in one process: no keys, no durable state, no transport. That's what Q1/Q2 are for.

## Does it fit

`python -m experiments.planner experiments/placement.json`. Eight layers, legal cuts, per-copy = weights + KV*ctx + workspace; `fleet` is a `{MiB: count}` histogram (no ids/telemetry).

The shipped fixture: 4 boxes/stage, 4,864 MiB per 4-layer span, only 4 of 12 fit one span -> `[0,2) [2,4) [4,8)` on 12 boxes. Small 4c/8GB box misses every span -> argument for row splits. Exit `1` = infeasible, `2` = malformed, `0` = layout printed.

Falsify: drop small count 8->7, expect 1. Bump large to 8, expect two stages instead. Cap is 16 candidate cuts. "Fits" says nothing about arithmetic, ownership or speed.

## Does the schedule close

`python -m experiments.budget experiments/routes.json`. Integers in: `one_way_ms`, `compute_ms`, `accepted_tenths` (25 = 2.5 tok/step), stages `S`, replicas `R`, draws `D`.

- time = `(1 + 2S) * d + compute` seconds per step; tok/s = accepted / that
- bound = `min(1, S * C(D,R) * 0.1^R)` = chance a fixed 10%-weight coalition dictates a result somewhere in the lineage

8 stages @100 ms: 1.70 s idle, 2.05 s with 350 ms compute, 512.5 s for 1k tokens at 4 accepted/step, 87.5 s left. Three/five/six: 0.008, 0.00048, 0.02016.

Falsify: `H + ceil(N/A) * transport > 600` kills a schedule. Use a floor for transport, never a median. Turns with tools = separate steps.

## Recording

Copy [result-template.md](result-template.md). Tag scope: calc / synthetic / 1-host / dedicated net / public trial. [transport.md](transport.md) is where assumed costs become measured ones.

[Architecture](../docs/architecture.md) · [Roadmap](../docs/roadmap.md) · [Contribute](../CONTRIBUTING.md)

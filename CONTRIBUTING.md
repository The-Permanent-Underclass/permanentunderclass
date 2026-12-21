# Contributing

Permanent Underclass is an open-source systems and ML engineering project. We optimize for fast, concrete, verified code over process overhead.

## Start in 5 minutes

1. Read [INVARIANTS.md](INVARIANTS.md) (2 minutes) and [ARCHITECTURE.md](ARCHITECTURE.md) (3 minutes).
2. Run the repo checks locally:
   ```sh
   python check.py
   ```
3. Browse open [help wanted issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) filtered by milestone (`M0`, `M1`, `M2`, `M3`).
4. Comment on an unassigned issue with your plan (2–3 lines) and open a PR once your code and tests pass.

## Tech stack & module boundaries

- **Control, networking, framing, shard store, supervision:** Rust (`pu-proto`, `pu-net`, `pu-shards`, `pu-route`, `pu-node`).
- **ML inference & distributed training workers:** Python / PyTorch + `safetensors` (with optional `llama.cpp` / `candle` inference backends later).
- **Repo verification:** `python check.py` (offline link/doc checks + test runner; expands to `cargo test` and `pytest` as `M0` crates and packages land).

Keep the transport/control plane and ML worker plane cleanly separated across the local IPC boundary (`INV-7`).

## What makes a strong PR

- **One concrete scope:** Implement a clear module, protocol message, test harness, or bug fix linked to an issue (`Refs #<id>` or `Closes #<id>`).
- **Negative tests included:** Don't only test the happy path. Include the failure/rejection case (e.g., malformed frame, flipped shard bit, killed worker, poisoned gradient) mapped to `S1`–`S10` in [SECURITY.md](SECURITY.md) where applicable.
- **Real artifacts, not toy stand-ins:** Test tensor paths on real `safetensors` / PyTorch tensors (small real configs are fine in CI; never mock away the actual serialization, hashing, or tensor math).
- **Zero invariant regressions:** Never add clearnet fallbacks to production transport paths, never silently downgrade Tier 1 to Tier 0, and never allow arbitrary code execution in donor workers.
- **Clean diff:** Run `python check.py` and `git diff --check` before pushing.

## Changing invariants or wire protocols

- Routine implementation PRs inside existing interfaces merge after CI passes and one maintainer review.
- Breaking changes to `INV-1`–`INV-8` or stable wire protocols require opening a `decision` issue and adding an entry to [docs/ADR.md](docs/ADR.md) describing the tradeoff and migration/rollback path.

## Issue workflow

- **Available:** Open issue with `help wanted`, unassigned.
- **Claimed:** Comment your approach; maintainer assigns you. If you step away for more than a week, drop a brief handoff note so someone else can pick it up.
- **Security findings:** Never open public issues for vulnerabilities; follow [SECURITY.md](SECURITY.md).

[Invariants](INVARIANTS.md) · [Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Agent Notes](AGENTS.md)

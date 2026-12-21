# Notes for Coding Agents

Instructions for AI coding agents contributing to Permanent Underclass.

## Read first

1. [INVARIANTS.md](INVARIANTS.md) — non-negotiable architectural rules (`INV-1`–`INV-8`).
2. [ARCHITECTURE.md](ARCHITECTURE.md) — Rust control/transport plane vs. Python/ML worker plane.
3. [ROADMAP.md](ROADMAP.md) — active milestones (`M0`–`M4`) and pass criteria.
4. [docs/PROTOCOL.md](docs/PROTOCOL.md) or [docs/TRAINING.md](docs/TRAINING.md) — depending on your task.

## Engineering rules

- **Build real systems, not toy substitutes.** Do not replace real tensor serialization, BLAKE3 hashing, Tor circuits, or PyTorch training loops with toy integer scripts or markdown essays.
- **No hedging or research-paper framing.** Write concrete code, wire schemas, and falsifiable tests. If something is unimplemented, use a focused `TODO(<issue>)` rather than a multi-paragraph disclaimer.
- **Respect the 8 invariants.** Specifically:
  - Never add clearnet fallback paths to production transport (`INV-3`, `S1`). Loopback/LAN harnesses belong strictly behind test/dev gates.
  - Never conflate Tier 0 (network-anonymous) with Tier 1 (confidential compute), and never silently downgrade Tier 1 (`INV-4`, `S8`).
  - Never accept arbitrary code upload or pickle deserialization in donor workers (`INV-7`, `S10`).
  - Never weaken a negative security test (`S1`–`S10`) to make CI pass.
- **Keep docs synchronized.** If you add a module, binary, or command, update the relevant section of `README.md` or `ARCHITECTURE.md` and keep links valid.
- **Don't duplicate facts across files.** Link back to `INVARIANTS.md`, `docs/PROTOCOL.md`, or `docs/TRAINING.md` instead of copying tables.

## Verification before finishing

```sh
python check.py
git diff --check
```

When Rust crates (`Cargo.toml`) and Python packages (`pyproject.toml`) are present, also run `cargo test` and `pytest` for all affected targets. Every PR must include at least one negative/failure test proving the rejection path works.

## Writing style

- Short, direct, declarative sentences.
- State exact byte sizes, latency numbers, dtypes, and error codes rather than vague adjectives.
- No filler openers ("It is worth noting", "Importantly", "Ultimately").

[Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

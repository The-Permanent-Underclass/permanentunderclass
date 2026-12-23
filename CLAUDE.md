# Guidelines for AI Coding Agents

Read this before modifying any file in `The-Permanent-Underclass/permanentunderclass`.

## 1. Read First (Keep Context Tight)

1. [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md) — where every Rust crate and Python package lives and how to test it.
2. [INVARIANTS.md](INVARIANTS.md) — the 8 non-negotiable architectural rules (`INV-1`–`INV-8`).
3. [ARCHITECTURE.md](ARCHITECTURE.md) — Rust control plane vs. Python ML worker plane.
4. Only read deep files in [docs/agent-docs/](docs/agent-docs/README.md) for the **specific crate** your issue touches.

## 2. Hard Scope & Anti-Slop Rules

- **Stay strictly inside your issue's scope.** Do not refactor unrelated modules, reformat untouched files, or invent new abstractions/frameworks that weren't asked for.
- **Keep PRs small and reviewable.** Aim for `<500` lines changed. If a task looks bigger, stop and propose splitting it into smaller issues.
- **Write plain, idiomatic code and prose.** No invented internal jargon, no multi-paragraph disclaimers, and **never** put theoretical spreadsheet estimates or unbuilt features into `README.md` or `site/`.
- **Build real systems, not toy stand-ins.** Never mock out BLAKE3 verification, tensor serialization, Tor routing, or PyTorch execution to fake a passing test.
- **Normal test names.** Add focused unit/integration/regression tests under standard names (`test_<topic>.py`, `tests/<topic>.rs`). Keep tests concise and maintainable; fix genuinely broken tests instead of working around them.

## 3. Non-Negotiable Invariants

- **No clearnet fallback (`INV-3`, `S1`):** Production transport is Tor v3 `.onion` only. Loopback test harnesses stay strictly inside test code.
- **Honest privacy tiers (`INV-4`, `S8`):** Never blur Tier 0 (anonymous Tor transport; donors see activations) with Tier 1 (confidential compute). Tier 1 must fail closed locally when unavailable.
- **Isolated workers (`INV-7`, `S10`):** Donor workers never touch the network, never write outside confined scratch, and never run arbitrary uploaded code or `pickle`.
- **Never weaken security gates (`S1`–`S10`)** just to make CI green.

## 4. Required Verification Before Opening a PR

Run the checks for everything you touched and paste the **real command output** into the PR description:

```sh
python3 check.py
git diff --check
```

- If you touched Rust (`crates/`):
  ```sh
  cargo clippy --workspace -- -D warnings
  cargo test -p <affected-crate>
  ```
- If you touched Python (`python/` or `tests/`):
  ```sh
  python3 -m pytest <affected-test-paths>
  ```
- If you touched `site/concepts/welcome/`:
  ```sh
  python3 site/concepts/publish.py
  ```

[Codebase Map](docs/CODEBASE_MAP.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md)

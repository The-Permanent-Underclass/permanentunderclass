# Contributing to Permanent Underclass

Welcome! Whether you are a human engineer or pairing with an AI coding agent, we want your first PR to be straightforward, fast to review, and genuinely useful.

## Start in 5 Minutes

1. **Orient yourself:** Read [docs/CODEBASE_MAP.md](docs/CODEBASE_MAP.md) (2 minutes) and [INVARIANTS.md](INVARIANTS.md) (2 minutes).
2. **Run the local check:**
   ```sh
   python3 check.py
   ```
   On Linux with Rust + PyTorch installed, you can also run `./scripts/dev.sh rust` and `./scripts/dev.sh python`.
3. **Pick an unassigned issue:** Browse [`good first issue`](https://github.com/The-Permanent-Underclass/permanentunderclass/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) or [`help wanted`](https://github.com/The-Permanent-Underclass/permanentunderclass/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22).
4. **Comment before coding:** Drop a 2–3 line note on the issue saying you're taking it so contributors don't duplicate work.
5. **Open a focused PR:** Keep your diff small, include tests (happy path + failure path), and paste real test output in the PR description.

## What Makes a PR Easy to Merge

- **One issue, one small scope:** Target under **500 changed lines** per PR unless the issue explicitly agrees on a larger design. Split big features into small, reviewable steps.
- **Real verification, no mocks of core behavior:** Test real `safetensors`, BLAKE3 digests, PyTorch tensors, or Tor sockets — never stub away the math or security boundary just to get a green check.
- **Happy path + failure path:** Include at least one negative test proving bad inputs, broken invariants, or peer failures are rejected cleanly. Name tests normally (`test_<feature>.py`, `tests/<feature>.rs`).
- **Plain English everywhere:** Keep code comments, commit messages, PR summaries, and docs simple and direct. Never claim unbuilt features or theoretical spreadsheet numbers as measured results.
- **Respect the 8 invariants:** Never add clearnet fallback paths (`INV-3`), never silently downgrade Tier 1 privacy (`INV-4`), and never execute untrusted code or pickle payloads inside donor workers (`INV-7`).

## Using an AI Coding Agent?

AI-assisted PRs are welcome **if you review and understand every line you submit**. Point your agent to [AGENTS.md](AGENTS.md) (or [CLAUDE.md](CLAUDE.md)) before it starts coding. Unreviewed multi-thousand-line AI dumps or speculative rewrites will be closed to protect maintainer review bandwidth.

## Architecture & Breaking Changes

- Routine bug fixes, tests, benchmarks, and scoped feature issues merge after CI passes and maintainer review.
- Changes to `INV-1`–`INV-8` or wire/IPC formats require opening a `decision` issue first and adding a short entry to [docs/ADR.md](docs/ADR.md).
- **Security or privacy vulnerabilities:** Do **not** open a public issue. Follow [SECURITY.md](SECURITY.md).

[Codebase Map](docs/CODEBASE_MAP.md) · [Invariants](INVARIANTS.md) · [Architecture](ARCHITECTURE.md) · [Roadmap](ROADMAP.md) · [Agent Guidelines](AGENTS.md) · [Code of Conduct](CODE_OF_CONDUCT.md)

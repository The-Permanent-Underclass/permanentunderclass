# Contribute

One issue, one branch, one PR, one person who reproduces it. That's the whole loop. If you can run `python`, you can take a task today.

## Ten minutes

```sh
python check.py
python -m experiments.walkthrough
```

No install, no keys, no GPU, no model. Expect index 2 (inference), weight 2 (training), sum 8 (compute), and one refusal when B goes missing. `python check.py tests/test_walkthrough.py` runs just that file. A missing test file must fail, not pass.

Green suite, then read [architecture](docs/architecture.md) (one page) and [glossary](docs/glossary.md) (one screen).

## Claim an issue

1. Pick an open issue with `help wanted`, no assignee, no `blocked`. New here: add `good first issue`.
2. Check the comments. Then comment: what you'll try, which files you'll touch. Two lines is plenty.
3. A maintainer assigns you. You own the thread until it's merged or handed off.

Taking a week off? Leave a handoff comment with the revision, what worked, next step, then drop the assignment. Quiet for 7 days, a maintainer pings you before reassigning.

| State | GitHub signal | Who moves it |
| --- | --- | --- |
| proposed | new issue | triage: scope, public input, one track |
| available | `help wanted`, unassigned, no `blocked` | anyone claims |
| claimed | one assignee, label stays on | assignee |
| blocked | `blocked` + link to what's missing | whoever clears the dependency |
| to reproduce | linked PR + `needs reproduction` | a second person, at a named revision |
| done | merged + closed issue | assignee links revision and reproduction |

Keep `help wanted` on while claimed so releasing the assignment re-opens it. `Refs #42` in the PR, close the issue after merge. Negative results close too, with what the numbers said.

## Where it goes

| Change | Path |
| --- | --- |
| experiment + control | `experiments/<name>.py` and `tests/test_<name>.py` |
| fixture | new small JSON under `experiments/` |
| review / analysis | `docs/reviews/<name>.md` |
| measured result | copy [result-template](experiments/result-template.md) to `experiments/results/<issue>-<name>.md` |
| shared rule, interface, threshold | decision issue first, then [decisions](docs/decisions.md) |

Unique filenames across open PRs. Don't edit README/CHARTER in an experiment PR; those move once per milestone. Two tasks on the same interface? Agree the input/output in the issue, then work parallel.

Public inputs only. No live prompts, user data, secrets, funds, uploads, or network calls in tests. Scratch goes in `local/` (ignored). Cite upstream revision + license when you adapt code.

## Show the result

```sh
python check.py
python -m experiments.walkthrough
git diff --check
```

In the PR body: issue number, commands, expected vs observed, the case you forced to fail, and what the evidence does *not* show. Docs PRs: paste the reader path you walked.

## Review

The author can't be the reproducer. Named reviewer, named revision, actual diff read before running.

```text
Revision tested
Command + control
Negative case and what you saw
Operator view: what one party learns across roles and retries
Verdict, open questions
```

Run unfamiliar code in a disposable env with no credentials. Recheck after any commit that changes the result. A green workflow proves the suite passes; it never proves privacy or independence.

If the runner can't start (`startup_failure`, no job), leave the check red and false, and reproduce by hand: `git rev-parse HEAD`, `python --version`, `python check.py`, and say so in the review. Local green never overrides a real test failure.

| Label | What the reviewer actually checks |
| --- | --- |
| `track: inference` | cut tensors, intermediate bytes, sampling, cache replay |
| `track: training` | data provenance, reduction order, parent → child, replay |
| `track: compute` | op contract, limits, isolation, no side effects |
| `track: shared` | transport, state, evidence, tooling, process |
| `+ privacy` | union of one operator's views over roles + retries; refusal before send |
| `+ decision` | which rule changes, alternatives, rollback |

## Who decides

- **Routine** (fits existing interfaces): maintainer merges after checks + one independent review.
- **Interface, security, workflow**: decision issue with failure mode, compat, rollback. Reviewed by the track owner + one subject reviewer. Unresolved objections go in the record.
- **Mission, guarantees, thresholds, going public, real money**: owner signs off. A feature PR can't relax a guarantee.

## Maintainers

Ladder: contributor → reviewer (reproduced 3+ merged PRs in a track) → maintainer (owns a track, has a backup). One person can hold one track and review in others. The owner runs <=1 of the 7 directory authorities so G6 survives them leaving.

Maintainer's job: triage weekly, keep 5+ unassigned starters per track, unblock `blocked`, answer claims in a day. Before adding a second maintainer on a path, check [launch](docs/launch.md) for what's enforced.

## Keep the queue clean

Triage weekly. Starter issues need: entry files, a control, a rejection case, a finish line. Split heavily shared files out into their own interface PR before assigning. Reproduce queue: [needs reproduction](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aopen+label%3A%22needs+reproduction%22). Available: [help wanted](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked).

Be specific, bring the number, keep personal data out. [Conduct](CODE_OF_CONDUCT.md) · [Security reporting](SECURITY.md) · [Agent notes](AGENTS.md)

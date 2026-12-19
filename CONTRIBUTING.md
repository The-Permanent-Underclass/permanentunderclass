# Your first contribution

Pick a small question, change one thing and make the result easy for someone else to reproduce. A clear negative result is useful.

[First issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22good+first+issue%22) · [All available work](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked) · [Results to reproduce](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aopen+label%3A%22needs+reproduction%22) · [Propose a change](https://github.com/ethan03805/permanentunderclass-network/issues/new/choose)

This private pilot is for people the owner has granted access. Maintainers must [review permissions](docs/public-readiness.md) before adding authors or reviewers. Keep private references inside the repository.

## 1. Run a control

Use a reviewed checkout. Read the [one-page architecture](docs/architecture.md) and run these commands from the repository root with Python 3.9 or newer. On Windows `py -3` also works. No install, API keys, model or GPU needed.

```sh
python check.py
python -m experiments.walkthrough
```

`python check.py` runs the full offline suite used by CI, including all three example commands and the Markdown checks. If GitHub cannot start a runner, follow the [manual review procedure](GOVERNANCE.md#when-hosted-checks-are-unavailable).

To run one test file, use `python check.py tests/test_walkthrough.py`. A missing or empty test file must fail. Run the full suite before requesting review.

Expect a passing suite, index 2 for inference, weight 2 for training, sum 8 for compute and a refusal when a piece is missing. See the [experiment guide](experiments/README.md) for separate memory and time controls.

## 2. Claim one issue

Choose an open, unassigned `help wanted` issue without `blocked`. Check the latest comments. Comment with what you will try and the files you expect to touch. A maintainer confirms the assignment on GitHub. The assignee coordinates that issue. Others can reproduce a result or ask to pair.

If you need a break, leave a short handoff with the revision, what worked and the next step. Remove your assignment or ask a maintainer to release it. If an issue is quiet for a week, maintainers check in before reassigning it.

## 3. Make the smallest useful change

Use a branch in an authorized checkout, or a fork when available. Keep one question per pull request. For example, after assignment to issue 42 use `git switch -c work/42-memory-limit` from an up-to-date `main`.

| Contribution | Where it belongs |
| --- | --- |
| Offline experiment | `experiments/<short_name>.py` and `tests/test_<short_name>.py` |
| Public fixture | A distinct, small JSON file under `experiments/` |
| Independent review | [`docs/reviews/<short-name>.md`](docs/reviews/) |
| Measured result | Copy the [result template](experiments/result-template.md) to `experiments/results/<issue>-<short-name>.md` |
| Shared design change | Start with a [decision proposal](https://github.com/ethan03805/permanentunderclass-network/issues/new?template=decision.md) and the [decision record](docs/decisions.md) |

Keep filenames unique across open changes. Use the issue for status. Avoid changing the README, charter or roadmap in every experiment. When two tasks need the same interface, agree on one public input and expected output in the issue, then work independently.

**Use only redistributable public inputs.** No live prompts, user data, secrets, funds, arbitrary downloads or network access in offline tests. Put scratch files in ignored `local/`. No private archive access is needed. Cite exact sources, revisions, permissions and retained notices for upstream adaptations.

## 4. Show the result

Run `python check.py`, the affected example and a case expected to fail. Review `git diff --check` and the staged files. Include the issue number, commands, expected and actual observations, and what the change cannot prove. List any new data a remote operator could observe. A documentation change can use a reader walkthrough instead of a numerical experiment.

Open the PR against `main` with `Refs #42`, substituting the actual issue. Leave the issue open until the result is reproduced. Use [the review process](GOVERNANCE.md). For suspected privacy or security failures, follow [private reporting](SECURITY.md) before posting details.

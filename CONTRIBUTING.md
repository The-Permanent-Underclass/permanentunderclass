# One claim per change

Start with the [eight goals](CHARTER.md) and [security contract](SECURITY.md). Use public, synthetic or redistributable fixtures. The two calculators run without credentials, network access, a model or a GPU.

1. **Choose a question.** Pick a [work item](docs/roadmap.md). Name the affected goal, the claim, what would disprove it and which variable will change.
2. **Freeze a control.** Commit the input, expected output and rejection case. Record the source revisions, assumptions and stopping rule. Use coarse machine classes.
3. **Change one thing.** Add the smallest testable adapter or experiment. Keep network, engine, verification and payment boundaries independent. Avoid unrelated refactors.
4. **Reproduce.** Run `python check.py` and the affected experiment. Compare with the control, including failures. For a measurement, copy the [result form](experiments/result-template.md) into `experiments/results/` with a descriptive filename. Development-only scratch data belongs under ignored `local/`.
5. **Decide.** Request independent reproduction and security review where relevant. Record what changed and what remains unknown. Append material choices to the [decision record](docs/decisions.md). Failed experiments are welcome.

## First ten minutes

```sh
python check.py
python budget.py
python planner.py
```

Try removing one small machine from a copy of [the placement case](experiments/placement.json). Predict the result, then run `python planner.py local/my-case.json`. For a useful first patch, add a failing case for an illegal split or an unsupported capacity assumption and explain why the rejection matters.

## Review boundaries

- Keep the offline tools standard-library only and compatible with Python 3.9+. Add deterministic tests under `tests/`. Run them from a clean checkout. The pull request workflow uses a read-only hosted runner. Never attach a personal runner, credentials or real data.
- Cite the exact upstream commit, path, license and changed behavior for each adaptation. Prefer narrow interfaces and tests over vendoring. An MIT license for our work does not relicense upstream material. Resolve missing permissions, preserve notices and pin dependencies before import.
- Keep protocol changes separate from speed results. Include a failure trace, migration and rollback. A missing measurement is unknown. An impossible result under stated assumptions is a valid finding.
- No operational data, real volunteer tests, funds or automatic downloads in a pull request. Follow [private reporting](SECURITY.md) for sensitive findings. Review the entire staged diff and metadata before sharing.
- Check that the start page still points to the next achievable experiment. Update the source memo if its pinned revision changes. A claim about public use requires the matching evidence level.

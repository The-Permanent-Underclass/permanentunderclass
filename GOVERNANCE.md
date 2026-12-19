# How work gets reviewed

The [charter](CHARTER.md) fixes the goals. [Component contracts](docs/contracts.md) define the boundaries. [The roadmap](docs/roadmap.md) records dependencies. **GitHub Issues is the only live queue.** No separate board or work log needs updating.

## From idea to evidence

| State | GitHub signal | Next action |
| --- | --- | --- |
| Proposed | New issue | Check scope, public inputs and overlap. Choose one track. |
| Available | `help wanted`, no assignee, no `blocked` | Include entry files, a control, a rejection case and a concrete finish line. Use `good first issue` when a newcomer can finish without special access. |
| Claimed | One assignee | Confirm in the issue and link a draft PR when useful. Leave `help wanted` so removing the assignee makes the task available again. |
| Blocked | `blocked` | Link the missing decision or issue and name what unblocks it. Remove the label when resolved. |
| Ready to check | Linked PR and `needs reproduction` on the issue | A second person checks a specific revision and records the observation. |
| Complete | Merged change and closed issue | Link the merged revision and reproduction. State exactly what was learned, including a negative finding. |

Use `Refs #number` until reproduction is recorded. Close the individual issue after merge. A larger milestone stays open until each required outcome is reviewed. A deferred or duplicate issue closes with its reason and pointer. Do not mark an inconclusive experiment as proof.

## Review routes

| Label | Ask the reviewer to check |
| --- | --- |
| `track: inference` | Exact tensor boundaries, intermediate bytes, sampling and cache replay |
| `track: training` | Data provenance, reduction order, model version and update replay |
| `track: compute` | Operation contract, isolation, limits and absence of unexpected effects |
| `track: shared` | Transport, common state, inputs, evidence, tooling or contributor process |
| `privacy` in addition | Combined operator visibility, omissions, retries and refusal before disclosure |
| `decision` in addition | Which agreed rule would change, alternatives, consequences and rollback |

The repository owner currently routes reviews. In the private pilot, the owner must approve the second reviewer’s access and check their permissions before sharing the revision. If no eligible reviewer has access, leave the result open with `needs reproduction`. Never export a private patch to obtain a review. As maintainers join, delegate one track at a time using reviewed work and explicit consent. Have a backup reviewer before relying on a single person. A person may review another track's work. The author cannot supply independent reproduction.

**Reviewer note to paste into the PR**

```text
Revision tested
Control and command
Negative case and observed outcome
Privacy or scope limits
Decision and remaining questions
```

Review the actual diff before running unfamiliar code. Use a disposable, unprivileged environment with no credentials or personal data. Do not run an untrusted contribution on a personal runner. Recheck after changes that affect the result. A green workflow cannot establish privacy, operator independence or release readiness.

## When hosted checks are unavailable

Check whether GitHub actually ran the job. A test failure needs investigation. If the runner could not start, keep the hosted status visible. For the private research phase, a second person can inspect the diff, check out the exact PR revision in a clean disposable environment and run the same suite locally.

```sh
git rev-parse HEAD
python --version
python check.py
```

Record the revision, environment, result and reason for local verification in the review. Exercise the specific failure case too. A new commit needs a new check. Local results cannot override a failing test, replace an independent reviewer or authorize a release. Restore hosted checks and test enforcement before scaling access.

## Who can decide?

- **Routine changes** stay within the charter and existing interfaces. A maintainer can merge after the checks and independent review. For editorial work, verify meaning, rendering and links.
- **Shared contracts, security or workflows** require a proposal describing failure behavior, compatibility and rollback. Get an independent subject reviewer and the affected track's review. Preserve unresolved objections in the decision record. Without qualified review, keep the change experimental.
- **Mission, guarantees, acceptance thresholds, public visibility and live funds** require an explicit owner decision. A feature PR cannot relax a requirement. No routine merge authorizes a release.

Until additional reviewers join, distinguish owner-authored drafts and mechanical checks from independently reproduced evidence. Do not close a research claim on self-review. Review and merge rules are procedural under the current private plan. See [public readiness](docs/public-readiness.md) for enforcement and access limits.

## Keep the queue usable

Review new issues, unassigned starters, blocked dependencies and the [reproduction queue](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aopen+label%3A%22needs+reproduction%22) regularly. If an assignment is quiet for seven days, check in and offer help. Before releasing the assignment, preserve the partial branch or handoff and tell the contributor. Split heavily shared files into a separate interface change before assigning overlapping work.

Be respectful and specific. Challenge claims with evidence. Keep personal data, harassment and unsafe examples out of the project. See [conduct](CODE_OF_CONDUCT.md) and [security reporting](SECURITY.md).

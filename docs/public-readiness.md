# Before opening participation

**Status on 19 December 2026.** This is a private personal repository. There is one administrator. No collaborators were invited for this setup. The plan does not currently allow enforced protection of `main` or required code-owner reviews. The initial hosted check could not start. Use the [manual review procedure](../GOVERNANCE.md#when-hosted-checks-are-unavailable). This checklist grants no permission to publish, transfer, upgrade or invite.

[Personal collaborators can push](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/permission-levels-for-a-personal-account-repository). For the next independent review, the owner should privately confirm the reviewer’s consent and expertise, review the access they would receive and choose an acceptable access model. Keep the current pilot small. For broad contributions, choose an approved public fork-and-PR model or a private organization with suitable roles and controls. Do not give every contributor write access.

## Review in private first

- [ ] Review all branches, tags, commit authors and email metadata, issues, PRs, artifacts, logs and history for sensitive data. If a secret was ever present, revoke it before any exposure. Review recovery copies separately.
- [ ] Check the private links in [source reviews](sources/project.md) and [dfin notes](sources/dfin.md). Get permission to publish their contents or replace them with public evidence. Verify no contributor needs access to a private source. Deleting a current link leaves its history.
- [ ] Check license and attribution for project text, external code, test vectors and model data. No private weights, prompts, personal identifiers or credentials in public materials.
- [ ] Confirm a monitored private reporting channel and an independent conduct contact. Test both with harmless messages under owner authorization. Verify security policy links.
- [ ] Have a new contributor run the checkout, examples, change, failure test, PR, independent review and handoff without privileged access. Record any friction privately.
- [ ] Review GitHub's [visibility consequences](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/managing-repository-settings/setting-repository-visibility). Obtain a separate owner decision on publishing or changing access.

## Before accepting outside code

- [ ] When supported, [protect the default branch](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches). Require PRs, the observed `Offline checks` job and an independent approval when eligible reviewers are available. Dismiss stale approvals and block force pushes and deletion. Verify with a non-admin test.
- [ ] Assign actual reviewers and backups per track. Add [code owners](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/about-code-owners) for critical paths after confirming their access and consent. Avoid a rule that prevents the only maintainer from getting a review.
- [ ] Confirm hosted, read-only, SHA-pinned workflows and no untrusted code with secrets. Keep private fork workflows disabled until reviewed. Require approval for outside workflow runs where supported. Inspect workflow and test changes before executing. Never use a personal runner.
- [ ] Confirm a hosted runner can start. Test both a green and an intentionally failing branch check before making it mandatory. Confirm which revision ran. Keep the reproduction queue independent of the CI status.
- [ ] If public, enable [private vulnerability reporting](https://docs.github.com/en/code-security/how-tos/report-and-fix-vulnerabilities/configure-vulnerability-reporting/configure-for-a-repository) and verify the anonymous-reader experience. Confirm issue templates, labels, links, milestone and privacy notices.

Opening a source repository does not clear any workload for real use. Follow the [release requirements](../CHARTER.md) separately.

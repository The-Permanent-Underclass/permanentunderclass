# Before opening the doors

Two gates: **repo goes public** (people can read, fork, open issues) and **outside code lands** (PRs need review + a runner that works). Public first, enforcement second is fine for a week, not for a month.

## Gate 1: public

- [ ] `grep -ri` the tree + `git log -p` for keys, wallet seeds, private hostnames, personal emails. Revoke anything found before flipping, not after. History keeps deleted files.
- [ ] No link points into a private repo. `docs/sources/` carries the revisions + line ranges as text (`dfin 7d22a3f`, archive `a4ac5c6`, `-node 447c161`, `-hardware f8520ad`, legacy `298d4b1`) so a stranger can work; add the URLs back once those repos are public.
- [ ] LICENSE = Apache-2.0, upstream notices kept (exo Apache-2.0, petals/hivemind MIT, dfin Apache-2.0 manifest without a file).
- [ ] `support@permanentunderclass.me` read by a human. Vulnerability reporting on (Settings, Security) and tested with a throwaway report.
- [ ] Repo description and topics: network, not "research". Site build from `main` matches the repo.
- [ ] Nobody needs private repo access to do a `good first issue`. Walk it cold: clone, `python check.py`, claim, PR, review, merge, close.

## Gate 2: outside code

- [ ] Branch protection on `main`: PR required, `Offline checks` required, 1 approval, stale approvals dismissed, force-push off, no deletion. Verify from a non-admin account.
- [ ] CODEOWNERS on `site/`, `experiments/*.json`, `.github/`. Don't make a rule the only maintainer can't pass.
- [ ] Workflow is read-only, SHA-pinned, no secrets reachable from a fork PR, no self-hosted runner. "Require approval for first-time contributors" on.
- [ ] Runner actually starts on a fork PR. Test green + intentionally red, confirm which SHA ran.
- [ ] Labels, templates, and the 5 starter issues per track exist before announcing.
- [ ] Second reviewer exists for at least one track; two maintainers can be pinged for a conduct report.

## After

Opening the repo clears nothing for release. Workload gates stay in [CHARTER](../CHARTER.md#guarantees) and [SECURITY](../SECURITY.md); the order of work is [roadmap](roadmap.md).

[Contribute](../CONTRIBUTING.md) · [Back to README](../README.md)

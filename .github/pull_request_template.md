Refs #<!-- issue; stays open until someone reproduces it -->

**Claim**: one line.

## Check

```sh
python check.py
```

revision · expected vs observed · the case you forced to fail · scope (calc/synthetic/1-host/net) · what it doesn't prove.

**View**: what one operator sees across roles + retries.

## Done

- [ ] `python check.py` green, new fail case in the diff
- [ ] numbers match the [AGENTS.md](../AGENTS.md#numbers-you-dont-get-to-round) table
- [ ] no new flag/dep/account; plan cut != target cut
- [ ] repro steps + rollback written

<!-- Reviewer: CONTRIBUTING.md#review. Sensitive -> SECURITY.md. -->

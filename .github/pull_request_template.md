Closes #<!-- issue number -->

## Summary

One-sentence description of what this PR builds or fixes.

## Verification

```sh
python check.py
```

- **Happy path tested:**
- **Negative / failure case tested (`S1`–`S10` if applicable):**

## Checklist

- [ ] `python check.py` passes locally
- [ ] Matches [INVARIANTS.md](../INVARIANTS.md) (no clearnet fallback, no Tier 1 silent downgrade, no untrusted worker exec)
- [ ] Includes automated negative/rejection test coverage
- [ ] Docs updated if interfaces or commands changed

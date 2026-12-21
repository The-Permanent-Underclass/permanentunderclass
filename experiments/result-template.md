# Result: one claim

**Claim** (one line, falsifiable) · issue # · G/D/S ids

**Who** · author @ · reproducer @ · revision `git rev-parse HEAD` · scope: calc | synthetic | 1-host | dedicated net | public trial

**Setup**: commands · fixture/model/tokenizer digests · precision · build profile · hw classes · caps · net class (all LAN? Tor testnet? public Tor?) · replicas / draws / checker path / pay mode (none, fake, chain)

**Fixed before running**: hypothesis · expected number · stop rule · what would kill it

**View**: what one operator sees (roles, retries, saved copies) · assumptions that are unproven

| Metric | Control | Candidate | Note / fails |
| --- | ---: | ---: | --- |
| attempts / ok / wrong / timeout | | | |
| peak RSS, bytes moved | | | |
| setup, first result, p50 / p95 step | | | |
| tok or examples or ops per s (verified) | | | |
| bytes mismatch, missing coverage, S-tests hit | | | |
| repair time, end-to-end, cost per verified unit | | | |

`unmeasured` or `n/a` + why. Never 0 for something you didn't measure.

## Reproduce

Reviewer, revision, control repeated, fail case forced, diff left over. Say when a role was emulated on the same host.

## Decision

Pass / fail / inconclusive · what it doesn't prove · first divergence · next test · links to public fixtures only. No raw traces, no real data.

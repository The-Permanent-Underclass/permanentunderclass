# Compute: return one bounded result

Volunteers run an op they can price in advance, on a box they still control, without the payload leaking.

## One step

`python -m experiments.walkthrough`. `[3,-1,4,2]` split in two: A sums `3 + -1 = 2`, B sums `4 + 2 = 6`, merged 8. Drop a range that happens to sum to 0: still refused, coverage is positional. No "it averaged out".

## Contract

- **In.** Op id + version, provenance, schema, int range, overflow rule, output recipient, budget, deadline. Ops are a closed list at first.
- **Slice.** Disjoint range + deterministic reduction. Volunteer sets caps: cpu-s, RSS, disk, up/down KB.
- **Commit.** Verify coverage, each partial, final reduction. Credit once.
- **Stop.** Bad input, cap breach, surprise effect (file open, connect, fork), changed result, expired attempt. Retry inherits caps, never widens.

## Ops worth having first

sum/prod over int or F32 range, dot/matmul tile, hash preimage batch, sort+dedup tiling, integer eig/FFT tile. Each: expected output computed locally on a fixture, plus a wrong-by-one variant.

## Isolation is the deliverable

rlimit + no-net namespace + RO mount + seccomp, measured not assumed: `ulimit -v 2048`, wall clock kill, `/proc` delta, `strace -f -e trace=network` must be empty, then cancel mid-run and check nothing leaked (S6, S10). **No uploads / exec.** Arbitrary code = a different project.

**Never a privacy side door**: unclassified data + prompt-derived payload ineligible (S9), budget can't be raised by relabeling a job.

[Compute issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+compute%22) · [Privacy](../privacy.md) · [Contracts](../contracts.md)

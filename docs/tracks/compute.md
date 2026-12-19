# Compute · Return one bounded result

**Question.** Can volunteers evaluate a precisely described operation while keeping control of their machines and protecting the requester's data?

## Try one step

Run `python -m experiments.walkthrough`. The public vector `[3, -1, 4, 2]` is divided into two ranges. Their sums are 2 and 6. Check both against the known answers before returning 8. Losing a range invalidates the result. Even if an omitted range happened to sum to zero, it would still be missing.

## Build against this contract

- **Input.** An approved operation and version, input provenance, schema, integer range, overflow policy, output recipient, resource budget and deadline. Start with fixed operations on public fixtures.
- **Assignment.** A disjoint range and a deterministic reduction. The volunteer chooses limits for CPU time, memory, storage and bandwidth. Requests carry data only. Reject scripts, executables, arbitrary packages, file paths, URLs and unknown operations before scheduling.
- **Decision.** Require complete independent verification of the input coverage, every partial result and the final reduction. Return the result once and record any authorized credit once.
- **Failure.** Invalid input, an excess allocation, unexpected effect, changed result or expired attempt stops the job. The isolation layer must prevent unrestricted filesystem, device, credential and network access. A retry does not expand permissions or reset the budget.

## Evidence needed

Specify and test one operation before adding a second. Measure total verified work, peak memory, traffic, cancellation and cleanup against a local control. Qualify sandboxing and resource enforcement independently. General compute is an active research goal. Arbitrary remote code execution is outside the initial design.

Never use a compute request to bypass inference privacy. Private or unclassified data and any prompt-derived payload remain ineligible.

[Find compute work](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+compute%22) · [Privacy requirements](../privacy.md) · [Shared contracts](../contracts.md)

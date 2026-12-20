# How many operators make a prompt private?

Short answer: **not known yet, so no private route is admitted.** Lower bound is 2 (one party can't hold the whole route), and no machine count fixes it: 100 boxes that all send you token ids does nothing.

## Why counts fail

Entry worker gets token ids -> detokenize -> your text. Take the entry away and the tail still has to see activations, and [activations leak](https://arxiv.org/abs/2503.09022). One operator's three boxes pool observations the same as one box doing three jobs.

Same 3 boxes, different assignment:

| first | second | replacement | stop? |
| --- | --- | --- | --- |
| A | A | B | A held everything already |
| A | B | A | A joins first + replacement |
| A | B | C | 3 owners, still needs a view proof |
| A | ? | C | no evidence, no admit |

## The rule

**Operator** = one party with effective control (owns it, admins it, keeps the logs, can get the logs later). Aliases don't split it. **Route** = work + checking + recovery.

For every admitted assignment: union everything one operator can see across roles, saved state, linked turns, retries, replacements, directory + mint views. That union must be identically distributed for any two allowed inputs.

That's a strong target and it's useful: it kills "we hashed it" and "it's mostly random" arguments. Two things it doesn't ask: keep the guesswork out (prior knowledge is allowed, no new info leaked), and don't let a distinctive length or echoed token count as "public".

## The five steps a reviewer re-runs

1. Allowed assignments: roles, what one controller may hold (incl. multi-node, retries, replacements).
2. View per role: inputs, weights/experts touched, activations, cache, grads, outputs, evidence, timing, msg sizes, job amounts, tool calls, saved copies, directory/mint rows.
3. Safety: for each allowed config the distribution matches. One owner never covers a full route even if math would hide it.
4. Smallest N: the min distinct remote operators with an enforceable, reviewed assignment. Smaller = unqualified. None = **unknown**, stop.
5. Runtime check: before each reveal and on every turn/retry/roster change, evidence that this exact roster + accumulated view obeys that policy. New worker can't erase old view. If separation can't be proven anonymously, refuse. Never "fix" it by collecting IPs.

Machine counts, node keys, hostnames, colocation: none of it enters the proof except as declared families.

## Admission today

| Case | Decision |
| --- | --- |
| walkthrough fixture, public numbers | run, no contact, no pay |
| real prompt / attachment / tool output / unclassified | refuse locally, zero request-shaped traffic |
| N guessed, no view proof | refuse |
| qualifying route loses an operator | pause, re-check union + budget, resume or stop |
| prompt-derived training row | refuse; relabeling is the same refusal |
| evidence lost (restart, new keys) | refuse |

Not a checkbox, not a flag. The client computes the union and compares to the frozen policy; anything missing = stop. Table lives in [contracts](contracts.md#state-and-failure-order).

## Move it forward

- Land the Q1 view table (issue #4, #8, #9): one row per role, columns = what it sees, what it could combine, verdict.
- Q2: pick 2 candidates from [sources/privacy](sources/privacy.md), same 6-row op, both report bytes + rounds + view. The distribution test is the tiebreak, speed is second.
- A reviewer's acid test: change one prompt token and diff every message an operator receives across the run. Anything that moves with the input has to appear in the view table.

[S1-S11](../SECURITY.md) · [Home](architecture.md) · [Issues tagged privacy](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+label%3Aprivacy)

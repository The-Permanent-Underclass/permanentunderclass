# How many operators make a request private?

**We do not know yet. No route qualifies.** A route needs at least two independent remote operators because one may never run the whole route. That is a structural lower bound only. No minimum number of machines, however large, can by itself make a readable input private.

## A counterexample

Suppose 100 computers split a model. The first sees the user's token IDs. The public tokenizer can turn those IDs back into the prompt. Adding another 100 computers later in the chain cannot undo that disclosure. Keeping the first layer on the requester is also insufficient. [Research on collaborative inference](https://arxiv.org/abs/2503.09022) shows that intermediate activations can reveal text.

Now suppose three machines each see different protected pieces. A person who operates all three can pool their observations. Three machine keys establish three keys. They say nothing about how many people control them.

Keep the same three machines and change only the assignment. A, B and C are fictional operators. These examples use known ownership for illustration.

| First piece | Second piece | Replacement for the second piece | Why a client must stop |
| --- | --- | --- | --- |
| A | A | B | A already covered the entire computation. |
| A | B | A | A can combine the first assignment with the replacement. |
| A | B | C | Distinct operators still need a proof that each view hides the prompt. |
| A | Unknown | C | No evidence rules out common control. |

## The rule to prove

An **operator** is a person or organization with common effective control, including access through administration, hosting or retained records. Aliases and outsourced administration do not create independence. A **route** covers all work and observation paths, including checking and recovery. No operator may span an entire computation or its complete verification replay, even across replacements. Adding a separate directory, mint or relay does not split the work.

Assume the requester’s local client and device are trusted. Keep model-driven tools isolated, with no external access to private data. The single-operator guarantee covers common control. Any claim about a coalition of independently controlled operators must state and justify its own limit.

For every allowed assignment, combine everything one operator could learn across roles, related conversations, reused inputs, restarts, previous jobs and records it can later obtain. Assume it keeps every copy, chooses when to drop out, and can send false results. It must be impossible for that view to enable reconstruction of the requester's original prompt. Only the requester is entitled to plaintext and the private answer.

**Proposed proof standard for G9.** Before accepting an input, review and freeze the public context, such as a common protocol version and fixed resource limits. It must be independent of the private input. Hold pre-existing knowledge and the operator's strategy fixed. For any two allowed private inputs under that context, the distributions of the operator's complete observations must be identical. Include deliberate deviations and all of their observable effects. This is a strong information-theoretic target. No construction or implementation here has established it.

A correct guess from prior knowledge is possible without any network. The obligation is to reveal no additional information about the prompt. Specify what the observer knew beforehand. A prompt fragment, distinctive length, inferred token choice or echoed answer cannot be declared public just to pass. A computational security claim, a low measured recovery rate and a probability of stage capture are different claims. None silently satisfies this standard.

## Deriving the minimum

For each workload and protocol version, a reviewer must be able to reproduce all five steps.

1. **Describe the allowed assignments.** Define every role and what one controller may hold, including operators with several node IDs. State what can be certified about common control while preserving address anonymity. Count operators separately from machines and virtual guests.
2. **Enumerate the operator's view.** Combine inputs, selected weights and experts, activations, caches, gradients, outputs, evidence, timing, message lengths, task and payment amounts, retries, tools, saved data and failure behavior. Include observations at the directory, checker, storage and settlement layers.
3. **Prove safety for the allowed configurations.** Demonstrate the privacy target for each allowed controller and history. Prohibit a complete route under a single controller even if the computation itself could hide the input. Review availability of checkers and safe abort separately.
4. **Find the smallest qualifying configuration.** Take the smallest number of distinct remote operators for which there is a usable, enforceable, independently reviewed assignment satisfying the above. Document why smaller configurations fail or remain unqualified. If none qualifies, record **unknown** and stop. A larger count alone does not make a different arrangement safe.
5. **Check the real assignment.** Before disclosure, and again on every turn, retry, roster change or expiry, require evidence that the current roster and the cumulative view obey that exact policy. A new worker cannot erase what a previous one saw. If separation cannot be established anonymously, reject. Never collect participant IPs or identity documents as an improvised fix.

The directory can establish signed identity and eligibility. It does not currently establish independent ownership. The historical [selection calculation](../experiments/README.md) concerns incorrect answers under an assumed concentration of selection weight. It cannot prove G9.

## Admission decisions

| Situation | Decision |
| --- | --- |
| Included public numbers in the offline walkthrough | Run locally. No participant contact or payment. |
| A private prompt, attachment, tool result or unknown source today | Refuse locally before any request-triggered network activity, reservation or logging of content. |
| A candidate with a minimum but no defensible proof of operator separation | Refuse. Treat unverified separation as unsafe. |
| A qualifying future route loses an operator | Pause. Recheck history, roster, verification and remaining budgets before moving any data. Stop if a check fails. |
| A training or compute job contains prompt-derived data | Refuse. A new job label cannot authorize disclosure. |

The current examples accept no user requests. The table is the future client's contract. Adding a checkbox, calling something “obfuscated” or passing a synthetic leak test cannot open private dispatch.

## What would move this forward?

Start with [research controls](sources/privacy.md), a public fixed-shape example and an independent transcript review. Record what changes between two public inputs, who can combine those changes and what a retry adds. A systematic input-dependent difference can reveal a flaw. Randomized messages can differ harmlessly between runs. Matching samples cannot prove that the distributions are identical.

[Find a privacy issue](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3Aprivacy) · [Security tests](../SECURITY.md) · [Back to the architecture](architecture.md)

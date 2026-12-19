# Inference · Produce a checked answer

**Question.** Can ordinary machines run the user's chosen model together, keep the prompt private and finish a useful task on time?

## Try one step

Run `python -m experiments.walkthrough`. A six-row matrix times the vector `[2, -1]` yields six possible scores. A returns `[2, -1]`. B returns `[3, 1, 3, -4]`. Even if B arrives first, the merged scores keep vocabulary order. The first maximum is at index 2, counting from zero.

Change the last score to −5 on paper. The selected index stays the same. The result must still be refused because the calculation differs. The example uses known answers in a single process, without a real model or independent operators.

## Build against this contract

- **Input.** A locally selected model revision and tokenizer, accepted history, exact operator plan, resource limits and an approved protection policy. Text, attachments and private session state belong to the requester.
- **Assignment.** A legal layer range or disjoint output rows, with every dependent tensor and previous state specified. Preserve sparse selections, positions, routing and precision. A protected design must cover input lookup, intermediate work, verification and output projection.
- **Decision.** Verify every required piece, reduction and cache change. Only the client selects the next token, saves the decision and authorizes the accepted prefix. Discard unaccepted speculative work.
- **Failure.** A missing row, wrong byte, late attempt, unknown owner separation or unauthorized data flow stops the step. Recovery reuses only authenticated committed history.

## Evidence needed

The published native targets, small contributor budget and end-to-end coding benchmark are [G1, G2 and G8](../../CHARTER.md). Measure prompt processing and token generation separately. Include protection, independent replay, retries and payment in the final workflow. Current public baselines establish none of those outcomes.

[Find inference work](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+inference%22) · [Technical reference](../contracts.md) · [First transport experiment](../../experiments/transport.md)

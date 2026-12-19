# Training · Advance one model version

**Question.** Can independent volunteers contribute to a training update that another party can check and resume without double-counting work or exposing the training examples?

## Try one step

Run `python -m experiments.walkthrough`. Start with a scalar weight of 1, prediction `w × x` and half squared error. The two public examples are `(1, 3)` and `(2, 4)`. Their gradients `x × (w × x − target)` are −2 and −4. The mean is −3. With a learning rate of one third, the new weight is 2.

This is a hand-checkable arithmetic control. It does not implement a training service, private data handling or checkpoint storage.

## Build against this contract

- **Input.** A fixed base checkpoint, optimizer state, step number, authorized public data manifest, operation order, seed policy, arithmetic profile and resource limits. A checkpoint records the model and state needed to resume.
- **Assignment.** A disjoint batch or specified portion of an update. Derive expected coverage independently. Pin reduction order, precision and rounding. Treat gradients, optimizer state and checkpoints as sensitive where they depend on private data.
- **Decision.** Check every required contribution and the reduction. Advance from exactly one parent checkpoint to one accepted child. Record credit at most once. Never let the fastest subset silently change the training data.
- **Failure.** An omitted example, duplicate update, incompatible parent, poisoned contribution, invalid check or missing authorization prevents publication of a new checkpoint. Resume from the last accepted parent with fresh attempt state.

## Evidence needed

Begin with public synthetic examples and a fixed update order. Compare against an independent single-process control. Exercise cancellation, reordering and recovery. Record update fidelity, useful examples per second, memory, traffic and checkpoint cost. Later training on a real model needs a frozen dataset, provenance and rights review, learning-quality target and safety evaluation. These criteria remain open.

**Private conversations never become training examples.** Gradients [can reveal original data](https://arxiv.org/abs/1906.08935). Secure aggregation alone cannot establish the privacy of checkpoints or the correctness of individual updates.

[Find training work](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+training%22) · [Privacy requirements](../privacy.md) · [Shared contracts](../contracts.md)

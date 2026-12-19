# Research roadmap

**All three tracks are open now.** [GitHub issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked) show who is working on what. This page defines milestones, dependencies and the evidence that would change a decision. Claim one small issue at a time.

## First milestone · One example and one failure per track

The [local walkthrough](../experiments/walkthrough.py) demonstrates hand-checked answers. Next, build independent controls that derive their own expected work. No work here requires a GPU, secrets, real prompts, cloud spending, private source access or public network traffic.

| Parallel work | First evidence | Stop or reject when |
| --- | --- | --- |
| [I1 · Inference](tracks/inference.md) | Verify a split projection independently, including typed state and a wrong byte that leaves the selected token unchanged. | Any unchecked row or changed state advances. |
| [TR1 · Training](tracks/training.md) | Reproduce an ordered update, checkpoint identity, restart and replay from a known parent. | Duplicate work, an incorrect gradient or an old parent advances the model. |
| [C1 · Compute](tracks/compute.md) | Specify an allowed operation, enforce input and resource limits, then check a reduction and its receipt. | A new operation, excess allocation or unauthorized effect is accepted. |
| [Q1 · Prompt privacy](privacy.md) | Inventory the cumulative view of a common operator, define refusals and review the conditions for a defensible minimum. | A claim counts keys as people, ignores retry history or assumes protection without proof. |
| [T1 · Transport](../experiments/transport.md) | Account for transfers and the slowest required arrival using an in-memory clock. | A missing dependency still produces a result, or the schedule already misses its budget with zero compute. |
| M1 · Placement | Exercise [memory planning](../experiments/planner.py) on unequal layers, reserved memory, illegal cuts and complete coverage. | Any machine is counted twice or overhead exceeds the donated capacity. |
| A1 · Integrity | Specify worker and verifier selection, shared control, combination, spending and recovery per dependency. | The argument relies on an unrelated proof or ignores failed attempts. |

Finish the [first milestone](https://github.com/ethan03805/permanentunderclass-network/milestone/1) by recording reviewed results and remaining gaps. It confers no release status. A second contributor reproduces the control, a failure and the key finding at an identified revision.

Browse [review files](reviews/) and [closed milestone issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aclosed+milestone%3A%22First+evidence+across+all+three+tracks%22) for findings, failures and the revisions used to reproduce them.

## Shared work after the first examples

- **Q2 · Protected execution.** After Q1, compare established mechanisms on one fixed public operation. Include the cost of input protection, checking, error handling and recovery. Review the [operator proof and enforcement](privacy.md) independently. A conditional or incomplete construction stays experimental.
- **TR2 · Training round.** After TR1, distribute public synthetic contributions among isolated local processes. Verify byte order, complete data coverage, optimizer state and restart. Before a larger trial, pre-register learning quality and drift limits, resource use and data provenance checks.
- **C2 · Isolated compute.** After C1, test one pinned operation in a resource-limited process. Exercise refusal, cancellation, cleanup, resource accounting and effect isolation. Review the sandbox separately before network use.
- **L1 · Local client.** Specify authenticated loopback access, request classification, refusal before egress, status, cancellation, decision recovery and sandboxed tool authorization. Cover S8–S11. A real request remains blocked until all gates apply.
- **V1 · Native execution.** After I1, separate dfin's range executor from networking. Compare every typed cut, output and next cache with a reference on tiny public fixtures. Reject missing shards and divergent hardware pairs. Record the first divergent byte.

Training and compute may progress independently of inference. Each must demonstrate the same admission, independent checking, transport, recovery and payment properties on its own execution graph. The tests below describe the longer inference plan and common release obligations.

## Integrate one verified inference step

| Work | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| V2 · Checked group | V1 | Implement the [example transaction](contracts.md#one-public-grouped-step) with two CPU processes and a separate verifier using independently loaded inputs. Force every rejection case. No contribution counts until consumed. A CPU-only control cannot establish GPU replay. |
| T2 · Onion integration | T1, V2 | Move one role at a time onto separate owned hosts on dedicated Tor. No direct-mode code in the product binary. Repeat egress, cancellation, byte and timing tests for every role on public controls only. |
| A2 · Directory and drawing | A1 | Freeze one certified test directory. Check consensus, rollback, eligibility and finite selection against exhaustive small cases. Perturb speed without changing fixed draws. Pass S4. |
| R1 · Recovery | T2, A2 | Implement provisional, decided and installed state with fake tickets. Drop each role at each transition. Compare with uninterrupted execution and pass S5 including crashes. |
| M2 · Real model path | M1, V2 | Pin revision, tokenizer, native format, legal shards and independent controls for each target. Expand one verified operator at a time through all layers, including sparse decisions, head and cache updates. Fail on missing coverage or semantic divergence. |

Use only public controls during development. Integrating isolated tests does not authorize live requests. Cross-device correctness takes priority over throughput. Unsupported pairs remain excluded until independently qualified.

## Measure on computers people own

1. **Freeze the cohort and task.** Inventory only coarse classes and approved aggregate totals. Include an ordinary four-core 8 GB host donating at most two cores and 2 GB. Trace the small host’s result into a verified committed generation before crediting G1. Record participating guests, physical hosts, independent operators where known, and checkers separately. Do not infer distinct owners from signatures.
2. **Replay one fixed workload.** After M2, T2 and R1, compare a pinned independent publisher reference, an unsplit control with distributed arithmetic, and checked distributed inference. Only test oracles may run a whole model. Test the [historical scale case](sources/project.md) separately if resources are authorized.
3. **Change one variable.** Compare stage count subject to memory and capture constraints. Then vary prefill chunks, retained caches, fixed draft width and return projection placement separately. Measure accepted tokens per step and per second, discarded work, memory, transfer, failures and wall-clock time. Stop an optimization on the first failed integrity test.
4. **Exercise churn.** Remove a middle worker during prefill, decode, repair and payment. Revoke a verifier. Reboot the requester between durable decision and installation. Require byte-identical verified continuation when authorized history, spares and budgets exist. Otherwise require explicit safe termination. Record the extra disclosure, draws and cost.

**Decision.** If the fast result relies on direct links, insufficient verification, an unqualified device, smaller weights or exclusion of the small volunteer, reject the result as release evidence. If honest replicas cannot agree, isolate the first divergence and requalify. If no feasible schedule remains, report which constraint binds.

## Release obligations

- **P1 · Accounting.** Begin with zero-value fixtures in parallel with R1. Specify the unit of useful CPU work and verifier cost, disputed work, draft waste, funding windows, reconciliation and refund invariants. Require independent protocol review before integrating any financial implementation.
- **P2 · Custody.** Test only with disposable private-chain funds until blind issuance, claims, recovery, independent guardians, reserve proofs, liabilities and legal clearance meet [the security contract](../SECURITY.md). Demonstrate two independent usable mints and operator removal. No new authorization for spending is implied by this plan.
- **D1 · Distribution.** Reproducibly build, verify signatures, serve onion mirrors and validate installation, updates and rollback defense on each platform. Exercise S7 from a clean machine. Test sustained operation with independent directory, mint, seeder and release operators.
- **F1 · Field trial.** Require all preceding gates applicable to the workload, including Q2 and independent review. Conduct a small approved public-Tor validation using public fixtures. Keep volume testing on dedicated infrastructure. For inference, freeze both native models and the coding assignment before timing. Match tool policy and context. For training and compute, first approve separate workload-specific trials for output quality, recovery, isolation, cost and useful throughput. Report failures and full time through the tested patch and settlement. Include cold setup separately and disclose all prerequisites. Require every applicable [charter goal](../CHARTER.md), including G9, in the same protected configuration. A public fixture through a readable baseline cannot substitute.

## Proposed reporting rule for inference F1

Pre-register a public, disposable source tree at a specific commit, issue text, tool permissions, deterministic test suite, model revisions, decoding policy, run count, timeout and stopping rules. Use the same independent grader on each paired control and distributed run. Keep hidden tests out of model inputs. A patch must apply cleanly, pass existing and task tests, and stay within the allowed file set.

Report every paired time and outcome per model. Mark timeout, incorrect output and safety refusal separately. A run passes the timing objective only with a verified correct patch within 600 seconds on a task whose conventional baseline is about 300 seconds. Freeze the interpretation of “about”, sample size and required repeatability before the trial. These statistical release choices remain open. A single fast run is insufficient.

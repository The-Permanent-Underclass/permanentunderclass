# Implementation plan

Work in small vertical slices. A row closes when a second contributor reproduces its evidence. Parallel work may use explicit fakes. No fake satisfies a later gate. Start with T1, M1 and V1 in parallel. The repository contains only the preliminary offline checks.

## Phase 1 · Eliminate impossible designs cheaply

| Work | Deliverable | Gate |
| --- | --- | --- |
| T1 · Transport | Implement the [transport-only trial](../experiments/transport.md) using isolated onion services and inert payloads. Start with one process per role. | Reproduce timing and byte counts. Pass S1 and S6. Report the best-case task floor by configuration. Reject schedules already over budget. |
| M1 · Placement | Extend [the planner](../planner.py) with an offline manifest reader, actual layer sizes and cache profiles. Test the reference host, 16–32 GB desktops, 64 GB or larger machines and existing accelerators. | Cover every tensor including boundary weights. Measure peak memory with safety reserve. Show a nonempty assignment fits a two-core, 2 GB CPU host or document why a smaller slice is needed. |
| V1 · Computation | Separate dfin's range executor from networking. Compare it against the archived typed contract on tiny public fixtures. Test missing weights, sparse cuts, rewind and the six-row split. | Pass S2 and S3. Demonstrate identical cut bytes, logits and next-step cache. Record differences by backend. No tolerance-based acceptance. |
| A1 · Threat review | Specify the actual grouped graph, exposure, cohort selection, verifier independence, evidence format, limits and failure transitions. | Account for every attempt and role in the stated capture target. Independent review and correspondence between the argument and implementation are required before untrusted operation. |

**First three contributions.** A transport engineer can build a byte-counting in-memory trace for T1. A model engineer can add a nonuniform, architecture-constrained cut fixture for M1. A verification engineer can supply two public deterministic projection fixtures for V1, one correct and one missing a row. Each is useful independently.

## Phase 2 · Get one correct verified step

| Work | Depends on | Deliverable and acceptance |
| --- | --- | --- |
| V2 · Checked group | V1 | Implement the [example transaction](architecture.md) with two CPU processes and a separate verifier using independently loaded inputs. Force every rejection case. No contribution counts until consumed. A CPU-only control cannot establish GPU replay. |
| T2 · Onion integration | T1, V2 | Move one role at a time onto separate owned hosts on dedicated Tor. No direct-mode code in the product binary. Repeat egress, cancellation, byte and timing tests for every role. |
| A2 · Directory and drawing | A1 | Freeze one certified test directory. Check consensus, rollback, eligibility and finite selection against exhaustive small cases. Perturb speed without changing fixed draws. Pass S4. |
| R1 · Recovery | T2, A2 | Implement provisional, decided and installed state with fake tickets. Drop each role at each transition. Compare with uninterrupted execution and pass S5 including crashes. |
| M2 · Real model path | M1, V2 | Pin revision, tokenizer, native format, legal shards and independent controls for each target. Expand one verified operator at a time through all layers, including sparse decisions, head and cache updates. Fail on missing coverage or semantic divergence. |

Keep controlled tests on public inputs while A1 remains open. Cross-device correctness takes priority over throughput. Unsupported pairs remain excluded until independently qualified.

## Phase 3 · Measure on computers people own

1. **Freeze the cohort and task.** Inventory only coarse classes and approved aggregate totals. Include an ordinary four-core 8 GB host donating at most two cores and 2 GB. Trace the small host’s result into a verified committed generation before crediting G1. Record participating guests, physical hosts, independent operators where known, and checkers separately. Do not infer distinct owners from signatures.
2. **Replay one fixed workload.** After M2, T2 and R1, compare a pinned independent publisher reference, an unsplit control with distributed arithmetic, and checked distributed inference. Only test oracles may run a whole model. Test the [historical scale case](sources/project.md) separately if resources are authorized.
3. **Change one variable.** Compare stage count subject to memory and capture constraints. Then vary prefill chunks, retained caches, fixed draft width and return projection placement separately. Measure accepted tokens per step and per second, discarded work, memory, transfer, failures and wall-clock time. Stop an optimization on the first failed integrity test.
4. **Exercise churn.** Remove a middle worker during prefill, decode, repair and payment. Revoke a verifier. Reboot the requester between durable decision and installation. Require byte-identical verified continuation when authorized history, spares and budgets exist. Otherwise require explicit safe termination. Record the extra disclosure, draws and cost.

**Decision.** If the fast result relies on direct links, insufficient verification, an unqualified device, smaller weights or exclusion of the small volunteer, reject the result as release evidence. If honest replicas cannot agree, isolate the first divergence and requalify. If no feasible schedule remains, report which constraint binds.

## Phase 4 · Complete the system

- **P1 · Accounting.** Begin with zero-value fixtures in parallel with R1. Specify the unit of useful CPU work and verifier cost, disputed work, draft waste, funding windows, reconciliation and refund invariants. Require independent protocol review before integrating any financial implementation.
- **P2 · Custody.** Test only with disposable private-chain funds until blind issuance, claims, recovery, independent guardians, reserve proofs, liabilities and legal clearance meet [the security contract](../SECURITY.md). Demonstrate two independent usable mints and operator removal. No new authorization for spending is implied by this plan.
- **D1 · Distribution.** Reproducibly build, verify signatures, serve onion mirrors and validate installation, updates and rollback defense on each platform. Exercise S7 from a clean machine. Test sustained operation with independent directory, mint, seeder and release operators.
- **F1 · Field trial.** Require all preceding gates and independent review. Conduct a small approved public-Tor validation using public fixtures. Keep volume testing on dedicated infrastructure. Freeze both native models and the coding assignment before timing. Match tool policy and context. Report failures and full time through the tested patch and settlement. Include cold setup separately and disclose all prerequisites. No production claim until all [eight goals](../CHARTER.md) pass together.

## Proposed reporting rule for F1

Pre-register a public, disposable source tree at a specific commit, issue text, tool permissions, deterministic test suite, model revisions, decoding policy, run count, timeout and stopping rules. Use the same independent grader on each paired control and distributed run. Keep hidden tests out of model inputs. A patch must apply cleanly, pass existing and task tests, and stay within the allowed file set.

Report every paired time and outcome per model. Mark timeout, incorrect output and safety refusal separately. A run passes the timing objective only with a verified correct patch within 600 seconds on a task whose conventional baseline is about 300 seconds. Freeze the interpretation of “about”, sample size and required repeatability before the trial. These statistical release choices remain open. A single fast run is insufficient.

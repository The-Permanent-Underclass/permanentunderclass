# Reconcile the Permanent Underclass designs

Use the [public documentation](https://permanentunderclass.me/technical) and the [archived decisions](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/spec/decisions.md) as the historical inference baseline. [D07–D09](../decisions.md) expand the scope and require prompt confidentiality and operator separation. The previous readable paths are public-test controls only. The [charter](../../CHARTER.md) restates the requirements here so outside contributors can work without access to private repos. Hardware studies offer useful counterexamples. They do not override this contract.

## What survived review

| Prior work | Keep | Limit |
| --- | --- | --- |
| [dfin](dfin.md) | Mixed-device benchmark, Rust interfaces for layer ranges, framing and cancellation tests | A client running head and tail changes the worker, memory and disclosure assumptions. |
| [Replicated stages](https://permanentunderclass.me/technical/inference) and [selection proof](https://permanentunderclass.me/technical/anonymity) | FP32 boundary state, exact integer indices, independent pledges, certified membership, bounded repair | The timing illustration and capture calculation apply to the earlier whole-stage protocol. Neither certifies grouped CPU work. |
| [Volunteer measurements](https://permanentunderclass.me/status) and [operator ledger](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/research/ergo-operator-coverage.md) | Small CPU assignments, independent GPU grouping, fixed arithmetic and expected coverage | Evidence covers components. A private Tor network on one host cannot characterize public Tor or independent operators. |
| [Single-host Ergo forward](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/research/ergo-solo-forward.md) | Demand a reference comparison beyond the most likely token | The two paths picked the same comma while 262,140 of 262,144 FP32 logits differed in bits. Distinguish model fidelity from exact replay under a single arithmetic contract. |
| [Full-machine study](https://github.com/ethan03805/permanentunderclass-node/blob/447c161cfab1a9cacc0d746ed76126e96722b6cf/manufacturing/architecture.md) | Treat the host operator as potentially hostile. Inventory plaintext, diagnostics and change of ownership. | Whole-model appliances and mandatory sealed compute violate this project's deployment requirements. |
| [Grouped home machines](https://github.com/ethan03805/permanentunderclass-hardware/blob/f8520ad8650a9abde169fa8b139eb9a7611a0851/research/distribution.md) | Real per-layer sizes, critical-path modeling, uploaded bytes, chunked verification and slowest-member timing | [Direct connections between homes](https://github.com/ethan03805/permanentunderclass-hardware/blob/f8520ad8650a9abde169fa8b139eb9a7611a0851/document/chapters/90-anonymity.md) reveal partners' addresses. Projected rates under that assumption do not transfer. Spot checks do not establish complete verification. |

## Two tests, two claims

The [packed fleet milestone](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/planning/completion-plan.md) pins [Ergo inputs](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/tools/ergo-reference/examples/prompt-inputs.json) at `5700ec7df58ec686f71aff5705e640c03aa530f9`. The 54-token public chat prompt asks “Why is the sky blue?” Greedy decoding stops at EOS 1 or 248 or after eight IDs. All 2,048 signed CPU guests must contribute verified, consumed results to one generation. Require independent GPU reproduction, dedicated Tor, no payments, independent guest/host inventory and separate cost accounting. That is a scale and fidelity test.

The [release benchmark](../../CHARTER.md) requires ordinary owned hardware, multiple independent operators, both native models, actual public Tor, verification and payment, and a working coding result. A VM can establish participation in the scale test. It cannot establish a distinct owner.

## Review boundary

The archived engine and hardware repositories are private. No private implementation, model artifact, account detail or operational configuration is needed for these exercises. The [older site](https://github.com/ethan03805/permanentunderclass-legacy/tree/298d4b1adfc9afc2141664d3245d623f40e7545f) describes dfin and donations. The web front ends supply no inference runtime. This is a design review of selected source paths, not an independent security certification.

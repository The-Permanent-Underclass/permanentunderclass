# Earlier build: what survived

The [archive](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/index.md) is the inference baseline; D07-D09 add training/compute, mandatory prompt privacy, operator separation. Numbers are reused, readable paths become controls.

| Prior | Keep | Limit |
| --- | --- | --- |
| [dfin](dfin.md) | mixed-device bench, Rust range/cancel/framing | client head+tail changes worker + memory + view |
| [replicated stages](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/inference.md) + [selection](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/anonymity.md) | F32 cuts, int indices, signed pledges, certified membership, bounded repair | timing + bound are whole-stage only |
| [measurements](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/status.md) + [operator coverage](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/research/ergo-operator-coverage.md) | small CPU slices, GPU group replay, fixed arithmetic, expected cover | one-host Tor != public Tor, != independent owners |
| [solo forward](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/research/ergo-solo-forward.md) | demand reference beats "same argmax" | 2 paths picked same comma, 262,140/262,144 logits differed in bits |
| [box study](https://github.com/ethan03805/permanentunderclass-node/blob/447c161cfab1a9cacc0d746ed76126e96722b6cf/manufacturing/architecture.md) | host is hostile: inventory plaintext, diag, ownership change | sealed appliance violates G1 |
| [grouped homes](https://github.com/ethan03805/permanentunderclass-hardware/blob/f8520ad8650a9abde169fa8b139eb9a7611a0851/research/distribution.md) | per-layer sizes, critical path, upload bytes, chunked check, slowest member | [direct home links](https://github.com/ethan03805/permanentunderclass-hardware/blob/f8520ad8650a9abde169fa8b139eb9a7611a0851/document/chapters/90-anonymity.md) leak partners; projected rates don't transfer |

## Two tests, two claims

**Scale + fidelity.** [Fleet milestone](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/docs/planning/completion-plan.md), [inputs pinned](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/tools/ergo-reference/examples/prompt-inputs.json) at `5700ec7`. 54-token public prompt ("why is the sky blue?"), greedy to EOS 1/248 or 8 ids, 2,048 signed CPU guests all feeding one generation, GPU replay, dedicated Tor, no pay. VM counts as a guest, not as an owner.

**Release (G8).** Owned boxes, 2+ owners, both target revisions, public Tor, check + pay, a patch that runs. Separate claims, separate numbers.

## Boundary

Archive + hardware repos are private; nothing here needs them to do the work. [Old site](https://github.com/ethan03805/permanentunderclass-legacy/tree/298d4b1adfc9afc2141664d3245d623f40e7545f) is prose + donations, no runtime. Source-level review, not a cert.

[Roadmap](../roadmap.md) · [Contracts](../contracts.md) · [Why](../../WHY.md)

# Earlier build: what survived

Archive `a4ac5c6` is the inference baseline. D07-D09 add training/compute, mandatory prompt privacy, operator separation. Numbers get reused; the readable token path becomes a control.

| Prior | Keep | Limit |
| --- | --- | --- |
| dfin | mixed-device bench, Rust range/cancel/framing | client head+tail changes worker + memory + view |
| replicated stages + selection proof | F32 cuts, int indices, signed pledges, certified membership, bounded repair | timing + bound are whole-stage only |
| measurements + operator-coverage ledger | small CPU slices, GPU group replay, fixed arithmetic, expected cover | one-host Tor != public Tor, != independent owners |
| solo forward study | demand a reference beyond "same argmax" | 2 paths picked the same comma while 262,140 of 262,144 F32 logits differed in bits |
| full-machine study (`-node`) | host is hostile: inventory plaintext, diag, ownership change | sealed appliance violates G1 |
| grouped homes (`-hardware`) | per-layer sizes, critical path, upload bytes, chunked check, slowest member | direct home-to-home links leak partners; projected rates don't transfer |

## Two tests, two claims

**Scale + fidelity.** Fleet milestone, prompt inputs at `5700ec7`: 54-token public prompt ("why is the sky blue?"), greedy to EOS 1/248 or 8 ids, 2,048 signed CPU guests all feeding one generation, GPU replay, dedicated Tor, no pay. A VM counts as a guest, not as an owner.

**Release (G8).** Owned boxes, 2+ owners, both target revisions, public Tor, check + pay, a patch that runs. Separate claims, separate numbers.

## Boundary

The archive, dfin, `-node` and `-hardware` are separate repos; nothing here needs them to do the work. The old site is prose + donations, no runtime. Source-level review, not a cert.

[Roadmap](../roadmap.md) · [Contracts](../contracts.md) · [Why](../../WHY.md)

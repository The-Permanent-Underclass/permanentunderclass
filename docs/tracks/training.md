# Training: advance one weight version

Can a few volunteers move a checkpoint forward, have it checked, and survive a restart without applying it twice or leaking the batch?

## One step

`python -m experiments.walkthrough`. `w=1`, pred `w*x`, half-squared error. Examples `(1,3)`, `(2,4)`. Grads: `1*(1-3)=-2`, `2*(2-4)=-4`. Mean -3, lr 1/3 -> `w=2`. Two pieces in, one weight out, and A's grad alone can't move it.

## Contract

- **In.** Parent checkpoint, optimizer state, step, data manifest (digest per shard), op order, seed policy, precision profile, caps.
- **Slice.** Disjoint batch range. Expected coverage derived from the manifest, not from what workers report. Reduction order + rounding pinned. Treat grads/opt-state/child as private when they touch private rows.
- **Commit.** Parent -> one child. Credit once. Fastest subset can't quietly rewrite the manifest.
- **Stop.** Missing example, dup update, wrong parent, poisoned grad, bad check, missing auth. Resume from last accepted parent, fresh attempt state.

## Checks that matter

- replay {batch slice, order, lr, seed} -> byte-equal grad, then byte-equal child
- apply twice -> rejected (same step, same parent)
- reordered reduction -> either same bytes (defined order) or explicit mismatch, never silent
- kill at each edge: after apply-before-ack, after ack-before-settle

## Scale target

Same class as inference: a frontier MoE, 1 update = LoRA/adapter or one layer group per contributor, not a full dense grad. Report useful examples/s, bytes moved, checkpoint write cost, peer RAM. Real runs need a frozen dataset + rights + eval gates before they count.

**Prompts never become rows.** Grads invert to text ([1906.08935](https://arxiv.org/abs/1906.08935)); secure aggregation alone doesn't save you if the child checkpoint memorized the batch.

[Training issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+training%22) · [Privacy](../privacy.md) · [Contracts](../contracts.md)

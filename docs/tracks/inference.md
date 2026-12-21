# Inference: produce a checked answer

Can owned boxes run the target model together, keep the prompt private, finish a real task on time? In that order.

## One step

`python -m experiments.walkthrough`. Score = `2x - y` per row of a 2-col matrix times `[2,-1]`. A owns rows 0-1 -> `[2,-1]`. B owns rows 2-5 -> `[3,1,3,-4]`. Merge in vocab order: argmax 2 (first max wins). B arrives first, order still holds. Change the last score to -5: argmax unchanged, result still refused, because the bytes disagreed.

## Contract

- **In.** Pinned revision + tokenizer, accepted prefix, plan, caps, policy.
- **Slice.** Layer range or disjoint output rows. Crossing tensors typed: F32 hidden `[T,H]`, int32 positions, KV slice, expert ids, router weights, draft mask. Sparse picks + precision preserved.
- **Commit.** Client verifies each dep, merges, samples local, journals before reveal. Spec rows charged, dropped unless verified.
- **Stop.** Missing row, 1 flipped bit, late attempt, unknown separation, unexpected flow. Recovery replays the committed prefix only.

## Target class

Not a model list: 4-bit weights >=200 GB. Dense ~400B or MoE ~1T, 256k vocab, 32k hidden, shared + sparse layers. Pin two revisions with the publisher's precision at test time. Numbers that hurt: 1 MiB per sampling pos (256k F32), 32 KiB/row hidden, 839 ms + 26 ms at 10 Mbit/s. [Byte table](../contracts.md#costs-to-measure)

## What decides it

600 s/turn end to end (G8). 8 stages, R=5 -> 17 crossings = 1.7 s idle @100 ms. +350 ms compute = 2.05 s/step, so 1k tokens needs ~4 accepted/step (unmeasured). Drops: 3 replicas x 3 draws = 0.008, 5 x 6 = 0.00048, 5 x 10 = 0.02016. Budget shrinks with every retry.

[Inference issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22help+wanted%22+-label%3Ablocked+label%3A%22track%3A+inference%22) · [Contracts](../contracts.md) · [T1](../../experiments/transport.md) · [Charter](../../CHARTER.md#guarantees)

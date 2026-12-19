# Petals and Hivemind

**Decision.** Reimplement placement and recovery ideas behind Permanent Underclass interfaces. Keep both runtimes out of the client and worker dependency trees.

Reviewed [Petals `22afba6`](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/LICENSE#L1-L21) and [Hivemind `213bff9`](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/LICENSE#L1-L21), the exact revision [Petals pins](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/setup.cfg#L34-L52). Both carry the MIT license. Preserve the applicable copyright and permission notices if a later change includes upstream code. This review reads source only.

## What transfers

| Upstream mechanism | Proposed adaptation | Required check |
| --- | --- | --- |
| [Place consecutive blocks where capacity is scarce](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/block_selection.py#L12-L68) | Estimate coverage of each certified stage from aggregate capacity. Suggest where an idle volunteer can add capacity between directory epochs. Keep existing sessions pinned. | Remove a site's contribution. Reject any planned move that leaves a gap or too few eligible replicas. |
| [Model communication cost, compute and cache pressure](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/routing/sequence_manager.py#L217-L300) | Compare candidate stage boundaries offline on synthetic or approved aggregate measurements. Charge for the slowest required replica, pledge, evidence and upload. Require enough memory for the reserved context. | Change a peer's claimed speed to an arbitrarily high value. Holding certified eligibility, weights and random draws fixed must produce identical participants, including replacements. |
| [Reserve attention cache](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/handler.py#L149-L182) and [replace a failed span](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/inference_session.py#L364-L391) | Reserve bounded memory per session. Replace only the failed replica when the recovery rules allow it. Replay authenticated, committed inputs for its exact range. Keep speculative rows out of recovery history. | Drop the middle worker before and after commit. Resume only when the recovered cache and next output match the uninterrupted control byte for byte. Reject late responses from the old attempt. |
| [Greedy drafting](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/models/llama/speculative_model.py#L27-L89) and [rewind tests](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/tests/test_speculative_generation.py#L20-L85) | First use a public, deterministic draft fixture. Check a fixed-width block with the full replicated target. Only its verified accepted prefix may advance state. | Force rejection at every draft position, early EOS, full acceptance and a retry. Compare committed bytes, positions, next logits and settlement records against the expected execution. Verify no duplicate charge on retry. |

## Keep placement separate from selection

An offline planner takes the layer sizes, legal boundaries, cache budgets, aggregate capacity and link scenarios. It returns a proposed stage plan or an explicit coverage gap. Its output contains no peer IDs. A plan needs separate review and directory certification before deployment.

Only the client's approved selection rule maps that plan to participants. Petals [chooses a shortest path and can log it](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/routing/sequence_manager.py#L161-L215). Applying that choice to anonymous volunteers would change who gets selected. Repeatedly drawing routes until a fast one appears has the same problem. Never silently reduce the replica count, skip verification or redraw outside the conversation's repair budget.

## Exclude the public swarm

Petals [defaults](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/config.py#L9-L35) include [public DNS and IP bootstrap addresses](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/constants.py#L3-L16), route logging and no finite retry cap. Hivemind [client mode still creates a peer-to-peer transport](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/hivemind/dht/node.py#L187-L204) with [NAT and relay options](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/hivemind/p2p/p2p_daemon.py#L83-L106). A private bootstrap list alone cannot enforce onion-only traffic.

Test with public fixtures on an isolated network. Block the Tor connection during discovery, generation and repair. Require a bounded stop, zero application attempts at direct DNS or public peer connections, and no route or tensor contents in logs. Treat [cached inputs](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/inference_session.py#L110-L151) as sensitive even when they contain only intermediate values.

## Measurement boundary

[Petals Table 2](https://arxiv.org/html/2312.08361v1#S4.SS2) reports 2.29 and 1.57 sequential steps per second on three T4 GPUs at 100 Mbit/s with under 5 ms and 100 ms round trips respectively. The test used Llama 2 70B, a single sequence of length 128 and controlled network conditions. It motivates a latency sweep. It provides no speed estimate for replicated inference over Tor.

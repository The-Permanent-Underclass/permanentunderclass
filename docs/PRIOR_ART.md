# Prior Art: What We Adopt and Reject

Permanent Underclass builds directly on proven mechanisms from **EXO** and **Petals / Hivemind** while stripping out their clearnet discovery, prompt-fanout leaks, and speed-biased routing. We reimplement against [ARCHITECTURE.md](../ARCHITECTURE.md) and [docs/PROTOCOL.md](PROTOCOL.md) rather than wrapping their network layers.

## EXO

Pinned reference: [exo-explore/exo @ a60b956](https://github.com/exo-explore/exo/commit/a60b95698ca81737d367443674dd5563cbc9559b) (Apache-2.0).

### Adopt

| Mechanism | Upstream reference | How we use it |
| --- | --- | --- |
| **Pending-allocation accounting & usable RAM cap** | [placement.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/master/placement.py#L223-L295) | Reserve weights + KV at full context + runtime + workspace; subtract in-flight loads before accepting a new reservation. |
| **Largest-remainder split & contiguous ranges** | [placement_utils.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/master/placement_utils.py#L47-L75), [L203-L230](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/master/placement_utils.py#L203-L230) | Compute stage spans using exact per-layer byte sizes from the model manifest, not uniform layer averages. |
| **Per-architecture missing-weight check** | [utils_mlx.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/utils_mlx.py#L188-L211), [auto_parallel.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/auto_parallel.py#L40-L79) | Validate the exact expected tensor list (including shared/boundary tensors) for an assigned slice before advertising readiness. |
| **Shared-key selection & index transfer** | [glm/sharding.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/models/glm/sharding.py#L138-L161), [pipeline.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/engines/mlx/sharding/pipeline.py#L56-L79) | Explicitly type shared attention keys and int32 index transfers across pipeline cuts (`24 KiB` keys + `8 KiB/row` at 2,048 positions). |

### Reject

- **Prompt fanout to every worker** ([serving.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/worker/serving.py#L310-L355), [text_generation.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/shared/types/text_generation.py#L98-L129)): Middle stages receive typed tensor cuts only, never raw prompt text or tool schemas.
- **Clearnet LAN/mDNS/IPv4 discovery** ([discovery.rs](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/rust/networking/src/discovery.rs#L81-L112), [listening_socket.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/api/listening_socket.py#L15-L38)): Violates `INV-3` (`S1`).
- **Peer ranking by advertised speed/progress** ([placement.py](https://github.com/exo-explore/exo/blob/a60b95698ca81737d367443674dd5563cbc9559b/src/exo/master/placement.py#L410-L490)): Allows malicious donors to attract traffic by lying about throughput (`S4`).

---

## Petals + Hivemind

Pinned references: [Petals @ 22afba6](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/LICENSE#L1-L21) (MIT), [Hivemind @ 213bff9](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/LICENSE#L1-L21) (MIT).

### Adopt

| Mechanism | Upstream reference | How we use it |
| --- | --- | --- |
| **Scarce-block placement** | [block_selection.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/block_selection.py#L12-L68) | Recommend under-served layer ranges to newly joining donors based on aggregate swarm coverage without migrating live sessions. |
| **Per-session KV reserve & failed-span replacement** | [handler.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/handler.py#L149-L182), [inference_session.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/inference_session.py#L364-L391) | Reserve KV cache per session; on mid-turn donor failure, replace only the failed stage span and replay the committed prefix (`S5`). |
| **Speculative draft & verified rewind** | [speculative_model.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/models/llama/speculative_model.py#L27-L89), [test_speculative_generation.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/tests/test_speculative_generation.py#L20-L85) | Fixed-width draft generation amortizing WAN Tor RTT; only verified prefixes persist and rejected draft rows are rewound cleanly. |

### Reject

- **Public clearnet DHT/DNS/IP bootstrap & NAT relays** ([config.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/config.py#L9-L35), [constants.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/constants.py#L3-L16), [p2p_daemon.py](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/hivemind/p2p/p2p_daemon.py#L83-L106)): Violates `INV-3` (`S1`).
- **Shortest-path RTT peer routing & unbounded retries** ([sequence_manager.py](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/routing/sequence_manager.py#L161-L215)): Enables Sybil speed-gaming and infinite retry loops (`S4`).

### Scale anchor

- [Petals paper Table 2](https://arxiv.org/html/2312.08361v1#S4.SS2): Llama-2 70B on 3× T4 GPUs achieved 2.29 steps/s (<5 ms RTT) and 1.57 steps/s (100 ms RTT). Demonstrates why WAN inference is RTT-bound and why speculative decoding + chunked prefill are mandatory over Tor.

[Architecture](../ARCHITECTURE.md) · [Protocol](PROTOCOL.md) · [Invariants](../INVARIANTS.md)

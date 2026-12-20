# Petals + Hivemind: what we take

Pinned [Petals 22afba6](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/LICENSE#L1-L21), [Hivemind 213bff9](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/LICENSE#L1-L21) (the rev Petals [pins](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/setup.cfg#L34-L52)), MIT both. Source read.

## Take

| Mechanism | Our version | Test |
| --- | --- | --- |
| [scarce-block placement](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/block_selection.py#L12-L68) | coverage per stage from aggregate capacity; suggest, don't migrate live sessions | remove a site -> no gap, replicas >= R |
| [cost model](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/routing/sequence_manager.py#L217-L300) | offline cut search: slowest required replica, pledge, evidence, upload, KV at reserved ctx | peer claims 10x speed -> same roster, same draws |
| [cache reserve](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/server/handler.py#L149-L182) + [replace failed span](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/inference_session.py#L364-L391) | reserve per session, swap only the failed replica, replay committed inputs, spec rows never in recovery | kill mid before/after commit -> byte-identical next token; late old reply rejected |
| [greedy draft](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/models/llama/speculative_model.py#L27-L89) + [rewind tests](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/tests/test_speculative_generation.py#L20-L85) | public deterministic draft fixture, fixed width, only verified prefix advances | reject at pos 0..k, early EOS, full accept, retry: bytes, pos, next logits, one charge |

## Placement != selection

Planner eats layer sizes, legal cuts, cache budget, aggregate capacity, link scenarios -> plan or gap. No peer ids in its output. Only the client's seeded draw maps plan -> peers. Petals [shortest path + log](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/routing/sequence_manager.py#L161-L215) and draw-till-fast is the anti-pattern: it moves draws. Never silently cut replicas.

## Public swarm stays out

Petals [defaults](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/config.py#L9-L35): [DNS/IP bootstrap](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/constants.py#L3-L16), route logging, no retry cap. Hivemind [client mode still builds p2p](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/hivemind/dht/node.py#L187-L204) with [NAT/relay](https://github.com/learning-at-home/hivemind/blob/213bff98a62accb91f254e2afdccbf1d69ebdea9/hivemind/p2p/p2p_daemon.py#L83-L106). Private bootstrap list != onion-only. Test: cut Tor during discover/gen/repair -> bounded stop, 0 direct DNS/peer attempts, no route/tensor in logs. [Cached inputs](https://github.com/bigscience-workshop/petals/blob/22afba627a7eb4fcfe9418c49472c6a51334b8ac/src/petals/client/inference_session.py#L110-L151) are still sensitive.

## Scale anchor

[Petals T2](https://arxiv.org/html/2312.08361v1#S4.SS2): 2.29 / 1.57 steps/s, 3x T4, 100 Mbit/s, RT <5 ms / 100 ms, Llama-2 70B, seq 128. Reason for a latency sweep, not a Tor estimate.

[EXO](exo.md) · [dfin](dfin.md) · [Privacy](privacy.md)

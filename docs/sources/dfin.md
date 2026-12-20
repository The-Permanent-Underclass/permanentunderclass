# dfin + archived engine: what we reuse

Pinned: dfin `7d22a3f`, archived engine `a4ac5c6`. Benchmark on fixtures, don't inherit the trust model. Source + recorded results read, no engine run.

| Snapshot | Take | Limit |
| --- | --- | --- |
| `client/engine.rs` L1156-1220, `stage/engine.rs` L174-296 | client does head+tail; worker loop: contiguous range, position check, session cache, timed read so async GPU counts | 2-box run: 16.2 tok/s wifi vs 19.8 solo, TCP+FP16; phase1 found a token divergence |
| `dfin-net/privacy.rs` L1-60, `stream.rs` L154-192, `engine.rs` L712-743 | onion-only dial, SOCKS stream isolation, pinned keys, fresh req ids, cancel kills provisional, conv rules separate from HTTP lifetime | workers see state; timing links reqs; `client/directory.rs` L42-98 trusts 1 hub; failover+verify open |
| `engine/src/shards.rs` L389-446, `stage.rs` L163-243 + L738-832 | manifest vs trusted model id, layer ownership + schema, keep F32 state / int picks / pos / draft width / accepted rows | remote worker can authenticate and still lie; the volunteer run sends readable token ids to entry |
| `proofs/README.md` L43-55 | fixed coalition, share per draw | dfin `directory.rs` L177-242 prefers few hops + low RTT, so it can't inherit the bound. A cluster is 1 domain |

## Gate tests before a worker lands

1. **Isolation under failure.** Extend `dfin-net/tests/tor_transport.rs` L97-169: dead onion, wrong pinned key, dead proxy -> 0 direct, 0 target DNS. Reuse `dfin-proto` bounded frame reads L513-556: reject a big header before payload alloc. Loop disconnects, sessions back to baseline. (dfin's pinned Linux CI failed 2 disconnect tests; cause still open.)
2. **State equality.** Fix weights/ctx/tokens/history. FP32 cuts + logits vs unsplit on the same backend, incl. sparse attn past 2,048. `engine/tests/replicas.rs` L20-39 covers discarded draft rows. Any changed pick, logit bit or stale cache rev = reject. Per backend.
3. **Recovery + useful speed.** Kill the middle after a committed token: identical continuation or clean stop. Compare 1 host / 2 LAN / Tor testnet on one model+job: cold start, TTFT, p50/p95 per accepted token, bytes, verify delay, failed attempts.

## Notices

dfin `Cargo.toml` L14-18 declares Apache-2.0, the tree has no standalone LICENSE: ship Apache-2.0, mark edits. Keep llama.cpp MIT + archive notices if code moves. Model licenses checked per target.

[EXO](exo.md) · [Petals](petals.md) · [Earlier build](project.md)

# Glossary

Core terms used across Permanent Underclass specs and code.

| Term | Meaning |
| --- | --- |
| **arithmetic class** | A pinned hardware + kernel profile (e.g., identical GPU arch + deterministic CUDA/cuBLAS config, or pinned CPU AVX2 kernel) within which floating-point replay is bit-exact. |
| **attempt** | One active execution instance of a step or stage assignment with a unique `attempt_id`. A reconnect or failover always opens a new attempt. |
| **BLAKE3 shard** | An immutable `safetensors`/GGUF layer slice or dataset chunk addressed by its BLAKE3 Merkle root digest. |
| **committed prefix** | The sequence of verified tokens, sampler state, and KV anchors durably journaled by the client before revealing output. All failover replays start here. |
| **cut** | The typed tensor boundary crossing between two consecutive pipeline stages (`hidden_states`, `position_ids`, MoE `expert_ids` + `router_weights`, `kv_anchor`). |
| **DiLoCo** | Distributed Low-Communication training: workers run `H` local inner optimizer steps independently before synchronizing one compressed outer pseudo-gradient. |
| **donor** | A node contributing consumer GPU, CPU, RAM, or shard-seeding capacity to the network. |
| **generation** | Monotonically increasing counter incremented whenever a session performs failover replacement and replays from the committed prefix. |
| **INV-1 – INV-8** | Frozen architectural invariants defined in [INVARIANTS.md](../INVARIANTS.md). |
| **outer pseudo-gradient** | In DiLoCo, `theta_parent - theta_local` computed after `H` local inner steps and submitted for Byzantine-robust outer aggregation. |
| **replay audit** | Independent re-execution of a contributor's claimed training inner steps or inference stage from pinned inputs/seeds to catch cheating. |
| **S1 – S10** | Negative security tests defined in [SECURITY.md](../SECURITY.md). |
| **spot-check** | Optimistic probabilistic verification that replays a random subset of inference steps/cuts on an independent donor and validates exact discrete indices + bounded FP tolerance. |
| **stage** | A contiguous range of transformer layers `[start, end)` hosted by a donor node. |
| **Tier 0** | Network-anonymous / public-data execution mode: Tor v3 onion transport + local tokenize/sample, explicitly disclosing that route operators observe intermediate activations. |
| **Tier 1** | Confidential execution mode: requires locally verified hardware TEE attestation or approved cryptographic execution; fails closed locally if unavailable. |

[README](../README.md) · [Invariants](../INVARIANTS.md) · [Architecture](../ARCHITECTURE.md)

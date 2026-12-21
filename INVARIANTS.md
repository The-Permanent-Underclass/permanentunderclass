# Architectural Invariants

> To democratize frontier open-weight AI by building a secure, anonymous distributed network that turns ordinary computers people already own into shared infrastructure for inference and training.

These eight invariants are the foundation of the network. Implementation details, libraries, and schedules evolve; these boundaries do not silently bend. Changing an invariant requires an ADR in [docs/ADR.md](docs/ADR.md) and maintainer sign-off.

## Core invariants

| ID | Invariant | Non-negotiable requirement |
| --- | --- | --- |
| `INV-1` | **Dual-workload core** | One shared network for **distributed inference** (frontier dense & MoE models, ≥200 GB at 4-bit up to ~1T+ MoE) and **distributed training** (pretraining + fine-tuning) across heterogeneous consumer/donor hardware. No single donor holds a full frontier model. |
| `INV-2` | **Permissionless & censorship-resistant** | Zero accounts, zero KYC, zero centralized model-hub runtime dependency. Weights, checkpoints, and public training datasets are BLAKE3 content-addressed Merkle shards mirrored and fetched peer-to-peer. No single organization or maintainer holds a kill switch. |
| `INV-3` | **Network anonymity by default** | All production peer-to-peer traffic (discovery, shard fetch, RPCs, verification, repair) runs over **Tor v3 onion circuits** (or an approved anonymous overlay) with per-session stream isolation and pinned Ed25519 peer identities. Zero clearnet fallback, zero external DNS lookups, client dials out only. Loopback/LAN harnesses are compile-time test-only and stripped from production binaries (`S1`). |
| `INV-4` | **Tiered confidentiality (fail-closed)** | **Tier 0 (Network-Anonymous / Public-Data Mode):** Unlinkable Tor sessions, local tokenization/sampling, zero protocol-level prompt logging, **no claim of content confidentiality against colluding route operators** (default for public-data distributed training and non-confidential inference). **Tier 1 (Confidential Mode):** Requires hardware-attested confidential compute (verified GPU/CPU TEEs) or a benchmarked cryptographic scheme (MPC/HE) meeting defined latency/memory gates. Client fails closed locally if no Tier 1 route exists; never silently downgrades to Tier 0. Inference prompts are never ingested into training pipelines. |
| `INV-5` | **Verified inference & failover** | Never trust unchecked remote outputs. Verify via **same-arithmetic-class deterministic replay** or **optimistic probabilistic spot-checking with bounded numerical tolerance** (plus exact integer checks on discrete token and MoE router indices). Client commits `(prefix, sampler_state, cache_anchors)` locally before revealing tokens; mid-turn failures abort the attempt, exclude failed peers for the session, and replay from the last committed prefix. |
| `INV-6` | **Verifiable, Byzantine-resilient training** | Every training round binds `(parent_checkpoint_digest, data_manifest_digest, step_id, hyperparams) -> child_checkpoint_digest` idempotently (no double-apply on retry). WAN aggregation (DiLoCo outer steps or async all-reduce) enforces **Byzantine-robust filtering** (norm clipping, coordinate trimmed mean / geometric median, held-out validation gating) plus **probabilistic replay audits** of contributor updates. |
| `INV-7` | **Donor host safety** | Lending hardware never grants remote code execution. Workers run a **closed, versioned tensor/model op set** in an isolated subprocess with read-only weight mounts, hard RAM/VRAM/CPU/time caps, and **zero direct network access** (only the transport daemon holds sockets/Tor). |
| `INV-8` | **Reciprocity first, anonymous incentives later** | Core network (`v0.1`–`v1.0`) operates permissionlessly on volunteer and reciprocal compute sharing with zero wallet, mint, or legal blockers on the critical path. Any future paid settlement layer is a decoupled, non-custodial, privacy-preserving plugin (e.g., Monero / blind e-cash) that cannot leak route topology. |

## Hardware tiers

Consumer machines contribute according to what they can execute without stalling the critical path:

| Tier | Typical hardware | Active roles |
| --- | --- | --- |
| **Compute donor (GPU)** | Consumer GPU (≥8 GB VRAM) or Apple Silicon unified memory (≥16 GB) | Active inference pipeline stages, speculative draft/verify, DiLoCo training workers, spot-check verification. |
| **Compute donor (CPU / high-RAM)** | Desktop/home server (≥16 GB RAM, AVX2/NEON) | MoE sparse expert shards, CPU inference stages, checkpoint/gradient aggregation, asynchronous training workers. |
| **Light contributor** | Laptop (8 GB RAM, 4 cores, no GPU) | Client (tokenization, sampling, routing, orchestration), content-addressed shard seeding, relay/directory caching, lightweight LoRA/adapter workers. |

## Anonymity & confidentiality boundaries

Network anonymity and content confidentiality are distinct properties and are never conflated:

1. **Address & identity anonymity (`INV-3`):** Hides *who* is running a job or donating capacity from peers, ISPs, and model hosts. Achieved in Tier 0 and Tier 1 via Tor v3 onion circuits, ephemeral session IDs, stream isolation, and zero accounts.
2. **Content confidentiality (`INV-4`):** Hides *what* prompt or private dataset is being computed from the machines executing the math.
   - Standard split inference exposes intermediate activations to middle workers; middle-layer activations can be inverted to recover text ([arXiv:2503.09022](https://arxiv.org/abs/2503.09022)). Standard distributed training exposes gradients that invert to training batches ([arXiv:1906.08935](https://arxiv.org/abs/1906.08935)).
   - Pure cryptographic inference (MPC/HE) is currently orders of magnitude too slow for frontier MoEs over WAN: e.g., PUMA ran LLaMA-7B at 200.47 s/token on 3×128-thread, 1 TB RAM servers ([PUMA](https://arxiv.org/pdf/2307.12533v3#page=9)), and Sylph ran Llama-3-8B at 18 s/token on 8× RTX PRO 6000 GPUs ([Sylph](https://arxiv.org/html/2601.18511v2)).
   - Therefore, Tier 0 ships immediately for public pretraining and network-anonymous inference with explicit disclosure that route operators observe activations, while Tier 1 enforces hardware-attested TEEs (or future viable MPC/HE) with strict fail-closed admission.

## Explicit non-goals

The network does **not** claim to protect against:

- **Global passive adversary:** An attacker observing both ends of Tor circuits simultaneously can correlate timing and traffic volume.
- **Compromised client endpoint:** Malware or keyloggers on the requester's own machine bypass every network guarantee.
- **Voluntary PII in Tier 0 prompts:** Putting identifying secrets inside a prompt routed on Tier 0 exposes that text to operators who invert activations. Use Tier 1 for confidential prompts.
- **Arbitrary remote code execution ("generic compute"):** This is a distributed inference and training network, not a general-purpose untrusted code execution grid.
- **Sybil-proof anonymous operator identity without cost:** In an open permissionless Tor network, no cryptographic check can prove two onion addresses belong to different humans. Security against colluding operators relies on randomized route selection, spot-check verification (`INV-5`), Byzantine-robust training aggregation (`INV-6`), and Tier 1 attested/cryptographic execution (`INV-4`).

## Change control

- Modifying `INV-1` through `INV-8` requires a `decision` issue, an entry in [docs/ADR.md](docs/ADR.md) documenting the tradeoff and rollback path, and maintainer approval.
- Feature PRs must satisfy all invariants and must never weaken `S1`–`S10` checks in [SECURITY.md](SECURITY.md) to pass a benchmark.

[Architecture](ARCHITECTURE.md) · [Protocol](docs/PROTOCOL.md) · [Training](docs/TRAINING.md) · [Roadmap](ROADMAP.md) · [Security](SECURITY.md)

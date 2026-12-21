# Architecture Decision Records

Concise record of settled architectural decisions. To propose a change to any entry or to [INVARIANTS.md](../INVARIANTS.md), open a `decision` issue first.

| ID | Decision | Rationale & Tradeoff |
| --- | --- | --- |
| `ADR-001` | **Scope locked to Distributed Inference + Distributed Training.** Generic "Compute" track removed. | Focuses all engineering on frontier open-weight inference (Petals successor) and collective distributed training. Avoids building an unrelated untrusted code execution grid. |
| `ADR-002` | **Two-plane architecture: Rust control/transport + Python/PyTorch ML worker (optional native inference workers).** | Rust handles untrusted wire framing, Tor v3 transport, BLAKE3 shard verification, and process supervision safely. PyTorch gives immediate day-0 frontier MoE model support and autograd for distributed training without reimplementing every new architecture in C++/Rust. |
| `ADR-003` | **Tiered Confidentiality (`INV-4`) replaces deadlocked information-theoretic prompt privacy.** | Pure MPC/FHE on 1T MoEs over WAN is 4–6 orders of magnitude too slow today, and proving operator independence anonymously without Sybil cost is impossible. Tier 0 ships immediate Tor network anonymity for public pretraining and non-confidential inference with honest disclosure; Tier 1 enforces attested TEEs (or future viable MPC/HE) and fails closed. |
| `ADR-004` | **Practical verification (`INV-5`) replaces 100% cross-hardware byte-exact replay and mandatory `R=5` full replication.** | Cross-backend FP32/BF16 matmul (CPU vs. GPU) is never bit-identical, and `R=5` replication on a 1T MoE demands 3–6 TB RAM per route. Combining same-arithmetic-class exact replay with optimistic probabilistic spot-checking (bounded FP tolerance + exact discrete indices) makes consumer-scale verification real. |
| `ADR-005` | **WAN-tolerant DiLoCo / Local-SGD + pipeline parallelism + Byzantine aggregation for training (`INV-6`).** | Synchronous per-step All-Reduce cannot survive Tor WAN RTTs, and raw averaging fails under a single malicious peer. Outer-step DiLoCo (`H = 50–500` inner steps) + commit-reveal + coordinate trimmed mean / validation gating + probabilistic replay audits makes untrusted consumer pretraining viable. |
| `ADR-006` | **Reciprocity-first core (`INV-8`); Monero/blind-mint incentives and multi-authority governance decoupled to `M4`.** | Coupling v0.1 network bring-up to two independent 5-of-7 Chaumian Monero mints, 7 directory authorities, and legal reviews blocks shipping for years. Core inference and training ship first on volunteer/reciprocal sharing with a clean pluggable settlement boundary later. |
| `ADR-007` | **Apache-2.0 outbound license.** | Matches EXO and standard systems/ML ecosystems; retain MIT notices if adapting Petals/Hivemind algorithms. |

[Invariants](../INVARIANTS.md) · [Architecture](../ARCHITECTURE.md) · [Roadmap](../ROADMAP.md)

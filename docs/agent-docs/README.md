# Deep Module Reference (For Agents & Maintainers)

These long-form technical references were written during the initial `M0`–`M1` implementation. They document internal struct layouts, edge cases, and threat-model details for coding agents and maintainers diving deep into a single crate.

**New to the project?** Start with the 2-minute [Codebase Map](../CODEBASE_MAP.md) instead.

| Reference | Covers |
| --- | --- |
| [pu-proto.md](pu-proto.md) | `PU01` binary framing, quotas, and tensor cut schema |
| [pu-net.md](pu-net.md) | Tor v3 onion transport, stream isolation, pinned TLS 1.3 |
| [pu-shards.md](pu-shards.md) | BLAKE3 Merkle shard store and `safetensors` splitter |
| [pu-sandbox.md](pu-sandbox.md) | Linux Landlock, seccomp, cgroup, and no-network worker isolation |
| [pu-ipc.md](pu-ipc.md) | Supervisor ↔ PyTorch worker local IPC and split execution |
| [pu-verify.md](pu-verify.md) | Exact replay and probabilistic spot-check verification |
| [pu-client.md](pu-client.md) | Client routing, durable commit journal, and mid-stream failover |
| [pu-gpu.md](pu-gpu.md) | Opt-in NVIDIA CUDA / BF16 worker support and sandbox pass-through |
| [pu-planner.md](pu-planner.md) | Model sizing and consumer-fleet cut planner |
| [planner-contracts.md](planner-contracts.md) | Shared Rust ↔ Python planner fixtures and admission contracts |
| [pu-diloco.md](pu-diloco.md) | Byzantine-resilient DiLoCo outer-step training prototype |

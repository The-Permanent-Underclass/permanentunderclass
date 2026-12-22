# Planner capacity and local admission

## Decoder contract

[Version 1](../../contracts/fixtures/planner-v1.json) pairs HF inputs with resolved query heads, KV heads, head dimension, BF16 cache bytes per layer per token, expert pool and router fan-out. `reject` cases must fail in both readers. The [Rust test](../../crates/pu-shards/tests/planner_contract.rs) also splits physical BF16 projections. The [Python test](../../tests/test_planner_contract.py) checks inferred and declared storage and both placement strategies. Neither runtime reads the corpus.

[Decoder resolution](../../python/pu_planner/_decoder.py) follows [pu-shards](../../crates/pu-shards/src/config.rs). Decoder identity comes from `text_config` when present there. Both identifiers must match if both are supplied. Omitted KV heads can select an architecture default. Explicit null selects query heads on recognized decoders. Native K/V projections can supply missing axes but cannot override a fixed default. Router aliases are distinct from sampling `top_k`. See [planner inputs](../../python/pu_planner/USAGE.md) for custom layouts and storage rates.

For the dense Qwen3 cases, `2 × 2 × 128 × 2 = 1,024` BF16 cache bytes per position. At 4,096 positions the layer needs `786,432 + 4,194,304 = 4,980,736` bytes. A 3,000,000-byte slot fails with or without explicit `head_dim`.

## Evidence and placement

- `offline_estimate`: each consumed slot represents a distinct physical host, even within a single hardware class. A tied embedding with no `lm_head.weight` is one stored tensor. Remote placement charges its bytes at each end, once if a single stage holds both ends. An explicit head is a separate allocation, matching the [client](../../python/pu_worker/client.py). The legacy offline local-boundary estimate reports embedding and head on the client and charges normalization to the last stage. It does not check client RAM.
- `cpu_preflight`: the two stages and the client share one host. `--split` specifies a proposed published cut. The largest eligible slot must cover the combined budget after pending allocations. This is a fixed-cut check, not a timed route search. Embedding, final norm and head all stay on the client.

Both results set `admitted: false`. Only the supervisor can verify the digest-bound config, published cut, shard inventory and worker startup. Only successful `SplitModel.reserve` establishes a live local reservation. Neither result grants Tier 1 or names a peer.

```sh
python3 -m pu_planner plan --config hf/config.json --index hf/model.safetensors.index.json \
  --fleet fleet.json --profile local-cpu --split 2 --ctx-len 128 --batch-size 2 --json
```

[CPU preflight](../../python/pu_planner/_cpu.py) requires local safetensors headers and complete supported Llama/Qwen2 projections. It checks dense or separate routed SwiGLU, standard GQA/MHA and default RoPE. It accepts native FP32, FP16, BF16 and explicit MX data/scale pairs (U8 packed nibbles or E4M3, one E8M0 scale per 32 columns). It counts FP32 execution weights by logical shape. For non-FP32 inputs it budgets the original mapping alongside conversion. Offload, custom state, residual mixers and unproven layouts remain offline estimates. Header checks do not inspect payload contents.

For `T` positions, each worker reserves FP32 KV plus `32 × (T + 1)` anchor bytes. The supervisor checks KV plus `64 × (T + 1)` against 256 MiB per stage. The host counts that two-chain history once, plus the client's own chain. Per process the check budgets two one-token PU01 cut payloads, including positions and metadata. The client also holds FP32 logits. The [local IPC limits](../PROTOCOL.md#local-inference-opset-1) apply. The [integration test](../../python/pu_planner/tests/test_cpu_reservation.py) checks the context limit, an actual reservation and a forward step against two sandboxed CPU workers.

These are tensor and payload budgets, not measured process peaks. Provide headroom for allocator fragmentation, Python objects, runtime libraries, temporary kernels, additional IPC copies and larger prefill chunks. No network throughput, GPU memory, volunteer availability or frontier-model throughput is measured.

`plan` exit 1 distinguishes `insufficient_evidence` (missing proof or unsupported CPU layout), `search_exhausted` (bounded capacity search discarded inventories) and `infeasible` (a capacity or hard limit rules out the request). The corresponding exceptions in `python.pu_planner` derive from `PlanningError`. Malformed inputs exit 2. A bounded miss is not a proof that no order fits.

## Training preflight

[DiLoCo admission](../../python/pu_diloco/aggregator.py) derives the fixed frame size from the verified parent parameter schema and the pinned [FP16 or INT8 codec](../../python/pu_diloco/compression.py). The minimum is `min_quorum × frame_bytes`, including framing, tensor metadata and INT8 scales. The effective cap is the minimum of the default participant budget, hard wire ceiling, local cap and pinned round cap. A shortfall raises `ResourceLimitError` before activation or any worker update request. A feasible partial budget need not fit the full roster. Each reveal must still fit the remaining bytes before copying. The decoded all-gather limit, filtering, audits and checkpoint lineage are independent checks.

```sh
cargo test -p pu-shards --test planner_contract
python3 check.py
pytest -q python/pu_planner/tests python/pu_diloco/tests
```

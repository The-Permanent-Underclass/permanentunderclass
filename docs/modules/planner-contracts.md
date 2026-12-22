# Planner capacity and local admission

## Decoder contract

[Version 1](../../contracts/fixtures/planner-v1.json) pairs HF inputs with resolved query heads, KV heads, head dimension, BF16 cache bytes per layer per token, expert pool and router fan-out. `reject` cases must fail in both readers. The [Rust test](../../crates/pu-shards/tests/planner_contract.rs) also splits physical BF16 projections. The [Python test](../../tests/test_planner_contract.py) checks inferred and declared storage and both placement strategies. Neither runtime reads the corpus.

[Decoder resolution](../../python/pu_planner/_decoder.py) follows [pu-shards](../../crates/pu-shards/src/config.rs). Decoder identity comes from `text_config` when present there. Both identifiers must match if both are supplied. Omitted KV heads can select an architecture default. Explicit null selects query heads on recognized decoders. Native K/V projections can supply missing axes but cannot override a fixed default. Router aliases are distinct from sampling `top_k`. See [planner inputs](../../python/pu_planner/USAGE.md) for custom layouts and storage rates.

The `nested_dtypes` cases compare wrapper and decoder `dtype` / `torch_dtype` before applying storage overrides. Identical strings agree. Different strings must resolve to the same [physical format](../../crates/pu-shards/src/safetensors_io.rs). `float8_e4m3fn` and `fp8` both name E4M3; E5M2 conflicts even though it has the same width. The Rust split and Python indexed projections both give 512 KV bytes per layer per token with FP8 cache. The decoder spelling selects the automatic storage rate independently: `mxfp8` includes block scales for inferred weights. Unknown identical strings still require a supported rate or an override for sizing.

For the dense Qwen3 cases, `2 × 2 × 128 × 2 = 1,024` BF16 cache bytes per position. At 4,096 positions the layer needs `786,432 + 4,194,304 = 4,980,736` bytes. A 3,000,000-byte slot fails with or without explicit `head_dim`.

The shared `state` cases split four 4×4 BF16 projections. At 4,096 positions, [V1 `stage_state_bytes`](../../crates/pu-shards/src/manifest.rs) charges 65,536 KV bytes plus all declared fixed bytes per layer. At the same cache dtype the offline default does the same: `csa_window_size` does not truncate KV, `kda` does not remove KV, and `full_attention` does not remove fixed state. A 144-byte slot cannot cover those projections and the default state. The fixture's `override` records are separate offline layout assumptions supplied through `pu_planner.layer_states`, not properties proven by splitting. The existing explicit HF `sliding_attention` plus `sliding_window` estimate is also an offline window assumption, not V1 reservation evidence.

[Header sizing](../../python/pu_planner/_inputs.py) limits rank to 16 and UTF-8 tensor names to 4,096 bytes. Before retaining shapes, it charges the 64-bit Rust source descriptor units across all local shards: 64 bytes per slot, 32 bytes plus name length, and 32 bytes plus 8 per axis for a nonempty shape. The 24 MiB cumulative limit is independent of the 100,000,000-byte JSON limit per file. These are descriptor units, not a bound on Python RSS or temporary JSON decoding.

## Evidence and placement

- `offline_estimate`: each consumed slot represents a distinct physical host, even within a single hardware class. A tied embedding with no `lm_head.weight` is one stored tensor. Remote placement charges its bytes at each end, once if a single stage holds both ends. An explicit head is a separate allocation, matching the [client](../../python/pu_worker/client.py). The legacy offline local-boundary estimate reports embedding and head on the client and charges normalization to the last stage. It does not check client RAM.
- `cpu_preflight`: the two stages and the client share one host. `--split` specifies a proposed published cut. The largest eligible slot must cover the combined budget after pending allocations. This is a fixed-cut check, not a timed route search. Embedding, final norm and head all stay on the client.

Both results set `admitted: false`. Only the supervisor can verify the digest-bound config, published cut, shard inventory and worker startup. Only successful `SplitModel.reserve` establishes a live local reservation. Neither result grants Tier 1 or names a peer.

```sh
python3 -m pu_planner plan --config hf/config.json --index hf/model.safetensors.index.json \
  --fleet fleet.json --profile local-cpu --split 2 --ctx-len 128 --batch-size 2 --json
```

[CPU preflight](../../python/pu_planner/_cpu.py) requires local safetensors headers and complete supported Llama/Qwen2 projections. It checks dense or separate routed SwiGLU, standard GQA/MHA and default RoPE. An explicit router on a dense inventory cannot supply CPU evidence. Routed CPU execution requires the pool, fan-out, gate and every separate expert projection. A config-only estimate can retain fan-out without a known pool.

CPU preflight accepts native FP32 and BF16, plus explicit MX data/scale pairs (U8 packed nibbles or E4M3, one E8M0 scale per 32 columns). Native F16 is supported only for client embedding, final norm and output head. A verified Qwen2 split with F16 stage weights failed before supervisor readiness. Until supervised execution is validated, any native F16 stage tensor, including a bias, yields `insufficient_evidence` rather than `infeasible`. The physical safetensors dtype determines support, not the HF dtype or a sizing override. Offline sizing still counts F16 at 2 bytes per element.

The planner counts FP32 execution weights by logical shape. For non-FP32 inputs it budgets the original mapping alongside conversion. Offload, custom state, residual mixers and unproven layouts remain offline estimates. Header checks do not inspect payload contents.

For `T` positions, each worker reserves FP32 KV plus `32 × (T + 1)` anchor bytes. The [supervisor](../../crates/pu-supervisor/src/launcher/plan.rs) checks `supervisor_state_bytes = layers × batch × T × max(manifest_row, FP32_row) + 64 × (T + 1)` against 268,435,456 bytes per stage. The [splitter](../../crates/pu-shards/src/splitter.rs) derives the row from the HF dtype, falling back to the first physical tensor. Neither `--weight-dtype` nor `--kv-dtype` changes that row. A larger cap charge is not another resident cache. Host memory counts FP32 KV, the supervisor's two-chain history once, and the worker and client chains. Each process budgets two one-token PU01 cut payloads, including positions and metadata. The client also holds FP32 logits. The [local IPC limits](../PROTOCOL.md#local-inference-opset-1) apply.

The [integration tests](../../python/pu_planner/tests/test_cpu_reservation.py) split local weights and use two sandboxed CPU workers. With two layers per stage, batch one and 300,000 positions, the FP32 manifest charges 172,800,064 bytes per stage and the FP64 manifest charges 326,400,064 bytes despite the same FP32 tensors. Tests compare the planner to `reserve`, including `ERR_CAP` (4) above the FP64 limit, and exercise dense sampling and routed forward passes. The tied Qwen2 storage tests verify a 1+2 layer split. With FP32 or BF16 stages and F16 client weights, both workers load, reserve 80 positions at batch 2, forward one token per sequence and acknowledge `FreeSession`.

These are tensor and payload budgets, not measured process peaks. Provide headroom for allocator fragmentation, Python objects, runtime libraries, temporary kernels, additional IPC copies and larger prefill chunks. No network throughput, GPU memory, volunteer availability or frontier-model throughput is measured.

`plan` exit 1 distinguishes `insufficient_evidence` (missing proof or unsupported CPU layout), `search_exhausted` (bounded capacity search discarded inventories) and `infeasible` (a capacity or hard limit rules out the request). From the repository root, use `from python.pu_planner import PlanningError, load_model, plan` and catch `PlanningError` around both loading and planning. Its `reason` distinguishes the three outcomes. The legacy root `pu_planner.py` shim exports only `Infeasible` among these exceptions; catching only that class misses the other two. Malformed inputs exit 2. A bounded miss is not a proof that no order fits.

## Training preflight

[DiLoCo admission](../../python/pu_diloco/aggregator.py) derives the fixed frame size from the verified parent parameter schema and the pinned [FP16 or INT8 codec](../../python/pu_diloco/compression.py). The minimum is `min_quorum × frame_bytes`, including framing, tensor metadata and INT8 scales. The effective cap is the minimum of the default participant budget, hard wire ceiling, local cap and pinned round cap. A shortfall raises `ResourceLimitError` before activation or any worker update request. A feasible partial budget need not fit the full roster. The runner still computes the roster's updates; this cap bounds retained reveals, not runner staging. Each reveal must still fit the remaining bytes before copying. The decoded all-gather limit, filtering, audits and checkpoint lineage are independent checks.

```sh
cargo test -p pu-shards --test planner_contract
python3 check.py
pytest -q python/pu_planner/tests python/pu_diloco/tests
```

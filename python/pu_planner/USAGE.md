# Offline model sizing and cut planning

Use Python 3.10+ from the repository root or `python/`. No installation or network access is required.

```sh
python3 -m pu_planner size --config config.json --index model.safetensors.index.json \
  --ctx-len 4096 --batch-size 32 --kv-dtype fp8 --weight-dtype int4_g128 --json
python3 -m pu_planner plan --config config.json --index model.safetensors.index.json \
  --fleet fleet.json --ctx-len 4096 --batch-size 32 --kv-dtype fp8 \
  --weight-dtype int4_g128 --forbidden-cuts 1,2 --strategy dp --json
```

`size` reports bytes in layer order, starting at layer 0. The default context is 4,096 tokens, batch 1, BF16 KV. `auto` infers the weight rate from quantization metadata or the configured dtype (default BF16). Tensor bytes from local safetensors headers or `tensor_bytes` take precedence over inferred sizes, even with an explicit weight dtype. The planner checks matching byte counts when both are present. Each local shard must contain exactly the tensors mapped to it by the index. The planner reads headers, not payloads. Header and sidecar shapes must have rank ≤ 16 and fewer than 2⁶⁴ elements. Local headers share a [24 MiB descriptor budget](../../docs/agent-docs/planner-contracts.md#decoder-contract) across shards. Each JSON input, sidecar and safetensors header is limited to 100,000,000 bytes before decoding. Inputs must be regular files. Shards and sidecars must sit beside the index and cannot be symlinks.

For absent shards, supply `tensor_bytes` or `tensor_shapes` as a tensor-name map in the index, its `metadata` object, or sibling `tensor_bytes.json` / `tensor_shapes.json` files. Otherwise the planner derives individual tensor shapes from names and architecture dimensions. It rounds inferred bytes up per tensor. `metadata.total_size` never supplies missing layers.

## Manifest layouts

HF dimensions can be under `text_config`. Conflicting wrapper and decoder dimensions reject. The router fan-out (`num_experts_per_tok`, `router_top_k` or `moe_top_k`) must be in `1..min(expert_count, 32)` when the pool is known. Bare `top_k` controls sampling only. MLA projection sizes come from the declared head dimensions. Shared MoE projections use `shared_expert_intermediate_size` when present, otherwise `n_shared_experts` times the routed expert width. The optional `mlp.shared_expert_gate` projects to one scalar. Supply explicit shapes or byte counts for custom tensors.

For GQA, `attn_output_gate: true` doubles the Q projection width without increasing KV storage. For `linear_attn` gated delta layers, set `linear_num_key_heads`, `linear_num_value_heads`, `linear_key_head_dim`, `linear_value_head_dim` and `linear_conv_kernel_dim` for depthwise convolution. The planner sizes either fused `in_proj_qkvz` / `in_proj_ba` or separate `in_proj_qkv`, `in_proj_z`, `in_proj_a` and `in_proj_b` weights.

Two optional index maps use the same sidecar rules as `tensor_shapes`:

- `tensor_dtypes` sets the weight dtype per tensor for inferred sizes. For logical `mxfp4` / `mxfp8` tensors, each group of 32 values along the last axis occupies 17 / 33 bytes including one E8M0 scale. Partial groups are padded. For separately packed blocks and scales, supply physical bytes or headers.
- `tensor_active_bytes` sets resident bytes for layer tensors such as cached Engram tables, from zero through the stored size. All other weights are fully resident. `layer_weight_bytes` and stage `storage_bytes` count storage. `layer_active_weight_bytes` and stage `weight_bytes` count resident memory.

For wide residual streams or hybrid attention, add `pu_planner` to `config.json`. This example describes three layers and four cut payloads:

```json
{
  "pu_planner": {
    "boundary_bytes_per_token": [16384, 65536, 32768, 16384],
    "layer_states": [
      {"kv_elements_per_token": 0, "recurrent_bytes_per_sequence": 2097152},
      {"kv_elements_per_token": 768},
      {"kv_elements_per_token": 320, "window_tokens": 4096, "recurrent_bytes_per_sequence": 8192}
    ]
  }
}
```

`boundary_bytes_per_token` is a single byte count or `L + 1` counts, from ingress through egress. Include all mHC streams or AttnRes state. Each hop sends the selected count times batch size. The default is one BF16 hidden row times `mhc_expansion_rate` (aliases `state_width_multiplier`, `hyper_connection_streams`; default 1). Supply explicit sizes for AttnRes without a declared wide-state layout.

Without `layer_states`, budget full-context KV and the declared fixed state on every layer. CSA/CSA2 window metadata and KDA labels do not reduce that budget. KDA, other recurrent layers and `hybrid` require `recurrent_state_bytes_per_layer`. The existing explicit HF `sliding_attention` plus `sliding_window` layout caps the offline KV estimate only; the V1 supervisor does not apply this discount.

`layer_states` overrides the default cache layout with one record per layer. Specify the cached elements per token (zero for recurrent-only KDA), optional token window and fixed bytes per sequence. KV uses `--kv-dtype` and the smaller of context and window. Recurrent state scales with batch, not context. `layer_kv_bytes` and `layer_recurrent_bytes` give the resulting reservations. Scalar KV fields are `null` when their values vary by layer.

## Fleet example

```json
{
  "classes": [
    {"class_name": "24GB_GPU", "count": 2, "memory_bytes": 24000000000,
     "pending_bytes": [0, 500000000], "mem_bw_gbps": 500, "compute_tflops": 50},
    {"class_name": "M4Max_128GiB", "count": 3, "memory_bytes": 137438953472,
     "unified_memory": true, "pending_bytes": 0, "uplink_mbps": 4.0}
  ]
}
```

Use hardware labels, not hostnames. The planner accepts only aggregate fields. It does not select peers. `pending_bytes` defaults to zero. A scalar applies to every slot; a list must have exactly `count` entries.

- Discrete usable bytes = physical memory minus `runtime_overhead_bytes` (1,500,000,000), `workspace_bytes` (1,000,000,000) and `safety_reserve_bytes` (134,217,728).
- Unified memory starts with 75% of physical RAM, rounded down. It subtracts the same runtime and workspace. The withheld 25% covers fragmentation, so the additional reserve defaults to zero.
- `usable_memory_bytes` overrides the net budget. `available_bytes` subtracts pending reservations from that budget. Only slots with positive `available_bytes` can host a stage, even when all its tensors are offloaded. `total_required_bytes` is resident weights plus KV and recurrent reservations. Workspace is reported separately, not charged twice.
- The last stage pays for final normalization. `--remote-boundary` also charges embedding to the first stage and the LM head to the last. By default both stay on the client. Placement does not grant [Tier 1 confidentiality](../../INVARIANTS.md).

## Strategies and results

`dp` minimizes estimated decode time over legal cuts and shortlisted buckets. Stage time is the larger of resident weight-plus-state read time and matrix compute time (two FLOPs per parameter per batch row). Defaults: 500 GB/s and 50 TFLOP/s. Each stage pays one outgoing hop; the client adds one ingress hop. The link model uses the declared cut payloads, 200 ms RTT and the minimum of class uplink, 4 MB/s circuit, 10 MB/s guard and 500 × 498 bytes per RTT of SENDME credit. `uplink_mbps` uses decimal MB/s. Rates must be positive, normal floating-point values that stay finite after unit conversion. Non-finite timings are invalid input.

Both strategies first check indivisible blocks between legal cuts. For each block size, the combined demand of all blocks at least that large must fit in slots of at least that capacity. Multiple blocks may share a slot.

The timing DP adds counters only for overdrawn hardware buckets. If the shortlist lacks capacity, needs more than 4,096 inventory states per cut or exceeds 300,000 transitions in a refinement, the planner compares three orders. It assigns the largest spans first to their fastest fitting classes and also tries the largest available slots in ascending and descending capacity order. Each order allows skips and new cuts.

If none fits, a capacity DP tries alternative orders. It drops inventories that cannot cover the remaining bytes or the heaviest remaining block. For identical inventories it keeps the furthest legal cut. It expands at most 128 inventories per stage, preferring the most remaining slack, then the furthest cut. This bounded search can miss an order outside the shortlist; every returned plan still satisfies the exact byte, inventory and cut constraints.

`largest-remainder` apportions layers by net capacity across the full histogram. It expands at most `L` slots, largest available capacity first, breaking ties in input order. It then minimizes deviations from those quotas under byte and cut constraints. If that order cannot fit, it retries with the ring planner.

Both commands emit JSON; `--json` removes indentation. Stage ranges are half-open. Exit codes: `0` success, `1` no plan (`infeasible`, `search_exhausted` or `insufficient_evidence`), `2` invalid input. On failure, stdout stays empty. CLI diagnostics omit tensor names, file paths and rejected argument values.

`plan` defaults to an offline estimate. Use `--profile local-cpu --split K` with local safetensors and a published cut for a two-worker CPU capacity check. See [planner contracts](../../docs/agent-docs/planner-contracts.md) for tied copies, client costs, evidence and runtime limits.

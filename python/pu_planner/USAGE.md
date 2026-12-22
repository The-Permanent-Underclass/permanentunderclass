# Offline model sizing and cut planning

Use Python 3.10+ from the repository root or `python/`. No installation or network access is required.

```sh
python3 -m pu_planner size --config config.json --index model.safetensors.index.json \
  --ctx-len 4096 --batch-size 32 --kv-dtype fp8 --weight-dtype int4_g128 --json
python3 -m pu_planner plan --config config.json --index model.safetensors.index.json \
  --fleet fleet.json --ctx-len 4096 --batch-size 32 --kv-dtype fp8 \
  --weight-dtype int4_g128 --forbidden-cuts 1,2 --strategy dp --json
```

`size` reports bytes in layer order, starting at layer 0. The default context is 4,096 tokens, batch 1, BF16 KV. `auto` infers the weight rate from quantization metadata or the configured dtype (default BF16). Tensor bytes from local safetensors headers or `tensor_bytes` take precedence over inferred sizes, even with an explicit weight dtype. The planner checks matching byte counts when both are present. It reads headers, not payloads. Each JSON input, sidecar and safetensors header is limited to 100,000,000 bytes before decoding.

For absent shards, supply `tensor_bytes` or `tensor_shapes` as a tensor-name map in the index, its `metadata` object, or sibling `tensor_bytes.json` / `tensor_shapes.json` files. Otherwise the planner derives individual tensor shapes from names and architecture dimensions. It rounds inferred bytes up per tensor. `metadata.total_size` never supplies missing layers.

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
- `usable_memory_bytes` overrides the net budget. `available_bytes` subtracts pending reservations from that budget. `total_required_bytes` is resident weights plus full-context KV. Workspace is reported separately, not charged twice.
- The last stage pays for final normalization. `--remote-boundary` also charges embedding to the first stage and the LM head to the last. By default both stay on the client. Placement does not grant [Tier 1 confidentiality](../../INVARIANTS.md).

## Strategies and results

`dp` minimizes estimated decode time over legal cuts and shortlisted buckets. Stage time is the larger of resident weight-plus-KV read time and matrix compute time (two FLOPs per parameter per batch row). Defaults: 500 GB/s and 50 TFLOP/s. Each stage pays one outgoing hop; the client adds one ingress hop. The link model uses BF16 hidden rows, 200 ms RTT and the minimum of class uplink, 4 MB/s circuit, 10 MB/s guard and 500 × 498 bytes per RTT of SENDME credit. `uplink_mbps` uses decimal MB/s. Rates must be positive, normal floating-point values that stay finite after unit conversion. Non-finite timings are invalid input.

Both strategies first check indivisible blocks between legal cuts. For each block size, the combined demand of all blocks at least that large must fit in slots of at least that capacity. Multiple blocks may share a slot.

The timing DP adds counters only for overdrawn hardware buckets. If the shortlist lacks capacity, needs more than 4,096 inventory states per cut or exceeds 300,000 transitions in a refinement, the planner compares three orders. It assigns the largest spans first to their fastest fitting classes and also tries the largest available slots in ascending and descending capacity order. Each order allows skips and new cuts.

If none fits, a capacity DP tries alternative orders. It drops inventories that cannot cover the remaining bytes or the heaviest remaining block. For identical inventories it keeps the furthest legal cut. It expands at most 128 inventories per stage, preferring the most remaining slack, then the furthest cut. This bounded search can miss an order outside the shortlist; every returned plan still satisfies the exact byte, inventory and cut constraints.

`largest-remainder` apportions layers by net capacity, then minimizes deviations from those quotas under byte and cut constraints. If that order cannot fit, it retries with the ring planner.

Both commands emit JSON; `--json` removes indentation. Stage ranges are half-open. Exit codes: `0` success, `1` no byte-feasible legal split found, `2` invalid input.

# `pu-planner`: Offline Hugging Face Model Sizing & Consumer-Fleet Cut Planner

`pu-planner` is a zero-dependency Python 3.10+ stdlib library and CLI (`python3 -m pu_planner`) that reads local Hugging Face model manifests (`config.json` and `model.safetensors.index.json`), computes exact per-layer weight and cache memory footprints, and splits models into contiguous pipeline stages across an anonymous aggregate fleet of consumer machines.

---

## 1. Plain-English Overview

### The everyday mental model

Imagine moving a 61-shelf library across town using a mixed fleet of borrowed vans and pickup trucks:

- **Boxes do not weigh the same.** The first 3 shelves hold paperbacks (~300 MB each), while the next 58 shelves hold heavy encyclopedias (~5.93 GB each). Dividing total weight by 61 gives an average that is wrong for every single shelf and would overload the smaller trucks.
- **Order matters, and some sets cannot be split.** Each truck must carry a contiguous run of shelves (for example, shelves `3..6`), and certain boundaries may be off-limits (for example, keeping shelves `0..3` together).
- **Trucks already carry gear and prior promises.** Every vehicle loses fixed space to its driver and tools (runtime overhead, workspace, safety margin), plus any boxes already promised to other trips (`pending_bytes`).
- **You plan by vehicle class, not by driver name.** You assign shelves to "a 24 GB GPU" or "a 128 GiB Mac", never to a specific person's home address. Picking which individual volunteers fill those slots happens later, randomly, so nobody can volunteer fake high speeds to hijack your books.

### Why Permanent Underclass needs `pu-planner`

Permanent Underclass runs frontier dense and sparse Mixture-of-Experts (MoE) models across heterogeneous consumer hardware where no single donor holds the full model ([`INV-1`](../../INVARIANTS.md#core-invariants)). Before a client opens any Tor circuit or reserves KV cache on remote donors, it needs two exact answers:

1. **Exact per-layer memory demand:** How many bytes of weights, KV cache, and recurrent state does *each individual layer* require at a target context length and batch size?
2. **Feasible, fast pipeline cuts:** Given only an aggregate histogram of available hardware classes (with in-flight reservations subtracted), which contiguous layer spans `[layer_start, layer_end)` fit every stage with nonnegative headroom and minimize estimated decode ring time over Tor?

`pu-planner` answers both questions 100% offline, using only the Python standard library—zero `pip` installs, zero sockets, zero DNS queries, and zero peer identities.

---

## 2. Where It Fits in the System

`pu-planner` sits ahead of peer discovery and session execution. It enforces the architectural rule from [ARCHITECTURE.md](../../ARCHITECTURE.md#engineering-lessons-baked-into-the-design) that **placement != peer selection**: `pu-planner` decides *what hardware classes host which layer ranges*, while the Rust control plane (`pu-route` / `pu-node`) later draws individual anonymous peers randomly for those slots over Tor v3 onion circuits.

```mermaid
flowchart LR
    subgraph Inputs["Local Untrusted Inputs (Offline Only)"]
        CFG["config.json\n(HF dims + optional pu_planner)"]
        IDX["model.safetensors.index.json\n(weight_map + optional sidecars)"]
        HDR["Optional local .safetensors\n(header-only read, zero payload)"]
        FLT["fleet.json\n(aggregate hardware classes,\nZERO peer IDs / IPs / .onion)"]
    end

    subgraph Planner["pu-planner (Pure Python Stdlib, Zero Network)"]
        INP["_inputs.py\nBounded JSON & Header-Only\nSafetensors Validator"]
        MOD["model.py\nExact Per-Layer Weights,\nKV Cache & Recurrent State"]
        FLTM["fleet.py\nClosed-Schema Histogram &\nPending-Memory Accounting"]
        ALG["planner.py\nDP Ring-Time Minimizer &\nEXO Largest-Remainder Split"]
        INP --> MOD
        INP --> FLTM
        MOD --> ALG
        FLTM --> ALG
    end

    subgraph Downstream["Downstream Control Plane (ARCHITECTURE.md)"]
        OUT["Stage Plan JSON\n(stage_index, class_name,\n[layer_start, layer_end), bytes, t_ring_ms)"]
        ROUTE["Rust Orchestrator (pu-route / pu-node)\nUnbiased Randomized Peer Selection\n& Tor v3 Session Execution"]
        OUT --> ROUTE
    end

    CFG --> INP
    IDX --> INP
    HDR --> INP
    FLT --> INP
    ALG --> OUT
```

Design lineage from [docs/PRIOR_ART.md](../PRIOR_ART.md): `pu-planner` adopts EXO's pending-allocation accounting, usable RAM budgeting, and largest-remainder contiguous splitting, paired with a polynomial-time Tor ring-time dynamic program (`dp`), while rejecting EXO's clearnet LAN discovery and per-peer speed rankings.

---

## 3. How It Works (Building Blocks & Design)

### 3.1 Safe Local Ingestion (`python/pu_planner/_inputs.py`)

Every file read passes through `_regular_file()` and `read_json()` or `_header()` before any sizing or planning runs:

| Check | Exact Limit / Behavior |
| --- | --- |
| Metadata size cap (`_MAX_JSON_BYTES`) | `100,000,000` bytes (100 MB) checked via `fstat` *before* reading JSON or safetensors headers. Re-checked if file size changes mid-read. |
| Regular-file enforcement | Opens with `O_NONBLOCK` (`buffering=0`) and verifies `stat.S_ISREG(st_mode)` so FIFOs, directories, and device nodes are rejected immediately without blocking. |
| Symlink & path-escape defense | Shard and sidecar filenames in `weight_map` / index metadata must be plain local filenames containing none of `/`, `\`, `:`, or `\0`. Opens from index pass `O_NOFOLLOW` to close TOCTOU symlink-swap races. |
| Strict JSON parser | Rejects duplicate object keys (`object_pairs_hook=_unique`), rejects `NaN`, `Infinity`, and `-Infinity` (`parse_float` / `parse_constant`), and requires exact `int` (`type(v) is int`, rejecting `bool` and `float`) for integer fields. |
| Shape overflow guard | `elements(shape)` multiplies dimensions and raises `InputError` immediately if `count.bit_length() > 64` (allows `2^64 - 1`, rejects `2^64`). |
| Header-only `.safetensors` check | Reads only the 8-byte `<Q` header length plus the JSON header—never touches tensor payloads. Validates `__metadata__` values are strings, verifies `data_offsets` pack `[0, payload)` contiguously with zero holes or overlaps, checks `elements(shape) * bits == (end - start) * 8` across 17 safetensors dtypes (`F64`, `U64`, `I64`, `F32`, `U32`, `I32`, `BF16`, `F16`, `I16`, `U16`, `I8`, `U8`, `BOOL`, `F8_E4M3`, `F8_E5M2`, `F8_E8M0`, `F4`), and enforces bidirectional tensor-set equality between each shard header and `weight_map`. |

### 3.2 Exact Per-Layer Model Sizing (`python/pu_planner/model.py`)

`load_model()` produces an immutable `Model` dataclass with exact per-layer byte tuples. It **never** divides `metadata.total_size` by `num_hidden_layers`.

#### Weight-byte resolution order (highest precedence first)

1. **Local `.safetensors` header** sitting beside `model.safetensors.index.json` (takes precedence even when `--weight-dtype` is specified; conflicts with `tensor_bytes` exit `2`).
2. **Explicit `tensor_bytes`** (inline in index, inside `index.metadata`, or in a sibling `tensor_bytes.json` sidecar).
3. **Explicit `tensor_shapes`** (inline, metadata, or `tensor_shapes.json` sidecar) sized using `tensor_dtypes` (per-tensor override) or the model weight dtype.
4. **Architecture-inferred shapes** derived from `config.json` (merging `text_config` when present and stripping `null` optional fields without masking required dimensions).

#### Supported weight dtypes (`RATES`)

Inferred tensor sizes use exact integer arithmetic rounded up per tensor: `(math.prod(shape) * rate + 63) // 64` for standard dtypes, or exact 32-element block packing along the innermost axis for MX formats (`math.prod(shape[:-1]) * ((width + 31) // 32) * block_bytes`):

| `--weight-dtype` | `RATES` (bytes / 64 params) | Effective bytes / param | Notes |
| --- | ---: | ---: | --- |
| `int4_g128` | `33` | `0.515625` | 4-bit weights + 128-element group scale (`group_size` must be `128` under `auto`) |
| `mxfp4` | `34` | `17 B / 32 elems` | 32 packed 4-bit values + 1 E8M0 scale byte; partial groups padded |
| `fp8` | `64` | `1.000000` | Also inferred from `quant_method: "fp8"` / `"fbgemm_fp8"` or `float8_e4m3fn` / `float8_e5m2` |
| `mxfp8` | `66` | `33 B / 32 elems` | 32 packed 8-bit values + 1 E8M0 scale byte; partial groups padded |
| `int8` | `68` | `1.062500` | 8-bit weights + group metadata |
| `fp16` | `128` | `2.000000` | IEEE float16 |
| `bf16` | `128` | `2.000000` | Default when `auto` finds no dtype or quantization config |
| `fp32` | `256` | `4.000000` | Also default dtype for `.weight_scale_inv` FP8 block-scale tiles (`weight_block_size`) |

#### Supported model architectures & tensor layouts

- **Dense MHA / GQA** (Llama, Qwen, biases, `q_norm` / `k_norm`): supports `attn_output_gate: true` (doubles `q_proj` width without increasing KV cache).
- **Sparse MoE + MLA** (DeepSeek-V3/V4 style): distinguishes dense prefix layers `0 .. first_k_dense_replace - 1` from MoE layers `first_k_dense_replace .. L - 1`; supports individual `mlp.experts.{e}.*` and packed `mlp.experts.gate_up_proj` / `mlp.experts.down_proj`, routed gate + `e_score_correction_bias`, `shared_expert_intermediate_size` or `n_shared_experts * moe_intermediate_size`, and scalar `mlp.shared_expert_gate`. Router fan-out (`num_experts_per_tok` or MoE `top_k`) must be in `1..min(experts, 32)`.
- **Hybrid sliding-window & gated-delta linear attention:** reads HF `layer_types` (`full_attention` and `sliding_attention` capped at `sliding_window` tokens). Sizes `linear_attn` projections in both fused (`in_proj_qkvz`, `in_proj_ba`) and unfused (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `conv1d`, `out_proj`, `A_log`, `dt_bias`, `norm`) forms; any `linear_attn` or non-standard `layer_types` entry requires explicit `pu_planner.layer_states` because projection shapes alone do not specify recurrent state precision.
- **Resident vs. offloaded storage (`tensor_active_bytes`):** optional sidecar map (`0 <= active <= stored`) for offloaded layer tables such as Engram. `layer_weight_bytes` / stage `storage_bytes` track total stored bytes; `layer_active_weight_bytes` / stage `weight_bytes` track resident GPU/RAM bytes. Shared boundary tensors (`embed`, `norm`, `lm_head`) must remain fully resident.

#### Exact KV-cache, recurrent state, and boundary formulas

`KV_BYTES` is `1` byte/element for `fp8` and `2` bytes/element for `bf16` (default `bf16`):

- **MLA models** (`kv_lora_rank` + `qk_rope_head_dim`):
  $$\text{kv\_bytes\_per\_layer\_tok} = (\text{kv\_lora\_rank} + \text{qk\_rope\_head\_dim}) \times \text{KV\_BYTES}[\text{kv\_dtype}]$$
  For DeepSeek-V3/V4 (`512 + 64 = 576`), this is **576 B/layer/tok** in `fp8` and **1,152 B/layer/tok** in `bf16`.
- **Standard MHA / GQA models:**
  $$\text{kv\_bytes\_per\_layer\_tok} = 2 \times \text{num\_key\_value\_heads} \times \text{head\_dim} \times \text{KV\_BYTES}[\text{kv\_dtype}]$$
  For Llama-3 70B (`8` KV heads, `head_dim = 128`), this is **4,096 B/layer/tok** in `bf16` and **2,048 B/layer/tok** in `fp8`.
- **Per-layer KV reservation:** `kv_bytes_per_token * batch_size * min(ctx_len, window_tokens or ctx_len)`.
- **Per-layer recurrent reservation:** `recurrent_bytes_per_sequence * batch_size` (independent of `ctx_len`).
- **Shared boundary placement:**
  - Default (`client_local_boundary = true`): client holds `embed_tokens` and `lm_head` locally ([`INV-4`](../../INVARIANTS.md#core-invariants)); the final stage pays only for `norm`.
  - With `--remote-boundary`: stage `0` also pays `embed`, and the final stage also pays `lm_head`. Remote boundary placement does **not** grant Tier 1 confidentiality.

### 3.3 Aggregate Fleet Histogram (`python/pu_planner/fleet.py`)

`load_fleet()` accepts a JSON array or a single-key wrapper object `{"classes": [...]}` or `{"hardware_classes": [...]}` and returns a `Counter[Slot]`. Every hardware class object is validated against a **closed 12-field schema**:

| Field | Required | Default | Validation / Formula |
| --- | :---: | --- | --- |
| `class_name` | Yes | — | ASCII regex `[\w][\w +()-]{0,95}` (rejects `.`, `:`, `/`, so `.onion` and IP literals cannot enter) |
| `count` | Yes | — | Integer `>= 1` |
| `memory_bytes` | Yes | — | Physical VRAM / RAM in bytes, integer `>= 1` |
| `unified_memory` | No | `false` | Boolean (`true` for Apple Silicon / unified RAM) |
| `runtime_overhead_bytes` | No | `1,500,000,000` | Integer `>= 0` (1.5 GB) |
| `workspace_bytes` | No | `1,000,000,000` | Integer `>= 0` (1.0 GB activation workspace) |
| `safety_reserve_bytes` | No | `134,217,728` (discrete) / `0` (unified) | Integer `>= 0` (`128 MiB` discrete; unified already withholds 25% of RAM) |
| `usable_memory_bytes` | No | Computed | Overrides net budget; integer `0 <= usable <= memory_bytes` |
| `pending_bytes` | No | `0` | Integer `>= 0` (all slots) or list of exactly `count` integers `>= 0` |
| `uplink_mbps` | No | `4.0` | Decimal MB/s; normal float in `[float_info.min, float_info.max / 1e6)` |
| `mem_bw_gbps` | No | `500.0` | Decimal GB/s; normal float in `[float_info.min, float_info.max / 1e9)` |
| `compute_tflops` | No | `50.0` | Decimal TFLOP/s; normal float in `[float_info.min, float_info.max / 1e12)` |

#### Exact usable and available memory formulas

- **Discrete GPU (`unified_memory: false`):**
  $$\text{usable\_bytes} = \text{memory\_bytes} - \text{runtime\_overhead\_bytes} - \text{workspace\_bytes} - \text{safety\_reserve\_bytes}$$
  Default for a `24,000,000,000`-byte GPU: `24,000,000,000 - 1,500,000,000 - 1,000,000,000 - 134,217,728 = 21,365,782,272` B.
- **Unified memory (`unified_memory: true`):**
  $$\text{usable\_bytes} = \lfloor 0.75 \times \text{memory\_bytes} \rfloor - \text{runtime\_overhead\_bytes} - \text{workspace\_bytes} - \text{safety\_reserve\_bytes}$$
  Default for a `128 GiB` (`137,438,953,472` B) Mac: `103,079,215,104 - 1,500,000,000 - 1,000,000,000 - 0 = 100,579,215,104` B.
- **EXO pending-allocation accounting:**
  $$\text{available\_bytes} = \text{usable\_bytes} - \text{pending\_bytes}$$
  Only slots with `available_bytes > 0` can host a stage, even if every tensor on that stage is offloaded (`total_required_bytes = 0`).

### 3.4 Pipeline Cut Algorithms (`python/pu_planner/planner.py`)

Both strategies share the same exact prefix-sum memory accounting (`required(start, end) = resident_weights + kv + recurrent`), `forbidden_cuts` validation (`0 < c < L`), and pre-flight capacity gate `_check_capacity()`—which checks every indivisible block size between legal cuts and verifies that the cumulative bytes of all blocks at least that size fit into slots of at least that capacity.

#### Tor decode ring-time model (`t_ring_ms`)

Each hop models one isolated Tor stream with fixed parameters:

- Round-trip time: `_RTT = 0.200` s (`200 ms`, so one-way propagation is `100 ms`).
- SENDME window cap: `_STREAM_WINDOW = 500 * 498 = 249,000` B per RTT (`1,245,000` B/s).
- Circuit and guard caps: `_CIRCUIT_MBPS = 4.0` MB/s, `_GUARD_MBPS = 10.0` MB/s.
- Effective link rate: `min(uplink_mbps * 1e6, 4_000_000, 10_000_000, 1_245_000)` B/s.
- Hop payload at cut `c`: `batch_size * boundary_bytes_per_token[c]` (default `2 * hidden_size` = 1 BF16 hidden row per token).
- Stage execution + egress time:
  $$t_{\text{stage}} = \max\!\left(\frac{\text{required\_bytes}}{\text{mem\_bw\_gbps} \times 10^9},\; \frac{\text{weight\_bytes} \times \text{flops\_per\_byte}}{\text{compute\_tflops} \times 10^{12}}\right) + \frac{\text{RTT}}{2} + \frac{\text{payload}_{\text{end}}}{\text{link}}$$
  where `flops_per_byte = 2 * batch_size * 64 / RATES[weight_dtype]` (2 FLOPs per parameter per batch row).
- Total `t_ring_ms` = `(client_ingress_hop + sum(stage_times)) * 1000`. Non-finite overflow raises `InputError` (exit `2`).

#### Strategy 1: `--strategy dp` (default)

1. **Slot equivalence coalescing (`_equivalent_slots`):** Computes the sorted set of distinct feasible span byte demands, maps each slot's `available_bytes` down to the largest span it can host, and merges slots sharing `(rank, mem_bw_gbps, compute_tflops, link)`. Original `Slot` records (including exact heterogeneous `pending_bytes`) are preserved and restored on output.
2. **Shortlist generation (`_shortlists`):** Keeps up to `_STATE_LIMIT.bit_length() = 13` fastest candidate classes per distinct `(weights, required, output_payload)` tuple, using a fast bandwidth-sorted shortcut when all classes share the same link rate and are read-bound.
3. **Lazy inventory-constrained shortest path (`_ring_dp` + `_shortest`):** Runs topological DP over legal cuts with zero inventory counters first. If the fastest path respects all class counts, it is globally optimal and returned immediately. Otherwise, mixed-radix inventory counters are added *only* for overdrawn buckets and the pass repeats, bounded by `_STATE_LIMIT = 4,096` states per cut and `_TRANSITION_LIMIT = 300,000` transitions per refinement pass.
4. **Bounded capacity repair (`_repair` + `_capacity_cuts`):** If the timing shortlist lacks enough total capacity or hits state/transition caps, the planner evaluates three fast candidates: `_fit_cuts` (assigning the most demanding spans first to their fastest fitting class) on the relaxed cuts, plus `_ordered` prefix DP on the top slots in both descending and ascending capacity order. If none fits (for example, a heavy interior layer needing a large slot in the middle), `_capacity_cuts` runs a width-bounded capacity DP (`_CAPACITY_WIDTH = 128` inventories per stage, preferring maximum remaining slack then furthest legal cut) to recover a feasible split without exponential search.

#### Strategy 2: `--strategy largest-remainder`

Implements EXO-style proportional splitting: computes `divmod(L * slot.available, total_fleet_available)` over the top `min(L, total_slots)` slots using the **entire** fleet's net available capacity as denominator (preserving histogram tie order), assigns remaining layers to the largest remainders, and runs `_ordered` prefix DP to minimize L1 deviation from those layer quotas under exact byte and `forbidden_cuts` constraints. If that fixed slot order cannot fit an indivisible block, it automatically retries with `_ring_dp`.

### 3.5 Concrete Worked Example: DeepSeek-V3/V4 671B-Class MoE

Using the DeepSeek-V3/V4 fixture from `tests/test_planner.py` (`L = 61`, `first_k_dense_replace = 3`, `hidden_size = 7168`, `n_routed_experts = 256`, `n_shared_experts = 1`, `moe_intermediate_size = 2048`, `intermediate_size = 18432`, `kv_lora_rank = 512`, `qk_rope_head_dim = 64`, `vocab_size = 262144`) at `ctx_len = 4096`, `batch_size = 32`, `kv_dtype = fp8`, `weight_dtype = int4_g128`, `--forbidden-cuts 1,2`:

- **Dense prefix layers `0..2`:** `300,858,624` B weights (~301 MB) + `75,497,472` B MLA KV (`576 B/tok × 4096 × 32`) per layer.
- **MoE layers `3..60`:** `5,933,444,484` B weights (~5.93 GB) + `75,497,472` B MLA KV per layer—**19.7× larger** than the dense prefix layers.
- **Shared boundary tensors (`client_local_boundary: true`):** `embed = 968,884,224` B (on client), `lm_head = 968,884,224` B (on client), `norm = 3,696` B (on final stage).

| Fleet Configuration | Strategy | Stages | Stage Allocation (`[layer_start, layer_end)`) | Est. `t_ring_ms` |
| --- | --- | ---: | --- | ---: |
| `21 × 24GB_GPU` (`21,365,782,272` B avail each) | `largest-remainder` | **21** | Stage 0: `[0, 3)` (`1.13 GB`); Stages 1..19: 3 MoE layers each (`18.03 GB`); Stage 20: `[59, 61)` (`12.02 GB`) | `11,163.02 ms` |
| `21 × 24GB_GPU` + `3 × M4Max_128GiB` (`100,579,215,104` B avail/Mac) | `dp` | **7** | `24GB_GPU`: `[0, 6)`, `[6, 9)`, `[9, 12)`, `[58, 61)`; `M4Max_128GiB`: `[12, 26)`, `[26, 42)`, `[42, 58)` | `4,818.31 ms` |
| `21 × 24GB_GPU` + `4 × M4Max_128GiB` | `dp` | **4** | `M4Max_128GiB`: `[0, 18)`, `[18, 34)`, `[34, 50)`, `[50, 61)` (collapses Tor hops from 22 to 5) | `3,469.41 ms` |

Notice how `dp` on the 3-Mac hybrid fleet packs all 3 dense layers *plus* 3 MoE layers onto Stage 0 (`[0, 6)`, `19,155,894,156` B required vs. `21,365,782,272` B available)—something a uniform-layer average could never compute safely.

### 3.6 CLI Reference & Exit Codes (`python/pu_planner/__main__.py`)

Two subcommands: `python3 -m pu_planner size` and `python3 -m pu_planner plan`.

| Flag | Subcommands | Default | Allowed Values / Description |
| --- | --- | --- | --- |
| `--config <path>` | `size`, `plan` | Required | Local Hugging Face `config.json` |
| `--index <path>` | `size`, `plan` | Required | Local `model.safetensors.index.json` |
| `--fleet <path>` | `plan` | Required | Local aggregate `fleet.json` (zero peer IDs) |
| `--ctx-len <int>` | `size`, `plan` | `4096` | Sequence length (`>= 1`) |
| `--batch-size <int>` | `size`, `plan` | `1` | Concurrent sequences (`>= 1`) |
| `--kv-dtype <dtype>` | `size`, `plan` | `bf16` | `fp8`, `bf16` |
| `--weight-dtype <dtype>` | `size`, `plan` | `auto` | `auto`, `int4_g128`, `int8`, `fp8`, `fp16`, `bf16`, `fp32`, `mxfp4`, `mxfp8` |
| `--strategy <name>` | `plan` | `dp` | `dp`, `largest-remainder` |
| `--forbidden-cuts <list>` | `plan` | None | Comma-separated internal cut indices `1..L-1` (e.g., `1,2`) |
| `--remote-boundary` | `plan` | Off | Charge `embed` to stage 0 and `lm_head` to final stage |
| `--json` | `size`, `plan` | Off | Compact single-line JSON instead of 2-space indented JSON |

| Exit Code | Meaning | `stdout` | `stderr` |
| ---: | --- | --- | --- |
| `0` | Success (exact sizing or feasible plan) | Valid JSON (`allow_nan=False`) | Empty |
| `1` | Infeasible fleet (insufficient memory, pending exhaustion, or blocked cuts) | Empty | `infeasible: <reason>` |
| `2` | Invalid input (bad CLI args, malformed/oversized JSON, corrupt header, forbidden identity field, non-finite timing) | Empty | Sanitized `invalid input: ...` (zero tracebacks, zero paths, zero tensor names, zero rejected flag values) |

---

## 4. Quick Start & Real Usage Examples

### Copy-pasteable CLI walkthrough

Run from the repository root (Python 3.10+, no installation needed via `pu_planner.py`):

```sh
TMP=$(mktemp -d)

cat > "$TMP/config.json" <<'EOF'
{
  "model_type": "llama",
  "num_hidden_layers": 4,
  "hidden_size": 4096,
  "intermediate_size": 14336,
  "num_attention_heads": 32,
  "num_key_value_heads": 8,
  "head_dim": 128,
  "vocab_size": 128256,
  "torch_dtype": "bfloat16"
}
EOF

python3 -c '
import json, sys
wm = {
    "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
    "model.norm.weight": "model-00002-of-00002.safetensors",
    "lm_head.weight": "model-00002-of-00002.safetensors",
}
for i in range(4):
    shard = f"model-0000{1 if i < 2 else 2}-of-00002.safetensors"
    for t in ("input_layernorm.weight", "post_attention_layernorm.weight",
              "self_attn.q_proj.weight", "self_attn.k_proj.weight",
              "self_attn.v_proj.weight", "self_attn.o_proj.weight",
              "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight"):
        wm[f"model.layers.{i}.{t}"] = shard
print(json.dumps({"weight_map": wm}, indent=2))
' > "$TMP/model.safetensors.index.json"

cat > "$TMP/fleet.json" <<'EOF'
{
  "classes": [
    {
      "class_name": "24GB_GPU",
      "count": 2,
      "memory_bytes": 24000000000,
      "pending_bytes": [0, 500000000],
      "mem_bw_gbps": 500,
      "compute_tflops": 50
    },
    {
      "class_name": "M4Max_128GiB",
      "count": 1,
      "memory_bytes": 137438953472,
      "unified_memory": true,
      "pending_bytes": 0,
      "uplink_mbps": 4.0
    }
  ]
}
EOF

# 1. Exact per-layer sizing
python3 -m pu_planner size \
  --config "$TMP/config.json" \
  --index "$TMP/model.safetensors.index.json" \
  --ctx-len 4096 --batch-size 8 --kv-dtype fp8 --weight-dtype int4_g128

# 2. Contiguous cut plan over the aggregate fleet
python3 -m pu_planner plan \
  --config "$TMP/config.json" \
  --index "$TMP/model.safetensors.index.json" \
  --fleet "$TMP/fleet.json" \
  --ctx-len 4096 --batch-size 8 --kv-dtype fp8 --weight-dtype int4_g128 \
  --strategy dp --json

rm -rf "$TMP"
```

In this example, each layer requires `112,464,000` B of `int4_g128` weights and `67,108,864` B of `fp8` GQA KV cache (`2,048 B/tok × 4096 × 8`). `plan` packs all 4 layers plus `norm` (`2,112` B) onto a single `24GB_GPU` stage (`total_required_bytes: 718293568`, `available_bytes: 21365782272`, `headroom_bytes: 20647488704`, `t_ring_ms: 306.72`).

### Python API example

Public exports in `pu_planner` (`pu_planner.py` at repo root and `python/pu_planner/__init__.py`): `Infeasible`, `Model`, `load_fleet`, `load_model`, `plan`.

```python
from pathlib import Path
from pu_planner import Infeasible, load_fleet, load_model, plan

model = load_model(
    Path("config.json"),
    Path("model.safetensors.index.json"),
    weight_dtype="int4_g128",
    kv_dtype="fp8",
)
fleet = load_fleet(Path("fleet.json"))

try:
    result = plan(
        model,
        fleet,
        ctx_len=4096,
        batch_size=32,
        strategy="dp",
        forbidden_cuts={1, 2},
        remote_boundary=False,
    )
except Infeasible as err:
    raise SystemExit(f"fleet cannot host model: {err}")

for stage in result["stages"]:
    print(
        f"stage {stage['stage_index']}: {stage['class_name']} "
        f"layers [{stage['layer_start']}, {stage['layer_end']}) "
        f"req={stage['total_required_bytes']} B headroom={stage['headroom_bytes']} B"
    )
```

### Hybrid recurrent / wide-boundary `config.json` extension

For architectures with non-uniform cut payloads (e.g., mHC / AttnRes) or hybrid recurrent + sliding-window caches, add an optional `pu_planner` object inside `config.json`:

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

See [python/pu_planner/USAGE.md](../../python/pu_planner/USAGE.md) for concise operator reference notes.

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

`pu-planner` treats every manifest, sidecar, safetensors header, and fleet file as untrusted input. Its defenses map directly to [INVARIANTS.md](../../INVARIANTS.md) and the negative test suite in [SECURITY.md](../../SECURITY.md#negative-security-test-suite-s1s10):

| Attack / Failure Class | Invariant / Test ID | Concrete Defense in `pu-planner` | What the Permanent Tests Prove |
| --- | --- | --- | --- |
| **Network or DNS leak during offline planning** | `INV-2`, `INV-3`, `S1` | Pure local file I/O; zero socket imports; `:` and `/` rejected in shard/sidecar names before open. | `test_no_sockets_or_dns_touched_offline` patches `socket.socket`, `create_connection`, `getaddrinfo`, and `gethostbyname` to fail on call; verifies zero network/DNS activity and URL rejection. |
| **Memory bombs & malformed metadata** | `INV-7`, `S2` | `100,000,000`-byte `fstat` cap before decode; header-only `<Q` safetensors read; `count.bit_length() > 64` shape product cutoff; duplicate-key and `NaN`/`Infinity` rejection; catches `RecursionError`, `UnicodeDecodeError`, `OverflowError`. | `test_safetensors_prefix_bombs_rejected_bounded`, `test_safetensors_boundary_header_length_and_deep_json`, `test_deep_nesting_and_invalid_utf8_frames_reject_cleanly`, `test_tensor_shape_count_boundary_and_sidecar_ambiguity`, `test_json_size_limit_before_decode` verify bounded exit `2` on `2^64-1` / `100,000,001`-byte prefixes, 5,000-deep JSON nesting, invalid UTF-8, and `2^64` shapes. |
| **Tampered shards & silent undercounting** | `INV-2`, `S2` | Verifies contiguous non-overlapping `data_offsets` matching payload EOF, exact `elements * bits == span * 8`, bidirectional tensor-set equality against `weight_map`, and exact sidecar-vs-header size agreement. | `test_safetensors_corrupt_frames_and_duplicate_header`, `test_shard_header_set_must_match_index_both_directions` prove truncated payloads, holes, overlaps, unknown dtypes, missing indexed tensors, extra unindexed tensors, and sidecar conflicts all exit `2`. |
| **Path traversal, symlink escapes, FIFOs & TOCTOU swaps** | `INV-7`, `S2` | Rejects `../`, `/`, `\`, `:`, NUL in manifest filenames; opens with `O_NONBLOCK` + `S_ISREG` check; passes `O_NOFOLLOW` for shards and sidecars. | `test_manifest_path_escapes_and_urls_rejected`, `test_shard_swap_race_symlink_and_fifo_rejected`, `test_sidecar_symlink_swap_after_validation`, `test_nonregular_json_inputs_do_not_wait_for_writers` prove traversal, dangling/live symlinks, directories, FIFOs, and mid-open `os.open` symlink/FIFO swaps exit `2` without hanging. |
| **Peer-identity leakage & fake-speed capture** | `INV-3`, `S4` | Closed 12-field fleet schema rejects any unknown key (`peer_id`, `node_id`, `onion`, `ip`, `host`, `address`, uppercase or top-level variants); `class_name` regex forbids dots/colons. | `test_identity_keys_rejected_without_canary_echo`, `test_fleet_alias_top_level_identity_and_pending_multiset`, `test_malformed_fleet_and_identity_rejected` prove identity fields exit `2` and output JSON contains zero identity keys. |
| **Canary / path / secret leakage in stderr** | `S6` | `InputError` uses fixed messages and schema names only; `_Parser.error()` strips rejected CLI values; `OSError` omits file paths; header/tensor mismatches never echo tensor names. | `test_manifest_rejection_never_echoes_canary_tensor_names`, `test_cli_does_not_echo_paths_or_rejected_arguments`, `test_custom_tensor_names_stay_private_on_success_and_header_mismatch`, `test_unindexed_shard_tensors_and_invalid_metadata_stay_private` prove canary markers never appear in stdout, stderr, or exceptions. |
| **Boundary confidentiality honesty** | `INV-4` | `embed` + `lm_head` stay on client by default; `--remote-boundary` is explicit opt-in and never claims Tier 1 confidentiality. | `test_single_stage_boundary_charge_and_custom_reserve` verifies exact local vs. remote stage byte accounting. |
| **Pending oversubscription, illegal cuts & algorithmic DoS** | `INV-1`, `INV-7` | Exact per-slot pending-reservation multiset (never reuses a slot); positive-availability requirement even for 0-resident offloaded layers; bounded inventory DP (`4,096` states, `300,000` transitions) + `128`-wide capacity repair; pure deterministic `plan()`. | `test_pending_and_forbidden_cuts_numeric_edges`, `test_zero_active_pending_exhausted_is_infeasible_not_invalid`, `test_inventory_over_limit_still_finds_nonseparable_feasible_split`, `test_thousand_class_inflated_histogram_bounded_time`, `test_planner_purity_determinism_and_forbidden_fallback` prove exact pending accounting, non-monotone repair past 4,096 states, `<4s` runtime on 1,000-class × 80-slot fleets, and zero input mutation. |

---

## 6. File & Test Map

| File | Role / Ownership |
| --- | --- |
| [`pu_planner.py`](../../pu_planner.py) | Root checkout shim enabling `python3 -m pu_planner` and `import pu_planner` without installation |
| [`pytest.ini`](../../pytest.ini) | Adds repo root to `pythonpath` for `pytest` discovery |
| [`python/pu_planner/__init__.py`](../../python/pu_planner/__init__.py) | Public library exports: `Infeasible`, `Model`, `load_fleet`, `load_model`, `plan` |
| [`python/pu_planner/__main__.py`](../../python/pu_planner/__main__.py) | CLI entry point (`size` and `plan` subcommands), sanitized argument parser, exit codes `0`/`1`/`2` |
| [`python/pu_planner/_inputs.py`](../../python/pu_planner/_inputs.py) | Bounded regular-file JSON reader, header-only `.safetensors` validator, sidecar loader, `InputError` |
| [`python/pu_planner/fleet.py`](../../python/pu_planner/fleet.py) | Closed-schema aggregate hardware histogram loader (`Slot`, `load_fleet`), usable & pending memory math |
| [`python/pu_planner/model.py`](../../python/pu_planner/model.py) | Exact per-layer weight, KV, recurrent, and boundary sizing (`Model`, `load_model`, `RATES`, `KV_BYTES`) |
| [`python/pu_planner/planner.py`](../../python/pu_planner/planner.py) | `dp` ring-time minimizer, bounded capacity repair, `largest-remainder` splitter (`plan`, `Infeasible`) |
| [`python/pu_planner/USAGE.md`](../../python/pu_planner/USAGE.md) | Concise operator reference for manifest layouts, fleet fields, and planner heuristics |
| [`tests/test_planner.py`](../../tests/test_planner.py) | 43 unit & CLI tests covering Llama-3 70B, DeepSeek-V3/V4 671B, hybrid/linear/MX layouts, headers, and negative cases |
| [`tests/test_redteam_issue_19.py`](../../tests/test_redteam_issue_19.py) | 18 permanent adversarial regression tests covering `S1`, `S2`, `S4`, `S6`, TOCTOU races, header bombs, and DP edge cases |

### Running the tests

```sh
# Full repository verification (all unittest suites + offline Markdown link & mission parity check)
python3 check.py

# Target only planner unit tests or red-team regression tests
python3 check.py tests/test_planner.py
python3 check.py tests/test_redteam_issue_19.py

# Run with pytest (optional)
pytest -q tests/test_planner.py tests/test_redteam_issue_19.py

# Whitespace and diff hygiene
git diff --check
```

[Invariants](../../INVARIANTS.md) · [Architecture](../../ARCHITECTURE.md) · [Security](../../SECURITY.md) · [Prior Art](../PRIOR_ART.md) · [Protocol](../PROTOCOL.md) · [Training](../TRAINING.md) · [Roadmap](../../ROADMAP.md)

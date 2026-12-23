# Planner Contracts: One Ruler for Python, Rust, CPU Preflight, and DiLoCo Admission

This module is the **shared measurement contract** for Issue #28. It makes three things agree before a session or training round opens:

1. Python `pu_planner` and Rust `pu_shards` read the same Hugging Face decoder fields and names for the same byte counts.
2. Placement charges real physical copies (tied embeddings, client boundary roles) and a separate `local-cpu` profile mirrors the real opset-1 supervisor/worker reservation budgets.
3. DiLoCo refuses a round at `open_round()` if the effective round byte cap cannot hold `min_quorum` fixed codec frames.

The reference [pu-planner guide](pu-planner.md) covers pre-existing sizing/DP mechanics; this page documents the Issue #28 contract, evidence split, CPU budgets, and training preflight together.

Related: [Architecture](../../ARCHITECTURE.md) · [Invariants](../../INVARIANTS.md) · [Security](../../SECURITY.md) · [Roadmap](../../ROADMAP.md) · [Protocol](../PROTOCOL.md) · [Training](../TRAINING.md)

---

## 1. Plain-English Overview

### Two rulers, one model

Imagine two carpenters measuring the same room:

- **Carpenter A** is the Python planner. It predicts how many bytes each layer takes, how much KV cache it needs, and which cuts fit a fleet.
- **Carpenter B** is the Rust splitter/supervisor. It physically writes safetensors shards and enforces the worker/supervisor memory caps.

If their rulers disagree by even one interpretation — does `head_dim` default to 128 or `hidden / heads`? Does `num_key_value_heads: null` mean MHA? Does `top_k: 50` mean the MoE router or sampling? — a plan that looks valid offline can fail during a real split or reservation. Issue #28 gives both carpenters a **versioned fixture corpus** ([planner-v1.json](../../contracts/fixtures/planner-v1.json)) and pins the resolution rules in both languages.

### A tied embedding is one stored object, but two physical hosts still need bytes

A model can store one embedding matrix and reuse it as the output head (`tie_word_embeddings: true`, no `lm_head.weight`). On one host, that is one copy. If the first and last pipeline stages sit on **two different physical hosts**, each host must hold that copy. The planner therefore charges the alias at both ends and refunds one copy only when a single stage covers the whole model. If `lm_head.weight` is explicitly stored, it is a separate allocation even when tying is enabled.

### "Estimate" is not "admission"

- `offline_estimate` answers an aggregate placement question over hardware classes. It is not a runnable host claim.
- `cpu_preflight` checks one fixed published cut on one local CPU host against the real opset-1 client + supervisor + two-worker budgets.
- Both always return `admitted: false`. Only the Rust supervisor's live checks (`SplitModel.reserve`, digest-bound config, verified shard inventory, worker startup) admit a session. Only a successful reservation proves local bytes fit.

### Fixed-size frames must fit a quorum before work starts

DiLoCo's FP16/INT8 updates are fixed-length for a verified parameter schema. If `max_round_bytes` cannot hold `min_quorum` frames, opening the round is impossible. The aggregator now checks that before activating the round or asking workers to train. A feasible partial cap still works: retain enough reveals for quorum and reject extra ones before copying them.

---

## 2. Where It Fits in the System

```mermaid
flowchart LR
    subgraph Inputs["Local inputs (no hub / no network)"]
        CFG["config.json\n(HF + optional pu_planner)"]
        IDX["model.safetensors.index.json\n(weight_map + sidecars)"]
        HDR["optional local .safetensors\n(header-only)"]
        FLT["fleet.json\n(aggregate classes only)"]
    end

    subgraph Py["Python pu_planner"]
        DEC["_decoder.py\nresolve HF fields + reconcile K/V"]
        INP["_inputs.py\nbounded JSON/header reader"]
        MOD["model.py\nper-layer bytes, KV, states, boundary"]
        PL["planner.py\noffline dp / largest-remainder"]
        CPU["_cpu.py\nfixed-cut local-cpu budget"]
        INP --> DEC --> MOD
        MOD --> PL
        MOD --> CPU
    end

    subgraph Rust["Rust control plane"]
        RCFG["pu-shards config.rs\nsame defaults/dtypes"]
        SPLIT["pu-shards splitter\nphysically writes shards"]
        SUP["pu-supervisor + 2 workers\nreserve / forward / free"]
        CLIENT["pu_worker SplitModel\nclient embed/norm/head"]
    end

    CORPUS["contracts/fixtures/planner-v1.json\n(version 1 parity corpus)"]
    CORPUS -.->|"tests only, never runtime"| Py
    CORPUS -.->|"tests only, never runtime"| RCFG

    CFG --> INP
    IDX --> INP
    HDR --> INP
    FLT --> PL
    FLT --> CPU
    DEC --> RCFG
    CFG --> RCFG --> SPLIT --> MAN["manifest.json"]
    MAN --> SUP
    PAYLOAD["plan JSON\nevidence=offline_estimate | cpu_preflight\nadmitted=false"]
    PAYLOAD --> ROUTE["later: random peer selection / supervisor live proof"]

    subgraph Training["DiLoCo training admission"]
        SCHEMA["verified parent schema\n+ pinned fp16/int8 codec"] --> WIRE["expected_wire_bytes"]
        CAPS["min(MAX_WIRE_BYTES, participant budget,\nlocal cap, pinned round cap)"] --> EFF["effective_max_round_bytes"]
        WIRE --> CHK{"min_quorum * frame <= cap ?"}
        EFF --> CHK
        CHK -->|"no"| REFUSE["ResourceLimitError\nround stays idle, zero worker work"]
        CHK -->|"yes"| OPEN["_active round opens"]
    end
```

The same three-layer contract appears in the code:

- **Decoder + storage contract:** `resolve_decoder` / `reconcile_projections` / `_Dimensions` in Python match `HfModelConfig` / `KvLayout` in Rust.
- **Placement contract:** `plan()` decides spans and bytes; `cpu_plan()` checks a fixed cut against the actual opset-1 layout described in [PROTOCOL.md](../PROTOCOL.md#local-inference-opset-1).
- **Training admission contract:** `open_round()` derives the frame length from `ModelConfig` + `compute_expected_wire_bytes` before constructing `_ActiveRoundState`.

---

## 3. How It Works (Building Blocks & Design)

### 3.1 Versioned corpus: `contracts/fixtures/planner-v1.json`

Top-level `"version": 1`. Both languages read it directly; neither runtime special-cases fixture IDs.

| Section | What it pins |
| --- | --- |
| `cases` | 14 decoder cases: dense Qwen3 implicit/explicit `head_dim`, Mistral omitted vs `null` KV heads, Qwen3MoE sampling-only `top_k`, nested `text_config`, router + sampling coexistence, expert-pool aliases, non-matching identity, and 5 reject cases. Positive cases carry `expected.{heads,kv_heads,head_dim,bf16_kv,experts,router}` and optionally `placement`. |
| `nested_dtypes` | 10 outer/inner `dtype` ↔ `torch_dtype` pairs with expected physical dtype, KV dtype/bytes, optional weight rate, reject flag, or sizing override. |
| `state` | 3 V1 state schedule cases (`csa2`, `kda`, `full_attention`) with raw V1 bytes and separate offline `override` bytes. |

The two dense Qwen3 placement cases both require the same numbers:

```text
hidden = 128, heads = 4, kv_heads = 2, head_dim = 128, context = 4096, BF16
KV elements per layer per token = 2 (K+V) * 2 kv_heads * 128 = 512
BF16 KV bytes per layer per token   = 512 * 2 = 1,024
Layer stored bytes:
  q_proj [512,128] + k_proj [256,128] + v_proj [256,128] + o_proj [128,512]
  + gate [512,128] + up [512,128] + down [128,512]  -> 786,432 bytes
KV at 4,096 positions = 4,096 * 1,024            -> 4,194,304 bytes
Total stage requirement                         -> 4,980,736 bytes
```

A `3,000,000`-byte slot fails; so does `4,980,735`. An exact `4,980,736`-byte slot has zero headroom. This holds with both implicit and explicit `head_dim`, for both `dp` and `largest-remainder`, and is checked physically by Rust `split_model` (`per_layer_stats[0].total_bytes == 786,432`, `stage_state_bytes(range, 4096) == 4,194,304`).

The runtime derives placement from actual header projection widths, not fixture labels: changing `num_key_value_heads` to 4 doubles `bf16_kv` to `2,048` and adds `131,072` stored bytes for the wider K/V projections.

#### Decoder contract

Both runtimes implement this same field-resolution contract: `_decoder.py` in Python and `config.rs` in Rust. The corpus below is the executable specification; neither runtime branches on fixture IDs.

##### Decoder resolution order (`python/pu_planner/_decoder.py`, Rust `config.rs`)

1. **Aliases first** (reject duplicate aliases): `n_layer→num_hidden_layers`, `n_embd→hidden_size`, `n_head→num_attention_heads`, `dtype→torch_dtype`, `num_experts→num_routed_experts`, `moe_top_k`/`router_top_k→num_experts_per_tok`, `hyper_connection_streams`/`state_width_multiplier→mhc_expansion_rate`.
2. **`text_config` merge:** wrapper fields + nested decoder fields. Shared numeric/boolean fields in both locations must agree; `torch_dtype` strings may differ only if both map to the same physical dtype. Decoder identity for defaults comes from `text_config` if it declares `model_type` or `architectures`, otherwise the wrapper.
3. **Numeric bounds:** decoder dims fit `< 2^32`; byte counts fit `< 2^64`; `tie_word_embeddings` must be a real boolean; strings/architectures are type-checked; layers ≤ `65,534`; `csa_window_size == 0` rejected.
4. **Exact model identity only** (never prefix matching): `llama`, `qwen2`, `qwen3`, `qwen2_moe`, `qwen3_moe`, `mistral`, `mixtral`, `gpt_neox`. When both `model_type` and `architectures[0]` are present, both must name the same family (`<Stem>Model` or `<Stem>ForCausalLM`); otherwise no default is applied. For example `model_type: qwen3` + `architectures: ["Qwen3NextForCausalLM"]` is *not* Qwen3.

| Family | Default query heads | Default KV heads | Fixed default `head_dim` |
| --- | ---: | ---: | ---: |
| `llama` / Llama | 32 | none (MHA) | derived from `hidden / heads` |
| `qwen2` / Qwen2 | 32 | 32 | derived |
| `qwen3` / Qwen3 | 32 | 32 | **128** |
| `qwen2_moe` / Qwen2Moe | 16 | 16 | derived |
| `qwen3_moe` / Qwen3Moe | 32 | **4** | derived |
| `mistral` / Mistral, `mixtral` / Mixtral | 32 | 8 | derived |
| `gpt_neox` / GPTNeoX | 64 | none (MHA) | derived |

5. **Omitted vs explicit `null`:** omitted KV heads may take the architecture default (`mistral` omitted → 8). Explicit `"num_key_value_heads": null` on a recognized decoder selects **query heads** (MHA; `mistral-null` → 16, `bf16_kv = 2048`). Unrecognized explicit null drops the field and also resolves to query heads.
6. **Expert pools and router fan-out:** `num_routed_experts`, `n_routed_experts`, `num_local_experts` are aliases; disagreeing values reject. Router fan-out comes only from `num_experts_per_tok` / `moe_top_k` / `router_top_k`, must be `1..min(experts, 32)`, and must not exceed the pool. Bare `top_k` is sampling only — `qwen3-moe-sampling-only` with `num_experts: 48, top_k: 50` has `experts=48, router=null` and is valid.
7. **Native K/V projection reconciliation:** for standard BF16/F16/F32/F64/FP8 K/V weights, headers may fill missing axes (infer `num_key_value_heads` from `out_features / head_dim`), but may never override an existing/defaulted axis and never guess packed expert projections. MLA checks `kv_a_layernorm`, `kv_a_proj_with_mqa` (`rows >= kv_lora_rank`, derives `qk_rope_head_dim`), etc.

##### Nested dtype agreement and physical format

The nested `dtype`/`torch_dtype` pair is reconciled **before** storage overrides: identical strings agree; different strings must resolve to the same physical format. Physical aliases live in `_PHYSICAL_DTYPES` and Rust `TensorDtype::from_torch_dtype`.

| Outer / inner | Result |
| --- | --- |
| `float8_e4m3fn` / `fp8` | Agree → `F8_E4M3`, `kv_dtype=fp8`, 512 KV B/layer/token |
| `fp8` / `float8_e5m2` | **Reject** (E4M3 vs E5M2 differ despite same width) |
| `float8_e5m2` / `" F8_E5M2 "` | Agree after ASCII trim → `F8_E5M2`, 512 KV B |
| `fp8_e4m3` / `mxfp8` | Physical `F8_E4M3`; decoder spelling `mxfp8` selects inferred `mxfp8` weight rate + scales; KV `fp8`, 512 B |
| `bf16` / `bfloat16`; `torch.bfloat16` / `BF16` | Agree → `BF16`, 1024 KV B |
| `torch.bf16` / `bf16` | **Reject** (`torch.bf16` is not a recognized alias; asymmetric) |
| `"\u001cbf16"` / `bf16` | **Reject**: Python `strip()` treats `\x1c`–`\x1f` as whitespace, Rust `trim()` does not, so Python rejects those separators explicitly |
| `future` / `FUTURE` | **Reject** (different unknown physical dtypes) |
| `future` / `future` | Identical strings agree, but sizing still needs a supported rate or `weight_dtype="bf16"` override |

Physical dtype and storage rate are distinct: `F8_E5M2` has the same 1-byte width as `F8_E4M3` for cache math, but remains a different physical tag. `mxfp8`/`mxfp4` rates include block scales; `mxfp8` spelling alone changes the inferred weight rate, not the cache width.

##### V1 state schedules vs offline overrides

The `state` fixture uses one Llama layer of four `4×4` BF16 projections (`4 * 4 * 4 * 2 = 128` stored bytes, `hidden=4`, `heads=1`, BF16 KV row `2 * 1 * 4 * 2 = 16 B/token`). At 4,096 positions V1 `stage_state_bytes` charges:

| Layer fields | V1 bytes at ctx 4096 | Offline `layer_states` override | Override bytes |
| --- | ---: | --- | ---: |
| `layer_types=["csa2"], csa_window_size=1` | `65,536` (`4096*16`) + 128 layer | `kv_elements_per_token=8, window_tokens=1` | 16 B (`1*8*2`) + layer |
| `layer_types=["kda"], recurrent_state_bytes_per_layer=16` | `65,552` (`65,536+16`) + layer | `kv_elements_per_token=0, recurrent_bytes_per_sequence=16` | 16 B + layer |
| `layer_types=["full_attention"], recurrent_state_bytes_per_layer=16` | `65,552` + layer | `kv_elements_per_token=8` | 65,536 B + layer |

Without `pu_planner.layer_states`, the V1 schedule charges **both full-context KV and declared fixed state on every layer**: `csa_window_size` does not truncate KV, `kda` does not remove KV, `full_attention` does not remove fixed state. Labels alone are not proof. `pu_planner.layer_states` supplies explicit per-layer assumptions; they are offline estimates, not V1 reservation evidence. The existing HF `sliding_attention` + `sliding_window` discount is likewise offline-only; the supervisor does not apply it.

### 3.2 Model summary and placement evidence

`load_model(config_path, index_path, *, weight_dtype="auto", kv_dtype="bf16")` returns immutable `Model`:

| Field | Meaning |
| --- | --- |
| `hidden_size`, `weight_dtype`, `kv_dtype` | Logical row width and chosen storage/cache formats |
| `layer_weight_bytes` | Stored bytes per layer |
| `layer_active_weight_bytes` | Resident bytes per layer (differs when `tensor_active_bytes` offloads tables) |
| `kv_bytes_per_layer_tok` | Uniform KV B/token/layer, or `None` when `layer_states` vary |
| `shared_boundary_bytes` | `{embed, norm, lm_head}` stored bytes |
| `layer_states` | Per-layer `_State(kv_bytes_per_token, recurrent_bytes_per_sequence, window_tokens)` |
| `boundary_bytes_per_token` | `L+1` activation cut payload widths (default `2 * hidden * mhc_expansion_rate`) |
| `top_k`, `tied_embeddings` | Router fan-out (if any) and HF tying flag |
| `cpu_layout` | `CpuLayout` only when local headers satisfy the closed opset-1 kernel; otherwise `None` |

`model.summary(ctx_len, batch_size)` returns `evidence: "offline_estimate"`, `admitted: False`, `model_summary` (weight totals, per-layer KV/recurrent/active arrays, boundaries, `top_k`, context/batch) and `shared_boundary_bytes`. Cache per layer is `kv_bytes_per_token * batch * min(ctx, window or ctx)`; recurrent state scales with batch, not context. `mhc_expansion_rate` aliases and `attn_res_blocks` follow the rules in [planner inputs](../../python/pu_planner/USAGE.md).

#### Host accounting (`offline_estimate`)

Each consumed fleet slot represents a **distinct physical host**, even if two slots share a hardware class. Pending bytes are subtracted; usable memory rules are in [pu-planner](pu-planner.md#exact-usable-and-available-memory-formulas).

| Profile | Embedding | Final norm | LM head | Client weight bytes |
| --- | --- | --- | --- | --- |
| `offline`, local boundary (default) | client | **last stage** | client | `embed + lm_head` |
| `offline`, `--remote-boundary` | first stage | last stage | last stage | `0` |
| `local-cpu` | client | client | client | `embed + norm + lm_head` (head aliases embed if tied) |

Tying rules:

- `tie_word_embeddings: true` and no `lm_head.weight`: one stored tensor (`head_alias_bytes = embed bytes`). Remote distinct ends each charge those bytes; a single full-span stage (`start=0,end=L`) subtracts one copy.
- Explicit `lm_head.weight` present: it is its own allocation even if `tie_word_embeddings: true`; alias bytes become 0.
- Offline local estimate does **not** check client RAM; CPU preflight does.

Worked tied example (3 layers, `hidden=4, heads=2, vocab=16, BF16, ctx=1`): each layer stores one `q_proj` = 32 B and has `2*2*2*2 = 16` KV B; embed = 128 B; norm = 8 B.

```text
local multi-stage [48, 48, 56]:
  stages (weights, kv) = (32,16), (32,16), (32+8 norm,16); client = 128 B embed
distinct remote hosts [176, 232]:
  stage1 = 32 + 128 embed + 16 KV = 176
  stage2 = 64 layers + 8 norm + 32 KV + 128 alias = 232; weights reported (160, 200)
co-located full span [280]:
  weights 96 layers + 128 embed + 8 norm + 128 alias - 128 refund = 232; KV 48; total 280
explicit lm_head example (2 layers, earlier fixture):
  remote full span total 360 (weights 328 + KV 32)
  local one-stage stage total 104, plus 256 B client weights (embed + separate lm_head)
```

#### Planning algorithms and result JSON

- `_check_capacity` first proves indivisible block→slot nested capacity (largest blocks to largest slots, multiple blocks may share one slot). If a tied alias could let a single host cover 0..L, it does not prune that exact single-host case.
- `dp` (default): shortlist bucketed by equivalent span costs, relax cuts in topological order; add inventory counters only for overdrawn slots. Bound: `_STATE_LIMIT = 4096` inventory states, `_TRANSITION_LIMIT = 300,000` transitions per refinement. On exhaustion, `_repair` tries largest-span-first fitting plus ascending/descending capacity orders, then bounded capacity DP (`_CAPACITY_WIDTH = 128` inventories/stage, preferring slack then reach). A returned plan always satisfies exact bytes/inventory/cuts; pruning can produce `search_exhausted`, not proof of no order.
- `largest-remainder`: apportions layers proportional to capacity across at most `L` largest slots, minimizes quota deviations, falls back to `dp` ring search on miss.
- Stage timing for `dp`: `max(read_time, compute_time) + hop(payload)`; `_flops_per_byte = 2 * batch * 64 / RATES[dtype]` (two FLOPs/param/batch row); defaults `mem_bw_gbps=500`, `compute_tflops=50`, `uplink_mbps=4.0`. Link bytes/s = `min(uplink*1e6, 4e6 circuit, 10e6 guard, (500*498)/0.200)`. Non-finite values reject.

Output stages are half-open `[layer_start, layer_end)`. Each stage reports `class_name`, `storage_bytes`, `weight_bytes` (resident), `kv_bytes`, `recurrent_bytes`, `output_bytes`, `workspace_bytes`, `pending_bytes`, `total_required_bytes`, `available_bytes`, `headroom_bytes`, `stage_index`. Top-level result also includes `profile`, `strategy`, `client_local_boundary`, `client_weight_bytes`, `stage_count`, `t_ring_ms`.

### 3.3 Bounded input/header ingestion (`_inputs.py`)

| Guard | Exact behavior |
| --- | --- |
| JSON/header file cap | `100,000,000` bytes checked from `fstat` before read; rechecked if size changes mid-read |
| Regular file only | `O_NONBLOCK`, `fstat` `S_ISREG`; rejects FIFO/device/directory |
| Manifest sibling opens | No `/ \ : \0` in shard/sidecar filename; `lstat` regular file; `O_NOFOLLOW` closes swap races; no arbitrary URL/path escape |
| JSON strictness | Duplicate keys reject; `NaN`/`Infinity` reject; integer fields require real `int` (not `bool`/`float`) |
| Tensor rank / elements | rank ≤ **16**; each axis ≥ 1; element count < 2^64 (stops multiplying early) |
| Descriptor budget | Cumulative **24 MiB** (`25,165,824` B) across all local safetensors headers: per tensor `64 + 32 + utf8_name_len + (32 + 8*rank if rank else 0)`. Names UTF-8 ≤ 4,096 B. This is a Rust descriptor-unit bound, **not** a Python RSS or temporary JSON-decode bound. |
| Safetensors header | Header length ≤ 100 MB; payload spans contiguous `[0,payload)` with no holes/overlap; `elements * dtype_bits == (end-start)*8`; header tensor names equal index names for that shard; header byte size equals `tensor_bytes` sidecar if both present |
| Sidecars | `tensor_bytes`, `tensor_shapes`, `tensor_dtypes`, `tensor_active_bytes` inline/metadata or sibling `*.json`; unknown tensor names reject; uplink/rate finite positive after unit conversion |

`tensor_dtypes` accepts logical `mxfp4`/`mxfp8` inferred rates (17/33 B per 32 values along last axis, partial groups padded); explicit physical shapes/bytes win. `tensor_active_bytes` must be `0..size` for layer tensors and shared boundary tensors must stay fully resident. `metadata.total_size` never fills missing layers.

### 3.4 `local-cpu` preflight (`_cpu.py`)

`plan(..., profile="local-cpu", split=K)` models **one host**: one client + one supervisor + two workers, split `[0,K)` and `[K,L)`. It is a fixed-cut check, not a route/timing search. `K` must be a real `int` in `1..L-1` and not forbidden; invalid split/profile/forbidden cut raises `InputError` (CLI exit 2). `--remote-boundary` or no `--split` yields `insufficient_evidence`.

#### A layout gets CPU evidence only if every tensor matches the closed opset-1 kernel

Otherwise `cpu_layout is None` and `plan` raises `InsufficientEvidence(reason="insufficient_evidence")`, never `Infeasible`:

- `model_type` exactly `llama` or `qwen2`, no `text_config`, no `pu_planner` overrides, `hidden_act=silu` (default), causal, no sliding window, default RoPE (`rope_type` default; consistent `rope_theta`), valid `rms_norm_eps`, valid `max_position_embeddings` `< 2^32`, no `mhc_expansion_rate != 1`, no `attn_output_gate`, no MLA/KDA/CSA/AttnRes/Engram/layer_types outside `full_attention|attention|gqa|mha`.
- All tensors must be present in inspected local headers (no sidecar-only evidence) and consumed exactly once (`len(descriptors) == count`). No `tensor_active_bytes` offload.
- Router: **either** dense with no router fan-out **or** routed with both `num_routed_experts` and `num_experts_per_tok` (aliases included). Sampling-only bare `top_k` is not router evidence; router on dense inventory is rejected; routed requires gate + every `experts.{e}.{gate,up,down}_proj.weight`; expert enumeration bounded by actual header count; shared experts unsupported.
- Physical dtypes: native **BF16/FP32**; client boundary may also be native **F16**; MX pairs `(U8 padded nibbles or F8_E4M3, scale U8/F8_E8M0)` with scale shape `(*shape[:-1], ceil(width/32))` and matching data shape. **Any native F16 stage tensor (including a bias) → `insufficient_evidence`** until supervised F16 stage load is validated. Physical header dtype decides, not HF dtype or `--weight-dtype` override. Offline sizing still counts F16 as 2 B/element.
- Conversion mapping: non-FP32 native mappings are summed into `layer_mapping_bytes` because load can hold original + expanded FP32; FP32 native mapping adds 0 extra; MX adds packed data + scale bytes.

#### Exact CPU byte formulas

Constants: `_STATE_CAP = 256 MiB = 268,435,456`; `_WORKER_CAP = 4 GiB = 4,294,967,296`; `_CUT_PREFIX = 42 + 33 + 2*48 = 171` bytes (PU01 metadata, flags+anchor, two descriptors).

```text
payload          = 171 + 4 * batch * (hidden_size + 1)      # one-token decode cut
logits           = 4 * batch * vocab_size                    # FP32 logits
anchor           = 32 * (tokens + 1)
history          = 2 * anchor                                # supervisor two-chain history
worker FP32 row  = kv_elements * 4
supervisor row   = kv_elements * (8 if raw HF torch_dtype in {F64,I64,U64} else 4)

per stage [start,end):
  weights      = sum(4 * numel(logical tensor shapes))
  rows         = (end-start) * batch * tokens
  kv           = rows * worker_FP32_row
  supervisor_state = rows * supervisor_row + history
  resident     = weights + kv + anchor + 2 * payload
  load_peak    = weights + sum(layer_mapping_bytes[start:end])
  required     = max(resident, load_peak)

client      = client_fp32_weights + max(client_mapping, anchor + logits + 2 * payload)
supervisor  = history + 2 * payload
host total  = client + supervisor + sum(stage.required)
```

Guard limits before capacity math (`Infeasible` if exceeded): `tokens <= min(max_position_embeddings, 2^31-1)`, `payload <= 64 MiB`, `batch * heads * tokens <= 2^25` attention scores, `logits <= 256 MiB`, `supervisor_state <= 256 MiB` per stage, `required <= 4 GiB` per stage. Then the **largest available slot** (`slot.available`) must cover `total`; otherwise `Infeasible("local CPU host capacity exceeded")`. `admitted` is still `false`.

Supervisor cap row subtlety: the Rust splitter derives `kv_bytes_per_token_per_layer` from raw HF `torch_dtype` (or first physical tensor if absent), not from `--weight-dtype` or `--kv-dtype`. FP64/I64/U64 therefore double the supervisor's checked row (e.g., 512 vs 256 B for a 2-head, head_dim-64 layer) even though workers still reserve FP32 KV. The larger cap charge is **not** a second resident cache.

Worked real-reservation numbers (`test_cpu_reservation.py`): two layers/stage, batch 1, 300,000 positions:

```text
FP32 manifest row 256:  2*300000*256 + 64*300001 = 172,800,064 B / stage
FP64 manifest row 512:  2*300000*512 + 64*300001 = 326,400,064 B / stage  (> 256 MiB cap)
```

The planner matches `SplitModel.reserve` exactly, including rejection with `ERR_CAP` (wire code 4) at the cap boundary and at the real two-chain boundary. Qwen2 tied `1+2` split tests reserve 80 positions at batch 2, run a one-token forward, check FP32 logits byte count, and acknowledge `FreeSession`. Storage matrix: FP32/BF16 stages with FP32/F16 client weights pass; F16 stages (or one F16 stage bias) return `insufficient_evidence`; all-FP32 control passes.

### 3.5 DiLoCo fixed-frame admission (`aggregator.py`)

`open_round()` already derives verified parameter shapes, codec, expected wire/decoded sizes, and caps. Issue #28 adds one check **before** `_active` is set and before any worker request:

```text
expected_wire_bytes = compute_expected_wire_bytes(parent parameter shapes, codec)
frame = 16 B PUCG header + per tensor (2 B name len + name + 1 B rank
        + 4*rank dims + fp16: 2*N  |  int8: 4*ceil(N/32) + N)
effective_max_round_bytes = min(
    MAX_WIRE_BYTES (256 MiB),
    max(frame, frame * effective_max_participants),   # default participant budget
    local max_round_bytes (if any),
    pinned outer_optimizer_config["max_round_bytes"] (if any),
)
minimum_wire_bytes = min_quorum * frame
if minimum_wire_bytes > effective_max_round_bytes:
    raise ResourceLimitError(...)     # _active stays None
```

Defaults from `default_outer_optimizer_config`: `min_quorum=3`, codec `fp16` or `int8`. Default tiny model shapes give fixed frames **267,466 B (FP16)** and **150,706 B (INT8)**; with quorum 3 the minimum is **802,398 B** or **452,118 B**. Exact limit passes; one byte below rejects for pinned cap, local cap, mocked hard wire ceiling, and combinations.

Reveal-time partial budget (`submit_reveal`):

1. Validate buffer layout/true `nbytes` under `MAX_WIRE_BYTES`.
2. `remaining_budget = max_round_bytes - retained_reveal_bytes`; reject over-budget before copy as `round_byte_budget_exceeded`, terminal for that worker/round.
3. `max_single_copy = min(MAX_WIRE_BYTES, remaining_budget, expected_wire_bytes)`; oversized/malformed frames reject before `copy_bounded_wire_bytes`.
4. Full roster need not fit: 4 workers with cap `3*frame` retains 3, rejects 4th before snapshot with zero retained bytes added. Runner still computes all roster updates; the cap bounds **retained reveals**, not worker staging.

Independent checks remain unchanged: decoded all-gather `max_gather_bytes`, finite/norm/cosine filter, replay audit/eviction ledger, trimmed mean, validation gate, atomic checkpoint/lineage commit.

### 3.6 Outcomes and exit codes

`PlanningError` subclasses (`_inputs.py`) expose `.reason`:

| Class / `reason` | CLI exit | Meaning | Examples |
| --- | ---: | --- | --- |
| `Infeasible` / `infeasible` | 1 | Well-formed request provably cannot fit | 3 MB slot for dense Qwen3; total bytes − 1; CPU state/worker/logits/context cap; no slot |
| `InsufficientEvidence` / `insufficient_evidence` | 1 | Proof/layout missing or unsupported; not a capacity proof | `local-cpu` without complete headers, native F16 stage tensor, dense router inventory, sidecar-only shapes, `--remote-boundary` with local-cpu |
| `SearchExhausted` / `search_exhausted` | 1 | Bounded capacity search pruned inventories before finding a plan; a wider search might fit | injected small transition/width limits in tests |
| `InputError` (subclass of `ValueError`) | 2 | Malformed input/schema/CLI | split `0`/`L`, forbidden split, bad profile, rank 17, descriptor budget, conflicting configs, duplicate JSON key |

On exit 1/2, stdout is empty and stderr is prefix-tagged (`reason: ...` or `invalid input: ...`) without echoing file paths/tensor names/rejected values. From repo root import `PlanningError, Infeasible, InsufficientEvidence, SearchExhausted, load_model, load_fleet, plan` from `python.pu_planner`; catch `PlanningError` around **both** load and plan. The legacy root `pu_planner.py` shim exports only `Infeasible` among errors, so catching only it misses the other two.

---

## 4. Quick Start & Real Usage Examples

### 4.1 Copy-pasteable offline CLI: dense Qwen3 fixture, exact fit vs 3 MB reject

Run from the repository root. No installs, no payload files needed (`tensor_bytes` supplies the layer bytes):

```sh
d=$(mktemp -d)
cat >"$d/config.json" <<'JSON'
{"model_type":"qwen3","num_hidden_layers":1,"hidden_size":128,
 "num_attention_heads":4,"num_key_value_heads":2,"vocab_size":1024,
 "intermediate_size":512,"torch_dtype":"bfloat16"}
JSON
cat >"$d/index.json" <<'JSON'
{"weight_map":{"model.layers.0.attention.weight":"model.safetensors"},
 "tensor_bytes":{"model.layers.0.attention.weight":786432}}
JSON
cat >"$d/fleet-exact.json" <<'JSON'
[{"class_name":"CPU","count":1,"memory_bytes":4980736,"usable_memory_bytes":4980736}]
JSON
cat >"$d/fleet-3m.json" <<'JSON'
[{"class_name":"CPU","count":1,"memory_bytes":3000000,"usable_memory_bytes":3000000}]
JSON

python3 -m pu_planner plan --config "$d/config.json" --index "$d/index.json" \
  --fleet "$d/fleet-exact.json" --ctx-len 4096 --json
# exit 0; stages[0].total_required_bytes = 4980736, headroom_bytes = 0,
# evidence = "offline_estimate", admitted = false

python3 -m pu_planner plan --config "$d/config.json" --index "$d/index.json" \
  --fleet "$d/fleet-3m.json" --ctx-len 4096 --json
# exit 1, empty stdout, stderr starts with "infeasible:"
```

Both subcommands accept `--config --index --ctx-len --batch-size --kv-dtype {fp8,bf16} --weight-dtype {auto,int4_g128,mxfp4,fp8,mxfp8,int8,fp16,bf16,fp32} --json`. `plan` also accepts:

| Flag | Meaning |
| --- | --- |
| `--fleet PATH` | Aggregate hardware-class histogram (`fleet.json`), required |
| `--strategy {dp,largest-remainder}` | Offline placement strategy, default `dp` |
| `--forbidden-cuts 1,2` | Comma-separated internal boundaries `c` (`0 < c < L`) that no stage may cross |
| `--profile {offline,local-cpu}` | `offline` estimate (default) or fixed-cut two-worker CPU preflight |
| `--split K` | Published internal cut for `--profile local-cpu`; invalid/omitted handling is in §3.6 |
| `--remote-boundary` | Offline only: put embed/head on donor spans instead of client |

`size` omits `--fleet`, `--strategy`, `--forbidden-cuts`, `--profile`, `--split` and `--remote-boundary`; for the same inputs it returns the same `evidence: "offline_estimate", admitted: false` JSON envelope without `stages`.

### 4.2 Python API (catch all three outcomes)

```python
from python.pu_planner import (
    PlanningError, Infeasible, InsufficientEvidence, SearchExhausted,
    load_model, load_fleet, plan,
)

model = load_model("config.json", "model.safetensors.index.json",
                   weight_dtype="auto", kv_dtype="bf16")
fleet = load_fleet("fleet.json")
try:
    result = plan(model, fleet, ctx_len=4096, batch_size=2,
                  strategy="dp", forbidden_cuts=(), remote_boundary=False)
except PlanningError as exc:      # Infeasible | InsufficientEvidence | SearchExhausted
    print(exc.reason, exc)
else:
    assert result["evidence"] == "offline_estimate"
    assert result["admitted"] is False
    for stage in result["stages"]:
        print(stage["layer_start"], stage["layer_end"],
              stage["total_required_bytes"], stage["headroom_bytes"])
```

### 4.3 Local CPU profile (real local safetensors + published cut)

After `pu-shards split` writes a manifest and you know a legal published cut `K`:

```sh
python3 -m pu_planner plan \
  --config hf/config.json --index hf/model.safetensors.index.json \
  --fleet fleet.json --profile local-cpu --split 2 \
  --ctx-len 128 --batch-size 2 --json
```

The config/index must point at complete local safetensors headers with a supported Llama/Qwen2 layout. The result has `evidence: "cpu_preflight"`, `admitted: false`, `client_weight_bytes`, `client_required_bytes`, `supervisor_required_bytes`, `supervisor_history_bytes`, `cut_payload_bytes`, `logits_bytes`, `total_required_bytes`, `headroom_bytes`, and each stage's `weight_bytes`, `storage_bytes`, `kv_bytes`, `anchor_bytes`, `supervisor_state_bytes`, `load_peak_bytes`, `total_required_bytes`.

### 4.4 DiLoCo preflight check

```python
from pu_diloco.compression import compute_expected_wire_bytes
from pu_diloco.model import ModelConfig
from pu_diloco.spec import default_outer_optimizer_config

cfg = ModelConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2,
                  d_ff=176, max_seq_len=128)
frame = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), "fp16")
assert frame == 267_466          # int8 frame for same shapes is 150_706
outer = default_outer_optimizer_config(compression="fp16", min_quorum=3)
outer["max_round_bytes"] = 3 * frame        # exact quorum fit opens
# outer["max_round_bytes"] = 3 * frame - 1  # one byte short -> ResourceLimitError
```

Pass `outer` in `RoundSpec.outer_optimizer_config` and call `agg.open_round(spec)` (see [pu-diloco](pu-diloco.md) for genesis/store setup). At `3 * frame - 1`, `open_round()` raises `ResourceLimitError` with `agg._active is None`; no worker request is issued. At `3 * frame` with a 4-worker roster, the first 3 reveals are retained, the 4th is terminally rejected with `round_byte_budget_exceeded` before copy, and the round finalizes with the 3 retained reveals.

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

### Invariant mapping

| Invariant / test ID | What this module enforces |
| --- | --- |
| `INV-1` shared heterogeneous fabric | One planner handles dense/MoE/MLA/hybrid/wide-boundary layouts and both placement strategies without per-model hacks |
| `INV-2` offline/content-addressed | Reads only local JSON/headers, never a hub/DNS; fixture corpus is test-only |
| `INV-3` anonymity boundary | Aggregate hardware classes only; zero peer IDs/IPs/speed rankings; local harness remains test-only |
| `INV-4` tiered confidentiality | Planner result is placement only; never sets `admitted` or grants Tier 1; CPU profile is Tier 0 local boundary |
| `INV-5` verify/failover | CPU preflight matches real `reserve` boundaries so session setup fails before claiming capacity; no live route claim |
| `INV-6` Byzantine training | Fixed-wire quorum preflight runs before activation; partial retention rejects over-budget frames pre-copy; existing filter/replay/gate/lineage untouched |
| `INV-7` donor safety | Closed CPU kernel whitelist, no arbitrary tensor layouts, 4 GiB worker/256 MiB state+logits/64 MiB payload/2^25 score caps, header/descriptor budgets |
| `S2` malformed/oversize input | 100 MB JSON cap, rank ≤16, name ≤4096 UTF8, 24 MiB descriptor budget, duplicate keys/non-finite reject, `O_NOFOLLOW`/regular-file/local-name checks, contiguous safetensors spans, bidirectional header/index equality, contradictory `text_config`/aliases/pools reject, unknown decoder gets no defaults |
| `S4` fake speed / duplicate classes | Fleet is labels + counts; no per-peer speed field; aggregation/validation rejects unknown keys/rates |
| `S5` killed worker/rewind | CPU preflight accounts two-chain history, anchors, two cut payloads, `FreeSession` parity in integration tests; actual failover remains transport/supervisor work |
| `S8` Tier 1 fail-closed | No confidentiality admission here; `admitted:false` and only live supervisor reservation proves local capacity |
| `S9` poisoned/duplicate/replay | Frame digest/commitment/audit existing checks retained; new minimum-budget refusal prevents under-cap round opening; per-reveal cap rejects before snapshot |
| `S10` memory bomb/unsupported op | Header/descriptor/JSON bounds before allocation; CPU closed-op inventory/role dtype check; native F16 stage fails closed as `insufficient_evidence`; exact caps checked with +1 rejection |

### Concrete attacks/failures covered by permanent tests

- **Impossible local plan:** dense Qwen3 with 786,432 stored B + 4,096×1,024 KV = 4,980,736 B rejects a 3,000,000 B slot and 4,980,735 B both strategies.
- **Ruler divergence:** Rust `split_model` physically emits headers from expected axes; Python reads only `weight_map`/headers and derives same bytes; nested dtype aliases/e5m2/mxfp8/whitespace traps agree; state schedule overrides cannot silently shrink V1 reservation.
- **Tied-copy overcharge/undercharge:** co-located full span refunds once; distinct remote ends pay twice; local boundary keeps client embed/head and charges norm last; explicit `lm_head` control stays separate.
- **CPU role/cap edges:** exact host total fits with `headroom=0`; −1 fails; exact 256 MiB logits / 4 GiB worker / 256 MiB state cap pass, +1 fails; unsupported/F16-stage configs return `insufficient_evidence`; F16 client succeeds.
- **Search vs proof:** injected `_TRANSITION_LIMIT=0`/`_CAPACITY_WIDTH=1` produces `SearchExhausted` (exit 1) while a wider search finds a witness; one-slot capacity shortfall produces `Infeasible`; malformed CLI exits 2.
- **Wire budget before work:** FP16/INT8 exact `min_quorum*frame` opens; −1 on pinned/local/hard-wire/min combos refuses with `_active is None`; runner under-budget never calls `compute_round_update`; exact partial budget completes round with 3 accepted + 1 `round_byte_budget_exceeded`.

### Assumptions, limits, and what is not measured

- Budgets are **tensor/payload accounting models**, not measured process RSS peaks. Leave headroom for allocator fragmentation, Python objects, runtime libraries, temporary FP32 conversion/kernels, extra IPC copies, and larger prefill chunks (prefill must independently pass client frame/attention/logits guards).
- `offline_estimate` assumes each slot is a distinct host and never inspects client RAM. `cpu_preflight` is one fixed cut on one host, no timing search, and relies on local header evidence, not payload inspection.
- Only supervisor runtime verifies digest-bound config, published cut, shard inventory, and worker startup. Only successful `SplitModel.reserve` is a live reservation.
- No GPU memory, non-Linux target, real Tor/volunteer availability, frontier model execution, or process-peak RSS is measured. The F16-stage startup cause remains outside planner scope; the planner conservatively reports `insufficient_evidence`.
- Bounded capacity search can prune an existing order (`search_exhausted`); it never returns a plan that violates exact bytes/inventory/cuts.
- 24 MiB descriptor budget is Rust descriptor units, not a bound on Python RSS or temporary JSON decode; 100 MB file cap is per file.

---

## 6. File & Test Map

### Source / contract / docs files touched by Issue #28

| Path | Owns |
| --- | --- |
| [contracts/fixtures/planner-v1.json](../../contracts/fixtures/planner-v1.json) | Version-1 shared decoder/nested-dtype/state/placement corpus consumed by real Rust + Python tests |
| [python/pu_planner/_decoder.py](../../python/pu_planner/_decoder.py) | `resolve_decoder`, aliases/defaults/null/identity, `physical_dtype` parity, `reconcile_projections` |
| [python/pu_planner/_inputs.py](../../python/pu_planner/_inputs.py) | Bounded JSON/header ingestion, descriptor budget, sidecars, `PlanningError` hierarchy |
| [python/pu_planner/model.py](../../python/pu_planner/model.py) | `Model`, `_State`, `layer_states`, tied/boundary bytes, merged `cpu_layout` |
| [python/pu_planner/_cpu.py](../../python/pu_planner/_cpu.py) | Closed opset-1 `CpuLayout` + fixed-cut host budget `cpu_plan` |
| [python/pu_planner/planner.py](../../python/pu_planner/planner.py) | Host-aware offline placement, alias refund, strategies, bounded repair/capacity DP, evidence/profile JSON |
| [python/pu_planner/__init__.py](../../python/pu_planner/__init__.py), [__main__.py](../../python/pu_planner/__main__.py) | Export `PlanningError` family; CLI `--profile/--split/--remote-boundary`, exit codes |
| [python/pu_planner/USAGE.md](../../python/pu_planner/USAGE.md) | Operator-facing input/layout/evidence/limits reference |
| [python/pu_diloco/aggregator.py](../../python/pu_diloco/aggregator.py) | Quorum fixed-frame admission before `_active`; pre-copy per-reveal budget rejection metadata |

### Test files

| Path | Proves |
| --- | --- |
| [tests/test_planner_contract.py](../../tests/test_planner_contract.py) | Stdlib corpus parity: decoder cases, nested dtypes, V1 state vs overrides, tied placement/untied controls, rank/descriptor budget, K/V reconciliation, CPU evidence, CLI reasons, both strategies |
| [tests/test_redteam_issue_28.py](../../tests/test_redteam_issue_28.py) | Permanent Issue #28 root regressions: Qwen3 3M reject, runtime-from-header, full tied matrix ±1, CPU caps/reasons/CLI exits, nested unknown dtype |
| [tests/test_redteam_issue_28_cpu_evidence.py](../../tests/test_redteam_issue_28_cpu_evidence.py) | CPU evidence edges: unconsumed extra tensor, F16 stage vs F16 client, router declared without inventory, CLI exact/−1/malformed split/remote |
| [tests/test_redteam_issue_28_moe.py](../../tests/test_redteam_issue_28_moe.py) | Complete gate + all expert projections match fixture stored/KV/router bytes on both strategies; header expert width drives bytes |
| [crates/pu-shards/tests/planner_contract.rs](../../crates/pu-shards/tests/planner_contract.rs) | Rust reads same corpus; physical `split_dense` BF16 projections, nested dtype split, V1 `stage_state_bytes` |
| [crates/pu-shards/tests/planner_contract_redteam_issue_28.rs](../../crates/pu-shards/tests/planner_contract_redteam_issue_28.rs) | Physically splits every positive fixture case; checks 4,980,736 vs 3M and tied/untied boundary shards (`embed`, `norm`, `lm_head`) |
| [crates/pu-shards/tests/planner_contract_redteam_issue_28_moe.rs](../../crates/pu-shards/tests/planner_contract_redteam_issue_28_moe.rs) | Physically splits complete MoE inventories (gate + every expert), matches Python stored bytes/KV/router; missing experts reject, header width changes bytes only |
| [python/pu_planner/tests/__init__.py](../../python/pu_planner/tests/__init__.py) | Package marker for pytest collection of planner integration tests |
| [python/pu_planner/tests/test_cpu_reservation.py](../../python/pu_planner/tests/test_cpu_reservation.py) | Real `pu-shards split` + `SplitModel`: supervisor cap row FP32/FP64, router inventory variants, six native storage-role combinations, mixed MX/FP8, `reserve`/forward/`FreeSession` parity |
| [python/pu_planner/tests/test_redteam_issue_28.py](../../python/pu_planner/tests/test_redteam_issue_28.py) | Tied/untied Qwen2 1+2 split, offline vs CPU host accounting, exact total / −1 / invalid split, real reserve+forward+free |
| [python/pu_diloco/tests/test_redteam_issue_28.py](../../python/pu_diloco/tests/test_redteam_issue_28.py) | FP16/INT8 min-quorum exact/−1 across all caps, partial reveal pre-copy reject, runner stops before worker work, invalid caps reject |
| [python/pu_diloco/tests/test_redteam_issue_28_caps.py](../../python/pu_diloco/tests/test_redteam_issue_28_caps.py) | Each cap alone (local/pinned/hard-wire) exact fits and −1 refuses with `_active is None`; terminal pre-copy partial rejection; malformed outer caps reject |
| [python/pu_diloco/tests/test_diloco.py](../../python/pu_diloco/tests/test_diloco.py) | Existing suite updated for explicit quorum budgets + new fixed-wire admission/retention regressions (old negative controls retained) |
| [docs/agent-docs/planner-contracts.md](planner-contracts.md) | This document |

### Exact test commands

```sh
# Rust contract + red-team fixture parity (physical safetensors splits)
cargo test -p pu-shards --test planner_contract \
  --test planner_contract_redteam_issue_28 \
  --test planner_contract_redteam_issue_28_moe

# Python planner + DiLoCo suites (includes Linux sandbox integration tests)
pytest -q python/pu_planner/tests python/pu_diloco/tests

# Root stdlib contract/red-team tests (test_planner_contract, test_redteam_issue_28*)
# plus offline Markdown link/mission check
python3 check.py

# Diff whitespace hygiene
git diff --check
```

On non-Linux / non-x86_64/aarch64/riscv64 hosts, the real `SplitModel` integration modules skip via platform guard; pure stdlib contract and planner/DiLoCo tests still run.

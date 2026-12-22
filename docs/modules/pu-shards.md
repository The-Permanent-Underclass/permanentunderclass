# pu-shards: split, verify and rebuild model weights

[Run the example](#4-quick-start-and-real-usage) · [Choose a verification scope](#what-verify-actually-reads) · [Diagnose a failure](#exit-status-and-errors) · [Run the tests](#6-file-and-test-map)

## 1. Plain-English overview

Imagine sending a reference book to several readers. One needs chapters 1–2, another needs chapters 3–4, and neither needs the glossary. Each reader needs two checks: **did every page arrive unchanged, and did I get the right chapters?** A box of perfectly intact pages can still be missing a chapter.

`pu-shards` does both checks for model weights. A **tensor** is a named array of numbers. A **layer** is one step of the model that uses some of those arrays. The Rust library and command-line tool group consecutive layers into files called **shards**. A packing list called `manifest.json` describes every tensor and records a fingerprint for each file. Smaller fingerprints identify individual blocks of bytes, or **chunks**, inside it.

A donor can check just the layers it will run, even when the whole model would not fit on its machine. Choose the operation by what you have:

- **A local model:** `split` creates the files and their packing list.
- **A set of shards:** `verify` checks every listed file. Add `--stage-range` to check only the files for one stretch of layers, called a **stage**.
- **A complete store:** `reassemble` checks it and writes one `safetensors` file.

**Byte-for-byte means each tensor keeps its name, element type, dimensions and raw data.** The original file boundaries, JSON formatting, offsets and tensor order need not survive.

**Trust the packing list separately.** Verification proves agreement with the supplied manifest. This crate neither signs it nor verifies a publisher's signature. Someone who can replace both the weights and the entire manifest can describe a different, internally consistent model. Authenticate and protect the intended manifest before using it to accept peer data.

## 2. Where it fits in the system

This is the local weight-file component of the Rust control plane, not the network transport or the machine-learning worker. The two right-hand consumers below belong to the surrounding node.

```text
Local Hugging Face directory                 Peer files via Tor
config.json + weights [+ source index]       (node transport, outside crate)
              |                                          |
              v                                          |
        pu-shards split                                  |
              |                                          |
              v                                          v
   Local store: manifest.json + shards/*.safetensors + shards/*.chunks.idx
              |
              +--> load manifest ----------> planner: sizes and possible cuts
              |
              +--> verify all / stage -----> supervisor: check result before
              |                              read-only handoff to isolated worker
              |
              +--> reassemble (verifies all again)
                              |
                              v
                     one .safetensors file
```

The crate opens local files. It does not download missing shards, open sockets, mount files, run a model, or execute checkpoint code. Issue #17 implements the `safetensors` weight path in [M0](../../ROADMAP.md), not GGUF or dataset splitting. See the [node architecture](../../ARCHITECTURE.md), [shard and transport contracts](../PROTOCOL.md) and [training design](../TRAINING.md) for the wider system.

## 3. How it works

### Input and placement

`split_model(&SplitOptions)` reads `config.json` and selects **one** source layout:

- If `model.safetensors.index.json` exists, its nonempty `weight_map` must map each tensor name to a safe relative `.safetensors` path. All referenced headers must agree exactly with the map. No missing, extra, misplaced or duplicate tensors. An invalid index is an error, not a reason to try another file.
- Otherwise the source is `model.safetensors`. The splitter does not scan the directory for other weights.

`HfModelConfig` requires positive `num_hidden_layers` (alias `n_layer`), `hidden_size` (`n_embd`) and `vocab_size`. It also reads decoder settings from `text_config`. Conflicting dimensions or incompatible dtypes fail. The outer checkpoint can have a different identity from its decoder. The architecture name uses `architectures[0]` if nonblank, then `model_type`, then `unknown`. Recognized `torch_dtype` or `dtype` values set the primary type; otherwise the splitter uses the first tensor in name order. Each tensor keeps its own type.

`parse_layer_ranges` splits a comma-separated list. `LayerRange` is **half-open**: `0-2` includes layers 0 and 1, not 2. Endpoints are decimal `u32` values without signs or leading zeros except `0`. `validate_layer_ranges` requires nonempty, ascending ranges covering exactly `[0, num_layers)` once. For four layers, `0-2,2-4` works; `0-1,2-4` skips layer 1 and `0-3,2-4` repeats layer 2.

`classify_tensor` returns a `TensorPlacement`: either a `SharedBoundaryKind` or a layer index and `LayerTensorRole`. It preserves the full source name. Recognized decoder prefixes include `model.`, `model.language_model.`, `language_model.model.` and `language_model.`. It does not search arbitrary encoders for a substring like `.layers.`.

| Example names | Destination and meaning |
| --- | --- |
| `model.embed_tokens.weight`, `transformer.wte.weight`, `transformer.wpe.weight`, `gpt_neox.embed_in.weight` | `embed` (`Embed`): input lookup tables. |
| `model.norm.weight`, `model.mhc.*`, `model.attn_res.*`, `transformer.ln_f.*`, `gpt_neox.final_layer_norm.*` | `norm` (`Norm`): final normalization and related boundary tensors. |
| `lm_head.weight`, `embed_out.weight` | `lm_head` (`LmHead`): output projection. |
| `model.engram_tables.*`, `engram.*` | `engram`: separate shared lookup tables, encoded as kind `Embed`, summarized under `engram`. |
| `model.layers.2.*`, `layers.2.*`, `transformer.h.2.*`, `gpt_neox.layers.2.*` | The `LayerRange` containing layer 2. Missing suffixes, malformed indices, out-of-range layers, empty name components and control characters fail. |

Within a layer, attention includes `self_attn`, `attn`, `attention`, MLA, CSA/CSA2 and recurrent modules such as KDA, `linear_attn`, `ssm` and `mamba`. Engram tables have their own role. Mixture-of-experts (MoE) layers have a router that selects expert weights per token. `mlp.gate.weight` is a router; `mlp.gate_proj.weight` is **dense**. `experts.7.*` identifies routed expert 7, `experts.gate_up_proj.*` a fused stack, and `shared_expert.*` or `shared_experts.*` a shared expert. Remaining recognized layer suffixes count as dense. An unknown top-level placement fails rather than disappearing.

The splitter emits nonempty shared groups in the order above, then one shard per requested range. Each layer needs at least one tensor. A zero-byte tensor counts as present; a model with no tensors fails. Every source tensor goes to exactly one shard. For the [worked example](#4-quick-start-and-real-usage):

```text
store/
  manifest.json
  shards/
    embed.safetensors             embed.chunks.idx
    norm.safetensors              norm.chunks.idx
    lm_head.safetensors           lm_head.chunks.idx
    layers_0000_0002.safetensors  layers_0000_0002.chunks.idx
    layers_0002_0004.safetensors  layers_0002_0004.chunks.idx
```

The range ID uses decimal endpoints padded to at least four digits. File names describe placement; the content fingerprint is `chunk_root`, not the file name. A tied embedding declaration does not synthesize a missing `lm_head` file.

### Inside a safetensors file

| Byte range (end excluded) | Contents |
| --- | --- |
| `0..8` | Unsigned little-endian `u64` header length `H`, excluding these 8 bytes. |
| `8..8+H` | UTF-8 JSON object. Each tensor has `dtype`, `shape` and `data_offsets`. Optional `__metadata__` maps strings to strings. |
| `8+H..EOF` | Raw data. Offsets `[start,end)` are relative to **the data section**, not the file. |

`parse_safetensors_header` returns `SafetensorsHeader` with `header_len`, `data_start`, `file_len`, `metadata` and a name-to-`TensorDescriptor` map. The parser checks unsigned dimensions and offsets, checked multiplication, exact lengths and tight coverage: no overlap, gaps or trailing data. A scalar `[]` has one element; `[0,4]` has none. The splitter and reassembler write a deterministic header and payload order by tensor name. Source metadata is merged into `source_metadata`, not copied into every shard. Equal values for a key across source files coalesce; conflicting values fail. Reassembly restores the merged map.

`TensorDtype` uses these canonical strings and binary IDs. `checked_byte_len(shape)` computes `product(shape) × bit_size / 8` without rounding. Use it instead of `byte_size()` for packed types: the latter returns zero for 4- and 6-bit elements.

| Bits per element | Type (V1 ID) |
| ---: | --- |
| 4 | `F4` (17) |
| 6 | `F6_E2M3` (18), `F6_E3M2` (19) |
| 8 | `F8_E4M3` (4), `F8_E5M2` (5), `F8_E8M0` (6), `I8` (8), `U8` (9), `BOOL` (16) |
| 16 | `BF16` (2), `F16` (3), `I16` (10), `U16` (11) |
| 32 | `F32` (1), `I32` (12), `U32` (13) |
| 64 | `F64` (7), `I64` (14), `U64` (15) |

For example, an `F32` matrix of shape `[8,8]` occupies 256 bytes. If its offsets are `[0,256]`, its first byte is at `8+H`. Three `F4` elements need 12 bits, so that shape is rejected rather than padded to 2 bytes.

### The packing list: `manifest.json` version 1

`ModelManifest::validate()` checks the inventory as a whole before file verification. `load_manifest_file` parses and validates this JSON; it does **not** read the shard contents.

| Group | What to read |
| --- | --- |
| Identity | `manifest_version`, `model_id`, `architecture`, `arch_id`, `dtype`, `num_layers`, `hidden_size`, `vocab_size`, `tied_embeddings`. `config_digest` is BLAKE3 of the original `config.json` bytes, including whitespace, as 64 hex characters. Verify checks its encoding, not an external config file. |
| Placement | `legal_cut_indices` lists architectural boundaries. Split emits `0..=num_layers`. Published primary ranges must tile the model and use listed endpoints. `shared_tensors` (`SharedTensorsSummary`) repeats sorted descriptors for `embed`, `norm`, `lm_head` and optional `engram`. |
| Files | `chunk_size` applies to all `shards`. Each `ShardEntry` has `shard_id`, `kind`, `layer_range` (`{start,end}` or `null` for shared files), `relative_path`, `chunks_index_path`, `total_bytes`, `n_chunks`, `chunk_root` and `expected_tensors`. IDs and paths must be unique, including across data and index paths. |
| Contents | Each `ExpectedTensor` has `name`, `dtype`, `shape` and `byte_len`. Lists are nonempty and strictly sorted by unique name. Each name belongs to one shard, with the correct kind and range. The summaries must match. |
| Weights | `per_layer_bytes` counts raw tensor bytes, not file headers. Each `per_layer_stats` entry (`LayerByteBreakdown`) records `layer_index`, `total_bytes`, `attention_bytes`, `dense_bytes`, `moe_routed_bytes`, `moe_shared_bytes`, `moe_router_bytes`, `engram_bytes`, `is_moe`, `num_routed_experts_present` and optional `active_vram_bytes`. |
| Storage | `storage_total_bytes` includes shared tensors. `active_vram_weight_bytes` is the same full-weight baseline. Per-layer active bytes equal the layer total. Older V1 manifests may omit these optional totals, but cannot claim an unverified offload discount. `engram_tensor(name)` looks up a validated shared or layer-local table descriptor. |
| Execution metadata | `num_kv_heads`, `head_dim`, `has_mla`, `kv_lora_rank`, `qk_rope_head_dim`, `kv_bytes_per_token_per_layer`, MoE settings below, `state_width_multiplier` (default 1), optional `attn_res_blocks`, `layer_types`, `csa_window_size` and `recurrent_state_bytes_per_layer` (default 0). |

**Three different byte totals.** In the example, two 256-byte matrices per layer give `per_layer_bytes = [512,512,512,512]`. The embedding, norm and head add `512 + 32 + 512` bytes, for **3,104 weight bytes**. The five complete shard files total **4,126 bytes** including their headers. The combined file has just one header and totals **4,116 bytes**. Neither file total includes the chunk indexes or manifest.

#### Expert and cache accounting

The splitter combines the config with the source tensor descriptions. Validation recomputes the inventory from the manifest descriptors, including supplemental shards, rather than trusting a total or averaging across layers.

- **MoE:** `is_moe` reflects a declared pool or observed MoE roles. `num_routed_experts` accepts `num_experts`, `n_routed_experts` or `num_local_experts` in the config; pool declarations must agree. `num_experts_per_tok` accepts `moe_top_k` or `router_top_k`, **not** sampling `top_k`. When configured it must be 1–32 and fit a declared positive pool. Absent pool and selection counts are recorded as 0. `first_k_dense_replace` forbids MoE tensors in that initial dense prefix.
- **Can this layer supply the requested experts?** Indexed IDs must fit the declared pool. Only distinct IDs with nonempty weight projections count in `num_routed_experts_present`. Scales, biases, shared gates and weights on other layers cannot fill a shortfall. Where visible, router rows limit selectable IDs and recognized unpacked fused stacks must agree on their expert axis. Packed or flattened weights do not establish a reliable stack width. Fused stacks are not added to the indexed count.
- **Key/value (KV) cache:** This is the per-token memory a layer uses to remember earlier tokens. Ordinary multi-head or grouped-query attention uses `2 × num_kv_heads × head_dim × dtype_bits / 8`. The example needs `2 × 2 × 4 × 32 / 8 = 64` bytes per token per layer. Multi-head latent attention (MLA) uses `(kv_lora_rank + qk_rope_head_dim) × dtype_bits / 8`. The indexed MoE test uses BF16 and gets `(64 + 16) × 2 = 160` bytes. Both use the primary dtype, must be byte-aligned, positive and fit `u32`.
- **Cross-checks:** The splitter reads `num_attention_heads` (`n_head`), `num_key_value_heads` and `head_dim`. Decoder-specific defaults and exact projection dimensions help resolve omitted settings. Separate K/V matrices must agree on output width and hidden input size; standard GPT-NeoX fused QKV has shape `[3 × hidden_size, hidden_size]`. An MLA projection can resolve the missing rotary width from its rows minus the latent rank. V1 cannot mix separate K/V and MLA layouts. Native `F8_E4M3` and `F8_E5M2` projections retain axes; packed blocks and scale tensors are not treated as equivalent evidence.
- **Stage state:** `stage_state_bytes(range, tokens)` uses `range.len() × (tokens × kv_bytes_per_token_per_layer + recurrent_state_bytes_per_layer)`. The hybrid test gets `4 × (10 × 16 + 192) = 1,408` bytes. This is not a placement decision. A schedule or window alone never reduces the estimate. Unknown schedule labels can survive splitting, but sizing a range containing one fails. Recurrent or hybrid labels require a nonzero fixed state size. A valid sizing range need not align with published files.

### Chunks, indexes and proofs

The splitter hashes **the entire shard**, starting at byte 0, including the length prefix and header. The default chunk size is **1,048,576 bytes** (1 MiB). Allowed sizes are `1..=67,108,864` bytes (64 MiB). `n_chunks = ceil(total_bytes / chunk_size)` must fit a nonzero `u32`. Only the last chunk may be short. A `.chunks.idx` file contains exactly `32 × n_chunks` bytes: the raw 32-byte leaf digests in order, without a prefix or hex encoding.

A Merkle tree combines these fingerprints into one 32-byte root. Here `||` joins bytes, strings are literal ASCII without a terminator, and `i` starts at zero:

```text
leaf(i) = BLAKE3("pu-shard-chunk-v1" || u32_le(i) || chunk_bytes)
node(L,R) = BLAKE3("pu-shard-node-v1" || L || R)
```

Pair neighbors left to right. Promote an unpaired rightmost node **unchanged**, never duplicate it. One leaf is its own root; zero leaves fail. For `layers_0000_0002` in the example, 1,410 bytes at 512 bytes per chunk produce `512 + 512 + 386` bytes and a **96-byte index**. The root is `node(node(leaf(0), leaf(1)), leaf(2))`. The manifest stores it as 64 hex characters.

`StreamingShardWriter` writes data and index together. `StreamingShardOutput` returns both writers, the size, count and root. `StreamingMerkleRoot` keeps 33 slots for unfinished subtrees, not the whole index. For small in-memory jobs, `StreamingChunkHasher` and `merkle::TeeChunkWriter` retain leaves; `encode_chunks_index` and `decode_chunks_index` convert between leaves and bytes.

`proof_for_chunk(&leaves, i)` produces `ChunkMerkleProof { chunk_index, total_chunks, siblings }` with siblings bottom-up, skipping promotions. For chunk 2 above, the only sibling is `node(leaf(0), leaf(1))`. `verify_chunk_proof` checks the supplied path against a root. **For a fetch, use `entry.verify_chunk(manifest.chunk_size, requested, bytes, &proof)` on an authenticated entry.** The same path for chunk 0 can fit widths 3 and 4. The entry also checks the requested index, pinned width and exact byte count, including the tail.

### What `verify` actually reads

Every scope validates the **whole manifest** first, including path syntax, ranges, accounting and whether declared sizes can contain the payloads and bounded headers. Only selected files are then opened and checked on disk.

| Call | Files checked in the example |
| --- | --- |
| `verify_manifest_dir(dir)` or `verify_manifest_file(path)` | All five shard/index pairs. The directory form appends `manifest.json`. |
| `verify_stage_range(path, LayerRange::new(0, 2)?)` | One primary pair, layers 0 and 1. |
| Stage `0-4` | Both primary pairs. **No shared boundary files**, even for the whole layer span. |
| Stage `1-3` | Fails with `StageRangeNotFound`. Those are legal architectural cuts, but neither endpoint coincides with the required published files. |
| `verify_shard_entry(root, &manifest, &entry)` | One pair. Requires exact entry equality by ID with the validated manifest and returns its `SafetensorsHeader`. Useful for a shared file. |

A stage must be a contiguous union of complete published `LayerRange` shards. The verifier also checks **every overlapping** `Attn`, `DenseMlp`, `RoutedExpert` and `SharedExpert` file. These supplemental kinds are accepted by the verifier, not emitted separately by `split`. It checks whole selected files but counts only in-range payloads when reconciling the stage against `per_layer_bytes`.

For each selected pair, the verifier:

1. Checks exact data and index file lengths. Streams the index through an 8 KiB buffer and compares its Merkle root with the manifest.
2. Streams the shard through a 64 KiB buffer, compares each leaf to the index, recomputes the root and checks EOF. It fingerprints the prefix and header during this pass. A damaged length prefix cannot trigger a header-sized allocation.
3. Rereads the prefix and streams the header from the same open file. It checks the header fingerprint, exact expected names, types, shapes, lengths and offset coverage. Rehashing a shard with a missing tensor cannot satisfy the unchanged inventory.

`VerificationReport` returns `model_id`, `verified_shards`, `verified_chunks`, `verified_tensors` and `total_bytes` for whole selected files. It is a report, **not** an open handle or a guarantee about a future path lookup. The supervisor must protect verified storage through handoff.

### Reassembly and publication

`reassemble_model(manifest_path, output_path)` refuses an existing destination and verifies **all** shards itself. An additional full pass checks the roots again while hashing each tensor. The reassembler retains open source files and offsets, drops shard-local metadata, sorts by name and copies payloads in 256 KiB buffers. Each copied tensor must match its verified digest. A path replacement cannot redirect an open file; a changed payload fails the copy check. Before publication it rechecks the staged file's length, full BLAKE3 digest and tensor descriptors. `ReassembleReport` returns `model_id`, `output_path`, `tensor_count`, `total_bytes` and `blake3_hex` for the complete new file, not a Merkle root.

On Unix, publication follows **plan → stage → freeze → verify → publish → commit**. The splitter checks assignments, sizes, chunk counts, descriptor budgets and the combined header before creating the store. It writes exclusive `.part` files in a private `0700` directory, calls `sync_all()`, switches from `0600` to `0400` and records file identity, size and timestamps. It rechecks them around verification and publication.

Publication uses `linkat` without replacement, preferring the verified open descriptor via `/proc/self/fd` on Linux, with a checked directory-relative hard link where needed. Store files use `0444 & !umask`; rebuilt files use `0644 & !umask`. Shards and indexes go first, **`manifest.json` last**. Individual links are atomic, not the entire directory. On ordinary errors, cleanup removes staged files and rolls back its own uncommitted links, not another writer's replacement. Directory sync is best-effort. Do not treat a directory without a verified manifest as a finished store. Non-Unix publication fails with `UnsupportedPlatform` rather than skipping the safety checks.

### Fixed-width V1 records for Rust integrations

`ModelManifest::to_binary_v1()` validates the model and returns `(ModelManifestV1, Vec<ShardManifestV1>)`. `pack()` and `unpack()` validate exact sizes and field constraints. These are **library codecs**, not additional files written by the CLI or replacements for the full JSON inventory. All integers below are little-endian; ranges exclude the end. Fields within a row are consecutive, in order.

| `ModelManifestV1` bytes | Encoding and fields |
| --- | --- |
| `0..4` | ASCII `PUM1` |
| `4..12` | Four `u16`: version `1`, `arch_id`, `dtype_id`, flags (bits 0 MoE, 1 MLA, 2 tied embeddings; others zero) |
| `12..32` | Five `u32`: `num_layers`, `hidden_size`, `vocab_size`, `num_kv_heads`, `head_dim` |
| `32..56` | Six `u32`: `num_routed_experts`, `num_experts_per_tok`, `first_k_dense_replace`, `chunk_size`, `shard_count`, `kv_bytes_per_token_per_layer` |
| `56..64` | `u64 total_model_bytes`: sum of shard file lengths |
| `64..160` | Three 32-byte values: `model_id_hash`, `config_digest`, `shards_root` |
| `160..176` | 16 reserved zero bytes |

`HfModelConfig::architecture_id()` maps unknown to 0, Llama 1, Qwen 2, generic DeepSeek 3, DeepSeek V3 4, Mistral 5, GPT-NeoX 6, Mixtral 7, DeepSeek V4 8, Kimi 9 and GLM 10. This label does not imply an execution backend.

| `ShardManifestV1` bytes | Encoding and fields |
| --- | --- |
| `0..4` | ASCII `PUS1` |
| `4..16` | Six `u16`: version `1`, `kind`, `layer_start`, `layer_end`, `expert_id`, flags (zero) |
| `16..24` | Two `u32`: `chunk_size`, `n_chunks` |
| `24..32` | `u64 total_bytes` |
| `32..160` | Four 32-byte values: `model_id_hash`, `shard_id_hash`, `chunk_root`, `tensor_list_digest` |

`ShardKind` codes are `LayerRange=0`, `Embed=1`, `Norm=2`, `LmHead=3`, `RoutedExpert=4`, `SharedExpert=5`, `Attn=6`, `DenseMlp=7`. `0xFFFF` means not applicable for both bounds on shared shards and for absent expert IDs. Only `RoutedExpert` may specify an expert ID; JSON conversion sets it to the sentinel for every shard.

ID hashes are BLAKE3 of the UTF-8 ID bytes. `shards_root` uses the same tree rule over raw shard roots in manifest order. `ShardEntry::tensor_list_digest()` hashes the following concatenation, using the sorted list and little-endian integers:

```text
"pu-shard-tensors-v1" || u32(count) || for each tensor:
    u32(name_byte_count) || UTF-8 name || u16(dtype_id) || u32(rank)
    || u64(each dimension in order) || u64(byte_len)
```

## 4. Quick start and real usage

Run from the repository root on Linux with Rust/Cargo and a filesystem supporting hard links. For an immediate round trip with no Python or model download, run the existing CLI test. It also checks a bad split and a flipped bit.

```sh
cargo test -p pu-shards --test roundtrip_and_cli cli_split_verify_reassemble_end_to_end -- --exact
```

### Try a four-layer store

Run the blocks in the same shell. The first creates a small, real `safetensors` checkpoint with the shapes used by the red-team Llama fixture. It tests storage, not inference. Only the fixture and the independent comparison need Python 3 with `numpy` and `safetensors`.

**Using your own model?** Run the first four shell lines, then set `hf` to your local model directory instead of running the Python generator. Adjust `--ranges` to cover all layers and omit `--chunk-size 512` for the 1 MiB default. Use regular files, not a cache of symlinks. Keep the source unchanged during the split.

```sh
cargo build -p pu-shards
pu=./target/debug/pu-shards
work=$(mktemp -d)
hf="$work/hf"
python3 - "$hf" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file

hf = Path(sys.argv[1])
hf.mkdir()
config = dict(model_type="llama", architectures=["LlamaForCausalLM"],
              num_hidden_layers=4, hidden_size=8, vocab_size=16,
              num_attention_heads=2, num_key_value_heads=2, head_dim=4,
              torch_dtype="float32")
(hf / "config.json").write_text(json.dumps(config))
weights = {"model.embed_tokens.weight": np.zeros((16, 8), dtype=np.float32),
           "model.norm.weight": np.ones(8, dtype=np.float32),
           "lm_head.weight": np.ones((16, 8), dtype=np.float32)}
for i in range(4):
    for j, part in enumerate(("self_attn.q_proj", "mlp.gate_proj")):
        weights[f"model.layers.{i}.{part}.weight"] = np.full((8, 8), 2*i+j, dtype=np.float32)
save_file(weights, str(hf / "model.safetensors"))
PY
```

Use fresh destinations. `split --output` takes a **directory**; `reassemble --output` takes a **file**. `--model-id` is optional; a missing or blank ID falls back to the input directory name, then `unnamed-model`. `--stage-range` takes one range, not a comma-separated list.

```sh
"$pu" split --input "$hf" --output "$work/store" \
  --ranges 0-2,2-4 --chunk-size 512 --model-id four-layer-demo
m="$work/store/manifest.json"
"$pu" verify --manifest "$m"
"$pu" verify --manifest "$m" --stage-range 0-2
"$pu" verify --manifest "$m" --stage-range 0-4
"$pu" reassemble --manifest "$m" --output "$work/rebuilt.safetensors"
```

Expected stdout for this fixture:

```text
split ok: layers=4 shards=5 chunk_size=512 total_bytes=4126
verify ok: shards=5 chunks=11 tensors=11 total_bytes=4126
verify ok: shards=1 chunks=3 tensors=4 total_bytes=1410
verify ok: shards=2 chunks=6 tensors=8 total_bytes=2820
reassemble ok: tensors=11 total_bytes=4116 blake3=4f9ac8400891d3866bddfbc469666c6dc727a72b98302dfed4a50367c45fe9c4
```

Compare tensors rather than running `cmp` on the containers:

```sh
python3 - "$work" <<'PY'
from pathlib import Path
from safetensors.numpy import load_file
import sys
root = Path(sys.argv[1])
a = load_file(str(root / 'hf/model.safetensors'))
b = load_file(str(root / 'rebuilt.safetensors'))
assert a.keys() == b.keys()
for name, x in a.items():
    y = b[name]
    assert (x.dtype, x.shape, x.tobytes()) == (y.dtype, y.shape, y.tobytes()), name
print(f'{len(a)} tensors match')
PY
```

### Call the Rust library

The Cargo package is `pu-shards`; the Rust import is `pu_shards`. This function takes the example input and **fresh** output paths. It returns the crate's `Result<T>` instead of parsing CLI messages.

```rust
use std::path::Path;
use pu_shards::{parse_layer_ranges, reassemble_model, split_model, verify_manifest_dir,
                verify_stage_range, LayerRange, Result, SplitOptions};

fn round_trip(hf: &Path, store: &Path, rebuilt: &Path) -> Result<()> {
    let mut options = SplitOptions::new(hf, store, parse_layer_ranges("0-2,2-4")?);
    options.chunk_size = 512;
    options.model_id = Some("four-layer-demo".into());
    let model = split_model(&options)?;
    let path = store.join("manifest.json");
    let all = verify_manifest_dir(store)?;
    let range = LayerRange::new(0, 2)?;
    let stage = verify_stage_range(&path, range)?;
    assert_eq!((all.verified_shards, stage.verified_shards), (5, 1));
    assert_eq!(model.stage_state_bytes(range, 10)?, 1280);
    let (header, entries) = model.to_binary_v1()?;
    assert_eq!((header.pack()?.len(), entries[0].pack()?.len()), (176, 160));
    let report = reassemble_model(&path, rebuilt)?;
    assert_eq!(report.tensor_count, all.verified_tensors);
    Ok(())
}
```

### Exit status and errors

| Exit | Meaning | Example |
| ---: | --- | --- |
| `0` | Success, help or version | `"$pu" --help`, `"$pu" --version` or a successful operation |
| `1` | Arguments parsed, operation rejected | `"$pu" verify --manifest "$m" --stage-range 1-3` prints `pu-shards error: stage range not found`. A gapped range or `--chunk-size 0` also returns 1. |
| `2` | Argument parsing failed | `"$pu" verify` without `--manifest` prints `pu-shards error: invalid arguments; use --help`. |

Failures go to stderr, not a success line on stdout. There are no per-fault numeric codes. Match `ShardError` variants in Rust; do not log their raw `Display` or `Debug` text, which can contain untrusted names or paths. The CLI uses fixed categories and numeric context, for example `pu-shards error: chunk hash mismatch: chunk 0`.

| `ShardError` variants | What to check |
| --- | --- |
| `Io`, `AlreadyExists`, `UnsupportedPlatform` | Check local inputs, permissions, available file descriptors and a fresh destination. There is no overwrite flag. |
| `UnsafePath`, `DuplicateShardPath`, `SymlinkNotAllowed`, `NotARegularFile` | Inspect the source index, manifest and directory ancestors. Do not bypass safe opens. |
| `Json`, `InvalidConfig`, `InvalidLayerRanges`, `UnclassifiedTensor`, `LayerOutOfRange`, `DuplicateTensor`, `StageRangeNotFound` | Check decoder fields, exact names, source mappings and published cuts. Split again at the required cuts if necessary. |
| `HeaderTooLarge`, `FileTooLarge`, `MemoryLimitExceeded`, `ArithmeticOverflow`, `TensorRankTooLarge` | Check limits and the combined live metadata and descriptor sizes. A small data payload can still have an oversized header. |
| `InvalidSafetensorsHeader`, `UnknownDtype`, `InvalidTensorBounds`, `OverlappingTensorData`, `TensorByteLengthMismatch` | Regenerate invalid tensor framing at the source. |
| `ManifestValidation`, `BinaryCodec`, `InvalidChunkSize`, `InvalidMerkleProof` | Check the manifest version, record fields, accounting, proof request and chunk policy. |
| `FileSizeMismatch`, `ChunksIndexMismatch`, `ChunkHashMismatch`, `MerkleRootMismatch`, `TensorListMismatch`, `PayloadIntegrityMismatch` | Stop the handoff. Restore the correct files against the trusted manifest and verify again. Do not change the expected hashes to match damaged data. |

## 5. Security and failure defenses

The direct security gate is [S2](../../SECURITY.md): reject corrupt or unsafe shard data before a worker can use it. [INV-2 and INV-7](../../INVARIANTS.md) require peer-verifiable content and host safety. These checks also support `INV-1` by describing layer placement and `INV-4` by separating optional client boundaries. They do not provide anonymity or confidentiality themselves.

### Limits and failure boundaries

| Input | Enforced limit |
| --- | --- |
| `config.json` | 16,777,216 bytes; up to 64 architecture names totaling 16,384 bytes; `layer_types` strings total at most 2,097,152 bytes, one label per layer if present. |
| Source index, manifest, safetensors header | 100,000,000 bytes **each**, not a cap on weight payloads. Header length must also be nonzero and fit the file. |
| Config/index/manifest JSON | Depth 64; primitive tokens 1,024 bytes; ordinary manifest and recognized config strings 4,096 bytes. Ignored config/index strings are still scanned, capped at 262,144 / 65,536 bytes respectively. |
| Tensors and layout | Rank 16; name 4,096 bytes; 500,000 tensor descriptors per cumulative budget; 65,534 layers; 65,536 shards. Repeated boundary descriptors in the manifest summaries count against the budget too. |
| Expanded structures | 25,165,824 bytes (24 MiB) for the manifest budget and the split cumulative descriptor limit; 33,554,432 bytes (32 MiB) for `weight_map`. These are separate accounting limits, not a process RAM guarantee. |
| Metadata | 4,096 entries; key 4,096 bytes; value 4,194,304 bytes; expanded metadata budget 100,000,000 bytes. The combined header and serialized manifest must still fit. |
| Index/manifest relative paths | 4,096 bytes total, 255 bytes per component, 64 components. |

The streaming JSON guard checks UTF-8 across buffer boundaries and limits decoded strings before handing them to the JSON decoder. Header parsing rejects duplicate fields, invalid escapes and malformed integers. The splitter preflights memory growth and uses fallible reservations. Full and stage verification validate source metadata without retaining its values. A 64 MiB chunk therefore does not require a 64 MiB read buffer. Very small chunks still cost disk space: at one byte per chunk the index is **32 times** the file size.

`validate_safe_rel_path` rejects empty components, absolute paths, `.` and `..`, backslashes, colons, controls, trailing dots or spaces and reserved device stems such as `CON`, `NUL` and `COM¹`, even with extensions. The checks apply after JSON unescaping. Unix `CheckedDir` walks ancestors without following symlinks, anchors child operations to directory descriptors and checks regular files before and after opening. Nonblocking opens prevent a substituted FIFO from hanging a reader. Publication checks the same file and directory identities again before committing.

### What the permanent adversarial tests prove

All eight tests in [redteam_issue_17.rs](../../crates/pu-shards/tests/redteam_issue_17.rs) run with `cargo test`. The names below omit their common `rt_` prefix.

| Regression | Observed behavior |
| --- | --- |
| `merkle_width_confusion_is_rejected_by_shard_entry_binding` | Demonstrates the 3-versus-4-leaf ambiguity in a raw proof. The pinned entry rejects alternate indices, widths and short chunks. Damaged bytes and malformed sibling paths fail. |
| `zero_length_tensors_and_exact_chunk_boundaries_roundtrip` | Scalars, empty dimensions and an all-zero-byte layer survive. Exact one-chunk files, a 1-byte tail, 1-byte chunks and the maximum chunk size produce the expected roots and indexes. |
| `hostile_safetensors_wire_frames_rejected_without_panic` | Invalid length prefixes, UTF-8, surrogates, duplicate or missing fields, rank 17, malformed offsets and misaligned packed data return errors, not panics. Valid escaped names still work. |
| `path_escape_matrix_and_escaped_manifest_paths` | Disguised traversal, escaped duplicate paths, device names, excessive depth, symlinked parents and dangling outputs fail without writing through the link. |
| `manifest_schema_poison_matrix_rejected` | Full and stage checks reject inconsistent IDs, paths, hashes, sizes, ranges, cuts, summaries and shifted byte counts. A clean manifest still passes. |
| `split_index_path_matrix_and_cli_refusals` | Bad source paths, missing or wrong mappings and invalid range/chunk arguments fail without publishing a store. Operational CLI refusals return 1 with empty stdout. |
| `binary_manifest_single_byte_fuzz_and_canonical_roundtrip` | Checks offsets and every alternative byte at every position of both sample records. No panic; every accepted record repacks identically. This tests canonical encoding, not authentication. |
| `moe_poisoned_ledgers_and_stage_supplemental_attack` | Rejects swapped expert totals and an out-of-pool ID. A single flipped bit in an attention file spanning two stages breaks both stage checks and prevents reassembly. Restoring it restores exact tensor bytes. |

The broader S2 suite also flips bits in the length, JSON, first payload byte, middle and end; removes a tensor and recomputes the hashes and padding; and tests memory pressure under Linux `RLIMIT_AS`. Unit tests inject changes during verification, copy and publication. CLI canary tests address the logging part of `S6`. The crate never interprets pickle or runs model code, but does not implement the `S10` worker sandbox. Transport and discovery (`S1`, `S7`), output verification and routing (`S3`, `S4`), killed-worker recovery (`S5`), Tier 1 admission (`S8`) and poisoned-gradient filtering (`S9`) belong to other components.

## 6. File and test map

[Workspace Cargo.toml](../../Cargo.toml) selects `crates/*` with resolver 2. [Crate Cargo.toml](../../crates/pu-shards/Cargo.toml) defines the Rust 2021 package, runtime dependencies and test-only `safetensors` and `tempfile` dependencies. Paths below are relative to `crates/pu-shards/`.

| Source | Responsibility |
| --- | --- |
| [src/lib.rs](../../crates/pu-shards/src/lib.rs) | Module exports, public API and fallible table allocation. |
| [src/main.rs](../../crates/pu-shards/src/main.rs) | CLI arguments, dispatch, redacted diagnostics and exit codes. |
| [src/error.rs](../../crates/pu-shards/src/error.rs) | `ShardError` and `Result<T>`. |
| [src/config.rs](../../crates/pu-shards/src/config.rs) | HF aliases, decoder defaults, projection checks and state layouts. |
| [src/classify.rs](../../crates/pu-shards/src/classify.rs) | Layer ranges, shared placement and layer roles. |
| [src/json_bounds.rs](../../crates/pu-shards/src/json_bounds.rs) | Streaming JSON token, depth, escape and UTF-8 guards. |
| [src/safetensors_io.rs](../../crates/pu-shards/src/safetensors_io.rs) | Dtypes, header parsing and writing, metadata, exact range copies and `write_safetensors_from_slices`. |
| [src/manifest.rs](../../crates/pu-shards/src/manifest.rs) | JSON schema, memory preflight, inventory reconciliation, proof binding, sizing and conversion to V1 records. |
| [src/binary_manifest.rs](../../crates/pu-shards/src/binary_manifest.rs) | V1 layouts, flags, kinds, packing and validation. |
| [src/merkle.rs](../../crates/pu-shards/src/merkle.rs) | BLAKE3 tree, streaming writers, raw leaf index and inclusion proofs. |
| [src/path_safety.rs](../../crates/pu-shards/src/path_safety.rs) | Safe paths, anchored opens, staging, publication and rollback. |
| [src/splitter.rs](../../crates/pu-shards/src/splitter.rs) | Source loading, index reconciliation, planning, streaming split and manifest-last commit. |
| [src/verifier.rs](../../crates/pu-shards/src/verifier.rs) | Manifest loading, scope selection, index and data passes, header recheck and reports. |
| [src/reassembler.rs](../../crates/pu-shards/src/reassembler.rs) | Verified open sources, per-tensor copy checks and combined output verification. |

| Integration test | Coverage |
| --- | --- |
| [tests/roundtrip_and_cli.rs](../../crates/pu-shards/tests/roundtrip_and_cli.rs) | Dense and indexed MoE round trips, deterministic files, CLI, hybrid/Engram and base V1 compatibility. |
| [tests/decoder_inventory.rs](../../crates/pu-shards/tests/decoder_inventory.rs) | Wrapped decoders, selectable experts, fused stacks, GQA, MLA, NeoX and native FP8. |
| [tests/header_memory.rs](../../crates/pu-shards/tests/header_memory.rs) | Linux address-space limits for combined metadata and descriptor conversion. |
| [tests/manifest_contract.rs](../../crates/pu-shards/tests/manifest_contract.rs) | Hybrid sizing, forged schedules, request-bound proofs, CLI redaction and path policy. |
| [tests/manifest_preflight.rs](../../crates/pu-shards/tests/manifest_preflight.rs) | Shared experts, duplicated boundary costs and uneven cuts of a 61-layer, 90,305-tensor fixture. |
| [tests/merkle_and_binary.rs](../../crates/pu-shards/tests/merkle_and_binary.rs) | Tree shapes, streaming equivalence, tampered proofs, exact record sizes and rejection cases. |
| [tests/redteam_issue_17.rs](../../crates/pu-shards/tests/redteam_issue_17.rs) | Eight permanent adversarial regressions above. |
| [tests/s2_security_negative.rs](../../crates/pu-shards/tests/s2_security_negative.rs) | Corruption, rehashed substitutions, unsafe paths, resource pressure, coverage and no-clobber checks. |
| [tests/streaming_json.rs](../../crates/pu-shards/tests/streaming_json.rs) | Metadata union, ignored-field UTF-8, named records, canonical strings and logging. |

Run all unit tests embedded in `src/`, integration tests and doc tests from the workspace root. Use Linux for the Unix filesystem and Linux memory-limit cases. Fixtures are generated in temporary directories.

```sh
cargo test --workspace --no-fail-fast
python3 check.py
git diff --check
```

For just the crate or a specific failure suite:

```sh
cargo test -p pu-shards
cargo test -p pu-shards --test redteam_issue_17
cargo test -p pu-shards --test s2_security_negative
```

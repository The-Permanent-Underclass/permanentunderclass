# pu-gpu: run two isolated model stages on CPU or NVIDIA CUDA

[Try it on CPU](#4-quick-start-and-real-usage) · [Set up CUDA](#delegate-the-memory-controller) · [Diagnose a failure](#errors-and-recovery) · [Run the tests](#6-file-and-test-map)

## 1. Plain-English overview

Imagine two people working through a long calculation. Each has a calculator and a notebook of earlier results. A faster calculator can save time, and shorter numbers take up less space in the notebook. But rounding two close scores to the same number can change a decision. And lending someone a calculator shouldn't give them access to every machine in the room.

Permanent Underclass needs to run the same model layers on machines with different amounts of memory and computing power. Issue #27 lets the person lending a machine (the *donor*) choose **where two parts of the model run** and **how many bits they use for most calculations**. Each part is a *stage*. Each stage runs in its own restricted process, or *worker*. Both use the same local policy:

- **CPU is the default.** Existing callers get 32-bit floating point (`fp32`) and no NVIDIA device access.
- **Mixed precision works on CPU and CUDA.** `bf16` and `fp16` use 2 bytes per value instead of 4 for projections and cached keys and values. Sensitive calculations and the numbers passed between processes stay FP32.
- **CUDA is opt-in.** CUDA is NVIDIA's GPU computing runtime. The donor selects one physical card and a video-memory (VRAM) limit **per worker**. If the card, runtime, isolation or requested arithmetic fails validation, the assignment stops. It never retries on CPU.

`pu-gpu` names this feature, not a new crate or executable. Use `python.pu_worker.SplitModel` or its Rust supervisor, `pu-supervisor`. Neither a model file nor a request can select a device, raise the limit or supply code.

## 2. Where it fits in the system

```text
One host, one forward call

Python client (SplitModel)
  token IDs -> embeddings                 final norm -> logits -> sample
                  |                           ^
                  |        private pipes      |
                  v                           |
            +---------------------------------------+
local plan ->          pu-supervisor (Rust)         <--- shard store
            +---------------------------------------+
                 |       ^             |       ^
        1. input |       | 2. A result |       | 4. B result
                 |       |  3. relay A |       |
                 v       |             v       |
              sandboxed A           sandboxed B
              layers [0,k)          layers [k,L)
              own KV cache          own KV cache
                        \           /
                     CPU or one pinned GPU

CUDA startup only: supervisor -> shard-free probe -> checked reply -> reap
                   Both stage launches wait for this to finish.
```

For a four-layer model cut at `k = 2`, A runs layers 0–1 and B runs 2–3. Rust checks each reply and relays the intermediate numbers (*hidden states*). Each worker uses a separate inherited Unix socket on file descriptor 0, not a direct link to its neighbor. Its notebook is the **key/value (KV) cache**: numbers saved from earlier tokens so the worker need not recompute them for every new token. The client keeps tokenization, embedding lookup, final normalization, vocabulary scores (*logits*) and sampling on the host.

This extends [local split inference](pu-ipc.md) and the [Linux sandbox](pu-sandbox.md). In the [node architecture](../../ARCHITECTURE.md), only the Rust transport plane handles peers and Tor. This assignment opens no network route. It is **Tier 0**: intermediate numbers can reveal prompt content. A GPU identity check is not confidential-compute attestation. See the [invariants](../../INVARIANTS.md) and [roadmap](../../ROADMAP.md).

## 3. How it works

### Choose one execution policy

`SplitModel` constructs a frozen Python `Execution` and passes its arguments to the Rust binary. The binary's `StageLaunchPlan` parses the optional pairs after **six positional arguments**:

```text
pu-supervisor MANIFEST CONFIG CUT PYTHON WORKER_PACKAGE SITE_PACKAGES \
  [--device cpu|cuda:N] [--dtype fp32|bf16|fp16] [--vram-limit-bytes BYTES]
```

The first three arguments identify a [split store](pu-shards.md), its original digest-bound HF `config.json` and a published layer boundary. The last three are trusted local paths: `sys.executable`, the directory containing `worker.py`, and `sysconfig.get_path('purelib')`. This is a private binary pipe interface, not a text-generation prompt.

| Python keyword / CLI flag | Accepted values | Rust policy |
| --- | --- | --- |
| `device` / `--device` | `cpu` by default, or `cuda:N` where `N` is the canonical decimal Linux device minor `0`–`63`. Python also normalizes `cuda` to `cuda:0`; the Rust CLI rejects bare `cuda`. | `GpuPolicy::Disabled` or `GpuPolicy::Nvidia { device_index: u32, vram_limit_bytes: u64 }` |
| `dtype` / `--dtype` | `fp32` (default), `bf16`, `fp16`, on either backend | `ComputeDtype::Fp32`, `Bf16`, `Fp16` |
| `vram_limit_bytes` / `--vram-limit-bytes` | CPU: omit (`None`), **not zero**. CUDA: required integer from `67,108,864` (64 MiB) through the card's total memory. | `MIN_VRAM_BYTES` and index checked before launch; runtime checks the physical ceiling. |

Use separate flag and value arguments, each flag at most once, in any order. Bytes are unsigned ASCII decimal fitting `u64`. `cuda:01`, `cuda:+1`, `cuda:64`, `--dtype=bf16`, `fp8`, hex caps and duplicate flags fail. Python rejects Boolean and floating-point caps.

### From a physical card to readiness

CPU runs steps 1 and 6 only. CUDA must pass all six.

1. **Prepare the stages.** Rust checks the manifest, config and cut. It copies and verifies the shards and indexes in private trees for A, B and the client. Each worker gets only its own read-only stage. GPU access requires `SandboxConfig.python = Some(PythonRuntime { … })`: native executables cannot enforce this PyTorch allocator policy.
2. **Pin the card.** `cuda:7` means `/dev/nvidia7`, not the eighth device returned by CUDA. `gpu_uuid` matches `Device Minor` to `GPU UUID` in `/proc/driver/nvidia/gpus/*/information`. Rust requires an unambiguous full UUID, normalizes its hex digits to lowercase and rechecks `expected_gpu_uuid` at each launch. The inventory and UUID are not readiness fields.
3. **Restrict visibility.** The launcher sets `CUDA_VISIBLE_DEVICES` to that single `GPU-…` UUID. The selected card is now logical **`cuda:0`** inside each sandbox. `Execution.initialize()` requires CUDA availability, a valid ordinal, exactly one visible device and the matching UUID. An empty mask, ordinal list or shortened UUID is not enough.
4. **Set limits before loading weights.** `vram_fraction(limit, total)` requires integer `64 MiB <= limit <= total < 2⁶⁴`. PyTorch receives `set_per_process_memory_fraction(limit / total, device=idx)`. For 2 GiB on an 8 GiB card, each worker gets `0.25`. Two workers can therefore charge up to 4 GiB together. Leave headroom for other users, driver contexts and libraries. This is an allocator limit, not a reservation of free VRAM or a hardware partition.
5. **Run a real kernel first.** Each CUDA launch checks that its entry point (`probe.py` or `worker.py`) is a regular file reached without symlinks. Missing or invalid entry points return `GpuUnavailable` before scratch creation. `Supervisor::spawn_cuda_probe` starts `probe.py` with the same interpreter, sandbox, mask, dtype and cap, no stage paths and only opcode `1` (`Hello`). It multiplies two 16 × 16 matrices of ones, requires a CUDA result with every element equal to `16`, then synchronizes device 0. Rust requires the correct reply **and** successful exit within the probe limits. It reaps the probe before starting A or B. Even exit `0` without a valid reply fails.
6. **Load and compare.** Both workers repeat runtime initialization. `LoadStage` checks the first 16 bytes of BLAKE3 over the exact `stage.json` before building `DecoderStage`. Rust requires both workers to agree with the plan, each other and, on CUDA, the probe. Only then does it print one JSON readiness line. `SplitModel` checks the reported class before loading client weights.

`arith_class_id` describes the arithmetic, not the physical card. CPU uses `cpu-<dtype>`. CUDA concatenates compute capability major and minor: 8.9 with BF16 gives `cuda-sm89-bf16`; 10.0 gives `cuda-sm100-bf16`. Rust checks canonical codes `10`–`999`. The readiness line also contains `pids`, `shared`, `width`, `layers`, `heads`, `hidden_size`, `vocab`, `tied` and `eps`.

**The `Hello` body stays 16 bytes.** For the probe let `C` be the literal bytes `pu-cuda-probe-v1`; for a stage let `C` be its 16-byte commitment. The legacy `cpu-fp32` stage echoes `C`. Every other acknowledgement is `BLAKE3(C || ASCII(arith_class_id))[0:16]`, with no separator. A CPU echo cannot satisfy a CUDA request. This is a local consistency check, not proof of honest computation.

### Packaging a CPU span

An adapter that stages the supervisor launcher must include `execution.rs` alongside `mod.rs`, `plan.rs` and `session.rs`. Both the client boundary and the donor import `model.py`, so both private Python packages need `execution.py`. Pass the validated policy to `worker.serve(root, execution)` explicitly. A CPU-only adapter must reject unsupported policies rather than retry with defaults.

If a span reserves a separate `Worker` per layer, use `meta.stage_id` to select the same layer for `admit_cut` and `dispatch`. Check its session, generation, anchor and budget **before** reading tensor bytes. The outer span does not own those cursors. A local readiness string does not replace a donor's pinned verifier class.

Create layer views with `copy.copy(stage)` after load and before reservation. Copying a live session fails. Views share one state budget. Each reservation charges its own KV and anchor history. Each forward includes the other views' reservations before reading the payload. Resident weights and the single-flight workspace count once. CUDA sums the page counts across views, but anchors stay on the host. Rewind preserves the reservation. Free or terminal failure refunds only that view.

### What changes precision and what does not

The [closed decoder rules](pu-ipc.md#what-the-workers-compute) still apply: causal Llama/Qwen2-style full attention, default rotary position encoding (RoPE) and dense or routed SwiGLU feed-forward layers. An unsupported layout such as recurrent state or sliding-window attention fails load. No Hugging Face model code runs in the worker.

| Calculation or data | Representation |
| --- | --- |
| Projection weights and biases, attention operands, SwiGLU experts, growing key/value (KV) cache | Selected `torch.float32`, `torch.bfloat16` or `torch.float16` |
| RMS normalization, residual additions, rotary angles and rotation, router weights and scores, expert weighting and accumulation | FP32; rotated queries and keys are cast back for attention |
| Process boundaries and final client logits | CPU FP32, even under client CPU autocast |
| Positions and cache markers | `int32` positions, integer cursor, 32-byte BLAKE3 anchors; no floating-point comparison |

`read_weights` opens `.safetensors` on CPU. `take_weight` checks names and shapes, expands supported MXFP4/MXFP8 blocks and produces FP32 values. `DecoderLayer` charges the **expanded execution dtype** before transferring each weight. Neither compressed file size nor the manifest's `active_vram_bytes` estimate substitutes for that charge. CPU FP16 ↔ FP32 conversion uses NumPy to avoid opening CPU inventory paths inside the sandbox.

- **Attention:** CPU uses PyTorch scaled dot-product attention. CUDA `grouped_attention` groups query rows by KV head instead of duplicating the cached prefix per query head. It scales Q and K separately by `head_dim^(-1/4)`, multiplies Q by Kᵀ, applies the causal mask for multi-token calls, computes softmax in FP32, casts probabilities back and multiplies by V. Scaling out of place protects cached keys. Two explicit batched products avoid an automatic backend fallback with unbudgeted copies.
- **Overflow:** A finite result can hide a nonfinite intermediate. Workers check the FP32 mean square plus epsilon before taking its reciprocal square root. They check new Q/K/V rows after rotation and conversion, before appending K/V. CPU attention does not expose its scores, so the absolute Q and K values must not exceed `sqrt(FP32_MAX / (2 × head_dim))`. CUDA checks the actual scores before applying the causal mask. Failure discards the session without advancing its anchor.
- **Expert choice:** `RoutedMLP.route` disables autocast, checks finite FP32 scores, takes the highest `1`–`min(experts, 32)` and normalizes those scores with softmax. In the routing test, `1.001` beats `1.000` and the top two IDs are `[1, 0]`. Rounding both scores to BF16 first could erase the distinction.
- **Repeatability:** CUDA disables TF32 for matmul and cuDNN, disables cuDNN benchmarking, enables deterministic cuDNN and requires `torch.use_deterministic_algorithms(True, warn_only=False)`. Unsupported deterministic operations fail rather than warn. Different backends need not produce identical bits.

### Session and wire contract

One assignment handles one session and one request at a time. The cursor `pos` counts inputs already processed: first the prompt (*prefill*), then typically one token per call (*decode*). The [local protocol](../PROTOCOL.md#local-inference-opset-1) retains its existing frame sizes. Mixed precision changes **worker arithmetic**, not the size of a stage message.

```text
ready  -- reserve(N) --> active (pos = 0)
active -- forward(T) --> active (pos += T)
active -- rewind(p) ---> active (pos = p, generation += 1)
active -- free() ------> ready  (both stages still loaded)

Partial transition or worker failure --> close assignment, reap both workers
```

All multibyte integers are little-endian. A request starts with `opset:u16 = 1, opcode:u16`. The PU01 frame has a 12-byte header: `"PU01"[4], version:u16 = 1, kind:u16, payload_len:u32`. Replies have no opcode prefix. Only supervisor-to-client binary replies append a 3-byte receipt: `active_sessions:u8, free_acks:u8, reservations:u8`. The middle byte is a bitmask (A = 1, B = 2); the last counts live sandboxes, not cache pages.

| Opcode | Frame kind and payload | Successful transition |
| --- | --- | --- |
| `1` probe / `2` load | `1 Hello`, 16 bytes | Supervisor only. Check the acknowledgement above. |
| `3 ReserveKv` | `2 ReserveKv`, 42-byte metadata + `max_tokens:u32` | `seq_pos` carries batch size. Reserve total capacity including prefill; cursor starts at 0. |
| `4 StageFwd` | `3 ForwardReq` → `4 ForwardResp` | Return checked hidden states, positions and advanced anchor. |
| `7 RewindKv` | `2 ReserveKv`, 46 bytes | Current cursor in `seq_pos`, target in `max_tokens`. Echo then use the new generation. |
| `8 FreeSession` | `7 Cancel`, 42 bytes | Release the session before echoing. |
| — | `10 Error`, `code:u16` | No activation. See [errors and recovery](#errors-and-recovery). |

Metadata is `nonce[16], attempt_id:u64, generation:u32, stage_id:u16, seq_pos:u32, deadline_ms:u64` (absolute Unix milliseconds). Rust tracks both stages' cursors. Each stage starts with 32 zero bytes. At each zero-based position `p`, it updates its anchor using `BLAKE3(previous || LE32(p) || LE32(layer_start) || LE32(layer_end))`. The client checks B's chain. Rewind restores the stored anchor and increments generation even at the same cursor. After free, reuse of a nonce requires a strictly greater `(generation, attempt_id)` pair. At 4,096 distinct nonces the channel refuses new ones instead of forgetting old ones.

**Forward example.** Let `B` be batch, `T` new tokens, `W` hidden width and `E = pos + T`. A payload starts with metadata (42 bytes), zero flags (1), anchor (32) and two 48-byte descriptors (96). Each descriptor ends in a 4-byte CRC32C over its first 44 bytes. Then come FP32 hidden values `[B,T,W]` and consecutive int32 positions `[B,T]`. No optional tensors. For `[1,6,64]`, that is `171 + 1,536 + 24 = 1,731` payload bytes, or `1,747` bytes including request prefix and header, **even on BF16**.

`wire.receive` checks sizes and descriptors. `Worker.admit_cut` checks the operation's frame kind, stage, session, deadline, cursor, anchor, shape, capacity, score count and CPU or CUDA workspace budget before reading the arrays. With a bad descriptor or budget it stops at `12 + 171 = 183` bytes from the PU01 header. It reads both arrays completely before creating either tensor view. The worker then checks positions and finite inputs before running kernels and checks the returned shape, device, dtype and finiteness before advancing.

### What fits in memory?

A successful reservation does **not** guarantee that every forward will fit. The cache grows with total context; attention also depends on how many new tokens arrive together.

| Gate | Bound |
| --- | --- |
| Client and frame | `171 + 4 × B × T × (W + 1) <= 67,108,864` payload bytes. Local logits: `4 × B × T × vocab <= 268,435,456` bytes. Client checks before embedding lookup. |
| Attention | `B × heads × T × E <= 33,554,432` scores. Split a long prefill into shorter consecutive calls when this is the limiting factor. |
| Stage reservation | Positive batch and capacity `N`; `N <= min(max_position_embeddings, 2³¹ - 1)`. Rust and Python independently check a 256 MiB state cap per stage. |
| CPU forward | `DecoderStage.forward_bytes(B,T)` must fit both soft limits, `RLIMIT_AS` and `RLIMIT_DATA`. The supervisor sets each to 4 GiB. |
| CUDA reservation | `resident_bytes + reserved_kv_bytes <= vram_limit_bytes`. Resident bytes are the larger of charged weights including FP32 inverse frequencies and PyTorch's measured allocated bytes after load. |
| CUDA forward | `DecoderStage.forward_bytes(B,T)` must fit the cap **including workspace**, not just weights and KV. |

`StateLayout.size` counts growing rows and fixed bytes separately. This decoder requires `[2, kv_heads, head_dim]` per layer with zero recurrent bytes. For two layers, two KV heads and head dimension 16, a BF16 row costs `2 × 2 × 2 × 16 × 2 = 256` bytes. Batch 1 and capacity 14 reserve **3,584 bytes** of KV plus `32 × 15 = 480` anchor bytes in the worker. FP32 KV takes 7,168 bytes. [Rust admission](../../crates/pu-supervisor/src/launcher/plan.rs) still uses the larger of the manifest row and the FP32 row, plus fixed state and `64 × (N + 1)` for both anchor chains. Half precision does not double the admitted context.

`PagedCache` reserves the logical quota up front but allocates `LayerState` pages on append, up to 128 positions each. Capacity 130 fills pages of 128 and 2. Rewind to 129 keeps both pages but makes the last row unreadable until overwritten. Rewind to 0 drops both. `active_kv_bytes` follows the cursor; `reserved_kv_bytes` stays charged until release. Rewind never copies the retained prefix. Free, EOF and terminal cleanup drop session references. CUDA also calls `empty_cache()` on rewind and release; it cannot free live weights or a retained partial page.

CPU admission reserves the larger of 1 GiB and the Linux pre-load peak RSS for the runtime, shared libraries and native scratch. It charges execution weights, the entire KV reservation and anchors. If a zero-copy tensor retains a shard mapping, it budgets all stage files rounded to pages, without double-counting aliased weights. The forward estimate includes the FP32/int32 request and reply buffers, projections and SwiGLU at the selected dtype, FP32 residuals and router math, int64 picks, concatenated cache pages, FP32 grouped-query expansion, attention scores and masks. It uses the **current** prefix length even for a one-token decode. A BF16 projection with 131,072 rows and inner width 16,384 needs 4 GiB by itself. The worker rejects that descriptor without reading the activation payload.

For sizing a CUDA call, the exact byte estimate in [model.py](../../python/pu_worker/model.py) is below. `R = B × T`, `P = heads × head_dim`, `K = kv_heads × head_dim`, `I` is the larger dense/expert inner width, `X` is the expert count and `k` here is router top-k.

```text
resident_bytes + reserved_kv_bytes
+ 36 MiB + 512 × (ceil(N / 128) × stage_layers + 256)
+ R × (4 × (12W + 16P + 4I + 2X) + 64k)
+ 20 × B × E × K
+ 16 × R × heads × E + 8 × E
```

The extra terms cover BLAS workspaces and allocator rounding, projections and routing, five FP32-sized prefix buffers (concatenated K/V, packed K/V and scaled K), scores, masks and positions. Even a one-token decode can need substantial temporary space after a long prefix.

## 4. Quick start and real usage

### Run a complete CPU example

Run from the repository root on little-endian 64-bit Linux (`x86_64`, `aarch64` or `riscv64`). Use a current Rust toolchain and the [local CPython environment](pu-ipc.md#4-quick-start-and-real-usage) with PyTorch, NumPy, safetensors, blake3, Transformers, tokenizers and pytest. The sandbox needs procfs, Landlock ABI 1+, seccomp user notification, `openat2` and `close_range`.

This example uses the [test fixture](../../python/pu_worker/tests/test_split.py) to create, split and verify a four-layer Llama locally. It needs neither a GPU nor a model download. The weights are random; the useful result is exact replay, not prose.

```sh
cargo build -p pu-supervisor -p pu-shards
python3 - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from python.pu_worker import SplitModel
from python.pu_worker.tests.test_split import PROMPT, llama_store

policy = dict(device='cpu', dtype='bf16')
with TemporaryDirectory() as tmp:
    _, paths = llama_store(Path('target/debug'), Path(tmp), is_causal=True)
    with SplitModel(**paths, **policy) as model:
        model.reserve(14)
        logits = model.forward(PROMPT)
        next_id = logits[:, -1].argmax(-1, keepdim=True)
        first = model.forward(next_id)
        model.rewind(6)
        assert torch.equal(model.forward(next_id), first)
        model.free()
        print(model.arith_class_id, tuple(logits.shape), list(model.last_receipt))
PY
```

The final line is `cpu-bf16 (1, 6, 256) [0, 3, 2]`. Six input tokens produced 256 vocabulary scores each. The receipt means zero active sessions, both workers acknowledged free (`1 | 2 = 3`), and two sandbox reservations remain until context exit. Change `dtype` to `fp16` or `fp32` to compare profiles.

### Delegate the memory controller

CUDA additionally needs a CUDA-enabled PyTorch build, a compatible NVIDIA driver with device nodes already present, **Landlock ABI 5+** and a writable cgroup v2 memory delegation. A cgroup is the kernel's accounting boundary for host RAM. A limit on the supervisor alone is insufficient.

In a private delegated domain, put the supervisor in a leaf named `pu-supervisor`. The parent must be empty with `memory` enabled in `cgroup.subtree_control`. Workers are siblings named `pu-<supervisor-pid>-<sequence>`. The donor needs permission to create and remove groups, set limits and migrate children via `cgroup.procs` in the common parent and destination. The real hierarchy root can also distribute memory directly. The launcher never searches other ancestors, moves the supervisor or enables controllers itself.

On a systemd host with user delegation, start a **fresh scope**:

```sh
systemd-run --user --scope -p Delegate=yes bash --noprofile --norc
```

In that new shell, with no other jobs in the scope, run the following. Keep the virtual environment active and run the client in this same shell.

```sh
set -eu
rel=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
test -n "$rel" && test "$rel" != / || exit 1
domain=/sys/fs/cgroup$rel
mkdir "$domain/pu-supervisor"
echo "$$" > "$domain/pu-supervisor/cgroup.procs"
echo +memory > "$domain/cgroup.subtree_control"
cargo test -p pu-sandbox --lib --features delegated-cgroup-tests \
  platform::launch::tests::delegated_gpu_launch_and_cleanup -- --exact
```

Require `1 passed; 0 failed; 0 ignored`. This test launches `/usr/bin/cat` with `/dev/zero`, not an NVIDIA card. It checks child membership, kernel memory and address-space limits, unchanged supervisor placement and removal of the worker group. The test-only feature selects this probe separately from CPU CI. Missing delegation or Landlock ABI 5+ fails the selected run. The default suite still checks missing, invalid and counterfeit memory limits.

### Run on the selected GPU

For the local fixture above, replace just the `policy` line with `policy = dict(device='cuda:0', dtype='bf16', vram_limit_bytes=512 << 20)` if the intended card is `/dev/nvidia0`. This is the 512 MiB per-worker cap used by the CUDA split tests. Select a supported dtype explicitly. Do not assume a larger model will fit this example cap.

For an existing compatible store, use the original config, a legal cut and a matching local tokenizer. This function assumes a cut at layer 2 and a donor budget of 2 GiB **per stage**:

```python
from python.pu_worker import SplitModel

def complete(manifest, config, tokenizer, text):
    with SplitModel(manifest, config, 2, supervisor='target/debug/pu-supervisor',
                    device='cuda:0', dtype='fp16', vram_limit_bytes=2 << 30) as model:
        return model.generate(text, tokenizer, count=8)
```

`generate` returns only the new text. Sampling is greedy unless a `seed` is supplied. For manual stepping, `reserve(max_tokens, batch_size=1)` counts all input positions. `forward` requires a strided CPU `int32` or `int64` tensor `[batch, tokens]` with IDs in `[0, vocab)`, even on CUDA. It returns CPU FP32 logits `[batch, tokens, vocab]`. Use `rewind(new_pos)` only within `[0, model.pos]` and call `free()` before reserving again.

## 5. Security and failure defenses

### What the sandbox permits

The [security policy](../../SECURITY.md) treats a GPU driver as a larger trusted surface than a CPU-only sandbox. Two Linux controls work together: **Landlock** limits which files and devices the worker can open; **seccomp** limits which system calls it can make. Network namespaces and read-only bind mounts add protection where available. They do not replace either mandatory control.

- **Only the selected devices.** `validate_gpu_policy_and_paths` takes a non-following file-type inspector for testing. Disabled policy inspects nothing. Production `pin_devices` uses `openat2` without symlinks, checks character-device numbers and pins inodes again for Landlock. Required: `/dev/nvidiactl` (`195:255`) and `/dev/nvidiaN` (`195:N`). Optional if absent: `/dev/nvidia-modeset` (`195:254`), `/dev/nvidia-uvm` and `/dev/nvidia-uvm-tools` (minors `0` and `1` of the same unique `nvidia-uvm` character major from `/proc/devices`). An invalid present node fails. No blanket `/dev` or sibling card grant.
- **Read-only inputs.** Stage, runtime and approved library paths are read-only. GPU additions include `/dev/nvidia-caps`, `/proc/driver/nvidia/params`, `/usr/local/nvidia/lib64` and `/usr/local/cuda/lib64` when present, with restricted canonical library destinations. Scratch allows 64 file-create attempts, 1 MiB per file. No arbitrary Python, pickle or uploaded kernels.
- **Restricted driver calls.** `build_seccomp_policy` adds eventfd/epoll and driver `ioctl` rules only for valid NVIDIA policy with ABI 5+. Driver commands require fd ≥ 3: UVM `1`–`255`, `0x30000001`, `0x30000002` or NVIDIA RM `_IOWR('F', …)`. Landlock separately limits device `IOCTL_DEV`. Python retains `FIOCLEX` for close-on-exec. Earlier ABIs get no GPU rules and GPU launch fails. Socket creation, `connect`, `sendto`, `ptrace`, `mount`, `bpf`, `userfaultfd`, `setns`, writable-executable mappings and further program launches remain blocked.
- **Clean process start.** Rust invokes CPython with `-IBS` and replaces the environment with `PU_WORKER_FD=0` and `TMPDIR=.`. GPU launches add the UUID mask, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `CUBLASLT_WORKSPACE_SIZE=4096` (KiB), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and `CUDA_CACHE_DISABLE=1`. The scripts set OMP, MKL and OpenBLAS thread counts to 1. Core dumps are disabled. Worker stdout is discarded; the supervisor logs stderr byte counts, not its contents.
- **Host RAM is separate from VRAM.** CUDA requires a kernel cgroup v2 `memory.max` readback greater than zero and at most 4 GiB per worker, with `memory.oom.group=1`. The child joins before receiving a 64 TiB **virtual address** limit for unbacked CUDA ranges. This does not grant 64 TiB of RAM. CPU retains a 4 GiB address-space limit. Both keep the 4 GiB data and monitored aggregate RSS limits, 128 descriptors and a 64-task budget including the leader.
- **Deadlines.** Stage lifetime: 60 CPU seconds and 120 seconds wall time. Probe: 30 CPU seconds and 30 seconds wall time. Exchanges get at most 30,000 ms, shortened by the request deadline. `SplitModel` defaults to `timeout_ms=10000`. Free does not reset worker lifetime.

### Errors and recovery

**Catch `AttemptFailed` before `Rejected`** because it subclasses `Rejected`. A plain rejection leaves the cursor unchanged. Fix the request. A terminal failure means discard both stages and rebuild any needed prefix in a new assignment; do not continue from a possibly half-updated cache.

| Code | Python wire name | Meaning to the client |
| ---: | --- | --- |
| 1 | `ERR_UNSUPPORTED_OP` | Unknown opset, opcode or wrong frame kind for an operation. |
| 2 | `ERR_INVALID` | Invalid input, token ID or rewind target. Invalid Python execution options raise `Rejected(2)` before spawning. |
| 3 | `ERR_STALE` | No current session, replay, wrong identity, generation, position or anchor, or expired admission deadline. |
| 4 | `ERR_CAP` | Capacity, score, logits, nonce or generation limit exceeded at a recoverable check. |
| 5 | `ERR_ATTEMPT` | `AttemptFailed(5)`: missing or invalid readiness, worker error, death, timeout in flight, invalid output or uncertain transition. |

A **worker** error, even a local code 2 or 4, is terminal to Rust: the other stage may already have advanced. For a failed live attempt Rust tries to free each stage at its last acknowledged cursor with a fresh 500 ms deadline, then shuts down both process groups before reporting 5. A malformed stream can close without a reply. A Python failure after acknowledgement also closes the assignment.

**Process status is different from the wire code.** Normal input closure and a successfully reported terminal error can both exit `0`. On supported Linux, launch failure exits `1`, prints `ERR_SUPERVISOR` on stderr and produces no readiness line. Unsupported targets exit `1` with `ERR_UNSUPPORTED_PLATFORM: no worker sandbox for this target`. Handled direct script failures exit `1` with `ERR_GPU_UNAVAILABLE` (probe) or `ERR_WORKER` (worker); these are not separate supervisor wire codes.

If CUDA never becomes ready, check the flag pair, device minor and driver nodes, full UUID visibility, delegated memory controller, Landlock ABI, CUDA-enabled PyTorch and available budget. At the Rust boundary, invalid bounds or a native GPU runtime with valid nodes give `SandboxError::InvalidPolicy`; missing or invalid devices give `GpuUnavailable`; mandatory sandbox setup failures can give `IsolationFailed`. The CLI intentionally does not expose host details.

### What the permanent red-team tests prove

| Boundary | Fault and observed defense |
| --- | --- |
| `INV-7` / `S2`, `S10` | [Rust device regressions](../../crates/pu-sandbox/tests/redteam_issue_26.rs) substitute files, directories, FIFOs and symlinks for required nodes. Invalid indices and caps fail before inspection. Missing hardware fails before worker scratch, launch events or reservations. The allowlist excludes sibling cards. |
| `INV-3`, `INV-7` / `S1`, `S10` | `rt_gpu_seccomp_matrix_and_abi_downgrade` evaluates the filter; `rt_gpu_seccomp_live_syscalls` installs it in a child. They check ABI downgrades, ioctl families and descriptors, forbidden sockets including Unix socket creation, execution, privilege changes and memory protections. The [combined isolation probe](../../crates/pu-sandbox/src/linux/gpu_tests.rs) also checks failed DNS lookup and writes outside scratch. These are worker tests, not Tor authentication tests. |
| `INV-4`, `INV-7` / `S6`, `S10` | [Python regressions](../../python/pu_worker/tests/test_redteam_issue_26.py) inspect both real CPU workers' initial environments for injected secrets, paths and CUDA settings. Malformed flags, invalid masks, wrong probe nonce/opcode and truncated probes produce no valid readiness acknowledgement. |
| `INV-7` / `S2` | Oversized headers, zero dimensions, a flipped descriptor CRC bit, wrong batch/width, stale generation and over-budget cuts fail before tensor construction. Truncated positions cannot leave a materialized hidden tensor. CRC covers the descriptor, not arbitrary changes to finite tensor values. |
| `INV-5`, `INV-7` / `S3`, `S5`, `S10` | Direct dispatch rejects NaN/Inf inputs before advancing. A poisoned router or nonfinite result aborts without a hidden reply and releases session state. Tests cover a short final page, rewriting after rewind, accounting and simulated CUDA cache cleanup across all three dtypes. The actual serving loop ends on any worker error. |
| `INV-5` / `S3` | The offline verifier rejects malformed evidence and mismatched calibration. A changed logit can preserve every greedy ID yet exceed the absolute-error bound. Anchors check position and layer range, **not** arithmetic correctness. |

[Existing IPC tests](pu-ipc.md) cover killed workers and corrupted snapshots. This feature does not add peer selection (`S4`), directory recovery (`S7`), Tier 1 admission (`S8`) or [training](../TRAINING.md) gradient filtering (`INV-6`, `S9`). It implements the inference side of `INV-1`.

## 6. File and test map

Paths are relative to the repository root. **New** marks files added by Issue #27; other rows are extensions to existing files.

| File | Responsibility |
| --- | --- |
| [crates/pu-sandbox/src/lib.rs](../../crates/pu-sandbox/src/lib.rs) | `GpuPolicy`, `ComputeDtype`, limits, configuration and errors. |
| [crates/pu-sandbox/src/linux/mod.rs](../../crates/pu-sandbox/src/linux/mod.rs) | Public policy helpers, UUID recheck, worker and probe lifecycle. |
| [crates/pu-sandbox/src/linux/filesystem.rs](../../crates/pu-sandbox/src/linux/filesystem.rs) | Character nodes, UUID and UVM lookup, pinned Landlock grants and alias tests. |
| [crates/pu-sandbox/src/linux/filter.rs](../../crates/pu-sandbox/src/linux/filter.rs) | ABI-gated seccomp program and driver command filter. |
| [crates/pu-sandbox/src/linux/cgroup.rs](../../crates/pu-sandbox/src/linux/cgroup.rs) | Delegation selection, pinned control files, memory readback and hierarchy tests. |
| [crates/pu-sandbox/src/linux/launch.rs](../../crates/pu-sandbox/src/linux/launch.rs) | Interpreter arguments, environment, cgroup join, address-space and delegation tests. |
| [crates/pu-sandbox/src/linux/monitor.rs](../../crates/pu-sandbox/src/linux/monitor.rs) | Pass worker/probe selection through the monitored launch and teardown path. |
| [crates/pu-sandbox/src/linux/gpu_tests.rs](../../crates/pu-sandbox/src/linux/gpu_tests.rs) **New** | CPU-host policy, native refusal, device and live Landlock/seccomp tests. |
| [crates/pu-sandbox/tests/redteam_issue_26.rs](../../crates/pu-sandbox/tests/redteam_issue_26.rs) **New** | Permanent node spoofing, pre-launch refusal, filter emulator and live syscall regressions. |
| [crates/pu-sandbox/tests/gpu_portability.rs](../../crates/pu-sandbox/tests/gpu_portability.rs) **New** | Check the [shared fixture](../../crates/pu-sandbox/tests/support/gpu.rs) against the native seccomp guard and all eight optional-device combinations. |
| [crates/pu-supervisor/Cargo.toml](../../crates/pu-supervisor/Cargo.toml) | Offline verifier development dependencies, not production verification. |
| [crates/pu-supervisor/src/launcher/execution.rs](../../crates/pu-supervisor/src/launcher/execution.rs) **New** | `StageLaunchPlan`, strict options, class-bound replies and negative unit tests. |
| [crates/pu-supervisor/src/launcher/mod.rs](../../crates/pu-supervisor/src/launcher/mod.rs) | Probe-before-pair sequencing, readiness and failed-probe reaping tests. |
| [crates/pu-supervisor/examples/precision.rs](../../crates/pu-supervisor/examples/precision.rs) **New** | Offline `fit` and `verify` bridge to `pu-verify`. |
| [python/pu_worker/client.py](../../python/pu_worker/client.py) | `SplitModel` arguments and readiness validation. |
| [python/pu_worker/execution.py](../../python/pu_worker/execution.py) **New** | `Execution`, parsing, UUID and fraction checks, deterministic runtime setup. |
| [python/pu_worker/probe.py](../../python/pu_worker/probe.py) **New** | One-shot CUDA kernel and class acknowledgement. |
| [python/pu_worker/model.py](../../python/pu_worker/model.py) | Precision boundaries, grouped attention, routing, paged state and byte accounting. |
| [python/pu_worker/wire.py](../../python/pu_worker/wire.py) | Pre-payload admission callback and complete-buffer tensor views. |
| [python/pu_worker/worker.py](../../python/pu_worker/worker.py) | Stage load, cut checks, finite results and release on failure or EOF. |
| [python/pu_worker/tests/precision.py](../../python/pu_worker/tests/precision.py) **New** | `MeasuredSplit`, HF reference, paired evidence and calibration corpus. |
| [python/pu_worker/tests/precision_pins.json](../../python/pu_worker/tests/precision_pins.json) **New** | Three frozen CPU class-pair limits and entry hashes. |
| [python/pu_worker/tests/test_gpu_and_dtype.py](../../python/pu_worker/tests/test_gpu_and_dtype.py) **New** | Split parity, exact replay, probe, routing, memory and hardware-gated CUDA tests. |
| [python/pu_worker/tests/test_cpu_workspace.py](../../python/pu_worker/tests/test_cpu_workspace.py) **New** | Check soft host limits, shard mappings, SwiGLU dtype and width, routed picks, and cached attention before payload reads. |
| [python/pu_worker/tests/test_span_budget.py](../../python/pu_worker/tests/test_span_budget.py) **New** | Compare two independently addressed layers with a whole stage. Check aggregate state, host and simulated VRAM limits, rewind and failure refunds. |
| [python/pu_worker/tests/test_attention_overflow.py](../../python/pu_worker/tests/test_attention_overflow.py) **New** | Reject overflow from finite inputs and weights. Check cache cleanup and both process exits. |
| [python/pu_worker/tests/test_precision_replay.py](../../python/pu_worker/tests/test_precision_replay.py) **New** | Compare CPU hidden states, logits and anchors byte-for-byte after both partial and full rewind. |
| [python/pu_worker/tests/test_gpu_evidence.py](../../python/pu_worker/tests/test_gpu_evidence.py) **New** | Trace staged FP32 picks against independent scores. Require `ExpertRoutingMismatch` for one wrong ID and `NonFinite` for NaN/Inf in real hidden or logit data. Check the direct worker's duplex fd 0 for zero reply bytes on invalid headers. |
| [python/pu_worker/tests/test_gpu_lifecycle.py](../../python/pu_worker/tests/test_gpu_lifecycle.py) **New** | Check both sandboxed workers on Free and the survivor on abort using a [test-only entry point](../../python/pu_worker/tests/allocator_worker.py). |
| [python/pu_worker/tests/test_redteam_issue_26.py](../../python/pu_worker/tests/test_redteam_issue_26.py) **New** | Permanent parser, environment, wire, poison, cleanup and evidence regressions. |

### Run the tests

From the repository root in the worker environment, run the affected suites:

```sh
cargo build -p pu-supervisor -p pu-shards
cargo test -p pu-sandbox -p pu-supervisor
pytest -q -rs python/pu_worker/tests
python3 check.py
git diff --check
```

To run the GitHub Issue #27 tests in isolation, include the original `issue_26` regression filenames. The [session fixture](../../python/pu_worker/tests/conftest.py) builds both CLIs in the selected Cargo target directory. Building `--example precision` alone does not produce either CLI.

```sh
cargo test -p pu-sandbox --test gpu_portability --test redteam_issue_26
pytest -q -rs python/pu_worker/tests/test_redteam_issue_26.py
pytest -q -rs python/pu_worker/tests/test_gpu_and_dtype.py
pytest -q -rs python/pu_worker/tests/test_gpu_evidence.py python/pu_worker/tests/test_gpu_lifecycle.py
```

The Rust emulator selects the Linux audit ID for the compilation target (`x86_64`, `aarch64` or `riscv64`). The device-spoof matrix supplies synthetic NVIDIA metadata, so it needs no changes to host devices. Only `NotFound` permits an optional node to be omitted. A regular file or a permission error fails admission. The live syscall test installs the native filter in a child; it does not run CUDA. Use the [delegated shell](#delegate-the-memory-controller) for the `delegated-cgroup-tests` suite and real GPU runs.

When `torch.cuda.is_available()` is false, six Python cases skip with `requires an NVIDIA CUDA device`. The BF16 and FP16 split tests compare against a CUDA FP32 reference and check both masks and cgroup cleanup. Two direct FP16 worker tests measure a 12,288-position decode peak and allocator recovery under a 256 MiB cap. The two additional sandboxed BF16 and FP16 tests check a 512 MiB cap in each worker. After warm-up, each worker must return to its own `memory_allocated()` baseline before acknowledging Free. Killing A then requires B to pass the same checks on the supervisor's abort path. A CPU case exercises the same receipts and teardown without measuring CUDA.

### Reproduce the precision pins

`test_gpu_and_dtype.py` builds the Rust example and drives it through `precision.py`. This is **offline test verification**, not a verifier linked into the supervisor. The class label alone neither identifies a full [pu-verify arithmetic class](pu-verify.md) nor authorizes a tolerance.

```text
precision fit    PRIMARY REFERENCE COUNT
precision verify PRIMARY REFERENCE COUNT PIN_JSON
```

The bridge reads `1`–`128` pairs of PU01 `ForwardResp` frames from stdin, split first then reference, under a shared 4 MiB quota. Only this offline fixture adds dense FP32 logits and, for routing checks, `int32` expert IDs to the FP32 pre-normalization boundary. `fit` emits a JSON pin. `verify` reconstructs it, checks its hash against the class pair and fails on mismatch. Trailing or truncated evidence is invalid.

1. Build the local Llama with seed `1729`, cut `2`. CPU `torch.randint` with seed `2601` draws four 14-token sequences. Each provides a six-token prefill and eight steps feeding known tokens: **36 pairs** against HF recomputing each full prefix.
2. Fit `CalibEntryV1` with margin `1.5`. Split and HF use kernel ABI IDs `1` and `2` respectively. CUDA uses `Custom(0x8000 | sm)` and deterministic flag `1` for the split kernel. The entry hash binds both classes and five limits: absolute error, relative L2, cosine loss, minimum same-rank top-32 overlap and relative error of the projected hidden-state sketch.
3. Freeze the fit **before** starting fresh workers on the held-out greedy prompt. Check every greedy ID and the five bounds. On CPU and CUDA, replay the eight cached steps after rewinding to the prompt, then rebuild the prefill and all eight steps from zero. Compare the returned hidden states, FP32 logits and worker anchors byte-for-byte at every call. CPU must also pass the checked-in pins generated with PyTorch `2.16.0+cpu` and Transformers `5.27.1`. The test does not widen those limits or change production verifier defaults.

# CUDA and mixed-precision stage workers

[Local split inference](pu-ipc.md) defaults to `cpu-fp32`. The donor selects one device and arithmetic profile for both stages. Model metadata and PU01 messages cannot change either setting. This is [Tier 0](../../INVARIANTS.md), not attested execution.

## Run

Build `cargo build -p pu-supervisor -p pu-shards`. Use the [local worker environment](pu-ipc.md#4-quick-start-and-real-usage) with a CUDA-enabled PyTorch wheel for GPU execution. Install the NVIDIA driver and create its device nodes **before** launching the supervisor. Use a Linux kernel with Landlock ABI 5 or newer for GPU access.

```python
from python.pu_worker import SplitModel

with SplitModel('store/manifest.json', 'hf/config.json', 2,
                supervisor='target/debug/pu-supervisor',
                device='cuda:0', dtype='bf16', vram_limit_bytes=2 << 30) as model:
    print(model.arith_class_id)
    model.reserve(128)
    logits = model.forward(token_ids)  # CPU int32/int64 [batch, tokens]
    model.free()
```

Use a published cut and budget for **two processes**. The example caps each PyTorch allocator at 2 GiB. Leave additional space for driver contexts and libraries. For mixed-precision CPU stages use `device='cpu', dtype='fp16'` or `dtype='bf16'` and omit the cap.

```text
pu-supervisor MANIFEST CONFIG CUT PYTHON WORKER_PACKAGE SITE_PACKAGES \
  [--device cpu|cuda:N] [--dtype fp32|bf16|fp16] [--vram-limit-bytes BYTES]
```

- `N` is a decimal index from 0 through 63. The Python API also accepts `cuda` for `cuda:0`.
- CUDA requires a per-worker limit from 67,108,864 bytes through the device's total VRAM. CPU rejects any explicit VRAM argument. Missing nodes, invalid limits, unsupported flags, driver errors and mismatched worker profiles produce no readiness line. There is no CPU retry.
- `GpuPolicy::Disabled` grants no GPU access. `GpuPolicy::Nvidia` checks device types before spawning and rechecks pinned inodes and device numbers when constructing Landlock rules. Only the selected card, control node and present UVM/tools/modeset devices get device I/O. Capability files, driver parameters and CUDA libraries are read-only. The GPU filter admits NVIDIA RM/UVM ioctls and event notification, not networking, post-launch execution or unrestricted `ioctl`. See [donor isolation](../../SECURITY.md#3-donor-host-isolation-inv-7).
- The launcher replaces the environment, masks CUDA to the selected ordinal and passes logical `cuda:0`. GPU workers use `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and no disk shader cache. GPU virtual address space is capped at 64 TiB for unbacked CUDA reservations. The 4 GiB data and monitored aggregate RSS limits, CPU and wall deadlines remain unchanged.

## Arithmetic and resource contract

The worker checks the stage commitment before loading weights. The default CPU FP32 `Hello` acknowledgement remains the original 16-byte echo. Other profiles return the first 16 bytes of `BLAKE3(commitment || ASCII(arith_class_id))`. Rust checks both replies against the selected dtype and backend, and requires the same class from both workers. `arith_class_id` is `cpu-<dtype>` or `cuda-sm<major><minor>-<dtype>` (for example `cuda-sm89-bf16`). This label selects a local [verification profile](pu-verify.md); it does not replace the verifier's full class digest or authorize a tolerance.

Projection weights, SDPA inputs and growing KV rows use the selected dtype. RMSNorm, residuals, rotary angles, expert selection and softmax stay FP32. Positions remain int32 and anchors remain 32-byte BLAKE3 digests. CUDA disables TF32 and cuDNN benchmarking and requires deterministic algorithms. Both IPC boundaries and client logits stay FP32. A nonfinite result aborts the assignment before any activation is returned.

The [closed decoder and manifest layout rules](pu-ipc.md#what-the-workers-compute) still apply. Expanded weight bytes are charged separately from MXFP4/MXFP8 storage or placement estimates. Cache admission accounts for growing rows and fixed bytes. The worker reserves the full logical capacity and backs KV in pages of up to 128 positions. Rewind releases discarded pages without copying accepted rows. Only the accepted prefix of the last page is readable. Free, cancellation and terminal failures release the session. CUDA also empties unused allocator blocks. Before materializing a cut the worker checks descriptors, byte counts, identity, cursor, anchor, reservation, attention size and CUDA workspace budget.

## Verify

```sh
cargo test -p pu-sandbox -p pu-supervisor
pytest -q -rs python/pu_worker/tests/test_gpu_and_dtype.py
```

The CPU suite runs all three dtypes against a local FP32 HF checkpoint. It measures absolute, relative L2, cosine and same-rank top-32 errors, requires identical greedy IDs and checks bit-exact replay. CUDA hosts also run BF16 and FP16 two-process inference against a CUDA reference and check actual allocator usage after free and cancellation. CPU-only hosts report the hardware tests as skipped.

# CUDA and mixed-precision stage workers

[Local split inference](pu-ipc.md) defaults to `cpu-fp32`. The donor selects one device and arithmetic profile for both stages. Model metadata and PU01 messages cannot change either setting. This is [Tier 0](../../INVARIANTS.md), not attested execution.

## Run

Build `cargo build -p pu-supervisor -p pu-shards`. Use the [local worker environment](pu-ipc.md#4-quick-start-and-real-usage) with a CUDA-enabled PyTorch wheel for GPU execution. Install the NVIDIA driver and create its device nodes **before** launching the supervisor. GPU access requires Landlock ABI 5 or newer and a delegated cgroup v2 subtree with the memory controller enabled. The launcher must be able to create worker subgroups, set `memory.max` and `memory.oom.group`, and join `cgroup.procs`. It does not change the parent limits or enable controllers.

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

- `N` is the decimal **Linux device minor** (0–63) in `/dev/nvidiaN`, not a CUDA ordinal. The Python API also accepts `cuda` for `cuda:0`. The supervisor reads `Device Minor` and `GPU UUID` from host procfs `/proc/driver/nvidia/gpus/*/information`. It requires an unambiguous full UUID and pins it across the probe and both launches. The workers get no access to this inventory. They require exactly one visible CUDA device with that UUID before setting the allocator limit.
- CUDA requires a per-worker limit from 67,108,864 bytes through the device's total VRAM. CPU rejects any explicit VRAM argument. Missing nodes, invalid limits, unsupported flags, driver errors and mismatched worker profiles produce no readiness line. There is no CPU retry.
- Native workers require `GpuPolicy::Disabled`. Only the managed Python runtime enforces the VRAM cap. With valid device nodes, `GpuPolicy::Nvidia` and `python: None` return `InvalidPolicy` before scratch creation or launch. Missing or invalid nodes return `GpuUnavailable`.
- `GpuPolicy::Disabled` grants no GPU access. `GpuPolicy::Nvidia` checks device types before spawning and rechecks pinned inodes and device numbers when constructing Landlock rules. Only the selected card, control node and present UVM/tools/modeset devices get device I/O. UVM and UVM tools must use minors 0 and 1 of the same `nvidia-uvm` character major from host procfs `/proc/devices`. A missing or ambiguous registration rejects present UVM nodes. Capability files, driver parameters and CUDA libraries are read-only. The GPU filter admits NVIDIA RM/UVM ioctls and event notification, not networking, post-launch execution or unrestricted `ioctl`. See [donor isolation](../../SECURITY.md#3-donor-host-isolation-inv-7).
- The launcher replaces the environment, sets `CUDA_VISIBLE_DEVICES` to the pinned `GPU-…` UUID and passes logical `cuda:0`. GPU workers use `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `CUBLASLT_WORKSPACE_SIZE=4096` (KiB), `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and no disk shader cache. GPU launch requires a finite kernel `memory.max` readback of at most 4 GiB per worker. The child joins that group before receiving a 64 TiB address-space limit for unbacked CUDA reservations. The 4 GiB data and monitored aggregate RSS limits, CPU and wall deadlines remain unchanged. CPU keeps its 4 GiB address-space limit with or without delegation.
- Before either stage starts, the supervisor runs a [shard-free probe](../../python/pu_worker/probe.py) with the same sandbox, interpreter, CUDA mask, dtype and allocator cap. It has 30 CPU seconds and a 30-second wall deadline. It must initialize PyTorch, run and synchronize a matrix product on the selected GPU, return a class-bound `Hello` and exit successfully. The supervisor reaps the probe before launching stage A. Both stages repeat runtime admission and must match the probed class.

### Delegate the memory controller

Use a private cgroup v2 domain visible under `/sys/fs/cgroup`. Put the supervisor in its `pu-supervisor` leaf. Leave the domain itself empty and enable `memory` in its `cgroup.subtree_control`. Workers are siblings of the leaf, named `pu-<supervisor-pid>-<sequence>`. The donor needs permission to create and remove these groups and write `cgroup.procs` in both the common parent and the destination. `memory.max` on the supervisor leaf alone is insufficient. The launcher never searches arbitrary ancestors or enables controllers. The real hierarchy root may also distribute memory directly.

For example, enter a fresh delegated user scope with `systemd-run --user --scope -p Delegate=yes bash --noprofile --norc`. From that shell, with no other jobs in the scope:

```sh
set -eu
rel=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
test -n "$rel" && test "$rel" != / || exit 1
domain=/sys/fs/cgroup$rel
mkdir "$domain/pu-supervisor"
echo "$$" > "$domain/pu-supervisor/cgroup.procs"
echo +memory > "$domain/cgroup.subtree_control"
cargo test -p pu-sandbox --lib delegated_gpu_launch_and_cleanup -- --ignored
pytest -q -rs python/pu_worker/tests/test_gpu_and_dtype.py
```

Run the client in this same shell. The Rust delegation test uses the real memory controller, GPU launch limits and a harmless character node; it needs no NVIDIA card. It verifies the child's membership, `memory.max`, `RLIMIT_AS`, supervisor placement and group removal. The CUDA split tests additionally check both workers' masks and cgroup teardown.

## Arithmetic and resource contract

The worker checks the stage commitment before loading weights. The default CPU FP32 `Hello` acknowledgement remains the original 16-byte echo. Other profiles return the first 16 bytes of `BLAKE3(commitment || ASCII(arith_class_id))`. Rust checks both replies against the selected dtype and backend, and requires the same class from both workers. `arith_class_id` is `cpu-<dtype>` or `cuda-sm<major><minor>-<dtype>` (for example `cuda-sm89-bf16`). This label selects a local [verification profile](pu-verify.md); it does not replace the verifier's full class digest or authorize a tolerance.

Projection weights, attention matmuls and growing KV rows use the selected dtype. RMSNorm, residuals, rotary angles, expert selection and softmax stay FP32. Positions remain int32 and anchors remain 32-byte BLAKE3 digests. CUDA disables TF32 and cuDNN benchmarking and requires deterministic algorithms. Both IPC boundaries and client logits stay FP32. A nonfinite result aborts the assignment before any activation is returned.

The [closed decoder and manifest layout rules](pu-ipc.md#what-the-workers-compute) still apply. Expanded weight bytes are charged separately from MXFP4/MXFP8 storage or placement estimates. Cache admission accounts for growing rows and fixed bytes. The worker reserves the full logical capacity and backs KV in pages of up to 128 positions. Rewind releases discarded pages without copying accepted rows. Only the accepted prefix of the last page is readable. Free, cancellation and terminal failures release the session. CUDA also empties unused allocator blocks. Before materializing a cut the worker checks descriptors, byte counts, identity, cursor, anchor, reservation, attention size and CUDA workspace budget.

CPU uses PyTorch SDPA. CUDA uses [two explicit batched matmuls](../../python/pu_worker/model.py) and FP32 softmax. Query groups share each KV head without expanding the prefix. Preflight charges the full reserved pages plus five FP32 prefix vectors per cached head and position (concatenated K/V, packed K/V, scaled K), 16 bytes per attention score, position scratch, projections, routing, allocator rounding and 36 MiB for the two BLAS workspaces. No automatic SDPA fallback can introduce uncharged full-prefix upcasts. The CUDA long-decode test compares peak allocated bytes to this bound.

## Verify

```sh
cargo test -p pu-sandbox -p pu-supervisor
pytest -q -rs python/pu_worker/tests/test_gpu_and_dtype.py
```

The CPU suite runs all three dtypes against a local FP32 HF checkpoint. CUDA hosts run BF16 and FP16 two-process inference against a CUDA FP32 reference. The tests inspect both workers' kernel limits, require identical greedy IDs at every position and check bit-exact rewind. A separate CUDA worker test measures allocator usage after free and cancellation. CPU-only hosts report the hardware tests as skipped.

### Reproduce the precision pins

The command above builds the [offline verifier bridge](../../crates/pu-supervisor/examples/precision.rs). The [calibration fixture](../../python/pu_worker/tests/precision.py) uses `llama_store` (seed 1729, cut 2), four 14-token sequences from CPU `torch.randint` (seed 2601), six-token prefills and eight teacher-forced steps per sequence. It pairs the split pre-norm boundary and dense logits with full-prefix HF results. `pu-verify` projects the FP32 boundaries and fits `CalibEntryV1` on those 36 pairs with a 1.5 safety margin, including rank loss. Split and HF kernels use distinct ABI IDs 1 and 2. CUDA classes use `Custom(0x8000 | sm)` and flag 1 for deterministic split execution.

Each run freezes the class-pair entry before launching fresh workers for the held-out greedy prompt. `ToleranceVerifier` checks absolute error, relative L2, cosine loss, same-rank top-32 overlap and JL error. CPU results must also pass the [checked-in pins](../../python/pu_worker/tests/precision_pins.json) generated by `calibrate` with PyTorch 2.16.0+cpu and Transformers 5.27.1. The five limits follow `CalibEntryV1` field order. The entry hash binds all five to both classes. No test profile changes production verifier defaults.

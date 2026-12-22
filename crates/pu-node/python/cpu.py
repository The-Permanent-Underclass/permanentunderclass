"""Shared CPU kernel contract, initialized before importing the model."""
import json
import os

# Sandboxes cannot rely on host CPU discovery. Default the client to the
# same portable profile; any local override must still match the actual worker.
os.environ.setdefault('ATEN_CPU_CAPABILITY', 'default')
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_CBWR='COMPATIBLE')

from blake3 import blake3
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.mkldnn.enabled = False


def profile():
    # Query ATen after initialization, not the requested environment override.
    # Include build/BLAS and actual FP32 kernel outputs: vector math and GEMV
    # can dispatch independently even on machines with the same ATen ISA.
    runtime = [os.uname().machine, torch.__version__, torch.__config__.show(),
               torch.backends.cpu.get_cpu_capability(), torch.get_num_threads(),
               torch.get_num_interop_threads(), torch.backends.mkldnn.enabled,
               torch.are_deterministic_algorithms_enabled(),
               torch.get_float32_matmul_precision(), os.environ['MKL_CBWR']]
    digest = blake3(derive_key_context='pu-node CPU kernels v1')
    digest.update(json.dumps(runtime, separators=(',', ':')).encode('utf-8'))
    x = torch.arange(67, dtype=torch.float32) / 13 - 2
    matrix = torch.arange(37 * x.numel(), dtype=x.dtype).view(37, -1) / 71
    for result in (x.sin(), x.cos(), torch.nn.functional.silu(x), x.softmax(0),
                   x * torch.rsqrt(x.square().mean()), torch.mv(matrix.sin(), x)):
        digest.update(result.numpy().tobytes())
    return digest.digest(16)

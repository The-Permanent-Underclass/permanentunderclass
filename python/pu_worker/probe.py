"""One sandboxed CUDA readiness exchange. No worker, weights or session."""

import os
from pathlib import Path
import sys

if __name__ == '__main__':
    os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    sys.path.extend((str(Path(__file__).parent), sys.argv[1]))
    import wire as w
    from execution import parse_execution
else:
    from . import wire as w
    from .execution import parse_execution

from blake3 import blake3
import torch


@torch.inference_mode()
def check_cuda(execution):
    if execution.device != 'cuda:0':  # CUDA_VISIBLE_DEVICES remaps the selected card
        raise ValueError
    profile = execution.initialize()
    # Enumeration alone can succeed even when the context, allocator or
    # selected precision's kernels cannot run under the device policy.
    x = torch.ones((16, 16), device=execution.device, dtype=execution.torch_dtype)
    result = x @ x
    if not result.is_cuda or not (result == 16).all().item():
        raise RuntimeError('ERR_GPU_UNAVAILABLE')
    torch.cuda.synchronize(0)
    return profile


def probe(reader, writer, execution):
    if w.OP.unpack(w.read_exact(reader, w.OP.size)) != (w.OPSET_VERSION, 1):
        raise ValueError
    nonce = b'pu-cuda-probe-v1'
    if w.read_exact(reader, w.HEADER.size + len(nonce)) != w.encode(w.Frame(w.HELLO, value=nonce)):
        raise ValueError
    profile = check_cuda(execution)
    ack = blake3(nonce + profile.encode('ascii')).digest(16)
    writer.write(w.encode(w.Frame(w.HELLO, value=ack)))
    writer.flush()


if __name__ == '__main__':
    try:
        with open(0, 'wb', closefd=False) as output:
            probe(sys.stdin.buffer, output, parse_execution(sys.argv[2:], sandboxed=True))
    except (EOFError, ValueError, RuntimeError, OSError, IndexError, MemoryError):
        sys.exit('ERR_GPU_UNAVAILABLE')

"""Local execution policy. Never selected by a PU01 request or HF metadata."""

from dataclasses import dataclass
import os
import re

import torch

MIN_VRAM_BYTES = 64 << 20
DTYPES = {'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16}


def vram_fraction(limit, total):
    if (type(limit) is not int or type(total) is not int
            or not MIN_VRAM_BYTES <= limit <= total < 2**64):
        raise ValueError('ERR_VRAM_LIMIT')
    return limit / total


def parse_execution(args, *, sandboxed=False):
    values = {}
    for i in range(0, len(args), 2):
        flag = args[i]
        if flag not in ('--device', '--dtype', '--vram-limit-bytes') or i + 1 == len(args):
            raise ValueError
        key = flag[2:].replace('-', '_')
        value = args[i + 1]
        if key in values:
            raise ValueError
        if key == 'vram_limit_bytes':
            if not value.isascii() or not value.isdecimal():
                raise ValueError
            value = int(value)
        values[key] = value
    if sandboxed and values.get('device', 'cpu') != 'cpu':
        # Only the sandbox constructs this environment. An empty, partial or
        # ordinal mask must never authorize a worker or the readiness probe.
        values['expected_uuid'] = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    return Execution(**values)


@dataclass(frozen=True)
class Execution:
    device: str = 'cpu'
    dtype: str = 'fp32'
    vram_limit_bytes: int | None = None
    expected_uuid: str | None = None

    def __post_init__(self):
        if type(self.dtype) is not str or self.dtype not in DTYPES or type(self.device) is not str:
            raise ValueError('ERR_EXECUTION')
        if self.device == 'cpu':
            if self.vram_limit_bytes is not None:
                raise ValueError('ERR_VRAM_LIMIT')
            return
        if self.device == 'cuda':
            object.__setattr__(self, 'device', 'cuda:0')
        if (not re.fullmatch(r'cuda:(0|[1-9][0-9]?)', self.device)
                or int(self.device[5:]) >= 64):
            raise ValueError('ERR_DEVICE')
        if type(self.vram_limit_bytes) is not int or not MIN_VRAM_BYTES <= self.vram_limit_bytes < 2**64:
            raise ValueError('ERR_VRAM_LIMIT')

    @property
    def torch_dtype(self):
        return DTYPES[self.dtype]

    def arguments(self):
        args = ['--device', self.device, '--dtype', self.dtype]
        if self.vram_limit_bytes is not None:
            args += ['--vram-limit-bytes', str(self.vram_limit_bytes)]
        return args

    def initialize(self):
        """Worker only. Install allocator limits before transferring any weights."""
        if self.device == 'cpu':
            return f'cpu-{self.dtype}'
        if self.expected_uuid is not None and (self.device != 'cuda:0' or not re.fullmatch(
                r'GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', self.expected_uuid)):
            raise ValueError('ERR_GPU_UNAVAILABLE')
        idx = int(self.device[5:])
        if not torch.cuda.is_available() or idx >= torch.cuda.device_count():
            raise RuntimeError('ERR_GPU_UNAVAILABLE')
        props = torch.cuda.get_device_properties(idx)
        if self.expected_uuid is not None:
            actual = str(getattr(props, 'uuid', '')).removeprefix('GPU-').lower()
            if torch.cuda.device_count() != 1 or actual != self.expected_uuid[4:]:
                raise RuntimeError('ERR_GPU_UNAVAILABLE')
        fraction = vram_fraction(self.vram_limit_bytes, props.total_memory)
        torch.cuda.set_device(idx)
        torch.cuda.set_per_process_memory_fraction(fraction, device=idx)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=False)
        return f'cuda-sm{props.major}{props.minor}-{self.dtype}'

    def accepts_class(self, profile):
        if self.device == 'cpu':
            return profile == f'cpu-{self.dtype}'
        return re.fullmatch(r'cuda-sm[1-9][0-9]{1,2}-' + self.dtype, profile) is not None

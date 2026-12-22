"""Little-endian PU01 subset shared by the two local Python endpoints."""

from dataclasses import dataclass
from math import prod
from struct import Struct, pack, unpack_from
import sys
import time

import torch

OPSET_VERSION = 1
LOAD, RESERVE, FORWARD, REWIND, FREE = 2, 3, 4, 7, 8
HELLO, KV, REQUEST, RESPONSE, CANCEL, ERROR = 1, 2, 3, 4, 7, 10
REQUEST_TYPES = {LOAD: HELLO, RESERVE: KV, FORWARD: REQUEST, REWIND: KV, FREE: CANCEL}
ERR_UNSUPPORTED_OP, ERR_INVALID, ERR_STALE, ERR_CAP, ERR_ATTEMPT = range(1, 6)
HEADER = Struct('<4sHHI')
OP = Struct('<HH')
META = Struct('<16sQIHIQ')
DESC = Struct('<BB2x4I16xII')
FIXED = {HELLO: 16, KV: META.size + 4, CANCEL: META.size, ERROR: 2}
CUT_PREFIX = META.size + 33 + 2 * 48
MAX_PAYLOAD = 1 << 26
MAX_SCORES = 1 << 25
MAX_NONCES = 4096
MAX_GENERATION = (1 << 32) - 1


class InvalidFrame(ValueError):
    pass


def read_exact(reader, count):
    data = reader.read(count)
    if len(data) != count:
        raise EOFError
    return data


def now_ms():
    return time.time_ns() // 1_000_000


@dataclass(frozen=True)
class Meta:
    nonce: bytes
    attempt_id: int
    generation: int
    stage_id: int
    seq_pos: int
    deadline_ms: int

    def encode(self):
        if len(self.nonce) != 16:
            raise InvalidFrame
        return META.pack(self.nonce, self.attempt_id, self.generation,
                         self.stage_id, self.seq_pos, self.deadline_ms)


@dataclass
class Frame:
    kind: int
    meta: Meta | None = None
    value: int | bytes = 0
    hidden: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    anchor: bytes = bytes(32)


def descriptor(tag, shape):
    count = prod(shape) * 4
    if min(shape) <= 0 or count > MAX_PAYLOAD:
        raise InvalidFrame
    raw = DESC.pack(tag, len(shape), *shape, *([0] * (4 - len(shape))), count, 0)
    crc = 0xffffffff
    for byte in raw:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82f63b78 if crc & 1 else 0)
    return raw + pack('<I', crc ^ 0xffffffff)


def fits_cut(batch, length, width):
    return (min(batch, length, width) > 0
            and batch * length * (width + 1) * 4 + CUT_PREFIX <= MAX_PAYLOAD)


def _cut_layout(batch, length, width):
    if sys.byteorder != 'little' or not fits_cut(batch, length, width):
        raise InvalidFrame
    return descriptor(2, (batch, length, width)) + descriptor(3, (batch, length))


def encode(frame):
    kind = frame.kind
    if kind == ERROR:
        body = pack('<H', frame.value)
    elif kind == HELLO:
        body = frame.value
    elif kind in (CANCEL, KV):
        body = frame.meta.encode()
        if kind == KV:
            body += pack('<I', frame.value)
    elif kind in (REQUEST, RESPONSE):
        h, p = frame.hidden, frame.positions
        if (h.ndim != 3 or p.shape != h.shape[:2] or h.dtype != torch.float32
                or p.dtype != torch.int32 or len(frame.anchor) != 32):
            raise InvalidFrame
        layout = _cut_layout(*h.shape)
        body = b''.join((frame.meta.encode(), b'\0', frame.anchor, layout,
                         h.detach().numpy().tobytes(), p.numpy().tobytes()))
    else:
        raise InvalidFrame
    if kind in FIXED and len(body) != FIXED[kind]:
        raise InvalidFrame
    return HEADER.pack(b'PU01', 1, kind, len(body)) + body


def receive(reader, *, expected=None, admit_cut=None):
    magic, version, kind, size = HEADER.unpack(read_exact(reader, HEADER.size))
    if magic != b'PU01' or version != 1:
        raise InvalidFrame
    if kind in FIXED:
        if size != FIXED[kind]:
            raise InvalidFrame
        body = read_exact(reader, size)
        if kind == ERROR:
            return Frame(kind, value=unpack_from('<H', body)[0])
        if kind == HELLO:
            return Frame(kind, value=body)
        meta = Meta(*META.unpack_from(body))
        return Frame(kind, meta, unpack_from('<I', body, META.size)[0] if kind == KV else 0)
    if kind not in (REQUEST, RESPONSE) or not CUT_PREFIX <= size <= MAX_PAYLOAD:
        raise InvalidFrame
    meta = Meta(*META.unpack(read_exact(reader, META.size)))
    if read_exact(reader, 1) != b'\0':  # no logits, tokens or extra tensors
        raise InvalidFrame
    anchor = read_exact(reader, 32)
    layout = read_exact(reader, 96)
    b, n, w = unpack_from('<3I', layout, 4)
    if layout != _cut_layout(b, n, w) or size != CUT_PREFIX + b * n * (w + 1) * 4:
        raise InvalidFrame
    if expected is not None and (kind != RESPONSE or expected.kind != REQUEST
                                 or meta != expected.meta or meta.deadline_ms <= now_ms()
                                 or expected.hidden.shape != (b, n, w)):
        raise InvalidFrame
    if admit_cut is not None and not admit_cut(kind, meta, anchor, b, n, w):
        raise InvalidFrame
    # A truncated position array must not materialize even the hidden tensor.
    payload = bytearray(read_exact(reader, size - CUT_PREFIX))
    h = torch.frombuffer(payload, dtype=torch.float32, count=b*n*w)
    p = torch.frombuffer(payload, dtype=torch.int32, offset=b*n*w*4)
    return Frame(kind, meta, hidden=h.view(b, n, w), positions=p.view(b, n), anchor=anchor)

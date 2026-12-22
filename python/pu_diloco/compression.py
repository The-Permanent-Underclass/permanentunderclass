"""Typed, zero-pickle binary compression for DiLoCo outer pseudo-gradients.

Supports deterministic:
  - ``fp16``: IEEE 754 float16 little-endian wire encoding.
  - ``int8``: block-32 symmetric INT8 quantization with float32 per-block scales.

All deserialization validates magic, version, codec, tensor count, dimensions,
and remaining payload byte bounds BEFORE allocating tensor memory (INV-7, S2).
"""

from __future__ import annotations

import ctypes
import math
import struct
import sys
from dataclasses import dataclass

import torch

from pu_diloco.hash_utils import blake3_hex
from pu_diloco.spec import MalformedDeltaError, ValidationError


def _tensor_to_le_bytes(t: torch.Tensor) -> bytes:
    """Convert a 1D CPU tensor to raw little-endian bytes without requiring numpy."""
    t_c = t.detach().cpu().contiguous()
    nbytes = t_c.numel() * t_c.element_size()
    raw = ctypes.string_at(t_c.data_ptr(), nbytes) if nbytes > 0 else b""
    if sys.byteorder == "big" and t_c.element_size() > 1:
        es = t_c.element_size()
        swapped = bytearray(nbytes)
        for i in range(0, nbytes, es):
            swapped[i : i + es] = raw[i : i + es][::-1]
        return bytes(swapped)
    return raw


def _le_bytes_to_tensor(raw: bytes, dtype: torch.dtype) -> torch.Tensor:
    """Convert raw little-endian bytes to a 1D CPU tensor without requiring numpy."""
    buf = bytearray(raw)
    es = torch.tensor([], dtype=dtype).element_size()
    if sys.byteorder == "big" and es > 1:
        for i in range(0, len(buf), es):
            buf[i : i + es] = buf[i : i + es][::-1]
    return torch.frombuffer(buf, dtype=dtype).clone()

WIRE_MAGIC = b"PUCG"
WIRE_VERSION = 1
CODEC_FP16 = 1
CODEC_INT8_BLK32 = 2
INT8_BLOCK_SIZE = 32

HEADER_FMT = "<4sHBBII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 16 bytes

MAX_WIRE_BYTES = 256 * 1024 * 1024  # 256 MiB hard wire ceiling
MAX_TENSORS = 4096
MAX_NAME_BYTES = 256
MAX_NDIM = 8
MAX_TENSOR_ELEMENTS = 64 * 1024 * 1024

_CODEC_NAME_TO_ID = {
    "fp16": CODEC_FP16,
    "int8": CODEC_INT8_BLK32,
}
_CODEC_ID_TO_NAME = {
    CODEC_FP16: "fp16",
    CODEC_INT8_BLK32: "int8",
}


@dataclass(frozen=True)
class CompressedDelta:
    """Immutable content-addressed compressed pseudo-gradient wire packet."""

    codec: str
    wire_bytes: bytes
    digest: str
    num_tensors: int

    @property
    def byte_size(self) -> int:
        return len(self.wire_bytes)

    @classmethod
    def from_wire_bytes(cls, wire_bytes: bytes) -> CompressedDelta:
        """Validate header/bounds on untrusted wire bytes and wrap as CompressedDelta."""
        codec_id, _block_size, num_tensors, _payload_len = _parse_and_validate_header(wire_bytes)
        return cls(
            codec=_CODEC_ID_TO_NAME[codec_id],
            wire_bytes=bytes(wire_bytes),
            digest=blake3_hex(wire_bytes),
            num_tensors=num_tensors,
        )


def _parse_and_validate_header(wire_bytes: bytes) -> tuple[int, int, int, int]:
    if not isinstance(wire_bytes, (bytes, bytearray, memoryview)):
        raise MalformedDeltaError("wire_bytes must be a bytes-like object")
    total_len = len(wire_bytes)
    if total_len < HEADER_SIZE:
        raise MalformedDeltaError(
            f"Truncated CompressedDelta header: {total_len} < {HEADER_SIZE} bytes"
        )
    if total_len > MAX_WIRE_BYTES:
        raise MalformedDeltaError(
            f"CompressedDelta exceeds MAX_WIRE_BYTES ({total_len} > {MAX_WIRE_BYTES})"
        )
    magic, version, codec_id, block_size, num_tensors, payload_len = struct.unpack_from(
        HEADER_FMT, wire_bytes, 0
    )
    if magic != WIRE_MAGIC:
        raise MalformedDeltaError(f"Invalid CompressedDelta magic: {magic!r}")
    if version != WIRE_VERSION:
        raise MalformedDeltaError(f"Unsupported CompressedDelta version: {version}")
    if codec_id not in _CODEC_ID_TO_NAME:
        raise MalformedDeltaError(f"Unknown codec_id: {codec_id}")
    if codec_id == CODEC_FP16 and block_size != 0:
        raise MalformedDeltaError(f"FP16 codec requires block_size=0, got {block_size}")
    if codec_id == CODEC_INT8_BLK32 and block_size != INT8_BLOCK_SIZE:
        raise MalformedDeltaError(
            f"INT8 codec requires block_size={INT8_BLOCK_SIZE}, got {block_size}"
        )
    if num_tensors == 0 or num_tensors > MAX_TENSORS:
        raise MalformedDeltaError(
            f"num_tensors out of bounds [1, {MAX_TENSORS}]: {num_tensors}"
        )
    if payload_len != total_len - HEADER_SIZE:
        raise MalformedDeltaError(
            f"Header payload_len ({payload_len}) does not match actual remaining bytes "
            f"({total_len - HEADER_SIZE})"
        )
    return codec_id, block_size, num_tensors, payload_len


def _quantize_int8_block32(flat: torch.Tensor) -> tuple[bytes, bytes]:
    """Symmetric block-32 INT8 quantization returning (scales_f32_le, quants_i8)."""
    numel = flat.numel()
    num_blocks = (numel + INT8_BLOCK_SIZE - 1) // INT8_BLOCK_SIZE
    padded_len = num_blocks * INT8_BLOCK_SIZE
    if padded_len > numel:
        padded = torch.zeros(padded_len, dtype=torch.float32)
        padded[:numel] = flat
    else:
        padded = flat

    blocks = padded.view(num_blocks, INT8_BLOCK_SIZE)
    abs_blocks = blocks.abs()
    # Handle any NaN/Inf cleanly when allow_nonfinite=True is used for Byzantine fault tests
    has_nan = torch.isnan(blocks).any(dim=1)
    has_inf = torch.isinf(blocks).any(dim=1)
    max_abs = abs_blocks.max(dim=1).values
    scales = max_abs / 127.0

    safe_scales = torch.where(
        (scales == 0.0) | has_nan | has_inf,
        torch.ones_like(scales),
        scales,
    )
    normalized = blocks / safe_scales.unsqueeze(1)
    # Zero out non-finite or zero-scale blocks before casting to int8
    zero_or_bad = (scales == 0.0) | has_nan | has_inf
    normalized = torch.where(zero_or_bad.unsqueeze(1), torch.zeros_like(normalized), normalized)
    quants = torch.round(normalized).clamp(-127.0, 127.0).to(torch.int8)

    # Preserve non-finite markers in scales & unit quant so aggregator catches them on dequantize
    if has_nan.any():
        scales = torch.where(has_nan, torch.full_like(scales, float("nan")), scales)
        quants = torch.where(has_nan.unsqueeze(1), torch.ones_like(quants), quants)
    if has_inf.any():
        scales = torch.where(has_inf & ~has_nan, torch.full_like(scales, float("inf")), scales)
        quants = torch.where((has_inf & ~has_nan).unsqueeze(1), torch.ones_like(quants), quants)

    scales_bytes = _tensor_to_le_bytes(scales.to(torch.float32))
    quants_bytes = _tensor_to_le_bytes(quants.view(-1)[:numel].to(torch.int8))
    return scales_bytes, quants_bytes


def compress_delta(
    delta: dict[str, torch.Tensor],
    codec: str = "fp16",
    *,
    allow_nonfinite: bool = False,
) -> CompressedDelta:
    """Deterministically serialize and compress pseudo-gradient tensors to typed binary wire bytes."""
    if codec not in _CODEC_NAME_TO_ID:
        raise ValidationError(f"Unsupported compression codec {codec!r}")
    if not delta:
        raise ValidationError("Cannot compress empty pseudo-gradient dictionary")
    if len(delta) > MAX_TENSORS:
        raise ValidationError(f"Too many tensors ({len(delta)} > {MAX_TENSORS})")

    codec_id = _CODEC_NAME_TO_ID[codec]
    block_size = 0 if codec_id == CODEC_FP16 else INT8_BLOCK_SIZE
    sorted_names = sorted(delta.keys())

    payload = bytearray()
    for name in sorted_names:
        name_bytes = name.encode("utf-8")
        if not name_bytes or len(name_bytes) > MAX_NAME_BYTES:
            raise ValidationError(f"Invalid tensor name length for {name!r}")
        tensor = delta[name].detach().cpu().to(torch.float32).contiguous()
        if not allow_nonfinite and not bool(torch.isfinite(tensor).all().item()):
            raise ValidationError(f"Non-finite value in tensor {name!r}")
        if tensor.ndim > MAX_NDIM:
            raise ValidationError(f"Tensor {name!r} ndim {tensor.ndim} > {MAX_NDIM}")
        numel = tensor.numel()
        if numel <= 0 or numel > MAX_TENSOR_ELEMENTS:
            raise ValidationError(f"Tensor {name!r} numel {numel} out of bounds")

        payload.extend(struct.pack("<H", len(name_bytes)))
        payload.extend(name_bytes)
        payload.extend(struct.pack("<B", tensor.ndim))
        for dim in tensor.shape:
            payload.extend(struct.pack("<I", int(dim)))

        flat = tensor.view(-1)
        if codec_id == CODEC_FP16:
            fp16_bytes = _tensor_to_le_bytes(flat.to(torch.float16))
            payload.extend(fp16_bytes)
        else:
            scales_bytes, quants_bytes = _quantize_int8_block32(flat)
            payload.extend(scales_bytes)
            payload.extend(quants_bytes)

    if HEADER_SIZE + len(payload) > MAX_WIRE_BYTES:
        raise MalformedDeltaError("Serialized CompressedDelta exceeds MAX_WIRE_BYTES")

    header = struct.pack(
        HEADER_FMT,
        WIRE_MAGIC,
        WIRE_VERSION,
        codec_id,
        block_size,
        len(sorted_names),
        len(payload),
    )
    wire_bytes = header + bytes(payload)
    return CompressedDelta(
        codec=codec,
        wire_bytes=wire_bytes,
        digest=blake3_hex(wire_bytes),
        num_tensors=len(sorted_names),
    )


def decompress_delta(compressed: CompressedDelta | bytes) -> dict[str, torch.Tensor]:
    """Decode and dequantize a typed binary CompressedDelta with header-first bounds validation."""
    wire_bytes = compressed.wire_bytes if isinstance(compressed, CompressedDelta) else compressed
    codec_id, block_size, num_tensors, _payload_len = _parse_and_validate_header(wire_bytes)

    total_len = len(wire_bytes)
    offset = HEADER_SIZE
    tensors: dict[str, torch.Tensor] = {}

    for _ in range(num_tensors):
        if offset + 2 > total_len:
            raise MalformedDeltaError("Truncated tensor name_len")
        (name_len,) = struct.unpack_from("<H", wire_bytes, offset)
        offset += 2
        if name_len == 0 or name_len > MAX_NAME_BYTES:
            raise MalformedDeltaError(f"Tensor name_len out of bounds: {name_len}")
        if offset + name_len + 1 > total_len:
            raise MalformedDeltaError("Truncated tensor name or ndim")
        try:
            name = wire_bytes[offset : offset + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MalformedDeltaError("Tensor name is not valid UTF-8") from exc
        offset += name_len
        if name in tensors:
            raise MalformedDeltaError(f"Duplicate tensor name {name!r} in CompressedDelta")

        (ndim,) = struct.unpack_from("<B", wire_bytes, offset)
        offset += 1
        if ndim > MAX_NDIM:
            raise MalformedDeltaError(f"Tensor {name!r} ndim {ndim} exceeds MAX_NDIM ({MAX_NDIM})")
        shape_bytes = ndim * 4
        if offset + shape_bytes > total_len:
            raise MalformedDeltaError(f"Truncated shape for tensor {name!r}")
        shape = struct.unpack_from(f"<{ndim}I", wire_bytes, offset)
        offset += shape_bytes

        numel = 1
        for dim in shape:
            if dim == 0:
                raise MalformedDeltaError(f"Zero dimension in shape {shape} for tensor {name!r}")
            numel *= dim
            if numel > MAX_TENSOR_ELEMENTS:
                raise MalformedDeltaError(
                    f"Tensor {name!r} element count exceeds MAX_TENSOR_ELEMENTS ({MAX_TENSOR_ELEMENTS})"
                )

        if codec_id == CODEC_FP16:
            data_bytes = numel * 2
            if offset + data_bytes > total_len:
                raise MalformedDeltaError(
                    f"Truncated FP16 payload for tensor {name!r}: need {data_bytes} bytes"
                )
            raw_slice = wire_bytes[offset : offset + data_bytes]
            offset += data_bytes
            # Safe typed deserialization (zero pickle)
            arr = _le_bytes_to_tensor(raw_slice, torch.float16)
            tensors[name] = arr.to(torch.float32).reshape(shape).clone()
        else:
            num_blocks = math.ceil(numel / block_size)
            scales_len = num_blocks * 4
            quants_len = numel
            if offset + scales_len + quants_len > total_len:
                raise MalformedDeltaError(
                    f"Truncated INT8 payload for tensor {name!r}: need {scales_len + quants_len} bytes"
                )
            scales_slice = wire_bytes[offset : offset + scales_len]
            offset += scales_len
            quants_slice = wire_bytes[offset : offset + quants_len]
            offset += quants_len

            scales = _le_bytes_to_tensor(scales_slice, torch.float32)
            quants = _le_bytes_to_tensor(quants_slice, torch.int8).to(torch.float32)
            block_indices = torch.arange(numel, dtype=torch.long) // block_size
            dequant = (quants * scales[block_indices]).reshape(shape).clone()
            tensors[name] = dequant

    if offset != total_len:
        raise MalformedDeltaError(
            f"Trailing unparsed bytes in CompressedDelta: {total_len - offset} bytes"
        )

    return tensors

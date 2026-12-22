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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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


def validate_wire_buffer(
    raw: Any,
    *,
    max_wire_bytes: int = MAX_WIRE_BYTES,
    min_wire_bytes: int = 0,
) -> tuple[bytes | bytearray | memoryview, int]:
    """Validate an untrusted wire buffer's layout and true byte length BEFORE copying.

    Accepts ``bytes``, ``bytearray``, or a 1D C-contiguous single-byte (``format == 'B'``,
    ``itemsize == 1``) ``memoryview``. Rejects multidimensional, strided/non-contiguous,
    multi-byte, or released views without copying any payload bytes (INV-7, S2).
    """
    if isinstance(max_wire_bytes, bool) or not isinstance(max_wire_bytes, int) or max_wire_bytes < 0:
        raise ValidationError(
            f"max_wire_bytes must be a non-negative integer, got {max_wire_bytes!r}"
        )
    if isinstance(min_wire_bytes, bool) or not isinstance(min_wire_bytes, int) or min_wire_bytes < 0:
        raise ValidationError(
            f"min_wire_bytes must be a non-negative integer, got {min_wire_bytes!r}"
        )

    # Subclass overrides of __len__ or __bytes__ must not control admission.
    if type(raw) in (bytes, bytearray):
        nbytes = len(raw)
        buf: bytes | bytearray | memoryview = raw
    elif isinstance(raw, memoryview):
        try:
            ndim = raw.ndim
            itemsize = raw.itemsize
            fmt = raw.format
            c_contig = raw.c_contiguous
            nbytes = raw.nbytes
        except ValueError as exc:
            raise MalformedDeltaError(f"Invalid or released memoryview: {exc}") from exc
        if ndim != 1 or itemsize != 1 or fmt != "B" or not c_contig:
            raise MalformedDeltaError(
                f"unsupported_memoryview_layout:ndim={ndim},format={fmt!r},"
                f"itemsize={itemsize},c_contiguous={c_contig},nbytes={nbytes}"
            )
        buf = raw
    else:
        raise MalformedDeltaError("wire_bytes must be a bytes-like object")

    limit = min(MAX_WIRE_BYTES, max_wire_bytes)
    if nbytes > limit:
        raise MalformedDeltaError(f"wire_size_exceeded:{nbytes}>{limit}")
    if nbytes < min_wire_bytes:
        raise MalformedDeltaError(
            f"Truncated CompressedDelta header: {nbytes} < {min_wire_bytes} bytes"
        )
    return buf, nbytes


def copy_bounded_wire_bytes(
    raw: Any,
    *,
    max_wire_bytes: int = MAX_WIRE_BYTES,
    min_wire_bytes: int = HEADER_SIZE,
) -> bytes:
    """Bound-check layout and ``nbytes`` BEFORE copying into an immutable ``bytes`` snapshot."""
    buf, expected_nbytes = validate_wire_buffer(
        raw,
        max_wire_bytes=max_wire_bytes,
        min_wire_bytes=min_wire_bytes,
    )
    if type(buf) is bytes:
        return buf
    # Pin the export before copying so a concurrent resize cannot exceed the cap.
    try:
        with memoryview(buf) as view:
            if view.nbytes != expected_nbytes:
                raise MalformedDeltaError("wire_size_exceeded:buffer resized before snapshot")
            return view.tobytes()
    except ValueError as exc:
        raise MalformedDeltaError("Invalid or released wire buffer") from exc


@dataclass(frozen=True)
class PreflightInfo:
    """Bounded header and schema metadata verified before any tensor allocation."""

    codec: str
    num_tensors: int
    wire_bytes_len: int
    total_elements: int
    decoded_fp32_bytes: int
    tensor_shapes: tuple[tuple[str, tuple[int, ...]], ...]


@dataclass(frozen=True)
class CompressedDelta:
    """Immutable content-addressed compressed pseudo-gradient wire packet."""

    codec: str
    wire_bytes: bytes
    digest: str
    num_tensors: int

    def __post_init__(self) -> None:
        snapshot = copy_bounded_wire_bytes(
            self.wire_bytes,
            max_wire_bytes=MAX_WIRE_BYTES,
            min_wire_bytes=HEADER_SIZE,
        )
        object.__setattr__(self, "wire_bytes", snapshot)
        codec_id, _block_size, header_num_tensors, _payload_len = _parse_and_validate_header(snapshot)
        wire_codec = _CODEC_ID_TO_NAME[codec_id]
        if self.codec != wire_codec:
            raise MalformedDeltaError(
                f"codec_mismatch: wrapper codec {self.codec!r} conflicts with wire codec {wire_codec!r}"
            )
        if self.num_tensors != header_num_tensors:
            raise MalformedDeltaError(
                f"CompressedDelta num_tensors {self.num_tensors} conflicts with wire header {header_num_tensors}"
            )
        wire_digest = blake3_hex(snapshot)
        if self.digest != wire_digest:
            raise MalformedDeltaError(
                "CompressedDelta digest conflicts with BLAKE3 digest of wire_bytes"
            )

    @property
    def byte_size(self) -> int:
        return len(self.wire_bytes)

    @classmethod
    def from_wire_bytes(
        cls,
        wire_bytes: bytes | bytearray | memoryview,
        *,
        max_wire_bytes: int = MAX_WIRE_BYTES,
    ) -> CompressedDelta:
        """Validate header/bounds on untrusted wire bytes and wrap as immutable CompressedDelta."""
        snapshot = copy_bounded_wire_bytes(
            wire_bytes,
            max_wire_bytes=max_wire_bytes,
            min_wire_bytes=HEADER_SIZE,
        )
        codec_id, _block_size, num_tensors, _payload_len = _parse_and_validate_header(
            snapshot, max_wire_bytes=max_wire_bytes
        )
        return cls(
            codec=_CODEC_ID_TO_NAME[codec_id],
            wire_bytes=snapshot,
            digest=blake3_hex(snapshot),
            num_tensors=num_tensors,
        )


def _parse_and_validate_header(
    wire_bytes: bytes | bytearray | memoryview,
    *,
    max_wire_bytes: int = MAX_WIRE_BYTES,
) -> tuple[int, int, int, int]:
    buf, total_len = validate_wire_buffer(
        wire_bytes,
        max_wire_bytes=max_wire_bytes,
        min_wire_bytes=HEADER_SIZE,
    )
    magic, version, codec_id, block_size, num_tensors, payload_len = struct.unpack_from(
        HEADER_FMT, buf, 0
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


def compute_expected_wire_bytes(
    expected_shapes: Mapping[str, tuple[int, ...]],
    codec: str,
) -> int:
    """Compute exact wire byte size for a CompressedDelta matching ``expected_shapes`` and ``codec``."""
    if codec not in _CODEC_NAME_TO_ID:
        raise ValidationError(f"Unsupported compression codec {codec!r}")
    if not expected_shapes:
        raise ValidationError("expected_shapes must be non-empty")
    total = HEADER_SIZE
    for name, shape in expected_shapes.items():
        name_len = len(name.encode("utf-8"))
        numel = 1
        for dim in shape:
            numel *= int(dim)
        total += 2 + name_len + 1 + len(shape) * 4
        if codec == "fp16":
            total += numel * 2
        else:
            num_blocks = math.ceil(numel / INT8_BLOCK_SIZE)
            total += num_blocks * 4 + numel
    return total


def preflight_delta(
    wire_bytes: CompressedDelta | bytes | bytearray | memoryview,
    *,
    expected_codec: str | None = None,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
    max_wire_bytes: int = MAX_WIRE_BYTES,
    max_decoded_bytes: int | None = None,
) -> PreflightInfo:
    """Validate complete header, schema, shapes, and encoded/decoded byte bounds with zero tensor allocation."""
    raw_in = wire_bytes.wire_bytes if isinstance(wire_bytes, CompressedDelta) else wire_bytes
    raw, total_len = validate_wire_buffer(
        raw_in,
        max_wire_bytes=max_wire_bytes,
        min_wire_bytes=HEADER_SIZE,
    )
    codec_id, block_size, num_tensors, _payload_len = _parse_and_validate_header(
        raw, max_wire_bytes=max_wire_bytes
    )
    wire_codec = _CODEC_ID_TO_NAME[codec_id]
    if isinstance(wire_bytes, CompressedDelta):
        if wire_bytes.codec != wire_codec:
            raise MalformedDeltaError(
                f"codec_mismatch: wrapper codec {wire_bytes.codec!r} != wire codec {wire_codec!r}"
            )
        if wire_bytes.num_tensors != num_tensors:
            raise MalformedDeltaError(
                f"num_tensors mismatch: wrapper {wire_bytes.num_tensors} != wire {num_tensors}"
            )
    if expected_codec is not None and wire_codec != expected_codec:
        raise MalformedDeltaError(f"codec_mismatch:{wire_codec}!={expected_codec}")
    if expected_shapes is not None and num_tensors != len(expected_shapes):
        raise MalformedDeltaError(
            f"parameter_key_mismatch: expected {len(expected_shapes)} tensors, got {num_tensors}"
        )

    offset = HEADER_SIZE
    seen_names: set[str] = set()
    tensor_shapes: list[tuple[str, tuple[int, ...]]] = []
    total_elements = 0
    decoded_fp32_bytes = 0

    for _ in range(num_tensors):
        if offset + 2 > total_len:
            raise MalformedDeltaError("Truncated tensor name_len")
        (name_len,) = struct.unpack_from("<H", raw, offset)
        offset += 2
        if name_len == 0 or name_len > MAX_NAME_BYTES:
            raise MalformedDeltaError(f"Tensor name_len out of bounds: {name_len}")
        if offset + name_len + 1 > total_len:
            raise MalformedDeltaError("Truncated tensor name or ndim")
        try:
            name = bytes(raw[offset : offset + name_len]).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise MalformedDeltaError("Tensor name is not valid UTF-8") from exc
        offset += name_len
        if name in seen_names:
            raise MalformedDeltaError(f"Duplicate tensor name {name!r} in CompressedDelta")
        seen_names.add(name)

        if expected_shapes is not None and name not in expected_shapes:
            raise MalformedDeltaError(f"parameter_key_mismatch: unexpected tensor {name!r}")

        (ndim,) = struct.unpack_from("<B", raw, offset)
        offset += 1
        if ndim > MAX_NDIM:
            raise MalformedDeltaError(f"Tensor {name!r} ndim {ndim} exceeds MAX_NDIM ({MAX_NDIM})")
        shape_bytes = ndim * 4
        if offset + shape_bytes > total_len:
            raise MalformedDeltaError(f"Truncated shape for tensor {name!r}")
        shape = tuple(int(d) for d in struct.unpack_from(f"<{ndim}I", raw, offset))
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

        if expected_shapes is not None and shape != tuple(expected_shapes[name]):
            raise MalformedDeltaError(
                f"shape_mismatch: tensor {name!r} expected {tuple(expected_shapes[name])}, got {shape}"
            )

        total_elements += numel
        decoded_fp32_bytes += numel * 4
        if max_decoded_bytes is not None and decoded_fp32_bytes > max_decoded_bytes:
            raise MalformedDeltaError(
                f"Decoded size {decoded_fp32_bytes} exceeds max_decoded_bytes ({max_decoded_bytes})"
            )

        if codec_id == CODEC_FP16:
            entry_bytes = numel * 2
        else:
            num_blocks = math.ceil(numel / block_size)
            entry_bytes = num_blocks * 4 + numel

        if offset + entry_bytes > total_len:
            raise MalformedDeltaError(
                f"Truncated payload for tensor {name!r}: need {entry_bytes} bytes"
            )
        offset += entry_bytes
        tensor_shapes.append((name, shape))

    if offset != total_len:
        raise MalformedDeltaError(
            f"Trailing unparsed bytes in CompressedDelta: {total_len - offset} bytes"
        )
    if expected_shapes is not None and seen_names != set(expected_shapes.keys()):
        raise MalformedDeltaError("parameter_key_mismatch: missing expected tensor keys")

    return PreflightInfo(
        codec=wire_codec,
        num_tensors=num_tensors,
        wire_bytes_len=total_len,
        total_elements=total_elements,
        decoded_fp32_bytes=decoded_fp32_bytes,
        tensor_shapes=tuple(tensor_shapes),
    )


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
    # Check every shape and the aggregate wire size before materializing even
    # the first expanded, strided or device-backed tensor on the host.
    shapes = {}
    for name, tensor in delta.items():
        if not isinstance(name, str) or not name or len(name.encode("utf-8")) > MAX_NAME_BYTES:
            raise ValidationError(f"Invalid tensor name {name!r}")
        if not isinstance(tensor, torch.Tensor) or tensor.ndim > MAX_NDIM:
            raise ValidationError(f"Invalid tensor or rank for {name!r}")
        if not 0 < tensor.numel() <= MAX_TENSOR_ELEMENTS:
            raise ValidationError(f"Tensor {name!r} numel {tensor.numel()} out of bounds")
        shapes[name] = tuple(tensor.shape)
    if compute_expected_wire_bytes(shapes, codec) > MAX_WIRE_BYTES:
        raise MalformedDeltaError("Serialized CompressedDelta exceeds MAX_WIRE_BYTES")

    sorted_names = sorted(shapes)
    payload = bytearray()
    for name in sorted_names:
        name_bytes = name.encode("utf-8")
        tensor = delta[name].detach().cpu().to(torch.float32).contiguous()
        if not allow_nonfinite and not bool(torch.isfinite(tensor).all().item()):
            raise ValidationError(f"Non-finite value in tensor {name!r}")

        payload.extend(struct.pack("<H", len(name_bytes)))
        payload.extend(name_bytes)
        payload.extend(struct.pack("<B", tensor.ndim))
        for dim in tensor.shape:
            payload.extend(struct.pack("<I", int(dim)))

        flat = tensor.view(-1)
        if codec_id == CODEC_FP16:
            encoded = flat.to(torch.float16)
            if not allow_nonfinite and not torch.isfinite(encoded).all().item():
                raise ValidationError(f"FP16 overflow in tensor {name!r}")
            payload.extend(_tensor_to_le_bytes(encoded))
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


def decompress_delta(
    compressed: CompressedDelta | bytes | bytearray | memoryview,
    *,
    expected_codec: str | None = None,
    expected_shapes: Mapping[str, tuple[int, ...]] | None = None,
    max_wire_bytes: int = MAX_WIRE_BYTES,
    max_decoded_bytes: int | None = None,
) -> dict[str, torch.Tensor]:
    """Decode and dequantize a typed binary CompressedDelta with full preflight before allocation."""
    if isinstance(compressed, CompressedDelta):
        wire_bytes = compressed.wire_bytes
        preflight_delta(
            compressed,
            expected_codec=expected_codec,
            expected_shapes=expected_shapes,
            max_wire_bytes=max_wire_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    else:
        wire_bytes = copy_bounded_wire_bytes(
            compressed,
            max_wire_bytes=max_wire_bytes,
            min_wire_bytes=HEADER_SIZE,
        )
        preflight_delta(
            wire_bytes,
            expected_codec=expected_codec,
            expected_shapes=expected_shapes,
            max_wire_bytes=max_wire_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    codec_id, block_size, num_tensors, _payload_len = _parse_and_validate_header(
        wire_bytes, max_wire_bytes=max_wire_bytes
    )

    offset = HEADER_SIZE
    tensors: dict[str, torch.Tensor] = {}

    for _ in range(num_tensors):
        (name_len,) = struct.unpack_from("<H", wire_bytes, offset)
        offset += 2
        name = wire_bytes[offset : offset + name_len].decode("utf-8")
        offset += name_len

        (ndim,) = struct.unpack_from("<B", wire_bytes, offset)
        offset += 1
        shape = struct.unpack_from(f"<{ndim}I", wire_bytes, offset)
        offset += ndim * 4

        numel = 1
        for dim in shape:
            numel *= dim

        if codec_id == CODEC_FP16:
            data_bytes = numel * 2
            raw_slice = wire_bytes[offset : offset + data_bytes]
            offset += data_bytes
            arr = _le_bytes_to_tensor(raw_slice, torch.float16)
            tensors[name] = arr.to(torch.float32).reshape(shape).contiguous()
        else:
            num_blocks = math.ceil(numel / block_size)
            scales_len = num_blocks * 4
            quants_len = numel
            scales_slice = wire_bytes[offset : offset + scales_len]
            offset += scales_len
            quants_slice = wire_bytes[offset : offset + quants_len]
            offset += quants_len

            scales = _le_bytes_to_tensor(scales_slice, torch.float32)
            quants = _le_bytes_to_tensor(quants_slice, torch.int8)

            # Blockwise in-place dequantization without per-element int64 index tensors
            out = torch.empty(numel, dtype=torch.float32)
            full_blocks = numel // block_size
            full_elems = full_blocks * block_size
            if full_blocks > 0:
                out_blocks = out[:full_elems].view(full_blocks, block_size)
                out_blocks.copy_(quants[:full_elems].view(full_blocks, block_size))
                out_blocks.mul_(scales[:full_blocks].unsqueeze(1))
            if full_elems < numel:
                tail = out[full_elems:]
                tail.copy_(quants[full_elems:])
                tail.mul_(scales[full_blocks])
            tensors[name] = out.reshape(shape)

    return tensors

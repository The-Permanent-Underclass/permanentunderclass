"""Content-addressed, immutable BLAKE3 checkpoint store with zero-pickle persistence."""

from __future__ import annotations

import errno
import json
import math
import os
import re
import secrets
import stat
import struct
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from pu_diloco.compression import _le_bytes_to_tensor, _tensor_to_le_bytes
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    validate_hex_digest,
)
from pu_diloco.model import ModelConfig, ModelStateDict
from pu_diloco.spec import (
    DEFAULT_EXECUTION_LIMITS,
    GENESIS_DIGEST,
    MAX_ROUND_SPEC_BYTES,
    CheckpointIntegrityError,
    ExecutionLimits,
    RoundSpec,
    ValidationError,
    merge_execution_limits,
    validate_round_id,
)

try:
    from safetensors.torch import load as _st_load  # type: ignore[import-not-found]
    from safetensors.torch import save as _st_save  # type: ignore[import-not-found]

    _HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover - fallback tested directly
    _st_load = None  # type: ignore[assignment]
    _st_save = None  # type: ignore[assignment]
    _HAS_SAFETENSORS = False

CHECKPOINT_DOMAIN = b"pu-checkpoint-v1"
FALLBACK_MAGIC = b"PUTS"
FALLBACK_VERSION = 1
APPLIED_ROUNDS_FILENAME = "applied_rounds.json"

DEFAULT_MAX_METADATA_BYTES = 1 * 1024 * 1024  # 1 MiB cap for manifest/edge/ledger JSON
DEFAULT_MAX_TENSOR_BYTES = 256 * 1024 * 1024  # 256 MiB cap for checkpoint tensor payloads


def parse_store_json(raw: bytes, label: str) -> Any:
    """Decode bounded metadata without accepting ambiguous duplicate fields."""
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key")
        return obj

    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as exc:
        raise CheckpointIntegrityError(f"Corrupted {label}: {exc}") from exc


def parse_applied_rounds_ledger(raw: bytes) -> dict[tuple[str, int], str]:
    """Parse and strictly validate ``applied_rounds.json`` committed ledger bytes."""
    data = parse_store_json(raw, APPLIED_ROUNDS_FILENAME)
    if (
        not isinstance(data, dict)
        or set(data) != {"version", "applied"}
        or type(data.get("version")) is not int
        or data.get("version") != 1
        or not isinstance(data.get("applied"), list)
    ):
        raise CheckpointIntegrityError("Corrupted applied_rounds.json ledger schema")
    ledger: dict[tuple[str, int], str] = {}
    seen_children: dict[str, tuple[str, int]] = {}
    for entry in data["applied"]:
        if not isinstance(entry, dict) or set(entry) != {
            "parent_checkpoint_digest", "round_id", "child_checkpoint_digest"
        }:
            raise CheckpointIntegrityError("Malformed entry in applied_rounds.json")
        parent = entry.get("parent_checkpoint_digest")
        rid = entry.get("round_id")
        child = entry.get("child_checkpoint_digest")
        validate_round_id(rid, error_cls=CheckpointIntegrityError)
        if not isinstance(parent, str) or not isinstance(child, str):
            raise CheckpointIntegrityError("Non-string digest in applied_rounds.json")
        try:
            validate_hex_digest(parent, "parent_checkpoint_digest")
            validate_hex_digest(child, "child_checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(f"Invalid digest in applied_rounds.json: {exc}") from exc
        if parent == GENESIS_DIGEST or child == GENESIS_DIGEST:
            raise CheckpointIntegrityError(
                f"Zero genesis digest is invalid in applied_rounds.json for round {rid}"
            )
        if child == parent:
            raise CheckpointIntegrityError(
                f"Self-referential entry in applied_rounds.json for round {rid}"
            )
        key = (parent, rid)
        if key in ledger:
            raise CheckpointIntegrityError(
                f"Duplicate entry in applied_rounds.json for ({parent[:12]}..., round_id={rid})"
            )
        if child in seen_children:
            prev_key = seen_children[child]
            raise CheckpointIntegrityError(
                f"Duplicate child_checkpoint_digest {child} in applied_rounds.json: "
                f"mapped by both {prev_key} and {key}"
            )
        ledger[key] = child
        seen_children[child] = key
    return ledger

_VALID_WEIGHT_FORMATS = ("safetensors", "pu-tensors-v1")
_VALID_OUTER_FORMATS = ("empty", "safetensors", "pu-tensors-v1")
# Generated basenames are at most 45 ASCII bytes, including a 1–10 digit PID.
_STAGING_NAME_RE = re.compile(r"\.tmp-([0-9a-f]{16})-[1-9][0-9]{0,9}-[0-9a-f]{12}")

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)


def _validate_single_component(name: str) -> str:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or "/" in name
        or "\\" in name
        or "\x00" in name
    ):
        raise CheckpointIntegrityError(f"Invalid store path component: {name!r}")
    return name


def _open_store_dir_fd(base_dir: Path, rel_dirs: tuple[str, ...] = ()) -> int:
    """Open ``base_dir / rel_dirs...`` component-by-component with O_NOFOLLOW | O_DIRECTORY."""
    try:
        cur_fd = os.open(
            str(base_dir),
            os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
        )
    except OSError as exc:
        raise CheckpointIntegrityError(
            f"Store directory {base_dir} is missing, not a directory, or a symlink: {exc}"
        ) from exc

    try:
        st = os.fstat(cur_fd)
        if not stat.S_ISDIR(st.st_mode):
            raise CheckpointIntegrityError(f"Store path {base_dir} is not a directory")
        for comp in rel_dirs:
            _validate_single_component(comp)
            try:
                next_fd = os.open(
                    comp,
                    os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC,
                    dir_fd=cur_fd,
                )
            except OSError as exc:
                raise CheckpointIntegrityError(
                    f"Store subdirectory {comp!r} is missing, not a directory, or a symlink: {exc}"
                ) from exc
            os.close(cur_fd)
            cur_fd = next_fd
            st = os.fstat(cur_fd)
            if not stat.S_ISDIR(st.st_mode):
                raise CheckpointIntegrityError(f"Store component {comp!r} is not a directory")
        return cur_fd
    except Exception:
        os.close(cur_fd)
        raise


def read_store_file_bounded(
    base_dir: Path,
    rel_dirs: tuple[str, ...],
    filename: str,
    *,
    max_bytes: int,
    missing_ok: bool = False,
) -> bytes | None:
    """Read a regular store-relative file without following symlinks and within ``max_bytes``.

    Traverses every directory component with ``O_DIRECTORY | O_NOFOLLOW``, opens the
    target file with ``O_RDONLY | O_NOFOLLOW | O_NONBLOCK``, verifies ``S_ISREG`` via
    ``fstat``, enforces ``st_size <= max_bytes`` before reading, and reads in bounded
    chunks so neither symlinks nor oversized files can bypass integrity or memory caps (S2).
    """
    _validate_single_component(filename)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValidationError(f"max_bytes must be a positive integer, got {max_bytes!r}")

    dir_fd = _open_store_dir_fd(base_dir, rel_dirs)
    file_fd = -1
    rel_display = "/".join((*rel_dirs, filename))
    try:
        try:
            file_fd = os.open(
                filename,
                os.O_RDONLY | _O_NOFOLLOW | _O_CLOEXEC | _O_NONBLOCK,
                dir_fd=dir_fd,
            )
        except FileNotFoundError:
            if missing_ok:
                return None
            raise CheckpointIntegrityError(f"Required store file {rel_display!r} not found")
        except OSError as exc:
            raise CheckpointIntegrityError(
                f"Refused to open store file {rel_display!r} (symlink or unreadable): {exc}"
            ) from exc

        st = os.fstat(file_fd)
        if not stat.S_ISREG(st.st_mode):
            raise CheckpointIntegrityError(f"Store entry {rel_display!r} is not a regular file")
        if st.st_size > max_bytes:
            raise CheckpointIntegrityError(
                f"Store file {rel_display!r} size ({st.st_size} bytes) exceeds limit ({max_bytes} bytes)"
            )

        chunks: list[bytes] = []
        total = 0
        chunk_size = min(65536, max_bytes + 1)
        while True:
            remaining_plus_one = (max_bytes - total) + 1
            to_read = min(chunk_size, remaining_plus_one)
            data = os.read(file_fd, to_read)
            if not data:
                break
            total += len(data)
            if total > max_bytes:
                raise CheckpointIntegrityError(
                    f"Store file {rel_display!r} exceeded limit ({max_bytes} bytes) during read"
                )
            chunks.append(data)
        return b"".join(chunks)
    finally:
        if file_fd >= 0:
            os.close(file_fd)
        os.close(dir_fd)


def _require_identity(name: str | Path, expected: os.stat_result, parent_fd: int | None) -> None:
    """Check a directory entry against a held descriptor, never following its final link."""
    try:
        current = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as exc:
        raise CheckpointIntegrityError(f"Store entry disappeared: {name!r}") from exc
    if not os.path.samestat(current, expected):
        raise CheckpointIntegrityError(f"Store entry changed identity: {name!r}")


@contextmanager
def _directory(
    name: str | Path, parent_fd: int | None = None, *,
    expected: os.stat_result | None = None, transient: bool = False,
) -> Iterator[int]:
    """Pin a directory through use. Transient entries are renamed or removed by the caller."""
    if parent_fd is not None:
        _validate_single_component(name)
    try:
        fd = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW | _O_CLOEXEC, dir_fd=parent_fd)
    except OSError as exc:
        raise CheckpointIntegrityError(f"Cannot open store directory {name!r}") from exc
    try:
        opened = os.fstat(fd)
        if not stat.S_ISDIR(opened.st_mode) or (
            expected is not None and not os.path.samestat(opened, expected)
        ):
            raise CheckpointIntegrityError(f"Store directory changed identity: {name!r}")
        _require_identity(name, opened, parent_fd)
        yield fd
        if not transient:
            _require_identity(name, opened, parent_fd)
    finally:
        os.close(fd)


def safe_rmtree_direct_child(
    parent_dir: Path | int, name: str, expected: os.stat_result | None = None,
) -> None:
    """Keep the verified parent and every descendant open through recursive deletion."""
    _validate_single_component(name)
    if not isinstance(parent_dir, int):
        with _directory(parent_dir) as fd:
            safe_rmtree_direct_child(fd, name, expected)
        return
    parent_fd = parent_dir
    if expected is None:
        try:
            expected = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            return
    with _directory(name, parent_fd, expected=expected, transient=True) as fd:
        with os.scandir(fd) as entries:
            for entry in entries:
                child = entry.stat(follow_symlinks=False)
                _require_identity(name, expected, parent_fd)
                if stat.S_ISDIR(child.st_mode):
                    safe_rmtree_direct_child(fd, entry.name, child)
                else:
                    # unlinkat removes the entry itself, never a symlink target.
                    os.unlink(entry.name, dir_fd=fd)
        _require_identity(name, expected, parent_fd)
        os.rmdir(name, dir_fd=parent_fd)


@dataclass(frozen=True)
class _VerifiedCheckpointEntry:
    """Digest-bound fields needed to audit a bare parameter mapping."""

    round_id: int
    weights_digest: str
    weights_format: str
    model_config: ModelConfig


_VERIFIED_CONFIG_LOCK = threading.Lock()
_VERIFIED_CONFIG_MAX_ENTRIES = 1024
_VERIFIED_CHECKPOINT_CONFIGS: dict[str, _VerifiedCheckpointEntry] = {}


def _register_verified_checkpoint_config(manifest: CheckpointManifest) -> None:
    checkpoint_digest = manifest.child_checkpoint_digest
    entry = _VerifiedCheckpointEntry(
        manifest.round_id, manifest.weights_digest, manifest.weights_format,
        ModelConfig.from_dict(manifest.model_config),
    )
    with _VERIFIED_CONFIG_LOCK:
        if (
            len(_VERIFIED_CHECKPOINT_CONFIGS) >= _VERIFIED_CONFIG_MAX_ENTRIES
            and checkpoint_digest not in _VERIFIED_CHECKPOINT_CONFIGS
        ):
            oldest = next(iter(_VERIFIED_CHECKPOINT_CONFIGS))
            del _VERIFIED_CHECKPOINT_CONFIGS[oldest]
        _VERIFIED_CHECKPOINT_CONFIGS[checkpoint_digest] = entry


def get_verified_checkpoint_entry(checkpoint_digest: str) -> _VerifiedCheckpointEntry | None:
    """Look up verified metadata by the full checkpoint digest, not just its weights."""
    with _VERIFIED_CONFIG_LOCK:
        return _VERIFIED_CHECKPOINT_CONFIGS.get(checkpoint_digest)


def lookup_verified_checkpoint_config(
    checkpoint_digest: str,
    parent_state: dict[str, torch.Tensor],
) -> ModelConfig | None:
    """Resolve verified ModelConfig by content-addressed checkpoint digest + weights digest check."""
    entry = get_verified_checkpoint_entry(checkpoint_digest)
    if entry is None:
        return None
    cfg = entry.model_config
    expected_shapes = cfg.expected_parameter_shapes()
    if set(parent_state.keys()) != set(expected_shapes.keys()):
        return None
    for name, exp_shape in expected_shapes.items():
        tensor = parent_state[name]
        if not isinstance(tensor, torch.Tensor) or tuple(int(d) for d in tensor.shape) != exp_shape:
            return None
    try:
        raw, _ = serialize_tensors(
            parent_state,
            use_safetensors=(entry.weights_format == "safetensors"),
        )
    except Exception:
        return None
    if blake3_hex(raw) != entry.weights_digest:
        return None
    return cfg


def _serialize_tensors_fallback(state: dict[str, torch.Tensor]) -> bytes:
    """Deterministic zero-pickle canonical FP32 binary tensor encoding."""
    names = sorted(state.keys())
    buf = bytearray()
    buf.extend(struct.pack("<4sHI", FALLBACK_MAGIC, FALLBACK_VERSION, len(names)))
    for name in names:
        t = state[name].detach().cpu().to(torch.float32).contiguous()
        nb = name.encode("utf-8")
        buf.extend(struct.pack("<H", len(nb)))
        buf.extend(nb)
        buf.extend(struct.pack("<B", t.ndim))
        for d in t.shape:
            buf.extend(struct.pack("<I", int(d)))
        buf.extend(_tensor_to_le_bytes(t.view(-1)))
    return bytes(buf)


def _preflight_safetensors_header(
    raw: bytes,
    expected_shapes: dict[str, tuple[int, ...]] | None,
    *,
    max_header_bytes: int = DEFAULT_MAX_METADATA_BYTES,
) -> None:
    """Check the FP32 wire schema even when no model shape table is available."""
    if type(raw) is not bytes:
        raise CheckpointIntegrityError("Safetensors buffer must be immutable bytes")
    if type(max_header_bytes) is not int or max_header_bytes < 2:
        raise CheckpointIntegrityError("Invalid safetensors header byte limit")
    if len(raw) < 8:
        raise CheckpointIntegrityError("Truncated safetensors header length")
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    if header_len < 2 or header_len > max_header_bytes:
        raise CheckpointIntegrityError(
            f"Invalid safetensors header length {header_len} (max {max_header_bytes})"
        )
    if 8 + header_len > len(raw):
        raise CheckpointIntegrityError("Truncated safetensors header bytes")
    header = parse_store_json(raw[8 : 8 + header_len], "safetensors header JSON")
    if not isinstance(header, dict):
        raise CheckpointIntegrityError("Safetensors header must be a JSON object")

    tensor_entries = {k: v for k, v in header.items() if k != "__metadata__"}
    if expected_shapes is not None and tensor_entries.keys() != expected_shapes.keys():
        missing = sorted(set(expected_shapes.keys()) - set(tensor_entries.keys()))
        extra = sorted(set(tensor_entries.keys()) - set(expected_shapes.keys()))
        raise CheckpointIntegrityError(
            f"Safetensors header tensor keys mismatch: missing={missing}, extra={extra}"
        )

    data_len = len(raw) - (8 + header_len)
    spans: list[tuple[int, int, str]] = []
    for name, meta in tensor_entries.items():
        if not isinstance(meta, dict):
            raise CheckpointIntegrityError(f"Malformed safetensors entry for {name!r}")
        if meta.get("dtype") != "F32":
            raise CheckpointIntegrityError(
                f"Safetensors tensor {name!r} dtype must be 'F32', got {meta.get('dtype')!r}"
            )
        raw_shape = meta.get("shape")
        if (
            not isinstance(raw_shape, list)
            # Match the fallback's u8 rank limit and bound the product before
            # computing it. An empty shape denotes a scalar, not an empty tensor.
            or len(raw_shape) > 255
            or any(type(d) is not int or not 1 <= d <= data_len // 4 for d in raw_shape)
        ):
            raise CheckpointIntegrityError(f"Invalid safetensors shape for {name!r}")
        if expected_shapes is not None and tuple(raw_shape) != expected_shapes[name]:
            raise CheckpointIntegrityError(f"Safetensors tensor {name!r} shape mismatch")
        offsets = meta.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in offsets)
        ):
            raise CheckpointIntegrityError(f"Invalid data_offsets for safetensors tensor {name!r}")
        start, end = offsets
        exp_bytes = math.prod(raw_shape) * 4
        if start < 0 or end < start or end > data_len or (end - start) != exp_bytes:
            raise CheckpointIntegrityError(
                f"Safetensors tensor {name!r} byte span [{start}, {end}) does not match "
                f"expected {exp_bytes} bytes within {data_len}-byte payload"
            )
        spans.append((start, end, name))

    # Reject overlapping/aliased spans or unreferenced payload gaps before decoding
    spans.sort(key=lambda item: (item[0], item[1]))
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise CheckpointIntegrityError(
                f"Safetensors tensor {name!r} span [{start}, {end}) is non-contiguous or "
                f"overlapping (expected offset {cursor})"
            )
        cursor = end
    if cursor != data_len:
        raise CheckpointIntegrityError(
            f"Safetensors payload has unreferenced trailing bytes: covered {cursor} of {data_len} bytes"
        )


def _deserialize_tensors_fallback(
    raw: bytes,
    *,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
    max_header_bytes: int = DEFAULT_MAX_METADATA_BYTES,
) -> dict[str, torch.Tensor]:
    """Check every interleaved header and payload span before allocating any tensor."""
    if type(raw) is not bytes:
        raise CheckpointIntegrityError("Fallback tensor buffer must be immutable bytes")
    if len(raw) < 10:
        raise CheckpointIntegrityError("Truncated fallback tensor buffer")
    magic, version, num_tensors = struct.unpack_from("<4sHI", raw, 0)
    if magic != FALLBACK_MAGIC or version != FALLBACK_VERSION:
        raise CheckpointIntegrityError("Invalid fallback tensor magic or version")
    if expected_shapes is not None and num_tensors != len(expected_shapes):
        raise CheckpointIntegrityError(
            f"Fallback tensor count mismatch: expected {len(expected_shapes)}, got {num_tensors}"
        )
    offset = header_bytes = 10
    if type(max_header_bytes) is not int or header_bytes > max_header_bytes:
        raise CheckpointIntegrityError("Invalid fallback header byte limit")
    spans: dict[str, tuple[tuple[int, ...], int, int]] = {}
    for _ in range(num_tensors):
        if offset + 2 > len(raw):
            raise CheckpointIntegrityError("Truncated tensor name length")
        (name_len,) = struct.unpack_from("<H", raw, offset)
        offset += 2
        name_end = offset + name_len
        if name_end >= len(raw):
            raise CheckpointIntegrityError("Truncated tensor name or ndim")
        ndim = raw[name_end]
        header_bytes += 2 + name_len + 1 + ndim * 4
        if header_bytes > max_header_bytes:
            raise CheckpointIntegrityError("Fallback tensor headers exceed byte limit")
        try:
            name = raw[offset:name_end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise CheckpointIntegrityError("Invalid UTF-8 tensor name") from exc
        if name in spans:
            raise CheckpointIntegrityError(f"Duplicate tensor name {name!r} in fallback buffer")
        offset = name_end + 1
        if offset + ndim * 4 > len(raw):
            raise CheckpointIntegrityError("Truncated tensor shape")
        shape = struct.unpack_from(f"<{ndim}I", raw, offset)
        offset += ndim * 4
        # A rank-zero scalar has one element. A zero extent is never valid,
        # even when the caller supplied the same invalid shape.
        if 0 in shape:
            raise CheckpointIntegrityError("Zero-sized dimension in fallback tensor")
        if expected_shapes is not None:
            if name not in expected_shapes:
                raise CheckpointIntegrityError(f"Unexpected tensor {name!r} in fallback buffer")
            if shape != expected_shapes[name]:
                raise CheckpointIntegrityError(
                    f"Fallback tensor {name!r} shape mismatch: "
                    f"expected {expected_shapes[name]}, got {shape}"
                )
        end = offset + math.prod(shape) * 4
        if end > len(raw):
            raise CheckpointIntegrityError("Truncated tensor data")
        spans[name] = shape, offset, end
        offset = end
    if offset != len(raw):
        raise CheckpointIntegrityError("Trailing bytes in fallback tensor buffer")

    out: dict[str, torch.Tensor] = {}
    for name, (shape, start, end) in spans.items():
        try:
            out[name] = _le_bytes_to_tensor(raw[start:end], torch.float32).reshape(shape)
        except (ValueError, RuntimeError, OverflowError) as exc:
            raise CheckpointIntegrityError("Failed to decode fallback tensor") from exc
    return out


def serialize_tensors(
    state: dict[str, torch.Tensor],
    *,
    use_safetensors: bool | None = None,
) -> tuple[bytes, str]:
    """Deterministically serialize a state dict using safetensors (or canonical binary fallback)."""
    if not state:
        return b"", "empty"
    # Check exactly the private FP32 snapshot that both encoders consume.
    # Finite FP64 weights or momentum can overflow during conversion.
    canonical = {}
    for name in sorted(state):
        tensor = state[name].detach().to(
            device="cpu", dtype=torch.float32, memory_format=torch.contiguous_format, copy=True
        )
        if not torch.isfinite(tensor).all().item():
            raise ValidationError(f"Checkpoint tensor {name!r} is non-finite in FP32")
        canonical[name] = tensor
    want_st = _HAS_SAFETENSORS if use_safetensors is None else use_safetensors
    if want_st:
        if not _HAS_SAFETENSORS:
            raise ValidationError("safetensors requested but package is not installed")
        return bytes(_st_save(canonical)), "safetensors"
    return _serialize_tensors_fallback(canonical), "pu-tensors-v1"


def deserialize_tensors(
    raw: bytes,
    fmt: str,
    *,
    expected_shapes: dict[str, tuple[int, ...]] | None = None,
    max_header_bytes: int = DEFAULT_MAX_METADATA_BYTES,
) -> dict[str, torch.Tensor]:
    """Deserialize tensors from verified bytes (zero pickle), preflighting expected schema first."""
    if fmt == "empty":
        if type(raw) is not bytes or raw or expected_shapes:
            raise CheckpointIntegrityError("Empty format requires empty bytes and no expected tensors")
        return {}
    if fmt == "safetensors":
        if not _HAS_SAFETENSORS:
            raise CheckpointIntegrityError("Cannot load safetensors checkpoint without safetensors")
        _preflight_safetensors_header(raw, expected_shapes, max_header_bytes=max_header_bytes)
        try:
            loaded = _st_load(raw)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Failed to decode safetensors: {exc}") from exc
        return {k: v.detach().cpu().to(torch.float32).contiguous().clone() for k, v in loaded.items()}
    if fmt == "pu-tensors-v1":
        return _deserialize_tensors_fallback(
            raw, expected_shapes=expected_shapes, max_header_bytes=max_header_bytes
        )
    raise CheckpointIntegrityError(f"Unsupported tensor format {fmt!r}")


def _normalize_finite_loss(val_loss: Any, label: str = "val_loss") -> float:
    if isinstance(val_loss, bool) or not isinstance(val_loss, (int, float)):
        raise ValidationError(f"{label} must be a finite number, got {val_loss!r}")
    fval = float(val_loss)
    if not math.isfinite(fval):
        raise ValidationError(f"{label} must be finite, got {val_loss!r}")
    return 0.0 if fval == 0.0 else fval


def _normalize_optional_eval_context(
    *,
    parent_val_loss: Any = None,
    eval_shard_digest: Any = None,
    eval_seq_len: Any = None,
    eval_batch_size: Any = None,
    error_cls: type[Exception] = ValidationError,
) -> tuple[float | None, str | None, int | None, int | None]:
    norm_parent_loss: float | None = None
    if parent_val_loss is not None:
        try:
            norm_parent_loss = _normalize_finite_loss(parent_val_loss, "parent_val_loss")
        except ValidationError as exc:
            raise error_cls(str(exc)) from exc

    norm_eval_digest: str | None = None
    if eval_shard_digest is not None:
        if not isinstance(eval_shard_digest, str):
            raise error_cls(f"eval_shard_digest must be a string, got {eval_shard_digest!r}")
        try:
            validate_hex_digest(eval_shard_digest, "eval_shard_digest")
        except ValueError as exc:
            raise error_cls(str(exc)) from exc
        norm_eval_digest = eval_shard_digest

    norm_seq_len: int | None = None
    if eval_seq_len is not None:
        if isinstance(eval_seq_len, bool) or not isinstance(eval_seq_len, int) or eval_seq_len < 2:
            raise error_cls(f"eval_seq_len must be an integer >= 2, got {eval_seq_len!r}")
        norm_seq_len = eval_seq_len

    norm_batch_size: int | None = None
    if eval_batch_size is not None:
        if (
            isinstance(eval_batch_size, bool)
            or not isinstance(eval_batch_size, int)
            or eval_batch_size < 1
        ):
            raise error_cls(f"eval_batch_size must be an integer >= 1, got {eval_batch_size!r}")
        norm_batch_size = eval_batch_size

    return norm_parent_loss, norm_eval_digest, norm_seq_len, norm_batch_size


def compute_checkpoint_digest(
    weights_bytes: bytes,
    outer_state_bytes: bytes,
    model_config: ModelConfig,
    *,
    round_id: int = 0,
    parent_checkpoint_digest: str = GENESIS_DIGEST,
    lineage_hash: str = GENESIS_DIGEST,
    spec_digest: str | None = None,
    val_loss: float = 0.0,
    parent_val_loss: float | None = None,
    eval_shard_digest: str | None = None,
    eval_seq_len: int | None = None,
    eval_batch_size: int | None = None,
) -> str:
    """Bind the full canonical RoundSpec independently of the R13 lineage hash.

    Genesis retains its original address. Non-genesis snapshots carry a presence
    byte so a standalone, uncommitted tensor snapshot cannot stand in for a
    round with a pinned spec, even if its weights and lineage are identical.
    """
    validate_round_id(round_id, allow_genesis=True)
    if round_id == 0 and spec_digest is not None:
        raise ValidationError("Genesis checkpoint cannot carry spec_digest")
    try:
        parent_bytes = validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
        lineage_bytes = validate_hex_digest(lineage_hash, "lineage_hash")
        spec_binding = b"" if round_id == 0 else b"\x00"
        if spec_digest is not None:
            spec_binding = b"\x01" + validate_hex_digest(spec_digest, "spec_digest")
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    val_f = _normalize_finite_loss(val_loss, "val_loss")
    norm_parent_loss, norm_eval_digest, norm_seq_len, norm_batch_size = (
        _normalize_optional_eval_context(
            parent_val_loss=parent_val_loss,
            eval_shard_digest=eval_shard_digest,
            eval_seq_len=eval_seq_len,
            eval_batch_size=eval_batch_size,
            error_cls=ValidationError,
        )
    )
    w_hash = blake3_digest(weights_bytes)
    o_hash = blake3_digest(outer_state_bytes)
    cfg_hash = blake3_digest(canonical_json_bytes(model_config.to_dict()))
    eval_ctx_dict: dict[str, Any] = {
        "parent_val_loss": norm_parent_loss,
        "eval_shard_digest": norm_eval_digest,
        "eval_seq_len": norm_seq_len,
        "eval_batch_size": norm_batch_size,
    }
    eval_ctx_hash = blake3_digest(canonical_json_bytes(eval_ctx_dict))
    return blake3_hex(
        CHECKPOINT_DOMAIN
        + w_hash
        + o_hash
        + cfg_hash
        + struct.pack("<Qd", round_id, val_f)
        + parent_bytes
        + lineage_bytes
        + eval_ctx_hash
        + spec_binding
    )


@dataclass(frozen=True)
class CheckpointManifest:
    """Immutable metadata written alongside each content-addressed checkpoint."""

    format_version: int
    weights_format: str
    outer_state_format: str
    round_id: int
    parent_checkpoint_digest: str
    child_checkpoint_digest: str
    lineage_hash: str
    weights_digest: str
    outer_state_digest: str
    model_config: dict[str, Any]
    val_loss: float
    parent_val_loss: float | None = None
    eval_shard_digest: str | None = None
    eval_seq_len: int | None = None
    eval_batch_size: int | None = None
    spec_digest: str | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for opt_key in (
            "parent_val_loss",
            "eval_shard_digest",
            "eval_seq_len",
            "eval_batch_size",
            "spec_digest",
        ):
            if raw[opt_key] is None:
                del raw[opt_key]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointManifest:
        if not isinstance(data, dict):
            raise CheckpointIntegrityError("Malformed checkpoint manifest: expected JSON object")
        try:
            raw_ver = data["format_version"]
            if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver != 1:
                raise ValueError(f"Unsupported manifest format_version: {raw_ver!r}")
            raw_round_id = data["round_id"]
            validate_round_id(raw_round_id, allow_genesis=True, error_cls=CheckpointIntegrityError)
            weights_fmt = data["weights_format"]
            if not isinstance(weights_fmt, str) or weights_fmt not in _VALID_WEIGHT_FORMATS:
                raise ValueError(f"Invalid manifest weights_format: {weights_fmt!r}")
            outer_fmt = data["outer_state_format"]
            if not isinstance(outer_fmt, str) or outer_fmt not in _VALID_OUTER_FORMATS:
                raise ValueError(f"Invalid manifest outer_state_format: {outer_fmt!r}")
            raw_loss = data["val_loss"]
            if isinstance(raw_loss, bool) or not isinstance(raw_loss, (int, float)):
                raise ValueError(f"Invalid manifest val_loss: {raw_loss!r}")
            val_loss = float(raw_loss)
            if not math.isfinite(val_loss):
                raise ValueError(f"Non-finite manifest val_loss: {raw_loss!r}")
            if val_loss == 0.0:
                val_loss = 0.0
            raw_cfg = data["model_config"]
            if not isinstance(raw_cfg, dict):
                raise ValueError("Invalid manifest model_config: expected object")

            norm_parent_loss, norm_eval_digest, norm_seq_len, norm_batch_size = (
                _normalize_optional_eval_context(
                    parent_val_loss=data.get("parent_val_loss"),
                    eval_shard_digest=data.get("eval_shard_digest"),
                    eval_seq_len=data.get("eval_seq_len"),
                    eval_batch_size=data.get("eval_batch_size"),
                    error_cls=ValueError,
                )
            )
            raw_spec_digest = data.get("spec_digest")
            norm_spec_digest: str | None = None
            if raw_spec_digest is not None:
                if not isinstance(raw_spec_digest, str):
                    raise ValueError(f"Invalid manifest spec_digest: {raw_spec_digest!r}")
                validate_hex_digest(raw_spec_digest, "spec_digest")
                norm_spec_digest = raw_spec_digest

            manifest = cls(
                format_version=raw_ver,
                weights_format=weights_fmt,
                outer_state_format=outer_fmt,
                round_id=raw_round_id,
                parent_checkpoint_digest=data["parent_checkpoint_digest"],
                child_checkpoint_digest=data["child_checkpoint_digest"],
                lineage_hash=data["lineage_hash"],
                weights_digest=data["weights_digest"],
                outer_state_digest=data["outer_state_digest"],
                model_config=dict(raw_cfg),
                val_loss=val_loss,
                parent_val_loss=norm_parent_loss,
                eval_shard_digest=norm_eval_digest,
                eval_seq_len=norm_seq_len,
                eval_batch_size=norm_batch_size,
                spec_digest=norm_spec_digest,
            )
            validate_hex_digest(manifest.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(manifest.child_checkpoint_digest, "child_checkpoint_digest")
            validate_hex_digest(manifest.lineage_hash, "lineage_hash")
            validate_hex_digest(manifest.weights_digest, "weights_digest")
            validate_hex_digest(manifest.outer_state_digest, "outer_state_digest")
            return manifest
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointIntegrityError(f"Malformed checkpoint manifest: {exc}") from exc


def verify_spec_binding(manifest: CheckpointManifest, spec: RoundSpec | None) -> None:
    """Require the canonical schedule and its training lineage to describe this checkpoint."""
    if spec is None and manifest.spec_digest is None:
        return
    if (
        spec is None
        or spec.spec_digest() != manifest.spec_digest
        or spec.round_id != manifest.round_id
        or spec.parent_checkpoint_digest != manifest.parent_checkpoint_digest
        or spec.lineage_hash() != manifest.lineage_hash
        or (spec.model_config is not None and spec.model_config != manifest.model_config)
    ):
        raise CheckpointIntegrityError("RoundSpec does not match checkpoint manifest")


@dataclass(frozen=True)
class LineageEdge:
    """Immutable persisted lineage edge binding (parent, round_id) -> child checkpoint."""

    format_version: int
    parent_checkpoint_digest: str
    round_id: int
    child_checkpoint_digest: str
    lineage_hash: str
    spec_digest: str
    val_loss: float
    parent_val_loss: float | None = None
    eval_shard_digest: str | None = None
    eval_seq_len: int | None = None
    eval_batch_size: int | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for opt_key in ("parent_val_loss", "eval_shard_digest", "eval_seq_len", "eval_batch_size"):
            if raw[opt_key] is None:
                del raw[opt_key]
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LineageEdge:
        if not isinstance(data, dict):
            raise CheckpointIntegrityError("Malformed lineage edge: expected JSON object")
        try:
            raw_ver = data["format_version"]
            if isinstance(raw_ver, bool) or not isinstance(raw_ver, int) or raw_ver != 1:
                raise ValueError(f"Unsupported LineageEdge format_version: {raw_ver!r}")
            raw_round_id = data["round_id"]
            validate_round_id(raw_round_id, error_cls=CheckpointIntegrityError)
            raw_loss = data["val_loss"]
            if isinstance(raw_loss, bool) or not isinstance(raw_loss, (int, float)):
                raise ValueError(f"Invalid val_loss in LineageEdge: {raw_loss!r}")
            val_loss = float(raw_loss)
            if not math.isfinite(val_loss):
                raise ValueError("Non-finite val_loss in LineageEdge")
            if val_loss == 0.0:
                val_loss = 0.0

            norm_parent_loss, norm_eval_digest, norm_seq_len, norm_batch_size = (
                _normalize_optional_eval_context(
                    parent_val_loss=data.get("parent_val_loss"),
                    eval_shard_digest=data.get("eval_shard_digest"),
                    eval_seq_len=data.get("eval_seq_len"),
                    eval_batch_size=data.get("eval_batch_size"),
                    error_cls=ValueError,
                )
            )

            edge = cls(
                format_version=raw_ver,
                parent_checkpoint_digest=data["parent_checkpoint_digest"],
                round_id=raw_round_id,
                child_checkpoint_digest=data["child_checkpoint_digest"],
                lineage_hash=data["lineage_hash"],
                spec_digest=data["spec_digest"],
                val_loss=val_loss,
                parent_val_loss=norm_parent_loss,
                eval_shard_digest=norm_eval_digest,
                eval_seq_len=norm_seq_len,
                eval_batch_size=norm_batch_size,
            )
            validate_hex_digest(edge.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(edge.child_checkpoint_digest, "child_checkpoint_digest")
            validate_hex_digest(edge.lineage_hash, "lineage_hash")
            validate_hex_digest(edge.spec_digest, "spec_digest")
            return edge
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise CheckpointIntegrityError(f"Malformed lineage edge: {exc}") from exc


@dataclass(frozen=True)
class CheckpointRecord:
    """Loaded and BLAKE3-verified checkpoint tensors, manifest, and optional persisted RoundSpec."""

    manifest: CheckpointManifest
    weights: dict[str, torch.Tensor]
    outer_state: dict[str, torch.Tensor]
    round_spec: RoundSpec | None = None

    @property
    def digest(self) -> str:
        return self.manifest.child_checkpoint_digest


def _write_and_fsync(path: Path, data: bytes, *, dir_fd: int | None = None) -> os.stat_result:
    """Create a new file relative to the held directory and return its identity after sync."""
    if dir_fd is None:
        with _directory(path.parent) as parent_fd:
            return _write_and_fsync(path, data, dir_fd=parent_fd)
    _validate_single_component(path.name)
    fd = -1
    try:
        try:
            fd = os.open(
                path.name,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY | _O_NOFOLLOW | _O_CLOEXEC,
                0o600,
                dir_fd=dir_fd,
            )
        except OSError as exc:
            raise CheckpointIntegrityError(
                f"Refused to create store file {path.name!r} (exists, symlink, or unreadable): {exc}"
            ) from exc
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write while persisting {path.name!r}")
            written += n
        os.fsync(fd)
        return os.fstat(fd)
    except Exception:
        if fd >= 0:
            _require_identity(path.name, os.fstat(fd), dir_fd)
            os.unlink(path.name, dir_fd=dir_fd)
        raise
    finally:
        if fd >= 0:
            os.close(fd)


class CheckpointStore:
    """Immutable, atomic, BLAKE3 content-addressed checkpoint and lineage edge store."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        max_metadata_bytes: int = DEFAULT_MAX_METADATA_BYTES,
        max_tensor_bytes: int = DEFAULT_MAX_TENSOR_BYTES,
        execution_limits: ExecutionLimits | None = None,
    ) -> None:
        if isinstance(max_metadata_bytes, bool) or not isinstance(max_metadata_bytes, int) or max_metadata_bytes < 1:
            raise ValidationError(
                f"max_metadata_bytes must be a positive integer, got {max_metadata_bytes!r}"
            )
        if isinstance(max_tensor_bytes, bool) or not isinstance(max_tensor_bytes, int) or max_tensor_bytes < 1:
            raise ValidationError(
                f"max_tensor_bytes must be a positive integer, got {max_tensor_bytes!r}"
            )
        if execution_limits is not None and not isinstance(execution_limits, ExecutionLimits):
            raise ValidationError("execution_limits must be an ExecutionLimits instance")
        self.root_dir = Path(root_dir).absolute()
        self.max_metadata_bytes = max_metadata_bytes
        self.max_tensor_bytes = max_tensor_bytes
        self.execution_limits = (
            execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
        )
        self.checkpoints_dir = self.root_dir / "checkpoints"
        self.edges_dir = self.root_dir / "edges"
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._directories: dict[str, os.stat_result] = {}
        self._staged: dict[str, os.stat_result] = {}
        with _directory(self.root_dir) as root_fd:
            self._root_identity = os.fstat(root_fd)
            for name in ("checkpoints", "edges"):
                try:
                    os.mkdir(name, mode=0o700, dir_fd=root_fd)
                except FileExistsError:
                    pass
                with _directory(name, root_fd) as fd:
                    self._directories[name] = os.fstat(fd)

    @contextmanager
    def _store_directory(self, name: str | None = None) -> Iterator[int]:
        with _directory(self.root_dir, expected=self._root_identity) as root_fd:
            if name is None:
                yield root_fd
            else:
                with _directory(name, root_fd, expected=self._directories[name]) as fd:
                    yield fd

    def entry_identity(self, directory: str, name: str) -> os.stat_result | None:
        """Snapshot a checkpoint directory or edge without following a replaced parent."""
        _validate_single_component(name)
        with self._store_directory(directory) as fd:
            try:
                entry = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                return None
            except OSError as exc:
                raise CheckpointIntegrityError(f"Cannot inspect store entry {name!r}") from exc
            valid_type = stat.S_ISDIR if directory == "checkpoints" else stat.S_ISREG
            if not valid_type(entry.st_mode):
                raise CheckpointIntegrityError(f"Invalid store entry type: {name!r}")
            return entry

    def sync_directory(self, name: str) -> None:
        with self._store_directory(name) as fd:
            os.fsync(fd)

    def remove_metadata(
        self, name: str, *, directory: str | None = None, expected: os.stat_result | None = None,
    ) -> None:
        """Durably remove a journal or edge, never a symlink or replacement file."""
        _validate_single_component(name)
        with self._store_directory(directory) as fd:
            try:
                current = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except FileNotFoundError:
                return
            if not stat.S_ISREG(current.st_mode) or (
                expected is not None and not os.path.samestat(current, expected)
            ):
                raise CheckpointIntegrityError(f"Refused to unlink store file {name!r}")
            os.unlink(name, dir_fd=fd)
            os.fsync(fd)

    def staged_identity(self, name: str) -> os.stat_result:
        """Return the original identity, not that of a possible replacement."""
        try:
            return self._staged[name]
        except KeyError as exc:
            raise CheckpointIntegrityError("Unknown staging directory") from exc

    def restore_staging_dir(self, digest: str, name: str, *, expected: os.stat_result) -> None:
        """Reverse publication without ever unlinking files under a digest name."""
        if self.inspect_staging_dir(name, expected_child_digest=digest) is not None:
            raise CheckpointIntegrityError("Rollback staging name already occupied")
        with self._store_directory("checkpoints") as fd, _directory(
            digest, fd, expected=expected, transient=True
        ):
            os.rename(digest, name, src_dir_fd=fd, dst_dir_fd=fd)
            _require_identity(name, expected, fd)
            os.fsync(fd)

    def remove_checkpoint_dir(self, name: str, *, expected: os.stat_result | None = None) -> None:
        """Only staging names may be partially deleted, never public digest paths."""
        if _STAGING_NAME_RE.fullmatch(name) is None:
            raise CheckpointIntegrityError("Refused in-place deletion of a checkpoint")
        identity = self._staged.get(name, expected)
        if identity is None:
            # The stage has already been moved or discarded. Never adopt a
            # replacement just because it now occupies the same name.
            return
        with self._store_directory("checkpoints") as fd:
            safe_rmtree_direct_child(fd, name, identity)
            self._staged.pop(name, None)

    def read_committed_ledger(self) -> dict[tuple[str, int], str]:
        """Read the durably committed ``(parent_checkpoint_digest, round_id) -> child`` ledger."""
        raw = read_store_file_bounded(
            self.root_dir,
            (),
            APPLIED_ROUNDS_FILENAME,
            max_bytes=self.max_metadata_bytes,
            missing_ok=True,
        )
        if raw is None:
            return {}
        return parse_applied_rounds_ledger(raw)

    def checkpoint_path(self, digest: str) -> Path:
        try:
            validate_hex_digest(digest, "checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        return self.checkpoints_dir / digest

    def edge_path(self, parent_checkpoint_digest: str, round_id: int) -> Path:
        try:
            validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        validate_round_id(round_id, error_cls=CheckpointIntegrityError)
        return self.edges_dir / f"{parent_checkpoint_digest}_r{round_id}.json"

    def resolve_staging_dir(
        self,
        staging_name: str,
        *,
        expected_child_digest: str | None = None,
    ) -> Path:
        """Validate a staging basename. Mutations use the descriptor-relative APIs only."""
        self.inspect_staging_dir(staging_name, expected_child_digest=expected_child_digest)
        return self.checkpoints_dir / staging_name

    def inspect_staging_dir(
        self, staging_name: str, *, expected_child_digest: str | None = None,
    ) -> os.stat_result | None:
        """Snapshot the staging identity for a subsequent rollback, including absence."""
        match = _STAGING_NAME_RE.fullmatch(staging_name) if type(staging_name) is str else None
        if match is None:
            raise CheckpointIntegrityError("Invalid staging directory basename")
        if expected_child_digest is not None:
            try:
                validate_hex_digest(expected_child_digest, "expected_child_digest")
            except ValueError as exc:
                raise CheckpointIntegrityError(str(exc)) from exc
            if match.group(1) != expected_child_digest[:16]:
                raise CheckpointIntegrityError(
                    f"Staging directory {staging_name!r} prefix does not match child digest "
                    f"{expected_child_digest[:16]!r}"
                )

        return self.entry_identity("checkpoints", staging_name)

    def exists(self, digest: str) -> bool:
        try:
            validate_hex_digest(digest, "checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        try:
            dir_fd = _open_store_dir_fd(self.root_dir, ("checkpoints", digest))
        except CheckpointIntegrityError:
            return False
        try:
            try:
                st = os.stat("manifest.json", dir_fd=dir_fd, follow_symlinks=False)
            except OSError:
                return False
            return stat.S_ISREG(st.st_mode)
        finally:
            os.close(dir_fd)

    @staticmethod
    def new_staging_name(child_digest: str) -> str:
        return f".tmp-{child_digest[:16]}-{os.getpid()}-{secrets.token_hex(6)}"

    def stage_checkpoint(
        self,
        *,
        weights: dict[str, torch.Tensor],
        outer_state: dict[str, torch.Tensor] | None,
        model_config: ModelConfig,
        round_id: int,
        parent_checkpoint_digest: str,
        lineage_hash: str,
        val_loss: float,
        parent_val_loss: float | None = None,
        eval_shard_digest: str | None = None,
        eval_seq_len: int | None = None,
        eval_batch_size: int | None = None,
        spec_digest: str | None = None,
        round_spec: RoundSpec | None = None,
    ) -> tuple[CheckpointManifest, Path]:
        """Serialize and fsync a candidate checkpoint into a hidden staging directory."""
        if not weights:
            raise ValidationError("weights state dict cannot be empty")
        validate_round_id(round_id, allow_genesis=True)
        val_f = _normalize_finite_loss(val_loss, "val_loss")
        norm_parent_loss, norm_eval_digest, norm_seq_len, norm_batch_size = (
            _normalize_optional_eval_context(
                parent_val_loss=parent_val_loss,
                eval_shard_digest=eval_shard_digest,
                eval_seq_len=eval_seq_len,
                eval_batch_size=eval_batch_size,
                error_cls=ValidationError,
            )
        )
        try:
            validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(lineage_hash, "lineage_hash")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

        norm_spec_digest: str | None = None
        round_spec_raw: bytes | None = None
        if round_spec is not None:
            if not isinstance(round_spec, RoundSpec):
                raise ValidationError("round_spec must be a RoundSpec instance")
            if round_id == 0:
                raise ValidationError("Genesis checkpoint (round_id=0) cannot carry round_spec")
            if round_spec.parent_checkpoint_digest != parent_checkpoint_digest:
                raise ValidationError("round_spec.parent_checkpoint_digest mismatch")
            if round_spec.round_id != round_id:
                raise ValidationError("round_spec.round_id mismatch")
            if round_spec.lineage_hash() != lineage_hash:
                raise ValidationError("round_spec.lineage_hash() mismatch")
            round_spec_raw = round_spec.to_canonical_bytes()
            computed_spec_digest = blake3_hex(round_spec_raw)
            if spec_digest is not None and spec_digest != computed_spec_digest:
                raise ValidationError(
                    f"spec_digest ({spec_digest}) does not match round_spec.spec_digest() "
                    f"({computed_spec_digest})"
                )
            norm_spec_digest = computed_spec_digest
            if len(round_spec_raw) > self.max_metadata_bytes:
                raise CheckpointIntegrityError(
                    f"Serialized round_spec.json ({len(round_spec_raw)} bytes) exceeds "
                    f"max_metadata_bytes ({self.max_metadata_bytes} bytes)"
                )
        elif spec_digest is not None:
            raise ValidationError(
                "round_spec must be provided when spec_digest is set so spec binding is verifiable on restart"
            )

        # Enforce local architecture/parameter bounds and exact tensor schema BEFORE serializing (INV-7/S2)
        if not isinstance(model_config, ModelConfig):
            raise ValidationError("model_config must be a ModelConfig instance")
        model_config.validate_limits(limits=self.execution_limits)
        declared_param_bytes = model_config.expected_parameter_bytes(4)
        if declared_param_bytes > self.max_tensor_bytes:
            raise CheckpointIntegrityError(
                f"Declared model parameter bytes ({declared_param_bytes}) exceed "
                f"max_tensor_bytes ({self.max_tensor_bytes})"
            )
        model_config.validate_parameter_state(
            weights,
            label="weights",
            allow_empty=False,
            require_finite=True,
            error_cls=ValidationError,
            limits=self.execution_limits,
        )
        if outer_state is not None:
            model_config.validate_parameter_state(
                outer_state,
                label="outer_state",
                allow_empty=True,
                require_finite=True,
                error_cls=ValidationError,
                limits=self.execution_limits,
            )

        weights_bytes, weights_fmt = serialize_tensors(weights)
        if len(weights_bytes) > self.max_tensor_bytes:
            raise CheckpointIntegrityError(
                f"Serialized weights ({len(weights_bytes)} bytes) exceed max_tensor_bytes ({self.max_tensor_bytes})"
            )
        outer_bytes, outer_fmt = serialize_tensors(outer_state or {})
        if len(outer_bytes) > self.max_tensor_bytes:
            raise CheckpointIntegrityError(
                f"Serialized outer_state ({len(outer_bytes)} bytes) exceed max_tensor_bytes ({self.max_tensor_bytes})"
            )
        child_digest = compute_checkpoint_digest(
            weights_bytes,
            outer_bytes,
            model_config,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            lineage_hash=lineage_hash,
            spec_digest=norm_spec_digest,
            val_loss=val_f,
            parent_val_loss=norm_parent_loss,
            eval_shard_digest=norm_eval_digest,
            eval_seq_len=norm_seq_len,
            eval_batch_size=norm_batch_size,
        )
        if round_id >= 1 and child_digest == parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Invalid self-referential checkpoint digest {child_digest} for round {round_id}"
            )

        weights_digest = blake3_hex(weights_bytes)
        manifest = CheckpointManifest(
            format_version=1,
            weights_format=weights_fmt,
            outer_state_format=outer_fmt,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            child_checkpoint_digest=child_digest,
            lineage_hash=lineage_hash,
            weights_digest=weights_digest,
            outer_state_digest=blake3_hex(outer_bytes),
            model_config=model_config.to_dict(),
            val_loss=val_f,
            parent_val_loss=norm_parent_loss,
            eval_shard_digest=norm_eval_digest,
            eval_seq_len=norm_seq_len,
            eval_batch_size=norm_batch_size,
            spec_digest=norm_spec_digest,
        )
        verify_spec_binding(manifest, round_spec)
        manifest_raw = canonical_json_bytes(manifest.to_dict())
        if len(manifest_raw) > self.max_metadata_bytes:
            raise CheckpointIntegrityError(
                f"Serialized manifest.json ({len(manifest_raw)} bytes) exceeds "
                f"max_metadata_bytes ({self.max_metadata_bytes} bytes)"
            )

        staging_name = self.new_staging_name(child_digest)
        tmp_dir = self.checkpoints_dir / staging_name
        with self._store_directory("checkpoints") as parent_fd:
            os.mkdir(staging_name, mode=0o700, dir_fd=parent_fd)
            with _directory(staging_name, parent_fd) as staging_fd:
                identity = os.fstat(staging_fd)
                try:
                    w_filename = "weights.safetensors" if weights_fmt == "safetensors" else "weights.bin"
                    _write_and_fsync(tmp_dir / w_filename, weights_bytes, dir_fd=staging_fd)
                    if outer_fmt != "empty":
                        o_filename = (
                            "outer_state.safetensors" if outer_fmt == "safetensors" else "outer_state.bin"
                        )
                        _write_and_fsync(tmp_dir / o_filename, outer_bytes, dir_fd=staging_fd)
                    if round_spec_raw is not None:
                        _write_and_fsync(tmp_dir / "round_spec.json", round_spec_raw, dir_fd=staging_fd)
                    _write_and_fsync(tmp_dir / "manifest.json", manifest_raw, dir_fd=staging_fd)
                    os.fsync(staging_fd)
                except Exception:
                    safe_rmtree_direct_child(parent_fd, staging_name, identity)
                    raise
        # Only this store can publish its own staging entry. Restart recovery
        # rolls back interrupted staging rather than adopting a directory by name.
        self._staged[staging_name] = identity
        return manifest, tmp_dir

    def publish_staged_checkpoint(
        self,
        manifest: CheckpointManifest,
        tmp_dir: Path,
        *,
        execution_limits: ExecutionLimits | None = None,
    ) -> bool:
        """Atomically move a staged checkpoint into place, rejecting any conflicting existing manifest.

        Returns True if a new checkpoint directory was created, False if an identical
        checkpoint already existed.
        """
        target = self.checkpoint_path(manifest.child_checkpoint_digest).name
        name = tmp_dir.name
        identity = self.staged_identity(name)
        if tmp_dir.parent != self.checkpoints_dir or not name.startswith(f".tmp-{target[:16]}-"):
            raise CheckpointIntegrityError("Not a staging directory for this checkpoint")
        with self._store_directory("checkpoints") as fd, _directory(
            name, fd, expected=identity, transient=True
        ):
            renamed = False
            try:
                try:
                    os.stat(target, dir_fd=fd, follow_symlinks=False)
                except FileNotFoundError:
                    _require_identity(name, identity, fd)
                    try:
                        os.rename(name, target, src_dir_fd=fd, dst_dir_fd=fd)
                    except OSError as exc:
                        # A concurrent genesis publisher may have won the race.
                        if exc.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                            raise
                    else:
                        renamed = True
                        self._staged.pop(name, None)
                        os.fsync(fd)
                        _require_identity(target, identity, fd)
                        return True

                with _directory(target, fd):
                    existing = self.load_checkpoint(target, execution_limits=execution_limits)
                    if existing.manifest != manifest:
                        raise CheckpointIntegrityError(f"Conflicting checkpoint metadata for {target}")
                return False
            finally:
                if not renamed:
                    safe_rmtree_direct_child(fd, name, identity)
                    self._staged.pop(name, None)

    def save_checkpoint(
        self,
        *,
        weights: dict[str, torch.Tensor],
        outer_state: dict[str, torch.Tensor] | None,
        model_config: ModelConfig,
        round_id: int,
        parent_checkpoint_digest: str,
        lineage_hash: str,
        val_loss: float,
        parent_val_loss: float | None = None,
        eval_shard_digest: str | None = None,
        eval_seq_len: int | None = None,
        eval_batch_size: int | None = None,
        spec_digest: str | None = None,
        round_spec: RoundSpec | None = None,
    ) -> CheckpointManifest:
        """Atomically persist an immutable BLAKE3-addressed checkpoint."""
        manifest, tmp_dir = self.stage_checkpoint(
            weights=weights,
            outer_state=outer_state,
            model_config=model_config,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            lineage_hash=lineage_hash,
            val_loss=val_loss,
            parent_val_loss=parent_val_loss,
            eval_shard_digest=eval_shard_digest,
            eval_seq_len=eval_seq_len,
            eval_batch_size=eval_batch_size,
            spec_digest=spec_digest,
            round_spec=round_spec,
        )
        self.publish_staged_checkpoint(manifest, tmp_dir)
        _register_verified_checkpoint_config(manifest)
        return manifest

    def save_lineage_edge(self, edge: LineageEdge) -> bool:
        """Persist an immutable lineage edge, rejecting any conflicting existing edge.

        Returns True if a new edge file was created, False if an identical edge existed.
        """
        target = self.edge_path(edge.parent_checkpoint_digest, edge.round_id)
        edge_raw = canonical_json_bytes(edge.to_dict())
        if len(edge_raw) > self.max_metadata_bytes:
            raise CheckpointIntegrityError(
                f"Serialized lineage edge {target.name!r} ({len(edge_raw)} bytes) exceeds "
                f"max_metadata_bytes ({self.max_metadata_bytes} bytes)"
            )
        tmp_path = self.edges_dir / f".tmp-edge-{os.getpid()}-{secrets.token_hex(6)}.json"
        with self._store_directory("edges") as fd:
            identity = _write_and_fsync(tmp_path, edge_raw, dir_fd=fd)
            try:
                _require_identity(tmp_path.name, identity, fd)
                try:
                    os.link(tmp_path.name, target.name, src_dir_fd=fd, dst_dir_fd=fd, follow_symlinks=False)
                except FileExistsError:
                    existing = self.load_lineage_edge(edge.parent_checkpoint_digest, edge.round_id)
                    if existing != edge:
                        raise CheckpointIntegrityError(f"Conflicting lineage edge for {target.name}")
                    return False
                _require_identity(target.name, identity, fd)
            finally:
                _require_identity(tmp_path.name, identity, fd)
                os.unlink(tmp_path.name, dir_fd=fd)
            os.fsync(fd)
            return True

    def load_lineage_edge(self, parent_checkpoint_digest: str, round_id: int) -> LineageEdge:
        path = self.edge_path(parent_checkpoint_digest, round_id)
        raw = read_store_file_bounded(
            self.root_dir,
            ("edges",),
            path.name,
            max_bytes=self.max_metadata_bytes,
            missing_ok=False,
        )
        assert raw is not None
        data = parse_store_json(raw, f"lineage edge {path.name}")
        edge = LineageEdge.from_dict(data)
        if edge.parent_checkpoint_digest != parent_checkpoint_digest or edge.round_id != round_id:
            raise CheckpointIntegrityError(
                f"Lineage edge file {path.name} contents do not match its key"
            )
        return edge

    def verify_precommit_edge(
        self,
        parent_checkpoint_digest: str,
        round_id: int,
        child_checkpoint_digest: str,
        round_spec: RoundSpec,
        *,
        expected_parent_val_loss: float | None = None,
        expected_child_val_loss: float | None = None,
        execution_limits: ExecutionLimits | None = None,
    ) -> LineageEdge:
        """Internal pre-commit integrity check for persisted parent, child, and lineage edge artifacts.

        Called by the writer under the store lock immediately before the atomic ledger
        commit. Public readers MUST use ``verify_persisted_edge`` or
        ``verify_lineage_chain`` which additionally require a consistent committed
        ledger mapping in ``applied_rounds.json``.
        """
        validate_round_id(round_id, error_cls=CheckpointIntegrityError)
        if round_spec.parent_checkpoint_digest != parent_checkpoint_digest:
            raise CheckpointIntegrityError("RoundSpec parent_checkpoint_digest mismatch")
        if round_spec.round_id != round_id:
            raise CheckpointIntegrityError("RoundSpec round_id mismatch")
        if child_checkpoint_digest == parent_checkpoint_digest:
            raise CheckpointIntegrityError("Child checkpoint digest cannot equal parent checkpoint digest")

        parent = self.load_checkpoint(parent_checkpoint_digest, execution_limits=execution_limits)
        child = self.load_checkpoint(child_checkpoint_digest, execution_limits=execution_limits)
        return self._verify_edge_records(
            parent, child, round_spec, expected_parent_val_loss, expected_child_val_loss
        )

    def _verify_edge_records(
        self,
        parent: CheckpointRecord,
        child: CheckpointRecord,
        round_spec: RoundSpec,
        expected_parent_val_loss: float | None = None,
        expected_child_val_loss: float | None = None,
    ) -> LineageEdge:
        parent_checkpoint_digest = parent.digest
        child_checkpoint_digest = child.digest
        round_id = round_spec.round_id
        if child.round_spec is None or child.manifest.spec_digest != round_spec.spec_digest():
            raise CheckpointIntegrityError("Missing or mismatched persisted RoundSpec")
        if not child.outer_state:
            raise CheckpointIntegrityError("Committed child is missing Nesterov state")
        edge = self.load_lineage_edge(parent_checkpoint_digest, round_id)
        if round_id <= parent.manifest.round_id:
            raise CheckpointIntegrityError(
                f"Non-increasing round_id {round_id} <= parent round_id {parent.manifest.round_id}"
            )
        expected_lineage = round_spec.lineage_hash()
        expected_spec_digest = round_spec.spec_digest()
        if edge.child_checkpoint_digest != child_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Persisted edge child {edge.child_checkpoint_digest} != {child_checkpoint_digest}"
            )
        if edge.lineage_hash != expected_lineage:
            raise CheckpointIntegrityError(
                f"Persisted edge lineage_hash {edge.lineage_hash} != {expected_lineage}"
            )
        if edge.spec_digest != expected_spec_digest:
            raise CheckpointIntegrityError(
                f"Persisted edge spec_digest {edge.spec_digest} != {expected_spec_digest}"
            )
        if child.manifest.parent_checkpoint_digest != parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Persisted child parent {child.manifest.parent_checkpoint_digest} != {parent_checkpoint_digest}"
            )
        if child.manifest.round_id != round_id:
            raise CheckpointIntegrityError(
                f"Persisted child round_id {child.manifest.round_id} != {round_id}"
            )
        if child.manifest.lineage_hash != expected_lineage:
            raise CheckpointIntegrityError(
                f"Persisted child lineage_hash {child.manifest.lineage_hash} != {expected_lineage}"
            )
        if child.manifest.model_config != parent.manifest.model_config:
            raise CheckpointIntegrityError("Persisted child model_config differs from parent")

        # Validate integrity-bound evaluation context & same-shard parent baseline across manifest, edge & spec
        expected_eval_digest = round_spec.eval_shard_digest
        expected_seq_len = int(round_spec.inner_optimizer_config["seq_len"])
        expected_batch_size = int(round_spec.inner_optimizer_config["batch_size"])

        if (
            edge.parent_val_loss is None
            or child.manifest.parent_val_loss is None
            or edge.eval_shard_digest is None
            or child.manifest.eval_shard_digest is None
            or edge.eval_seq_len is None
            or child.manifest.eval_seq_len is None
            or edge.eval_batch_size is None
            or child.manifest.eval_batch_size is None
        ):
            raise CheckpointIntegrityError(
                "Persisted child manifest and lineage edge must integrity-bind "
                "parent_val_loss and evaluation context (eval_shard_digest, eval_seq_len, eval_batch_size)"
            )
        if (
            edge.eval_shard_digest != expected_eval_digest
            or child.manifest.eval_shard_digest != expected_eval_digest
        ):
            raise CheckpointIntegrityError(
                f"Persisted evaluation shard mismatch: manifest={child.manifest.eval_shard_digest}, "
                f"edge={edge.eval_shard_digest}, spec={expected_eval_digest}"
            )
        if (
            edge.eval_seq_len != expected_seq_len
            or child.manifest.eval_seq_len != expected_seq_len
            or edge.eval_batch_size != expected_batch_size
            or child.manifest.eval_batch_size != expected_batch_size
        ):
            raise CheckpointIntegrityError(
                f"Persisted evaluation geometry mismatch: "
                f"manifest=({child.manifest.eval_seq_len},{child.manifest.eval_batch_size}), "
                f"edge=({edge.eval_seq_len},{edge.eval_batch_size}), "
                f"spec=({expected_seq_len},{expected_batch_size})"
            )

        # Validate finite and consistent validation loss across parent baseline, child manifest, edge, and gate result
        if (
            not math.isfinite(parent.manifest.val_loss)
            or not math.isfinite(child.manifest.val_loss)
            or not math.isfinite(edge.val_loss)
            or not math.isfinite(child.manifest.parent_val_loss)
            or not math.isfinite(edge.parent_val_loss)
        ):
            raise CheckpointIntegrityError("Non-finite val_loss in persisted checkpoint or lineage edge")
        if child.manifest.val_loss != edge.val_loss:
            raise CheckpointIntegrityError(
                f"Persisted child manifest val_loss ({child.manifest.val_loss}) != "
                f"lineage edge val_loss ({edge.val_loss})"
            )
        if child.manifest.parent_val_loss != edge.parent_val_loss:
            raise CheckpointIntegrityError(
                f"Persisted child manifest parent_val_loss ({child.manifest.parent_val_loss}) != "
                f"lineage edge parent_val_loss ({edge.parent_val_loss})"
            )

        max_val_regression = float(round_spec.outer_optimizer_config.get("max_val_regression", 0.05))
        if expected_child_val_loss is not None:
            exp_child = _normalize_finite_loss(expected_child_val_loss, "expected_child_val_loss")
            if child.manifest.val_loss != exp_child or edge.val_loss != exp_child:
                raise CheckpointIntegrityError(
                    f"Persisted val_loss (manifest={child.manifest.val_loss}, edge={edge.val_loss}) "
                    f"does not match validation gate result ({exp_child})"
                )
        if expected_parent_val_loss is not None:
            exp_parent = _normalize_finite_loss(expected_parent_val_loss, "expected_parent_val_loss")
            if child.manifest.parent_val_loss != exp_parent or edge.parent_val_loss != exp_parent:
                raise CheckpointIntegrityError(
                    f"Persisted parent_val_loss (manifest={child.manifest.parent_val_loss}, "
                    f"edge={edge.parent_val_loss}) does not match validation gate parent baseline ({exp_parent})"
                )

        # When parent manifest shares the exact same evaluation context, cross-check same-shard baseline consistency
        if (
            parent.manifest.eval_shard_digest == edge.eval_shard_digest
            and parent.manifest.eval_seq_len == edge.eval_seq_len
            and parent.manifest.eval_batch_size == edge.eval_batch_size
            and abs(edge.parent_val_loss - parent.manifest.val_loss) > 1e-5
        ):
            raise CheckpointIntegrityError(
                f"Persisted same-shard parent_val_loss ({edge.parent_val_loss}) diverges from "
                f"parent manifest val_loss ({parent.manifest.val_loss})"
            )

        if child.manifest.val_loss > edge.parent_val_loss + max_val_regression:
            raise CheckpointIntegrityError(
                f"Persisted child val_loss ({child.manifest.val_loss}) exceeds same-shard parent "
                f"val_loss ({edge.parent_val_loss}) + max_val_regression ({max_val_regression})"
            )

        return edge

    def verify_persisted_edge(
        self,
        parent_checkpoint_digest: str,
        round_id: int,
        child_checkpoint_digest: str,
        round_spec: RoundSpec,
        *,
        expected_parent_val_loss: float | None = None,
        expected_child_val_loss: float | None = None,
        execution_limits: ExecutionLimits | None = None,
    ) -> LineageEdge:
        """Public committed-edge verifier requiring a consistent committed ledger entry in ``applied_rounds.json``."""
        validate_round_id(round_id, error_cls=CheckpointIntegrityError)
        committed_ledger = self.read_committed_ledger()
        key = (parent_checkpoint_digest, round_id)
        committed_child = committed_ledger.get(key)
        if committed_child is None:
            raise CheckpointIntegrityError(
                f"Round ({parent_checkpoint_digest[:12]}..., round_id={round_id}) is not "
                f"durably committed in {APPLIED_ROUNDS_FILENAME}"
            )
        if committed_child != child_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Committed ledger child {committed_child} != expected {child_checkpoint_digest} "
                f"for ({parent_checkpoint_digest[:12]}..., round_id={round_id})"
            )
        parent = self.verify_committed_parent(
            parent_checkpoint_digest, committed_ledger=committed_ledger, execution_limits=execution_limits
        )
        if round_spec.round_id != round_id or round_spec.parent_checkpoint_digest != parent.digest:
            raise CheckpointIntegrityError("RoundSpec does not match committed edge key")
        child = self.load_checkpoint(child_checkpoint_digest, execution_limits=execution_limits)
        return self._verify_edge_records(
            parent, child, round_spec, expected_parent_val_loss, expected_child_val_loss
        )

    def verify_committed_parent(
        self,
        parent_checkpoint_digest: str,
        *,
        committed_ledger: Mapping[tuple[str, int], str] | None = None,
        execution_limits: ExecutionLimits | None = None,
    ) -> CheckpointRecord:
        """Verify that ``parent_checkpoint_digest`` is either a verified genesis or durably committed.

        Enforces fail-closed ancestry back to a verified genesis checkpoint (``round_id == 0``,
        ``parent_checkpoint_digest == GENESIS_DIGEST``, ``lineage_hash == GENESIS_DIGEST``):
        every non-genesis checkpoint must be durably committed as a unique value in
        ``applied_rounds.json`` under its exact ``(parent_checkpoint_digest, round_id)`` key
        with a verified matching persisted ``LineageEdge``.
        """
        parent_ckpt = self.load_checkpoint(
            parent_checkpoint_digest, execution_limits=execution_limits
        )
        ledger = (
            committed_ledger
            if committed_ledger is not None
            else self.read_committed_ledger()
        )
        committed_children = set(ledger.values())

        if len(committed_children) != len(ledger):
            raise CheckpointIntegrityError("Conflicting ledger entries for a single child")
        current = parent_ckpt
        # Each verified edge strictly decreases the round number, ruling out cycles.
        while current.manifest.round_id >= 1:
            cur_digest = current.digest
            cur_manifest = current.manifest
            gp_digest = cur_manifest.parent_checkpoint_digest
            cur_round = cur_manifest.round_id
            if gp_digest == GENESIS_DIGEST or gp_digest == cur_digest:
                raise CheckpointIntegrityError(
                    f"Non-genesis parent checkpoint {cur_digest} (round_id={cur_round}) "
                    f"has invalid parent_checkpoint_digest {gp_digest}"
                )

            expected_key = (gp_digest, cur_round)
            committed_child = ledger.get(expected_key)
            if committed_child is None:
                raise CheckpointIntegrityError(
                    f"Parent checkpoint {cur_digest} "
                    f"(parent={gp_digest[:12]}..., round_id={cur_round}) "
                    f"is not durably committed in {APPLIED_ROUNDS_FILENAME}"
                )
            if committed_child != cur_digest:
                raise CheckpointIntegrityError(
                    f"Conflicting committed ledger entry for ({gp_digest[:12]}..., "
                    f"round_id={cur_round}): ledger has {committed_child}, expected {cur_digest}"
                )
            if current.round_spec is None:
                raise CheckpointIntegrityError(f"No persisted RoundSpec for {cur_digest}")
            ancestor = self.load_checkpoint(gp_digest, execution_limits=execution_limits)
            self._verify_edge_records(ancestor, current, current.round_spec)
            current = ancestor

        cur_digest = current.digest
        cur_manifest = current.manifest

        # Reached round_id == 0: must be a valid verified genesis checkpoint
        if (
            cur_manifest.round_id != 0
            or cur_manifest.parent_checkpoint_digest != GENESIS_DIGEST
            or cur_manifest.lineage_hash != GENESIS_DIGEST
            or current.outer_state
            or current.round_spec is not None
            or cur_manifest.parent_val_loss is not None
        ):
            raise CheckpointIntegrityError(
                f"Root checkpoint {cur_digest} is not a valid genesis checkpoint "
                f"(round_id={cur_manifest.round_id}, "
                f"parent={cur_manifest.parent_checkpoint_digest}, "
                f"lineage={cur_manifest.lineage_hash})"
            )
        if cur_digest in committed_children:
            raise CheckpointIntegrityError(
                f"Genesis checkpoint {cur_digest} conflicts with a committed non-genesis entry "
                f"in {APPLIED_ROUNDS_FILENAME}"
            )
        return parent_ckpt

    def save_genesis(
        self,
        *,
        weights: dict[str, torch.Tensor],
        model_config: ModelConfig,
        val_loss: float,
        eval_shard_digest: str | None = None,
        eval_seq_len: int | None = None,
        eval_batch_size: int | None = None,
    ) -> CheckpointManifest:
        """Persist round-0 genesis checkpoint."""
        return self.save_checkpoint(
            weights=weights,
            outer_state={},
            model_config=model_config,
            round_id=0,
            parent_checkpoint_digest=GENESIS_DIGEST,
            lineage_hash=GENESIS_DIGEST,
            val_loss=val_loss,
            eval_shard_digest=eval_shard_digest,
            eval_seq_len=eval_seq_len,
            eval_batch_size=eval_batch_size,
        )

    def load_checkpoint(
        self,
        digest: str,
        *,
        execution_limits: ExecutionLimits | None = None,
    ) -> CheckpointRecord:
        """Load and strictly verify BLAKE3 integrity, bounds, and tensor schema without following symlinks."""
        try:
            validate_hex_digest(digest, "checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        if execution_limits is not None and not isinstance(execution_limits, ExecutionLimits):
            raise ValidationError("execution_limits must be an ExecutionLimits instance")
        eff_limits = merge_execution_limits(self.execution_limits, execution_limits)

        manifest_raw = read_store_file_bounded(
            self.root_dir,
            ("checkpoints", digest),
            "manifest.json",
            max_bytes=self.max_metadata_bytes,
            missing_ok=False,
        )
        assert manifest_raw is not None
        manifest_data = parse_store_json(manifest_raw, f"manifest.json for {digest}")

        manifest = CheckpointManifest.from_dict(manifest_data)
        if manifest.child_checkpoint_digest != digest:
            raise CheckpointIntegrityError(
                f"Manifest child_checkpoint_digest {manifest.child_checkpoint_digest} != {digest}"
            )

        persisted_spec = None
        if manifest.spec_digest is not None:
            raw = read_store_file_bounded(
                self.root_dir, ("checkpoints", digest), "round_spec.json",
                max_bytes=min(self.max_metadata_bytes, MAX_ROUND_SPEC_BYTES), missing_ok=False,
            )
            if raw is None or blake3_hex(raw) != manifest.spec_digest:
                raise CheckpointIntegrityError("Persisted RoundSpec digest mismatch")
            try:
                persisted_spec = RoundSpec.from_canonical_bytes(raw)
            except (ValidationError, ValueError, OverflowError, RecursionError) as exc:
                raise CheckpointIntegrityError("Invalid persisted RoundSpec") from exc
            verify_spec_binding(manifest, persisted_spec)

        # Parse and bound-check declared architecture in O(1) BEFORE reading/decoding tensors
        # or expanding parameter shape tables (INV-7 / S2).
        try:
            cfg = ModelConfig.from_dict(manifest.model_config)
        except (TypeError, ValidationError, OverflowError) as exc:
            raise CheckpointIntegrityError(
                f"Invalid model_config in checkpoint {digest}: {exc}"
            ) from exc
        cfg.validate_limits(limits=eff_limits)
        declared_param_bytes = cfg.expected_parameter_bytes(4)
        if declared_param_bytes > self.max_tensor_bytes:
            raise CheckpointIntegrityError(
                f"Declared model parameter bytes ({declared_param_bytes}) in checkpoint {digest} "
                f"exceed max_tensor_bytes ({self.max_tensor_bytes})"
            )
        expected_shapes = cfg.expected_parameter_shapes(limits=eff_limits)
        tensor_header_overhead = max(65_536, len(expected_shapes) * 512)
        max_ckpt_file_bytes = min(
            self.max_tensor_bytes, declared_param_bytes + tensor_header_overhead
        )

        w_filename = "weights.safetensors" if manifest.weights_format == "safetensors" else "weights.bin"
        weights_bytes = read_store_file_bounded(
            self.root_dir,
            ("checkpoints", digest),
            w_filename,
            max_bytes=max_ckpt_file_bytes,
            missing_ok=False,
        )
        assert weights_bytes is not None
        if blake3_hex(weights_bytes) != manifest.weights_digest:
            raise CheckpointIntegrityError(
                f"BLAKE3 mismatch for {w_filename} in checkpoint {digest}"
            )

        if manifest.outer_state_format == "empty":
            outer_bytes = b""
        else:
            o_filename = (
                "outer_state.safetensors"
                if manifest.outer_state_format == "safetensors"
                else "outer_state.bin"
            )
            loaded_outer = read_store_file_bounded(
                self.root_dir,
                ("checkpoints", digest),
                o_filename,
                max_bytes=max_ckpt_file_bytes,
                missing_ok=False,
            )
            assert loaded_outer is not None
            outer_bytes = loaded_outer
        if blake3_hex(outer_bytes) != manifest.outer_state_digest:
            raise CheckpointIntegrityError(
                f"BLAKE3 mismatch for outer_state in checkpoint {digest}"
            )

        recomputed = compute_checkpoint_digest(
            weights_bytes,
            outer_bytes,
            cfg,
            round_id=manifest.round_id,
            parent_checkpoint_digest=manifest.parent_checkpoint_digest,
            lineage_hash=manifest.lineage_hash,
            spec_digest=manifest.spec_digest,
            val_loss=manifest.val_loss,
            parent_val_loss=manifest.parent_val_loss,
            eval_shard_digest=manifest.eval_shard_digest,
            eval_seq_len=manifest.eval_seq_len,
            eval_batch_size=manifest.eval_batch_size,
        )
        if recomputed != digest:
            raise CheckpointIntegrityError(
                f"Recomputed checkpoint digest {recomputed} != expected {digest}"
            )

        raw_weights = deserialize_tensors(
            weights_bytes,
            manifest.weights_format,
            expected_shapes=expected_shapes,
            max_header_bytes=tensor_header_overhead,
        )
        outer_state = deserialize_tensors(
            outer_bytes,
            manifest.outer_state_format,
            expected_shapes=(
                None if manifest.outer_state_format == "empty" else expected_shapes
            ),
            max_header_bytes=tensor_header_overhead,
        )

        # Strictly validate checkpoint weights and optimizer state against bounded ModelConfig (INV-7/S2)
        cfg.validate_parameter_state(
            raw_weights,
            label="weights",
            allow_empty=False,
            require_finite=True,
            error_cls=CheckpointIntegrityError,
            limits=eff_limits,
        )
        cfg.validate_parameter_state(
            outer_state,
            label="outer_state",
            allow_empty=(manifest.outer_state_format == "empty"),
            require_finite=True,
            error_cls=CheckpointIntegrityError,
            limits=eff_limits,
        )

        weights = ModelStateDict(raw_weights, model_config=cfg)
        _register_verified_checkpoint_config(manifest)
        return CheckpointRecord(manifest, weights, outer_state, persisted_spec)

    def verify_lineage_chain(
        self,
        checkpoint_digests: list[str] | tuple[str, ...],
        round_specs: list[RoundSpec] | tuple[RoundSpec, ...],
        *,
        execution_limits: ExecutionLimits | None = None,
    ) -> bool:
        """Verify an entire genesis -> ... -> tip committed BLAKE3 checkpoint lineage chain (fail-closed)."""
        if len(checkpoint_digests) != len(round_specs) + 1:
            raise CheckpointIntegrityError(
                f"Expected {len(round_specs) + 1} checkpoints for {len(round_specs)} rounds, "
                f"got {len(checkpoint_digests)}"
            )
        # Snapshot the single atomic commit ledger up front; every non-genesis edge MUST be committed.
        committed_ledger = self.read_committed_ledger()

        parent = self.verify_committed_parent(
            checkpoint_digests[0], committed_ledger=committed_ledger, execution_limits=execution_limits
        )
        if parent.manifest.round_id != 0:
            raise CheckpointIntegrityError("Chain must begin at genesis")

        for idx, spec in enumerate(round_specs, start=1):
            parent_digest = checkpoint_digests[idx - 1]
            child_digest = checkpoint_digests[idx]
            if child_digest == parent_digest:
                raise CheckpointIntegrityError(
                    f"Round {spec.round_id} child digest equals parent digest {parent_digest}"
                )
            if spec.parent_checkpoint_digest != parent_digest:
                raise CheckpointIntegrityError(
                    f"Round {spec.round_id} spec parent {spec.parent_checkpoint_digest} "
                    f"!= chain parent {parent_digest}"
                )
            committed_child = committed_ledger.get((parent_digest, spec.round_id))
            if committed_child is None:
                raise CheckpointIntegrityError(
                    f"Round ({parent_digest[:12]}..., round_id={spec.round_id}) is not "
                    f"durably committed in {APPLIED_ROUNDS_FILENAME}"
                )
            if committed_child != child_digest:
                raise CheckpointIntegrityError(
                    f"Committed ledger child {committed_child} != chain child {child_digest} "
                    f"for ({parent_digest[:12]}..., round_id={spec.round_id})"
                )
            child = self.load_checkpoint(child_digest, execution_limits=execution_limits)
            self._verify_edge_records(parent, child, spec)
            parent = child
        return True

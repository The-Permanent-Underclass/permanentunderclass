"""Local JSON and header-only safetensors readers. Never open a remote model."""

import json
import math
import os
import stat
import struct
from contextlib import contextmanager
from pathlib import Path

_MAX_JSON_BYTES = 100_000_000
_MAX_TENSOR_RANK = 16
_MAX_TENSOR_NAME_BYTES = 4096
_MAX_DESCRIPTOR_BYTES = 24 << 20


class InputError(ValueError):
    """CLI-safe validation failure. Use only fixed text and schema field names."""


class PlanningError(Exception):
    """A well-formed request did not yield a plan."""


class Infeasible(PlanningError):
    reason = 'infeasible'


class InsufficientEvidence(PlanningError):
    reason = 'insufficient_evidence'


class SearchExhausted(PlanningError):
    reason = 'search_exhausted'


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise InputError(f"{field} must be an integer >= {minimum}")
    return value


def mapping(value, field):
    if not isinstance(value, dict):
        raise InputError(f"{field} must be an object")
    return value


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError("duplicate JSON key")
        result[key] = value
    return result


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise InputError("non-finite JSON number")
    return number


def _decode(data):
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique,
                      parse_float=_finite, parse_constant=_finite)


@contextmanager
def _regular_file(path, *, from_index):
    def opener(name, flags):
        # A manifest sibling can be replaced between lstat and open. Never
        # follow the replacement symlink or wait for a FIFO writer on POSIX.
        if from_index:
            flags |= getattr(os, "O_NOFOLLOW", 0)
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    try:
        # Do not prefetch tensor payload bytes while reading the header.
        with open(os.fspath(path), "rb", buffering=0, opener=opener) as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise InputError("expected a regular input file")
            yield stream, info.st_size
    except OSError:
        # OSError includes the filename, which may itself be a route marker.
        raise InputError("cannot access local file") from None


def read_json(path, *, from_index=False):
    with _regular_file(path, from_index=from_index) as (stream, length):
        if length > _MAX_JSON_BYTES:
            raise InputError("JSON exceeds metadata size limit")
        # Bound the read even if the file grows after fstat.
        data = stream.read(length)
        if len(data) != length or stream.read(1):
            raise InputError("JSON size changed during read")
    return _decode(data)


def elements(shape):
    if not isinstance(shape, list):
        raise InputError("expected tensor shape array")
    if len(shape) > _MAX_TENSOR_RANK:
        raise InputError("tensor rank exceeds maximum")
    # Stop multiplying as soon as the element count exceeds the format's
    # 64-bit address space. A compact shape can otherwise grow a huge bigint.
    count = 1
    for dim in shape:
        count *= integer(dim, "tensor dimension", 1)
        if count.bit_length() > 64:
            raise InputError("tensor element count exceeds 64 bits")
    return count


# Bits per on-disk element, not the planner's effective quantization rates.
_BITS = {
    "F64": 64, "U64": 64, "I64": 64, "F32": 32, "U32": 32, "I32": 32,
    "BF16": 16, "F16": 16, "I16": 16, "U16": 16, "I8": 8, "U8": 8,
    "BOOL": 8, "F8_E4M3": 8, "F8_E5M2": 8, "F8_E8M0": 8, "F4": 4,
}


def _header(path, remaining):
    with _regular_file(path, from_index=True) as (stream, size):
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise InputError("truncated safetensors prefix")
        length, = struct.unpack("<Q", prefix)
        payload = size - 8 - length
        if length > _MAX_JSON_BYTES or payload < 0:
            raise InputError("invalid safetensors header length")
        raw = stream.read(length)
        if len(raw) != length:
            raise InputError("truncated safetensors header")
        header = mapping(_decode(raw), "safetensors header")

    metadata = mapping(header.pop("__metadata__", {}), "safetensors metadata")
    if not all(isinstance(value, str) for value in metadata.values()):
        raise InputError("expected string values in safetensors metadata")
    spans = []
    for name, info in header.items():
        info = mapping(info, "tensor descriptor")
        offsets = info.get("data_offsets")
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise InputError("invalid safetensors offsets")
        start, end = (integer(i, "offset") for i in offsets)
        dtype = info.get("dtype")
        bits = _BITS.get(dtype) if isinstance(dtype, str) else None
        if not bits or elements(info.get("shape")) * bits != (end - start) * 8:
            raise InputError("inconsistent safetensors dtype, shape or offsets")
        # pu-shards SourceDescriptorBudget on 64-bit targets: a 64-byte
        # slot, UTF-8 name and u64 axes, plus 32 per nonempty allocation.
        if not name or len(name) > _MAX_TENSOR_NAME_BYTES:
            raise InputError('invalid tensor name length')
        name_bytes = len(name.encode('utf-8'))
        if name_bytes > _MAX_TENSOR_NAME_BYTES:
            raise InputError('invalid tensor name length')
        rank = len(info['shape'])
        remaining -= 64 + 32 + name_bytes + (32 + 8 * rank if rank else 0)
        if remaining < 0:
            raise InputError('model tensor descriptor budget exceeded')
        spans.append((start, end, name))
    cursor = 0
    for start, end, _ in sorted(spans):
        if start != cursor:
            raise InputError("overlap or hole in safetensors payload")
        cursor = end
    if cursor != payload:
        raise InputError("safetensors payload length mismatch")
    return header, remaining


def _local(directory, filename, *, optional=False):
    # A weight_map is data, not authority to open arbitrary paths or URLs.
    if not isinstance(filename, str) or not filename or any(c in filename for c in "/\\:\0"):
        raise InputError("expected a local shard filename")
    path = directory / filename
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        if optional:
            return None
        raise InputError("missing file beside index") from None
    except (OSError, UnicodeError):
        raise InputError("invalid filename beside index") from None
    if not stat.S_ISREG(mode):
        raise InputError("expected regular file beside index")
    return path


def tensor_metadata(index_path):
    index = mapping(read_json(index_path), "index")
    weights = mapping(index.get("weight_map"), "weight_map")
    if not weights:
        raise InputError("empty weight_map")
    metadata = mapping(index.get("metadata", {}), "metadata")
    if "total_size" in metadata:
        integer(metadata["total_size"], "total_size", 1)
    directory = Path(index_path).parent

    def sidecar(key):
        if key in index or key in metadata:
            values = index.get(key, metadata.get(key))
            if isinstance(values, str):
                if not values.endswith(".json"):
                    raise InputError("expected a JSON tensor sidecar")
                values = read_json(_local(directory, values), from_index=True)
        else:
            path = _local(directory, key + ".json", optional=True)
            values = read_json(path, from_index=True) if path is not None else {}
        if mapping(values, key).keys() - weights.keys():
            raise InputError("sidecar contains unknown tensors")
        return values

    sizes = {k: integer(v, "tensor_bytes", 1) for k, v in sidecar("tensor_bytes").items()}
    shapes = sidecar("tensor_shapes")
    for shape in shapes.values():
        elements(shape)
    active = {k: integer(v, "tensor_active_bytes") for k, v in sidecar("tensor_active_bytes").items()}
    dtypes = sidecar("tensor_dtypes")
    if not all(isinstance(v, str) for v in dtypes.values()):
        raise InputError("invalid tensor dtype")
    shards = {}
    for name, filename in weights.items():
        if not isinstance(filename, str):
            raise InputError("invalid shard name")
        shards.setdefault(filename, []).append(name)
    descriptors = {}
    remaining = _MAX_DESCRIPTOR_BYTES
    for filename, names in shards.items():
        path = _local(directory, filename, optional=True)
        if path is not None and path.suffix == ".safetensors":
            header, remaining = _header(path, remaining)
            # Check both directions: ignoring an unindexed tensor would
            # silently undercount the shard. Never print the set difference.
            if header.keys() != set(names):
                raise InputError("index disagrees with safetensors tensor list")
            for name in names:  # Reuse index keys rather than retaining header strings.
                info = header[name]
                start, end = info['data_offsets']
                size = end - start
                if sizes.get(name, size) != size:
                    raise InputError("index disagrees with safetensors header")
                sizes[name] = size
                descriptors[name] = (info['dtype'], tuple(info['shape']))
            del header, info
    return weights, sizes, shapes, active, dtypes, descriptors

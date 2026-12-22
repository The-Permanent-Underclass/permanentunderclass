"""Deterministic BLAKE3-256 hashing and canonical lineage/commitment helpers.

Uses the native ``blake3`` extension when installed and falls back to a
spec-compliant pure-Python BLAKE3-256 implementation with zero external
dependencies.
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Mapping
from typing import Any

try:
    import blake3 as _blake3_mod  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - fallback tested directly
    _blake3_mod = None

# Official BLAKE3 constants
_BLOCK_LEN = 64
_CHUNK_LEN = 1024
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3
_MASK32 = 0xFFFFFFFF

_IV = (
    0x6A09E667,
    0xBB67AE85,
    0x3C6EF372,
    0xA54FF53A,
    0x510E527F,
    0x9B05688C,
    0x1F83D9AB,
    0x5BE0CD19,
)

_MSG_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)

# Official BLAKE3-256 test vectors
_TV_EMPTY = "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
_TV_ABC = "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85"

LINEAGE_DOMAIN = b"pu-lineage-v1"
COMMIT_DOMAIN = b"pu-diloco-commit-v1"
SHARD_ASSIGN_DOMAIN = b"pu-shard-assign-v1"
WORKER_SEED_DOMAIN = b"pu-worker-seed-v1"
AUDIT_SELECT_DOMAIN = b"pu-audit-select-v1"
AUDIT_RANK_DOMAIN = b"pu-audit-rank-v1"
DATASET_MANIFEST_DOMAIN = b"pu-dataset-manifest-v1"


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & _MASK32


def _g(state: list[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _round(state: list[int], m: list[int]) -> None:
    # Columns
    _g(state, 0, 4, 8, 12, m[0], m[1])
    _g(state, 1, 5, 9, 13, m[2], m[3])
    _g(state, 2, 6, 10, 14, m[4], m[5])
    _g(state, 3, 7, 11, 15, m[6], m[7])
    # Diagonals
    _g(state, 0, 5, 10, 15, m[8], m[9])
    _g(state, 1, 6, 11, 12, m[10], m[11])
    _g(state, 2, 7, 8, 13, m[12], m[13])
    _g(state, 3, 4, 9, 14, m[14], m[15])


def _compress(
    chaining_value: list[int],
    block_words: list[int],
    counter: int,
    block_len: int,
    flags: int,
) -> list[int]:
    state = [
        chaining_value[0],
        chaining_value[1],
        chaining_value[2],
        chaining_value[3],
        chaining_value[4],
        chaining_value[5],
        chaining_value[6],
        chaining_value[7],
        _IV[0],
        _IV[1],
        _IV[2],
        _IV[3],
        counter & _MASK32,
        (counter >> 32) & _MASK32,
        block_len & _MASK32,
        flags & _MASK32,
    ]
    m = list(block_words)
    for r in range(7):
        _round(state, m)
        if r < 6:
            m = [m[i] for i in _MSG_PERMUTATION]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= chaining_value[i]
    return state


def _words_from_le_bytes(block: bytes) -> list[int]:
    if len(block) < _BLOCK_LEN:
        block = block + b"\x00" * (_BLOCK_LEN - len(block))
    return list(struct.unpack("<16I", block))


class _Output:
    __slots__ = ("input_cv", "block_words", "counter", "block_len", "flags")

    def __init__(
        self,
        input_cv: list[int],
        block_words: list[int],
        counter: int,
        block_len: int,
        flags: int,
    ) -> None:
        self.input_cv = input_cv
        self.block_words = block_words
        self.counter = counter
        self.block_len = block_len
        self.flags = flags

    def chaining_value(self) -> list[int]:
        return _compress(
            self.input_cv,
            self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        )[:8]

    def root_digest_32(self) -> bytes:
        words = _compress(
            self.input_cv,
            self.block_words,
            0,
            self.block_len,
            self.flags | _ROOT,
        )[:8]
        return struct.pack("<8I", *words)


class _ChunkState:
    __slots__ = (
        "chaining_value",
        "chunk_counter",
        "block",
        "blocks_compressed",
        "flags",
    )

    def __init__(self, key_words: list[int], chunk_counter: int, flags: int) -> None:
        self.chaining_value = list(key_words)
        self.chunk_counter = chunk_counter
        self.block = bytearray()
        self.blocks_compressed = 0
        self.flags = flags

    def length(self) -> int:
        return _BLOCK_LEN * self.blocks_compressed + len(self.block)

    def start_flag(self) -> int:
        return _CHUNK_START if self.blocks_compressed == 0 else 0

    def update(self, data: memoryview) -> None:
        offset = 0
        total = len(data)
        while offset < total:
            if len(self.block) == _BLOCK_LEN:
                block_words = _words_from_le_bytes(bytes(self.block))
                self.chaining_value = _compress(
                    self.chaining_value,
                    block_words,
                    self.chunk_counter,
                    _BLOCK_LEN,
                    self.flags | self.start_flag(),
                )[:8]
                self.blocks_compressed += 1
                self.block.clear()
            take = min(_BLOCK_LEN - len(self.block), total - offset)
            self.block.extend(data[offset : offset + take])
            offset += take

    def output(self) -> _Output:
        block_words = _words_from_le_bytes(bytes(self.block))
        return _Output(
            list(self.chaining_value),
            block_words,
            self.chunk_counter,
            len(self.block),
            self.flags | self.start_flag() | _CHUNK_END,
        )


def _parent_output(
    left_cv: list[int],
    right_cv: list[int],
    key_words: list[int],
    flags: int,
) -> _Output:
    return _Output(list(key_words), left_cv + right_cv, 0, _BLOCK_LEN, _PARENT | flags)


def _parent_cv(
    left_cv: list[int],
    right_cv: list[int],
    key_words: list[int],
    flags: int,
) -> list[int]:
    return _parent_output(left_cv, right_cv, key_words, flags).chaining_value()


def blake3_pure(data: bytes | bytearray | memoryview) -> bytes:
    """Pure-Python BLAKE3-256 digest (32 bytes)."""
    view = memoryview(data)
    if view.ndim != 1 or view.format != "B":
        view = view.cast("B")
    key_words = list(_IV)
    chunk_state = _ChunkState(key_words, 0, 0)
    cv_stack: list[list[int]] = []

    offset = 0
    total = len(view)
    while offset < total:
        if chunk_state.length() == _CHUNK_LEN:
            chunk_cv = chunk_state.output().chaining_value()
            total_chunks = chunk_state.chunk_counter + 1
            new_cv = chunk_cv
            while (total_chunks & 1) == 0:
                new_cv = _parent_cv(cv_stack.pop(), new_cv, key_words, 0)
                total_chunks >>= 1
            cv_stack.append(new_cv)
            chunk_state = _ChunkState(key_words, chunk_state.chunk_counter + 1, 0)

        take = min(_CHUNK_LEN - chunk_state.length(), total - offset)
        chunk_state.update(view[offset : offset + take])
        offset += take

    output = chunk_state.output()
    while cv_stack:
        output = _parent_output(cv_stack.pop(), output.chaining_value(), key_words, 0)
    return output.root_digest_32()


def blake3_digest(data: bytes | bytearray | memoryview) -> bytes:
    """Return 32-byte BLAKE3-256 digest using native extension if available."""
    if _blake3_mod is not None:
        return _blake3_mod.blake3(data).digest()
    return blake3_pure(data)


def blake3_hex(data: bytes | bytearray | memoryview) -> str:
    """Return 64-character lowercase hexadecimal BLAKE3-256 digest."""
    return blake3_digest(data).hex()


def validate_hex_digest(digest: str, name: str = "digest") -> bytes:
    """Validate that ``digest`` is a 64-character lowercase hex string and return its 32 bytes."""
    if not isinstance(digest, str) or len(digest) != 64 or digest != digest.lower():
        raise ValueError(f"{name} must be a 64-char lowercase hex string, got {digest!r}")
    try:
        raw = bytes.fromhex(digest)
    except ValueError as exc:
        raise ValueError(f"{name} is not valid hexadecimal: {digest!r}") from exc
    if len(raw) != 32:
        raise ValueError(f"{name} must decode to 32 bytes")
    return raw


def _to_plain_json_obj(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _to_plain_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_plain_json_obj(v) for v in obj]
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministically serialize a JSON-compatible object to UTF-8 bytes."""
    return json.dumps(
        _to_plain_json_obj(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")


def compute_lineage_hash(
    parent_checkpoint_digest: str,
    dataset_manifest_digest: str,
    round_id: int,
    hyperparams_hash: bytes,
) -> str:
    """Compute deterministic BLAKE3 checkpoint lineage digest (INV-6, R13).

    Formula:
        BLAKE3("pu-lineage-v1" || parent_checkpoint_bytes || dataset_manifest_bytes
               || u64_le(round_id) || hyperparams_hash)
    """
    parent_bytes = validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
    dataset_bytes = validate_hex_digest(dataset_manifest_digest, "dataset_manifest_digest")
    if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 0:
        raise ValueError(f"round_id must be a non-negative integer, got {round_id!r}")
    if not isinstance(hyperparams_hash, (bytes, bytearray)) or len(hyperparams_hash) != 32:
        raise ValueError("hyperparams_hash must be 32 bytes")

    payload = (
        LINEAGE_DOMAIN
        + parent_bytes
        + dataset_bytes
        + struct.pack("<Q", round_id)
        + bytes(hyperparams_hash)
    )
    return blake3_hex(payload)


def compute_commit_digest(
    round_id: int,
    worker_id: str,
    compressed_delta_digest: str | bytes,
    local_loss: float,
) -> str:
    """Compute deterministic BLAKE3 worker commitment digest.

    Formula:
        BLAKE3("pu-diloco-commit-v1" || u64_le(round_id) || worker_id_bytes
               || compressed_delta_digest || f64_le(local_loss))
    """
    if not isinstance(round_id, int) or isinstance(round_id, bool) or round_id < 1:
        raise ValueError(f"round_id must be an integer >= 1, got {round_id!r}")
    if not isinstance(worker_id, str) or not worker_id:
        raise ValueError("worker_id must be a non-empty string")
    if isinstance(compressed_delta_digest, str):
        delta_bytes = validate_hex_digest(compressed_delta_digest, "compressed_delta_digest")
    elif isinstance(compressed_delta_digest, (bytes, bytearray)) and len(compressed_delta_digest) == 32:
        delta_bytes = bytes(compressed_delta_digest)
    else:
        raise ValueError("compressed_delta_digest must be a 64-char hex string or 32 bytes")
    if not isinstance(local_loss, (int, float)) or isinstance(local_loss, bool) or not math.isfinite(float(local_loss)):
        raise ValueError(f"local_loss must be a finite float, got {local_loss!r}")

    payload = (
        COMMIT_DOMAIN
        + struct.pack("<Q", round_id)
        + worker_id.encode("utf-8")
        + delta_bytes
        + struct.pack("<d", float(local_loss))
    )
    return blake3_hex(payload)


def _self_test_blake3() -> None:
    """Verify the pure-Python BLAKE3 fallback against official test vectors."""
    if blake3_pure(b"").hex() != _TV_EMPTY:
        raise RuntimeError("Pure-Python BLAKE3 failed empty test vector")
    if blake3_pure(b"abc").hex() != _TV_ABC:
        raise RuntimeError("Pure-Python BLAKE3 failed 'abc' test vector")


_self_test_blake3()

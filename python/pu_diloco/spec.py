"""Cryptographic RoundSpec, Commitment, results, and structured errors for pu-diloco."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any

from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    compute_commit_digest,
    compute_lineage_hash,
    validate_hex_digest,
)

GENESIS_DIGEST = "0" * 64
MAX_ROUND_SPEC_BYTES = 128 * 1024
MAX_ROSTER_ENTRIES = 1024
MAX_ID_BYTES = 256
# TinyCausalLM uses unsigned bytes directly as embedding indices and loss targets.
BYTE_VOCAB_SIZE = 1 << 8

REQUIRED_INNER_KEYS = ("lr", "weight_decay", "clip_norm", "batch_size", "seq_len")
REQUIRED_OUTER_KEYS = (
    "outer_lr",
    "nesterov_momentum",
    "trim_beta",
    "norm_low_mult",
    "norm_high_mult",
    "norm_clip_mult",
    "min_cosine",
    "compression",
)
OPTIONAL_OUTER_KEYS = (
    "min_quorum", "max_val_regression", "audit_sample_count", "audit_tol",
    "audit_min_cosine", "max_participants", "max_round_bytes",
)
SUPPORTED_COMPRESSIONS = ("fp16", "int8")


class DiLoCoError(Exception):
    """Base exception for all pu-diloco protocol and training errors."""


class ValidationError(DiLoCoError):
    """Invalid RoundSpec, configuration, or protocol state transition."""


class RoundExpiredError(ValidationError):
    """Round operation attempted after RoundSpec.deadline_epoch_ms."""


class DuplicateRoundError(DiLoCoError):
    """Attempt to apply an already-committed (parent_checkpoint_digest, round_id) pair (S9)."""


class DuplicateSubmissionError(DiLoCoError):
    """Worker submitted duplicate commitment or reveal within the same round (S9)."""


class CommitmentMismatchError(DiLoCoError):
    """Opened compressed delta does not match the worker's prior BLAKE3 commitment (S9)."""


class UncommittedWorkerError(DiLoCoError):
    """Worker attempted to open a delta without an accepted prior commitment."""


class MalformedDeltaError(DiLoCoError):
    """Compressed pseudo-gradient wire buffer failed bounded header/payload validation (S2)."""


class InsufficientQuorumError(DiLoCoError):
    """Too few valid workers survived sanity and Byzantine filtering to advance the round."""


class ValidationGateError(DiLoCoError):
    """Candidate child checkpoint degraded held-out validation loss beyond threshold (S9)."""

    def __init__(
        self,
        message: str,
        *,
        parent_val_loss: float,
        child_val_loss: float,
        max_val_regression: float,
    ) -> None:
        super().__init__(message)
        self.parent_val_loss = parent_val_loss
        self.child_val_loss = child_val_loss
        self.max_val_regression = max_val_regression


class ReplayAuditError(DiLoCoError):
    """Worker update failed deterministic replay audit beyond numerical tolerance (S9)."""


class AuditConfigurationError(ValidationError):
    """Replay lacks a verified parent model or a compatible local arithmetic profile."""


class ResourceLimitError(ValidationError):
    """Local host batch, token, memory, or step/time admission cap was exceeded (INV-7)."""


class CheckpointIntegrityError(DiLoCoError):
    """Checkpoint failed BLAKE3 digest or manifest integrity verification (S2/INV-2)."""


def validate_round_id(
    value: object,
    *,
    allow_genesis: bool = False,
    error_cls: type[DiLoCoError] = ValidationError,
) -> None:
    """Require a wire-representable round key before equality, lookup or encoding."""
    minimum = 0 if allow_genesis else 1
    if type(value) is not int or not minimum <= value < 2**64:
        raise error_cls(f"round_id must be a u64 integer >= {minimum}")


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if type(value) is not int:
        raise ValidationError(f"{name} must be an integer")
    if min_value is not None and value < min_value:
        raise ValidationError(f"{name} must be >= {min_value}")
    return value


def _require_finite_float(
    value: Any,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if type(value) not in (int, float):
        raise ValidationError(f"{name} must be a finite number")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValidationError(f"{name} must fit a finite float") from exc
    if not math.isfinite(fval):
        raise ValidationError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if (fval <= min_value) if min_exclusive else (fval < min_value):
            op = ">" if min_exclusive else ">="
            raise ValidationError(f"{name} must be {op} {min_value}, got {fval}")
    if max_value is not None:
        if (fval >= max_value) if max_exclusive else (fval > max_value):
            op = "<" if max_exclusive else "<="
            raise ValidationError(f"{name} must be {op} {max_value}, got {fval}")
    return fval


@dataclass(frozen=True)
class ExecutionLimits:
    """Local host admission caps enforced before training, evaluation, or replay allocations (INV-7)."""

    max_batch_size: int = 256
    max_seq_len: int = 2048
    max_tokens_per_step: int = 32_768
    max_inner_steps_H: int = 1024
    max_total_tokens_per_round: int = 4_194_304
    max_attention_bytes: int = 128 * 1024 * 1024
    max_activation_bytes: int = 256 * 1024 * 1024
    max_shard_bytes: int = 64 * 1024 * 1024
    max_wall_time_s: float = 300.0
    max_model_layers: int = 256
    max_model_dim: int = 65_536
    max_vocab_size: int = 524_288
    max_model_heads: int = 256
    max_parameter_bytes: int = 256 * 1024 * 1024
    # Independent of the compressed wire cap: one retained FP32 vector per worker.
    max_gather_bytes: int = 256 * 1024 * 1024

    def __post_init__(self) -> None:
        _require_strict_int(self.max_batch_size, "max_batch_size", min_value=1)
        _require_strict_int(self.max_seq_len, "max_seq_len", min_value=2)
        _require_strict_int(self.max_tokens_per_step, "max_tokens_per_step", min_value=2)
        _require_strict_int(self.max_inner_steps_H, "max_inner_steps_H", min_value=1)
        _require_strict_int(
            self.max_total_tokens_per_round, "max_total_tokens_per_round", min_value=2
        )
        _require_strict_int(self.max_attention_bytes, "max_attention_bytes", min_value=1)
        _require_strict_int(self.max_activation_bytes, "max_activation_bytes", min_value=1)
        _require_strict_int(self.max_shard_bytes, "max_shard_bytes", min_value=1)
        _require_finite_float(
            self.max_wall_time_s, "max_wall_time_s", min_value=0.0, min_exclusive=True
        )
        _require_strict_int(self.max_model_layers, "max_model_layers", min_value=1)
        _require_strict_int(self.max_model_dim, "max_model_dim", min_value=8)
        _require_strict_int(self.max_vocab_size, "max_vocab_size", min_value=2)
        _require_strict_int(self.max_model_heads, "max_model_heads", min_value=1)
        _require_strict_int(self.max_parameter_bytes, "max_parameter_bytes", min_value=1)
        _require_strict_int(self.max_gather_bytes, "max_gather_bytes", min_value=1)


DEFAULT_EXECUTION_LIMITS = ExecutionLimits()


def merge_execution_limits(*candidates: ExecutionLimits | None) -> ExecutionLimits:
    """Return the strictest field-by-field intersection of all provided ``ExecutionLimits``."""
    active: list[ExecutionLimits] = []
    for item in candidates:
        if item is None:
            continue
        if not isinstance(item, ExecutionLimits):
            raise ValidationError("execution_limits must be an ExecutionLimits instance")
        active.append(item)
    if not active:
        return DEFAULT_EXECUTION_LIMITS
    if len(active) == 1:
        return active[0]
    return ExecutionLimits(**{
        f.name: min(getattr(lim, f.name) for lim in active) for f in fields(ExecutionLimits)
    })


def snapshot_flat_bytes(
    raw: Any,
    *,
    label: str = "data",
    max_bytes: int | None = None,
    min_bytes: int = 0,
) -> bytes:
    """Validate flat 1D unsigned-byte layout and exact byte count BEFORE hashing or copying.

    Accepts exact ``bytes`` (returned without copying), exact ``bytearray`` (copied once),
    or a 1D C-contiguous uint8 (``format == 'B'``, ``itemsize == 1``) ``memoryview``
    (copied once). Rejects shaped, multi-byte, strided, released, or oversized views
    before any hash or payload copy (INV-6, INV-7, S2, S9).
    """
    if max_bytes is not None:
        _require_strict_int(max_bytes, "max_bytes", min_value=0)
    _require_strict_int(min_bytes, "min_bytes", min_value=0)

    raw_type = type(raw)
    if raw_type is bytes:
        nbytes = len(raw)
        if max_bytes is not None and nbytes > max_bytes:
            raise ResourceLimitError(
                f"{label} length ({nbytes}) exceeds local max_shard_bytes ({max_bytes})"
            )
        if nbytes < min_bytes:
            raise ValidationError(f"{label} length ({nbytes}) must be >= {min_bytes}")
        return raw

    if raw_type in (bytearray, memoryview):
        # Hold a private export from length check through copy. A concurrent
        # resize or release cannot turn an admitted buffer into a larger one.
        try:
            with memoryview(raw) as view:
                if (view.ndim != 1 or view.itemsize != 1 or view.format != "B"
                        or not view.c_contiguous):
                    raise ValidationError(
                        f"{label} must be flat immutable bytes or a 1D C-contiguous uint8 ('B') "
                        f"memoryview, got memoryview(ndim={view.ndim}, format={view.format!r}, "
                        f"itemsize={view.itemsize}, c_contiguous={view.c_contiguous}, nbytes={view.nbytes})"
                    )
                if max_bytes is not None and view.nbytes > max_bytes:
                    raise ResourceLimitError(
                        f"{label} length ({view.nbytes}) exceeds local max_shard_bytes ({max_bytes})"
                    )
                if view.nbytes < min_bytes:
                    raise ValidationError(f"{label} length ({view.nbytes}) must be >= {min_bytes}")
                return view.tobytes()
        except ValueError as exc:
            raise ValidationError(f"{label} is an invalid or released memoryview: {exc}") from exc

    raise ValidationError(
        f"{label} must be immutable bytes, bytearray, or 1D C-contiguous uint8 memoryview, "
        f"got {raw_type.__name__}"
    )


@dataclass(frozen=True)
class WeightRows:
    """Uniformly packed rows in a shard; resident_rows is the peak live set, not an average."""

    dtype: str
    rows: int
    width: int
    resident_rows: int
    trainable: bool

    def checked_row_bytes(self) -> int:
        """Validate one packed group before multiplying either row count by its stride."""
        if type(self.trainable) is not bool:
            raise ValidationError("trainable must be a boolean")
        for dim in (self.rows, self.width):
            if type(dim) is not int or not 1 <= dim < 2**64:
                raise ValidationError("Weight dimensions must be positive u64 integers")
        if type(self.resident_rows) is not int or not 0 <= self.resident_rows <= self.rows:
            raise ValidationError("resident_rows must lie within the stored row count")
        if type(self.dtype) is not str or self.dtype not in ("FP32", "BF16", "FP16", "MXFP4", "MXFP8"):
            raise ValidationError("Unsupported packed weight dtype")
        if self.dtype in ("MXFP4", "MXFP8"):
            # One E8M0 scale per 32 values. Pad each row independently.
            return ((self.width + 31) // 32) * (17 if self.dtype == "MXFP4" else 33)
        return self.width * (4 if self.dtype == "FP32" else 2)


@dataclass(frozen=True)
class ShardBudget:
    """Packed storage, live weights, cut/state buffers and decoded outer updates, in bytes."""

    storage_bytes: int
    resident_weight_bytes: int
    boundary_bytes: int
    router_bytes: int
    state_bytes: int
    update_bytes: int
    gather_bytes: int

    @property
    def active_bytes(self) -> int:
        return self.resident_weight_bytes + self.boundary_bytes + self.router_bytes + self.state_bytes


def preflight_training_shard(
    round_spec: RoundSpec,
    *,
    weights: tuple[WeightRows, ...],
    boundary_shape: tuple[int, ...],
    boundary_dtype: str,
    max_storage_bytes: int,
    max_active_bytes: int,
    kv_bytes_per_token: int = 0,
    recurrent_bytes_per_sequence: int = 0,
    num_experts: int = 0,
    top_k: int = 0,
    limits: ExecutionLimits = DEFAULT_EXECUTION_LIMITS,
) -> ShardBudget:
    """Check a manifest slice against the round before loading tensors.

    boundary_shape is the full per-token cut (including mHC/AttnRes streams).
    KV and recurrent counts are additive across the assigned layers. Active
    bytes cover live packed rows and cut/state buffers, not autograd workspace.
    The coordinator gathers FP32 deltas for all trainable rows, even paged ones.
    """
    if not isinstance(limits, ExecutionLimits):
        raise ValidationError("limits must be an ExecutionLimits instance")
    if type(round_spec) is not RoundSpec or not round_spec.worker_roster:
        raise ValidationError("Shard admission requires a pinned worker roster")
    if type(weights) is not tuple or not 1 <= len(weights) <= 4096:
        raise ValidationError("Expected 1 to 4096 packed weight groups")
    if type(boundary_shape) is not tuple or not 1 <= len(boundary_shape) <= 8:
        raise ValidationError("Invalid per-token boundary shape")
    if type(boundary_dtype) is not str or boundary_dtype not in ("BF16", "FP32"):
        raise ValidationError("Expected a BF16 or FP32 boundary")
    for dim in boundary_shape:
        _require_strict_int(dim, "boundary dimension", min_value=1)
        if dim >= 2**32:
            raise ValidationError("Boundary dimension exceeds u32")
    for value in (kv_bytes_per_token, recurrent_bytes_per_sequence, num_experts, top_k):
        _require_strict_int(value, "shard state or routing count", min_value=0)
        if value >= 2**64:
            raise ValidationError("Shard counts must fit u64")
    if (num_experts == 0) != (top_k == 0) or top_k > min(32, num_experts) or num_experts > 2**31:
        raise ValidationError("Expected dense routing or 1 <= top_k <= min(32, num_experts) with int32 IDs")
    _require_strict_int(max_storage_bytes, "max_storage_bytes", min_value=1)
    _require_strict_int(max_active_bytes, "max_active_bytes", min_value=1)
    batch = round_spec.inner_optimizer_config["batch_size"]
    length = round_spec.inner_optimizer_config["seq_len"]
    validate_batch_limits(batch_size=batch, seq_len=length, limits=limits)
    tokens = batch * length
    storage = resident = update = 0
    for group in weights:
        if type(group) is not WeightRows:
            raise ValidationError("Invalid weight group")
        stride = group.checked_row_bytes()
        storage += group.rows * stride
        resident += group.resident_rows * stride
        if group.trainable:
            update += group.rows * group.width * 4

    budget = ShardBudget(
        storage_bytes=storage, resident_weight_bytes=resident,
        boundary_bytes=tokens * math.prod(boundary_shape) * (4 if boundary_dtype == "FP32" else 2),
        router_bytes=tokens * top_k * 8,  # int32 ID + FP32 gate
        state_bytes=tokens * kv_bytes_per_token + batch * recurrent_bytes_per_sequence,
        update_bytes=update, gather_bytes=update * len(round_spec.worker_roster),
    )
    for used, cap, name in (
        (storage, max_storage_bytes, "max_storage_bytes"),
        (resident, limits.max_parameter_bytes, "max_parameter_bytes"),
        (budget.active_bytes - resident, limits.max_activation_bytes, "max_activation_bytes"),
        (budget.active_bytes, max_active_bytes, "max_active_bytes"),
        (budget.gather_bytes, limits.max_gather_bytes, "max_gather_bytes"),
    ):
        if used > cap:
            raise ResourceLimitError(f"Training shard requires {used} bytes, exceeds {name} ({cap} bytes)")
    return budget


def estimate_model_parameter_bytes(
    *,
    vocab_size: int,
    d_model: int,
    n_layers: int,
    d_ff: int,
    dtype_bytes: int = 4,
) -> int:
    """Compute exact total parameter byte size in O(1) without expanding shape tables or tensors."""
    _require_strict_int(vocab_size, "vocab_size", min_value=2)
    _require_strict_int(d_model, "d_model", min_value=8)
    _require_strict_int(n_layers, "n_layers", min_value=1)
    _require_strict_int(d_ff, "d_ff", min_value=8)
    _require_strict_int(dtype_bytes, "dtype_bytes", min_value=1)

    param_count = (
        2 * vocab_size * d_model
        + d_model
        + n_layers * (2 * d_model + 4 * d_model * d_model + 3 * d_model * d_ff)
    )
    return param_count * dtype_bytes


def validate_model_limits(
    *,
    vocab_size: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    d_ff: int,
    dtype_bytes: int = 4,
    limits: ExecutionLimits | None = None,
    max_parameter_bytes: int | None = None,
) -> int:
    """Enforce local architecture and total parameter-byte caps in O(1) before allocation (INV-7)."""
    lim = limits if limits is not None else DEFAULT_EXECUTION_LIMITS
    if not isinstance(lim, ExecutionLimits):
        raise ValidationError("execution_limits must be an ExecutionLimits instance")
    _require_strict_int(vocab_size, "vocab_size", min_value=BYTE_VOCAB_SIZE)
    _require_strict_int(d_model, "d_model", min_value=8)
    _require_strict_int(n_heads, "n_heads", min_value=1)
    _require_strict_int(n_layers, "n_layers", min_value=1)
    _require_strict_int(d_ff, "d_ff", min_value=8)
    _require_strict_int(dtype_bytes, "dtype_bytes", min_value=1)
    if max_parameter_bytes is not None:
        _require_strict_int(max_parameter_bytes, "max_parameter_bytes", min_value=1)

    if n_layers > lim.max_model_layers:
        raise ResourceLimitError(
            f"n_layers ({n_layers}) exceeds local max_model_layers ({lim.max_model_layers})"
        )
    if d_model > lim.max_model_dim:
        raise ResourceLimitError(
            f"d_model ({d_model}) exceeds local max_model_dim ({lim.max_model_dim})"
        )
    if d_ff > lim.max_model_dim:
        raise ResourceLimitError(
            f"d_ff ({d_ff}) exceeds local max_model_dim ({lim.max_model_dim})"
        )
    if vocab_size > lim.max_vocab_size:
        raise ResourceLimitError(
            f"vocab_size ({vocab_size}) exceeds local max_vocab_size ({lim.max_vocab_size})"
        )
    if n_heads > lim.max_model_heads:
        raise ResourceLimitError(
            f"n_heads ({n_heads}) exceeds local max_model_heads ({lim.max_model_heads})"
        )

    param_bytes = estimate_model_parameter_bytes(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        d_ff=d_ff,
        dtype_bytes=dtype_bytes,
    )
    effective_param_cap = (
        min(lim.max_parameter_bytes, max_parameter_bytes)
        if max_parameter_bytes is not None
        else lim.max_parameter_bytes
    )
    if param_bytes > effective_param_cap:
        raise ResourceLimitError(
            f"declared model parameter memory ({param_bytes} bytes) exceeds local "
            f"max_parameter_bytes ({effective_param_cap} bytes)"
        )
    return param_bytes


def estimate_peak_activation_bytes(
    *,
    batch_size: int,
    seq_len: int,
    d_model: int,
    d_ff: int,
    n_heads: int,
    n_layers: int,
    vocab_size: int,
    dtype_bytes: int = 4,
    training: bool = True,
) -> tuple[int, int]:
    """Return ``(attn_bytes, peak_activation_bytes)`` including hidden, QKV, SwiGLU FFN, logits & backward.

    In training/replay mode (``training=True``), accounts for all autograd-saved
    activations retained simultaneously across ``n_layers`` (hidden states, RMSNorm,
    QKV + RoPE, attention scores/softmax, 4x SwiGLU ``[B, T, d_ff]`` projections,
    logits/log-softmax) plus concurrent backward gradient working buffers.

    In evaluation mode (``training=False``, ``torch.no_grad``), accounts for peak
    single-layer live buffers (attention, SwiGLU FFN, or output head) plus indices.
    """
    _require_strict_int(batch_size, "batch_size", min_value=1)
    _require_strict_int(seq_len, "seq_len", min_value=2)
    _require_strict_int(d_model, "d_model", min_value=8)
    _require_strict_int(d_ff, "d_ff", min_value=8)
    _require_strict_int(n_heads, "n_heads", min_value=1)
    _require_strict_int(n_layers, "n_layers", min_value=1)
    _require_strict_int(vocab_size, "vocab_size", min_value=2)
    _require_strict_int(dtype_bytes, "dtype_bytes", min_value=1)

    tokens = batch_size * seq_len
    # Per-batch token/index buffers: int64 idx_x/idx_y/bx/by plus raw uint8 batch slice (tokens + 1)
    index_bytes = 4 * tokens * 8 + (tokens + 1)
    single_layer_attn = 2 * batch_size * n_heads * seq_len * seq_len * dtype_bytes

    if training:
        # Saved across all layers for autograd backward
        attn_bytes = n_layers * single_layer_attn
        ffn_saved_bytes = 4 * n_layers * tokens * d_ff * dtype_bytes
        hidden_qkv_saved_bytes = (4 + 13 * n_layers) * tokens * d_model * dtype_bytes
        logits_saved_bytes = 2 * tokens * vocab_size * dtype_bytes
        head_dim = d_model // n_heads
        misc_saved_bytes = (
            n_layers * (4 * tokens * dtype_bytes + 4 * seq_len * head_dim * dtype_bytes + seq_len * seq_len)
            + 2 * tokens * dtype_bytes
        )
        # Concurrent backward gradient buffers live alongside the saved forward graph
        backward_peak_bytes = max(
            tokens * vocab_size * dtype_bytes + tokens * d_model * dtype_bytes,
            3 * tokens * d_ff * dtype_bytes + tokens * d_model * dtype_bytes,
            batch_size * n_heads * seq_len * seq_len * dtype_bytes + 4 * tokens * d_model * dtype_bytes,
        )
        total_peak = (
            index_bytes
            + attn_bytes
            + ffn_saved_bytes
            + hidden_qkv_saved_bytes
            + logits_saved_bytes
            + misc_saved_bytes
            + backward_peak_bytes
        )
        return attn_bytes, total_peak

    # Evaluation retains the shared bool mask and FP32 RoPE cos/sin tables
    # through every block and the output head. The two attention matrices
    # (scores + softmax) also cover the transient second mask during triu.
    mask_bytes = seq_len * seq_len
    rope_bytes = seq_len * (d_model // n_heads) * 4
    hidden_bytes = tokens * d_model * dtype_bytes
    # Residual, normalized input, packed QKV, rotated Q/K, matmul output,
    # contiguous copy and projection. V aliases the packed QKV storage.
    attn_layer_peak = single_layer_attn + 10 * hidden_bytes
    ffn_layer_peak = 3 * tokens * d_ff * dtype_bytes + 3 * hidden_bytes
    head_peak = 2 * tokens * vocab_size * dtype_bytes + 2 * hidden_bytes
    total_peak = index_bytes + mask_bytes + rope_bytes + max(attn_layer_peak, ffn_layer_peak, head_peak)
    return single_layer_attn, total_peak


def validate_batch_limits(
    *,
    batch_size: int,
    seq_len: int,
    limits: ExecutionLimits | None = None,
) -> None:
    """Validate batch_size, seq_len, and per-step token/index budget before any allocation."""
    lim = limits if limits is not None else DEFAULT_EXECUTION_LIMITS
    if not isinstance(lim, ExecutionLimits):
        raise ValidationError("execution_limits must be an ExecutionLimits instance")
    _require_strict_int(batch_size, "batch_size", min_value=1)
    _require_strict_int(seq_len, "seq_len", min_value=2)

    if batch_size > lim.max_batch_size:
        raise ResourceLimitError(
            f"batch_size ({batch_size}) exceeds local max_batch_size ({lim.max_batch_size})"
        )
    if seq_len > lim.max_seq_len:
        raise ResourceLimitError(
            f"seq_len ({seq_len}) exceeds local max_seq_len ({lim.max_seq_len})"
        )
    tokens_per_step = batch_size * seq_len
    if tokens_per_step > lim.max_tokens_per_step:
        raise ResourceLimitError(
            f"tokens_per_step ({tokens_per_step}) exceeds local max_tokens_per_step "
            f"({lim.max_tokens_per_step})"
        )
    # idx_x, idx_y, bx, by int64 buffers (4 * B * T * 8) plus raw uint8 batch slice (B * T + 1)
    index_bytes = 4 * tokens_per_step * 8 + (tokens_per_step + 1)
    if index_bytes > lim.max_activation_bytes:
        raise ResourceLimitError(
            f"batch index/token buffer bytes ({index_bytes}) exceed local "
            f"max_activation_bytes ({lim.max_activation_bytes})"
        )


def validate_eval_limits(
    *,
    seq_len: int,
    batch_size: int,
    d_model: int,
    d_ff: int,
    n_heads: int,
    vocab_size: int,
    max_model_seq_len: int,
    n_layers: int = 1,
    dtype_bytes: int = 4,
    training: bool = False,
    eval_len_bytes: int | None = None,
    limits: ExecutionLimits | None = None,
    max_parameter_bytes: int | None = None,
) -> None:
    """Validate local model, memory, and token caps before constructing models or batches."""
    lim = limits if limits is not None else DEFAULT_EXECUTION_LIMITS
    validate_batch_limits(batch_size=batch_size, seq_len=seq_len, limits=lim)
    validate_model_limits(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        d_ff=d_ff,
        dtype_bytes=dtype_bytes,
        limits=lim,
        max_parameter_bytes=max_parameter_bytes,
    )
    if seq_len > max_model_seq_len:
        raise ValidationError(
            f"seq_len ({seq_len}) exceeds model_config.max_seq_len ({max_model_seq_len})"
        )
    if eval_len_bytes is not None:
        _require_strict_int(eval_len_bytes, "eval_len_bytes", min_value=0)
        if eval_len_bytes > lim.max_shard_bytes:
            raise ResourceLimitError(
                f"eval_bytes length ({eval_len_bytes}) exceeds local max_shard_bytes "
                f"({lim.max_shard_bytes})"
            )
    attn_bytes, total_act_bytes = estimate_peak_activation_bytes(
        batch_size=batch_size,
        seq_len=seq_len,
        d_model=d_model,
        d_ff=d_ff,
        n_heads=n_heads,
        n_layers=n_layers,
        vocab_size=vocab_size,
        dtype_bytes=dtype_bytes,
        training=training,
    )
    if attn_bytes > lim.max_attention_bytes:
        raise ResourceLimitError(
            f"attention memory ({attn_bytes} bytes) exceeds local max_attention_bytes "
            f"({lim.max_attention_bytes} bytes)"
        )
    if total_act_bytes > lim.max_activation_bytes:
        raise ResourceLimitError(
            f"estimated peak activation memory ({total_act_bytes} bytes) exceeds local "
            f"max_activation_bytes ({lim.max_activation_bytes} bytes)"
        )


def validate_round_spec_limits(
    round_spec: RoundSpec,
    *,
    limits: ExecutionLimits | None = None,
    shard_len_bytes: int | None = None,
    max_parameter_bytes: int | None = None,
) -> None:
    """Validate local host caps on RoundSpec before checkpoint load or allocation."""
    lim = limits if limits is not None else DEFAULT_EXECUTION_LIMITS
    inner_cfg = round_spec.inner_optimizer_config
    batch_size = int(inner_cfg["batch_size"])
    seq_len = int(inner_cfg["seq_len"])
    steps_h = int(round_spec.inner_steps_H)

    validate_batch_limits(batch_size=batch_size, seq_len=seq_len, limits=lim)
    if steps_h > lim.max_inner_steps_H:
        raise ResourceLimitError(
            f"inner_steps_H ({steps_h}) exceeds local max_inner_steps_H ({lim.max_inner_steps_H})"
        )
    total_tokens = batch_size * seq_len * steps_h
    if total_tokens > lim.max_total_tokens_per_round:
        raise ResourceLimitError(
            f"total_tokens_per_round ({total_tokens}) exceeds local "
            f"max_total_tokens_per_round ({lim.max_total_tokens_per_round})"
        )
    if shard_len_bytes is not None and shard_len_bytes > lim.max_shard_bytes:
        raise ResourceLimitError(
            f"shard_bytes length ({shard_len_bytes}) exceeds local max_shard_bytes "
            f"({lim.max_shard_bytes})"
        )
    if round_spec.model_config is not None:
        mc = round_spec.model_config
        validate_eval_limits(
            seq_len=seq_len,
            batch_size=batch_size,
            d_model=int(mc["d_model"]),
            d_ff=int(mc["d_ff"]),
            n_heads=int(mc["n_heads"]),
            vocab_size=int(mc["vocab_size"]),
            max_model_seq_len=int(mc["max_seq_len"]),
            n_layers=int(mc["n_layers"]),
            dtype_bytes=4,
            training=True,
            limits=lim,
            max_parameter_bytes=max_parameter_bytes,
        )


def validate_execution_limits(
    round_spec: RoundSpec,
    *,
    d_model: int,
    d_ff: int,
    n_heads: int,
    vocab_size: int,
    max_model_seq_len: int,
    n_layers: int = 1,
    dtype_bytes: int = 4,
    limits: ExecutionLimits | None = None,
    shard_len_bytes: int | None = None,
    max_parameter_bytes: int | None = None,
) -> None:
    """Validate full local host model, batch, token, activation, and step caps before allocation."""
    lim = limits if limits is not None else DEFAULT_EXECUTION_LIMITS
    validate_round_spec_limits(
        round_spec,
        limits=lim,
        shard_len_bytes=shard_len_bytes,
        max_parameter_bytes=max_parameter_bytes,
    )
    inner_cfg = round_spec.inner_optimizer_config
    validate_eval_limits(
        seq_len=int(inner_cfg["seq_len"]),
        batch_size=int(inner_cfg["batch_size"]),
        d_model=d_model,
        d_ff=d_ff,
        n_heads=n_heads,
        vocab_size=vocab_size,
        max_model_seq_len=max_model_seq_len,
        n_layers=n_layers,
        dtype_bytes=dtype_bytes,
        training=True,
        limits=lim,
        max_parameter_bytes=max_parameter_bytes,
    )


def validate_id(value: str, name: str) -> None:
    if type(value) is not str or not 0 < len(value) <= MAX_ID_BYTES:
        raise ValidationError(f"{name} must be a non-empty bounded string")
    try:
        if len(value.encode("utf-8")) > MAX_ID_BYTES:
            raise ValidationError(f"{name} exceeds {MAX_ID_BYTES} UTF-8 bytes")
    except UnicodeEncodeError as exc:
        raise ValidationError(f"{name} must be valid UTF-8") from exc


def snapshot_worker_roster(
    worker_ids: list[str] | tuple[str, ...],
    *,
    max_entries: int = MAX_ROSTER_ENTRIES,
    allow_empty: bool = False,
    duplicate_error: type[DiLoCoError] = ValidationError,
) -> tuple[str, ...]:
    """Take one bounded snapshot; only validated IDs may be hashed or sorted."""
    if type(worker_ids) not in (tuple, list):
        raise ValidationError("worker roster must be a list or tuple of worker IDs")
    _require_strict_int(max_entries, "max_entries", min_value=1)
    limit = min(max_entries, MAX_ROSTER_ENTRIES)
    # Bound the copy even if the caller mutates a list during admission.
    roster = tuple(worker_ids[:limit + 1])
    if len(roster) > limit:
        raise ResourceLimitError(f"Expected at most {limit} worker IDs")
    if not roster and not allow_empty:
        raise ValidationError("worker roster must be non-empty")
    for worker_id in roster:
        validate_id(worker_id, "worker_id")
    if len(set(roster)) != len(roster):
        raise duplicate_error("Duplicate worker ID in roster")
    return tuple(sorted(roster))


def _freeze_config(
    raw: Mapping[str, Any], name: str, required: tuple[str, ...] | frozenset[str],
    optional: tuple[str, ...] = (),
) -> Mapping[str, Any]:
    """Copy only the closed set of scalar fields. Never traverse unknown subtrees."""
    if not isinstance(raw, Mapping) or len(raw) > len(required) + len(optional):
        raise ValidationError(f"Invalid {name} mapping or field count")
    frozen = {}
    for key, value in raw.items():
        if type(key) is not str or (key not in required and key not in optional):
            raise ValidationError(f"Unsupported field in {name}")
        if key == "compression":
            if type(value) is not str or value not in SUPPORTED_COMPRESSIONS:
                raise ValidationError("Unsupported compression")
        elif type(value) not in (int, float) or (type(value) is int and value.bit_length() > 64):
            raise ValidationError(f"{name}.{key} must be a bounded numeric scalar")
        frozen[key] = value
    for key in required:
        if key not in frozen:
            raise ValidationError(f"{name} missing required key {key!r}")
    return MappingProxyType(frozen)


def default_inner_optimizer_config(
    *,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    clip_norm: float = 1.0,
    batch_size: int = 8,
    seq_len: int = 64,
) -> dict[str, Any]:
    return {
        "lr": lr,
        "weight_decay": weight_decay,
        "clip_norm": clip_norm,
        "batch_size": batch_size,
        "seq_len": seq_len,
    }


def default_outer_optimizer_config(
    *,
    outer_lr: float = 0.7,
    nesterov_momentum: float = 0.9,
    trim_beta: float = 0.2,
    norm_low_mult: float = 0.10,
    norm_high_mult: float = 1.60,
    norm_clip_mult: float = 1.50,
    min_cosine: float = 0.05,
    compression: str = "fp16",
    min_quorum: int = 3,
    max_val_regression: float = 0.05,
    audit_sample_count: int = 1,
    audit_tol: float = 1e-2,
    audit_min_cosine: float = 0.99,
) -> dict[str, Any]:
    return {
        "outer_lr": outer_lr,
        "nesterov_momentum": nesterov_momentum,
        "trim_beta": trim_beta,
        "norm_low_mult": norm_low_mult,
        "norm_high_mult": norm_high_mult,
        "norm_clip_mult": norm_clip_mult,
        "min_cosine": min_cosine,
        "compression": compression,
        "min_quorum": min_quorum,
        "max_val_regression": max_val_regression,
        "audit_sample_count": audit_sample_count,
        "audit_tol": audit_tol,
        "audit_min_cosine": audit_min_cosine,
    }


_MODEL_CONFIG_KEYS = frozenset(
    {
        "vocab_size",
        "d_model",
        "n_heads",
        "n_layers",
        "d_ff",
        "max_seq_len",
        "rope_theta",
        "rms_norm_eps",
    }
)


def _validate_and_freeze_model_config(raw_cfg: Mapping[str, Any]) -> Mapping[str, Any]:
    frozen = _freeze_config(raw_cfg, "model_config", _MODEL_CONFIG_KEYS)
    _require_strict_int(frozen["vocab_size"], "model_config.vocab_size", min_value=BYTE_VOCAB_SIZE)
    d_model = _require_strict_int(frozen["d_model"], "model_config.d_model", min_value=8)
    n_heads = _require_strict_int(frozen["n_heads"], "model_config.n_heads", min_value=1)
    _require_strict_int(frozen["n_layers"], "model_config.n_layers", min_value=1)
    _require_strict_int(frozen["d_ff"], "model_config.d_ff", min_value=8)
    _require_strict_int(frozen["max_seq_len"], "model_config.max_seq_len", min_value=4)
    if d_model % n_heads != 0:
        raise ValidationError("model_config.d_model must be divisible by n_heads")
    if (d_model // n_heads) % 2 != 0:
        raise ValidationError("model_config head_dim (d_model // n_heads) must be even for RoPE")
    _require_finite_float(
        frozen["rope_theta"], "model_config.rope_theta", min_value=0.0, min_exclusive=True
    )
    _require_finite_float(
        frozen["rms_norm_eps"], "model_config.rms_norm_eps", min_value=0.0, min_exclusive=True
    )
    return frozen


@dataclass(frozen=True)
class RoundSpec:
    """Cryptographically pinned, deeply immutable specification for one DiLoCo outer round (INV-6)."""

    run_id: str
    round_id: int
    parent_checkpoint_digest: str
    dataset_manifest_digest: str
    shard_assignment_seed: bytes
    inner_steps_H: int
    inner_optimizer_config: Mapping[str, Any]
    outer_optimizer_config: Mapping[str, Any]
    eval_shard_digest: str
    deadline_epoch_ms: int
    worker_roster: tuple[str, ...] = ()
    model_config: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        validate_id(self.run_id, "run_id")
        validate_round_id(self.round_id)
        try:
            validate_hex_digest(self.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(self.dataset_manifest_digest, "dataset_manifest_digest")
            validate_hex_digest(self.eval_shard_digest, "eval_shard_digest")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        if type(self.shard_assignment_seed) not in (bytes, bytearray) or len(self.shard_assignment_seed) != 32:
            raise ValidationError("shard_assignment_seed must be exactly 32 bytes")
        object.__setattr__(self, "shard_assignment_seed", bytes(self.shard_assignment_seed))
        _require_strict_int(self.inner_steps_H, "inner_steps_H", min_value=1)
        _require_strict_int(self.deadline_epoch_ms, "deadline_epoch_ms", min_value=0)

        if self.inner_steps_H >= 2**64 or self.deadline_epoch_ms >= 2**64:
            raise ValidationError("inner_steps_H and deadline_epoch_ms must fit u64")
        # A draft spec may omit participants; admission and sharding require them.
        roster = snapshot_worker_roster(self.worker_roster, allow_empty=True)
        object.__setattr__(self, "worker_roster", roster)

        frozen_inner = _freeze_config(
            self.inner_optimizer_config, "inner_optimizer_config", REQUIRED_INNER_KEYS
        )
        _require_finite_float(frozen_inner["lr"], "inner_optimizer_config.lr", min_value=0.0, min_exclusive=True)
        _require_finite_float(frozen_inner["weight_decay"], "inner_optimizer_config.weight_decay", min_value=0.0)
        _require_finite_float(frozen_inner["clip_norm"], "inner_optimizer_config.clip_norm", min_value=0.0)
        _require_strict_int(frozen_inner["batch_size"], "inner_optimizer_config.batch_size", min_value=1)
        _require_strict_int(frozen_inner["seq_len"], "inner_optimizer_config.seq_len", min_value=2)
        object.__setattr__(self, "inner_optimizer_config", frozen_inner)

        frozen_outer = _freeze_config(
            self.outer_optimizer_config, "outer_optimizer_config", REQUIRED_OUTER_KEYS, OPTIONAL_OUTER_KEYS
        )
        beta = _require_finite_float(
            frozen_outer["trim_beta"],
            "outer_optimizer_config.trim_beta",
            min_value=0.0,
            max_value=0.5,
            max_exclusive=True,
        )
        _require_finite_float(
            frozen_outer["outer_lr"],
            "outer_optimizer_config.outer_lr",
            min_value=0.0,
            min_exclusive=True,
        )
        _require_finite_float(
            frozen_outer["nesterov_momentum"],
            "outer_optimizer_config.nesterov_momentum",
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        )
        low = _require_finite_float(
            frozen_outer["norm_low_mult"],
            "outer_optimizer_config.norm_low_mult",
            min_value=0.0,
        )
        high = _require_finite_float(
            frozen_outer["norm_high_mult"],
            "outer_optimizer_config.norm_high_mult",
            min_value=low,
            min_exclusive=True,
        )
        _require_finite_float(
            frozen_outer["norm_clip_mult"],
            "outer_optimizer_config.norm_clip_mult",
            min_value=0.0,
            min_exclusive=True,
        )
        _require_finite_float(
            frozen_outer["min_cosine"],
            "outer_optimizer_config.min_cosine",
            min_value=-1.0,
            max_value=1.0,
        )
        min_quorum = _require_strict_int(
            frozen_outer.get("min_quorum", 3),
            "outer_optimizer_config.min_quorum",
            min_value=1,
        )
        if min_quorum <= 2 * math.floor(beta * min_quorum):
            raise ValidationError(
                f"min_quorum ({min_quorum}) must exceed 2 * floor(trim_beta * min_quorum) for trim_beta={beta}"
            )
        _require_finite_float(
            frozen_outer.get("max_val_regression", 0.05),
            "outer_optimizer_config.max_val_regression",
            min_value=0.0,
        )
        _require_strict_int(
            frozen_outer.get("audit_sample_count", 1),
            "outer_optimizer_config.audit_sample_count",
            min_value=1,
        )
        _require_finite_float(
            frozen_outer.get("audit_tol", 1e-2),
            "outer_optimizer_config.audit_tol",
            min_value=0.0,
        )
        _require_finite_float(
            frozen_outer.get("audit_min_cosine", 0.99),
            "outer_optimizer_config.audit_min_cosine",
            min_value=-1.0,
            max_value=1.0,
        )
        if "max_participants" in frozen_outer:
            _require_strict_int(
                frozen_outer["max_participants"],
                "outer_optimizer_config.max_participants",
                min_value=min_quorum,
            )
        if "max_round_bytes" in frozen_outer:
            _require_strict_int(
                frozen_outer["max_round_bytes"],
                "outer_optimizer_config.max_round_bytes",
                min_value=1,
            )
        if high <= low:  # defensive
            raise ValidationError("norm_high_mult must be > norm_low_mult")
        object.__setattr__(self, "outer_optimizer_config", frozen_outer)

        if self.model_config is not None:
            frozen_mc = _validate_and_freeze_model_config(self.model_config)
            object.__setattr__(self, "model_config", frozen_mc)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "run_id": self.run_id,
            "round_id": self.round_id,
            "parent_checkpoint_digest": self.parent_checkpoint_digest,
            "dataset_manifest_digest": self.dataset_manifest_digest,
            "shard_assignment_seed": self.shard_assignment_seed.hex(),
            "inner_steps_H": self.inner_steps_H,
            "inner_optimizer_config": dict(self.inner_optimizer_config),
            "outer_optimizer_config": dict(self.outer_optimizer_config),
            "eval_shard_digest": self.eval_shard_digest,
            "deadline_epoch_ms": self.deadline_epoch_ms,
            "worker_roster": list(self.worker_roster),
        }
        if self.model_config is not None:
            out["model_config"] = dict(self.model_config)
        return out

    def to_canonical_bytes(self) -> bytes:
        raw = canonical_json_bytes(self.to_dict())
        if len(raw) > MAX_ROUND_SPEC_BYTES:
            raise ResourceLimitError("RoundSpec exceeds canonical byte limit")
        return raw

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoundSpec:
        if not isinstance(data, dict):
            raise ValidationError("RoundSpec payload must be a JSON object")
        seed_hex = data.get("shard_assignment_seed")
        if not isinstance(seed_hex, str) or len(seed_hex) != 64:
            raise ValidationError("shard_assignment_seed must be a 64-char hex string")
        try:
            seed_bytes = bytes.fromhex(seed_hex)
        except ValueError as exc:
            raise ValidationError("shard_assignment_seed is not valid hex") from exc
        required = (
            "run_id",
            "round_id",
            "parent_checkpoint_digest",
            "dataset_manifest_digest",
            "inner_steps_H",
            "inner_optimizer_config",
            "outer_optimizer_config",
            "eval_shard_digest",
            "deadline_epoch_ms",
        )
        for key in required:
            if key not in data:
                raise ValidationError(f"RoundSpec missing required field {key!r}")
        roster_raw = data.get("worker_roster", ())
        allowed = (*required, "shard_assignment_seed", "worker_roster", "model_config")
        if len(data) > len(allowed) or any(key not in allowed for key in data):
            raise ValidationError("Non-canonical RoundSpec field")
        return cls(
            run_id=data["run_id"],
            round_id=data["round_id"],
            parent_checkpoint_digest=data["parent_checkpoint_digest"],
            dataset_manifest_digest=data["dataset_manifest_digest"],
            shard_assignment_seed=seed_bytes,
            inner_steps_H=data["inner_steps_H"],
            inner_optimizer_config=data["inner_optimizer_config"],
            outer_optimizer_config=data["outer_optimizer_config"],
            eval_shard_digest=data["eval_shard_digest"],
            deadline_epoch_ms=data["deadline_epoch_ms"],
            worker_roster=roster_raw,
            model_config=data.get("model_config"),
        )

    @classmethod
    def from_canonical_bytes(cls, data: bytes) -> RoundSpec:
        if type(data) is not bytes or len(data) > MAX_ROUND_SPEC_BYTES:
            raise ResourceLimitError("Expected bounded canonical RoundSpec bytes")
        try:
            spec = cls.from_dict(json.loads(data.decode("utf-8")))
            canonical = spec.to_canonical_bytes()
        except (ValueError, OverflowError, RecursionError) as exc:
            raise ValidationError(f"Invalid RoundSpec canonical JSON: {exc}") from exc
        # Reject duplicate keys, silently discarded fields and alternate encodings.
        if canonical != data:
            raise ValidationError("Non-canonical RoundSpec encoding")
        return spec

    def hyperparams_hash(self) -> bytes:
        """32-byte BLAKE3 hash over all round hyperparameters, roster, and pinned eval/seed config."""
        hp = self.to_dict()
        # R13 binds the first three directly. The checkpoint binds the deadline via spec_digest.
        for key in ("parent_checkpoint_digest", "dataset_manifest_digest", "round_id", "deadline_epoch_ms"):
            del hp[key]
        return blake3_digest(canonical_json_bytes(hp))

    def lineage_hash(self) -> str:
        """Compute deterministic checkpoint lineage hash binding parent, data, round, hyperparams."""
        return compute_lineage_hash(
            self.parent_checkpoint_digest,
            self.dataset_manifest_digest,
            self.round_id,
            self.hyperparams_hash(),
        )

    def spec_digest(self) -> str:
        """64-char BLAKE3 hex digest of the canonical RoundSpec encoding."""
        return blake3_hex(self.to_canonical_bytes())


def _validate_commitment_fields(
    round_id: int, worker_id: str, compressed_delta_digest: str, local_loss: float, timestamp_ms: int,
) -> float:
    validate_round_id(round_id)
    if type(timestamp_ms) is not int or not 0 <= timestamp_ms < 2**64:
        raise ValidationError("timestamp_ms must be a u64 integer")
    validate_id(worker_id, "worker_id")
    try:
        validate_hex_digest(compressed_delta_digest, "compressed_delta_digest")
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    return _require_finite_float(local_loss, "local_loss")


@dataclass(frozen=True)
class Commitment:
    """Phase-1 worker BLAKE3 hash commitment prior to opening compressed pseudo-gradient."""

    round_id: int
    worker_id: str
    compressed_delta_digest: str
    local_loss: float
    commit_digest: str
    timestamp_ms: int = 0

    def __post_init__(self) -> None:
        self.verify()

    def verify(self) -> None:
        loss = _validate_commitment_fields(
            self.round_id, self.worker_id, self.compressed_delta_digest, self.local_loss, self.timestamp_ms,
        )
        try:
            validate_hex_digest(self.commit_digest, "commit_digest")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        expected = compute_commit_digest(
            self.round_id,
            self.worker_id,
            self.compressed_delta_digest,
            loss,
        )
        if expected != self.commit_digest:
            raise CommitmentMismatchError(
                f"Commitment digest mismatch for worker {self.worker_id!r} in round {self.round_id}"
            )

    @classmethod
    def create(
        cls,
        *,
        round_id: int,
        worker_id: str,
        compressed_delta_digest: str,
        local_loss: float,
        timestamp_ms: int = 0,
    ) -> Commitment:
        local_loss = _validate_commitment_fields(
            round_id, worker_id, compressed_delta_digest, local_loss, timestamp_ms,
        )
        digest = compute_commit_digest(round_id, worker_id, compressed_delta_digest, local_loss)
        return cls(
            round_id=round_id,
            worker_id=worker_id,
            compressed_delta_digest=compressed_delta_digest,
            local_loss=local_loss,
            commit_digest=digest,
            timestamp_ms=timestamp_ms,
        )


@dataclass(frozen=True)
class RoundResult:
    """Immutable audit record returned after a round passes all gates and advances checkpoint."""

    round_id: int
    parent_checkpoint_digest: str
    child_checkpoint_digest: str
    lineage_hash: str
    parent_val_loss: float
    child_val_loss: float
    accepted_workers: tuple[str, ...]
    rejected_workers: dict[str, str] = field(default_factory=dict)
    audited_workers: tuple[str, ...] = ()
    median_norm: float = 0.0
    aggregated_norm: float = 0.0
    compressed_bytes_received: int = 0
    audit_nonce: bytes = b""


@dataclass(frozen=True)
class AuditResult:
    """Result of deterministic replay audit for a single worker submission."""

    worker_id: str
    round_id: int
    passed: bool
    max_abs_diff: float
    l2_rel_diff: float
    cosine_sim: float
    reason: str

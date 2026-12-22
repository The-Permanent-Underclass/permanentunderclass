"""Cryptographic RoundSpec, Commitment, results, and structured errors for pu-diloco."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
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


class CheckpointIntegrityError(DiLoCoError):
    """Checkpoint failed BLAKE3 digest or manifest integrity verification (S2/INV-2)."""


def _require_strict_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError(f"{name} must be an integer, got {value!r}")
    if min_value is not None and value < min_value:
        raise ValidationError(f"{name} must be >= {min_value}, got {value}")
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
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be a finite number, got {value!r}")
    fval = float(value)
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


def _freeze_config_value(value: Any, path: str) -> Any:
    """Deep-copy and freeze a JSON-compatible config value, rejecting non-finite numbers."""
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValidationError(f"{path} must be finite, got {value!r}")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValidationError(f"{path} keys must be strings, got {k!r}")
            frozen[k] = _freeze_config_value(v, f"{path}.{k}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_config_value(v, f"{path}[{i}]") for i, v in enumerate(value))
    raise ValidationError(f"{path} has unsupported non-JSON config type {type(value).__name__}")


def _thaw_config_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _thaw_config_value(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw_config_value(v) for v in value]
    return value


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

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValidationError("run_id must be a non-empty string")
        _require_strict_int(self.round_id, "round_id", min_value=1)
        try:
            validate_hex_digest(self.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(self.dataset_manifest_digest, "dataset_manifest_digest")
            validate_hex_digest(self.eval_shard_digest, "eval_shard_digest")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        if not isinstance(self.shard_assignment_seed, (bytes, bytearray)) or len(self.shard_assignment_seed) != 32:
            raise ValidationError("shard_assignment_seed must be exactly 32 bytes")
        object.__setattr__(self, "shard_assignment_seed", bytes(self.shard_assignment_seed))
        _require_strict_int(self.inner_steps_H, "inner_steps_H", min_value=1)
        _require_strict_int(self.deadline_epoch_ms, "deadline_epoch_ms", min_value=0)

        if not isinstance(self.worker_roster, (tuple, list)):
            raise ValidationError("worker_roster must be a tuple or list of worker_id strings")
        roster_list: list[str] = []
        for wid in self.worker_roster:
            if not isinstance(wid, str) or not wid:
                raise ValidationError(f"worker_roster entries must be non-empty strings, got {wid!r}")
            roster_list.append(wid)
        if len(set(roster_list)) != len(roster_list):
            raise ValidationError("worker_roster must not contain duplicate worker IDs")
        object.__setattr__(self, "worker_roster", tuple(sorted(roster_list)))

        if not isinstance(self.inner_optimizer_config, Mapping):
            raise ValidationError("inner_optimizer_config must be a mapping")
        frozen_inner = _freeze_config_value(self.inner_optimizer_config, "inner_optimizer_config")
        for key in REQUIRED_INNER_KEYS:
            if key not in frozen_inner:
                raise ValidationError(f"inner_optimizer_config missing required key {key!r}")
        _require_finite_float(frozen_inner["lr"], "inner_optimizer_config.lr", min_value=0.0, min_exclusive=True)
        _require_finite_float(frozen_inner["weight_decay"], "inner_optimizer_config.weight_decay", min_value=0.0)
        _require_finite_float(frozen_inner["clip_norm"], "inner_optimizer_config.clip_norm", min_value=0.0)
        _require_strict_int(frozen_inner["batch_size"], "inner_optimizer_config.batch_size", min_value=1)
        _require_strict_int(frozen_inner["seq_len"], "inner_optimizer_config.seq_len", min_value=2)
        object.__setattr__(self, "inner_optimizer_config", frozen_inner)

        if not isinstance(self.outer_optimizer_config, Mapping):
            raise ValidationError("outer_optimizer_config must be a mapping")
        frozen_outer = _freeze_config_value(self.outer_optimizer_config, "outer_optimizer_config")
        for key in REQUIRED_OUTER_KEYS:
            if key not in frozen_outer:
                raise ValidationError(f"outer_optimizer_config missing required key {key!r}")
        comp = frozen_outer["compression"]
        if not isinstance(comp, str) or comp not in SUPPORTED_COMPRESSIONS:
            raise ValidationError(f"Unsupported compression {comp!r}; expected one of {SUPPORTED_COMPRESSIONS}")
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

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "round_id": self.round_id,
            "parent_checkpoint_digest": self.parent_checkpoint_digest,
            "dataset_manifest_digest": self.dataset_manifest_digest,
            "shard_assignment_seed": self.shard_assignment_seed.hex(),
            "inner_steps_H": self.inner_steps_H,
            "inner_optimizer_config": _thaw_config_value(self.inner_optimizer_config),
            "outer_optimizer_config": _thaw_config_value(self.outer_optimizer_config),
            "eval_shard_digest": self.eval_shard_digest,
            "deadline_epoch_ms": self.deadline_epoch_ms,
            "worker_roster": list(self.worker_roster),
        }

    def to_canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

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
        if not isinstance(roster_raw, (list, tuple)):
            raise ValidationError("worker_roster must be a list of strings")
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
            worker_roster=tuple(roster_raw),
        )

    @classmethod
    def from_canonical_bytes(cls, data: bytes) -> RoundSpec:
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Invalid RoundSpec canonical JSON: {exc}") from exc
        return cls.from_dict(obj)

    def hyperparams_hash(self) -> bytes:
        """32-byte BLAKE3 hash over all round hyperparameters, roster, and pinned eval/seed config."""
        payload = canonical_json_bytes(
            {
                "run_id": self.run_id,
                "shard_assignment_seed": self.shard_assignment_seed.hex(),
                "inner_steps_H": self.inner_steps_H,
                "inner_optimizer_config": _thaw_config_value(self.inner_optimizer_config),
                "outer_optimizer_config": _thaw_config_value(self.outer_optimizer_config),
                "eval_shard_digest": self.eval_shard_digest,
                "worker_roster": list(self.worker_roster),
            }
        )
        return blake3_digest(payload)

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
        if not isinstance(self.round_id, int) or isinstance(self.round_id, bool) or self.round_id < 1:
            raise ValidationError(f"Invalid round_id in Commitment: {self.round_id!r}")
        if not isinstance(self.worker_id, str) or not self.worker_id:
            raise ValidationError("worker_id in Commitment must be non-empty")
        if (
            isinstance(self.local_loss, bool)
            or not isinstance(self.local_loss, (int, float))
            or not math.isfinite(float(self.local_loss))
        ):
            raise ValidationError(f"local_loss in Commitment must be finite, got {self.local_loss!r}")
        try:
            validate_hex_digest(self.compressed_delta_digest, "compressed_delta_digest")
            validate_hex_digest(self.commit_digest, "commit_digest")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        expected = compute_commit_digest(
            self.round_id,
            self.worker_id,
            self.compressed_delta_digest,
            float(self.local_loss),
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
        digest = compute_commit_digest(round_id, worker_id, compressed_delta_digest, local_loss)
        return cls(
            round_id=round_id,
            worker_id=worker_id,
            compressed_delta_digest=compressed_delta_digest,
            local_loss=float(local_loss),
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

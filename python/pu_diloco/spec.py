"""Cryptographic RoundSpec, Commitment, results, and structured errors for pu-diloco."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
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
    }


@dataclass(frozen=True)
class RoundSpec:
    """Cryptographically pinned specification for one DiLoCo outer round (INV-6)."""

    run_id: str
    round_id: int
    parent_checkpoint_digest: str
    dataset_manifest_digest: str
    shard_assignment_seed: bytes
    inner_steps_H: int
    inner_optimizer_config: dict[str, Any]
    outer_optimizer_config: dict[str, Any]
    eval_shard_digest: str
    deadline_epoch_ms: int

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id:
            raise ValidationError("run_id must be a non-empty string")
        if not isinstance(self.round_id, int) or isinstance(self.round_id, bool) or self.round_id < 1:
            raise ValidationError(f"round_id must be an integer >= 1, got {self.round_id!r}")
        try:
            validate_hex_digest(self.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(self.dataset_manifest_digest, "dataset_manifest_digest")
            validate_hex_digest(self.eval_shard_digest, "eval_shard_digest")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc
        if not isinstance(self.shard_assignment_seed, (bytes, bytearray)) or len(self.shard_assignment_seed) != 32:
            raise ValidationError("shard_assignment_seed must be exactly 32 bytes")
        if isinstance(self.shard_assignment_seed, bytearray):
            object.__setattr__(self, "shard_assignment_seed", bytes(self.shard_assignment_seed))
        if not isinstance(self.inner_steps_H, int) or isinstance(self.inner_steps_H, bool) or self.inner_steps_H < 1:
            raise ValidationError(f"inner_steps_H must be >= 1, got {self.inner_steps_H!r}")
        if not isinstance(self.deadline_epoch_ms, int) or isinstance(self.deadline_epoch_ms, bool) or self.deadline_epoch_ms < 0:
            raise ValidationError(f"deadline_epoch_ms must be >= 0, got {self.deadline_epoch_ms!r}")

        if not isinstance(self.inner_optimizer_config, dict):
            raise ValidationError("inner_optimizer_config must be a dict")
        for key in REQUIRED_INNER_KEYS:
            if key not in self.inner_optimizer_config:
                raise ValidationError(f"inner_optimizer_config missing required key {key!r}")
        if float(self.inner_optimizer_config["lr"]) <= 0:
            raise ValidationError("inner lr must be > 0")
        if int(self.inner_optimizer_config["batch_size"]) < 1:
            raise ValidationError("batch_size must be >= 1")
        if int(self.inner_optimizer_config["seq_len"]) < 2:
            raise ValidationError("seq_len must be >= 2")

        if not isinstance(self.outer_optimizer_config, dict):
            raise ValidationError("outer_optimizer_config must be a dict")
        for key in REQUIRED_OUTER_KEYS:
            if key not in self.outer_optimizer_config:
                raise ValidationError(f"outer_optimizer_config missing required key {key!r}")
        comp = self.outer_optimizer_config["compression"]
        if comp not in SUPPORTED_COMPRESSIONS:
            raise ValidationError(f"Unsupported compression {comp!r}; expected one of {SUPPORTED_COMPRESSIONS}")
        beta = float(self.outer_optimizer_config["trim_beta"])
        if not (0.0 <= beta < 0.5):
            raise ValidationError(f"trim_beta must be in [0.0, 0.5), got {beta}")
        if float(self.outer_optimizer_config["outer_lr"]) <= 0:
            raise ValidationError("outer_lr must be > 0")
        mu = float(self.outer_optimizer_config["nesterov_momentum"])
        if not (0.0 <= mu < 1.0):
            raise ValidationError(f"nesterov_momentum must be in [0.0, 1.0), got {mu}")
        low = float(self.outer_optimizer_config["norm_low_mult"])
        high = float(self.outer_optimizer_config["norm_high_mult"])
        clip = float(self.outer_optimizer_config["norm_clip_mult"])
        if low < 0 or high <= low or clip <= 0:
            raise ValidationError("Invalid norm filter multipliers")

    def to_dict(self) -> dict[str, Any]:
        return {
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
        return cls(
            run_id=data["run_id"],
            round_id=data["round_id"],
            parent_checkpoint_digest=data["parent_checkpoint_digest"],
            dataset_manifest_digest=data["dataset_manifest_digest"],
            shard_assignment_seed=seed_bytes,
            inner_steps_H=data["inner_steps_H"],
            inner_optimizer_config=dict(data["inner_optimizer_config"]),
            outer_optimizer_config=dict(data["outer_optimizer_config"]),
            eval_shard_digest=data["eval_shard_digest"],
            deadline_epoch_ms=data["deadline_epoch_ms"],
        )

    @classmethod
    def from_canonical_bytes(cls, data: bytes) -> RoundSpec:
        try:
            obj = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValidationError(f"Invalid RoundSpec canonical JSON: {exc}") from exc
        return cls.from_dict(obj)

    def hyperparams_hash(self) -> bytes:
        """32-byte BLAKE3 hash over all round hyperparameters and pinned eval/seed config."""
        payload = canonical_json_bytes(
            {
                "run_id": self.run_id,
                "shard_assignment_seed": self.shard_assignment_seed.hex(),
                "inner_steps_H": self.inner_steps_H,
                "inner_optimizer_config": self.inner_optimizer_config,
                "outer_optimizer_config": self.outer_optimizer_config,
                "eval_shard_digest": self.eval_shard_digest,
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
        if not isinstance(self.local_loss, (int, float)) or not math.isfinite(float(self.local_loss)):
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

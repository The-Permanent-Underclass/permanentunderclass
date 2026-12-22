"""Permanent Underclass Byzantine-resilient DiLoCo distributed training prototype (pu-diloco)."""

from __future__ import annotations

from typing import Any

from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    blake3_pure,
    canonical_json_bytes,
    compute_commit_digest,
    compute_lineage_hash,
)
from pu_diloco.spec import (
    GENESIS_DIGEST,
    AuditResult,
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DiLoCoError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    InsufficientQuorumError,
    MalformedDeltaError,
    ReplayAuditError,
    RoundResult,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
)

__all__ = [
    "AuditResult",
    "ByzantineResilientAggregator",
    "CheckpointIntegrityError",
    "CheckpointManifest",
    "CheckpointRecord",
    "CheckpointStore",
    "Commitment",
    "CommitmentMismatchError",
    "CompressedDelta",
    "DiLoCoError",
    "DiLoCoWorker",
    "DuplicateRoundError",
    "DuplicateSubmissionError",
    "GENESIS_DIGEST",
    "InsufficientQuorumError",
    "MalformedDeltaError",
    "ModelConfig",
    "PublicCorpus",
    "ReplayAuditError",
    "RoundResult",
    "RoundSpec",
    "TinyCausalLM",
    "TrainingRunReport",
    "UncommittedWorkerError",
    "ValidationError",
    "ValidationGateError",
    "audit_worker_update",
    "blake3_digest",
    "blake3_hex",
    "blake3_pure",
    "canonical_json_bytes",
    "compress_delta",
    "compute_commit_digest",
    "compute_lineage_hash",
    "create_model",
    "decompress_delta",
    "default_inner_optimizer_config",
    "default_outer_optimizer_config",
    "evaluate_loss",
    "run_diloco_training",
    "run_local_inner_steps",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ByzantineResilientAggregator": ("pu_diloco.aggregator", "ByzantineResilientAggregator"),
    "audit_worker_update": ("pu_diloco.aggregator", "audit_worker_update"),
    "CheckpointManifest": ("pu_diloco.checkpoint", "CheckpointManifest"),
    "CheckpointRecord": ("pu_diloco.checkpoint", "CheckpointRecord"),
    "CheckpointStore": ("pu_diloco.checkpoint", "CheckpointStore"),
    "CompressedDelta": ("pu_diloco.compression", "CompressedDelta"),
    "compress_delta": ("pu_diloco.compression", "compress_delta"),
    "decompress_delta": ("pu_diloco.compression", "decompress_delta"),
    "ModelConfig": ("pu_diloco.model", "ModelConfig"),
    "TinyCausalLM": ("pu_diloco.model", "TinyCausalLM"),
    "create_model": ("pu_diloco.model", "create_model"),
    "evaluate_loss": ("pu_diloco.model", "evaluate_loss"),
    "TrainingRunReport": ("pu_diloco.runner", "TrainingRunReport"),
    "run_diloco_training": ("pu_diloco.runner", "run_diloco_training"),
    "DiLoCoWorker": ("pu_diloco.worker", "DiLoCoWorker"),
    "run_local_inner_steps": ("pu_diloco.worker", "run_local_inner_steps"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = __import__(module_name, fromlist=[attr_name])
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Permanent Underclass Byzantine-resilient DiLoCo distributed training prototype (pu-diloco)."""

from __future__ import annotations

from typing import Any

from pu_diloco.corpus import PublicCorpus, WorkerAssignment
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    blake3_pure,
    canonical_json_bytes,
    compute_commit_digest,
    compute_lineage_hash,
)
from pu_diloco.spec import (
    DEFAULT_EXECUTION_LIMITS,
    GENESIS_DIGEST,
    AuditConfigurationError,
    AuditResult,
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DiLoCoError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    ExecutionLimits,
    InsufficientQuorumError,
    MalformedDeltaError,
    ReplayAuditError,
    ResourceLimitError,
    RoundExpiredError,
    RoundResult,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
)

__all__ = [
    "AuditConfigurationError",
    "AuditResult",
    "ByzantineResilientAggregator",
    "CheckpointIntegrityError",
    "CheckpointManifest",
    "CheckpointRecord",
    "CheckpointStore",
    "Commitment",
    "CommitmentMismatchError",
    "CompressedDelta",
    "DEFAULT_EXECUTION_LIMITS",
    "DiLoCoError",
    "DiLoCoWorker",
    "DuplicateRoundError",
    "DuplicateSubmissionError",
    "ExecutionLimits",
    "GENESIS_DIGEST",
    "InsufficientQuorumError",
    "LineageEdge",
    "MalformedDeltaError",
    "ModelConfig",
    "ModelStateDict",
    "PreflightInfo",
    "PublicCorpus",
    "ReplayAuditError",
    "ResourceLimitError",
    "RoundExpiredError",
    "RoundResult",
    "RoundSpec",
    "TinyCausalLM",
    "TrainingRunReport",
    "UncommittedWorkerError",
    "ValidationError",
    "ValidationGateError",
    "WorkerAssignment",
    "audit_worker_update",
    "blake3_digest",
    "blake3_hex",
    "blake3_pure",
    "canonical_json_bytes",
    "compress_delta",
    "compute_commit_digest",
    "compute_expected_wire_bytes",
    "compute_lineage_hash",
    "create_model",
    "decompress_delta",
    "default_inner_optimizer_config",
    "default_outer_optimizer_config",
    "evaluate_loss",
    "preflight_delta",
    "run_diloco_training",
    "run_local_inner_steps",
    "select_audit_order",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ByzantineResilientAggregator": ("pu_diloco.aggregator", "ByzantineResilientAggregator"),
    "audit_worker_update": ("pu_diloco.aggregator", "audit_worker_update"),
    "select_audit_order": ("pu_diloco.aggregator", "select_audit_order"),
    "CheckpointManifest": ("pu_diloco.checkpoint", "CheckpointManifest"),
    "CheckpointRecord": ("pu_diloco.checkpoint", "CheckpointRecord"),
    "CheckpointStore": ("pu_diloco.checkpoint", "CheckpointStore"),
    "LineageEdge": ("pu_diloco.checkpoint", "LineageEdge"),
    "CompressedDelta": ("pu_diloco.compression", "CompressedDelta"),
    "PreflightInfo": ("pu_diloco.compression", "PreflightInfo"),
    "compress_delta": ("pu_diloco.compression", "compress_delta"),
    "compute_expected_wire_bytes": ("pu_diloco.compression", "compute_expected_wire_bytes"),
    "decompress_delta": ("pu_diloco.compression", "decompress_delta"),
    "preflight_delta": ("pu_diloco.compression", "preflight_delta"),
    "ModelConfig": ("pu_diloco.model", "ModelConfig"),
    "ModelStateDict": ("pu_diloco.model", "ModelStateDict"),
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

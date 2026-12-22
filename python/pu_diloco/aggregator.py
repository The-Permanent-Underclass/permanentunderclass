"""Byzantine-resilient all-gather DiLoCo aggregator, validation gate, and replay auditor.

Enforces INV-6, INV-7, S2, and S9 defenses:
  - Locked durable conditional ledger per (parent_checkpoint_digest, round_id) with crash recovery
  - Immutable lineage edge persistence and verification before ledger commit
  - Deeply pinned RoundSpec inputs, monotonic round ordering, and coordinator deadlines
  - Two-phase commit-reveal BLAKE3 verification bound to immutable wire snapshots
  - Terminal rejection of misbehaving workers within a round
  - Preflight schema/size validation and participant/byte budgets before retaining or decoding
  - Adaptive L2 norm & coordinate-median cosine pre-filter + L2 clipping + degenerate fail-closed
  - Pre-commit deterministic post-commitment replay audit gate with quorum/aggregation recomputation
  - Coordinate-wise trimmed mean over all-gathered updates (never linear ring all-reduce)
  - Outer Nesterov momentum SGD step
  - Held-out validation loss gate on pinned eval_shard_digest
"""

from __future__ import annotations

import contextlib
import math
import os
import secrets
import stat
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from secrets import token_bytes
from typing import Any

import torch

from pu_diloco.checkpoint import (
    APPLIED_ROUNDS_FILENAME,
    CheckpointRecord,
    CheckpointStore,
    LineageEdge,
    _O_CLOEXEC,
    _O_NOFOLLOW,
    _fsync_dir,
    _open_store_dir_fd,
    compute_checkpoint_digest,
    get_verified_checkpoint_entry,
    parse_applied_rounds_ledger,
    parse_store_json,
    read_store_file_bounded,
    safe_rmtree_direct_child,
    safe_unlink_direct_child,
    serialize_tensors,
    verify_spec_binding,
)
from pu_diloco.compression import (
    MAX_WIRE_BYTES,
    CompressedDelta,
    compress_delta,
    compute_expected_wire_bytes,
    copy_bounded_wire_bytes,
    decompress_delta,
    validate_wire_buffer,
)
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import (
    AUDIT_RANK_DOMAIN,
    AUDIT_SELECT_DOMAIN,
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    compute_commit_digest,
    validate_hex_digest,
)
from pu_diloco.model import (
    ModelConfig,
    ModelStateDict,
    TinyCausalLM,
    evaluate_loss,
    fp32_arithmetic,
    load_parameter_state,
)
from pu_diloco.spec import (
    DEFAULT_EXECUTION_LIMITS,
    GENESIS_DIGEST,
    AuditConfigurationError,
    AuditResult,
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    ExecutionLimits,
    InsufficientQuorumError,
    MalformedDeltaError,
    ResourceLimitError,
    RoundExpiredError,
    RoundResult,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    merge_execution_limits,
    snapshot_flat_bytes,
    validate_eval_limits,
    validate_execution_limits,
    validate_id,
    validate_round_spec_limits,
)
from pu_diloco.worker import run_local_inner_steps

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

MIN_UPDATE_NORM = 1e-12
DEFAULT_MAX_PARTICIPANTS = 64
# At most 4 MiB of FP32 inputs per coordinate tile, plus 4 MiB sorted
# values and 8 MiB int64 indices. Never sort an entire model-sized matrix.
_MAX_TILE_ELEMENTS = 1 << 20

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.RLock] = {}
_DEFAULT_CORPUS_CACHE: PublicCorpus | None = None


def _get_process_lock(root_dir: Path) -> threading.RLock:
    resolved = root_dir.resolve()
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(resolved)
        if lock is None:
            lock = threading.RLock()
            _PROCESS_LOCKS[resolved] = lock
        return lock


def _get_default_corpus() -> PublicCorpus:
    global _DEFAULT_CORPUS_CACHE
    if _DEFAULT_CORPUS_CACHE is None:
        _DEFAULT_CORPUS_CACHE = PublicCorpus()
    return _DEFAULT_CORPUS_CACHE


def _flatten_state(
    state: dict[str, torch.Tensor],
    sorted_names: list[str],
) -> torch.Tensor:
    parts = [state[name].detach().cpu().to(torch.float32).reshape(-1) for name in sorted_names]
    return torch.cat(parts, dim=0)


def _unflatten_state(
    vec: torch.Tensor,
    template: dict[str, torch.Tensor],
    sorted_names: list[str],
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    offset = 0
    for name in sorted_names:
        shape = template[name].shape
        numel = template[name].numel()
        out[name] = vec[offset : offset + numel].reshape(shape).contiguous().clone()
        offset += numel
    return out


def _coordinate_tiles(vectors: list[torch.Tensor]) -> Iterator[tuple[slice, torch.Tensor]]:
    """Gather every worker for each contiguous coordinate range."""
    width = max(1, _MAX_TILE_ELEMENTS // len(vectors))
    for start in range(0, vectors[0].numel(), width):
        span = slice(start, start + width)
        yield span, torch.stack([vec[span] for vec in vectors])


def _coordinate_median(vectors: list[torch.Tensor]) -> torch.Tensor:
    result = torch.empty_like(vectors[0], dtype=torch.float32)
    for span, tile in _coordinate_tiles(vectors):
        result[span] = torch.median(tile, dim=0).values
    return result


def _clipped_trimmed_mean(
    vectors: list[torch.Tensor], clip_scales: list[float], trim_k: int
) -> torch.Tensor:
    """Clip only the private tiles so refiltering always uses the original updates."""
    result = torch.empty_like(vectors[0], dtype=torch.float32)
    scales = vectors[0].new_tensor(clip_scales, dtype=torch.float32).unsqueeze(1)
    for span, tile in _coordinate_tiles(vectors):
        tile.mul_(scales)
        ordered = torch.sort(tile, dim=0).values
        result[span] = ordered[trim_k : len(vectors) - trim_k].mean(dim=0)
        del ordered
    return result


def _snapshot_audit_weights(weights: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Hash and replay the same privately owned, canonical FP32 values."""
    return {
        name: tensor.detach().to(device="cpu", dtype=torch.float32, copy=True)
        for name, tensor in weights.items()
    }


def _check_audit_parent_round(parent_round_id: int, round_spec: RoundSpec) -> None:
    if parent_round_id >= round_spec.round_id:
        raise CheckpointIntegrityError("Audit parent is not older than the proposed round")


def _resolve_verified_audit_model_config(
    round_spec: RoundSpec,
    parent_state: dict[str, torch.Tensor] | CheckpointRecord,
    explicit_config: ModelConfig | None,
    *,
    limits: ExecutionLimits | None = None,
) -> tuple[dict[str, torch.Tensor], ModelConfig]:
    """Verify parent binding to ``round_spec.parent_checkpoint_digest`` and resolve ``ModelConfig``.

    Never certifies a replay against an unregistered digest, a mismatched parent checkpoint,
    or in-memory modified parent tensor bytes.
    """
    candidates: list[tuple[str, ModelConfig]] = []
    if explicit_config is not None:
        if not isinstance(explicit_config, ModelConfig):
            raise AuditConfigurationError("model_config must be a ModelConfig instance")
        candidates.append(("model_config", explicit_config))

    if round_spec.model_config is not None:
        try:
            spec_cfg = ModelConfig.from_dict(dict(round_spec.model_config))
        except (TypeError, ValueError, ValidationError) as exc:
            raise AuditConfigurationError(f"Invalid RoundSpec.model_config: {exc}") from exc
        candidates.append(("round_spec.model_config", spec_cfg))

    if isinstance(parent_state, CheckpointRecord):
        manifest = parent_state.manifest
        if parent_state.digest != round_spec.parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"parent_state checkpoint digest {parent_state.digest} does not match "
                f"round_spec.parent_checkpoint_digest {round_spec.parent_checkpoint_digest}"
            )
        verify_spec_binding(manifest, parent_state.round_spec)
        _check_audit_parent_round(manifest.round_id, round_spec)
        weights: dict[str, torch.Tensor] = parent_state.weights
        try:
            ckpt_cfg = ModelConfig.from_dict(manifest.model_config)
        except (TypeError, ValueError, ValidationError) as exc:
            raise AuditConfigurationError(
                f"Invalid CheckpointRecord manifest model_config: {exc}"
            ) from exc
        candidates.append(("parent_state.manifest.model_config", ckpt_cfg))

        base_source, resolved_cfg = candidates[0]
        for source, cfg in candidates[1:]:
            if cfg != resolved_cfg:
                raise AuditConfigurationError(
                    f"Conflicting parent ModelConfig between {base_source} ({resolved_cfg}) "
                    f"and {source} ({cfg})"
                )

        # Enforce local caps and exact tensor schema BEFORE re-serializing/hashing (INV-7)
        resolved_cfg.validate_parameter_state(
            weights,
            label="parent_state.weights",
            allow_empty=False,
            require_finite=False,
            error_cls=AuditConfigurationError,
            limits=limits,
        )
        resolved_cfg.validate_parameter_state(
            parent_state.outer_state,
            label="parent_state.outer_state",
            allow_empty=(manifest.outer_state_format == "empty"),
            require_finite=False,
            error_cls=AuditConfigurationError,
            limits=limits,
        )

        weights = _snapshot_audit_weights(weights)
        try:
            w_bytes, _ = serialize_tensors(
                weights, use_safetensors=(manifest.weights_format == "safetensors")
            )
        except Exception as exc:
            raise CheckpointIntegrityError(
                f"Failed to serialize parent_state weights for digest verification: {exc}"
            ) from exc
        if blake3_hex(w_bytes) != manifest.weights_digest:
            raise CheckpointIntegrityError(
                f"parent_state weights digest mismatch against manifest.weights_digest "
                f"for checkpoint {manifest.child_checkpoint_digest}"
            )

        if manifest.outer_state_format == "empty":
            if parent_state.outer_state:
                raise CheckpointIntegrityError(
                    "parent_state.outer_state must be empty when manifest.outer_state_format == 'empty'"
                )
            o_bytes = b""
        else:
            try:
                o_bytes, _ = serialize_tensors(
                    parent_state.outer_state,
                    use_safetensors=(manifest.outer_state_format == "safetensors"),
                )
            except Exception as exc:
                raise CheckpointIntegrityError(
                    f"Failed to serialize parent_state outer_state for digest verification: {exc}"
                ) from exc
        if blake3_hex(o_bytes) != manifest.outer_state_digest:
            raise CheckpointIntegrityError(
                f"parent_state outer_state digest mismatch against manifest.outer_state_digest "
                f"for checkpoint {manifest.child_checkpoint_digest}"
            )

        recomputed_digest = compute_checkpoint_digest(
            w_bytes,
            o_bytes,
            resolved_cfg,
            round_id=manifest.round_id,
            parent_checkpoint_digest=manifest.parent_checkpoint_digest,
            lineage_hash=manifest.lineage_hash,
            val_loss=manifest.val_loss,
            parent_val_loss=manifest.parent_val_loss,
            eval_shard_digest=manifest.eval_shard_digest,
            eval_seq_len=manifest.eval_seq_len,
            eval_batch_size=manifest.eval_batch_size,
        )
        if recomputed_digest != round_spec.parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Recomputed parent checkpoint digest {recomputed_digest} does not match "
                f"round_spec.parent_checkpoint_digest {round_spec.parent_checkpoint_digest}"
            )

        resolved_cfg.validate_parameter_state(
            weights,
            label="parent_state.weights",
            allow_empty=False,
            require_finite=True,
            error_cls=CheckpointIntegrityError,
            limits=limits,
        )
        return weights, resolved_cfg

    if not isinstance(parent_state, dict):
        raise AuditConfigurationError(
            "parent_state must be a parameter state dict or CheckpointRecord"
        )

    weights = parent_state
    if isinstance(parent_state, ModelStateDict):
        candidates.append(("parent_state.model_config", parent_state.model_config))

    # Validate consistency and schema against any caller-provided config candidates up front
    if candidates:
        base_source, cand_cfg = candidates[0]
        for source, cfg in candidates[1:]:
            if cfg != cand_cfg:
                raise AuditConfigurationError(
                    f"Conflicting parent ModelConfig between {base_source} ({cand_cfg}) "
                    f"and {source} ({cfg})"
                )
        cand_cfg.validate_parameter_state(
            weights,
            label="parent_state",
            allow_empty=False,
            require_finite=False,
            error_cls=AuditConfigurationError,
            limits=limits,
        )

    # Unconditionally bind dict parent_state to the verified checkpoint digest entry
    reg_entry = get_verified_checkpoint_entry(round_spec.parent_checkpoint_digest)
    if reg_entry is None:
        raise AuditConfigurationError(
            f"Parent checkpoint {round_spec.parent_checkpoint_digest} is not verified/registered "
            "for deterministic replay audit; pass a verified CheckpointRecord or load/save the "
            "parent checkpoint via CheckpointStore"
        )
    _check_audit_parent_round(reg_entry.round_id, round_spec)
    candidates.append(("verified_checkpoint_registry", reg_entry.model_config))

    base_source, resolved_cfg = candidates[0]
    for source, cfg in candidates[1:]:
        if cfg != resolved_cfg:
            raise AuditConfigurationError(
                f"Conflicting parent ModelConfig between {base_source} ({resolved_cfg}) "
                f"and {source} ({cfg})"
            )

    resolved_cfg.validate_parameter_state(
        weights,
        label="parent_state",
        allow_empty=False,
        require_finite=False,
        error_cls=AuditConfigurationError,
        limits=limits,
    )
    weights = _snapshot_audit_weights(weights)
    try:
        w_bytes, _ = serialize_tensors(
            weights, use_safetensors=(reg_entry.weights_format == "safetensors")
        )
    except Exception as exc:
        raise CheckpointIntegrityError(
            f"Failed to serialize parent_state weights for digest verification: {exc}"
        ) from exc
    if blake3_hex(w_bytes) != reg_entry.weights_digest:
        raise CheckpointIntegrityError(
            f"parent_state weights digest does not match verified parent checkpoint "
            f"{round_spec.parent_checkpoint_digest}"
        )
    resolved_cfg.validate_parameter_state(
        weights,
        label="parent_state",
        allow_empty=False,
        require_finite=True,
        error_cls=CheckpointIntegrityError,
        limits=limits,
    )
    return weights, resolved_cfg


def _cosine_similarity_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    # Exact replay must not depend on rounding in separate dot/norm reductions.
    if a.numel() and torch.equal(a, b):
        lo, hi = torch.aminmax(a)
        peak = max(abs(lo.item()), abs(hi.item()))
        return 1.0 if 0.0 < peak < math.inf else 0.0
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na == 0.0 or nb == 0.0 or not math.isfinite(na) or not math.isfinite(nb):
        return 0.0
    cos = float(torch.dot(a, b).item() / (na * nb))
    return max(-1.0, min(1.0, cos)) if math.isfinite(cos) else 0.0


def _atomic_write_json(path: Path, data: Any, *, max_bytes: int | None = None) -> None:
    raw = canonical_json_bytes(data)
    if max_bytes is not None and len(raw) > max_bytes:
        raise CheckpointIntegrityError(
            f"Serialized store file {path.name!r} ({len(raw)} bytes) exceeds "
            f"max_metadata_bytes ({max_bytes} bytes)"
        )
    dir_fd = _open_store_dir_fd(path.parent)
    tmp_name = f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}"
    tmp_fd = -1
    tmp_created = False
    try:
        try:
            st = os.stat(path.name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise CheckpointIntegrityError(
                    f"Refused to overwrite symlinked or non-regular store file {path.name!r}"
                )

        tmp_fd = os.open(
            tmp_name,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | _O_NOFOLLOW | _O_CLOEXEC,
            0o600,
            dir_fd=dir_fd,
        )
        tmp_created = True
        view = memoryview(raw)
        written = 0
        while written < len(raw):
            n = os.write(tmp_fd, view[written:])
            if n <= 0:
                raise OSError(f"Short write while persisting {path.name!r}")
            written += n
        os.fsync(tmp_fd)
        os.close(tmp_fd)
        tmp_fd = -1

        os.replace(tmp_name, path.name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_created = False
        os.fsync(dir_fd)
    except Exception:
        if tmp_fd >= 0:
            os.close(tmp_fd)
        if tmp_created:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        os.close(dir_fd)


def _ledger_payload(ledger: Mapping[tuple[str, int], str]) -> dict[str, Any]:
    entries = [
        {
            "parent_checkpoint_digest": parent,
            "round_id": rid,
            "child_checkpoint_digest": child,
        }
        for (parent, rid), child in sorted(ledger.items())
    ]
    return {"version": 1, "applied": entries}


class _StaleEvictionConflict(Exception):
    """Internal signal raised under the store lock when a contributor was evicted concurrently."""

    def __init__(self, evicted: dict[str, str]) -> None:
        super().__init__(f"Contributors evicted concurrently: {sorted(evicted.keys())}")
        self.evicted = evicted


def select_audit_order(
    round_spec: RoundSpec,
    commitments: Mapping[str, Commitment],
    *,
    nonce: bytes = bytes(32),
) -> tuple[str, ...]:
    """Replay the audit draw from the frozen commitment transcript and draw nonce.

    The zero nonce is for deterministic reference calculations. The coordinator
    samples its own nonce at commit close and releases it with the round result.
    """
    if type(nonce) is not bytes or len(nonce) != 32:
        raise ValidationError("Audit nonce must be exactly 32 bytes")
    if not commitments:
        return ()
    transcript = canonical_json_bytes(
        [
            {
                "worker_id": wid,
                "commit_digest": commitments[wid].commit_digest,
                "compressed_delta_digest": commitments[wid].compressed_delta_digest,
                "local_loss": commitments[wid].local_loss,
            }
            for wid in sorted(commitments.keys())
        ]
    )
    audit_seed = blake3_digest(
        AUDIT_SELECT_DOMAIN + nonce + bytes.fromhex(round_spec.spec_digest()) + transcript
    )
    ranked = sorted(
        commitments.keys(),
        key=lambda wid: (blake3_digest(AUDIT_RANK_DOMAIN + audit_seed + wid.encode("utf-8")), wid),
    )
    return tuple(ranked)


def _extract_rejection_tag(exc: MalformedDeltaError) -> str:
    msg = str(exc)
    for prefix in (
        "codec_mismatch:",
        "parameter_key_mismatch",
        "shape_mismatch",
        "round_byte_budget_exceeded",
        "wire_size_exceeded",
        "unsupported_memoryview_layout",
    ):
        if msg.startswith(prefix):
            return prefix if not prefix.endswith(":") else msg
    return f"malformed_delta:{msg}"


def _snapshot_untrusted_delta(
    delta_obj: CompressedDelta | bytes | bytearray | memoryview,
    *,
    max_wire_bytes: int,
    expected_codec: str,
    expected_shapes: Mapping[str, tuple[int, ...]],
    max_decoded_bytes: int,
    raw_override: bytes | bytearray | memoryview | None = None,
) -> tuple[bytes, str]:
    """Return a bounded, header-verified immutable snapshot and its BLAKE3 digest."""
    is_wrapped = isinstance(delta_obj, CompressedDelta)
    raw = raw_override if raw_override is not None else (
        delta_obj.wire_bytes if is_wrapped else delta_obj
    )
    snapshot = copy_bounded_wire_bytes(
        raw,
        max_wire_bytes=max_wire_bytes,
        expected_codec=expected_codec,
        expected_shapes=expected_shapes,
        max_decoded_bytes=max_decoded_bytes,
        wrapper=delta_obj if is_wrapped else None,
    )
    wire_digest = blake3_hex(snapshot)
    if is_wrapped and delta_obj.digest != wire_digest:
        raise MalformedDeltaError("wrapper digest does not match wire_bytes BLAKE3 digest")

    return snapshot, wire_digest


@dataclass
class _ActiveRoundState:
    spec: RoundSpec
    parent_ckpt: CheckpointRecord
    expected_codec: str
    expected_shapes: dict[str, tuple[int, ...]]
    expected_wire_bytes: int
    expected_decoded_bytes: int
    max_participants: int
    max_round_bytes: int
    evicted_workers: frozenset[str] = frozenset()
    phase: str = "commit"  # "commit" | "reveal" | "finalizing"
    finalizer_owner: str | None = None
    commitments: dict[str, Commitment] = field(default_factory=dict)
    reveals: dict[str, bytes] = field(default_factory=dict)
    rejected_workers: dict[str, str] = field(default_factory=dict)
    audit_nonce: bytes = b""
    audit_order: tuple[str, ...] = ()
    retained_reveal_bytes: int = 0


_PENDING_REQUIRED_KEYS = frozenset(
    {
        "version",
        "parent_checkpoint_digest",
        "round_id",
        "child_checkpoint_digest",
        "lineage_hash",
        "staging_name",
        "ckpt_existed_before",
        "edge_existed_before",
    }
)


class ByzantineResilientAggregator:
    """All-gather DiLoCo outer-step aggregator enforcing INV-6, INV-7, S2 & S9 invariants."""

    def __init__(
        self,
        checkpoint_store: CheckpointStore,
        model_config: ModelConfig,
        *,
        corpus: PublicCorpus | None = None,
        device: str | torch.device = "cpu",
        clock_ms: Callable[[], int] | None = None,
        max_participants: int = DEFAULT_MAX_PARTICIPANTS,
        max_round_bytes: int | None = None,
        execution_limits: ExecutionLimits | None = None,
    ) -> None:
        if isinstance(max_participants, bool) or not isinstance(max_participants, int) or max_participants < 1:
            raise ValidationError(f"max_participants must be >= 1, got {max_participants!r}")
        if max_round_bytes is not None and (
            isinstance(max_round_bytes, bool) or not isinstance(max_round_bytes, int) or max_round_bytes < 1
        ):
            raise ValidationError(f"max_round_bytes must be >= 1, got {max_round_bytes!r}")
        if execution_limits is not None and not isinstance(execution_limits, ExecutionLimits):
            raise ValidationError("execution_limits must be an ExecutionLimits instance")

        self.checkpoint_store = checkpoint_store
        self.model_config = model_config
        self.corpus = corpus
        self.device = device
        self._clock_ms: Callable[[], int] = clock_ms or (lambda: int(time.time() * 1000))
        self.max_participants = max_participants
        self.max_round_bytes = max_round_bytes
        self.execution_limits = merge_execution_limits(
            checkpoint_store.execution_limits,
            corpus.execution_limits if corpus is not None else None,
            execution_limits,
        )

        self._ledger_path = self.checkpoint_store.root_dir / APPLIED_ROUNDS_FILENAME
        self._evictions_path = self.checkpoint_store.root_dir / "evicted_workers.json"
        self._lock_path = self.checkpoint_store.root_dir / ".commit.lock"
        self._pending_path = self.checkpoint_store.root_dir / ".pending_commit.json"
        self._round_lock = threading.Lock()
        self._active: _ActiveRoundState | None = None

        # Recover any interrupted publication on startup
        with self._store_lock():
            self._recover_interrupted_commits_locked()

    def _now_ms(self) -> int:
        now = int(self._clock_ms())
        return now

    @contextlib.contextmanager
    def _store_lock(self) -> Iterator[None]:
        proc_lock = _get_process_lock(self.checkpoint_store.root_dir)
        with proc_lock:
            dir_fd = _open_store_dir_fd(self.checkpoint_store.root_dir)
            lock_fd = -1
            try:
                try:
                    lock_fd = os.open(
                        self._lock_path.name,
                        os.O_CREAT | os.O_RDWR | _O_NOFOLLOW | _O_CLOEXEC,
                        0o600,
                        dir_fd=dir_fd,
                    )
                except OSError as exc:
                    raise CheckpointIntegrityError(
                        f"Refused to open store lock {self._lock_path.name!r} "
                        f"(symlink or inaccessible): {exc}"
                    ) from exc
            finally:
                os.close(dir_fd)

            try:
                st = os.fstat(lock_fd)
                if not stat.S_ISREG(st.st_mode):
                    raise CheckpointIntegrityError(
                        f"Store lock {self._lock_path.name!r} is not a regular file"
                    )
                if _fcntl is not None:
                    _fcntl.flock(lock_fd, _fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if _fcntl is not None:
                        _fcntl.flock(lock_fd, _fcntl.LOCK_UN)
            finally:
                os.close(lock_fd)

    def _read_ledger_file_locked(self) -> dict[tuple[str, int], str]:
        raw = read_store_file_bounded(
            self.checkpoint_store.root_dir,
            (),
            self._ledger_path.name,
            max_bytes=self.checkpoint_store.max_metadata_bytes,
            missing_ok=True,
        )
        if raw is None:
            return {}
        return parse_applied_rounds_ledger(raw)

    def _write_ledger_locked(self, ledger: dict[tuple[str, int], str]) -> None:
        _atomic_write_json(
            self._ledger_path,
            _ledger_payload(ledger),
            max_bytes=self.checkpoint_store.max_metadata_bytes,
        )

    def _read_evictions_locked(self) -> dict[str, dict[str, dict[str, Any]]]:
        raw = read_store_file_bounded(
            self.checkpoint_store.root_dir,
            (),
            self._evictions_path.name,
            max_bytes=self.checkpoint_store.max_metadata_bytes,
            missing_ok=True,
        )
        if raw is None:
            return {}
        data = parse_store_json(raw, self._evictions_path.name)
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("runs"), dict):
            raise CheckpointIntegrityError("Malformed evicted_workers.json schema")
        runs_out: dict[str, dict[str, dict[str, Any]]] = {}
        for run_id, workers_map in data["runs"].items():
            if not isinstance(run_id, str) or not run_id or not isinstance(workers_map, dict):
                raise CheckpointIntegrityError(f"Malformed run entry in evicted_workers.json: {run_id!r}")
            w_out: dict[str, dict[str, Any]] = {}
            for wid, info in workers_map.items():
                if not isinstance(wid, str) or not wid or not isinstance(info, dict):
                    raise CheckpointIntegrityError(f"Malformed worker eviction entry for {wid!r}")
                rid = info.get("round_id")
                reason = info.get("reason")
                if isinstance(rid, bool) or not isinstance(rid, int) or rid < 1 or not isinstance(reason, str):
                    raise CheckpointIntegrityError(f"Malformed eviction metadata for {wid!r}")
                w_out[wid] = {"round_id": rid, "reason": reason}
            runs_out[run_id] = w_out
        return runs_out

    def _write_evictions_locked(self, runs: dict[str, dict[str, dict[str, Any]]]) -> None:
        _atomic_write_json(
            self._evictions_path,
            {"version": 1, "runs": runs},
            max_bytes=self.checkpoint_store.max_metadata_bytes,
        )

    def _record_run_evictions(
        self,
        run_id: str,
        round_id: int,
        failures: Mapping[str, str],
    ) -> None:
        if not failures:
            return
        with self._store_lock():
            runs = self._read_evictions_locked()
            run_map = runs.setdefault(run_id, {})
            changed = False
            for wid, reason in sorted(failures.items()):
                if wid not in run_map:
                    run_map[wid] = {"round_id": int(round_id), "reason": str(reason)}
                    changed = True
            if changed:
                self._write_evictions_locked(runs)

    def evicted_workers_for_run(self, run_id: str) -> dict[str, str]:
        """Return persisted ``{worker_id: reason}`` of workers evicted for ``run_id``."""
        with self._store_lock():
            runs = self._read_evictions_locked()
            run_map = runs.get(run_id, {})
            return {wid: str(info["reason"]) for wid, info in sorted(run_map.items())}

    def active_roster_for_run(
        self,
        run_id: str,
        candidate_roster: Iterable[str],
    ) -> tuple[str, ...]:
        """Derive the next sorted pinned worker roster for ``run_id`` excluding evicted workers."""
        evicted = self.evicted_workers_for_run(run_id)
        eligible = sorted({wid for wid in candidate_roster if wid not in evicted})
        return tuple(eligible)

    def _validate_pending_record(self, pending: Any) -> tuple[str, int, str, str, str | None, bool, bool]:
        if not isinstance(pending, dict):
            raise CheckpointIntegrityError("Malformed .pending_commit.json: expected JSON object")
        keys = set(pending.keys())
        if keys != _PENDING_REQUIRED_KEYS:
            missing = sorted(_PENDING_REQUIRED_KEYS - keys)
            extra = sorted(keys - _PENDING_REQUIRED_KEYS)
            raise CheckpointIntegrityError(
                f"Malformed .pending_commit.json keys: missing={missing}, extra={extra}"
            )

        version = pending["version"]
        if isinstance(version, bool) or not isinstance(version, int) or version != 1:
            raise CheckpointIntegrityError(f"Unsupported .pending_commit.json version: {version!r}")

        round_id = pending["round_id"]
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 1:
            raise CheckpointIntegrityError(f"Invalid .pending_commit.json round_id: {round_id!r}")

        parent = pending["parent_checkpoint_digest"]
        child_digest = pending["child_checkpoint_digest"]
        lineage_hash = pending["lineage_hash"]
        if not isinstance(parent, str) or not isinstance(child_digest, str) or not isinstance(lineage_hash, str):
            raise CheckpointIntegrityError("Non-string digest in .pending_commit.json")
        try:
            validate_hex_digest(parent, "parent_checkpoint_digest")
            validate_hex_digest(child_digest, "child_checkpoint_digest")
            validate_hex_digest(lineage_hash, "lineage_hash")
        except ValueError as exc:
            raise CheckpointIntegrityError(f"Invalid digest in .pending_commit.json: {exc}") from exc
        if child_digest == parent:
            raise CheckpointIntegrityError("Self-referential child digest in .pending_commit.json")

        ckpt_existed_before = pending["ckpt_existed_before"]
        edge_existed_before = pending["edge_existed_before"]
        if not isinstance(ckpt_existed_before, bool) or not isinstance(edge_existed_before, bool):
            raise CheckpointIntegrityError(
                "Ownership flags ckpt_existed_before and edge_existed_before must be strict booleans"
            )

        staging_name = pending["staging_name"]
        if staging_name is not None:
            if not isinstance(staging_name, str):
                raise CheckpointIntegrityError(
                    f"staging_name must be a staging basename string or null, got {staging_name!r}"
                )
            self.checkpoint_store.resolve_staging_dir(
                staging_name, expected_child_digest=child_digest
            )

        return (
            parent,
            round_id,
            child_digest,
            lineage_hash,
            staging_name,
            ckpt_existed_before,
            edge_existed_before,
        )

    def _recover_interrupted_commits_locked(self) -> None:
        """Fail-closed reconciliation of any interrupted publication constrained strictly to this store."""
        raw = read_store_file_bounded(
            self.checkpoint_store.root_dir,
            (),
            self._pending_path.name,
            max_bytes=self.checkpoint_store.max_metadata_bytes,
            missing_ok=True,
        )
        if raw is None:
            return
        pending = parse_store_json(raw, self._pending_path.name)

        (
            parent,
            round_id,
            child_digest,
            lineage_hash,
            staging_name,
            ckpt_existed_before,
            edge_existed_before,
        ) = self._validate_pending_record(pending)

        ledger = self._read_ledger_file_locked()
        referenced_digests = set(ledger.values()) | {parent_d for parent_d, _ in ledger.keys()}
        key = (parent, round_id)
        if key in ledger:
            if ledger[key] != child_digest:
                raise CheckpointIntegrityError(
                    f"Conflicting .pending_commit.json for {key}: ledger has "
                    f"{ledger[key]}, pending has {child_digest}"
                )
            committed_ckpt = self.checkpoint_store.verify_committed_parent(
                child_digest, committed_ledger=ledger, execution_limits=self.execution_limits
            )
            if (
                committed_ckpt.manifest.parent_checkpoint_digest != parent
                or committed_ckpt.manifest.round_id != round_id
                or committed_ckpt.manifest.lineage_hash != lineage_hash
            ):
                raise CheckpointIntegrityError(
                    f"Inconsistent .pending_commit.json for committed round {key}: "
                    f"checkpoint manifest does not match pending lineage"
                )
            committed_edge = self.checkpoint_store.load_lineage_edge(parent, round_id)
            if (
                committed_edge.child_checkpoint_digest != child_digest
                or committed_edge.lineage_hash != lineage_hash
            ):
                raise CheckpointIntegrityError(
                    f"Inconsistent .pending_commit.json for committed round {key}: "
                    f"lineage edge does not match pending record"
                )
            # Ledger commit succeeded before crash: sync staging removal BEFORE removing journal.
            if staging_name is not None:
                safe_rmtree_direct_child(self.checkpoint_store.checkpoints_dir, staging_name)
                _fsync_dir(self.checkpoint_store.checkpoints_dir)
            safe_unlink_direct_child(self.checkpoint_store.root_dir, self._pending_path.name)
            _fsync_dir(self.checkpoint_store.root_dir)
            return

        # Ledger commit did NOT complete: validate target paths and ownership before any deletion.
        edge_name = self.checkpoint_store.edge_path(parent, round_id).name
        edges_fd = _open_store_dir_fd(self.checkpoint_store.root_dir, ("edges",))
        try:
            try:
                st = os.stat(edge_name, dir_fd=edges_fd, follow_symlinks=False)
            except FileNotFoundError:
                edge_present = False
            else:
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                    raise CheckpointIntegrityError(
                        f"Refused rollback: edge {edge_name!r} is a symlink or non-regular file"
                    )
                edge_present = True
        finally:
            os.close(edges_fd)
        if edge_present:
            existing_edge = self.checkpoint_store.load_lineage_edge(parent, round_id)
            if (
                existing_edge.parent_checkpoint_digest != parent
                or existing_edge.round_id != round_id
                or existing_edge.child_checkpoint_digest != child_digest
                or existing_edge.lineage_hash != lineage_hash
            ):
                raise CheckpointIntegrityError(
                    f"Refused rollback: persisted edge {edge_name!r} does not match pending "
                    f"record (child={existing_edge.child_checkpoint_digest}, "
                    f"lineage={existing_edge.lineage_hash})"
                )

        if not ckpt_existed_before:
            if child_digest in referenced_digests:
                raise CheckpointIntegrityError(
                    f"Refused rollback: checkpoint {child_digest} is referenced in applied_rounds.json"
                )
            ckpts_fd = _open_store_dir_fd(self.checkpoint_store.root_dir, ("checkpoints",))
            try:
                try:
                    st = os.stat(child_digest, dir_fd=ckpts_fd, follow_symlinks=False)
                except FileNotFoundError:
                    ckpt_present = False
                else:
                    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                        raise CheckpointIntegrityError(
                            f"Refused rollback: checkpoint {child_digest} is a symlink or non-directory"
                        )
                    ckpt_present = True
            finally:
                os.close(ckpts_fd)

            if ckpt_present:
                existing_ckpt = self.checkpoint_store.load_checkpoint(child_digest)
                if (
                    existing_ckpt.manifest.round_id == 0
                    or existing_ckpt.manifest.parent_checkpoint_digest == GENESIS_DIGEST
                ):
                    raise CheckpointIntegrityError(
                        f"Refused rollback: checkpoint {child_digest} is a genesis checkpoint"
                    )
                if (
                    existing_ckpt.manifest.child_checkpoint_digest != child_digest
                    or existing_ckpt.manifest.parent_checkpoint_digest != parent
                    or existing_ckpt.manifest.round_id != round_id
                    or existing_ckpt.manifest.lineage_hash != lineage_hash
                ):
                    raise CheckpointIntegrityError(
                        f"Refused rollback: checkpoint {child_digest} manifest does not match "
                        f"pending journal (parent={existing_ckpt.manifest.parent_checkpoint_digest}, "
                        f"round_id={existing_ckpt.manifest.round_id}, "
                        f"lineage={existing_ckpt.manifest.lineage_hash})"
                    )

        # Perform validated, store-local rollback cleanup, syncing dirs BEFORE removing journal.
        if not edge_existed_before:
            safe_unlink_direct_child(self.checkpoint_store.edges_dir, edge_name)
        if not ckpt_existed_before:
            safe_rmtree_direct_child(self.checkpoint_store.checkpoints_dir, child_digest)
        if staging_name is not None:
            safe_rmtree_direct_child(self.checkpoint_store.checkpoints_dir, staging_name)
        _fsync_dir(self.checkpoint_store.edges_dir)
        _fsync_dir(self.checkpoint_store.checkpoints_dir)
        safe_unlink_direct_child(self.checkpoint_store.root_dir, self._pending_path.name)
        _fsync_dir(self.checkpoint_store.root_dir)

    def _load_ledger_locked(self) -> dict[tuple[str, int], str]:
        self._recover_interrupted_commits_locked()
        return self._read_ledger_file_locked()

    @property
    def applied_rounds(self) -> dict[tuple[str, int], str]:
        with self._store_lock():
            return dict(self._load_ledger_locked())

    def abort_round(self, round_id: int | None = None) -> None:
        """Explicitly cancel an active uncommitted round and release retained reveal buffers."""
        with self._round_lock:
            if self._active is None:
                return
            if self._active.phase == "finalizing":
                raise ValidationError(
                    f"Cannot abort round {self._active.spec.round_id} while finalization is in progress"
                )
            if round_id is not None and self._active.spec.round_id != round_id:
                raise ValidationError(
                    f"Cannot abort round {round_id}: active round is {self._active.spec.round_id}"
                )
            self._active = None

    def _check_deadline(self, spec: RoundSpec, *, opening: bool = False) -> None:
        now_ms = self._now_ms()
        expired = (now_ms >= spec.deadline_epoch_ms) if opening else (now_ms > spec.deadline_epoch_ms)
        if expired:
            raise RoundExpiredError(
                f"Round {spec.round_id} expired: coordinator_time_ms={now_ms} "
                f"vs deadline_epoch_ms={spec.deadline_epoch_ms}"
            )

    def open_round(self, round_spec: RoundSpec) -> None:
        """Start Phase 1 (commit window) for ``round_spec`` after strict admission checks."""
        if type(round_spec) is not RoundSpec:
            raise ValidationError("round_spec must be a RoundSpec instance")
        with self._round_lock:
            if self._active is not None:
                raise ValidationError(
                    f"Round {self._active.spec.round_id} is already active; "
                    "finalize or abort it before opening another round"
                )
            # Reject oversized rosters before cloning, sorting or encoding the spec.
            roster = round_spec.worker_roster
            if type(roster) is not tuple or not roster:
                raise ValidationError("RoundSpec must pin a non-empty worker_roster before opening a round")
            outer = round_spec.outer_optimizer_config
            cap = outer.get("max_participants", self.max_participants)
            if type(cap) is not int or len(roster) > min(self.max_participants, cap):
                raise ValidationError("Pinned worker_roster exceeds max_participants")

            # Re-run the bounded scalar schema on a private snapshot, without a JSON round trip.
            pinned_spec = replace(round_spec, worker_roster=roster, outer_optimizer_config=outer)
            self._check_deadline(pinned_spec, opening=True)
            if len(pinned_spec.to_canonical_bytes()) > self.checkpoint_store.max_metadata_bytes:
                raise ResourceLimitError("RoundSpec exceeds local max_metadata_bytes")
            outer_cfg = pinned_spec.outer_optimizer_config
            inner_cfg = pinned_spec.inner_optimizer_config
            min_quorum = int(outer_cfg.get("min_quorum", 3))
            effective_max_participants = min(self.max_participants, cap)
            if len(pinned_spec.worker_roster) < min_quorum:
                raise InsufficientQuorumError(
                    f"Pinned worker_roster size ({len(pinned_spec.worker_roster)}) < min_quorum ({min_quorum})"
                )

            if int(inner_cfg["seq_len"]) > self.model_config.max_seq_len:
                raise ValidationError(
                    f"inner_optimizer_config.seq_len ({inner_cfg['seq_len']}) exceeds "
                    f"model_config.max_seq_len ({self.model_config.max_seq_len})"
                )

            # Enforce local host admission caps BEFORE loading checkpoints or admitting the round (INV-7)
            validate_execution_limits(
                pinned_spec,
                d_model=self.model_config.d_model,
                d_ff=self.model_config.d_ff,
                n_heads=self.model_config.n_heads,
                vocab_size=self.model_config.vocab_size,
                max_model_seq_len=self.model_config.max_seq_len,
                n_layers=self.model_config.n_layers,
                limits=self.execution_limits,
                max_parameter_bytes=self.checkpoint_store.max_tensor_bytes,
            )

            expected_decoded_bytes = self.model_config.expected_parameter_bytes(4)
            gather_bytes = len(pinned_spec.worker_roster) * expected_decoded_bytes
            if gather_bytes > self.execution_limits.max_gather_bytes:
                raise ResourceLimitError(
                    f"Decoded FP32 updates ({gather_bytes} bytes) exceed max_gather_bytes "
                    f"({self.execution_limits.max_gather_bytes} bytes)"
                )

            if pinned_spec.model_config is not None:
                spec_model_cfg = ModelConfig.from_dict(dict(pinned_spec.model_config))
                if spec_model_cfg != self.model_config:
                    raise ValidationError(
                        f"RoundSpec.model_config ({spec_model_cfg}) does not match aggregator "
                        f"model_config ({self.model_config})"
                    )

            # Reject overlapping train/eval examples for the pinned seq_len before admitting the round
            if self.corpus is not None:
                self.corpus.validate_round_disjoint(pinned_spec, execution_limits=self.execution_limits)
            else:
                default_corpus = _get_default_corpus()
                if (
                    default_corpus.dataset_manifest_digest == pinned_spec.dataset_manifest_digest
                    and default_corpus.eval_shard_digest == pinned_spec.eval_shard_digest
                ):
                    default_corpus.validate_round_disjoint(pinned_spec, execution_limits=self.execution_limits)

            key = (pinned_spec.parent_checkpoint_digest, pinned_spec.round_id)
            with self._store_lock():
                ledger = self._load_ledger_locked()
                if key in ledger:
                    raise DuplicateRoundError(
                        f"Round ({pinned_spec.parent_checkpoint_digest[:12]}..., round_id={pinned_spec.round_id}) "
                        f"was already committed as {ledger[key][:12]}..."
                    )
                edge = self.checkpoint_store.edge_path(*key)
                if edge.exists() or edge.is_symlink():
                    raise CheckpointIntegrityError("Existing lineage edge is missing from committed ledger")
                evicted_for_run = self._read_evictions_locked().get(pinned_spec.run_id, {})

                evicted_in_roster = sorted(
                    wid for wid in pinned_spec.worker_roster if wid in evicted_for_run
                )
                if evicted_in_roster:
                    eligible_count = len(pinned_spec.worker_roster) - len(evicted_in_roster)
                    if eligible_count < min_quorum:
                        raise InsufficientQuorumError(
                            f"Run {pinned_spec.run_id!r} lost quorum: only {eligible_count} non-evicted "
                            f"workers remain (< min_quorum={min_quorum}); evicted={evicted_in_roster}"
                        )
                    raise ValidationError(
                        f"Pinned worker_roster for run {pinned_spec.run_id!r} contains evicted "
                        f"worker(s): {evicted_in_roster}"
                    )

                # Enforce committed parent ancestry (verified genesis OR durably committed in ledger + edge)
                parent_ckpt = self.checkpoint_store.verify_committed_parent(
                    pinned_spec.parent_checkpoint_digest,
                    committed_ledger=ledger,
                    execution_limits=self.execution_limits,
                )

            parent_model_cfg = ModelConfig.from_dict(parent_ckpt.manifest.model_config)
            if parent_model_cfg != self.model_config:
                raise ValidationError(
                    f"Aggregator model_config ({self.model_config}) does not match parent checkpoint "
                    f"model_config ({parent_model_cfg})"
                )
            if pinned_spec.round_id <= parent_ckpt.manifest.round_id:
                raise ValidationError(
                    f"round_id ({pinned_spec.round_id}) must be strictly greater than "
                    f"parent checkpoint round_id ({parent_ckpt.manifest.round_id})"
                )

            expected_codec = str(outer_cfg["compression"])
            # Derive wire schema strictly from the bounded, verified ModelConfig & validated checkpoint
            expected_shapes = self.model_config.validate_parameter_state(
                parent_ckpt.weights,
                label="parent_weights",
                allow_empty=False,
                require_finite=True,
                error_cls=CheckpointIntegrityError,
                limits=self.execution_limits,
                max_parameter_bytes=self.checkpoint_store.max_tensor_bytes,
            )
            self.model_config.validate_parameter_state(
                parent_ckpt.outer_state,
                label="parent_outer_state",
                allow_empty=(parent_ckpt.manifest.outer_state_format == "empty"),
                require_finite=True,
                error_cls=CheckpointIntegrityError,
                limits=self.execution_limits,
                max_parameter_bytes=self.checkpoint_store.max_tensor_bytes,
            )
            expected_wire_bytes = compute_expected_wire_bytes(expected_shapes, expected_codec)

            default_round_budget = min(
                MAX_WIRE_BYTES,
                max(expected_wire_bytes, expected_wire_bytes * effective_max_participants),
            )
            effective_max_round_bytes = default_round_budget
            if self.max_round_bytes is not None:
                effective_max_round_bytes = min(effective_max_round_bytes, self.max_round_bytes)
            if "max_round_bytes" in outer_cfg:
                effective_max_round_bytes = min(
                    effective_max_round_bytes, int(outer_cfg["max_round_bytes"])
                )

            self._active = _ActiveRoundState(
                spec=pinned_spec,
                parent_ckpt=parent_ckpt,
                expected_codec=expected_codec,
                expected_shapes=expected_shapes,
                expected_wire_bytes=expected_wire_bytes,
                expected_decoded_bytes=expected_decoded_bytes,
                max_participants=effective_max_participants,
                max_round_bytes=effective_max_round_bytes,
                evicted_workers=frozenset(evicted_for_run.keys()),
                phase="commit",
            )

    def submit_commitment(self, round_id: int, commitment: Commitment) -> None:
        """Accept a worker's Phase-1 BLAKE3 hash commitment prior to commit-window close."""
        with self._round_lock:
            if self._active is None:
                raise ValidationError("No active round open")
            if self._active.phase == "finalizing":
                raise ValidationError(
                    f"Round {self._active.spec.round_id} finalization is already in progress"
                )
            self._check_deadline(self._active.spec)
            if self._active.phase != "commit":
                raise ValidationError("Commit window is already closed")
            if type(commitment) is not Commitment or type(round_id) is not int:
                raise ValidationError("Expected a Commitment and integer round_id")
            # Rebuild and validate every scalar before using it as a key or retaining it.
            commitment = Commitment(
                round_id=commitment.round_id,
                worker_id=commitment.worker_id,
                compressed_delta_digest=commitment.compressed_delta_digest,
                local_loss=commitment.local_loss,
                commit_digest=commitment.commit_digest,
                timestamp_ms=commitment.timestamp_ms,
            )
            if round_id != self._active.spec.round_id or commitment.round_id != self._active.spec.round_id:
                raise ValidationError(
                    f"Commitment round_id ({round_id}/{commitment.round_id}) "
                    f"does not match active round {self._active.spec.round_id}"
                )
            persisted_evicted = self.evicted_workers_for_run(self._active.spec.run_id)
            if commitment.worker_id in self._active.evicted_workers or commitment.worker_id in persisted_evicted:
                reason = persisted_evicted.get(commitment.worker_id, "replay_audit_failed")
                raise ValidationError(
                    f"Worker {commitment.worker_id!r} is evicted from run "
                    f"{self._active.spec.run_id!r}: {reason}"
                )
            if commitment.worker_id not in self._active.spec.worker_roster:
                raise ValidationError(
                    f"Worker {commitment.worker_id!r} is not in pinned worker_roster for round {round_id}"
                )
            if commitment.worker_id in self._active.commitments:
                raise DuplicateSubmissionError(
                    f"Worker {commitment.worker_id!r} already committed in round {round_id}"
                )
            if len(self._active.commitments) >= self._active.max_participants:
                raise ValidationError(
                    f"Round {round_id} reached max_participants limit ({self._active.max_participants})"
                )
            self._active.commitments[commitment.worker_id] = commitment

    def close_commit_window(self, round_id: int) -> None:
        """Freeze Phase-1 commitments, derive post-commitment audit order, and open Phase-2 reveals."""
        with self._round_lock:
            if self._active is None or self._active.spec.round_id != round_id:
                raise ValidationError(f"Round {round_id} is not the active round")
            if self._active.phase == "finalizing":
                raise ValidationError(
                    f"Round {self._active.spec.round_id} finalization is already in progress"
                )
            self._check_deadline(self._active.spec)
            if self._active.phase != "commit":
                raise ValidationError(f"Round {round_id} commit window is already closed")
            # Draw only after the transcript is frozen. A last contributor who
            # knows the other updates must not be able to choose its audit rank.
            self._active.audit_nonce = token_bytes(32)
            self._active.audit_order = select_audit_order(
                self._active.spec, self._active.commitments, nonce=self._active.audit_nonce
            )
            self._active.phase = "reveal"

    def submit_reveal(
        self,
        round_id: int,
        worker_id: str,
        compressed_delta: CompressedDelta | bytes | bytearray | memoryview,
    ) -> None:
        """Bound-check, snapshot, preflight, and verify a worker's Phase-2 reveal against its commitment."""
        with self._round_lock:
            if self._active is None or self._active.spec.round_id != round_id:
                raise ValidationError(f"Round {round_id} is not the active round")
            if self._active.phase == "finalizing":
                raise ValidationError(
                    f"Round {self._active.spec.round_id} finalization is already in progress"
                )
            self._check_deadline(self._active.spec)
            if self._active.phase != "reveal":
                raise ValidationError("Cannot reveal before commit window closes")
            validate_id(worker_id, "worker_id")
            persisted_evicted = self.evicted_workers_for_run(self._active.spec.run_id)
            if worker_id in self._active.evicted_workers or worker_id in persisted_evicted:
                reason = persisted_evicted.get(worker_id, "replay_audit_failed")
                raise ValidationError(
                    f"Worker {worker_id!r} is evicted from run {self._active.spec.run_id!r}: {reason}"
                )
            if worker_id not in self._active.commitments:
                raise UncommittedWorkerError(
                    f"Worker {worker_id!r} did not submit a commitment for round {round_id}"
                )
            if worker_id in self._active.rejected_workers:
                raise DuplicateSubmissionError(
                    f"Worker {worker_id!r} was already terminally rejected in round {round_id}: "
                    f"{self._active.rejected_workers[worker_id]}"
                )
            if worker_id in self._active.reveals:
                raise DuplicateSubmissionError(
                    f"Worker {worker_id!r} already opened a reveal for round {round_id}"
                )

            active = self._active
            raw = (
                compressed_delta.wire_bytes
                if isinstance(compressed_delta, CompressedDelta)
                else compressed_delta
            )

            # Validate buffer layout & true byte count (nbytes) BEFORE any copy or budget math
            try:
                _buf, raw_nbytes = validate_wire_buffer(
                    raw,
                    max_wire_bytes=MAX_WIRE_BYTES,
                    min_wire_bytes=0,
                )
            except MalformedDeltaError as exc:
                active.rejected_workers[worker_id] = _extract_rejection_tag(exc)
                raise

            remaining_budget = active.max_round_bytes - active.retained_reveal_bytes
            if raw_nbytes > remaining_budget:
                active.rejected_workers[worker_id] = "round_byte_budget_exceeded"
                raise MalformedDeltaError(
                    f"round_byte_budget_exceeded: retained={active.retained_reveal_bytes} + "
                    f"incoming={raw_nbytes} > max_round_bytes={active.max_round_bytes}"
                )

            # Single-frame pre-copy wire ceiling: no valid frame can exceed expected_wire_bytes
            # for the pinned model + codec or the remaining round budget.
            max_single_copy = min(MAX_WIRE_BYTES, remaining_budget, active.expected_wire_bytes)
            if raw_nbytes > max_single_copy:
                active.rejected_workers[worker_id] = f"wire_size_exceeded:{raw_nbytes}>{max_single_copy}"
                raise MalformedDeltaError(
                    f"wire_size_exceeded:{raw_nbytes}>{max_single_copy}"
                )

            try:
                snapshot, actual_delta_digest = _snapshot_untrusted_delta(
                    compressed_delta,
                    max_wire_bytes=max_single_copy,
                    expected_codec=active.expected_codec,
                    expected_shapes=active.expected_shapes,
                    max_decoded_bytes=active.expected_decoded_bytes,
                    raw_override=raw,
                )
            except MalformedDeltaError as exc:
                active.rejected_workers[worker_id] = _extract_rejection_tag(exc)
                raise

            commitment = active.commitments[worker_id]
            expected_commit = compute_commit_digest(
                round_id=round_id,
                worker_id=worker_id,
                compressed_delta_digest=actual_delta_digest,
                local_loss=commitment.local_loss,
            )
            if (
                actual_delta_digest != commitment.compressed_delta_digest
                or expected_commit != commitment.commit_digest
            ):
                active.rejected_workers[worker_id] = "commitment_mismatch"
                raise CommitmentMismatchError(
                    f"Opened delta digest mismatch for worker {worker_id!r} in round {round_id}"
                )

            # Retain exactly the immutable bytes we bounded, hashed and preflighted.
            active.reveals[worker_id] = snapshot
            active.retained_reveal_bytes += len(snapshot)

    def evaluate_validation_gate(
        self,
        *,
        parent_weights: dict[str, torch.Tensor],
        candidate_weights: dict[str, torch.Tensor],
        eval_bytes: bytes,
        round_spec: RoundSpec,
    ) -> tuple[float, float]:
        """Evaluate held-out validation loss gate on pinned ``eval_shard_digest``."""
        eval_bytes = snapshot_flat_bytes(
            eval_bytes, label="eval_bytes", max_bytes=self.execution_limits.max_shard_bytes
        )
        if blake3_hex(eval_bytes) != round_spec.eval_shard_digest:
            raise ValidationError(
                f"eval_bytes BLAKE3 digest does not match pinned eval_shard_digest "
                f"{round_spec.eval_shard_digest}"
            )
        inner_cfg = round_spec.inner_optimizer_config
        seq_len = int(inner_cfg["seq_len"])
        batch_size = int(inner_cfg["batch_size"])
        validate_eval_limits(
            seq_len=seq_len,
            batch_size=batch_size,
            d_model=self.model_config.d_model,
            d_ff=self.model_config.d_ff,
            n_heads=self.model_config.n_heads,
            vocab_size=self.model_config.vocab_size,
            max_model_seq_len=self.model_config.max_seq_len,
            n_layers=self.model_config.n_layers,
            dtype_bytes=4,
            training=False,
            eval_len_bytes=len(eval_bytes),
            limits=self.execution_limits,
        )
        # Validate parent & candidate tensor schemas strictly BEFORE constructing TinyCausalLM (INV-7)
        self.model_config.validate_parameter_state(
            parent_weights,
            label="parent_weights",
            allow_empty=False,
            require_finite=False,
            error_cls=ValidationError,
            limits=self.execution_limits,
        )
        self.model_config.validate_parameter_state(
            candidate_weights,
            label="candidate_weights",
            allow_empty=False,
            require_finite=False,
            error_cls=ValidationError,
            limits=self.execution_limits,
        )
        if (
            self.corpus is not None
            and self.corpus.dataset_manifest_digest == round_spec.dataset_manifest_digest
            and self.corpus.eval_shard_digest == round_spec.eval_shard_digest
        ):
            self.corpus.validate_round_disjoint(round_spec, execution_limits=self.execution_limits)
        elif self.corpus is None:
            default_corpus = _get_default_corpus()
            if (
                default_corpus.dataset_manifest_digest == round_spec.dataset_manifest_digest
                and default_corpus.eval_shard_digest == round_spec.eval_shard_digest
            ):
                default_corpus.validate_round_disjoint(round_spec, execution_limits=self.execution_limits)
        raw_reg = round_spec.outer_optimizer_config.get("max_val_regression", 0.05)
        if isinstance(raw_reg, bool) or not isinstance(raw_reg, (int, float)):
            raise ValidationError(f"max_val_regression must be a finite number, got {raw_reg!r}")
        max_val_regression = float(raw_reg)
        if not math.isfinite(max_val_regression) or max_val_regression < 0.0:
            raise ValidationError(
                f"max_val_regression must be finite and >= 0.0, got {max_val_regression!r}"
            )

        def loss_for(weights: dict[str, torch.Tensor]) -> float:
            # Never reuse parameter identities across the gate: AMP can cache
            # casts by identity across in-place loads. Keep only one model live.
            model = TinyCausalLM(self.model_config).to(self.device)
            load_parameter_state(model, weights, device=self.device)
            return evaluate_loss(
                model,
                eval_bytes,
                seq_len=seq_len,
                batch_size=batch_size,
                device=self.device,
                execution_limits=self.execution_limits,
            )

        parent_val = loss_for(parent_weights)
        child_val = loss_for(candidate_weights)

        if (
            not math.isfinite(parent_val)
            or not math.isfinite(child_val)
            or child_val > parent_val + max_val_regression
        ):
            raise ValidationGateError(
                f"Validation gate rejected round {round_spec.round_id}: "
                f"child_val_loss={child_val:.6f} vs parent_val_loss={parent_val:.6f} "
                f"+ max_val_regression={max_val_regression:.6f}",
                parent_val_loss=parent_val,
                child_val_loss=child_val,
                max_val_regression=max_val_regression,
            )
        return parent_val, child_val

    def _resolve_audit_corpus(
        self,
        spec: RoundSpec,
        corpus: PublicCorpus | None,
    ) -> PublicCorpus:
        candidate = corpus if corpus is not None else self.corpus
        if candidate is not None:
            if candidate.dataset_manifest_digest != spec.dataset_manifest_digest:
                raise ValidationError(
                    "Audit corpus dataset_manifest_digest does not match RoundSpec"
                )
            if candidate.eval_shard_digest != spec.eval_shard_digest:
                raise ValidationError(
                    "Audit corpus eval_shard_digest does not match RoundSpec"
                )
            return candidate
        default_corpus = _get_default_corpus()
        if (
            default_corpus.dataset_manifest_digest == spec.dataset_manifest_digest
            and default_corpus.eval_shard_digest == spec.eval_shard_digest
        ):
            return default_corpus
        raise ValidationError(
            "A PublicCorpus matching RoundSpec.dataset_manifest_digest is required "
            "for pre-commit replay auditing"
        )

    @staticmethod
    def _filter_and_compute_clip_scales(
        candidates: list[tuple[str, torch.Tensor]],
        *,
        norm_low_mult: float,
        norm_high_mult: float,
        norm_clip_mult: float,
        min_cosine: float,
    ) -> tuple[list[str], list[float], dict[str, str], float]:
        """Filter by L2 norm and median cosine; compute one clip factor per survivor."""
        if not candidates:
            return [], [], {}, 0.0
        vectors = [vec for _, vec in candidates]
        norms = torch.stack([torch.linalg.vector_norm(vec) for vec in vectors])
        median_norm = float(torch.median(norms).item())
        if not math.isfinite(median_norm) or median_norm <= MIN_UPDATE_NORM:
            rejected = {wid: "degenerate_zero_median" for wid, _ in candidates}
            return [], [], rejected, 0.0

        coord_med = _coordinate_median(vectors)
        coord_med_norm = float(torch.linalg.vector_norm(coord_med).item())
        n_valid = len(candidates)

        surviving_ids: list[str] = []
        clip_scales: list[float] = []
        rejected: dict[str, str] = {}

        for idx, (wid, vec) in enumerate(candidates):
            norm_i = float(norms[idx].item())
            if not math.isfinite(norm_i) or norm_i <= MIN_UPDATE_NORM:
                rejected[wid] = "degenerate_zero_update"
                continue
            if norm_i < norm_low_mult * median_norm:
                rejected[wid] = f"norm_below_threshold:{norm_i:.6f}<{norm_low_mult * median_norm:.6f}"
                continue
            if norm_i > norm_high_mult * median_norm:
                rejected[wid] = f"norm_above_threshold:{norm_i:.6f}>{norm_high_mult * median_norm:.6f}"
                continue

            if n_valid >= 3:
                if coord_med_norm <= MIN_UPDATE_NORM:
                    rejected[wid] = "degenerate_coord_median"
                    continue
                cos_i = _cosine_similarity_1d(vec, coord_med)
                if cos_i < min_cosine:
                    rejected[wid] = f"cosine_below_threshold:{cos_i:.4f}<{min_cosine:.4f}"
                    continue

            surviving_ids.append(wid)
            clip_scales.append(min(1.0, norm_clip_mult * median_norm / norm_i))

        return surviving_ids, clip_scales, rejected, median_norm

    def _commit_round_locked(
        self,
        *,
        spec: RoundSpec,
        candidate_weights: dict[str, torch.Tensor],
        new_outer_state: dict[str, torch.Tensor],
        parent_val_loss: float,
        child_val_loss: float,
        contributors: Iterable[str] = (),
    ) -> str:
        """Atomically persist checkpoint, verified lineage edge, and conditional ledger entry."""
        key = (spec.parent_checkpoint_digest, spec.round_id)
        lineage_hash = spec.lineage_hash()
        spec_digest = spec.spec_digest()
        contributor_tuple = tuple(contributors)

        with self._store_lock():
            # Enforce one consistent deadline policy at conditional commit BEFORE staging/writing
            self._check_deadline(spec)
            ledger = self._load_ledger_locked()
            if key in ledger:
                raise DuplicateRoundError(
                    f"Round ({spec.parent_checkpoint_digest[:12]}..., round_id={spec.round_id}) "
                    f"was already committed as {ledger[key][:12]}..."
                )

            edge_path = self.checkpoint_store.edge_path(spec.parent_checkpoint_digest, spec.round_id)
            if edge_path.exists() or edge_path.is_symlink():
                raise DuplicateRoundError(
                    f"Lineage edge already exists for ({spec.parent_checkpoint_digest[:12]}..., "
                    f"round_id={spec.round_id})"
                )

            # Re-verify committed parent ancestry under the final publication lock BEFORE staging/writing
            verified_parent = self.checkpoint_store.verify_committed_parent(
                spec.parent_checkpoint_digest,
                committed_ledger=ledger,
                execution_limits=self.execution_limits,
            )
            if ModelConfig.from_dict(verified_parent.manifest.model_config) != self.model_config:
                raise CheckpointIntegrityError(
                    f"Parent checkpoint {spec.parent_checkpoint_digest} model_config changed before commit"
                )
            if spec.round_id <= verified_parent.manifest.round_id:
                raise CheckpointIntegrityError(
                    f"round_id ({spec.round_id}) <= parent checkpoint round_id "
                    f"({verified_parent.manifest.round_id})"
                )

            # Re-check run evictions under the final store lock before publishing any child.
            current_evicted = self._read_evictions_locked().get(spec.run_id, {})
            stale_evicted = {
                wid: str(current_evicted[wid]["reason"])
                for wid in contributor_tuple
                if wid in current_evicted
            }
            if stale_evicted:
                raise _StaleEvictionConflict(stale_evicted)

            eval_seq_len = int(spec.inner_optimizer_config["seq_len"])
            eval_batch_size = int(spec.inner_optimizer_config["batch_size"])
            manifest, tmp_dir = self.checkpoint_store.stage_checkpoint(
                weights=candidate_weights,
                outer_state=new_outer_state,
                model_config=self.model_config,
                round_id=spec.round_id,
                parent_checkpoint_digest=spec.parent_checkpoint_digest,
                lineage_hash=lineage_hash,
                val_loss=child_val_loss,
                parent_val_loss=parent_val_loss,
                eval_shard_digest=spec.eval_shard_digest,
                eval_seq_len=eval_seq_len,
                eval_batch_size=eval_batch_size,
                round_spec=spec,
            )
            child_digest = manifest.child_checkpoint_digest
            target_dir = self.checkpoint_store.checkpoint_path(child_digest)
            ckpt_existed_before = target_dir.exists()
            edge_existed_before = edge_path.exists()

            pending_record = {
                "version": 1,
                "parent_checkpoint_digest": spec.parent_checkpoint_digest,
                "round_id": spec.round_id,
                "child_checkpoint_digest": child_digest,
                "lineage_hash": lineage_hash,
                "staging_name": tmp_dir.name,
                "ckpt_existed_before": ckpt_existed_before,
                "edge_existed_before": edge_existed_before,
            }
            edge = LineageEdge(
                format_version=1,
                parent_checkpoint_digest=spec.parent_checkpoint_digest,
                round_id=spec.round_id,
                child_checkpoint_digest=child_digest,
                lineage_hash=lineage_hash,
                spec_digest=spec_digest,
                val_loss=float(child_val_loss),
                parent_val_loss=float(parent_val_loss),
                eval_shard_digest=spec.eval_shard_digest,
                eval_seq_len=eval_seq_len,
                eval_batch_size=eval_batch_size,
            )
            next_ledger = dict(ledger)
            next_ledger[key] = child_digest

            # Enforce max_metadata_bytes on ALL store metadata files BEFORE publishing anything.
            max_meta = self.checkpoint_store.max_metadata_bytes
            try:
                pending_raw = canonical_json_bytes(pending_record)
                if len(pending_raw) > max_meta:
                    raise CheckpointIntegrityError(
                        f"Serialized {self._pending_path.name!r} ({len(pending_raw)} bytes) "
                        f"exceeds max_metadata_bytes ({max_meta} bytes)"
                    )
                edge_raw = canonical_json_bytes(edge.to_dict())
                if len(edge_raw) > max_meta:
                    raise CheckpointIntegrityError(
                        f"Serialized lineage edge {edge_path.name!r} ({len(edge_raw)} bytes) "
                        f"exceeds max_metadata_bytes ({max_meta} bytes)"
                    )
                ledger_raw = canonical_json_bytes(_ledger_payload(next_ledger))
                if len(ledger_raw) > max_meta:
                    raise CheckpointIntegrityError(
                        f"Serialized {self._ledger_path.name!r} ({len(ledger_raw)} bytes) "
                        f"exceeds max_metadata_bytes ({max_meta} bytes)"
                    )
                _atomic_write_json(self._pending_path, pending_record, max_bytes=max_meta)
            except Exception:
                # Publication has not started. Remove only our staging directory;
                # a renamed journal is safe to recover on restart.
                safe_rmtree_direct_child(self.checkpoint_store.checkpoints_dir, tmp_dir.name)
                _fsync_dir(self.checkpoint_store.checkpoints_dir)
                raise

            try:
                self.checkpoint_store.publish_staged_checkpoint(manifest, tmp_dir)
                self.checkpoint_store.save_lineage_edge(edge)

                # Reload and validate persisted parent, child, lineage edge, and gate loss BEFORE ledger commit
                self.checkpoint_store.verify_precommit_edge(
                    spec.parent_checkpoint_digest,
                    spec.round_id,
                    child_digest,
                    spec,
                    expected_parent_val_loss=parent_val_loss,
                    expected_child_val_loss=child_val_loss,
                    execution_limits=self.execution_limits,
                )

                # An external deletion or rewrite must not be healed by publishing
                # our stale snapshot, even after staging has completed.
                if self._read_ledger_file_locked() != ledger:
                    raise CheckpointIntegrityError("Committed ledger changed during publication")
                # Re-check deadline immediately before the irrevocable ledger commit
                self._check_deadline(spec)
                self._write_ledger_locked(next_ledger)
                safe_unlink_direct_child(self.checkpoint_store.root_dir, self._pending_path.name)
                _fsync_dir(self.checkpoint_store.root_dir)
                return child_digest
            except Exception:
                # Roll back only if the ledger was not durably updated. If rollback or
                # directory sync fails, retain .pending_commit.json for restart recovery.
                try:
                    current_ledger: dict[tuple[str, int], str] | None = self._read_ledger_file_locked()
                except Exception:
                    current_ledger = None
                if current_ledger is not None:
                    referenced = set(current_ledger.values()) | {
                        parent_d for parent_d, _ in current_ledger.keys()
                    }
                    if key not in current_ledger or current_ledger[key] != child_digest:
                        rollback_clean = True
                        if not edge_existed_before:
                            try:
                                safe_unlink_direct_child(self.checkpoint_store.edges_dir, edge_path.name)
                            except (CheckpointIntegrityError, OSError):
                                rollback_clean = False
                        if not ckpt_existed_before and child_digest not in referenced:
                            try:
                                if self.checkpoint_store.exists(child_digest):
                                    existing = self.checkpoint_store.load_checkpoint(child_digest)
                                    if (
                                        existing.manifest.round_id == spec.round_id
                                        and existing.manifest.parent_checkpoint_digest
                                        == spec.parent_checkpoint_digest
                                        and existing.manifest.lineage_hash == lineage_hash
                                    ):
                                        safe_rmtree_direct_child(
                                            self.checkpoint_store.checkpoints_dir, child_digest
                                        )
                            except (CheckpointIntegrityError, OSError):
                                rollback_clean = False
                        try:
                            safe_rmtree_direct_child(self.checkpoint_store.checkpoints_dir, tmp_dir.name)
                        except (CheckpointIntegrityError, OSError):
                            rollback_clean = False
                        if rollback_clean:
                            try:
                                _fsync_dir(self.checkpoint_store.edges_dir)
                                _fsync_dir(self.checkpoint_store.checkpoints_dir)
                            except OSError:
                                rollback_clean = False
                        if rollback_clean:
                            try:
                                safe_unlink_direct_child(
                                    self.checkpoint_store.root_dir, self._pending_path.name
                                )
                                _fsync_dir(self.checkpoint_store.root_dir)
                            except (CheckpointIntegrityError, OSError):
                                pass
                raise

    @fp32_arithmetic()
    def finalize_round(
        self,
        eval_bytes: bytes,
        *,
        corpus: PublicCorpus | None = None,
    ) -> RoundResult:
        """All-gather, filter, replay-audit, aggregate, validate, and atomically commit the round."""
        owner_token = secrets.token_hex(16)
        with self._round_lock:
            if self._active is None:
                raise ValidationError("No active round to finalize")
            active = self._active
            spec = active.spec

            # Check finalization ownership BEFORE any expiry cleanup so a second caller
            # can never clear or interfere with an in-flight owning finalizer.
            if active.phase == "finalizing":
                raise ValidationError(f"Round {spec.round_id} finalization is already in progress")

            try:
                self._check_deadline(spec)
            except RoundExpiredError:
                self._active = None
                raise

            if active.phase != "reveal":
                raise ValidationError("Must close commit window before finalizing round")
            eval_bytes = snapshot_flat_bytes(
                eval_bytes, label="eval_bytes", max_bytes=self.execution_limits.max_shard_bytes
            )
            if blake3_hex(eval_bytes) != spec.eval_shard_digest:
                raise ValidationError("eval_bytes digest does not match RoundSpec.eval_shard_digest")

            # Freeze active round and take sole ownership of finalization & release
            active.phase = "finalizing"
            active.finalizer_owner = owner_token
            commitments_snap = dict(active.commitments)
            reveals_snap = dict(active.reveals)
            rejected_snap = dict(active.rejected_workers)
            audit_order_snap = active.audit_order
            evicted_snap = set(active.evicted_workers)

        try:
            key = (spec.parent_checkpoint_digest, spec.round_id)
            with self._store_lock():
                self._check_deadline(spec)
                ledger = self._load_ledger_locked()
                if key in ledger:
                    raise DuplicateRoundError(
                        f"Round ({spec.parent_checkpoint_digest[:12]}..., round_id={spec.round_id}) already applied"
                    )
                self.checkpoint_store.verify_committed_parent(
                    spec.parent_checkpoint_digest,
                    committed_ledger=ledger,
                    execution_limits=self.execution_limits,
                )
                persisted_evicted = self._read_evictions_locked().get(spec.run_id, {})

            # RoundSpec requires at least one pre-commit replay.
            audit_corpus = self._resolve_audit_corpus(spec, corpus)
            audit_limits = merge_execution_limits(self.execution_limits, audit_corpus.execution_limits)
            audit_corpus.validate_round_disjoint(spec, execution_limits=audit_limits)

            parent_weights = active.parent_ckpt.weights
            parent_outer = active.parent_ckpt.outer_state
            sorted_names = sorted(parent_weights.keys())

            outer_cfg = spec.outer_optimizer_config
            trim_beta = float(outer_cfg["trim_beta"])
            norm_low_mult = float(outer_cfg["norm_low_mult"])
            norm_high_mult = float(outer_cfg["norm_high_mult"])
            norm_clip_mult = float(outer_cfg["norm_clip_mult"])
            min_cosine = float(outer_cfg["min_cosine"])
            min_quorum = int(outer_cfg.get("min_quorum", 3))
            outer_lr = float(outer_cfg["outer_lr"])
            nesterov_mu = float(outer_cfg["nesterov_momentum"])
            audit_sample_count = int(outer_cfg.get("audit_sample_count", 1))
            audit_tol = float(outer_cfg.get("audit_tol", 1e-2))
            audit_min_cosine = float(outer_cfg.get("audit_min_cosine", 0.99))

            rejected = dict(rejected_snap)
            pool: list[tuple[str, torch.Tensor]] = []
            total_compressed_bytes = 0

            # Exclude workers already evicted in the store before decoding/filtering
            for wid in sorted(commitments_snap.keys()):
                if wid in persisted_evicted:
                    rejected[wid] = f"evicted:{persisted_evicted[wid]['reason']}"
                elif wid in evicted_snap and wid not in rejected:
                    rejected[wid] = "evicted:replay_audit_failed"

            # Record committed-but-unrevealed workers
            for wid in sorted(commitments_snap.keys()):
                if wid not in reveals_snap and wid not in rejected:
                    rejected[wid] = "unrevealed"

            # 1. All-gather decompression from verified immutable reveal snapshots + finite/degenerate checks
            for wid in sorted(reveals_snap.keys()):
                if wid in rejected:
                    continue
                comp = reveals_snap[wid]
                total_compressed_bytes += len(comp)
                try:
                    tensors = decompress_delta(
                        comp,
                        expected_codec=active.expected_codec,
                        expected_shapes=active.expected_shapes,
                        max_wire_bytes=active.expected_wire_bytes,
                        max_decoded_bytes=active.expected_decoded_bytes,
                    )
                except MalformedDeltaError as exc:
                    rejected[wid] = _extract_rejection_tag(exc)
                    continue

                if any(not torch.isfinite(t).all().item() for t in tensors.values()):
                    rejected[wid] = "non_finite_values"
                    del tensors
                    continue

                flat = _flatten_state(tensors, sorted_names)
                del tensors
                norm_i = float(torch.linalg.vector_norm(flat).item())
                if not math.isfinite(norm_i) or norm_i <= MIN_UPDATE_NORM:
                    rejected[wid] = "degenerate_zero_update"
                    continue

                pool.append((wid, flat))

            if len(pool) < min_quorum:
                raise InsufficientQuorumError(
                    f"Only {len(pool)} valid updates after sanity checks "
                    f"(need min_quorum={min_quorum}); rejected={rejected}"
                )

            audited_workers: list[str] = []
            audited_passed: set[str] = set()

            # Outer retry loop handles concurrent run evictions detected under the final store lock.
            while True:
                # 2 & 3. Fixed-point Byzantine filtering + pre-commit deterministic replay audit gate.
                # Filter exclusions are terminal (never re-admitted on median shift), and after any
                # replay-audit eviction we re-filter the remaining unclipped survivors, re-check
                # quorum, and ensure the final contributor set satisfies the configured audit coverage.
                while True:
                    surviving_ids, clip_scales, filter_rejected, median_norm = (
                        self._filter_and_compute_clip_scales(
                            pool,
                            norm_low_mult=norm_low_mult,
                            norm_high_mult=norm_high_mult,
                            norm_clip_mult=norm_clip_mult,
                            min_cosine=min_cosine,
                        )
                    )
                    # Filter exclusions are terminal for this round
                    rejected.update(filter_rejected)
                    surviving_set = set(surviving_ids)
                    pool = [(wid, vec) for wid, vec in pool if wid in surviving_set]

                    m = len(surviving_ids)
                    trim_k = math.floor(trim_beta * m)
                    if m < min_quorum or m <= 2 * trim_k:
                        raise InsufficientQuorumError(
                            f"Insufficient surviving workers after Byzantine filter: m={m}, "
                            f"min_quorum={min_quorum}, trim_k={trim_k}; rejected={rejected}"
                        )

                    target_audits = [
                        wid for wid in audit_order_snap if wid in surviving_set
                    ][: min(audit_sample_count, len(surviving_ids))]
                    pending_audits = [wid for wid in target_audits if wid not in audited_passed]
                    if not pending_audits:
                        break

                    round_audit_failures: dict[str, str] = {}
                    for wid in pending_audits:
                        audited_workers.append(wid)
                        assignment = audit_corpus.derive_worker_assignment(
                            spec, wid, execution_limits=audit_limits
                        )
                        audit_res = audit_worker_update(
                            spec,
                            active.parent_ckpt,
                            assignment.slice_bytes,
                            assignment.worker_seed,
                            reveals_snap[wid],
                            tol=audit_tol,
                            worker_id=wid,
                            model_config=self.model_config,
                            min_cosine=audit_min_cosine,
                            device=self.device,
                            execution_limits=audit_limits,
                        )
                        if audit_res.passed:
                            audited_passed.add(wid)
                        else:
                            reason = f"replay_audit_failed:{audit_res.reason}"
                            rejected[wid] = reason
                            round_audit_failures[wid] = reason

                    if round_audit_failures:
                        # Durably evict replay-audit failures for this run before continuing or failing quorum
                        self._record_run_evictions(spec.run_id, spec.round_id, round_audit_failures)
                        pool = [(wid, vec) for wid, vec in pool if wid not in round_audit_failures]
                        if len(pool) < min_quorum:
                            raise InsufficientQuorumError(
                                f"Insufficient valid workers after replay audit evictions "
                                f"({len(pool)} < min_quorum={min_quorum}); rejected={rejected}"
                            )
                        continue

                    break

                assert set(surviving_ids).isdisjoint(set(rejected.keys()))

                # 4. Coordinate-wise trimmed mean over all-gathered surviving vectors
                agg_vec = _clipped_trimmed_mean([vec for _, vec in pool], clip_scales, trim_k)
                aggregated_norm = float(torch.linalg.vector_norm(agg_vec).item())
                if not math.isfinite(aggregated_norm) or aggregated_norm <= MIN_UPDATE_NORM:
                    raise InsufficientQuorumError(
                        f"Degenerate zero aggregated pseudo-gradient (norm={aggregated_norm})"
                    )
                agg_delta = _unflatten_state(agg_vec, parent_weights, sorted_names)

                # 5. Outer SGD step with Nesterov momentum (matches DiLoCo outer optimizer)
                candidate_weights: dict[str, torch.Tensor] = {}
                new_outer_state: dict[str, torch.Tensor] = {}
                for name in sorted_names:
                    g = agg_delta[name]
                    v_prev = parent_outer.get(name)
                    v_new = torch.empty_like(g, dtype=torch.float32)
                    if v_prev is None:
                        v_new.copy_(g)
                    else:
                        torch.mul(v_prev, nesterov_mu, out=v_new).add_(g)
                    nesterov_step = g + nesterov_mu * v_new
                    candidate_weights[name] = (
                        parent_weights[name].to(torch.float32) - outer_lr * nesterov_step
                    ).contiguous()
                    new_outer_state[name] = v_new.contiguous()

                # 6. Held-out validation loss gate on pinned eval_shard_digest
                parent_val_loss, child_val_loss = self.evaluate_validation_gate(
                    parent_weights=parent_weights,
                    candidate_weights=candidate_weights,
                    eval_bytes=eval_bytes,
                    round_spec=spec,
                )

                # 7. Locked atomic checkpoint + persisted edge verification + conditional ledger commit
                try:
                    child_digest = self._commit_round_locked(
                        spec=spec,
                        candidate_weights=candidate_weights,
                        new_outer_state=new_outer_state,
                        parent_val_loss=parent_val_loss,
                        child_val_loss=child_val_loss,
                        contributors=surviving_ids,
                    )
                    break
                except _StaleEvictionConflict as conflict:
                    self._check_deadline(spec)
                    for wid, reason in sorted(conflict.evicted.items()):
                        rejected[wid] = f"evicted:{reason}"
                    pool = [(wid, vec) for wid, vec in pool if wid not in conflict.evicted]
                    if len(pool) < min_quorum:
                        raise InsufficientQuorumError(
                            f"Insufficient valid workers after concurrent run evictions "
                            f"({len(pool)} < min_quorum={min_quorum}); rejected={rejected}"
                        ) from conflict
                    continue

            return RoundResult(
                round_id=spec.round_id,
                parent_checkpoint_digest=spec.parent_checkpoint_digest,
                child_checkpoint_digest=child_digest,
                lineage_hash=spec.lineage_hash(),
                parent_val_loss=parent_val_loss,
                child_val_loss=child_val_loss,
                accepted_workers=tuple(surviving_ids),
                rejected_workers=rejected,
                audited_workers=tuple(audited_workers),
                audit_nonce=active.audit_nonce,
                median_norm=median_norm,
                aggregated_norm=aggregated_norm,
                compressed_bytes_received=total_compressed_bytes,
            )
        finally:
            with self._round_lock:
                if self._active is active and active.finalizer_owner == owner_token:
                    self._active = None


@fp32_arithmetic()
def audit_worker_update(
    round_spec: RoundSpec,
    parent_state: dict[str, torch.Tensor] | CheckpointRecord,
    worker_slice: bytes,
    worker_seed: int,
    opened_delta: CompressedDelta | bytes | bytearray | memoryview,
    tol: float = 1e-2,
    *,
    worker_id: str = "audited-worker",
    model_config: ModelConfig | None = None,
    min_cosine: float = 0.99,
    device: str | torch.device = "cpu",
    execution_limits: ExecutionLimits | None = None,
) -> AuditResult:
    """Deterministically replay a worker's H inner steps and compare against ``opened_delta`` (R05).

    Replays local AdamW from ``(parent_state, worker_slice, worker_seed)``, applies the
    exact same pinned compression codec, and verifies bounded numerical tolerance
    (``max_abs_diff <= tol``, ``l2_rel_diff <= tol``, ``cosine_sim >= min_cosine``).
    Requires a verified parent ``ModelConfig`` (never guesses from tensor shapes) and
    enforces local ``ExecutionLimits`` before any tensor or model allocation.
    """
    limits = execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
    if not isinstance(limits, ExecutionLimits):
        raise ValidationError("execution_limits must be an ExecutionLimits instance")
    if not math.isfinite(tol) or tol < 0 or not -1 <= min_cosine <= 1:
        raise AuditConfigurationError("Invalid replay tolerance or cosine threshold")
    worker_slice = snapshot_flat_bytes(
        worker_slice, label="worker_slice", max_bytes=limits.max_shard_bytes
    )
    validate_round_spec_limits(
        round_spec,
        limits=limits,
        shard_len_bytes=len(worker_slice),
    )
    weights, cfg = _resolve_verified_audit_model_config(
        round_spec, parent_state, model_config, limits=limits
    )
    validate_execution_limits(
        round_spec,
        d_model=cfg.d_model,
        d_ff=cfg.d_ff,
        n_heads=cfg.n_heads,
        vocab_size=cfg.vocab_size,
        max_model_seq_len=cfg.max_seq_len,
        n_layers=cfg.n_layers,
        limits=limits,
        shard_len_bytes=len(worker_slice),
    )

    codec = str(round_spec.outer_optimizer_config["compression"])
    sorted_names = sorted(weights.keys())
    expected_shapes = {
        name: tuple(int(d) for d in weights[name].shape) for name in sorted_names
    }
    expected_wire_bytes = compute_expected_wire_bytes(expected_shapes, codec)
    expected_decoded_bytes = sum(weights[name].numel() * 4 for name in sorted_names)

    try:
        snapshot, _digest = _snapshot_untrusted_delta(
            opened_delta,
            max_wire_bytes=expected_wire_bytes,
            expected_codec=codec,
            expected_shapes=expected_shapes,
            max_decoded_bytes=expected_decoded_bytes,
        )
        opened_tensors = decompress_delta(
            snapshot,
            expected_codec=codec,
            expected_shapes=expected_shapes,
            max_wire_bytes=expected_wire_bytes,
            max_decoded_bytes=expected_decoded_bytes,
        )
    except MalformedDeltaError as exc:
        return AuditResult(
            worker_id=worker_id,
            round_id=round_spec.round_id,
            passed=False,
            max_abs_diff=float("inf"),
            l2_rel_diff=float("inf"),
            cosine_sim=0.0,
            reason=_extract_rejection_tag(exc),
        )

    for name in sorted_names:
        t = opened_tensors[name]
        if not bool(torch.isfinite(t).all().item()):
            return AuditResult(
                worker_id=worker_id,
                round_id=round_spec.round_id,
                passed=False,
                max_abs_diff=float("inf"),
                l2_rel_diff=float("inf"),
                cosine_sim=0.0,
                reason=f"non_finite_values:{name}",
            )

    expected_raw, _ = run_local_inner_steps(
        round_spec=round_spec,
        parent_weights=weights,
        model_config=cfg,
        shard_bytes=worker_slice,
        worker_seed=worker_seed,
        device=device,
        execution_limits=limits,
    )
    expected_compressed = compress_delta(expected_raw, codec=codec)
    expected_tensors = decompress_delta(
        expected_compressed,
        expected_codec=codec,
        expected_shapes=expected_shapes,
        max_wire_bytes=expected_wire_bytes,
        max_decoded_bytes=expected_decoded_bytes,
    )

    opened_vec = _flatten_state(opened_tensors, sorted_names)
    expected_vec = _flatten_state(expected_tensors, sorted_names)

    diff = (opened_vec - expected_vec).abs()
    max_abs_diff = float(diff.max().item())
    expected_norm = float(torch.linalg.vector_norm(expected_vec).item())
    opened_norm = float(torch.linalg.vector_norm(opened_vec).item())
    l2_rel_diff = float(torch.linalg.vector_norm(diff).item()) / max(expected_norm, MIN_UPDATE_NORM)
    cos_sim = _cosine_similarity_1d(opened_vec, expected_vec)

    passed = (
        MIN_UPDATE_NORM < expected_norm < math.inf
        and MIN_UPDATE_NORM < opened_norm < math.inf
        and math.isfinite(max_abs_diff)
        and math.isfinite(l2_rel_diff)
        and math.isfinite(cos_sim)
        and (max_abs_diff <= tol)
        and (l2_rel_diff <= tol)
        and (cos_sim >= min_cosine)
    )
    reason = (
        "ok"
        if passed
        else (
            f"replay_divergence:max_abs={max_abs_diff:.6f},l2_rel={l2_rel_diff:.6f},"
            f"cos={cos_sim:.6f}"
        )
    )
    return AuditResult(
        worker_id=worker_id,
        round_id=round_spec.round_id,
        passed=passed,
        max_abs_diff=max_abs_diff,
        l2_rel_diff=l2_rel_diff,
        cosine_sim=cos_sim,
        reason=reason,
    )

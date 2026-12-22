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
import json
import math
import os
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from pu_diloco.checkpoint import (
    CheckpointRecord,
    CheckpointStore,
    LineageEdge,
    _fsync_dir,
)
from pu_diloco.compression import (
    HEADER_SIZE,
    MAX_WIRE_BYTES,
    CompressedDelta,
    _CODEC_ID_TO_NAME,
    _parse_and_validate_header,
    compress_delta,
    compute_expected_wire_bytes,
    decompress_delta,
    preflight_delta,
)
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import (
    AUDIT_RANK_DOMAIN,
    AUDIT_SELECT_DOMAIN,
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    compute_commit_digest,
)
from pu_diloco.model import (
    ModelConfig,
    TinyCausalLM,
    evaluate_loss,
    load_parameter_state,
)
from pu_diloco.spec import (
    AuditResult,
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    InsufficientQuorumError,
    MalformedDeltaError,
    RoundExpiredError,
    RoundResult,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
)
from pu_diloco.worker import run_local_inner_steps

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - Windows fallback
    _fcntl = None

MIN_UPDATE_NORM = 1e-12
DEFAULT_MAX_PARTICIPANTS = 64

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


def _infer_model_config(parent_state: dict[str, torch.Tensor]) -> ModelConfig:
    """Infer TinyCausalLM ModelConfig from state dict shapes when not passed explicitly."""
    if "token_emb.weight" not in parent_state:
        return ModelConfig()
    vocab_size, d_model = parent_state["token_emb.weight"].shape
    n_layers = sum(1 for k in parent_state if k.endswith(".attn.qkv.weight"))
    d_ff = (
        int(parent_state["blocks.0.mlp.w_gate.weight"].shape[0])
        if "blocks.0.mlp.w_gate.weight" in parent_state
        else ModelConfig().d_ff
    )
    default_heads = ModelConfig().n_heads
    n_heads = default_heads if d_model % default_heads == 0 else 2
    return ModelConfig(
        vocab_size=int(vocab_size),
        d_model=int(d_model),
        n_heads=int(n_heads),
        n_layers=max(1, int(n_layers)),
        d_ff=int(d_ff),
    )


def _cosine_similarity_1d(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na == 0.0 or nb == 0.0 or not math.isfinite(na) or not math.isfinite(nb):
        return 0.0
    cos = float(torch.dot(a, b).item() / (na * nb))
    return cos if math.isfinite(cos) else 0.0


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp_path = path.parent / f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}"
    raw = canonical_json_bytes(data)
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(raw)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        _fsync_dir(path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def select_audit_order(
    round_spec: RoundSpec,
    commitments: Mapping[str, Commitment],
) -> tuple[str, ...]:
    """Deterministically rank committed workers for replay audit after commitments are fixed.

    The selection seed binds ``round_spec.spec_digest()`` and the sorted canonical
    Phase-1 commitment transcript so no contributor can predict audit selection
    before the commit window closes.
    """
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
        AUDIT_SELECT_DOMAIN + bytes.fromhex(round_spec.spec_digest()) + transcript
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
    ):
        if msg.startswith(prefix):
            return prefix if not prefix.endswith(":") else msg
    return f"malformed_delta:{msg}"


def _snapshot_untrusted_delta(
    delta_obj: CompressedDelta | bytes | bytearray | memoryview,
    *,
    max_wire_bytes: int,
    raw_override: bytes | bytearray | memoryview | None = None,
) -> tuple[bytes, str, int, str]:
    """Bound-check, copy into an immutable ``bytes`` snapshot, and verify wire header & metadata."""
    is_wrapped = isinstance(delta_obj, CompressedDelta)
    raw = raw_override if raw_override is not None else (
        delta_obj.wire_bytes if is_wrapped else delta_obj
    )
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise MalformedDeltaError("compressed_delta must be CompressedDelta or bytes-like")
    total_len = len(raw)
    if total_len < HEADER_SIZE:
        raise MalformedDeltaError(f"Truncated CompressedDelta header: {total_len} < {HEADER_SIZE}")
    limit = min(MAX_WIRE_BYTES, max_wire_bytes)
    if total_len > limit:
        raise MalformedDeltaError(f"wire_size_exceeded:{total_len}>{limit}")

    snapshot = bytes(raw)
    codec_id, _block_size, header_num_tensors, _payload_len = _parse_and_validate_header(
        snapshot, max_wire_bytes=limit
    )
    wire_codec = _CODEC_ID_TO_NAME[codec_id]
    wire_digest = blake3_hex(snapshot)

    if is_wrapped:
        if delta_obj.codec != wire_codec:
            raise MalformedDeltaError(
                f"codec_mismatch:wrapper={delta_obj.codec}!=wire={wire_codec}"
            )
        if delta_obj.num_tensors != header_num_tensors:
            raise MalformedDeltaError(
                f"num_tensors mismatch: wrapper={delta_obj.num_tensors}!=wire={header_num_tensors}"
            )
        if delta_obj.digest != wire_digest:
            raise MalformedDeltaError("wrapper digest does not match wire_bytes BLAKE3 digest")

    return snapshot, wire_codec, header_num_tensors, wire_digest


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
    phase: str = "commit"  # "commit" | "reveal"
    commitments: dict[str, Commitment] = field(default_factory=dict)
    reveals: dict[str, CompressedDelta] = field(default_factory=dict)
    rejected_workers: dict[str, str] = field(default_factory=dict)
    audit_order: tuple[str, ...] = ()
    retained_reveal_bytes: int = 0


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
    ) -> None:
        if isinstance(max_participants, bool) or not isinstance(max_participants, int) or max_participants < 1:
            raise ValidationError(f"max_participants must be >= 1, got {max_participants!r}")
        if max_round_bytes is not None and (
            isinstance(max_round_bytes, bool) or not isinstance(max_round_bytes, int) or max_round_bytes < 1
        ):
            raise ValidationError(f"max_round_bytes must be >= 1, got {max_round_bytes!r}")

        self.checkpoint_store = checkpoint_store
        self.model_config = model_config
        self.corpus = corpus
        self.device = device
        self._clock_ms: Callable[[], int] = clock_ms or (lambda: int(time.time() * 1000))
        self.max_participants = max_participants
        self.max_round_bytes = max_round_bytes

        self._ledger_path = self.checkpoint_store.root_dir / "applied_rounds.json"
        self._lock_path = self.checkpoint_store.root_dir / ".commit.lock"
        self._pending_path = self.checkpoint_store.root_dir / ".pending_commit.json"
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
            self._lock_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._lock_path, "a+b") as fh:
                if _fcntl is not None:
                    _fcntl.flock(fh.fileno(), _fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if _fcntl is not None:
                        _fcntl.flock(fh.fileno(), _fcntl.LOCK_UN)

    def _read_ledger_file_locked(self) -> dict[tuple[str, int], str]:
        if not self._ledger_path.is_file():
            return {}
        try:
            data = json.loads(self._ledger_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointIntegrityError(f"Corrupted applied_rounds.json ledger: {exc}") from exc
        ledger: dict[tuple[str, int], str] = {}
        for entry in data.get("applied", []):
            key = (str(entry["parent_checkpoint_digest"]), int(entry["round_id"]))
            ledger[key] = str(entry["child_checkpoint_digest"])
        return ledger

    def _write_ledger_locked(self, ledger: dict[tuple[str, int], str]) -> None:
        entries = [
            {
                "parent_checkpoint_digest": parent,
                "round_id": rid,
                "child_checkpoint_digest": child,
            }
            for (parent, rid), child in sorted(ledger.items())
        ]
        _atomic_write_json(self._ledger_path, {"version": 1, "applied": entries})

    def _recover_interrupted_commits_locked(self) -> None:
        """Reconcile any interrupted publication left behind by a crash between rename and ledger commit."""
        if not self._pending_path.is_file():
            return
        try:
            pending = json.loads(self._pending_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            self._pending_path.unlink(missing_ok=True)
            return

        parent = str(pending.get("parent_checkpoint_digest", ""))
        round_id = int(pending.get("round_id", 0))
        child_digest = str(pending.get("child_checkpoint_digest", ""))
        tmp_dir_str = pending.get("tmp_dir")
        ckpt_existed_before = bool(pending.get("ckpt_existed_before", False))
        edge_existed_before = bool(pending.get("edge_existed_before", False))

        ledger = self._read_ledger_file_locked()
        key = (parent, round_id)
        if key in ledger and ledger[key] == child_digest:
            # Ledger commit succeeded before crash; just clean up staging & intent file.
            if tmp_dir_str:
                shutil.rmtree(Path(tmp_dir_str), ignore_errors=True)
            self._pending_path.unlink(missing_ok=True)
            _fsync_dir(self.checkpoint_store.root_dir)
            return

        # Ledger commit did NOT complete: roll back any unrecorded edge/checkpoint created by this attempt.
        if not edge_existed_before and parent and round_id >= 1:
            try:
                self.checkpoint_store.edge_path(parent, round_id).unlink(missing_ok=True)
            except CheckpointIntegrityError:
                pass
        if not ckpt_existed_before and child_digest:
            try:
                target_dir = self.checkpoint_store.checkpoint_path(child_digest)
                if target_dir.exists():
                    shutil.rmtree(target_dir, ignore_errors=True)
            except CheckpointIntegrityError:
                pass
        if tmp_dir_str:
            shutil.rmtree(Path(tmp_dir_str), ignore_errors=True)
        self._pending_path.unlink(missing_ok=True)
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
        if self._active is None:
            return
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
        if not isinstance(round_spec, RoundSpec):
            raise ValidationError("round_spec must be a RoundSpec instance")
        if self._active is not None:
            raise ValidationError(
                f"Round {self._active.spec.round_id} is already active; "
                "finalize or abort it before opening another round"
            )
        self._check_deadline(round_spec, opening=True)

        if not round_spec.worker_roster:
            raise ValidationError(
                "RoundSpec must pin a non-empty worker_roster before opening a round"
            )

        # Clone through canonical bytes to guarantee an isolated deeply-frozen snapshot
        pinned_spec = RoundSpec.from_canonical_bytes(round_spec.to_canonical_bytes())
        outer_cfg = pinned_spec.outer_optimizer_config
        inner_cfg = pinned_spec.inner_optimizer_config

        min_quorum = int(outer_cfg.get("min_quorum", 3))
        spec_max_p = outer_cfg.get("max_participants")
        effective_max_participants = (
            min(self.max_participants, int(spec_max_p))
            if spec_max_p is not None
            else self.max_participants
        )
        if len(pinned_spec.worker_roster) > effective_max_participants:
            raise ValidationError(
                f"Pinned worker_roster size ({len(pinned_spec.worker_roster)}) exceeds "
                f"max_participants ({effective_max_participants})"
            )
        if len(pinned_spec.worker_roster) < min_quorum:
            raise ValidationError(
                f"Pinned worker_roster size ({len(pinned_spec.worker_roster)}) < min_quorum ({min_quorum})"
            )

        if int(inner_cfg["seq_len"]) > self.model_config.max_seq_len:
            raise ValidationError(
                f"inner_optimizer_config.seq_len ({inner_cfg['seq_len']}) exceeds "
                f"model_config.max_seq_len ({self.model_config.max_seq_len})"
            )

        key = (pinned_spec.parent_checkpoint_digest, pinned_spec.round_id)
        with self._store_lock():
            ledger = self._load_ledger_locked()
            if key in ledger:
                raise DuplicateRoundError(
                    f"Round ({pinned_spec.parent_checkpoint_digest[:12]}..., round_id={pinned_spec.round_id}) "
                    f"was already committed as {ledger[key][:12]}..."
                )

        parent_ckpt = self.checkpoint_store.load_checkpoint(pinned_spec.parent_checkpoint_digest)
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
        expected_shapes = {
            name: tuple(int(d) for d in tensor.shape)
            for name, tensor in sorted(parent_ckpt.weights.items())
        }
        expected_wire_bytes = compute_expected_wire_bytes(expected_shapes, expected_codec)
        expected_decoded_bytes = sum(tensor.numel() * 4 for tensor in parent_ckpt.weights.values())

        default_round_budget = min(
            MAX_WIRE_BYTES,
            max(expected_wire_bytes, expected_wire_bytes * effective_max_participants),
        )
        effective_max_round_bytes = default_round_budget
        if self.max_round_bytes is not None:
            effective_max_round_bytes = min(effective_max_round_bytes, self.max_round_bytes)
        if "max_round_bytes" in outer_cfg:
            effective_max_round_bytes = min(effective_max_round_bytes, int(outer_cfg["max_round_bytes"]))

        self._active = _ActiveRoundState(
            spec=pinned_spec,
            parent_ckpt=parent_ckpt,
            expected_codec=expected_codec,
            expected_shapes=expected_shapes,
            expected_wire_bytes=expected_wire_bytes,
            expected_decoded_bytes=expected_decoded_bytes,
            max_participants=effective_max_participants,
            max_round_bytes=effective_max_round_bytes,
            phase="commit",
        )

    def submit_commitment(self, round_id: int, commitment: Commitment) -> None:
        """Accept a worker's Phase-1 BLAKE3 hash commitment prior to commit-window close."""
        if self._active is None:
            raise ValidationError("No active round open")
        self._check_deadline(self._active.spec)
        if self._active.phase != "commit":
            raise ValidationError("Commit window is already closed")
        if round_id != self._active.spec.round_id or commitment.round_id != self._active.spec.round_id:
            raise ValidationError(
                f"Commitment round_id ({round_id}/{commitment.round_id}) "
                f"does not match active round {self._active.spec.round_id}"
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
        commitment.verify()
        self._active.commitments[commitment.worker_id] = commitment

    def close_commit_window(self, round_id: int) -> None:
        """Freeze Phase-1 commitments, derive post-commitment audit order, and open Phase-2 reveals."""
        if self._active is None or self._active.spec.round_id != round_id:
            raise ValidationError(f"Round {round_id} is not the active round")
        self._check_deadline(self._active.spec)
        if self._active.phase != "commit":
            raise ValidationError(f"Round {round_id} commit window is already closed")
        self._active.audit_order = select_audit_order(self._active.spec, self._active.commitments)
        self._active.phase = "reveal"

    def submit_reveal(
        self,
        round_id: int,
        worker_id: str,
        compressed_delta: CompressedDelta | bytes | bytearray | memoryview,
    ) -> None:
        """Bound-check, snapshot, preflight, and verify a worker's Phase-2 reveal against its commitment."""
        if self._active is None or self._active.spec.round_id != round_id:
            raise ValidationError(f"Round {round_id} is not the active round")
        self._check_deadline(self._active.spec)
        if self._active.phase != "reveal":
            raise ValidationError("Cannot reveal before commit window closes")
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
        raw = compressed_delta.wire_bytes if isinstance(compressed_delta, CompressedDelta) else compressed_delta
        if not isinstance(raw, (bytes, bytearray, memoryview)):
            active.rejected_workers[worker_id] = "malformed_delta:not_bytes"
            raise MalformedDeltaError("compressed_delta must be CompressedDelta or bytes-like")

        raw_len = len(raw)
        if active.retained_reveal_bytes + raw_len > active.max_round_bytes:
            active.rejected_workers[worker_id] = "round_byte_budget_exceeded"
            raise MalformedDeltaError(
                f"round_byte_budget_exceeded: retained={active.retained_reveal_bytes} + "
                f"incoming={raw_len} > max_round_bytes={active.max_round_bytes}"
            )

        # Single-frame pre-copy wire ceiling: no valid frame can exceed expected_wire_bytes
        # for the pinned model + codec (still allow smaller frames to reach commitment/preflight
        # for precise rejection tags, while strictly bounding memory before copying).
        max_single_copy = min(MAX_WIRE_BYTES, active.max_round_bytes, active.expected_wire_bytes)
        if raw_len > max_single_copy:
            active.rejected_workers[worker_id] = f"wire_size_exceeded:{raw_len}>{max_single_copy}"
            raise MalformedDeltaError(
                f"wire_size_exceeded:{raw_len}>{max_single_copy}"
            )

        try:
            snapshot, _wire_codec, _num_tensors, actual_delta_digest = _snapshot_untrusted_delta(
                compressed_delta,
                max_wire_bytes=max_single_copy,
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
        if actual_delta_digest != commitment.compressed_delta_digest or expected_commit != commitment.commit_digest:
            active.rejected_workers[worker_id] = "commitment_mismatch"
            raise CommitmentMismatchError(
                f"Opened delta digest mismatch for worker {worker_id!r} in round {round_id}"
            )

        # Full schema/shape/codec/size preflight BEFORE retaining or allocating any tensor
        try:
            preflight_delta(
                snapshot,
                expected_codec=active.expected_codec,
                expected_shapes=active.expected_shapes,
                max_wire_bytes=active.expected_wire_bytes,
                max_decoded_bytes=active.expected_decoded_bytes,
            )
        except MalformedDeltaError as exc:
            active.rejected_workers[worker_id] = _extract_rejection_tag(exc)
            raise

        immutable_delta = CompressedDelta.from_wire_bytes(
            snapshot, max_wire_bytes=active.expected_wire_bytes
        )
        active.reveals[worker_id] = immutable_delta
        active.retained_reveal_bytes += immutable_delta.byte_size

    def evaluate_validation_gate(
        self,
        *,
        parent_weights: dict[str, torch.Tensor],
        candidate_weights: dict[str, torch.Tensor],
        eval_bytes: bytes,
        round_spec: RoundSpec,
    ) -> tuple[float, float]:
        """Evaluate held-out validation loss gate on pinned ``eval_shard_digest``."""
        if blake3_hex(eval_bytes) != round_spec.eval_shard_digest:
            raise ValidationError(
                f"eval_bytes BLAKE3 digest does not match pinned eval_shard_digest "
                f"{round_spec.eval_shard_digest}"
            )
        inner_cfg = round_spec.inner_optimizer_config
        seq_len = int(inner_cfg["seq_len"])
        batch_size = int(inner_cfg["batch_size"])
        raw_reg = round_spec.outer_optimizer_config.get("max_val_regression", 0.05)
        if isinstance(raw_reg, bool) or not isinstance(raw_reg, (int, float)):
            raise ValidationError(f"max_val_regression must be a finite number, got {raw_reg!r}")
        max_val_regression = float(raw_reg)
        if not math.isfinite(max_val_regression) or max_val_regression < 0.0:
            raise ValidationError(
                f"max_val_regression must be finite and >= 0.0, got {max_val_regression!r}"
            )

        parent_model = TinyCausalLM(self.model_config).to(self.device)
        load_parameter_state(parent_model, parent_weights, device=self.device)
        parent_val = evaluate_loss(
            parent_model, eval_bytes, seq_len=seq_len, batch_size=batch_size, device=self.device
        )

        child_model = TinyCausalLM(self.model_config).to(self.device)
        load_parameter_state(child_model, candidate_weights, device=self.device)
        child_val = evaluate_loss(
            child_model, eval_bytes, seq_len=seq_len, batch_size=batch_size, device=self.device
        )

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
    def _filter_and_clip_vectors(
        candidates: list[tuple[str, torch.Tensor]],
        *,
        norm_low_mult: float,
        norm_high_mult: float,
        norm_clip_mult: float,
        min_cosine: float,
    ) -> tuple[list[str], list[torch.Tensor], dict[str, str], float]:
        """Run adaptive L2 norm & coordinate-median cosine pre-filter plus L2 clipping."""
        if not candidates:
            return [], [], {}, 0.0
        stacked = torch.stack([vec for _, vec in candidates], dim=0)  # [N, D]
        norms = torch.linalg.vector_norm(stacked, dim=1)  # [N]
        median_norm = float(torch.median(norms).item())
        if not math.isfinite(median_norm) or median_norm <= MIN_UPDATE_NORM:
            rejected = {wid: "degenerate_zero_median" for wid, _ in candidates}
            return [], [], rejected, 0.0

        coord_med = torch.median(stacked, dim=0).values  # [D]
        coord_med_norm = float(torch.linalg.vector_norm(coord_med).item())
        n_valid = len(candidates)

        surviving_ids: list[str] = []
        surviving_vecs: list[torch.Tensor] = []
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

            clipped = vec
            if norm_i > norm_clip_mult * median_norm:
                clipped = vec * ((norm_clip_mult * median_norm) / norm_i)

            surviving_ids.append(wid)
            surviving_vecs.append(clipped)

        return surviving_ids, surviving_vecs, rejected, median_norm

    def _commit_round_locked(
        self,
        *,
        spec: RoundSpec,
        candidate_weights: dict[str, torch.Tensor],
        new_outer_state: dict[str, torch.Tensor],
        child_val_loss: float,
    ) -> str:
        """Atomically persist checkpoint, verified lineage edge, and conditional ledger entry."""
        key = (spec.parent_checkpoint_digest, spec.round_id)
        lineage_hash = spec.lineage_hash()
        spec_digest = spec.spec_digest()

        with self._store_lock():
            ledger = self._load_ledger_locked()
            if key in ledger:
                raise DuplicateRoundError(
                    f"Round ({spec.parent_checkpoint_digest[:12]}..., round_id={spec.round_id}) "
                    f"was already committed as {ledger[key][:12]}..."
                )

            edge_path = self.checkpoint_store.edge_path(spec.parent_checkpoint_digest, spec.round_id)
            if edge_path.exists():
                raise DuplicateRoundError(
                    f"Lineage edge already exists for ({spec.parent_checkpoint_digest[:12]}..., "
                    f"round_id={spec.round_id})"
                )

            manifest, tmp_dir = self.checkpoint_store.stage_checkpoint(
                weights=candidate_weights,
                outer_state=new_outer_state,
                model_config=self.model_config,
                round_id=spec.round_id,
                parent_checkpoint_digest=spec.parent_checkpoint_digest,
                lineage_hash=lineage_hash,
                val_loss=child_val_loss,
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
                "tmp_dir": str(tmp_dir),
                "ckpt_existed_before": ckpt_existed_before,
                "edge_existed_before": edge_existed_before,
            }
            _atomic_write_json(self._pending_path, pending_record)

            try:
                self.checkpoint_store.publish_staged_checkpoint(manifest, tmp_dir)
                edge = LineageEdge(
                    format_version=1,
                    parent_checkpoint_digest=spec.parent_checkpoint_digest,
                    round_id=spec.round_id,
                    child_checkpoint_digest=child_digest,
                    lineage_hash=lineage_hash,
                    spec_digest=spec_digest,
                    val_loss=float(child_val_loss),
                )
                self.checkpoint_store.save_lineage_edge(edge)

                # Reload and validate persisted parent, child, and lineage edge BEFORE updating ledger
                self.checkpoint_store.verify_persisted_edge(
                    spec.parent_checkpoint_digest,
                    spec.round_id,
                    child_digest,
                    spec,
                )

                ledger[key] = child_digest
                self._write_ledger_locked(ledger)
                self._pending_path.unlink(missing_ok=True)
                _fsync_dir(self.checkpoint_store.root_dir)
                return child_digest
            except Exception:
                # Roll back if the ledger was not durably updated
                current_ledger = self._read_ledger_file_locked()
                if key not in current_ledger or current_ledger[key] != child_digest:
                    if not edge_existed_before:
                        edge_path.unlink(missing_ok=True)
                    if not ckpt_existed_before and target_dir.exists():
                        shutil.rmtree(target_dir, ignore_errors=True)
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    self._pending_path.unlink(missing_ok=True)
                    _fsync_dir(self.checkpoint_store.root_dir)
                raise

    def finalize_round(
        self,
        eval_bytes: bytes,
        *,
        corpus: PublicCorpus | None = None,
    ) -> RoundResult:
        """All-gather, filter, replay-audit, aggregate, validate, and atomically commit the round."""
        if self._active is None:
            raise ValidationError("No active round to finalize")
        active = self._active
        spec = active.spec

        try:
            self._check_deadline(spec)
        except RoundExpiredError:
            self._active = None
            raise

        if active.phase != "reveal":
            raise ValidationError("Must close commit window before finalizing round")

        key = (spec.parent_checkpoint_digest, spec.round_id)
        with self._store_lock():
            ledger = self._load_ledger_locked()
            if key in ledger:
                self._active = None
                raise DuplicateRoundError(
                    f"Round ({spec.parent_checkpoint_digest[:12]}..., round_id={spec.round_id}) already applied"
                )

        if blake3_hex(eval_bytes) != spec.eval_shard_digest:
            raise ValidationError("eval_bytes digest does not match RoundSpec.eval_shard_digest")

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

        rejected = dict(active.rejected_workers)
        valid_vectors: list[tuple[str, torch.Tensor]] = []
        total_compressed_bytes = 0

        # Record committed-but-unrevealed workers
        for wid in sorted(active.commitments.keys()):
            if wid not in active.reveals and wid not in rejected:
                rejected[wid] = "unrevealed"

        # 1. All-gather decompression from verified immutable reveal snapshots + finite/degenerate checks
        for wid in sorted(active.reveals.keys()):
            if wid in rejected:
                continue
            comp = active.reveals[wid]
            total_compressed_bytes += comp.byte_size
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

            non_finite = False
            for name in sorted_names:
                t = tensors[name]
                if not bool(torch.isfinite(t).all().item()):
                    non_finite = True
                    break
            if non_finite:
                rejected[wid] = "non_finite_values"
                continue

            flat = _flatten_state(tensors, sorted_names)
            norm_i = float(torch.linalg.vector_norm(flat).item())
            if not math.isfinite(norm_i) or norm_i <= MIN_UPDATE_NORM:
                rejected[wid] = "degenerate_zero_update"
                continue

            valid_vectors.append((wid, flat))

        if len(valid_vectors) < min_quorum:
            self._active = None
            raise InsufficientQuorumError(
                f"Only {len(valid_vectors)} valid updates after sanity checks "
                f"(need min_quorum={min_quorum}); rejected={rejected}"
            )

        # 2. Adaptive L2 norm & coordinate-median cosine pre-filter (all-gather matrix)
        surviving_ids, surviving_vecs, filter_rejected, median_norm = self._filter_and_clip_vectors(
            valid_vectors,
            norm_low_mult=norm_low_mult,
            norm_high_mult=norm_high_mult,
            norm_clip_mult=norm_clip_mult,
            min_cosine=min_cosine,
        )
        m = len(surviving_vecs)
        trim_k = math.floor(trim_beta * m)
        if m < min_quorum or m <= 2 * trim_k:
            rejected.update(filter_rejected)
            self._active = None
            raise InsufficientQuorumError(
                f"Insufficient surviving workers after Byzantine filter: m={m}, "
                f"min_quorum={min_quorum}, trim_k={trim_k}; rejected={rejected}"
            )

        # 3. Pre-commit deterministic replay audit gate on post-commitment selected contributors
        audited_workers: list[str] = []
        audit_failed_ids: set[str] = set()
        if audit_sample_count > 0:
            audit_corpus = self._resolve_audit_corpus(spec, corpus)
            surviving_set = set(surviving_ids)
            selected_for_audit = [
                wid for wid in active.audit_order if wid in surviving_set
            ][: min(audit_sample_count, len(surviving_ids))]

            for wid in selected_for_audit:
                audited_workers.append(wid)
                assignment = audit_corpus.derive_worker_assignment(spec, wid)
                audit_res = audit_worker_update(
                    spec,
                    parent_weights,
                    assignment.slice_bytes,
                    assignment.worker_seed,
                    active.reveals[wid],
                    tol=audit_tol,
                    worker_id=wid,
                    model_config=self.model_config,
                    min_cosine=audit_min_cosine,
                    device=self.device,
                )
                if not audit_res.passed:
                    rejected[wid] = f"replay_audit_failed:{audit_res.reason}"
                    audit_failed_ids.add(wid)

            if audit_failed_ids:
                # Evict audited failures and recompute Byzantine filtering & quorum cleanly
                remaining_valid = [
                    (wid, vec) for wid, vec in valid_vectors if wid not in audit_failed_ids
                ]
                if len(remaining_valid) < min_quorum:
                    self._active = None
                    raise InsufficientQuorumError(
                        f"Insufficient valid workers after replay audit evictions "
                        f"({len(remaining_valid)} < min_quorum={min_quorum}); rejected={rejected}"
                    )
                surviving_ids, surviving_vecs, filter_rejected, median_norm = (
                    self._filter_and_clip_vectors(
                        remaining_valid,
                        norm_low_mult=norm_low_mult,
                        norm_high_mult=norm_high_mult,
                        norm_clip_mult=norm_clip_mult,
                        min_cosine=min_cosine,
                    )
                )
                m = len(surviving_vecs)
                trim_k = math.floor(trim_beta * m)
                if m < min_quorum or m <= 2 * trim_k:
                    rejected.update(filter_rejected)
                    self._active = None
                    raise InsufficientQuorumError(
                        f"Insufficient surviving workers after replay audit & Byzantine filter: "
                        f"m={m}, min_quorum={min_quorum}, trim_k={trim_k}; rejected={rejected}"
                    )

        rejected.update(filter_rejected)
        assert set(surviving_ids).isdisjoint(set(rejected.keys()))

        # 4. Coordinate-wise trimmed mean over all-gathered surviving vectors
        surv_matrix = torch.stack(surviving_vecs, dim=0)  # [m, D]
        sorted_vals = torch.sort(surv_matrix, dim=0).values
        if trim_k > 0:
            trimmed = sorted_vals[trim_k : m - trim_k]
        else:
            trimmed = sorted_vals
        agg_vec = trimmed.mean(dim=0)
        aggregated_norm = float(torch.linalg.vector_norm(agg_vec).item())
        if not math.isfinite(aggregated_norm) or aggregated_norm <= MIN_UPDATE_NORM:
            self._active = None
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
            if v_prev is None:
                v_new = g.clone()
            else:
                v_new = nesterov_mu * v_prev.to(torch.float32) + g
            nesterov_step = g + nesterov_mu * v_new
            candidate_weights[name] = (
                parent_weights[name].to(torch.float32) - outer_lr * nesterov_step
            ).contiguous()
            new_outer_state[name] = v_new.contiguous()

        # 6. Held-out validation loss gate on pinned eval_shard_digest
        try:
            parent_val_loss, child_val_loss = self.evaluate_validation_gate(
                parent_weights=parent_weights,
                candidate_weights=candidate_weights,
                eval_bytes=eval_bytes,
                round_spec=spec,
            )
        except ValidationGateError:
            self._active = None
            raise

        # 7. Locked atomic checkpoint + persisted edge verification + conditional ledger commit
        try:
            child_digest = self._commit_round_locked(
                spec=spec,
                candidate_weights=candidate_weights,
                new_outer_state=new_outer_state,
                child_val_loss=child_val_loss,
            )
        finally:
            self._active = None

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
            median_norm=median_norm,
            aggregated_norm=aggregated_norm,
            compressed_bytes_received=total_compressed_bytes,
        )


def audit_worker_update(
    round_spec: RoundSpec,
    parent_state: dict[str, torch.Tensor],
    worker_slice: bytes,
    worker_seed: int,
    opened_delta: CompressedDelta | bytes | bytearray | memoryview,
    tol: float = 1e-2,
    *,
    worker_id: str = "audited-worker",
    model_config: ModelConfig | None = None,
    min_cosine: float = 0.99,
    device: str | torch.device = "cpu",
) -> AuditResult:
    """Deterministically replay a worker's H inner steps and compare against ``opened_delta`` (R05).

    Replays local AdamW from ``(parent_state, worker_slice, worker_seed)``, applies the
    exact same pinned compression codec, and verifies bounded numerical tolerance
    (``max_abs_diff <= tol``, ``l2_rel_diff <= tol``, ``cosine_sim >= min_cosine``).
    """
    cfg = model_config or _infer_model_config(parent_state)
    codec = str(round_spec.outer_optimizer_config["compression"])
    sorted_names = sorted(parent_state.keys())
    expected_shapes = {
        name: tuple(int(d) for d in parent_state[name].shape) for name in sorted_names
    }
    expected_wire_bytes = compute_expected_wire_bytes(expected_shapes, codec)
    expected_decoded_bytes = sum(parent_state[name].numel() * 4 for name in sorted_names)

    try:
        snapshot, _wire_codec, _num_tensors, _digest = _snapshot_untrusted_delta(
            opened_delta,
            max_wire_bytes=expected_wire_bytes,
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
        parent_weights=parent_state,
        model_config=cfg,
        shard_bytes=worker_slice,
        worker_seed=worker_seed,
        device=device,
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
    l2_rel_diff = float(torch.linalg.vector_norm(opened_vec - expected_vec).item()) / max(
        expected_norm, 1e-12
    )
    cos_sim = _cosine_similarity_1d(opened_vec, expected_vec)

    passed = (
        math.isfinite(max_abs_diff)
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

"""Byzantine-resilient all-gather DiLoCo aggregator, validation gate, and replay auditor.

Enforces INV-6 and S9 defenses:
  - Idempotent (parent_checkpoint_digest, round_id) ledger
  - Two-phase commit-reveal BLAKE3 verification
  - Bounded zero-pickle decompression + schema/shape/finite sanity checks
  - Adaptive L2 norm & coordinate-median cosine pre-filter + L2 clipping
  - Coordinate-wise trimmed mean over all-gathered updates (never linear ring all-reduce)
  - Outer Nesterov momentum SGD step
  - Held-out validation loss gate on pinned eval_shard_digest
  - Deterministic replay audit for contributor pseudo-gradients
"""

from __future__ import annotations

import json
import math
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from pu_diloco.checkpoint import CheckpointRecord, CheckpointStore
from pu_diloco.compression import CompressedDelta, compress_delta, decompress_delta
from pu_diloco.hash_utils import blake3_hex, canonical_json_bytes, compute_commit_digest
from pu_diloco.model import (
    ModelConfig,
    TinyCausalLM,
    evaluate_loss,
    load_parameter_state,
)
from pu_diloco.spec import (
    AuditResult,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    InsufficientQuorumError,
    MalformedDeltaError,
    RoundResult,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
)
from pu_diloco.worker import run_local_inner_steps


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
    if na == 0.0 or nb == 0.0:
        return 1.0 if (na == 0.0 and nb == 0.0) else 0.0
    return float(torch.dot(a, b).item() / (na * nb))


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp_path = path.parent / f".{path.name}.tmp-{os.getpid()}-{secrets.token_hex(4)}"
    raw = canonical_json_bytes(data)
    with open(tmp_path, "wb") as fh:
        fh.write(raw)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp_path, path)


@dataclass
class _ActiveRoundState:
    spec: RoundSpec
    parent_ckpt: CheckpointRecord
    phase: str = "commit"  # "commit" | "reveal"
    commitments: dict[str, Commitment] = field(default_factory=dict)
    reveals: dict[str, CompressedDelta] = field(default_factory=dict)
    rejected_workers: dict[str, str] = field(default_factory=dict)


class ByzantineResilientAggregator:
    """All-gather DiLoCo outer-step aggregator enforcing INV-6 & S9 invariants."""

    def __init__(
        self,
        checkpoint_store: CheckpointStore,
        model_config: ModelConfig,
        *,
        device: str | torch.device = "cpu",
    ) -> None:
        self.checkpoint_store = checkpoint_store
        self.model_config = model_config
        self.device = device
        self._ledger_path = self.checkpoint_store.root_dir / "applied_rounds.json"
        self._applied_rounds: dict[tuple[str, int], str] = self._load_ledger()
        self._active: _ActiveRoundState | None = None

    def _load_ledger(self) -> dict[tuple[str, int], str]:
        if not self._ledger_path.is_file():
            return {}
        data = json.loads(self._ledger_path.read_text(encoding="utf-8"))
        ledger: dict[tuple[str, int], str] = {}
        for entry in data.get("applied", []):
            ledger[(str(entry["parent_checkpoint_digest"]), int(entry["round_id"]))] = str(
                entry["child_checkpoint_digest"]
            )
        return ledger

    def _save_ledger(self) -> None:
        entries = [
            {
                "parent_checkpoint_digest": parent,
                "round_id": rid,
                "child_checkpoint_digest": child,
            }
            for (parent, rid), child in sorted(self._applied_rounds.items())
        ]
        _atomic_write_json(self._ledger_path, {"version": 1, "applied": entries})

    @property
    def applied_rounds(self) -> dict[tuple[str, int], str]:
        return dict(self._applied_rounds)

    def open_round(self, round_spec: RoundSpec) -> None:
        """Start Phase 1 (commit window) for ``round_spec`` after idempotency checks."""
        key = (round_spec.parent_checkpoint_digest, round_spec.round_id)
        if key in self._applied_rounds:
            raise DuplicateRoundError(
                f"Round ({round_spec.parent_checkpoint_digest[:12]}..., round_id={round_spec.round_id}) "
                f"was already committed as {self._applied_rounds[key][:12]}..."
            )
        parent_ckpt = self.checkpoint_store.load_checkpoint(round_spec.parent_checkpoint_digest)
        self._active = _ActiveRoundState(spec=round_spec, parent_ckpt=parent_ckpt, phase="commit")

    def submit_commitment(self, round_id: int, commitment: Commitment) -> None:
        """Accept a worker's Phase-1 BLAKE3 hash commitment prior to commit-window close."""
        if self._active is None:
            raise ValidationError("No active round open")
        if self._active.phase != "commit":
            raise ValidationError("Commit window is already closed")
        if round_id != self._active.spec.round_id or commitment.round_id != self._active.spec.round_id:
            raise ValidationError(
                f"Commitment round_id ({round_id}/{commitment.round_id}) "
                f"does not match active round {self._active.spec.round_id}"
            )
        if commitment.worker_id in self._active.commitments:
            raise DuplicateSubmissionError(
                f"Worker {commitment.worker_id!r} already committed in round {round_id}"
            )
        commitment.verify()
        self._active.commitments[commitment.worker_id] = commitment

    def close_commit_window(self, round_id: int) -> None:
        """Freeze Phase-1 commitments and open Phase-2 reveal window."""
        if self._active is None or self._active.spec.round_id != round_id:
            raise ValidationError(f"Round {round_id} is not the active round")
        if self._active.phase != "commit":
            raise ValidationError(f"Round {round_id} commit window is already closed")
        self._active.phase = "reveal"

    def submit_reveal(
        self,
        round_id: int,
        worker_id: str,
        compressed_delta: CompressedDelta,
    ) -> None:
        """Verify and accept a worker's Phase-2 opened CompressedDelta against its commitment."""
        if self._active is None or self._active.spec.round_id != round_id:
            raise ValidationError(f"Round {round_id} is not the active round")
        if self._active.phase != "reveal":
            raise ValidationError("Cannot reveal before commit window closes")
        if worker_id not in self._active.commitments:
            raise UncommittedWorkerError(
                f"Worker {worker_id!r} did not submit a commitment for round {round_id}"
            )
        if worker_id in self._active.reveals:
            raise DuplicateSubmissionError(
                f"Worker {worker_id!r} already opened a reveal for round {round_id}"
            )

        commitment = self._active.commitments[worker_id]
        actual_delta_digest = blake3_hex(compressed_delta.wire_bytes)
        expected_commit = compute_commit_digest(
            round_id=round_id,
            worker_id=worker_id,
            compressed_delta_digest=actual_delta_digest,
            local_loss=commitment.local_loss,
        )
        if actual_delta_digest != commitment.compressed_delta_digest or expected_commit != commitment.commit_digest:
            self._active.rejected_workers[worker_id] = "commitment_mismatch"
            raise CommitmentMismatchError(
                f"Opened delta digest mismatch for worker {worker_id!r} in round {round_id}"
            )

        self._active.reveals[worker_id] = compressed_delta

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
        max_val_regression = float(round_spec.outer_optimizer_config.get("max_val_regression", 0.05))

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

        if not math.isfinite(child_val) or child_val > parent_val + max_val_regression:
            raise ValidationGateError(
                f"Validation gate rejected round {round_spec.round_id}: "
                f"child_val_loss={child_val:.6f} > parent_val_loss={parent_val:.6f} "
                f"+ max_val_regression={max_val_regression:.6f}",
                parent_val_loss=parent_val,
                child_val_loss=child_val,
                max_val_regression=max_val_regression,
            )
        return parent_val, child_val

    def finalize_round(self, eval_bytes: bytes) -> RoundResult:
        """All-gather, filter, aggregate, validate, and atomically commit the round."""
        if self._active is None:
            raise ValidationError("No active round to finalize")
        if self._active.phase != "reveal":
            raise ValidationError("Must close commit window before finalizing round")

        active = self._active
        spec = active.spec
        key = (spec.parent_checkpoint_digest, spec.round_id)
        if key in self._applied_rounds:
            self._active = None
            raise DuplicateRoundError(
                f"Round ({spec.parent_checkpoint_digest[:12]}..., round_id={spec.round_id}) already applied"
            )

        if blake3_hex(eval_bytes) != spec.eval_shard_digest:
            raise ValidationError("eval_bytes digest does not match RoundSpec.eval_shard_digest")

        parent_weights = active.parent_ckpt.weights
        parent_outer = active.parent_ckpt.outer_state
        sorted_names = sorted(parent_weights.keys())
        expected_keys = set(sorted_names)

        outer_cfg = spec.outer_optimizer_config
        expected_codec = str(outer_cfg["compression"])
        trim_beta = float(outer_cfg["trim_beta"])
        norm_low_mult = float(outer_cfg["norm_low_mult"])
        norm_high_mult = float(outer_cfg["norm_high_mult"])
        norm_clip_mult = float(outer_cfg["norm_clip_mult"])
        min_cosine = float(outer_cfg["min_cosine"])
        min_quorum = int(outer_cfg.get("min_quorum", 3))
        outer_lr = float(outer_cfg["outer_lr"])
        nesterov_mu = float(outer_cfg["nesterov_momentum"])

        rejected = dict(active.rejected_workers)
        valid_vectors: list[tuple[str, torch.Tensor]] = []
        total_compressed_bytes = 0

        # Record committed-but-unrevealed workers
        for wid in sorted(active.commitments.keys()):
            if wid not in active.reveals and wid not in rejected:
                rejected[wid] = "unrevealed"

        # 1. All-gather decompression + schema/shape/finite sanity checks
        for wid in sorted(active.reveals.keys()):
            comp = active.reveals[wid]
            total_compressed_bytes += comp.byte_size
            if comp.codec != expected_codec:
                rejected[wid] = f"codec_mismatch:{comp.codec}!={expected_codec}"
                continue
            try:
                tensors = decompress_delta(comp)
            except MalformedDeltaError as exc:
                rejected[wid] = f"malformed_delta:{exc}"
                continue

            if set(tensors.keys()) != expected_keys:
                rejected[wid] = "parameter_key_mismatch"
                continue

            bad_shape = False
            non_finite = False
            for name in sorted_names:
                t = tensors[name]
                if tuple(t.shape) != tuple(parent_weights[name].shape):
                    bad_shape = True
                    break
                if not bool(torch.isfinite(t).all().item()):
                    non_finite = True
                    break

            if bad_shape:
                rejected[wid] = "shape_mismatch"
                continue
            if non_finite:
                rejected[wid] = "non_finite_values"
                continue

            valid_vectors.append((wid, _flatten_state(tensors, sorted_names)))

        if len(valid_vectors) < min_quorum:
            self._active = None
            raise InsufficientQuorumError(
                f"Only {len(valid_vectors)} valid updates after sanity checks "
                f"(need min_quorum={min_quorum}); rejected={rejected}"
            )

        # 2. Adaptive L2 norm & coordinate-median cosine pre-filter (all-gather matrix)
        stacked = torch.stack([vec for _, vec in valid_vectors], dim=0)  # [N_valid, D]
        norms = torch.linalg.vector_norm(stacked, dim=1)  # [N_valid]
        median_norm = float(torch.median(norms).item())
        coord_med = torch.median(stacked, dim=0).values  # [D]

        surviving_ids: list[str] = []
        surviving_vecs: list[torch.Tensor] = []
        n_valid = len(valid_vectors)

        for idx, (wid, vec) in enumerate(valid_vectors):
            norm_i = float(norms[idx].item())
            if median_norm > 0.0:
                if norm_i < norm_low_mult * median_norm:
                    rejected[wid] = f"norm_below_threshold:{norm_i:.6f}<{norm_low_mult * median_norm:.6f}"
                    continue
                if norm_i > norm_high_mult * median_norm:
                    rejected[wid] = f"norm_above_threshold:{norm_i:.6f}>{norm_high_mult * median_norm:.6f}"
                    continue

            if n_valid >= 3:
                cos_i = _cosine_similarity_1d(vec, coord_med)
                if cos_i < min_cosine:
                    rejected[wid] = f"cosine_below_threshold:{cos_i:.4f}<{min_cosine:.4f}"
                    continue

            # L2 clip surviving update to norm_clip_mult * median_norm
            clipped = vec
            if median_norm > 0.0 and norm_i > norm_clip_mult * median_norm:
                clipped = vec * ((norm_clip_mult * median_norm) / norm_i)

            surviving_ids.append(wid)
            surviving_vecs.append(clipped)

        m = len(surviving_vecs)
        trim_k = math.floor(trim_beta * m)
        if m < min_quorum or m <= 2 * trim_k:
            self._active = None
            raise InsufficientQuorumError(
                f"Insufficient surviving workers after Byzantine filter: m={m}, "
                f"min_quorum={min_quorum}, trim_k={trim_k}; rejected={rejected}"
            )

        # 3. Coordinate-wise trimmed mean over all-gathered surviving vectors
        surv_matrix = torch.stack(surviving_vecs, dim=0)  # [m, D]
        sorted_vals = torch.sort(surv_matrix, dim=0).values
        if trim_k > 0:
            trimmed = sorted_vals[trim_k : m - trim_k]
        else:
            trimmed = sorted_vals
        agg_vec = trimmed.mean(dim=0)
        aggregated_norm = float(torch.linalg.vector_norm(agg_vec).item())
        agg_delta = _unflatten_state(agg_vec, parent_weights, sorted_names)

        # 4. Outer SGD step with Nesterov momentum (matches DiLoCo outer optimizer)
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
            candidate_weights[name] = (parent_weights[name].to(torch.float32) - outer_lr * nesterov_step).contiguous()
            new_outer_state[name] = v_new.contiguous()

        # 5. Held-out validation loss gate on pinned eval_shard_digest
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

        # 6. Atomic immutable child checkpoint persistence + idempotency ledger commit
        lineage_hash = spec.lineage_hash()
        child_manifest = self.checkpoint_store.save_checkpoint(
            weights=candidate_weights,
            outer_state=new_outer_state,
            model_config=self.model_config,
            round_id=spec.round_id,
            parent_checkpoint_digest=spec.parent_checkpoint_digest,
            lineage_hash=lineage_hash,
            val_loss=child_val_loss,
        )

        self._applied_rounds[key] = child_manifest.child_checkpoint_digest
        self._save_ledger()
        self._active = None

        return RoundResult(
            round_id=spec.round_id,
            parent_checkpoint_digest=spec.parent_checkpoint_digest,
            child_checkpoint_digest=child_manifest.child_checkpoint_digest,
            lineage_hash=lineage_hash,
            parent_val_loss=parent_val_loss,
            child_val_loss=child_val_loss,
            accepted_workers=tuple(surviving_ids),
            rejected_workers=rejected,
            median_norm=median_norm,
            aggregated_norm=aggregated_norm,
            compressed_bytes_received=total_compressed_bytes,
        )


def audit_worker_update(
    round_spec: RoundSpec,
    parent_state: dict[str, torch.Tensor],
    worker_slice: bytes,
    worker_seed: int,
    opened_delta: CompressedDelta,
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
    if opened_delta.codec != codec:
        return AuditResult(
            worker_id=worker_id,
            round_id=round_spec.round_id,
            passed=False,
            max_abs_diff=float("inf"),
            l2_rel_diff=float("inf"),
            cosine_sim=0.0,
            reason=f"codec_mismatch:{opened_delta.codec}!={codec}",
        )

    try:
        opened_tensors = decompress_delta(opened_delta)
    except MalformedDeltaError as exc:
        return AuditResult(
            worker_id=worker_id,
            round_id=round_spec.round_id,
            passed=False,
            max_abs_diff=float("inf"),
            l2_rel_diff=float("inf"),
            cosine_sim=0.0,
            reason=f"malformed_delta:{exc}",
        )

    sorted_names = sorted(parent_state.keys())
    if set(opened_tensors.keys()) != set(sorted_names):
        return AuditResult(
            worker_id=worker_id,
            round_id=round_spec.round_id,
            passed=False,
            max_abs_diff=float("inf"),
            l2_rel_diff=float("inf"),
            cosine_sim=0.0,
            reason="parameter_key_mismatch",
        )
    for name in sorted_names:
        t = opened_tensors[name]
        if tuple(t.shape) != tuple(parent_state[name].shape):
            return AuditResult(
                worker_id=worker_id,
                round_id=round_spec.round_id,
                passed=False,
                max_abs_diff=float("inf"),
                l2_rel_diff=float("inf"),
                cosine_sim=0.0,
                reason=f"shape_mismatch:{name}",
            )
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
    expected_tensors = decompress_delta(expected_compressed)

    opened_vec = _flatten_state(opened_tensors, sorted_names)
    expected_vec = _flatten_state(expected_tensors, sorted_names)

    diff = (opened_vec - expected_vec).abs()
    max_abs_diff = float(diff.max().item())
    expected_norm = float(torch.linalg.vector_norm(expected_vec).item())
    l2_rel_diff = float(torch.linalg.vector_norm(opened_vec - expected_vec).item()) / max(
        expected_norm, 1e-12
    )
    cos_sim = _cosine_similarity_1d(opened_vec, expected_vec)

    passed = (max_abs_diff <= tol) and (l2_rel_diff <= tol) and (cos_sim >= min_cosine)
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

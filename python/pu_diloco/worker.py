"""DiLoCo worker inner AdamW training loop, pseudo-gradient compression, and commit-reveal."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from pu_diloco.checkpoint import CheckpointStore
from pu_diloco.compression import CompressedDelta, compress_delta
from pu_diloco.corpus import PublicCorpus
from pu_diloco.model import ModelConfig, TinyCausalLM, load_parameter_state
from pu_diloco.spec import (
    DEFAULT_EXECUTION_LIMITS,
    Commitment,
    ExecutionLimits,
    ResourceLimitError,
    RoundSpec,
    ValidationError,
    validate_batch_limits,
    validate_execution_limits,
    validate_round_spec_limits,
)


def sample_deterministic_batch(
    shard_tensor: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
    execution_limits: ExecutionLimits | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a deterministic (input_ids, targets) mini-batch from a 1D byte tensor."""
    validate_batch_limits(
        batch_size=batch_size,
        seq_len=seq_len,
        limits=execution_limits,
    )
    max_start = shard_tensor.numel() - seq_len - 1
    if max_start < 0:
        raise ValidationError(
            f"Worker shard length ({shard_tensor.numel()}) must be >= seq_len + 1 ({seq_len + 1})"
        )
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len, dtype=torch.long)
    idx_x = starts.unsqueeze(1) + offsets.unsqueeze(0)
    idx_y = idx_x + 1
    return shard_tensor[idx_x].to(torch.long), shard_tensor[idx_y].to(torch.long)


def run_local_inner_steps(
    *,
    round_spec: RoundSpec,
    parent_weights: dict[str, torch.Tensor],
    model_config: ModelConfig,
    shard_bytes: bytes,
    worker_seed: int,
    device: str | torch.device = "cpu",
    execution_limits: ExecutionLimits | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    """Execute ``H`` deterministic local AdamW steps from ``theta_parent`` -> ``theta_local``.

    Returns:
        ``(delta, mean_local_loss)`` where ``delta[k] = theta_parent[k] - theta_local[k]``.
    """
    limits = execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
    validate_execution_limits(
        round_spec,
        d_model=model_config.d_model,
        d_ff=model_config.d_ff,
        n_heads=model_config.n_heads,
        vocab_size=model_config.vocab_size,
        max_model_seq_len=model_config.max_seq_len,
        n_layers=model_config.n_layers,
        limits=limits,
        shard_len_bytes=len(shard_bytes),
    )
    # Validate parent_weights schema strictly BEFORE constructing TinyCausalLM (INV-7 / S2)
    model_config.validate_parameter_state(
        parent_weights,
        label="parent_weights",
        allow_empty=False,
        require_finite=True,
        error_cls=ValidationError,
        limits=limits,
    )

    inner_cfg = round_spec.inner_optimizer_config
    lr = float(inner_cfg["lr"])
    weight_decay = float(inner_cfg["weight_decay"])
    clip_norm = float(inner_cfg["clip_norm"])
    batch_size = int(inner_cfg["batch_size"])
    seq_len = int(inner_cfg["seq_len"])
    steps_h = round_spec.inner_steps_H

    if len(shard_bytes) < seq_len + 1:
        raise ValidationError(
            f"Worker slice too short ({len(shard_bytes)} bytes) for seq_len={seq_len}"
        )

    t_start = time.monotonic()
    model = TinyCausalLM(model_config).to(device)
    load_parameter_state(model, parent_weights, device=device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    shard_buf = bytearray(shard_bytes)
    shard_tensor = torch.frombuffer(shard_buf, dtype=torch.uint8)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(worker_seed))

    total_loss = 0.0
    for step_idx in range(steps_h):
        elapsed = time.monotonic() - t_start
        if elapsed > limits.max_wall_time_s:
            raise ResourceLimitError(
                f"Local training exceeded max_wall_time_s ({elapsed:.3f}s > "
                f"{limits.max_wall_time_s:.3f}s) at step {step_idx}/{steps_h}"
            )
        bx, by = sample_deterministic_batch(
            shard_tensor,
            batch_size=batch_size,
            seq_len=seq_len,
            generator=generator,
            execution_limits=limits,
        )
        bx = bx.to(device)
        by = by.to(device)

        optimizer.zero_grad(set_to_none=True)
        _, loss = model(bx, by)
        assert loss is not None
        loss.backward()
        if clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
        optimizer.step()
        total_loss += float(loss.item())

    local_weights = model.parameter_state_dict()
    delta: dict[str, torch.Tensor] = {}
    for name in sorted(parent_weights.keys()):
        parent_t = parent_weights[name].detach().cpu().to(torch.float32)
        delta[name] = (parent_t - local_weights[name]).contiguous()

    return delta, total_loss / steps_h


@dataclass
class WorkerPreparedRound:
    """Output of a worker's local inner loop ready for two-phase commit-reveal."""

    commitment: Commitment
    compressed_delta: CompressedDelta
    raw_delta: dict[str, torch.Tensor]
    local_loss: float
    worker_seed: int


class DiLoCoWorker:
    """Honest DiLoCo donor worker executing pinned inner AdamW loops and commit-reveal."""

    def __init__(
        self,
        worker_id: str,
        checkpoint_store: CheckpointStore,
        corpus: PublicCorpus,
        *,
        device: str | torch.device = "cpu",
        execution_limits: ExecutionLimits | None = None,
    ) -> None:
        if not worker_id:
            raise ValidationError("worker_id must be non-empty")
        if execution_limits is not None and not isinstance(execution_limits, ExecutionLimits):
            raise ValidationError("execution_limits must be an ExecutionLimits instance")
        self.worker_id = worker_id
        self.checkpoint_store = checkpoint_store
        self.corpus = corpus
        self.device = device
        self.execution_limits = (
            execution_limits if execution_limits is not None else DEFAULT_EXECUTION_LIMITS
        )

    def compute_round_update(
        self,
        round_spec: RoundSpec,
        assigned_slice: bytes | None = None,
        *,
        worker_seed: int | None = None,
    ) -> WorkerPreparedRound:
        """Verify local limits, pinned manifests/assignment/checkpoint, run H inner steps, and commit."""
        # Enforce local admission limits BEFORE loading parent checkpoint or allocating tensors.
        validate_round_spec_limits(
            round_spec,
            limits=self.execution_limits,
            shard_len_bytes=(len(assigned_slice) if assigned_slice is not None else None),
        )
        assignment = self.corpus.verify_worker_assignment(
            round_spec,
            self.worker_id,
            assigned_slice,
            worker_seed=worker_seed,
        )

        # Strict BLAKE3-verified parent checkpoint load with local limits & tensor schema check
        parent_ckpt = self.checkpoint_store.load_checkpoint(
            round_spec.parent_checkpoint_digest,
            execution_limits=self.execution_limits,
        )
        if round_spec.round_id <= parent_ckpt.manifest.round_id:
            raise ValidationError(
                f"RoundSpec.round_id ({round_spec.round_id}) must be strictly greater than "
                f"parent checkpoint round_id ({parent_ckpt.manifest.round_id})"
            )
        model_config = ModelConfig.from_dict(parent_ckpt.manifest.model_config)
        if round_spec.model_config is not None:
            spec_cfg = ModelConfig.from_dict(dict(round_spec.model_config))
            if spec_cfg != model_config:
                raise ValidationError(
                    f"RoundSpec.model_config ({spec_cfg}) does not match parent checkpoint "
                    f"model_config ({model_config})"
                )
        validate_execution_limits(
            round_spec,
            d_model=model_config.d_model,
            d_ff=model_config.d_ff,
            n_heads=model_config.n_heads,
            vocab_size=model_config.vocab_size,
            max_model_seq_len=model_config.max_seq_len,
            n_layers=model_config.n_layers,
            limits=self.execution_limits,
            shard_len_bytes=len(assignment.slice_bytes),
        )

        delta, local_loss = run_local_inner_steps(
            round_spec=round_spec,
            parent_weights=parent_ckpt.weights,
            model_config=model_config,
            shard_bytes=assignment.slice_bytes,
            worker_seed=assignment.worker_seed,
            device=self.device,
            execution_limits=self.execution_limits,
        )

        codec = str(round_spec.outer_optimizer_config["compression"])
        compressed = compress_delta(delta, codec=codec)
        commitment = Commitment.create(
            round_id=round_spec.round_id,
            worker_id=self.worker_id,
            compressed_delta_digest=compressed.digest,
            local_loss=local_loss,
            timestamp_ms=int(time.time() * 1000),
        )
        return WorkerPreparedRound(
            commitment=commitment,
            compressed_delta=compressed,
            raw_delta=delta,
            local_loss=local_loss,
            worker_seed=assignment.worker_seed,
        )

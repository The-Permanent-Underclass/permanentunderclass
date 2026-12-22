"""DiLoCo worker inner AdamW training loop, pseudo-gradient compression, and commit-reveal."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from pu_diloco.checkpoint import CheckpointStore
from pu_diloco.compression import CompressedDelta, compress_delta
from pu_diloco.corpus import PublicCorpus
from pu_diloco.model import ModelConfig, TinyCausalLM, load_parameter_state
from pu_diloco.spec import Commitment, RoundSpec, ValidationError


def sample_deterministic_batch(
    shard_tensor: torch.Tensor,
    *,
    batch_size: int,
    seq_len: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a deterministic (input_ids, targets) mini-batch from a 1D byte tensor."""
    max_start = shard_tensor.numel() - seq_len - 1
    if max_start < 0:
        raise ValidationError(
            f"Worker shard length ({shard_tensor.numel()}) must be >= seq_len + 1 ({seq_len + 1})"
        )
    starts = torch.randint(0, max_start + 1, (batch_size,), generator=generator)
    offsets = torch.arange(seq_len, dtype=torch.long)
    idx_x = starts.unsqueeze(1) + offsets.unsqueeze(0)
    idx_y = idx_x + 1
    return shard_tensor[idx_x], shard_tensor[idx_y]


def run_local_inner_steps(
    *,
    round_spec: RoundSpec,
    parent_weights: dict[str, torch.Tensor],
    model_config: ModelConfig,
    shard_bytes: bytes,
    worker_seed: int,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], float]:
    """Execute ``H`` deterministic local AdamW steps from ``theta_parent`` -> ``theta_local``.

    Returns:
        ``(delta, mean_local_loss)`` where ``delta[k] = theta_parent[k] - theta_local[k]``.
    """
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

    model = TinyCausalLM(model_config).to(device)
    load_parameter_state(model, parent_weights, device=device)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
    )

    shard_tensor = torch.tensor(list(shard_bytes), dtype=torch.long)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(worker_seed))

    total_loss = 0.0
    for _ in range(steps_h):
        bx, by = sample_deterministic_batch(
            shard_tensor,
            batch_size=batch_size,
            seq_len=seq_len,
            generator=generator,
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
    ) -> None:
        if not worker_id:
            raise ValidationError("worker_id must be non-empty")
        self.worker_id = worker_id
        self.checkpoint_store = checkpoint_store
        self.corpus = corpus
        self.device = device

    def compute_round_update(
        self,
        round_spec: RoundSpec,
        assigned_slice: bytes,
        *,
        worker_seed: int | None = None,
    ) -> WorkerPreparedRound:
        """Verify pinned manifests/checkpoint, run H inner steps, compress delta, and commit."""
        if self.corpus.dataset_manifest_digest != round_spec.dataset_manifest_digest:
            raise ValidationError(
                f"Worker {self.worker_id!r} dataset_manifest_digest mismatch: "
                f"{self.corpus.dataset_manifest_digest} != {round_spec.dataset_manifest_digest}"
            )
        if self.corpus.eval_shard_digest != round_spec.eval_shard_digest:
            raise ValidationError(
                f"Worker {self.worker_id!r} eval_shard_digest mismatch: "
                f"{self.corpus.eval_shard_digest} != {round_spec.eval_shard_digest}"
            )

        # Strict BLAKE3-verified parent checkpoint load
        parent_ckpt = self.checkpoint_store.load_checkpoint(round_spec.parent_checkpoint_digest)
        model_config = ModelConfig.from_dict(parent_ckpt.manifest.model_config)

        seed = (
            worker_seed
            if worker_seed is not None
            else self.corpus.derive_worker_seed(
                round_id=round_spec.round_id,
                shard_assignment_seed=round_spec.shard_assignment_seed,
                worker_id=self.worker_id,
            )
        )

        delta, local_loss = run_local_inner_steps(
            round_spec=round_spec,
            parent_weights=parent_ckpt.weights,
            model_config=model_config,
            shard_bytes=assigned_slice,
            worker_seed=seed,
            device=self.device,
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
            worker_seed=seed,
        )

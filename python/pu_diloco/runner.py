"""Multi-worker DiLoCo training run orchestrator and CLI entrypoint."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from pu_diloco.aggregator import DEFAULT_MAX_PARTICIPANTS, ByzantineResilientAggregator
from pu_diloco.checkpoint import CheckpointStore
from pu_diloco.compression import CompressedDelta
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import blake3_digest
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.spec import (
    Commitment,
    CommitmentMismatchError,
    DuplicateSubmissionError,
    ExecutionLimits,
    InsufficientQuorumError,
    MalformedDeltaError,
    RoundResult,
    RoundSpec,
    ValidationError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
    merge_execution_limits,
    snapshot_worker_roster,
    validate_eval_limits,
    validate_id,
)
from pu_diloco.worker import DiLoCoWorker, WorkerPreparedRound

# Optional hook allowing tests/benchmarks to inject Byzantine worker submissions
ByzantineInjector = Callable[
    [RoundSpec, str, WorkerPreparedRound],
    tuple[Commitment, CompressedDelta],
]


@dataclass(frozen=True)
class TrainingRunReport:
    """Summary of a completed multi-round DiLoCo run with full checkpoint lineage."""

    run_id: str
    genesis_digest: str
    genesis_val_loss: float
    checkpoint_chain: tuple[str, ...]
    round_specs: tuple[RoundSpec, ...]
    round_results: tuple[RoundResult, ...]


def run_diloco_training(
    *,
    store_dir: str | Path,
    run_id: str = "pu-diloco-demo",
    worker_ids: list[str] | tuple[str, ...] = (
        "worker-0",
        "worker-1",
        "worker-2",
        "worker-3",
        "worker-4",
    ),
    num_rounds: int = 4,
    round_timeout_ms: int = 300_000,
    round_deadlines_epoch_ms: tuple[int, ...] | None = None,
    inner_steps_H: int = 8,
    compression: str = "fp16",
    model_config: ModelConfig | None = None,
    execution_limits: ExecutionLimits | None = None,
    corpus: PublicCorpus | None = None,
    model_seed: int = 42,
    inner_optimizer_config: dict | None = None,
    outer_optimizer_config: dict | None = None,
    byzantine_injectors: dict[str, ByzantineInjector] | None = None,
    device: str | torch.device = "cpu",
) -> TrainingRunReport:
    """Execute a multi-round commit-reveal run with BLAKE3 lineage.

    To reproduce checkpoint addresses, supply the original absolute deadlines
    instead of deriving them from the current time and round_timeout_ms.
    The coordinator still checks every deadline against its live clock.
    """
    if type(num_rounds) is not int or num_rounds < 1:
        raise ValidationError("num_rounds must be a positive integer")
    if type(round_timeout_ms) is not int or round_timeout_ms < 1:
        raise ValidationError("round_timeout_ms must be a positive integer")
    if round_deadlines_epoch_ms is not None and (
        type(round_deadlines_epoch_ms) is not tuple
        or len(round_deadlines_epoch_ms) != num_rounds
        or any(type(ms) is not int or not 0 <= ms < 2**64 for ms in round_deadlines_epoch_ms)
    ):
        raise ValidationError("round_deadlines_epoch_ms must be a tuple of one u64 per round")
    validate_id(run_id, "run_id")
    candidate_roster = snapshot_worker_roster(
        worker_ids, max_entries=DEFAULT_MAX_PARTICIPANTS, duplicate_error=DuplicateSubmissionError,
    )
    cfg = model_config or ModelConfig()
    data = corpus or PublicCorpus(execution_limits=execution_limits)
    limits = merge_execution_limits(data.execution_limits, execution_limits)
    store = CheckpointStore(store_dir, execution_limits=limits)
    inner_cfg = (
        default_inner_optimizer_config()
        if inner_optimizer_config is None else dict(inner_optimizer_config)
    )
    outer_cfg = (
        default_outer_optimizer_config(compression=compression)
        if outer_optimizer_config is None else dict(outer_optimizer_config)
    )

    # Apply the same local caps to genesis as to worker training and replay.
    seq_len, batch_size = inner_cfg.get("seq_len"), inner_cfg.get("batch_size")
    validate_eval_limits(
        seq_len=seq_len, batch_size=batch_size, d_model=cfg.d_model, d_ff=cfg.d_ff,
        n_heads=cfg.n_heads, n_layers=cfg.n_layers, vocab_size=cfg.vocab_size,
        max_model_seq_len=cfg.max_seq_len, eval_len_bytes=len(data.eval_bytes),
        training=True, limits=limits, max_parameter_bytes=store.max_tensor_bytes,
    )
    genesis_model = create_model(cfg, seed=model_seed, device=device, execution_limits=limits)
    genesis_val_loss = evaluate_loss(
        genesis_model,
        data.eval_bytes,
        seq_len=seq_len,
        batch_size=batch_size,
        device=device,
        execution_limits=limits,
    )
    genesis_manifest = store.save_genesis(
        weights=genesis_model.parameter_state_dict(),
        model_config=cfg,
        val_loss=genesis_val_loss,
        eval_shard_digest=data.eval_shard_digest,
        eval_seq_len=seq_len,
        eval_batch_size=batch_size,
    )
    del genesis_model

    aggregator = ByzantineResilientAggregator(store, cfg, corpus=data, device=device)
    workers = {
        wid: DiLoCoWorker(wid, store, data, device=device)
        for wid in candidate_roster
    }
    injectors = byzantine_injectors or {}

    current_digest = genesis_manifest.child_checkpoint_digest
    chain = [current_digest]
    specs: list[RoundSpec] = []
    results: list[RoundResult] = []

    min_quorum = int(outer_cfg.get("min_quorum", 3))

    for round_id in range(1, num_rounds + 1):
        pinned_roster = aggregator.active_roster_for_run(run_id, candidate_roster)
        if len(pinned_roster) < min_quorum:
            raise InsufficientQuorumError(
                f"Run {run_id!r} lost quorum before round {round_id}: "
                f"{len(pinned_roster)} eligible workers < min_quorum={min_quorum}; "
                f"evicted={aggregator.evicted_workers_for_run(run_id)}"
            )
        shard_seed = blake3_digest(f"{run_id}:seed:{round_id}".encode("utf-8"))
        round_spec = RoundSpec(
            run_id=run_id,
            round_id=round_id,
            parent_checkpoint_digest=current_digest,
            dataset_manifest_digest=data.dataset_manifest_digest,
            shard_assignment_seed=shard_seed,
            inner_steps_H=inner_steps_H,
            inner_optimizer_config=dict(inner_cfg),
            outer_optimizer_config=dict(outer_cfg),
            eval_shard_digest=data.eval_shard_digest,
            deadline_epoch_ms=(
                round_deadlines_epoch_ms[round_id - 1]
                if round_deadlines_epoch_ms is not None
                else int(time.time() * 1000) + round_timeout_ms
            ),
            worker_roster=pinned_roster,
            model_config=cfg.to_dict(),
        )

        # Open Phase 1 (commit window)
        aggregator.open_round(round_spec)
        staged: dict[str, CompressedDelta] = {}
        for wid in pinned_roster:
            prepared = workers[wid].compute_round_update(round_spec)
            if wid in injectors:
                commit, comp_delta = injectors[wid](round_spec, wid, prepared)
            else:
                commit, comp_delta = prepared.commitment, prepared.compressed_delta
            if commit.worker_id != wid:
                raise ValidationError("Commitment does not match assigned worker")
            aggregator.submit_commitment(round_id, commit)
            staged[wid] = comp_delta
            del prepared

        # Close commit window -> Phase 2 (reveal window)
        aggregator.close_commit_window(round_id)
        for wid, comp_delta in staged.items():
            try:
                aggregator.submit_reveal(round_id, wid, comp_delta)
            except (CommitmentMismatchError, MalformedDeltaError):
                # Terminal rejection is recorded by the coordinator. Only the
                # remaining valid openings can count towards final quorum.
                continue

        result = aggregator.finalize_round(data.eval_bytes, corpus=data)
        current_digest = result.child_checkpoint_digest
        chain.append(current_digest)
        specs.append(round_spec)
        results.append(result)

    # Verify complete genesis -> tip BLAKE3 lineage chain before returning
    store.verify_lineage_chain(chain, specs)
    return TrainingRunReport(
        run_id=run_id,
        genesis_digest=genesis_manifest.child_checkpoint_digest,
        genesis_val_loss=genesis_val_loss,
        checkpoint_chain=tuple(chain),
        round_specs=tuple(specs),
        round_results=tuple(results),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a local multi-worker pu-diloco training prototype.")
    parser.add_argument("--store-dir", type=Path, required=True, help="Directory for BLAKE3 checkpoints")
    parser.add_argument("--rounds", type=int, default=4, help="Number of outer DiLoCo rounds")
    parser.add_argument("--workers", type=int, default=5, help="Number of honest workers")
    parser.add_argument("--inner-steps", type=int, default=8, help="Local AdamW steps H per round")
    parser.add_argument("--compression", choices=("fp16", "int8"), default="fp16")
    args = parser.parse_args(argv)

    if not 1 <= args.workers <= DEFAULT_MAX_PARTICIPANTS:
        parser.error(f"--workers must be in [1, {DEFAULT_MAX_PARTICIPANTS}]")
    worker_ids = [f"worker-{i}" for i in range(args.workers)]
    report = run_diloco_training(
        store_dir=args.store_dir,
        worker_ids=worker_ids,
        num_rounds=args.rounds,
        inner_steps_H=args.inner_steps,
        compression=args.compression,
    )
    print(
        f"run_id={report.run_id} genesis_val_loss={report.genesis_val_loss:.4f} "
        f"final_val_loss={report.round_results[-1].child_val_loss:.4f} "
        f"tip={report.checkpoint_chain[-1]}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Multi-worker DiLoCo training run orchestrator and CLI entrypoint."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from pu_diloco.aggregator import ByzantineResilientAggregator
from pu_diloco.checkpoint import CheckpointStore
from pu_diloco.compression import CompressedDelta
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import blake3_digest
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.spec import (
    Commitment,
    InsufficientQuorumError,
    RoundResult,
    RoundSpec,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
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
    inner_steps_H: int = 8,
    compression: str = "fp16",
    model_config: ModelConfig | None = None,
    corpus: PublicCorpus | None = None,
    model_seed: int = 42,
    inner_optimizer_config: dict | None = None,
    outer_optimizer_config: dict | None = None,
    byzantine_injectors: dict[str, ByzantineInjector] | None = None,
    device: str | torch.device = "cpu",
) -> TrainingRunReport:
    """Execute a complete multi-round, commit-reveal DiLoCo run with BLAKE3 lineage."""
    cfg = model_config or ModelConfig()
    data = corpus or PublicCorpus()
    store = CheckpointStore(store_dir)
    inner_cfg = inner_optimizer_config or default_inner_optimizer_config()
    outer_cfg = outer_optimizer_config or default_outer_optimizer_config(compression=compression)

    # 1. Initialize deterministic genesis checkpoint (round 0)
    genesis_model = create_model(cfg, seed=model_seed, device=device)
    genesis_val_loss = evaluate_loss(
        genesis_model,
        data.eval_bytes,
        seq_len=int(inner_cfg["seq_len"]),
        batch_size=int(inner_cfg["batch_size"]),
        device=device,
    )
    genesis_manifest = store.save_genesis(
        weights=genesis_model.parameter_state_dict(),
        model_config=cfg,
        val_loss=genesis_val_loss,
        eval_shard_digest=data.eval_shard_digest,
        eval_seq_len=int(inner_cfg["seq_len"]),
        eval_batch_size=int(inner_cfg["batch_size"]),
    )

    aggregator = ByzantineResilientAggregator(store, cfg, corpus=data, device=device)
    workers = {
        wid: DiLoCoWorker(wid, store, data, device=device)
        for wid in worker_ids
    }
    injectors = byzantine_injectors or {}

    current_digest = genesis_manifest.child_checkpoint_digest
    chain = [current_digest]
    specs: list[RoundSpec] = []
    results: list[RoundResult] = []

    candidate_roster = tuple(sorted(set(worker_ids)))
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
            deadline_epoch_ms=int(time.time() * 1000) + 60_000,
            worker_roster=pinned_roster,
            model_config=cfg.to_dict(),
        )

        slices = data.assign_disjoint_slices(
            round_id=round_id,
            shard_assignment_seed=shard_seed,
            worker_ids=pinned_roster,
        )

        # Open Phase 1 (commit window)
        aggregator.open_round(round_spec)
        staged: dict[str, tuple[Commitment, CompressedDelta]] = {}
        for wid in pinned_roster:
            prepared = workers[wid].compute_round_update(round_spec, slices[wid])
            if wid in injectors:
                commit, comp_delta = injectors[wid](round_spec, wid, prepared)
            else:
                commit, comp_delta = prepared.commitment, prepared.compressed_delta
            aggregator.submit_commitment(round_id, commit)
            staged[wid] = (commit, comp_delta)

        # Close commit window -> Phase 2 (reveal window)
        aggregator.close_commit_window(round_id)
        for wid in pinned_roster:
            _, comp_delta = staged[wid]
            aggregator.submit_reveal(round_id, wid, comp_delta)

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

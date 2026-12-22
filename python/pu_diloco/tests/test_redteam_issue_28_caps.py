"""Issue #28 regression: each DiLoCo effective cap rejects alone, before work."""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from pu_diloco import aggregator as aggregator_mod
from pu_diloco.aggregator import ByzantineResilientAggregator
from pu_diloco.checkpoint import CheckpointStore
from pu_diloco.compression import compute_expected_wire_bytes
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import blake3_digest
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.runner import run_diloco_training
from pu_diloco.spec import (
    DuplicateSubmissionError,
    MalformedDeltaError,
    ResourceLimitError,
    RoundSpec,
    ValidationError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
)
from pu_diloco.worker import DiLoCoWorker


def setUpModule() -> None:
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


def fast_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2,
                       d_ff=176, max_seq_len=128)


class DiLoCoIsolatedCaps(unittest.TestCase):
    def genesis(self, td):
        cfg = fast_cfg()
        corpus = PublicCorpus()
        store = CheckpointStore(td)
        model = create_model(cfg, seed=1337)
        loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
        root = store.save_genesis(
            weights=model.parameter_state_dict(), model_config=cfg, val_loss=loss
        ).child_checkpoint_digest
        return store, cfg, corpus, root

    def spec(self, root, corpus, roster, outer):
        return RoundSpec(
            run_id="caps", round_id=1, parent_checkpoint_digest=root,
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=blake3_digest(b"issue28-caps"),
            inner_steps_H=1,
            inner_optimizer_config=default_inner_optimizer_config(
                lr=4e-3, weight_decay=0.01, clip_norm=1.0, batch_size=4, seq_len=64),
            outer_optimizer_config=outer,
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=int(time.time() * 1000) + 60_000,
            worker_roster=tuple(roster),
        )

    def open_with(self, store, cfg, corpus, base, outer, *, local=None, pinned=None, wire=None):
        spec = base if pinned is None else replace(
            base, outer_optimizer_config=dict(outer, max_round_bytes=pinned))
        kwargs = {} if local is None else {"max_round_bytes": local}
        agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, **kwargs)
        patcher = (mock.patch.object(aggregator_mod, "MAX_WIRE_BYTES", wire)
                   if wire is not None else mock.patch.object(aggregator_mod, "MAX_WIRE_BYTES",
                                                              aggregator_mod.MAX_WIRE_BYTES))
        with patcher:
            try:
                agg.open_round(spec)
            except ResourceLimitError:
                self.assertIsNone(agg._active)
                return None
        self.assertIsNotNone(agg._active)
        return agg

    def test_each_cap_alone_exact_fits_and_one_below_refuses(self):
        roster = ("a", "b", "c", "d")
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, root = self.genesis(td)
                frame = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                minimum = 3 * frame
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                base = self.spec(root, corpus, roster, outer)
                cases = [
                    ("local-only", {"local": minimum}, True),
                    ("local-only-below", {"local": minimum - 1}, False),
                    ("pinned-only", {"pinned": minimum}, True),
                    ("pinned-only-below", {"pinned": minimum - 1}, False),
                    ("wire-only", {"wire": minimum}, True),
                    ("wire-only-below", {"wire": minimum - 1}, False),
                ]
                for label, kwargs, opens in cases:
                    with self.subTest(codec=codec, label=label):
                        agg = self.open_with(store, cfg, corpus, base, outer, **kwargs)
                        if not opens:
                            self.assertIsNone(agg)
                            continue
                        self.assertEqual(agg._active.spec.round_id, 1)
                        self.assertEqual(agg._active.max_round_bytes, minimum)
                        agg.abort_round()
                        self.assertIsNone(agg._active)

    def test_partial_budget_rejection_is_terminal_and_pre_copy(self):
        roster = ("a", "b", "c", "d")
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, root = self.genesis(td)
                frame = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                spec = self.spec(root, corpus, roster, outer)
                prepared = {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec)
                            for w in roster}
                # Exact quorum budget: 3 frames retained, remaining 0; fourth never copied.
                agg = ByzantineResilientAggregator(store, cfg, corpus=corpus,
                                                   max_round_bytes=3 * frame)
                agg.open_round(spec)
                for w in roster:
                    agg.submit_commitment(1, prepared[w].commitment)
                agg.close_commit_window(1)
                for w in roster[:3]:
                    agg.submit_reveal(1, w, prepared[w].compressed_delta)
                with mock.patch.object(aggregator_mod, "copy_bounded_wire_bytes",
                                       side_effect=AssertionError("fourth frame copied")):
                    with self.assertRaisesRegex(MalformedDeltaError,
                                                "round_byte_budget_exceeded"):
                        agg.submit_reveal(1, roster[3], prepared[roster[3]].compressed_delta)
                self.assertEqual(agg._active.retained_reveal_bytes, 3 * frame)
                self.assertEqual(agg._active.rejected_workers,
                                 {roster[3]: "round_byte_budget_exceeded"})
                # Terminal rejection: retry with a valid frame cannot reopen/copy it.
                with self.assertRaises(DuplicateSubmissionError):
                    agg.submit_reveal(1, roster[3], prepared[roster[3]].compressed_delta)
                self.assertEqual(agg._active.retained_reveal_bytes, 3 * frame)
                agg.abort_round()

                # One spare byte still refuses the full fourth frame pre-copy.
                spare = ByzantineResilientAggregator(store, cfg, corpus=corpus,
                                                     max_round_bytes=3 * frame + 1)
                spare.open_round(spec)
                for w in roster:
                    spare.submit_commitment(1, prepared[w].commitment)
                spare.close_commit_window(1)
                for w in roster[:3]:
                    spare.submit_reveal(1, w, prepared[w].compressed_delta)
                with mock.patch.object(aggregator_mod, "copy_bounded_wire_bytes",
                                       side_effect=AssertionError("over-budget frame copied")):
                    with self.assertRaisesRegex(MalformedDeltaError,
                                                "round_byte_budget_exceeded"):
                        spare.submit_reveal(1, roster[3], prepared[roster[3]].compressed_delta)
                self.assertEqual(spare._active.retained_reveal_bytes, 3 * frame)
                spare.abort_round()

    def test_runner_hard_wire_ceiling_refuses_before_worker_work(self):
        roster = ("a", "b", "c", "d")
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                cfg = fast_cfg()
                frame = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                with mock.patch.object(aggregator_mod, "MAX_WIRE_BYTES", 3 * frame - 1), \
                     mock.patch.object(DiLoCoWorker, "compute_round_update",
                                       side_effect=AssertionError("worker work started")) as work:
                    with self.assertRaisesRegex(ResourceLimitError, "max_round_bytes"):
                        run_diloco_training(
                            store_dir=td, run_id="hard-wire-under", worker_ids=roster,
                            num_rounds=1, inner_steps_H=1, model_config=cfg,
                            outer_optimizer_config=outer)
                    work.assert_not_called()

    def test_quorum_budget_validation_still_rejects_malformed_outer_caps(self):
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self.genesis(td)
            outer = default_outer_optimizer_config(compression="fp16", min_quorum=3)
            for field, value in (("max_round_bytes", 0), ("max_round_bytes", -1),
                                 ("max_round_bytes", True), ("max_round_bytes", 3.0),
                                 ("max_participants", 2)):
                with self.subTest(field=field, value=value), self.assertRaises(ValidationError):
                    self.spec(root, corpus, ("a", "b", "c"), dict(outer, **{field: value}))


if __name__ == "__main__":
    unittest.main()

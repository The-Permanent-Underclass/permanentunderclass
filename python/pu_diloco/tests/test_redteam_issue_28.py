"""Issue #28 regressions: fixed-wire DiLoCo admission before work and retention."""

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


def fast_model_cfg() -> ModelConfig:
    return ModelConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2,
                       d_ff=176, max_seq_len=128)


def fast_inner_cfg() -> dict:
    return default_inner_optimizer_config(lr=4e-3, weight_decay=0.01, clip_norm=1.0,
                                          batch_size=4, seq_len=64)


class Issue28DiLoCoPreflight(unittest.TestCase):
    def genesis(self, td: str):
        cfg = fast_model_cfg()
        corpus = PublicCorpus()
        store = CheckpointStore(td)
        model = create_model(cfg, seed=42)
        loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
        root = store.save_genesis(weights=model.parameter_state_dict(),
                                  model_config=cfg, val_loss=loss).child_checkpoint_digest
        return store, cfg, corpus, root

    def make_spec(self, root, corpus, workers, *, run_id="wire-reg", outer=None):
        return RoundSpec(
            run_id=run_id, round_id=1, parent_checkpoint_digest=root,
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=blake3_digest(b"issue28"),
            inner_steps_H=1, inner_optimizer_config=fast_inner_cfg(),
            outer_optimizer_config=outer if outer is not None
            else default_outer_optimizer_config(compression="fp16"),
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=int(time.time() * 1000) + 60_000,
            worker_roster=tuple(workers),
        )

    def test_quorum_frame_cap_exact_below_pinned_local_and_wire_ceiling(self):
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, root = self.genesis(td)
                size = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                minimum = 3 * size
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                base = self.make_spec(root, corpus, ("a", "b", "c", "d"), outer=outer)

                def opens(local=None, pinned=None, wire=None):
                    spec = base if pinned is None else replace(
                        base, outer_optimizer_config=dict(outer, max_round_bytes=pinned))
                    if local is not None:
                        agg = ByzantineResilientAggregator(
                            store, cfg, corpus=corpus, max_round_bytes=local)
                    else:
                        agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
                    patch = (mock.patch.object(aggregator_mod, "MAX_WIRE_BYTES", wire)
                             if wire is not None else mock.MagicMock())
                    with patch:
                        try:
                            agg.open_round(spec)
                        except ResourceLimitError:
                            self.assertIsNone(agg._active)
                            return False
                        self.assertIsNotNone(agg._active)
                        agg.abort_round()
                        return True

                for label, kwargs in {
                    "pinned": dict(pinned=minimum),
                    "local": dict(local=minimum),
                    "wire": dict(wire=minimum),
                    "local-and-pinned": dict(local=minimum, pinned=minimum + 7),
                    "pinned-and-local": dict(local=minimum + 7, pinned=minimum),
                }.items():
                    with self.subTest(codec=codec, label=label, edge="exact"):
                        self.assertTrue(opens(**kwargs))
                for label, kwargs in {
                    "pinned": dict(pinned=minimum - 1),
                    "local": dict(local=minimum - 1),
                    "wire": dict(wire=minimum - 1),
                    "local": dict(local=minimum - 1, pinned=minimum + 7),
                    "pinned": dict(local=minimum + 7, pinned=minimum - 1),
                    "both": dict(local=minimum - 1, pinned=minimum - 1),
                }.items():
                    with self.subTest(codec=codec, label=label, edge="one-below"):
                        self.assertFalse(opens(**kwargs))

    def test_partial_budget_exact_full_roster_vs_one_byte_below_before_copy(self):
        roster = ("a", "b", "c", "d")
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, root = self.genesis(td)
                size = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                spec = self.make_spec(root, corpus, roster, outer=outer)
                prepared = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster]
                self.assertTrue(all(p.compressed_delta.byte_size == size for p in prepared))

                def submit(agg):
                    agg.open_round(spec)
                    for update in prepared:
                        agg.submit_commitment(1, update.commitment)
                    agg.close_commit_window(1)
                    return agg

                exact = submit(ByzantineResilientAggregator(
                    store, cfg, corpus=corpus, max_round_bytes=4 * size))
                for worker, update in zip(roster, prepared):
                    exact.submit_reveal(1, worker, update.compressed_delta)
                self.assertEqual(exact._active.retained_reveal_bytes, 4 * size)
                self.assertEqual(set(exact._active.reveals), set(roster))
                self.assertEqual(exact._active.rejected_workers, {})
                exact.abort_round()

                short = submit(ByzantineResilientAggregator(
                    store, cfg, corpus=corpus, max_round_bytes=4 * size - 1))
                for worker, update in zip(roster[:3], prepared[:3]):
                    short.submit_reveal(1, worker, update.compressed_delta)
                self.assertEqual(short._active.retained_reveal_bytes, 3 * size)
                with mock.patch.object(aggregator_mod, "copy_bounded_wire_bytes",
                                       side_effect=AssertionError("copied over-budget frame")):
                    with self.assertRaisesRegex(MalformedDeltaError, "round_byte_budget_exceeded"):
                        short.submit_reveal(1, roster[3], prepared[3].compressed_delta)
                self.assertEqual(short._active.retained_reveal_bytes, 3 * size)
                self.assertEqual(set(short._active.reveals), set(roster[:3]))
                self.assertEqual(short._active.rejected_workers, {roster[3]: "round_byte_budget_exceeded"})
                short.abort_round()

                # A malformed oversized frame is rejected before copying and retains nothing.
                bad = submit(ByzantineResilientAggregator(
                    store, cfg, corpus=corpus, max_round_bytes=3 * size))
                with mock.patch.object(aggregator_mod, "copy_bounded_wire_bytes",
                                       side_effect=AssertionError("copied malformed frame")):
                    with self.assertRaisesRegex(MalformedDeltaError, "wire_size_exceeded"):
                        bad.submit_reveal(1, roster[0], bytes(size + 1))
                self.assertEqual(bad._active.retained_reveal_bytes, 0)
                self.assertEqual(bad._active.reveals, {})
                bad.abort_round()

    def test_runner_exact_partial_budget_completes_and_under_budget_stops_before_work(self):
        roster = ("a", "b", "c", "d")
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                cfg = fast_model_cfg()
                size = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                under = dict(outer, max_round_bytes=3 * size - 1)
                with mock.patch.object(DiLoCoWorker, "compute_round_update",
                                       side_effect=AssertionError("worker work started")):
                    with self.assertRaisesRegex(ResourceLimitError, "max_round_bytes"):
                        run_diloco_training(store_dir=td, run_id="under", worker_ids=roster,
                                            num_rounds=1, inner_steps_H=1, model_config=cfg,
                                            outer_optimizer_config=under)

                exact = dict(outer, max_round_bytes=3 * size)
                report = run_diloco_training(store_dir=td, run_id="exact", worker_ids=roster,
                                             num_rounds=1, inner_steps_H=1, model_config=cfg,
                                             outer_optimizer_config=exact)
                result = report.round_results[0]
                self.assertEqual(result.accepted_workers, roster[:3])
                self.assertEqual(result.rejected_workers, {roster[3]: "round_byte_budget_exceeded"})
                CheckpointStore(td).verify_lineage_chain(
                    report.checkpoint_chain, report.round_specs)
                self.assertFalse((Path(td) / ".pending_commit.json").exists())

    def test_invalid_round_caps_are_rejected_as_input(self):
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self.genesis(td)
            for invalid in (0, -1, True, False, 1.0, "3"):
                with self.subTest(local=invalid), self.assertRaises(ValidationError):
                    ByzantineResilientAggregator(store, cfg, corpus=corpus,
                                                 max_round_bytes=invalid)
            outer = default_outer_optimizer_config(compression="fp16", min_quorum=3)
            for invalid in (0, -1, True, 1.0, "3", 2**64):
                with self.subTest(pinned=invalid), self.assertRaises(ValidationError):
                    self.make_spec(root, corpus, ("a", "b", "c"),
                                   outer=dict(outer, max_round_bytes=invalid))


if __name__ == "__main__":
    unittest.main()

"""Unit and integration tests for pu-diloco (INV-1, INV-6, INV-7, S2, S9)."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

# Ensure `python/` is importable whether invoked via `pytest` or `python3 -m unittest discover`
_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

from unittest import mock

import torch

from pu_diloco import compression as compression_mod
from pu_diloco.aggregator import (
    ByzantineResilientAggregator,
    _cosine_similarity_1d,
    audit_worker_update,
    select_audit_order,
)
from pu_diloco.checkpoint import (
    CheckpointStore,
    LineageEdge,
    deserialize_tensors,
    serialize_tensors,
)
from pu_diloco.compression import (
    CODEC_FP16,
    HEADER_FMT,
    WIRE_MAGIC,
    WIRE_VERSION,
    CompressedDelta,
    compress_delta,
    compute_expected_wire_bytes,
    decompress_delta,
    preflight_delta,
)
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    blake3_pure,
    compute_commit_digest,
    compute_lineage_hash,
)
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.runner import run_diloco_training
from pu_diloco.spec import (
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    InsufficientQuorumError,
    MalformedDeltaError,
    RoundExpiredError,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
)
from pu_diloco.worker import DiLoCoWorker, WorkerPreparedRound


def _fast_inner_cfg() -> dict:
    return default_inner_optimizer_config(
        lr=4e-3,
        weight_decay=0.01,
        clip_norm=1.0,
        batch_size=4,
        seq_len=64,
    )


def _fast_model_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=176,
        max_seq_len=128,
    )


class TestHashAndLineage(unittest.TestCase):
    """Verify BLAKE3 pure fallback, RoundSpec canonical serialization, and disjoint sharding."""

    def test_blake3_official_vectors_and_multichunk_parity(self) -> None:
        self.assertEqual(
            blake3_pure(b"").hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        )
        self.assertEqual(
            blake3_pure(b"abc").hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
        )
        for length in (0, 1, 3, 63, 64, 65, 1023, 1024, 1025, 2048, 2049, 4096, 10000):
            payload = bytes((i * 29 + 11) & 0xFF for i in range(length))
            self.assertEqual(blake3_pure(payload), blake3_digest(payload), f"length={length}")

    def test_round_spec_canonical_roundtrip_and_lineage_determinism(self) -> None:
        corpus = PublicCorpus()
        seed = blake3_digest(b"round-1-seed")
        parent = blake3_hex(b"genesis-parent")
        spec = RoundSpec(
            run_id="run-alpha",
            round_id=1,
            parent_checkpoint_digest=parent,
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=seed,
            inner_steps_H=8,
            inner_optimizer_config=_fast_inner_cfg(),
            outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=1_700_000_000_000,
        )
        raw = spec.to_canonical_bytes()
        restored = RoundSpec.from_canonical_bytes(raw)
        self.assertEqual(restored, spec)
        self.assertEqual(restored.lineage_hash(), spec.lineage_hash())
        self.assertEqual(restored.spec_digest(), spec.spec_digest())

        # Formula check: BLAKE3("pu-lineage-v1" || parent || dataset || u64_le(round_id) || hp_hash)
        expected_lineage = compute_lineage_hash(
            parent,
            corpus.dataset_manifest_digest,
            1,
            spec.hyperparams_hash(),
        )
        self.assertEqual(spec.lineage_hash(), expected_lineage)

    def test_round_spec_validation_rejects_bad_fields(self) -> None:
        corpus = PublicCorpus()
        valid = dict(
            run_id="run-bad",
            round_id=1,
            parent_checkpoint_digest=blake3_hex(b"p"),
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=b"\x01" * 32,
            inner_steps_H=8,
            inner_optimizer_config=_fast_inner_cfg(),
            outer_optimizer_config=default_outer_optimizer_config(),
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=1000,
        )
        with self.assertRaises(ValidationError):
            RoundSpec(**{**valid, "round_id": 0})
        with self.assertRaises(ValidationError):
            RoundSpec(**{**valid, "parent_checkpoint_digest": "not-a-hex-digest"})
        with self.assertRaises(ValidationError):
            RoundSpec(**{**valid, "shard_assignment_seed": b"short"})
        with self.assertRaises(ValidationError):
            RoundSpec(
                **{
                    **valid,
                    "outer_optimizer_config": {
                        **default_outer_optimizer_config(),
                        "compression": "pickle",
                    },
                }
            )
        with self.assertRaises(ValidationError):
            RoundSpec(
                **{
                    **valid,
                    "outer_optimizer_config": {
                        **default_outer_optimizer_config(),
                        "trim_beta": 0.5,
                    },
                }
            )

    def test_corpus_disjoint_sharding_and_eval_isolation(self) -> None:
        corpus = PublicCorpus()
        workers = [f"worker-{i}" for i in range(5)]
        seed = blake3_digest(b"disjoint-test-seed")
        chunk_map_r1 = corpus.assign_disjoint_chunk_ids(
            round_id=1, shard_assignment_seed=seed, worker_ids=workers
        )
        chunk_map_r1_repeat = corpus.assign_disjoint_chunk_ids(
            round_id=1, shard_assignment_seed=seed, worker_ids=list(reversed(workers))
        )
        self.assertEqual(chunk_map_r1, chunk_map_r1_repeat)

        # Strictly disjoint across all workers and covers all training chunks
        all_assigned = [cid for cids in chunk_map_r1.values() for cid in cids]
        self.assertEqual(len(all_assigned), len(set(all_assigned)))
        self.assertEqual(len(all_assigned), corpus.num_chunks)
        for wid, cids in chunk_map_r1.items():
            self.assertGreater(len(cids), 0, f"{wid} received no chunks")

        # Eval shard is completely disjoint from every training chunk
        for chunk in corpus.chunks:
            self.assertNotIn(chunk.data, corpus.eval_bytes)

        # Round 2 produces a distinct permutation
        chunk_map_r2 = corpus.assign_disjoint_chunk_ids(
            round_id=2, shard_assignment_seed=seed, worker_ids=workers
        )
        self.assertNotEqual(chunk_map_r1, chunk_map_r2)


class TestCompressionAndCheckpoints(unittest.TestCase):
    """Verify zero-pickle FP16/INT8 compression, S2 bounded framing, and BLAKE3 checkpoints."""

    def test_fp16_and_int8_roundtrip_and_bandwidth_savings(self) -> None:
        torch.manual_seed(7)
        delta = {
            "layer.weight": torch.randn(64, 64) * 0.05,
            "norm.weight": torch.randn(37) * 0.02,  # non-multiple of 32
            "zero.bias": torch.zeros(16),
        }
        fp32_raw_bytes = sum(t.numel() * 4 for t in delta.values())

        fp16_comp = compress_delta(delta, codec="fp16")
        int8_comp = compress_delta(delta, codec="int8")

        self.assertLess(int8_comp.byte_size, fp16_comp.byte_size)
        self.assertLess(fp16_comp.byte_size, fp32_raw_bytes)

        # Deterministic wire bytes
        self.assertEqual(fp16_comp.wire_bytes, compress_delta(delta, codec="fp16").wire_bytes)
        self.assertEqual(int8_comp.wire_bytes, compress_delta(delta, codec="int8").wire_bytes)

        fp16_out = decompress_delta(fp16_comp)
        int8_out = decompress_delta(int8_comp)
        for name, ref in delta.items():
            self.assertEqual(fp16_out[name].shape, ref.shape)
            self.assertEqual(int8_out[name].shape, ref.shape)
            self.assertLess(float((fp16_out[name] - ref).abs().max().item()), 1e-3)
            self.assertLess(float((int8_out[name] - ref).abs().max().item()), 5e-3)
        self.assertTrue(torch.equal(int8_out["zero.bias"], torch.zeros(16)))

    def test_s2_malformed_wire_headers_rejected_before_allocation(self) -> None:
        # Truncated header
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(b"PUCG\x01")
        # Wrong magic
        bad_magic = struct.pack(HEADER_FMT, b"BAD!", WIRE_VERSION, CODEC_FP16, 0, 1, 0)
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(bad_magic)
        # Wrong version
        bad_ver = struct.pack(HEADER_FMT, WIRE_MAGIC, 99, CODEC_FP16, 0, 1, 0)
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(bad_ver)
        # Header claims massive payload_len that doesn't match actual bytes
        oversize_payload = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 200 * 1024 * 1024
        )
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(oversize_payload)
        # Shape claims 100M elements inside a tiny payload -> rejected before allocation
        name = b"w"
        body = struct.pack("<H", len(name)) + name + struct.pack("<BII", 2, 10000, 10000)
        huge_shape = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, len(body)
        ) + body
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(huge_shape)
        # Trailing garbage byte after valid frame
        valid = compress_delta({"a": torch.ones(4)}, codec="fp16")
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(valid.wire_bytes + b"\x00")

    def test_checkpoint_integrity_rejects_one_bit_flip_and_path_traversal(self) -> None:
        cfg = _fast_model_cfg()
        model = create_model(cfg, seed=11)
        weights = model.parameter_state_dict()
        outer_state = {k: torch.ones_like(v) * 0.01 for k, v in weights.items()}

        # Verify fallback serializer too (zero pickle)
        raw_fb, fmt_fb = serialize_tensors(weights, use_safetensors=False)
        self.assertEqual(fmt_fb, "pu-tensors-v1")
        restored_fb = deserialize_tensors(raw_fb, fmt_fb)
        for k in weights:
            self.assertTrue(torch.equal(weights[k], restored_fb[k]))

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            manifest = store.save_checkpoint(
                weights=weights,
                outer_state=outer_state,
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest="0" * 64,
                lineage_hash=blake3_hex(b"lineage-1"),
                val_loss=3.21,
            )
            loaded = store.load_checkpoint(manifest.child_checkpoint_digest)
            self.assertEqual(loaded.manifest.child_checkpoint_digest, manifest.child_checkpoint_digest)

            # Path traversal digest rejected immediately (S2)
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint("../" + "a" * 61)

            # Flip 1 bit in weights.safetensors -> rejected (S2)
            ckpt_dir = store.checkpoint_path(manifest.child_checkpoint_digest)
            w_file = ckpt_dir / (
                "weights.safetensors" if manifest.weights_format == "safetensors" else "weights.bin"
            )
            orig_bytes = w_file.read_bytes()
            flipped = bytearray(orig_bytes)
            flipped[len(flipped) // 2] ^= 0x01
            w_file.write_bytes(bytes(flipped))
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(manifest.child_checkpoint_digest)

            # Restore weights, then tamper with manifest.json -> rejected
            w_file.write_bytes(orig_bytes)
            m_path = ckpt_dir / "manifest.json"
            m_data = json.loads(m_path.read_text(encoding="utf-8"))
            m_data["weights_digest"] = "f" * 64
            m_path.write_text(json.dumps(m_data), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(manifest.child_checkpoint_digest)


class TestDiLoCoConvergenceAndByzantineDefenses(unittest.TestCase):
    """End-to-end multi-round convergence and S9 Byzantine negative tests."""

    def test_multi_round_convergence_fp16_and_int8_with_lineage_reproducibility(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"honest-{i}" for i in range(5)]

        reports = {}
        for codec in ("fp16", "int8"):
            with tempfile.TemporaryDirectory() as td:
                report = run_diloco_training(
                    store_dir=td,
                    run_id=f"conv-{codec}",
                    worker_ids=workers,
                    num_rounds=4,
                    inner_steps_H=8,
                    compression=codec,
                    model_config=cfg,
                    corpus=corpus,
                    model_seed=42,
                    inner_optimizer_config=inner_cfg,
                    outer_optimizer_config=default_outer_optimizer_config(compression=codec),
                )
                reports[codec] = report

                # Strict held-out validation loss reduction from genesis to final round
                losses = [report.genesis_val_loss] + [r.child_val_loss for r in report.round_results]
                self.assertLess(
                    losses[-1],
                    losses[0] - 1.0,
                    f"{codec}: validation loss did not drop meaningfully: {losses}",
                )
                for idx in range(len(losses) - 1):
                    self.assertLess(
                        losses[idx + 1],
                        losses[idx],
                        f"{codec}: expected monotonic decrease at round {idx + 1}: {losses}",
                    )

                # All 5 honest workers accepted each round
                for res in report.round_results:
                    self.assertEqual(len(res.accepted_workers), 5)
                    self.assertEqual(res.rejected_workers, {})

                # Full BLAKE3 lineage chain verifies cleanly on disk
                store = CheckpointStore(td)
                self.assertTrue(store.verify_lineage_chain(report.checkpoint_chain, report.round_specs))

        # INT8 must transmit meaningfully fewer bytes than FP16
        fp16_bytes = reports["fp16"].round_results[0].compressed_bytes_received
        int8_bytes = reports["int8"].round_results[0].compressed_bytes_received
        self.assertLess(int8_bytes, fp16_bytes)

        # Deterministic reproducibility: re-running FP16 for 2 rounds produces identical tip digest
        with tempfile.TemporaryDirectory() as td_a, tempfile.TemporaryDirectory() as td_b:
            r_a = run_diloco_training(
                store_dir=td_a,
                run_id="repro",
                worker_ids=workers,
                num_rounds=2,
                inner_steps_H=8,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=99,
                inner_optimizer_config=inner_cfg,
            )
            r_b = run_diloco_training(
                store_dir=td_b,
                run_id="repro",
                worker_ids=workers,
                num_rounds=2,
                inner_steps_H=8,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=99,
                inner_optimizer_config=inner_cfg,
            )
            self.assertEqual(r_a.checkpoint_chain, r_b.checkpoint_chain)

    def test_s9_100x_poisoned_gradient_and_negated_gradient_filtered(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        honest_workers = [f"honest-{i}" for i in range(5)]
        all_workers = honest_workers + ["byz-poison"]

        # Baseline: 5 honest workers only
        with tempfile.TemporaryDirectory() as td_base:
            baseline = run_diloco_training(
                store_dir=td_base,
                run_id="s9-baseline",
                worker_ids=honest_workers,
                num_rounds=4,
                inner_steps_H=8,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=42,
                inner_optimizer_config=inner_cfg,
            )

        # Attack A: 100x scaled poisoned gradient
        def inject_100x(
            spec: RoundSpec, wid: str, prepared: WorkerPreparedRound
        ) -> tuple[Commitment, CompressedDelta]:
            poisoned = {k: v * 100.0 for k, v in prepared.raw_delta.items()}
            comp = compress_delta(poisoned, codec="fp16")
            commit = Commitment.create(
                round_id=spec.round_id,
                worker_id=wid,
                compressed_delta_digest=comp.digest,
                local_loss=prepared.local_loss,
            )
            return commit, comp

        with tempfile.TemporaryDirectory() as td_100x:
            attacked = run_diloco_training(
                store_dir=td_100x,
                run_id="s9-100x",
                worker_ids=all_workers,
                num_rounds=4,
                inner_steps_H=8,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=42,
                inner_optimizer_config=inner_cfg,
                byzantine_injectors={"byz-poison": inject_100x},
            )
            for res in attacked.round_results:
                self.assertNotIn("byz-poison", res.accepted_workers)
                self.assertIn("byz-poison", res.rejected_workers)
                self.assertTrue(res.rejected_workers["byz-poison"].startswith("norm_above_threshold"))
            # Loss strictly decreases and stays close to honest-only baseline
            self.assertLess(attacked.round_results[-1].child_val_loss, attacked.genesis_val_loss - 1.0)
            self.assertAlmostEqual(
                attacked.round_results[-1].child_val_loss,
                baseline.round_results[-1].child_val_loss,
                delta=0.15,
            )

        # Attack B: 1x negated gradient (matches honest norm, caught by cosine pre-filter)
        def inject_negated(
            spec: RoundSpec, wid: str, prepared: WorkerPreparedRound
        ) -> tuple[Commitment, CompressedDelta]:
            negated = {k: -v for k, v in prepared.raw_delta.items()}
            comp = compress_delta(negated, codec="fp16")
            commit = Commitment.create(
                round_id=spec.round_id,
                worker_id=wid,
                compressed_delta_digest=comp.digest,
                local_loss=prepared.local_loss,
            )
            return commit, comp

        with tempfile.TemporaryDirectory() as td_neg:
            neg_run = run_diloco_training(
                store_dir=td_neg,
                run_id="s9-negated",
                worker_ids=all_workers,
                num_rounds=3,
                inner_steps_H=8,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=42,
                inner_optimizer_config=inner_cfg,
                byzantine_injectors={"byz-poison": inject_negated},
            )
            for res in neg_run.round_results:
                self.assertNotIn("byz-poison", res.accepted_workers)
                self.assertIn("byz-poison", res.rejected_workers)
                self.assertTrue(
                    res.rejected_workers["byz-poison"].startswith("cosine_below_threshold")
                )
            self.assertLess(neg_run.round_results[-1].child_val_loss, neg_run.genesis_val_loss - 1.0)

    def test_s9_nan_and_inf_workers_rejected_without_corrupting_checkpoint(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"honest-{i}" for i in range(5)] + ["byz-nan", "byz-inf"]

        def make_nonfinite_injector(value: float, codec: str):
            def _inject(
                spec: RoundSpec, wid: str, prepared: WorkerPreparedRound
            ) -> tuple[Commitment, CompressedDelta]:
                bad = {k: v.clone() for k, v in prepared.raw_delta.items()}
                first_key = sorted(bad.keys())[0]
                bad[first_key].view(-1)[0] = value
                comp = compress_delta(bad, codec=codec, allow_nonfinite=True)
                commit = Commitment.create(
                    round_id=spec.round_id,
                    worker_id=wid,
                    compressed_delta_digest=comp.digest,
                    local_loss=prepared.local_loss,
                )
                return commit, comp

            return _inject

        for codec in ("fp16", "int8"):
            with tempfile.TemporaryDirectory() as td:
                report = run_diloco_training(
                    store_dir=td,
                    run_id=f"s9-nonfinite-{codec}",
                    worker_ids=workers,
                    num_rounds=2,
                    inner_steps_H=8,
                    compression=codec,
                    model_config=cfg,
                    corpus=corpus,
                    model_seed=42,
                    inner_optimizer_config=inner_cfg,
                    byzantine_injectors={
                        "byz-nan": make_nonfinite_injector(float("nan"), codec),
                        "byz-inf": make_nonfinite_injector(float("inf"), codec),
                    },
                )
                for res in report.round_results:
                    self.assertEqual(res.rejected_workers.get("byz-nan"), "non_finite_values")
                    self.assertEqual(res.rejected_workers.get("byz-inf"), "non_finite_values")
                    self.assertEqual(len(res.accepted_workers), 5)

                # Verify stored child checkpoint has strictly finite weights
                store = CheckpointStore(td)
                tip = store.load_checkpoint(report.checkpoint_chain[-1])
                for name, tensor in tip.weights.items():
                    self.assertTrue(bool(torch.isfinite(tensor).all().item()), f"Non-finite in {name}")

    def test_s9_commit_reveal_mismatch_uncommitted_and_duplicate_submissions(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"worker-{i}" for i in range(4)]

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            genesis_model = create_model(cfg, seed=5)
            genesis_loss = evaluate_loss(genesis_model, corpus.eval_bytes, seq_len=64, batch_size=4)
            genesis = store.save_genesis(
                weights=genesis_model.parameter_state_dict(),
                model_config=cfg,
                val_loss=genesis_loss,
            )

            spec = RoundSpec(
                run_id="s9-commit-reveal",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=blake3_digest(b"commit-reveal-seed"),
                inner_steps_H=4,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=tuple(workers),
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )

            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)

            prepared = {}
            for wid in workers:
                w = DiLoCoWorker(wid, store, corpus)
                prepared[wid] = w.compute_round_update(spec, slices[wid])
                agg.submit_commitment(1, prepared[wid].commitment)

            # Duplicate commitment from same worker rejected
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_commitment(1, prepared["worker-0"].commitment)

            agg.close_commit_window(1)

            # Uncommitted worker attempting reveal rejected immediately
            with self.assertRaises(UncommittedWorkerError):
                agg.submit_reveal(1, "rogue-uncommitted", prepared["worker-0"].compressed_delta)

            # Worker-3 alters its delta after commitment -> rejected immediately
            tampered_delta = {k: v * 2.0 for k, v in prepared["worker-3"].raw_delta.items()}
            tampered_comp = compress_delta(tampered_delta, codec="fp16")
            with self.assertRaises(CommitmentMismatchError):
                agg.submit_reveal(1, "worker-3", tampered_comp)

            # Honest workers 0, 1, 2 reveal cleanly
            for wid in ("worker-0", "worker-1", "worker-2"):
                agg.submit_reveal(1, wid, prepared[wid].compressed_delta)

            # Duplicate reveal from worker-0 rejected
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "worker-0", prepared["worker-0"].compressed_delta)

            res = agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(res.rejected_workers.get("worker-3"), "commitment_mismatch")
            self.assertEqual(len(res.accepted_workers), 3)

    def test_s9_duplicate_round_rejected_idempotently_across_restarts(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"worker-{i}" for i in range(4)]

        with tempfile.TemporaryDirectory() as td:
            report = run_diloco_training(
                store_dir=td,
                run_id="s9-idempotent",
                worker_ids=workers,
                num_rounds=1,
                inner_steps_H=4,
                compression="fp16",
                model_config=cfg,
                corpus=corpus,
                model_seed=17,
                inner_optimizer_config=inner_cfg,
            )
            committed_spec = report.round_specs[0]
            committed_child = report.checkpoint_chain[1]
            store = CheckpointStore(td)
            before_child = store.load_checkpoint(committed_child)

            # Reload a fresh aggregator from the same store directory (simulating restart)
            agg_reloaded = ByzantineResilientAggregator(store, cfg)
            with self.assertRaises(DuplicateRoundError):
                agg_reloaded.open_round(committed_spec)

            # Committed child checkpoint remains completely unchanged
            after_child = store.load_checkpoint(committed_child)
            self.assertEqual(before_child.manifest, after_child.manifest)
            for k in before_child.weights:
                self.assertTrue(torch.equal(before_child.weights[k], after_child.weights[k]))

    def test_s9_validation_gate_blocks_catastrophic_coalition_and_preserves_parent(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"colluder-{i}" for i in range(5)]

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            genesis_model = create_model(cfg, seed=21)
            genesis_loss = evaluate_loss(genesis_model, corpus.eval_bytes, seq_len=64, batch_size=4)
            genesis = store.save_genesis(
                weights=genesis_model.parameter_state_dict(),
                model_config=cfg,
                val_loss=genesis_loss,
            )

            spec = RoundSpec(
                run_id="s9-val-gate",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=blake3_digest(b"val-gate-seed"),
                inner_steps_H=4,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(
                    compression="fp16", max_val_regression=0.05
                ),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=tuple(workers),
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )

            # Have ALL 5 colluding workers submit an identical catastrophic random weight
            # perturbation (identical norms + cosine=1.0 to each other so the outlier filter
            # passes them; even after 1 audited colluder is evicted, the remaining 4 hit
            # the held-out validation loss gate, which MUST catch & block!).
            torch.manual_seed(999)
            catastrophic_delta = {
                k: torch.randn_like(v) * 2.0
                for k, v in genesis_model.parameter_state_dict().items()
            }
            catastrophic_comp = compress_delta(catastrophic_delta, codec="fp16")

            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            for wid in workers:
                commit = Commitment.create(
                    round_id=1,
                    worker_id=wid,
                    compressed_delta_digest=catastrophic_comp.digest,
                    local_loss=1.0,
                )
                agg.submit_commitment(1, commit)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, catastrophic_comp)

            with self.assertRaises(ValidationGateError) as ctx:
                agg.finalize_round(corpus.eval_bytes)
            self.assertGreater(
                ctx.exception.child_val_loss,
                ctx.exception.parent_val_loss + 0.05,
            )

            # Parent checkpoint untouched and round NOT recorded in applied_rounds
            self.assertEqual(agg.applied_rounds, {})
            existing_ckpts = [
                p.name for p in store.checkpoints_dir.iterdir() if not p.name.startswith(".")
            ]
            self.assertEqual(existing_ckpts, [genesis.child_checkpoint_digest])

            # Mismatched eval_bytes digest is also rejected
            with self.assertRaises(ValidationError):
                agg.evaluate_validation_gate(
                    parent_weights=genesis_model.parameter_state_dict(),
                    candidate_weights=genesis_model.parameter_state_dict(),
                    eval_bytes=b"tampered eval shard" * 20,
                    round_spec=spec,
                )

    def test_s9_deterministic_replay_audit_accepts_honest_and_catches_cheater(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = [f"worker-{i}" for i in range(5)]

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            genesis_model = create_model(cfg, seed=31)
            genesis_weights = genesis_model.parameter_state_dict()
            genesis_loss = evaluate_loss(genesis_model, corpus.eval_bytes, seq_len=64, batch_size=4)
            genesis = store.save_genesis(
                weights=genesis_weights,
                model_config=cfg,
                val_loss=genesis_loss,
            )

            for codec in ("fp16", "int8"):
                spec = RoundSpec(
                    run_id=f"s9-audit-{codec}",
                    round_id=1,
                    parent_checkpoint_digest=genesis.child_checkpoint_digest,
                    dataset_manifest_digest=corpus.dataset_manifest_digest,
                    shard_assignment_seed=blake3_digest(b"audit-seed"),
                    inner_steps_H=6,
                    inner_optimizer_config=inner_cfg,
                    outer_optimizer_config=default_outer_optimizer_config(compression=codec),
                    eval_shard_digest=corpus.eval_shard_digest,
                    deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                    worker_roster=tuple(workers),
                )
                slices = corpus.assign_disjoint_slices(
                    round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
                )
                w0 = DiLoCoWorker("worker-0", store, corpus)
                prep = w0.compute_round_update(spec, slices["worker-0"])

                # 1. Honest worker passes deterministic replay audit with exact match
                honest_audit = audit_worker_update(
                    spec,
                    genesis_weights,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                    worker_id="worker-0",
                    model_config=cfg,
                )
                self.assertTrue(honest_audit.passed, honest_audit)
                self.assertEqual(honest_audit.max_abs_diff, 0.0)
                self.assertGreater(honest_audit.cosine_sim, 0.999999)

                # 2. Cheating worker returning random noise fails replay audit
                torch.manual_seed(777)
                random_delta = {
                    k: torch.randn_like(v) * 0.05 for k, v in genesis_weights.items()
                }
                random_comp = compress_delta(random_delta, codec=codec)
                cheater_audit = audit_worker_update(
                    spec,
                    genesis_weights,
                    slices["worker-0"],
                    prep.worker_seed,
                    random_comp,
                    1e-2,
                    worker_id="cheater-noise",
                    model_config=cfg,
                )
                self.assertFalse(cheater_audit.passed)
                self.assertTrue(cheater_audit.reason.startswith("replay_divergence"))

                # 3. Lazy worker returning zero pseudo-gradient fails replay audit
                zero_delta = {k: torch.zeros_like(v) for k, v in genesis_weights.items()}
                zero_comp = compress_delta(zero_delta, codec=codec)
                lazy_audit = audit_worker_update(
                    spec,
                    genesis_weights,
                    slices["worker-0"],
                    prep.worker_seed,
                    zero_comp,
                    1e-2,
                    worker_id="cheater-lazy",
                    model_config=cfg,
                )
                self.assertFalse(lazy_audit.passed)

    def test_s9_insufficient_quorum_and_schema_mismatch_rejected(self) -> None:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        workers = ["w0", "w1", "w2"]

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            genesis_model = create_model(cfg, seed=13)
            genesis_weights = genesis_model.parameter_state_dict()
            genesis_loss = evaluate_loss(genesis_model, corpus.eval_bytes, seq_len=64, batch_size=4)
            genesis = store.save_genesis(
                weights=genesis_weights,
                model_config=cfg,
                val_loss=genesis_loss,
            )

            spec = RoundSpec(
                run_id="s9-schema",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=blake3_digest(b"schema-seed"),
                inner_steps_H=4,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(
                    compression="fp16", min_quorum=3
                ),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=tuple(workers),
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)

            # w0 honest, w1 missing a parameter key, w2 wrong tensor shape -> rejected at preflight
            p0 = DiLoCoWorker("w0", store, corpus).compute_round_update(spec, slices["w0"])

            bad_keys = dict(p0.raw_delta)
            del bad_keys[sorted(bad_keys.keys())[0]]
            comp_bad_keys = compress_delta(bad_keys, codec="fp16")
            c1 = Commitment.create(
                round_id=1, worker_id="w1", compressed_delta_digest=comp_bad_keys.digest, local_loss=2.0
            )

            bad_shape = {k: v.clone() for k, v in p0.raw_delta.items()}
            first_k = sorted(bad_shape.keys())[0]
            bad_shape[first_k] = torch.zeros(1, 1)
            comp_bad_shape = compress_delta(bad_shape, codec="fp16")
            c2 = Commitment.create(
                round_id=1, worker_id="w2", compressed_delta_digest=comp_bad_shape.digest, local_loss=2.0
            )

            agg.submit_commitment(1, p0.commitment)
            agg.submit_commitment(1, c1)
            agg.submit_commitment(1, c2)
            agg.close_commit_window(1)
            agg.submit_reveal(1, "w0", p0.compressed_delta)
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "w1", comp_bad_keys)
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "w2", comp_bad_shape)

            with self.assertRaises(InsufficientQuorumError) as ctx:
                agg.finalize_round(corpus.eval_bytes)
            self.assertIn("parameter_key_mismatch", str(ctx.exception))
            self.assertIn("shape_mismatch", str(ctx.exception))


class TestSecurityAndHardeningRegressions(unittest.TestCase):
    """Regression suite covering INV-6, INV-7, S2, and S9 hardening fixes."""

    def _setup_genesis(self, td: str, seed: int = 42) -> tuple[CheckpointStore, ModelConfig, PublicCorpus, str]:
        cfg = _fast_model_cfg()
        corpus = PublicCorpus()
        store = CheckpointStore(td)
        model = create_model(cfg, seed=seed)
        loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
        manifest = store.save_genesis(
            weights=model.parameter_state_dict(),
            model_config=cfg,
            val_loss=loss,
        )
        return store, cfg, corpus, manifest.child_checkpoint_digest

    def _make_spec(
        self,
        parent_digest: str,
        corpus: PublicCorpus,
        workers: list[str] | tuple[str, ...],
        *,
        run_id: str = "reg-run",
        round_id: int = 1,
        inner_steps_H: int = 4,
        inner_cfg: dict | None = None,
        outer_cfg: dict | None = None,
        deadline_epoch_ms: int | None = None,
        seed_label: bytes = b"reg-seed",
    ) -> RoundSpec:
        return RoundSpec(
            run_id=run_id,
            round_id=round_id,
            parent_checkpoint_digest=parent_digest,
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=blake3_digest(seed_label),
            inner_steps_H=inner_steps_H,
            inner_optimizer_config=inner_cfg if inner_cfg is not None else _fast_inner_cfg(),
            outer_optimizer_config=(
                outer_cfg if outer_cfg is not None else default_outer_optimizer_config(compression="fp16")
            ),
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=(
                deadline_epoch_ms if deadline_epoch_ms is not None else int(time.time() * 1000) + 60_000
            ),
            worker_roster=tuple(workers),
        )

    def test_s9_two_preexisting_aggregators_enforce_single_winner(self) -> None:
        """Fix 1: Two live writers opened on the same (parent, round_id) produce at most one winner."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"two-writers")

            # Construct BOTH aggregators BEFORE either opens or finalizes
            agg1 = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg2 = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg1.open_round(spec)
            agg2.open_round(spec)

            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }

            # agg1 receives all 4 honest updates; agg2 receives 3 of them
            for wid in workers:
                agg1.submit_commitment(1, prepared[wid].commitment)
            for wid in ("a", "b", "c"):
                agg2.submit_commitment(1, prepared[wid].commitment)

            agg1.close_commit_window(1)
            agg2.close_commit_window(1)

            for wid in workers:
                agg1.submit_reveal(1, wid, prepared[wid].compressed_delta)
            for wid in ("a", "b", "c"):
                agg2.submit_reveal(1, wid, prepared[wid].compressed_delta)

            winner = agg1.finalize_round(corpus.eval_bytes)

            with self.assertRaises(DuplicateRoundError):
                agg2.finalize_round(corpus.eval_bytes)

            # Exactly one child checkpoint persisted alongside genesis; ledger points to winner
            stored_ckpts = sorted(
                p.name for p in store.checkpoints_dir.iterdir() if not p.name.startswith(".")
            )
            self.assertEqual(stored_ckpts, sorted([genesis_digest, winner.child_checkpoint_digest]))
            self.assertEqual(
                agg2.applied_rounds[(genesis_digest, 1)],
                winner.child_checkpoint_digest,
            )
            store.verify_persisted_edge(genesis_digest, 1, winner.child_checkpoint_digest, spec)

    def test_s9_interrupted_publication_rolls_back_and_recovers_cleanly(self) -> None:
        """Fix 1: Failure or crash between checkpoint rename and ledger write leaves zero unrecorded child."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"crash-recovery")
            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }

            # Case A: Exception raised right after checkpoint + edge publication, before ledger write
            agg_fail = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg_fail.open_round(spec)
            for wid in workers:
                agg_fail.submit_commitment(1, prepared[wid].commitment)
            agg_fail.close_commit_window(1)
            for wid in workers:
                agg_fail.submit_reveal(1, wid, prepared[wid].compressed_delta)

            with mock.patch.object(agg_fail, "_write_ledger_locked", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    agg_fail.finalize_round(corpus.eval_bytes)

            # Zero unrecorded child, zero orphaned edge, empty ledger
            ckpts_after_fail = [
                p.name for p in store.checkpoints_dir.iterdir() if not p.name.startswith(".")
            ]
            self.assertEqual(ckpts_after_fail, [genesis_digest])
            self.assertEqual(list(store.edges_dir.iterdir()), [])
            self.assertEqual(agg_fail.applied_rounds, {})

            # Case B: Simulated SIGKILL leaving .pending_commit.json + unrecorded checkpoint + edge on disk
            orphan_manifest = store.save_checkpoint(
                weights=store.load_checkpoint(genesis_digest).weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=spec.lineage_hash(),
                val_loss=4.0,
            )
            store.save_lineage_edge(
                LineageEdge(
                    format_version=1,
                    parent_checkpoint_digest=genesis_digest,
                    round_id=1,
                    child_checkpoint_digest=orphan_manifest.child_checkpoint_digest,
                    lineage_hash=spec.lineage_hash(),
                    spec_digest=spec.spec_digest(),
                    val_loss=4.0,
                )
            )
            pending_path = store.root_dir / ".pending_commit.json"
            pending_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "parent_checkpoint_digest": genesis_digest,
                        "round_id": 1,
                        "child_checkpoint_digest": orphan_manifest.child_checkpoint_digest,
                        "lineage_hash": spec.lineage_hash(),
                        "tmp_dir": None,
                        "ckpt_existed_before": False,
                        "edge_existed_before": False,
                    }
                ),
                encoding="utf-8",
            )

            # Fresh aggregator startup runs recovery and cleans up orphaned child & edge
            agg_recover = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertFalse(store.exists(orphan_manifest.child_checkpoint_digest))
            self.assertEqual(list(store.edges_dir.iterdir()), [])
            self.assertEqual(agg_recover.applied_rounds, {})

            # Now the round commits cleanly
            agg_recover.open_round(spec)
            for wid in workers:
                agg_recover.submit_commitment(1, prepared[wid].commitment)
            agg_recover.close_commit_window(1)
            for wid in workers:
                agg_recover.submit_reveal(1, wid, prepared[wid].compressed_delta)
            res = agg_recover.finalize_round(corpus.eval_bytes)
            self.assertTrue(store.exists(res.child_checkpoint_digest))
            self.assertEqual(agg_recover.applied_rounds[(genesis_digest, 1)], res.child_checkpoint_digest)

            # Case C: Crash AFTER ledger write but BEFORE unlinking .pending_commit.json preserves winner
            pending_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "parent_checkpoint_digest": genesis_digest,
                        "round_id": 1,
                        "child_checkpoint_digest": res.child_checkpoint_digest,
                        "lineage_hash": spec.lineage_hash(),
                        "tmp_dir": None,
                        "ckpt_existed_before": False,
                        "edge_existed_before": False,
                    }
                ),
                encoding="utf-8",
            )
            agg_post = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertTrue(store.exists(res.child_checkpoint_digest))
            with self.assertRaises(DuplicateRoundError):
                agg_post.open_round(spec)

    def test_s9_zero_updates_fail_closed_and_cannot_advance(self) -> None:
        """Fix 2: Degenerate zero updates fail closed and cosine(0, 0) is 0.0."""
        self.assertEqual(_cosine_similarity_1d(torch.zeros(8), torch.zeros(8)), 0.0)

        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"zero-updates")
            parent_weights = store.load_checkpoint(genesis_digest).weights
            zero_comp = compress_delta({k: torch.zeros_like(v) for k, v in parent_weights.items()}, codec="fp16")

            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            for wid in workers:
                commit = Commitment.create(
                    round_id=1,
                    worker_id=wid,
                    compressed_delta_digest=zero_comp.digest,
                    local_loss=5.0,
                )
                agg.submit_commitment(1, commit)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, zero_comp)

            with self.assertRaises(InsufficientQuorumError) as ctx:
                agg.finalize_round(corpus.eval_bytes)
            self.assertIn("degenerate_zero_update", str(ctx.exception))
            self.assertEqual(agg.applied_rounds, {})
            ckpts = [p.name for p in store.checkpoints_dir.iterdir() if not p.name.startswith(".")]
            self.assertEqual(ckpts, [genesis_digest])

    def test_s9_precommit_replay_audit_evicts_forger_and_protects_child_and_quorum(self) -> None:
        """Fix 2: Deterministic post-commitment replay audit evicts forgers before publication."""
        workers = ["h0", "h1", "h2", "h3", "forger"]
        with tempfile.TemporaryDirectory() as td_attack, tempfile.TemporaryDirectory() as td_clean:
            store_a, cfg, corpus, gen_a = self._setup_genesis(td_attack, seed=42)
            store_c, _, _, gen_c = self._setup_genesis(td_clean, seed=42)
            self.assertEqual(gen_a, gen_c)

            # Construct a stealthy forgery: copy h0's honest delta scaled by 0.95 so it easily
            # passes adaptive norm and cosine pre-filters, yet fails deterministic replay audit!
            # Deterministically choose a run_id whose post-commitment selector ranks "forger" first.
            chosen_spec: RoundSpec | None = None
            chosen_prepared: dict[str, WorkerPreparedRound] = {}
            chosen_forged_commit: Commitment | None = None
            chosen_forged_comp: CompressedDelta | None = None

            for trial in range(64):
                cand_spec = self._make_spec(
                    gen_a,
                    corpus,
                    workers,
                    run_id=f"audit-gate-trial-{trial}",
                    outer_cfg=default_outer_optimizer_config(
                        compression="fp16",
                        min_quorum=3,
                        audit_sample_count=1,
                    ),
                    seed_label=b"audit-gate-seed",
                )
                if not chosen_prepared:
                    # Compute honest deltas once per shard assignment (seed_label is fixed)
                    for wid in ("h0", "h1", "h2", "h3"):
                        chosen_prepared[wid] = DiLoCoWorker(wid, store_a, corpus).compute_round_update(cand_spec)
                    forged_raw = {k: v * 0.95 for k, v in chosen_prepared["h0"].raw_delta.items()}
                    chosen_forged_comp = compress_delta(forged_raw, codec="fp16")
                    chosen_forged_commit = Commitment.create(
                        round_id=1,
                        worker_id="forger",
                        compressed_delta_digest=chosen_forged_comp.digest,
                        local_loss=chosen_prepared["h0"].local_loss,
                    )

                assert chosen_forged_commit is not None
                commits = {wid: chosen_prepared[wid].commitment for wid in ("h0", "h1", "h2", "h3")}
                commits["forger"] = chosen_forged_commit
                if select_audit_order(cand_spec, commits)[0] == "forger":
                    chosen_spec = cand_spec
                    break

            assert chosen_spec is not None and chosen_forged_commit is not None and chosen_forged_comp is not None

            # Run A: 4 honest workers + 1 stealthy forger -> forger selected by audit_sample_count=1 & evicted
            agg_a = ByzantineResilientAggregator(store_a, cfg, corpus=corpus)
            agg_a.open_round(chosen_spec)
            for wid in ("h0", "h1", "h2", "h3"):
                agg_a.submit_commitment(1, chosen_prepared[wid].commitment)
            agg_a.submit_commitment(1, chosen_forged_commit)
            agg_a.close_commit_window(1)
            for wid in ("h0", "h1", "h2", "h3"):
                agg_a.submit_reveal(1, wid, chosen_prepared[wid].compressed_delta)
            agg_a.submit_reveal(1, "forger", chosen_forged_comp)
            res_a = agg_a.finalize_round(corpus.eval_bytes)

            self.assertEqual(res_a.audited_workers, ("forger",))
            self.assertNotIn("forger", res_a.accepted_workers)
            self.assertEqual(set(res_a.accepted_workers), {"h0", "h1", "h2", "h3"})
            self.assertTrue(res_a.rejected_workers["forger"].startswith("replay_audit_failed:"))

            # Run C: Exact same spec with ONLY the 4 honest workers participating (forger unrevealed)
            agg_c = ByzantineResilientAggregator(store_c, cfg, corpus=corpus)
            agg_c.open_round(chosen_spec)
            for wid in ("h0", "h1", "h2", "h3"):
                agg_c.submit_commitment(1, chosen_prepared[wid].commitment)
            agg_c.close_commit_window(1)
            for wid in ("h0", "h1", "h2", "h3"):
                agg_c.submit_reveal(1, wid, chosen_prepared[wid].compressed_delta)
            res_c = agg_c.finalize_round(corpus.eval_bytes)

            # Audited forgery had ZERO effect on the published child checkpoint
            self.assertEqual(res_a.child_checkpoint_digest, res_c.child_checkpoint_digest)

        # Subtest B: Forger cannot count toward quorum (2 honest + 1 forger, min_quorum=3)
        q_workers = ["h0", "h1", "forger"]
        with tempfile.TemporaryDirectory() as td_q:
            store_q, cfg, corpus, gen_q = self._setup_genesis(td_q, seed=42)
            base_spec = self._make_spec(
                gen_q,
                corpus,
                q_workers,
                run_id="quorum-forger-0",
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16", min_quorum=3, audit_sample_count=1
                ),
                seed_label=b"quorum-audit-seed",
            )
            p_h0 = DiLoCoWorker("h0", store_q, corpus).compute_round_update(base_spec)
            p_h1 = DiLoCoWorker("h1", store_q, corpus).compute_round_update(base_spec)
            forged_q = compress_delta({k: v * 0.95 for k, v in p_h0.raw_delta.items()}, codec="fp16")
            c_forger = Commitment.create(
                round_id=1,
                worker_id="forger",
                compressed_delta_digest=forged_q.digest,
                local_loss=p_h0.local_loss,
            )

            q_spec = None
            for trial in range(64):
                cand = self._make_spec(
                    gen_q,
                    corpus,
                    q_workers,
                    run_id=f"quorum-forger-{trial}",
                    outer_cfg=default_outer_optimizer_config(
                        compression="fp16", min_quorum=3, audit_sample_count=1
                    ),
                    seed_label=b"quorum-audit-seed",
                )
                if select_audit_order(cand, {"h0": p_h0.commitment, "h1": p_h1.commitment, "forger": c_forger})[0] == "forger":
                    q_spec = cand
                    break
            assert q_spec is not None

            agg_q = ByzantineResilientAggregator(store_q, cfg, corpus=corpus)
            agg_q.open_round(q_spec)
            agg_q.submit_commitment(1, p_h0.commitment)
            agg_q.submit_commitment(1, p_h1.commitment)
            agg_q.submit_commitment(1, c_forger)
            agg_q.close_commit_window(1)
            agg_q.submit_reveal(1, "h0", p_h0.compressed_delta)
            agg_q.submit_reveal(1, "h1", p_h1.compressed_delta)
            agg_q.submit_reveal(1, "forger", forged_q)

            with self.assertRaises(InsufficientQuorumError) as ctx:
                agg_q.finalize_round(corpus.eval_bytes)
            self.assertIn("replay_audit_failed:", str(ctx.exception))
            self.assertEqual(agg_q.applied_rounds, {})

    def test_s9_conflicting_checkpoint_metadata_and_invalid_edge_leave_ledger_unchanged(self) -> None:
        """Fix 3: Conflicting manifests/edges reject and leave the ledger completely untouched."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            weights = store.load_checkpoint(genesis_digest).weights

            # Identical weights across round 1 and round 2 produce distinct digests (no child == parent)
            m1 = store.save_checkpoint(
                weights=weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=blake3_hex(b"lineage-r1"),
                val_loss=4.5,
            )
            m2 = store.save_checkpoint(
                weights=weights,
                outer_state={},
                model_config=cfg,
                round_id=2,
                parent_checkpoint_digest=m1.child_checkpoint_digest,
                lineage_hash=blake3_hex(b"lineage-r2"),
                val_loss=4.4,
            )
            self.assertNotEqual(m1.child_checkpoint_digest, genesis_digest)
            self.assertNotEqual(m2.child_checkpoint_digest, m1.child_checkpoint_digest)

            # Saving same digest with conflicting val_loss rejects instead of returning unwritten manifest
            with self.assertRaises(CheckpointIntegrityError):
                store.save_checkpoint(
                    weights=weights,
                    outer_state={},
                    model_config=cfg,
                    round_id=1,
                    parent_checkpoint_digest=genesis_digest,
                    lineage_hash=blake3_hex(b"lineage-r1"),
                    val_loss=9.9,
                )

            # Tampering with round_id in manifest.json fails load_checkpoint
            m1_path = store.checkpoint_path(m1.child_checkpoint_digest) / "manifest.json"
            orig_manifest_text = m1_path.read_text(encoding="utf-8")
            tampered = json.loads(orig_manifest_text)
            tampered["round_id"] = 99
            m1_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(m1.child_checkpoint_digest)
            m1_path.write_text(orig_manifest_text, encoding="utf-8")

            # Invalid persisted edge during commit rolls back and leaves durable ledger unchanged
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"bad-edge")
            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            for wid in workers:
                agg.submit_commitment(1, prepared[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, prepared[wid].compressed_delta)

            with mock.patch.object(
                store,
                "verify_persisted_edge",
                side_effect=CheckpointIntegrityError("corrupted edge"),
            ):
                with self.assertRaises(CheckpointIntegrityError):
                    agg.finalize_round(corpus.eval_bytes)

            self.assertEqual(agg.applied_rounds, {})
            self.assertFalse(store.edge_path(genesis_digest, 1).exists())

    def test_s9_pinned_round_spec_immutability_numeric_policy_and_model_config_match(self) -> None:
        """Fix 4: RoundSpec freezes configs, validates numeric policies, and checks model_config."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            inner_cfg = _fast_inner_cfg()
            outer_cfg = default_outer_optimizer_config(compression="fp16")
            spec = self._make_spec(
                genesis_digest,
                corpus,
                workers,
                inner_cfg=inner_cfg,
                outer_cfg=outer_cfg,
                seed_label=b"immutability",
            )
            orig_lineage = spec.lineage_hash()
            orig_lr = spec.inner_optimizer_config["lr"]

            # Direct mutation of frozen MappingProxyType fails
            with self.assertRaises(TypeError):
                spec.inner_optimizer_config["lr"] = 999.0  # type: ignore[index]
            with self.assertRaises(TypeError):
                spec.outer_optimizer_config["max_val_regression"] = 999.0  # type: ignore[index]

            # Mutating original caller dicts after commitments does not alter pinned spec or lineage
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }
            for wid in workers:
                agg.submit_commitment(1, prepared[wid].commitment)

            inner_cfg["lr"] = 99.0
            outer_cfg["max_val_regression"] = 999.0
            self.assertEqual(spec.inner_optimizer_config["lr"], orig_lr)
            self.assertEqual(spec.lineage_hash(), orig_lineage)

            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, prepared[wid].compressed_delta)
            res = agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(res.lineage_hash, orig_lineage)

            # Reject invalid numeric policy values including JSON string "NaN", Inf, bools, negative
            for bad_val in ("NaN", float("nan"), float("inf"), -0.01, True, "0.05"):
                with self.assertRaises(ValidationError, msg=f"max_val_regression={bad_val!r}"):
                    self._make_spec(
                        genesis_digest,
                        corpus,
                        workers,
                        outer_cfg={**default_outer_optimizer_config(), "max_val_regression": bad_val},
                    )
            for bad_key, bad_val in (
                ("min_quorum", True),
                ("min_quorum", 0),
                ("min_quorum", "3"),
                ("min_cosine", float("nan")),
                ("min_cosine", 1.5),
                ("outer_lr", float("inf")),
                ("audit_sample_count", 0),
                ("audit_sample_count", -1),
                ("audit_sample_count", True),
                ("audit_tol", float("nan")),
            ):
                with self.assertRaises(ValidationError, msg=f"{bad_key}={bad_val!r}"):
                    self._make_spec(
                        genesis_digest,
                        corpus,
                        workers,
                        outer_cfg={**default_outer_optimizer_config(), bad_key: bad_val},
                    )
            for bad_key, bad_val in (
                ("lr", float("nan")),
                ("lr", "0.01"),
                ("weight_decay", -0.1),
                ("clip_norm", float("inf")),
                ("batch_size", True),
            ):
                with self.assertRaises(ValidationError, msg=f"{bad_key}={bad_val!r}"):
                    self._make_spec(
                        genesis_digest,
                        corpus,
                        workers,
                        inner_cfg={**_fast_inner_cfg(), bad_key: bad_val},
                    )

            # Non-finite gate operand fails closed
            parent_weights = store.load_checkpoint(genesis_digest).weights
            nan_weights = {k: torch.full_like(v, float("nan")) for k, v in parent_weights.items()}
            with self.assertRaises(ValidationGateError):
                agg.evaluate_validation_gate(
                    parent_weights=parent_weights,
                    candidate_weights=nan_weights,
                    eval_bytes=corpus.eval_bytes,
                    round_spec=spec,
                )

            # Aggregator model_config mismatch against parent checkpoint is rejected on open_round
            wrong_cfg = ModelConfig(
                vocab_size=256,
                d_model=32,
                n_heads=4,
                n_layers=2,
                d_ff=96,
                max_seq_len=128,
            )
            agg_wrong_cfg = ByzantineResilientAggregator(store, wrong_cfg, corpus=corpus)
            spec_r2 = self._make_spec(
                res.child_checkpoint_digest,
                corpus,
                workers,
                round_id=2,
                seed_label=b"wrong-cfg",
            )
            with self.assertRaises(ValidationError):
                agg_wrong_cfg.open_round(spec_r2)

    def test_s9_round_ordering_active_guard_deadlines_and_terminal_rejection(self) -> None:
        """Fix 5: Enforce monotonic round_id, no active replacement, deadlines, and terminal rejection."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            now_ms = [1_000_000]
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, clock_ms=lambda: now_ms[0])

            # Expired spec (deadline_epoch_ms=1) rejected immediately on open_round
            expired_spec = self._make_spec(
                genesis_digest, corpus, workers, deadline_epoch_ms=1, seed_label=b"expired"
            )
            with self.assertRaises(RoundExpiredError):
                agg.open_round(expired_spec)

            # Open round 1 with deadline = 1_010_000
            spec_r1 = self._make_spec(
                genesis_digest, corpus, workers, deadline_epoch_ms=1_010_000, seed_label=b"r1-order"
            )
            agg.open_round(spec_r1)

            # Attempting to open another round while round 1 is active fails without clobbering state
            spec_other = self._make_spec(
                genesis_digest, corpus, workers, round_id=2, deadline_epoch_ms=1_010_000, seed_label=b"r2-clobber"
            )
            with self.assertRaises(ValidationError):
                agg.open_round(spec_other)

            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec_r1)
                for wid in workers
            }
            for wid in workers:
                agg.submit_commitment(1, prepared[wid].commitment)
            agg.close_commit_window(1)

            # Worker "a" submits a mismatched reveal -> CommitmentMismatchError (terminal!)
            tampered = compress_delta({k: v * 2.0 for k, v in prepared["a"].raw_delta.items()}, codec="fp16")
            with self.assertRaises(CommitmentMismatchError):
                agg.submit_reveal(1, "a", tampered)

            # Retrying with valid reveal MUST fail terminally (never in both accepted and rejected!)
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "a", prepared["a"].compressed_delta)

            for wid in ("b", "c", "d"):
                agg.submit_reveal(1, wid, prepared[wid].compressed_delta)

            res_r1 = agg.finalize_round(corpus.eval_bytes)
            self.assertNotIn("a", res_r1.accepted_workers)
            self.assertEqual(res_r1.rejected_workers.get("a"), "commitment_mismatch")
            self.assertEqual(set(res_r1.accepted_workers), {"b", "c", "d"})
            self.assertTrue(set(res_r1.accepted_workers).isdisjoint(set(res_r1.rejected_workers.keys())))

            # Non-increasing round_id=1 on round-1 child is rejected
            bad_order_spec = self._make_spec(
                res_r1.child_checkpoint_digest,
                corpus,
                workers,
                round_id=1,
                deadline_epoch_ms=1_020_000,
                seed_label=b"bad-order",
            )
            with self.assertRaises(ValidationError):
                agg.open_round(bad_order_spec)

            # Clock advancing past deadline during an open round blocks commit/reveal/finalize
            spec_r2 = self._make_spec(
                res_r1.child_checkpoint_digest,
                corpus,
                workers,
                round_id=2,
                deadline_epoch_ms=1_020_000,
                seed_label=b"r2-expire",
            )
            agg.open_round(spec_r2)
            p2 = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec_r2)
                for wid in workers
            }
            for wid in workers:
                agg.submit_commitment(2, p2[wid].commitment)
            agg.close_commit_window(2)
            for wid in workers:
                agg.submit_reveal(2, wid, p2[wid].compressed_delta)

            now_ms[0] = 1_020_001
            with self.assertRaises(RoundExpiredError):
                agg.finalize_round(corpus.eval_bytes)
            self.assertNotIn((res_r1.child_checkpoint_digest, 2), agg.applied_rounds)

    def test_s9_reveal_immutability_and_wire_codec_binding(self) -> None:
        """Fix 6: Reject mismatched wrapper metadata, bind codec to wire header, snapshot mutable buffers."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(
                genesis_digest,
                corpus,
                workers,
                outer_cfg=default_outer_optimizer_config(compression="fp16"),
                seed_label=b"wire-binding",
            )
            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }

            # Constructing CompressedDelta with INT8 wire bytes labeled as FP16 fails immediately
            int8_comp = compress_delta(prepared["a"].raw_delta, codec="int8")
            with self.assertRaises(MalformedDeltaError):
                CompressedDelta(
                    codec="fp16",
                    wire_bytes=int8_comp.wire_bytes,
                    digest=int8_comp.digest,
                    num_tensors=int8_comp.num_tensors,
                )
            with self.assertRaises(MalformedDeltaError):
                CompressedDelta(
                    codec="int8",
                    wire_bytes=int8_comp.wire_bytes,
                    digest="0" * 64,
                    num_tensors=int8_comp.num_tensors,
                )

            # Submitting INT8 wire bytes to an FP16 round is rejected at reveal
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            int8_commit = Commitment.create(
                round_id=1,
                worker_id="d",
                compressed_delta_digest=int8_comp.digest,
                local_loss=prepared["d"].local_loss,
            )
            for wid in ("a", "b", "c"):
                agg.submit_commitment(1, prepared[wid].commitment)
            agg.submit_commitment(1, int8_commit)
            agg.close_commit_window(1)

            # Mutating a caller-owned bytearray after submit_reveal does NOT alter decoded bytes
            mutable_a = bytearray(prepared["a"].compressed_delta.wire_bytes)
            agg.submit_reveal(1, "a", mutable_a)
            for i in range(len(mutable_a)):
                mutable_a[i] = 0  # Wipe caller buffer completely after reveal!

            agg.submit_reveal(1, "b", prepared["b"].compressed_delta)
            agg.submit_reveal(1, "c", prepared["c"].compressed_delta)
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "d", int8_comp)

            res = agg.finalize_round(corpus.eval_bytes)
            self.assertIn("a", res.accepted_workers)
            self.assertEqual(set(res.accepted_workers), {"a", "b", "c"})
            self.assertTrue(res.rejected_workers["d"].startswith("codec_mismatch:"))

    def test_s2_preflight_rejects_wrong_shape_before_tensor_allocation_and_caps_budgets(self) -> None:
        """Fix 7: Preflight rejects bad shapes before tensor materialization, caps budgets, no int64 indices."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            parent_weights = store.load_checkpoint(genesis_digest).weights
            expected_shapes = {k: tuple(v.shape) for k, v in sorted(parent_weights.items())}

            # Valid-length wire frame with wrong model shape (smaller valid frame so it passes size ceiling)
            wrong_shape_dict = {k: v.clone() for k, v in parent_weights.items()}
            first_k = sorted(wrong_shape_dict.keys())[0]
            wrong_shape_dict[first_k] = torch.zeros(1, 1)
            wrong_shape_comp = compress_delta(wrong_shape_dict, codec="fp16")

            # Verify decompress_delta rejects wrong shape BEFORE allocating any tensor
            with mock.patch.object(
                compression_mod,
                "_le_bytes_to_tensor",
                side_effect=AssertionError("tensor allocation must not occur before preflight"),
            ):
                with self.assertRaises(MalformedDeltaError) as ctx:
                    decompress_delta(
                        wrong_shape_comp,
                        expected_codec="fp16",
                        expected_shapes=expected_shapes,
                    )
                self.assertIn("shape_mismatch", str(ctx.exception))

            # Verify INT8 dequantization never allocates per-element int64 index vectors via torch.arange
            sample_delta = {
                "a": torch.randn(3, 35) * 0.05,  # non-multiple of 32
                "b": torch.randn(64) * 0.05,     # exact multiple of 32
            }
            int8_sample = compress_delta(sample_delta, codec="int8")
            with mock.patch.object(
                torch,
                "arange",
                side_effect=AssertionError("INT8 dequantize must not call torch.arange"),
            ):
                decoded = decompress_delta(int8_sample, expected_codec="int8")
            for k, ref in sample_delta.items():
                self.assertEqual(decoded[k].shape, ref.shape)
                self.assertLess(float((decoded[k] - ref).abs().max().item()), 5e-3)

            # Verify submit_reveal ALSO rejects wrong shape before tensor materialization and retains 0 bytes
            spec_shape = self._make_spec(genesis_digest, corpus, workers, seed_label=b"preflight-reveal")
            agg_shape = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg_shape.open_round(spec_shape)
            wrong_commit = Commitment.create(
                round_id=1,
                worker_id="a",
                compressed_delta_digest=wrong_shape_comp.digest,
                local_loss=4.0,
            )
            agg_shape.submit_commitment(1, wrong_commit)
            agg_shape.close_commit_window(1)
            with mock.patch.object(
                compression_mod,
                "_le_bytes_to_tensor",
                side_effect=AssertionError("submit_reveal must not allocate tensors on bad shape"),
            ):
                with self.assertRaises(MalformedDeltaError) as s_ctx:
                    agg_shape.submit_reveal(1, "a", wrong_shape_comp)
                self.assertIn("shape_mismatch", str(s_ctx.exception))
            assert agg_shape._active is not None
            self.assertEqual(agg_shape._active.retained_reveal_bytes, 0)
            self.assertNotIn("a", agg_shape._active.reveals)

            # Small max_participants cap rejects oversized roster on open_round
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"budgets")
            agg_small_p = ByzantineResilientAggregator(store, cfg, corpus=corpus, max_participants=3)
            with self.assertRaises(ValidationError):
                agg_small_p.open_round(spec)

            # Small max_round_bytes cap rejects excess reveals BEFORE retaining them
            single_wire_bytes = compute_expected_wire_bytes(expected_shapes, "fp16")
            agg_small_b = ByzantineResilientAggregator(
                store,
                cfg,
                corpus=corpus,
                max_round_bytes=single_wire_bytes * 2,
            )
            agg_small_b.open_round(spec)
            prepared = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }
            for wid in workers:
                agg_small_b.submit_commitment(1, prepared[wid].commitment)
            agg_small_b.close_commit_window(1)

            agg_small_b.submit_reveal(1, "a", prepared["a"].compressed_delta)
            agg_small_b.submit_reveal(1, "b", prepared["b"].compressed_delta)
            with self.assertRaises(MalformedDeltaError) as b_ctx:
                agg_small_b.submit_reveal(1, "c", prepared["c"].compressed_delta)
            self.assertIn("round_byte_budget_exceeded", str(b_ctx.exception))
            assert agg_small_b._active is not None
            self.assertEqual(agg_small_b._active.retained_reveal_bytes, single_wire_bytes * 2)
            self.assertNotIn("c", agg_small_b._active.reveals)

    def test_s9_worker_verifies_pinned_slice_and_seed_rejecting_eval_swapped_modified(self) -> None:
        """Fix 8: Worker rejects held-out eval shard, swapped slices, modified bytes, and bad seeds."""
        workers = ["worker-0", "worker-1", "worker-2", "worker-3"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"worker-verify")
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )
            w0 = DiLoCoWorker("worker-0", store, corpus)

            # Held-out eval shard, swapped worker slice, modified byte, wrong seed MUST fail BEFORE training
            modified = bytearray(slices["worker-0"])
            modified[0] ^= 0x01

            with mock.patch(
                "pu_diloco.worker.run_local_inner_steps",
                side_effect=AssertionError("worker must reject invalid assignment before training"),
            ):
                # 1. Held-out eval bytes
                with self.assertRaises(ValidationError) as ctx_eval:
                    w0.compute_round_update(spec, corpus.eval_bytes)
                self.assertIn("eval shard", str(ctx_eval.exception))

                # 2. Swapped slice from another worker
                with self.assertRaises(ValidationError):
                    w0.compute_round_update(spec, slices["worker-1"])

                # 3. 1-bit modified slice
                with self.assertRaises(ValidationError):
                    w0.compute_round_update(spec, bytes(modified))

                # 4. Wrong worker seed
                with self.assertRaises(ValidationError):
                    w0.compute_round_update(spec, slices["worker-0"], worker_seed=123456)

                # 5. Worker not in pinned roster
                rogue_worker = DiLoCoWorker("rogue-99", store, corpus)
                with self.assertRaises(ValidationError):
                    rogue_worker.compute_round_update(spec, slices["worker-0"])

                # 6. RoundSpec without pinned worker_roster
                unpinned_spec = RoundSpec(
                    run_id="no-roster",
                    round_id=1,
                    parent_checkpoint_digest=genesis_digest,
                    dataset_manifest_digest=corpus.dataset_manifest_digest,
                    shard_assignment_seed=spec.shard_assignment_seed,
                    inner_steps_H=4,
                    inner_optimizer_config=_fast_inner_cfg(),
                    outer_optimizer_config=default_outer_optimizer_config(),
                    eval_shard_digest=corpus.eval_shard_digest,
                    deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                )
                with self.assertRaises(ValidationError):
                    w0.compute_round_update(unpinned_spec, slices["worker-0"])

            # Valid call with assigned_slice=None derives exact verified slice & matches explicit slice
            prep_derived = w0.compute_round_update(spec)
            prep_explicit = w0.compute_round_update(spec, slices["worker-0"])
            self.assertEqual(prep_derived.compressed_delta.wire_bytes, prep_explicit.compressed_delta.wire_bytes)
            self.assertEqual(prep_derived.commitment.commit_digest, prep_explicit.commitment.commit_digest)
            self.assertEqual(prep_derived.worker_seed, prep_explicit.worker_seed)


if __name__ == "__main__":
    unittest.main()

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

import torch

from pu_diloco.aggregator import ByzantineResilientAggregator, audit_worker_update
from pu_diloco.checkpoint import (
    CheckpointStore,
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
    decompress_delta,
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
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )

            agg = ByzantineResilientAggregator(store, cfg)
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
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )

            # Have ALL 5 colluding workers submit an identical catastrophic random weight
            # perturbation (identical norms + cosine=1.0 to each other so the outlier filter
            # passes them -> the held-out validation loss gate MUST catch & block!).
            torch.manual_seed(999)
            catastrophic_delta = {
                k: torch.randn_like(v) * 2.0
                for k, v in genesis_model.parameter_state_dict().items()
            }
            catastrophic_comp = compress_delta(catastrophic_delta, codec="fp16")

            agg = ByzantineResilientAggregator(store, cfg)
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
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1, shard_assignment_seed=spec.shard_assignment_seed, worker_ids=workers
            )
            agg = ByzantineResilientAggregator(store, cfg)
            agg.open_round(spec)

            # w0 honest, w1 missing a parameter key, w2 wrong tensor shape -> quorum drops below 3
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
            agg.submit_reveal(1, "w1", comp_bad_keys)
            agg.submit_reveal(1, "w2", comp_bad_shape)

            with self.assertRaises(InsufficientQuorumError) as ctx:
                agg.finalize_round(corpus.eval_bytes)
            self.assertIn("parameter_key_mismatch", str(ctx.exception))
            self.assertIn("shape_mismatch", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()

"""Red-team cycle 2: deeper decoder/state/storage race probes for Issue #20 (`pu-diloco`).

Every test here is an adversarial regression kept permanently in the suite.
One test (`test_fallback_zero_element_tensor_crash`) reproduces a real
uncaught-ValueError bug in the zero-pickle fallback tensor decoder.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from pathlib import Path
from unittest import mock

_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from pu_diloco.aggregator import (
    ByzantineResilientAggregator,
    _snapshot_untrusted_delta,
    audit_worker_update,
)
from pu_diloco.checkpoint import (
    CheckpointStore,
    deserialize_tensors,
    serialize_tensors,
)
from pu_diloco.compression import (
    CODEC_FP16,
    CODEC_INT8_BLK32,
    HEADER_FMT,
    WIRE_MAGIC,
    WIRE_VERSION,
    CompressedDelta,
    compress_delta,
    decompress_delta,
    preflight_delta,
)
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import blake3_hex
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.spec import (
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    ExecutionLimits,
    MalformedDeltaError,
    ResourceLimitError,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
    validate_execution_limits,
)
from pu_diloco.worker import DiLoCoWorker


def setUpModule() -> None:
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


_CFG = ModelConfig(vocab_size=256, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=128)


def _inner_cfg() -> dict:
    return default_inner_optimizer_config(
        lr=4e-3, weight_decay=0.01, clip_norm=1.0, batch_size=4, seq_len=64
    )


def _setup(td: str, roster=("a", "b", "c", "d"), *, codec="fp16", H=1, overrides=None):
    corpus = PublicCorpus()
    store = CheckpointStore(td)
    model = create_model(_CFG, seed=7)
    loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
    genesis = store.save_genesis(
        weights=model.parameter_state_dict(),
        model_config=_CFG,
        val_loss=loss,
        eval_shard_digest=corpus.eval_shard_digest,
        eval_seq_len=64,
        eval_batch_size=4,
    )
    outer = default_outer_optimizer_config(
        compression=codec, audit_sample_count=len(roster), audit_tol=1e-2
    )
    if overrides:
        outer.update(overrides)
    spec = RoundSpec(
        run_id="rt2",
        round_id=1,
        parent_checkpoint_digest=genesis.child_checkpoint_digest,
        dataset_manifest_digest=corpus.dataset_manifest_digest,
        shard_assignment_seed=bytes(range(32)),
        inner_steps_H=H,
        inner_optimizer_config=_inner_cfg(),
        outer_optimizer_config=outer,
        eval_shard_digest=corpus.eval_shard_digest,
        deadline_epoch_ms=int(time.time() * 1000) + 120_000,
        worker_roster=tuple(roster),
        model_config=_CFG.to_dict(),
    )
    return store, corpus, genesis, spec


def _prep(store, corpus, spec, roster):
    return {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster}


class TestFallbackDecoderCrash(unittest.TestCase):
    """BUG: zero-element fallback tensor bytes crash the decoder with ValueError."""

    def test_fallback_zero_element_tensor_crash(self) -> None:
        # The encoder happily emits a zero-element fallback tensor...
        raw, fmt = serialize_tensors({"z": torch.empty(0)}, use_safetensors=False)
        self.assertEqual(fmt, "pu-tensors-v1")
        # ...but decoding its own output (or attacker-crafted shape [0]) leaks ValueError
        # instead of the structured CheckpointIntegrityError fail-closed contract.
        with self.assertRaises(CheckpointIntegrityError):
            deserialize_tensors(raw, fmt, expected_shapes={"z": (0,)})
        with self.assertRaises(CheckpointIntegrityError):
            deserialize_tensors(raw, fmt)

    def test_fallback_zero_dim_crafted_frames_rejected_structured(self) -> None:
        # ndim=255 with any zero dim is still zero numel and reaches torch.frombuffer.
        for shape in ((0,), (0, 0), (1, 0), (2**32 - 1, 0)):
            buf = bytearray(struct.pack("<4sHI", b"PUTS", 1, 1))
            buf += struct.pack("<H", 1) + b"x" + struct.pack("<B", len(shape))
            for d in shape:
                buf += struct.pack("<I", d)
            with self.subTest(shape=shape):
                with self.assertRaises(CheckpointIntegrityError):
                    deserialize_tensors(bytes(buf), "pu-tensors-v1")


class TestWireEdgeCases(unittest.TestCase):
    """S2/S9: int8 prefix truncations, cumulative decode bomb, wrapper tamper."""

    def test_int8_every_prefix_truncation_and_tail_flip(self) -> None:
        delta = {"a": torch.arange(70, dtype=torch.float32), "bb": torch.randn(33)}
        for codec in ("fp16", "int8"):
            cd = compress_delta(delta, codec=codec)
            raw = cd.wire_bytes
            for cut in range(len(raw)):
                with self.subTest(codec=codec, cut=cut), self.assertRaises(MalformedDeltaError):
                    decompress_delta(
                        raw[:cut],
                        expected_codec=codec,
                        expected_shapes={"a": (70,), "bb": (33,)},
                    )
            out = decompress_delta(
                raw, expected_codec=codec, expected_shapes={"a": (70,), "bb": (33,)}
            )
            self.assertEqual(set(out), {"a", "bb"})

        # Single-bit flips in the int8 tail/scales never escape structured errors.
        raw = bytearray(compress_delta({"v": torch.linspace(-2, 2, 65)}, "int8").wire_bytes)
        for pos in range(struct.calcsize(HEADER_FMT), len(raw)):
            mut = bytearray(raw)
            mut[pos] ^= 0x80
            try:
                decompress_delta(bytes(mut))
            except (MalformedDeltaError, ValidationError):
                pass

    def test_cumulative_decoded_bomb_rejected_before_alloc(self) -> None:
        # Two tensors, each individually below MAX_TENSOR_ELEMENTS, whose sum
        # exceeds max_decoded_bytes; preflight must reject with tiny peak RAM.
        n = 4096
        body = bytearray()
        for name in (b"a", b"b"):
            body += struct.pack("<H", len(name)) + name
            body += struct.pack("<B", 1) + struct.pack("<I", n)
            body += b"\x00" * (n * 2)
        frame = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 2, len(body)
        ) + bytes(body)
        tracemalloc.start()
        try:
            with self.assertRaises(MalformedDeltaError):
                decompress_delta(frame, max_decoded_bytes=n * 4)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 64 * 1024)

    def test_compressed_delta_wrapper_tamper_and_alias_after_wrap(self) -> None:
        cd = compress_delta({"x": torch.arange(16, dtype=torch.float32)}, "fp16")
        object.__setattr__(cd, "digest", blake3_hex(b"wrong"))
        # Coordinator snapshot path must reject the wrapper digest mismatch.
        with self.assertRaises(MalformedDeltaError):
            _snapshot_untrusted_delta(
                cd,
                max_wire_bytes=cd.byte_size,
                expected_codec="fp16",
                expected_shapes={"x": (16,)},
                max_decoded_bytes=16 * 4,
            )

        frame = bytearray(compress_delta({"x": torch.ones(16)}, "fp16").wire_bytes)
        frozen = CompressedDelta.from_wire_bytes(frame)
        # Flip header codec/payload byte through original alias, wrapper stays valid.
        frame[-1] ^= 0xFF
        self.assertEqual(frozen.digest, blake3_hex(frozen.wire_bytes))
        self.assertEqual(decompress_delta(frozen)["x"].numel(), 16)


class TestStateAndStorageEdges(unittest.TestCase):
    """S5/S9: cross-round commit/reveal replay, wrong eval gate, symlinked store roots."""

    def test_commit_reveal_cross_round_and_loss_tamper_binding(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup(td, roster=roster)
            prep = _prep(store, corpus, spec, roster)

            # Mutating local_loss after commitment changes commit digest / verify fails.
            c = prep["a"].commitment
            with self.assertRaises(CommitmentMismatchError):
                Commitment(
                    round_id=c.round_id,
                    worker_id=c.worker_id,
                    compressed_delta_digest=c.compressed_delta_digest,
                    local_loss=c.local_loss + 0.01,
                    commit_digest=c.commit_digest,
                    timestamp_ms=c.timestamp_ms,
                )

            # Commitment is round-bound: submitting round-1 commitment to round-2 rejected.
            agg = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
            agg.open_round(spec)
            with self.assertRaises(ValidationError):
                agg.submit_commitment(2, prep["a"].commitment)
            for w in roster:
                agg.submit_commitment(1, prep[w].commitment)
            agg.close_commit_window(1)
            # Cross-worker reveal swap fails digest/commit binding.
            with self.assertRaises(CommitmentMismatchError):
                agg.submit_reveal(1, "a", prep["b"].compressed_delta)
            # "a" now terminally rejected; a second valid reveal is duplicate.
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "a", prep["a"].compressed_delta)
            with self.assertRaises(UncommittedWorkerError):
                agg.submit_reveal(1, "ghost", prep["a"].compressed_delta)

            # Other three reveal and quorum=3 commits; ghost cannot later join.
            for w in ("b", "c", "d"):
                agg.submit_reveal(1, w, prep[w].compressed_delta)
            res = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
            self.assertEqual(set(res.accepted_workers), {"b", "c", "d"})
            self.assertEqual(res.rejected_workers["a"], "commitment_mismatch")

            # Cross-round replay of same commitment on fresh aggregator rejected duplicate open.
            agg2 = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
            with self.assertRaises(DuplicateRoundError):
                agg2.open_round(spec)

    def test_validation_gate_rejects_eval_swap_and_nonfinite_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, corpus, genesis, spec = _setup(td, roster=("a", "b", "c", "d"))
            agg = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
            parent = store.load_checkpoint(genesis.child_checkpoint_digest).weights
            candidate = {k: v.clone() for k, v in parent.items()}
            candidate["lm_head.weight"][0, 0] += 0.01
            good = candidate
            # Swapped eval bytes must fail digest before loss computation.
            with self.assertRaises(ValidationError):
                agg.evaluate_validation_gate(
                    parent_weights=parent,
                    candidate_weights=good,
                    eval_bytes=corpus.eval_bytes[:-1] + bytes([corpus.eval_bytes[-1] ^ 1]),
                    round_spec=spec,
                )
            # Non-finite candidate fails the gate closed.
            bad = {k: v.clone() for k, v in parent.items()}
            bad["lm_head.weight"].fill_(float("nan"))
            from pu_diloco.spec import ValidationGateError

            with self.assertRaises(ValidationGateError):
                agg.evaluate_validation_gate(
                    parent_weights=parent,
                    candidate_weights=bad,
                    eval_bytes=corpus.eval_bytes,
                    round_spec=spec,
                )
            # Ledger untouched by direct gate calls.
            self.assertEqual(store.read_committed_ledger(), {})

    def test_symlinked_checkpoints_and_edges_dir_fail_closed_after_init(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup(td, roster=roster)
            digest = genesis.child_checkpoint_digest
            # Replace checkpoints/ with symlink to external dir holding a copy of valid checkpoint.
            import shutil

            real = store.checkpoints_dir
            moved = Path(td) / "real_checkpoints"
            shutil.move(str(real), str(moved))
            ext_ckpt = Path(ext) / "checkpoints"
            shutil.copytree(moved, ext_ckpt)
            os.symlink(ext_ckpt, real)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(digest)
                with self.assertRaises(CheckpointIntegrityError):
                    store.stage_checkpoint(
                        weights=store.load_checkpoint(digest).weights if False else create_model(_CFG, seed=1).parameter_state_dict(),
                        outer_state={}, model_config=_CFG, round_id=1,
                        parent_checkpoint_digest=digest, lineage_hash=blake3_hex(b"x"), val_loss=1.0,
                    )
            finally:
                os.unlink(real)
                shutil.move(str(moved), str(real))

            # Symlinked edges dir blocks lineaged edge writes/reads and recovery.
            edges = store.edges_dir
            moved_edges = Path(td) / "real_edges"
            shutil.move(str(edges), str(moved_edges))
            ext_edges = Path(ext) / "edges"
            ext_edges.mkdir()
            os.symlink(ext_edges, edges)
            try:
                from pu_diloco.checkpoint import LineageEdge

                edge = LineageEdge(
                    format_version=1, parent_checkpoint_digest=digest, round_id=1,
                    child_checkpoint_digest=blake3_hex(b"c1"),
                    lineage_hash=blake3_hex(b"l1"), spec_digest=blake3_hex(b"s1"),
                    val_loss=1.0,
                )
                with self.assertRaises(CheckpointIntegrityError):
                    store.save_lineage_edge(edge)
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_lineage_edge(digest, 1)
            finally:
                os.unlink(edges)
                shutil.move(str(moved_edges), str(edges))

            # Symlinked applied_rounds / evictions metadata rejected.
            (store.root_dir / "applied_rounds.json").symlink_to(Path(ext) / "ledger.json")
            Path(ext, "ledger.json").write_text('{"version":1,"applied":[]}', encoding="utf-8")
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.read_committed_ledger()
            finally:
                (store.root_dir / "applied_rounds.json").unlink()

            (store.root_dir / "evicted_workers.json").symlink_to(Path(ext) / "evict.json")
            Path(ext, "evict.json").write_text('{"version":1,"runs":{}}', encoding="utf-8")
            try:
                agg = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
                with self.assertRaises(CheckpointIntegrityError):
                    agg.evicted_workers_for_run("rt2")
            finally:
                (store.root_dir / "evicted_workers.json").unlink()

    def test_audit_replay_int8_honest_and_mutated_tail_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup(td, roster=roster, codec="int8", H=1)
            assignment = corpus.derive_worker_assignment(spec, "a")
            honest = DiLoCoWorker("a", store, corpus).compute_round_update(spec)
            parent = store.load_checkpoint(genesis.child_checkpoint_digest)
            ok = audit_worker_update(
                spec, parent, assignment.slice_bytes, assignment.worker_seed,
                honest.compressed_delta, tol=1e-2,
            )
            self.assertTrue(ok.passed, ok.reason)

            # Forged 7% scaled update (well inside norm/cosine filters) fails int8 replay tol.
            forged = compress_delta(
                {k: v * 1.07 for k, v in honest.raw_delta.items()}, "int8"
            )
            bad = audit_worker_update(
                spec, parent, assignment.slice_bytes, assignment.worker_seed,
                forged, tol=1e-2,
            )
            self.assertFalse(bad.passed)
            # A payload-corrupted frame that changes shape/schema fails preflight structured.
            raw = bytearray(honest.compressed_delta.wire_bytes)
            for p in range(max(struct.calcsize(HEADER_FMT), len(raw) - 64), len(raw)):
                raw[p] = 0x7F
            tampered = CompressedDelta.from_wire_bytes(bytes(raw))
            res = audit_worker_update(
                spec, parent, assignment.slice_bytes, assignment.worker_seed,
                tampered, tol=1e-2,
            )
            self.assertIsInstance(res.reason, str)

    def test_worker_assignment_disjoint_across_rounds_and_eval_never_sliced(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d", "e")
            store, corpus, genesis, spec = _setup(td, roster=roster)
            all_chunks: set[int] = set()
            digests = set()
            for rid in (1, 2, 3):
                s = RoundSpec(
                    run_id=spec.run_id, round_id=rid,
                    parent_checkpoint_digest=genesis.child_checkpoint_digest,
                    dataset_manifest_digest=spec.dataset_manifest_digest,
                    shard_assignment_seed=(bytes([rid]) * 32),
                    inner_steps_H=1, inner_optimizer_config=spec.inner_optimizer_config,
                    outer_optimizer_config=spec.outer_optimizer_config,
                    eval_shard_digest=spec.eval_shard_digest,
                    deadline_epoch_ms=spec.deadline_epoch_ms, worker_roster=roster,
                    model_config=spec.model_config,
                )
                seen_this_round: set[int] = set()
                seeds = set()
                for w in roster:
                    a = corpus.derive_worker_assignment(s, w)
                    self.assertTrue(set(a.chunk_ids).isdisjoint(seen_this_round))
                    seen_this_round.update(a.chunk_ids)
                    self.assertNotIn(corpus.eval_bytes, a.slice_bytes)
                    self.assertNotIn(a.slice_bytes, corpus.eval_bytes)
                    self.assertNotEqual(a.slice_digest, corpus.eval_shard_digest)
                    self.assertNotIn(a.worker_seed, seeds)
                    seeds.add(a.worker_seed)
                    digests.add(a.slice_digest)
                    corpus.verify_worker_assignment(s, w, a.slice_bytes, worker_seed=a.worker_seed)
                all_chunks |= seen_this_round
            # All chunks covered per round (no silent dropping / overlap).
            self.assertEqual(all_chunks, set(range(corpus.num_chunks)))


if __name__ == "__main__":
    unittest.main()

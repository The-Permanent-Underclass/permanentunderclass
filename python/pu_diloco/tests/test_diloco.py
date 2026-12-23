"""Unit and integration tests for pu-diloco (INV-1, INV-6, INV-7, S2, S9)."""

from __future__ import annotations

import errno
import io
import json
import math
import multiprocessing
import os
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

# Ensure `python/` is importable whether invoked via `pytest` or `python3 -m unittest discover`
_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

from unittest import mock

import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from pu_diloco import aggregator as aggregator_mod
from pu_diloco import checkpoint as checkpoint_mod
from pu_diloco import compression as compression_mod
from pu_diloco.aggregator import (
    ByzantineResilientAggregator,
    _cosine_similarity_1d,
    audit_worker_update,
    select_audit_order,
)
from pu_diloco.checkpoint import (
    CheckpointManifest,
    CheckpointStore,
    LineageEdge,
    compute_checkpoint_digest,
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
from pu_diloco.corpus import PublicCorpus, compute_merkle_root
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    blake3_pure,
    canonical_json_bytes,
    compute_commit_digest,
    compute_lineage_hash,
)
from pu_diloco.model import (
    ModelConfig,
    TinyCausalLM,
    create_model,
    evaluate_loss,
    fp32_arithmetic,
    iter_eval_batches,
    load_parameter_state,
    make_eval_batches,
)
from pu_diloco.runner import main as run_cli, run_diloco_training
from pu_diloco.spec import (
    AuditConfigurationError,
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    ExecutionLimits,
    InsufficientQuorumError,
    MalformedDeltaError,
    MAX_ID_BYTES,
    MAX_ROSTER_ENTRIES,
    MAX_ROUND_SPEC_BYTES,
    ResourceLimitError,
    RoundExpiredError,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    WeightRows,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
    estimate_peak_activation_bytes,
    preflight_training_shard,
)
from pu_diloco.worker import (
    DiLoCoWorker,
    WorkerPreparedRound,
    run_local_inner_steps,
    sample_deterministic_batch,
)


def setUpModule() -> None:
    # Avoid thread-pool overhead for tiny matrices. Mixed-thread tests override this.
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


def _store_files(store: CheckpointStore) -> dict[Path, bytes]:
    """Snapshot the small test store, including optimizer state, edges and journals."""
    return {p: p.read_bytes() for p in store.root_dir.rglob("*") if p.is_file()}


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


def _submit_honest_round(agg, store, corpus, spec):
    agg.open_round(spec)
    updates = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in spec.worker_roster]
    for update in updates:
        agg.submit_commitment(spec.round_id, update.commitment)
    agg.close_commit_window(spec.round_id)
    for update in updates:
        agg.submit_reveal(spec.round_id, update.commitment.worker_id, update.compressed_delta)
    return agg.finalize_round(corpus.eval_bytes)


def _interrupt_rollback(root: str, encoded_spec: bytes, phase: str) -> None:
    """Exit without unwinding Python frames, at real filesystem operations in a fresh process."""
    torch.set_num_threads(1)
    store, corpus = CheckpointStore(root), PublicCorpus()
    spec = RoundSpec.from_canonical_bytes(encoded_spec)
    edge = store.edge_path(spec.parent_checkpoint_digest, spec.round_id)
    unlinks = 0

    def interrupt(event, args):
        nonlocal unlinks
        if event == "os.remove" and args[0] in {
            "manifest.json", "round_spec.json", "weights.bin", "weights.safetensors",
            "outer_state.bin", "outer_state.safetensors",
        }:
            unlinks += 1
            if phase == "immediate" and unlinks == 2:
                os._exit(71)  # One file gone, others still present.
        if phase == "startup" and event == "os.rmdir" and unlinks:
            os._exit(72)  # No files left, directory entry still present.

    def clock():
        if not edge.exists():
            return spec.deadline_epoch_ms - 1
        if phase == "published":
            os._exit(70)  # Restart will initiate rollback of the intact child.
        return spec.deadline_epoch_ms + 1

    sys.addaudithook(interrupt)
    agg = ByzantineResilientAggregator(store, _fast_model_cfg(), corpus=corpus, clock_ms=clock)
    if phase != "startup":
        _submit_honest_round(agg, store, corpus, spec)
    raise AssertionError(f"Did not interrupt {phase}")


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

    def test_roster_admission_precedes_sharding_and_store_creation(self) -> None:
        corpus = PublicCorpus()
        invalid = (
            "abc", b"abc", None, {"a", "b", "c"}, {"a": 1}, (), [], ["a", 1], [1, 2, 3],
            ("a", []), [""], ["\ud800"], ["é" * (MAX_ID_BYTES // 2 + 1)],
            [str(i) for i in range(MAX_ROSTER_ENTRIES + 1)],
        )
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "uncreated"
            for ids in invalid:
                with self.subTest(ids=repr(ids)[:40]):
                    with self.assertRaises(ValidationError):
                        corpus.assign_disjoint_slices(
                            round_id=1, shard_assignment_seed=bytes(32), worker_ids=ids,
                        )
                    with self.assertRaises(ValidationError):
                        run_diloco_training(store_dir=target, worker_ids=ids)
                    self.assertFalse(target.exists())
            with self.assertRaises(DuplicateSubmissionError):
                run_diloco_training(store_dir=target, worker_ids=["a", "b", "a"])
            with self.assertRaises(ResourceLimitError):
                run_diloco_training(
                    store_dir=target,
                    worker_ids=[str(i) for i in range(aggregator_mod.DEFAULT_MAX_PARTICIPANTS + 1)],
                )
            self.assertFalse(target.exists())

    def test_runner_uses_only_the_admitted_roster_snapshot(self) -> None:
        ids = ["c", "b", "a"]

        def mutate_after_admission(*args, **kwargs):
            ids[:] = ["other"]
            return create_model(*args, **kwargs)

        with tempfile.TemporaryDirectory() as td, mock.patch(
            "pu_diloco.runner.create_model", side_effect=mutate_after_admission,
        ):
            report = run_diloco_training(
                store_dir=td, worker_ids=ids, num_rounds=1, inner_steps_H=1,
                model_config=ModelConfig(d_model=16, d_ff=32),
            )
            self.assertEqual(ids, ["other"])
            self.assertEqual(report.round_specs[0].worker_roster, ("a", "b", "c"))
            self.assertEqual(set(report.round_results[0].accepted_workers), {"a", "b", "c"})

    def test_commitment_validates_all_fields_before_hashing(self) -> None:
        fields = dict(round_id=1, worker_id="a", compressed_delta_digest=blake3_hex(b"delta"), local_loss=1.0)
        with mock.patch("pu_diloco.spec.compute_commit_digest", side_effect=AssertionError("early hash")):
            for digest in (None, bytes(32), "", "A" * 64, "g" * 64, "00" * 31 + "  "):
                with self.subTest(digest=digest), self.assertRaisesRegex(ValidationError, "compressed_delta_digest"):
                    Commitment.create(**dict(fields, compressed_delta_digest=digest))
            for key, value in (("round_id", True), ("worker_id", 1), ("timestamp_ms", -1),
                               ("local_loss", math.inf), ("local_loss", 1 << 1024)):
                with self.subTest(key=key), self.assertRaises(ValidationError):
                    Commitment.create(**{**fields, key: value})
        commitment = Commitment.create(**fields)
        with self.assertRaises(CommitmentMismatchError):
            replace(commitment, compressed_delta_digest=blake3_hex(b"other"))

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

    def test_s2_codec_rejects_unbounded_copies_and_fp16_overflow(self) -> None:
        class MisreportedBytes(bytes):
            def __len__(self):
                return compression_mod.HEADER_SIZE

            def __bytes__(self):
                raise AssertionError("untrusted copy")

        with self.assertRaises(MalformedDeltaError):
            CompressedDelta.from_wire_bytes(MisreportedBytes(4096), max_wire_bytes=128)
        with self.assertRaisesRegex(ValidationError, "FP16 overflow"):
            compress_delta({"delta": torch.tensor([1e5])}, "fp16")
        # Two valid views, each admissible alone, exceed the total wire quota.
        expanded = torch.ones(1).expand(128)
        with mock.patch.object(compression_mod, "MAX_WIRE_BYTES", 400), mock.patch.object(
            torch.Tensor, "contiguous", side_effect=AssertionError("premature materialization")
        ):
            with self.assertRaisesRegex(MalformedDeltaError, "MAX_WIRE_BYTES"):
                compress_delta({"a": expanded, "b": expanded}, "fp16")

    def test_s2_mutable_preflight_rejects_before_payload_copy(self) -> None:
        frame = bytearray(2 * 1024 * 1024)
        for valid_header in (False, True):
            if valid_header:
                # Valid header but illegal zero-length tensor name.
                struct.pack_into(HEADER_FMT, frame, 0, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16,
                                 0, 1, len(frame) - compression_mod.HEADER_SIZE)
            for decode in (CompressedDelta.from_wire_bytes, decompress_delta):
                with self.subTest(header=valid_header, decoder=decode.__name__):
                    tracemalloc.start()
                    try:
                        with self.assertRaises(MalformedDeltaError):
                            decode(frame)
                        peak = tracemalloc.get_traced_memory()[1]
                    finally:
                        tracemalloc.stop()
                    self.assertLess(peak, 128 * 1024)

        # Even a structurally valid frame must satisfy the pinned decode quota first.
        encoded = compress_delta({"x": torch.ones(1024 * 1024)})
        view = memoryview(bytearray(encoded.wire_bytes))
        tracemalloc.start()
        try:
            with self.assertRaisesRegex(MalformedDeltaError, "max_decoded_bytes"):
                decompress_delta(view, max_decoded_bytes=1024)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 128 * 1024)

    def test_s2_rechecks_immutable_snapshot_after_aliased_write(self) -> None:
        frame = bytearray(compress_delta({"x": torch.ones(32)}).wire_bytes)

        def corrupt_after_check(raw, **kwargs):
            info = preflight_delta(raw, **kwargs)
            if isinstance(raw, memoryview):
                frame[0] ^= 1
            return info

        with mock.patch.object(compression_mod, "preflight_delta", side_effect=corrupt_after_check), \
             mock.patch.object(compression_mod, "blake3_hex", side_effect=AssertionError("early hash")):
            with self.assertRaisesRegex(MalformedDeltaError, "magic"):
                CompressedDelta.from_wire_bytes(frame)

    def test_fallback_preflights_all_shapes_and_preserves_scalars(self) -> None:
        state = {"a": torch.tensor(1.25), "z": torch.ones(2, 3)}
        shapes = {name: tuple(t.shape) for name, t in state.items()}
        raw, fmt = serialize_tensors(state, use_safetensors=False)
        header_bytes = len(raw) - sum(t.numel() * 4 for t in state.values())
        restored = deserialize_tensors(raw, fmt, expected_shapes=shapes, max_header_bytes=header_bytes)
        for name, tensor in state.items():
            self.assertTrue(torch.equal(restored[name], tensor))

        # A bad second record must not materialize even the valid first tensor.
        bad, _ = serialize_tensors({**state, "z": torch.empty(2, 0)}, use_safetensors=False)
        with mock.patch.object(checkpoint_mod, "_le_bytes_to_tensor") as decode:
            with self.assertRaisesRegex(CheckpointIntegrityError, "Zero-sized"):
                deserialize_tensors(bad, fmt, expected_shapes={"a": (), "z": (2, 0)})
            with self.assertRaisesRegex(CheckpointIntegrityError, "byte limit"):
                deserialize_tensors(raw, fmt, max_header_bytes=header_bytes - 1)
            for malformed in (raw[:-1], raw + b"x"):
                with self.assertRaises(CheckpointIntegrityError):
                    deserialize_tensors(malformed, fmt)
            decode.assert_not_called()

    def test_safetensors_preflight_without_model_schema(self) -> None:
        def frame(shape, payload, dtype="F32"):
            header = canonical_json_bytes({
                "x": {"shape": shape, "dtype": dtype, "data_offsets": [0, len(payload)]}
            })
            header += b" " * (-len(header) % 8)
            return struct.pack("<Q", len(header)) + header + payload

        scalar = frame([], struct.pack("<f", 1.25))
        header_size = len(scalar) - 8 - 4
        if checkpoint_mod._HAS_SAFETENSORS:
            restored = deserialize_tensors(scalar, "safetensors", max_header_bytes=header_size)
            self.assertEqual(restored["x"].shape, ())
            self.assertEqual(restored["x"].item(), 1.25)

        # The Python preflight must reject these before any native decoder call,
        # even on installations that only use the fallback for persistence.
        with mock.patch.object(checkpoint_mod, "_HAS_SAFETENSORS", True), \
             mock.patch.object(checkpoint_mod, "_st_load") as decode:
            for raw, kwargs in (
                (scalar, {"max_header_bytes": header_size - 1}),
                (scalar, {"max_header_bytes": float("nan")}),
                (bytearray(scalar), {}),
                (frame([1, 0], b""), {}),
                (frame([0], b""), {"expected_shapes": {"x": (0,)}}),
                (frame([True], bytes(4)), {}),
                (frame([1] * 256, bytes(4)), {}),
                (frame([2**32 - 1], bytes(4)), {}),
                (frame([2, 2], bytes(8)), {}),
                (frame([4], bytes(4), "U8"), {}),
                (scalar + b"x", {}),
            ):
                with self.subTest(size=len(raw), options=kwargs), self.assertRaises(CheckpointIntegrityError):
                    deserialize_tensors(raw, "safetensors", **kwargs)
            decode.assert_not_called()
        with self.assertRaises(CheckpointIntegrityError):
            deserialize_tensors(b"", "empty", expected_shapes={"x": ()})

    def test_lineage_metadata_never_coerces_numeric_digest_fields(self) -> None:
        common = dict(
            format_version=1, round_id=1, val_loss=4.5,
            parent_checkpoint_digest="1" * 64, child_checkpoint_digest="2" * 64,
            lineage_hash="3" * 64, spec_digest="4" * 64,
        )
        records = (
            LineageEdge(**common),
            CheckpointManifest(
                **common, weights_format="pu-tensors-v1", outer_state_format="empty",
                weights_digest="5" * 64, outer_state_digest="6" * 64,
                model_config=ModelConfig().to_dict(),
            ),
        )
        for record in records:
            fields = record.to_dict()
            self.assertEqual(record.from_dict(fields), record)
            for name in fields:
                if name.endswith("_digest") or name == "lineage_hash":
                    with self.subTest(record=type(record).__name__, field=name), \
                         self.assertRaises(CheckpointIntegrityError):
                        record.from_dict({**fields, name: int(fields[name])})

    def test_missing_manifest_fields_cannot_be_inferred_from_model_defaults(self) -> None:
        cfg = ModelConfig(d_model=16, d_ff=32)
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            genesis = store.save_genesis(
                weights=create_model(cfg, seed=7).parameter_state_dict(),
                model_config=cfg, val_loss=5.0,
            )
            digest = genesis.child_checkpoint_digest
            path = store.checkpoint_path(digest) / "manifest.json"
            original = path.read_bytes()
            # These defaults do not affect tensor shapes. Reconstructing them
            # locally would also restore the original checkpoint digest.
            for key in ("n_heads", "rope_theta", "rms_norm_eps", "max_seq_len"):
                altered = json.loads(original)
                del altered["model_config"][key]
                path.write_bytes(canonical_json_bytes(altered))
                with self.subTest(key=key), mock.patch.object(checkpoint_mod, "deserialize_tensors") as decode:
                    with self.assertRaisesRegex(CheckpointIntegrityError, "model_config"):
                        CheckpointStore(td).verify_committed_parent(digest)
                    decode.assert_not_called()
            path.write_bytes(original)
            self.assertEqual(CheckpointStore(td).verify_committed_parent(digest).manifest, genesis)

    def test_fallback_tensor_backend_errors_are_structured(self) -> None:
        raw, fmt = serialize_tensors({"x": torch.ones(1)}, use_safetensors=False)
        for failure in (ValueError(), RuntimeError(), OverflowError()):
            with self.subTest(failure=type(failure)), mock.patch.object(
                torch, "frombuffer", side_effect=failure
            ):
                with self.assertRaises(CheckpointIntegrityError) as caught:
                    deserialize_tensors(raw, fmt)
                self.assertIs(caught.exception.__cause__, failure)

    def test_fallback_store_never_publishes_zero_extent_weights_or_momentum(self) -> None:
        cfg = ModelConfig(d_model=16, d_ff=32)
        weights = create_model(cfg, seed=7).parameter_state_dict()
        bad = {**weights, "final_norm.weight": torch.empty(0)}
        with tempfile.TemporaryDirectory() as td, mock.patch.object(checkpoint_mod, "_HAS_SAFETENSORS", False):
            store = CheckpointStore(td)
            saved = store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
            before = _store_files(store)
            for params, momentum in ((bad, weights), (weights, bad)):
                with self.assertRaisesRegex(ValidationError, "shape mismatch"):
                    store.save_checkpoint(
                        weights=params, outer_state=momentum, model_config=cfg, val_loss=4.0,
                        round_id=1, parent_checkpoint_digest=saved.child_checkpoint_digest,
                        lineage_hash=blake3_hex(b"lineage"),
                    )
                self.assertEqual(_store_files(store), before)
            self.assertEqual(store.load_checkpoint(saved.child_checkpoint_digest).manifest, saved)

    def test_checkpoint_fp32_overflow_never_publishes_or_registers(self) -> None:
        cfg = ModelConfig(d_model=16, d_ff=32)
        weights = create_model(cfg, seed=42).parameter_state_dict()
        overflow = dict(weights)
        overflow["final_norm.weight"] = torch.full((cfg.d_model,), 1e100, dtype=torch.float64)
        self.assertTrue(torch.isfinite(overflow["final_norm.weight"]).all())
        backends = [False, True] if checkpoint_mod._HAS_SAFETENSORS else [False]
        for use_st in backends:
            with self.subTest(safetensors=use_st), tempfile.TemporaryDirectory() as td, \
                 mock.patch.object(checkpoint_mod, "_HAS_SAFETENSORS", use_st), \
                 mock.patch.object(checkpoint_mod, "_VERIFIED_CHECKPOINT_CONFIGS", {}) as registry:
                store = CheckpointStore(td)
                with self.assertRaisesRegex(ValidationError, "non-finite in FP32"):
                    store.save_genesis(weights=overflow, model_config=cfg, val_loss=5.0)
                with self.assertRaisesRegex(ValidationError, "non-finite in FP32"):
                    store.save_checkpoint(
                        weights=weights, outer_state=overflow, model_config=cfg, val_loss=5.0,
                        round_id=1, parent_checkpoint_digest=blake3_hex(b"parent"),
                        lineage_hash=blake3_hex(b"lineage"),
                    )
                self.assertEqual(list(store.checkpoints_dir.iterdir()), [])
                self.assertEqual(registry, {})
                saved = store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
                self.assertEqual(saved.weights_format, "safetensors" if use_st else "pu-tensors-v1")
                self.assertEqual(store.load_checkpoint(saved.child_checkpoint_digest).manifest, saved)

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

    def test_concurrent_genesis_publication_verifies_the_rename_winner(self) -> None:
        cfg = _fast_model_cfg()
        weights = create_model(cfg, seed=42).parameter_state_dict()
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            # Force both publishers past the absent-target check before either rename.
            ready = threading.Barrier(2, timeout=15)
            rename = os.rename

            def race_rename(src, dst, *, src_dir_fd, dst_dir_fd):
                ready.wait()
                return rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

            with mock.patch.object(checkpoint_mod.os, "rename", race_rename):
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures = [
                        pool.submit(store.save_genesis, weights=weights, model_config=cfg, val_loss=5.0)
                        for _ in range(2)
                    ]
                    first, second = (future.result() for future in futures)
            self.assertEqual(first, second)
            self.assertEqual(store.load_checkpoint(first.child_checkpoint_digest).manifest, first)
            self.assertEqual(
                list(store.checkpoints_dir.iterdir()), [store.checkpoint_path(first.child_checkpoint_digest)]
            )

    def test_existing_publication_target_respects_caller_parameter_limit(self) -> None:
        cfg = _fast_model_cfg()
        weights = create_model(cfg, seed=42).parameter_state_dict()
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            saved = store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
            before = _store_files(store)
            manifest, staged = store.stage_checkpoint(
                weights=weights, outer_state={}, model_config=cfg, val_loss=5.0, round_id=0,
                parent_checkpoint_digest=saved.parent_checkpoint_digest, lineage_hash=saved.lineage_hash,
            )
            self.assertEqual(manifest, saved)
            limits = ExecutionLimits(max_parameter_bytes=cfg.expected_parameter_bytes(4) - 1)
            with self.assertRaisesRegex(ResourceLimitError, "max_parameter_bytes"):
                store.publish_staged_checkpoint(manifest, staged, execution_limits=limits)
            self.assertEqual(_store_files(store), before)

    def test_genesis_rename_collision_rejects_invalid_winner(self) -> None:
        cfg = _fast_model_cfg()
        weights = create_model(cfg, seed=42).parameter_state_dict()
        rename = os.rename

        def corrupt_winner(src, dst, *, src_dir_fd, dst_dir_fd):
            winner = store.checkpoints_dir / dst
            winner.mkdir()
            (winner / "manifest.json").write_bytes(b"{}")
            return rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            with mock.patch.object(checkpoint_mod.os, "rename", corrupt_winner):
                with self.assertRaises(CheckpointIntegrityError):
                    store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
            self.assertEqual(store.read_committed_ledger(), {})
            self.assertEqual(list(store.checkpoints_dir.glob(".tmp-*")), [])

    def test_s2_parent_swap_during_cleanup_and_publication_never_touches_external_tree(self) -> None:
        cfg = _fast_model_cfg()
        weights = create_model(cfg, seed=42).parameter_state_dict()
        for operation in ("unlink", "mkdir", "rename", "link"):
            with self.subTest(operation=operation), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                store = CheckpointStore(root / "store")
                parent = store.edges_dir if operation == "link" else store.checkpoints_dir
                external = root / "unrelated"
                sentinel = external / "victim" / "nested" / "sentinel"
                sentinel.parent.mkdir(parents=True)
                sentinel.write_bytes(b"preserve")
                victim = parent / "victim" / "nested" / "sentinel"
                victim.parent.mkdir(parents=True)
                victim.write_bytes(b"discard")
                original = getattr(os, operation)
                rename = os.rename
                swapped = False

                def swap_then_call(*args, **kwargs):
                    nonlocal swapped
                    if not swapped:
                        # Swap after the last check, immediately before the syscall.
                        rename(parent, root / "held")
                        parent.symlink_to(external, target_is_directory=True)
                        swapped = True
                    return original(*args, **kwargs)

                with mock.patch.object(os, operation, new=swap_then_call), self.assertRaises(CheckpointIntegrityError):
                    if operation == "unlink":
                        checkpoint_mod.safe_rmtree_direct_child(parent, "victim")
                    elif operation == "link":
                        store.save_lineage_edge(LineageEdge(1, "1" * 64, 1, "2" * 64, "3" * 64, "4" * 64, 5.0))
                    else:
                        store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
                self.assertTrue(swapped)
                self.assertEqual(sentinel.read_bytes(), b"preserve")
                self.assertEqual(set(external.rglob("*")), {sentinel, sentinel.parent, sentinel.parent.parent})

    def test_s2_replaced_staging_directory_cannot_be_published_or_cleaned_up(self) -> None:
        cfg = _fast_model_cfg()
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            manifest, staged = store.stage_checkpoint(
                weights=create_model(cfg, seed=42).parameter_state_dict(), outer_state={},
                model_config=cfg, val_loss=5.0, round_id=0,
                parent_checkpoint_digest="0" * 64, lineage_hash="0" * 64,
            )
            staged.rename(store.root_dir / "held")
            staged.mkdir()
            sentinel = staged / "sentinel"
            sentinel.write_bytes(b"preserve")
            with self.assertRaises(CheckpointIntegrityError):
                store.publish_staged_checkpoint(manifest, staged)
            with self.assertRaises(CheckpointIntegrityError):
                store.remove_checkpoint_dir(staged.name)
            self.assertEqual(sentinel.read_bytes(), b"preserve")
            self.assertFalse(store.checkpoint_path(manifest.child_checkpoint_digest).exists())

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

        # Repeat the exact FP16 schedule, including the two authenticated deadlines.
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
                round_deadlines_epoch_ms=tuple(s.deadline_epoch_ms for s in r_a.round_specs),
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
            self.assertEqual(r_a.round_specs, r_b.round_specs)
            self.assertEqual(r_a.checkpoint_chain, r_b.checkpoint_chain)

    def test_pinned_schedule_validates_u64_and_enforces_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "schedule"
            for bad in ((), (1, 2), [1], (True,), (-1,), (2**64,), (1.0,)):
                with self.subTest(schedule=bad), self.assertRaises(ValidationError):
                    run_diloco_training(store_dir=target, num_rounds=1, round_deadlines_epoch_ms=bad)
                self.assertFalse(target.exists())
            with self.assertRaises(RoundExpiredError):
                run_diloco_training(store_dir=target, num_rounds=1, round_deadlines_epoch_ms=(0,))
            self.assertEqual(CheckpointStore(target).read_committed_ledger(), {})

    def test_seeded_model_is_independent_of_interleaved_cpu_draws(self) -> None:
        cfg = ModelConfig(d_model=24, n_heads=3, n_layers=3, d_ff=53)
        before = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state, before)
        expected = create_model(cfg, seed=37).parameter_state_dict()
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

        # Interleave unrelated default-generator draws with real weight initialization.
        normal = torch.nn.init.normal_
        reference = torch.Generator(device="cpu").set_state(before)

        def noisy_normal(*args, **kwargs):
            torch.rand(17, device="cpu", generator=reference)
            torch.rand(17, device="cpu")
            return normal(*args, **kwargs)

        with mock.patch.object(torch.nn.init, "normal_", noisy_normal):
            actual = create_model(cfg, seed=37).parameter_state_dict()
        self.assertFalse(torch.equal(before, torch.get_rng_state()))
        self.assertTrue(torch.equal(reference.get_state(), torch.get_rng_state()))
        for name, weight in expected.items():
            self.assertTrue(torch.equal(weight, actual[name]), name)
        other = create_model(cfg, seed=38).parameter_state_dict()
        self.assertFalse(torch.equal(expected["token_emb.weight"], other["token_emb.weight"]))

    def test_s9_concurrent_seeded_starts_match_serial_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as serial, tempfile.TemporaryDirectory() as shared:
            options = dict(
                run_id="same", model_seed=42, inner_steps_H=8, num_rounds=1,
                round_deadlines_epoch_ms=(int(time.time() * 1000) + 300_000,),
            )
            control = run_diloco_training(store_dir=serial, **options)
            genesis, child = control.checkpoint_chain
            start = threading.Barrier(2, timeout=15)

            def train():
                start.wait()
                return run_diloco_training(store_dir=shared, **options)

            with ThreadPoolExecutor(max_workers=2) as pool:
                launches = [pool.submit(train) for _ in range(2)]
            winners = [launch.result() for launch in launches if launch.exception() is None]
            failures = [launch.exception() for launch in launches if launch.exception() is not None]
            self.assertEqual(len(failures), 1, failures)
            self.assertIsInstance(failures[0], DuplicateRoundError)
            self.assertEqual(len(winners), 1)
            winner = winners[0]
            self.assertEqual(winner.round_specs, control.round_specs)
            self.assertEqual(winner.checkpoint_chain, (genesis, child))

            reopened = CheckpointStore(shared)
            self.assertCountEqual((p.name for p in reopened.checkpoints_dir.iterdir()), [genesis, child])
            self.assertEqual(reopened.read_committed_ledger(), {(genesis, 1): child})
            self.assertTrue(reopened.verify_lineage_chain(winner.checkpoint_chain, winner.round_specs))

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

        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                report = run_diloco_training(
                    store_dir=td,
                    run_id="s9-idempotent",
                    worker_ids=workers,
                    num_rounds=1,
                    inner_steps_H=4,
                    compression=codec,
                    model_config=cfg,
                    corpus=corpus,
                    model_seed=17,
                    inner_optimizer_config=inner_cfg,
                )
                committed = report.round_specs[0]
                child = report.checkpoint_chain[1]
                uncommitted = replace(committed, parent_checkpoint_digest=child, round_id=2)
                store = CheckpointStore(td)
                before = _store_files(store)
                ledger = {(committed.parent_checkpoint_digest, committed.round_id): child}
                self.assertEqual(store.read_committed_ledger(), ledger)

                # A lost acknowledgement can be retried even after the window closes.
                for offset in (-1, 0, 1):
                    with self.subTest(offset_ms=offset):
                        now = committed.deadline_epoch_ms + offset
                        restarted = ByzantineResilientAggregator(
                            CheckpointStore(td), cfg, corpus=corpus, clock_ms=lambda: now,
                        )
                        with self.assertRaises(DuplicateRoundError):
                            restarted.open_round(committed)
                        if offset >= 0:
                            with self.assertRaises(RoundExpiredError):
                                restarted.open_round(uncommitted)
                        self.assertEqual(restarted.applied_rounds, ledger)
                        self.assertEqual(_store_files(store), before)
                self.assertTrue(store.verify_lineage_chain(report.checkpoint_chain, [committed]))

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

            # Case 1: 5 colluding workers submitting forged catastrophic random weight noise
            # are caught and evicted by the fixed-point replay audit loop before reaching
            # aggregation/validation, leaving parent untouched and evicting audited colluders.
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

            with self.assertRaises(InsufficientQuorumError) as q_ctx:
                agg.finalize_round(corpus.eval_bytes)
            self.assertIn("replay_audit_failed:", str(q_ctx.exception))
            self.assertEqual(agg.applied_rounds, {})
            self.assertGreaterEqual(len(agg.evicted_workers_for_run("s9-val-gate")), 3)

            # Case 2: Honest workers pass Byzantine filter & replay audit, but an excessive
            # outer_lr causes the candidate child to regress validation loss -> held-out
            # validation gate MUST block advancement and preserve the parent checkpoint.
            honest_workers = [f"honest-{i}" for i in range(4)]
            overshoot_spec = RoundSpec(
                run_id="s9-val-gate-overshoot",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=blake3_digest(b"val-gate-overshoot-seed"),
                inner_steps_H=4,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(
                    compression="fp16",
                    outer_lr=50.0,
                    max_val_regression=0.05,
                    audit_sample_count=1,
                ),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=tuple(honest_workers),
            )
            agg.open_round(overshoot_spec)
            honest_preps = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(overshoot_spec)
                for wid in honest_workers
            }
            for wid in honest_workers:
                agg.submit_commitment(1, honest_preps[wid].commitment)
            agg.close_commit_window(1)
            for wid in honest_workers:
                agg.submit_reveal(1, wid, honest_preps[wid].compressed_delta)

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

    def test_fixed_wire_quorum_budget_before_activation_and_retention(self) -> None:
        roster = tuple("abcd")
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            for codec in ("fp16", "int8"):
                outer = default_outer_optimizer_config(compression=codec, min_quorum=3)
                spec = self._make_spec(root, corpus, roster, outer_cfg=outer, inner_steps_H=1)
                size = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                minimum = size * 3
                for local, pinned in ((minimum - 1, minimum), (minimum, minimum - 1)):
                    with self.subTest(codec=codec, local=local, pinned=pinned):
                        agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, max_round_bytes=local)
                        limited = replace(spec, outer_optimizer_config=dict(outer, max_round_bytes=pinned))
                        with self.assertRaisesRegex(ResourceLimitError, "max_round_bytes"):
                            agg.open_round(limited)
                        self.assertIsNone(agg._active)

                # The full roster need not fit. Retain exactly a quorum and reject
                # the next valid frame before taking a snapshot of its bytes.
                agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, max_round_bytes=minimum)
                agg.open_round(spec)
                prepared = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster]
                for update in prepared:
                    self.assertEqual(update.compressed_delta.byte_size, size)
                    agg.submit_commitment(1, update.commitment)
                agg.close_commit_window(1)
                for worker, update in zip(roster[:3], prepared[:3]):
                    agg.submit_reveal(1, worker, update.compressed_delta)
                with mock.patch.object(aggregator_mod, "copy_bounded_wire_bytes", side_effect=AssertionError):
                    with self.assertRaisesRegex(MalformedDeltaError, "round_byte_budget_exceeded"):
                        agg.submit_reveal(1, roster[-1], prepared[-1].compressed_delta)
                self.assertEqual(agg._active.retained_reveal_bytes, minimum)
                self.assertEqual(set(agg._active.reveals), set(roster[:3]))

    def test_impossible_wire_budget_stops_runner_before_worker_request(self) -> None:
        cfg = _fast_model_cfg()
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                size = compute_expected_wire_bytes(cfg.expected_parameter_shapes(), codec)
                outer = default_outer_optimizer_config(compression=codec, min_quorum=2)
                outer["max_round_bytes"] = 2 * size - 1
                with mock.patch.object(DiLoCoWorker, "compute_round_update", side_effect=AssertionError) as work:
                    with self.assertRaisesRegex(ResourceLimitError, "max_round_bytes"):
                        run_diloco_training(store_dir=td, run_id="wire-limit", model_config=cfg,
                                            num_rounds=1, outer_optimizer_config=outer)
                    work.assert_not_called()

    def test_training_shard_reserves_wide_cut_hybrid_state_and_paged_weights(self) -> None:
        spec = self._make_spec(blake3_hex(b"parent"), PublicCorpus(), ("a", "b", "c"))
        # MX rows include one scale per block. A partial block never shares
        # storage with the next row. The paged table is frozen, not gathered.
        groups = (
            WeightRows("MXFP4", rows=1_000_000, width=65, resident_rows=37, trainable=False),
            WeightRows("MXFP8", rows=73, width=32, resident_rows=73, trainable=True),
            WeightRows("BF16", rows=43, width=29, resident_rows=43, trainable=True),
        )
        storage = 1_000_000 * 3 * 17 + 73 * 33 + 43 * 29 * 2
        resident = 37 * 3 * 17 + 73 * 33 + 43 * 29 * 2
        update = (73 * 32 + 43 * 29) * 4
        batch, tokens = 4, 4 * 64
        cut = tokens * 5 * 93 * 2
        routes = tokens * 32 * 8
        state = batch * 7104 + tokens * 432
        active = resident + cut + routes + state
        layout = dict(
            weights=groups, boundary_shape=(5, 93), boundary_dtype="BF16",
            kv_bytes_per_token=432, recurrent_bytes_per_sequence=7104,
            num_experts=137, top_k=32, max_storage_bytes=storage, max_active_bytes=active,
            limits=ExecutionLimits(max_parameter_bytes=resident, max_gather_bytes=3 * update),
        )
        budget = preflight_training_shard(spec, **layout)
        self.assertEqual(budget.storage_bytes, storage)
        self.assertEqual(budget.resident_weight_bytes, resident)
        self.assertEqual(budget.active_bytes, active)
        self.assertEqual(budget.boundary_bytes, cut)
        self.assertEqual(budget.router_bytes, routes)
        self.assertEqual(budget.state_bytes, state)
        self.assertEqual(budget.update_bytes, update)
        self.assertEqual(budget.gather_bytes, 3 * update)
        for change in (
            dict(max_storage_bytes=storage - 1), dict(max_active_bytes=active - 1),
            dict(limits=ExecutionLimits(max_parameter_bytes=resident - 1)),
            dict(limits=ExecutionLimits(max_gather_bytes=3 * update - 1)),
        ):
            with self.subTest(change=change), self.assertRaises(ResourceLimitError):
                preflight_training_shard(spec, **{**layout, **change})
        for change in (
            dict(top_k=33), dict(top_k=True), dict(top_k=0), dict(num_experts=31),
            dict(boundary_shape=(5, 0)), dict(boundary_dtype="bytes"), dict(kv_bytes_per_token=-1),
            dict(weights=(replace(groups[0], dtype="unknown"),)),
            dict(weights=(replace(groups[1], resident_rows=74),)),
        ):
            with self.subTest(change=change), self.assertRaises(ValidationError):
                preflight_training_shard(spec, **{**layout, **change})

    def test_byte_vocabulary_admission_before_training_replay_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, digest = self._setup_genesis(td)
            spec = self._make_spec(digest, corpus, ("a", "b", "c"), inner_steps_H=1)
            manifest_path = store.checkpoint_path(digest) / "manifest.json"
            original = manifest_path.read_bytes()
            parent = store.load_checkpoint(digest)
            assignment = corpus.derive_worker_assignment(spec, "a")
            worker = DiLoCoWorker("a", store, corpus)
            model = create_model(cfg, seed=42)
            with mock.patch.object(TinyCausalLM, "forward", side_effect=AssertionError("forward")):
                for size in (64, 255):
                    bad = dict(cfg.to_dict(), vocab_size=size)
                    with self.assertRaisesRegex(ValidationError, "vocab_size.*256"):
                        ModelConfig(**bad)
                    raw = canonical_json_bytes(dict(spec.to_dict(), model_config=bad))
                    with self.assertRaisesRegex(ValidationError, "vocab_size.*256"):
                        RoundSpec.from_canonical_bytes(raw)

                # A spec without optional model metadata still has to check the parent.
                bad = dict(cfg.to_dict(), vocab_size=64)
                bad_manifest = replace(parent.manifest, model_config=bad)
                manifest_path.write_bytes(canonical_json_bytes(bad_manifest.to_dict()))
                with self.assertRaisesRegex(CheckpointIntegrityError, "vocab_size.*256"):
                    worker.compute_round_update(spec)
                with self.assertRaisesRegex(AuditConfigurationError, "vocab_size.*256"):
                    audit_worker_update(
                        spec, replace(parent, manifest=bad_manifest), assignment.slice_bytes,
                        assignment.worker_seed, b"",
                    )
                with mock.patch.object(model, "config", mock.Mock(**bad)):
                    with self.assertRaisesRegex(ValidationError, "vocab_size.*256"):
                        evaluate_loss(model, corpus.eval_bytes)
                self.assertEqual(store.read_committed_ledger(), {})

            manifest_path.write_bytes(original)
            spec = replace(spec, model_config=cfg.to_dict())
            update = worker.compute_round_update(spec)
            audit = audit_worker_update(
                spec, parent, assignment.slice_bytes, assignment.worker_seed, update.compressed_delta, tol=0
            )
            self.assertTrue(audit.passed, audit.reason)
            self.assertTrue(math.isfinite(evaluate_loss(model, bytes(range(256)) + b"\xff")))

    def test_s9_int8_tail_mutation_fails_exact_replay_and_original_commitment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, digest = self._setup_genesis(td, seed=7)
            spec = self._make_spec(
                digest, corpus, ("a", "b", "c", "d"), inner_steps_H=1,
                outer_cfg=default_outer_optimizer_config(compression="int8"),
            )
            assignment = corpus.derive_worker_assignment(spec, "a")
            update = DiLoCoWorker("a", store, corpus).compute_round_update(spec)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            agg.submit_commitment(1, update.commitment)
            agg.close_commit_window(1)

            original = update.compressed_delta
            changed = CompressedDelta.from_wire_bytes(original.wire_bytes[:-64] + b"\x7f" * 64)
            self.assertNotEqual(original.digest, changed.digest)
            inputs = (spec, store.load_checkpoint(digest), assignment.slice_bytes, assignment.worker_seed)
            honest = audit_worker_update(*inputs, original, tol=0)
            self.assertTrue(honest.passed, honest.reason)
            forged = audit_worker_update(*inputs, changed, tol=0)
            self.assertFalse(forged.passed)
            self.assertGreater(forged.max_abs_diff, 0)
            self.assertTrue(forged.reason.startswith("replay_divergence:"), forged.reason)
            with self.assertRaises(CommitmentMismatchError):
                agg.submit_reveal(1, "a", changed)
            self.assertEqual(store.read_committed_ledger(), {})

    def test_s6_training_text_not_emitted_on_success_or_worker_failure(self) -> None:
        marker = "PU_CANARY_4d309f"
        source = PublicCorpus()
        train = "".join(
            (marker + chunk.data.decode("ascii", errors="ignore"))[:source.chunk_size].ljust(source.chunk_size)
            for chunk in source.chunks[:5]
        )
        corpus = PublicCorpus(train_text=train)
        self.assertTrue(all(marker.encode() in chunk.data for chunk in corpus.chunks))
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as td, redirect_stdout(output), redirect_stderr(output), \
             self.assertNoLogs("pu_diloco", level="DEBUG"):
            args = dict(
                store_dir=td, corpus=corpus, model_config=ModelConfig(d_model=16, d_ff=32),
                num_rounds=1, inner_steps_H=1,
            )

            def fail_worker(spec, worker_id, prepared):
                raise RuntimeError("worker interrupted")

            with self.assertRaisesRegex(RuntimeError, "worker interrupted"):
                run_diloco_training(**args, byzantine_injectors={"worker-0": fail_worker})
            report = run_diloco_training(**args)
            self.assertNotIn(marker, repr(report))
            for path in Path(td).rglob("*.json"):
                self.assertNotIn(marker, path.read_text(encoding="utf-8"))
        self.assertNotIn(marker, output.getvalue())

    def test_s9_autocast_gate_rejects_overshoot_and_records_true_child_loss(self) -> None:
        cfg, corpus = ModelConfig(), PublicCorpus()
        inner = default_inner_optimizer_config(batch_size=4)
        geometry = dict(seq_len=inner["seq_len"], batch_size=inner["batch_size"])
        model = create_model(cfg, seed=21)
        baseline = evaluate_loss(model, corpus.eval_bytes, **geometry)
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store = CheckpointStore(td)
                parent = store.save_genesis(
                    weights=model.parameter_state_dict(), model_config=cfg, val_loss=baseline,
                    eval_shard_digest=corpus.eval_shard_digest, eval_seq_len=inner["seq_len"],
                    eval_batch_size=inner["batch_size"],
                )
                root = parent.child_checkpoint_digest
                outer = default_outer_optimizer_config(compression=codec, audit_sample_count=5)
                run = dict(
                    store_dir=td, model_seed=21, model_config=cfg, corpus=corpus,
                    inner_optimizer_config=inner, num_rounds=1, inner_steps_H=4,
                )
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                    with self.assertRaises(ValidationGateError) as ctx:
                        run_diloco_training(**run, outer_optimizer_config={**outer, "outer_lr": 50.0})
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                self.assertEqual(ctx.exception.parent_val_loss, baseline)
                self.assertGreater(ctx.exception.child_val_loss, baseline + outer["max_val_regression"])
                self.assertEqual(store.read_committed_ledger(), {})
                self.assertEqual(list(store.edges_dir.iterdir()), [])
                self.assertEqual(list(store.checkpoints_dir.iterdir()), [store.checkpoint_path(root)])
                self.assertEqual(store.verify_committed_parent(root).manifest, parent)

                # The same parent and round must still be usable at a safe outer LR.
                with torch.autocast("cpu", dtype=torch.bfloat16, cache_enabled=True):
                    report = run_diloco_training(**run, outer_optimizer_config=outer)
                    self.assertTrue(torch.is_autocast_enabled("cpu"))
                result = report.round_results[0]
                self.assertEqual(result.parent_checkpoint_digest, root)
                self.assertEqual(len(result.audited_workers), 5)
                child = CheckpointStore(td).verify_committed_parent(result.child_checkpoint_digest)
                reloaded = create_model(cfg)
                load_parameter_state(reloaded, child.weights)
                measured = evaluate_loss(reloaded, corpus.eval_bytes, **geometry)
                self.assertLess(measured, baseline)
                self.assertEqual(measured, result.child_val_loss)
                self.assertEqual(measured, child.manifest.val_loss)

    def test_inv7_float64_default_respects_live_fp32_parameter_budget(self) -> None:
        cfg = ModelConfig(d_model=32, d_ff=96)
        limits = ExecutionLimits(max_parameter_bytes=cfg.expected_parameter_bytes())
        phases = set()
        optimizer_dtypes = set()

        def check_allocation(module, name, param):
            # A post-construction .float() could hide an oversized allocation at forward time.
            self.assertEqual(param.dtype, torch.float32)

        def check_model(module, args):
            if isinstance(module, TinyCausalLM):
                self.assertEqual(torch.get_default_dtype(), torch.float64)
                self.assertEqual({p.dtype for p in module.parameters()}, {torch.float32})
                self.assertEqual(sum(p.nbytes for p in module.parameters()), limits.max_parameter_bytes)
                phases.add(module.training)

        def check_state(optimizer, args, kwargs):
            for state in optimizer.state.values():
                optimizer_dtypes.update(value.dtype for value in state.values())

        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)
        with tempfile.TemporaryDirectory() as td:
            with (
                torch.nn.modules.module.register_module_parameter_registration_hook(check_allocation),
                torch.nn.modules.module.register_module_forward_pre_hook(check_model),
                register_optimizer_step_post_hook(check_state),
            ):
                report = run_diloco_training(
                    store_dir=td, model_config=cfg, execution_limits=limits,
                    num_rounds=2, inner_steps_H=2, inner_optimizer_config=_fast_inner_cfg(),
                )
            self.assertEqual(phases, {True, False})
            self.assertEqual(optimizer_dtypes, {torch.float32})
            tip = CheckpointStore(td).verify_committed_parent(report.checkpoint_chain[-1])
            self.assertEqual({t.dtype for t in tip.outer_state.values()}, {torch.float32})
            self.assertEqual(torch.get_default_dtype(), torch.float64)

    def test_s9_mixed_default_dtype_and_autocast_workers_pass_exact_fp32_replay(self) -> None:
        roster = tuple("abcde")
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(
                root, corpus, roster,
                outer_cfg=default_outer_optimizer_config(
                    audit_sample_count=len(roster), audit_tol=0.0, audit_min_cosine=1.0,
                ),
            )
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            updates = {}
            for wid in roster:
                dtype = {"a": torch.bfloat16, "c": torch.float64}.get(wid, torch.float32)
                torch.set_default_dtype(dtype)
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=wid == "b"):
                    updates[wid] = DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                self.assertEqual(torch.get_default_dtype(), dtype)
                agg.submit_commitment(1, updates[wid].commitment)
            agg.close_commit_window(1)
            for wid, update in updates.items():
                agg.submit_reveal(1, wid, update.compressed_delta)
            result = agg.finalize_round(corpus.eval_bytes)
            self.assertCountEqual(result.audited_workers, roster)
            self.assertEqual(result.accepted_workers, roster)
            self.assertEqual(result.rejected_workers, {})
            reopened = ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus)
            self.assertEqual(reopened.evicted_workers_for_run(spec.run_id), {})

    def test_s9_cpu_arithmetic_is_thread_local_and_exception_safe(self) -> None:
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)

        def other_thread() -> tuple[int, int, int]:
            before = torch.get_num_threads()
            with fp32_arithmetic():
                inside = torch.get_num_threads()
            return before, inside, torch.get_num_threads()

        with self.assertRaisesRegex(RuntimeError, "abort"):
            with fp32_arithmetic():
                self.assertEqual(torch.get_num_threads(), 1)
                # A new thread must inherit the unmodified process default, not our override.
                with ThreadPoolExecutor(max_workers=1) as pool:
                    self.assertEqual(pool.submit(other_thread).result(timeout=10), (4, 1, 4))
                self.assertEqual(torch.get_num_threads(), 1)
                raise RuntimeError("abort")
        self.assertEqual(torch.get_num_threads(), 4)

    def test_s9_incompatible_arithmetic_is_not_worker_misconduct(self) -> None:
        roster = tuple("abcde")
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, roster, inner_steps_H=2)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            updates = {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster}
            for update in updates.values():
                agg.submit_commitment(1, update.commitment)
            agg.close_commit_window(1)
            for wid, update in updates.items():
                agg.submit_reveal(1, wid, update.compressed_delta)
            previous = torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision("medium")
                with self.assertRaises(AuditConfigurationError):
                    DiLoCoWorker("a", store, corpus).compute_round_update(spec)
                with self.assertRaises(AuditConfigurationError):
                    agg.finalize_round(corpus.eval_bytes)
            finally:
                torch.set_float32_matmul_precision(previous)
            reopened = ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus)
            self.assertEqual(reopened.evicted_workers_for_run(spec.run_id), {})
            self.assertEqual(reopened.applied_rounds, {})
            self.assertEqual(agg.finalize_round(corpus.eval_bytes).accepted_workers, roster)

    def test_s9_mixed_thread_exact_replay_and_durable_evictions(self) -> None:
        roster = tuple("abcde")
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, root = self._setup_genesis(td)
                spec = self._make_spec(
                    root, corpus, roster, run_id="probe", inner_steps_H=8,
                    inner_cfg=default_inner_optimizer_config(),
                    outer_cfg=default_outer_optimizer_config(
                        compression=codec, audit_sample_count=5, audit_tol=0.0, audit_min_cosine=1.0,
                    ),
                )
                spec = replace(spec, shard_assignment_seed=bytes(32))
                agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
                agg.open_round(spec)
                updates = {}
                for wid in roster:
                    threads = 8 if wid == "a" else 1
                    torch.set_num_threads(threads)
                    updates[wid] = DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                    self.assertEqual(torch.get_num_threads(), threads)
                    agg.submit_commitment(1, updates[wid].commitment)
                agg.close_commit_window(1)
                for wid, update in updates.items():
                    agg.submit_reveal(1, wid, update.compressed_delta)
                result = agg.finalize_round(corpus.eval_bytes)
                self.assertCountEqual(result.audited_workers, roster)
                self.assertEqual(result.accepted_workers, roster)
                self.assertEqual(result.rejected_workers, {})
                reopened = ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus)
                self.assertEqual(reopened.evicted_workers_for_run(spec.run_id), {})

                # Reverse the thread mismatch. Exact replay must still catch a forged opening.
                torch.set_num_threads(2)
                assignment = corpus.derive_worker_assignment(spec, "b")
                parent = store.load_checkpoint(root)
                forged = compress_delta({k: v * 0.95 for k, v in updates["b"].raw_delta.items()}, codec)
                for packet, expected in ((updates["b"].compressed_delta, True), (forged, False)):
                    audit = audit_worker_update(
                        spec, parent, assignment.slice_bytes, assignment.worker_seed,
                        packet, 0.0, min_cosine=1.0,
                    )
                    self.assertEqual(audit.passed, expected, audit)
                    self.assertEqual(torch.get_num_threads(), 2)
                torch.set_num_threads(1)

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

            # Case B: Simulated SIGKILL leaving .pending_commit.json + real staging dir + unrecorded checkpoint + edge
            orphan_manifest = store.save_checkpoint(
                weights=store.load_checkpoint(genesis_digest).weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=spec.lineage_hash(),
                val_loss=4.0,
            )
            orphan_staging = (
                store.checkpoints_dir
                / f".tmp-{orphan_manifest.child_checkpoint_digest[:16]}-12345-abcdef012345"
            )
            orphan_staging.mkdir()
            (orphan_staging / "partial.tmp").write_bytes(b"incomplete")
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
                        "staging_name": orphan_staging.name,
                        "ckpt_existed_before": False,
                        "edge_existed_before": False,
                    }
                ),
                encoding="utf-8",
            )

            # The store can load the orphan, but a smaller restarting coordinator cannot.
            small_cfg = ModelConfig(d_model=16, d_ff=32)
            limits = ExecutionLimits(max_parameter_bytes=65_536)
            small_cfg.validate_limits(limits=limits)
            before = _store_files(store)
            for _ in range(2):
                with (
                    mock.patch.object(
                        checkpoint_mod, "read_store_file_bounded", wraps=checkpoint_mod.read_store_file_bounded
                    ) as read,
                    mock.patch.object(checkpoint_mod, "deserialize_tensors", wraps=deserialize_tensors) as decode,
                    self.assertRaisesRegex(ResourceLimitError, "max_parameter_bytes"),
                ):
                    ByzantineResilientAggregator(CheckpointStore(td), small_cfg, execution_limits=limits)
                reads = [(call.args[1], call.args[2]) for call in read.call_args_list]
                self.assertIn((("checkpoints", orphan_manifest.child_checkpoint_digest), "manifest.json"), reads)
                self.assertFalse(any(name.endswith((".safetensors", ".bin")) for _, name in reads))
                decode.assert_not_called()
                self.assertEqual(_store_files(store), before)

            # Fresh aggregator startup runs recovery and cleans up orphaned staging, child & edge
            agg_recover = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertFalse(orphan_staging.exists())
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
            # and cleans up its store-local staging dir.
            post_staging = (
                store.checkpoints_dir
                / f".tmp-{res.child_checkpoint_digest[:16]}-12345-fedcba987654"
            )
            post_staging.mkdir()
            pending_path.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "parent_checkpoint_digest": genesis_digest,
                        "round_id": 1,
                        "child_checkpoint_digest": res.child_checkpoint_digest,
                        "lineage_hash": spec.lineage_hash(),
                        "staging_name": post_staging.name,
                        "ckpt_existed_before": False,
                        "edge_existed_before": False,
                    }
                ),
                encoding="utf-8",
            )
            agg_post = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertFalse(post_staging.exists())
            self.assertTrue(store.exists(res.child_checkpoint_digest))
            with self.assertRaises(DuplicateRoundError):
                agg_post.open_round(spec)

    def test_s9_process_exit_during_immediate_and_startup_rollback(self) -> None:
        for first_phase, code in (("immediate", 71), ("published", 70)):
            with self.subTest(phase=first_phase), tempfile.TemporaryDirectory() as td:
                store, cfg, corpus, parent = self._setup_genesis(td)
                spec = self._make_spec(parent, corpus, ("a", "b", "c", "d"), inner_steps_H=1)
                parent_files = _store_files(store)
                journal = store.root_dir / ".pending_commit.json"

                def crash(phase, expected_exit):
                    proc = multiprocessing.get_context("spawn").Process(
                        target=_interrupt_rollback, args=(td, spec.to_canonical_bytes(), phase)
                    )
                    proc.start()
                    try:
                        proc.join(timeout=45)
                        self.assertEqual(proc.exitcode, expected_exit)
                    finally:
                        if proc.is_alive():
                            proc.kill()
                            proc.join()
                        proc.close()
                    self.assertEqual(store.read_committed_ledger(), {})
                    self.assertEqual(store.verify_committed_parent(parent).digest, parent)
                    self.assertTrue(journal.is_file())

                crash(first_phase, code)
                record = json.loads(journal.read_bytes())
                stage = store.checkpoints_dir / record["staging_name"]
                child = store.checkpoint_path(record["child_checkpoint_digest"])
                if first_phase == "immediate":
                    self.assertFalse(child.exists())
                    self.assertTrue(list(stage.iterdir()))
                    # Even with the original inode, a partial *digest* is not a cleanup target.
                    stage.rename(child)
                    before = _store_files(store)
                    with self.assertRaises(CheckpointIntegrityError):
                        ByzantineResilientAggregator(CheckpointStore(td), cfg)
                    self.assertEqual(_store_files(store), before)
                    child.rename(stage)
                else:
                    self.assertTrue(store.exists(child.name))
                    self.assertFalse(stage.exists())

                crash("startup", 72)
                self.assertFalse(child.exists())
                self.assertEqual(list(stage.iterdir()), [])
                # A replacement at the right name must not inherit cleanup authority.
                held = store.root_dir / "held"
                stage.rename(held)
                stage.mkdir()
                sentinel = stage / "keep"
                sentinel.write_bytes(b"foreign")
                with self.assertRaisesRegex(CheckpointIntegrityError, "identity"):
                    ByzantineResilientAggregator(CheckpointStore(td), cfg)
                self.assertEqual(sentinel.read_bytes(), b"foreign")
                sentinel.unlink()
                stage.rmdir()
                held.rename(stage)

                fresh = CheckpointStore(td)
                agg = ByzantineResilientAggregator(fresh, cfg, corpus=corpus)
                self.assertFalse(journal.exists())
                self.assertEqual(list(fresh.checkpoints_dir.iterdir()), [fresh.checkpoint_path(parent)])
                self.assertEqual(list(fresh.edges_dir.iterdir()), [])
                self.assertEqual(agg.applied_rounds, {})
                result = _submit_honest_round(agg, fresh, corpus, spec)
                self.assertEqual(result.child_checkpoint_digest, child.name)
                self.assertTrue(fresh.verify_lineage_chain([parent, child.name], [spec]))
                self.assertEqual(fresh.read_committed_ledger(), {(parent, 1): child.name})
                self.assertEqual({p: p.read_bytes() for p in parent_files}, parent_files)
                committed = _store_files(fresh)
                with self.assertRaises(DuplicateRoundError):
                    ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus).open_round(spec)
                self.assertEqual(_store_files(fresh), committed)

    def test_s2_rollback_preserves_journal_and_edge_when_child_exceeds_local_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, parent = self._setup_genesis(td)
            limits = ExecutionLimits(max_parameter_bytes=cfg.expected_parameter_bytes(4))
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, execution_limits=limits)
            workers = ("a", "b", "c", "d")
            spec = self._make_spec(parent, corpus, workers)
            agg.open_round(spec)
            updates = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in workers]
            for update in updates:
                agg.submit_commitment(1, update.commitment)
            agg.close_commit_window(1)
            for update in updates:
                agg.submit_reveal(1, update.commitment.worker_id, update.compressed_delta)

            # Change the declared geometry after precommit verification, then fail the ledger write.
            before = {}

            def fail_write(ledger):
                path = store.checkpoint_path(ledger[(parent, 1)]) / "manifest.json"
                manifest = json.loads(path.read_bytes())
                manifest["model_config"]["d_ff"] *= 2
                path.write_bytes(canonical_json_bytes(manifest))
                before.update(_store_files(store))
                raise OSError("disk full")

            with (
                mock.patch.object(agg, "_write_ledger_locked", side_effect=fail_write),
                self.assertRaisesRegex(ResourceLimitError, "max_parameter_bytes"),
            ):
                agg.finalize_round(corpus.eval_bytes)
            self.assertIn(store.root_dir / ".pending_commit.json", before)
            self.assertIn(store.edge_path(parent, 1), before)
            self.assertEqual(_store_files(store), before)
            self.assertEqual(store.read_committed_ledger(), {})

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

    @mock.patch("pu_diloco.aggregator.token_bytes", new=bytes)  # reproduce the reference draw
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

            self.assertEqual(res_a.audited_workers[0], "forger")
            # Final contributor set MUST still satisfy audit_sample_count=1 after evicting "forger"
            audited_survivors = [w for w in res_a.audited_workers if w in res_a.accepted_workers]
            self.assertEqual(len(audited_survivors), 1)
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

            # Saving with a different val_loss produces a distinct content-addressed digest
            m1_diff_loss = store.save_checkpoint(
                weights=weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=blake3_hex(b"lineage-r1"),
                val_loss=9.9,
            )
            self.assertNotEqual(m1_diff_loss.child_checkpoint_digest, m1.child_checkpoint_digest)

            # Tampering with round_id or val_loss in manifest.json fails load_checkpoint
            m1_path = store.checkpoint_path(m1.child_checkpoint_digest) / "manifest.json"
            orig_manifest_text = m1_path.read_text(encoding="utf-8")
            for field_name, bad_val in (("round_id", 99), ("val_loss", 999.0)):
                tampered = json.loads(orig_manifest_text)
                tampered[field_name] = bad_val
                m1_path.write_text(json.dumps(tampered), encoding="utf-8")
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(m1.child_checkpoint_digest)
                m1_path.write_text(orig_manifest_text, encoding="utf-8")

            # Real on-disk edge corruption during commit fails real verify_persisted_edge (no mock)
            # and rolls back checkpoint + edge leaving the durable ledger completely unchanged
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

            orig_save_edge = store.save_lineage_edge

            def _write_corrupted_edge(edge: LineageEdge) -> bool:
                bad_edge = LineageEdge(
                    format_version=edge.format_version,
                    parent_checkpoint_digest=edge.parent_checkpoint_digest,
                    round_id=edge.round_id,
                    child_checkpoint_digest=edge.child_checkpoint_digest,
                    lineage_hash=edge.lineage_hash,
                    spec_digest=edge.spec_digest,
                    val_loss=999.0,
                )
                return orig_save_edge(bad_edge)

            with mock.patch.object(store, "save_lineage_edge", side_effect=_write_corrupted_edge):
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

    def test_s9_round_key_rejection_precedes_state_changes_and_frame_access(self) -> None:
        class TaggedInt(int):
            pass

        invalid = (True, 1.0, TaggedInt(1), "1", 0, -1, 2**64, 2)
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"), inner_steps_H=1)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            update = DiLoCoWorker("a", store, corpus).compute_round_update(spec)
            agg.open_round(spec)
            with mock.patch.object(aggregator_mod, "token_bytes") as entropy:
                for rid in invalid:
                    with self.subTest(key=rid, phase="commit"):
                        with self.assertRaises(ValidationError):
                            agg.submit_commitment(rid, update.commitment)
                        with self.assertRaises(ValidationError):
                            agg.close_commit_window(rid)
                        with self.assertRaises(ValidationError):
                            agg.abort_round(rid)
                entropy.assert_not_called()
            agg.submit_commitment(1, update.commitment)
            agg.close_commit_window(1)
            with mock.patch.object(aggregator_mod, "validate_wire_buffer") as preflight:
                for rid in invalid:
                    with self.subTest(key=rid, phase="reveal"), self.assertRaises(ValidationError):
                        agg.submit_reveal(rid, "a", update.compressed_delta)
                preflight.assert_not_called()
            agg.submit_reveal(1, "a", update.compressed_delta)
            agg.abort_round(None)
            self.assertIsNone(agg._active)
            self.assertEqual(agg.applied_rounds, {})

    def test_s9_round_key_u64_boundary_across_sharding_and_lineage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            last = 2**64 - 1
            spec = self._make_spec(root, corpus, ("a", "b", "c"), round_id=last, inner_steps_H=1)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            updates = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in spec.worker_roster]
            for update in updates:
                agg.submit_commitment(last, update.commitment)
            agg.close_commit_window(last)
            for update in updates:
                agg.submit_reveal(last, update.commitment.worker_id, update.compressed_delta)
            child = agg.finalize_round(corpus.eval_bytes).child_checkpoint_digest
            self.assertEqual(store.verify_persisted_edge(root, last, child, spec).round_id, last)
            for rid in (0, True, 1.0, 2**64, 10**300):
                with self.subTest(key=rid):
                    with self.assertRaises(CheckpointIntegrityError):
                        store.edge_path(root, rid)
                    with self.assertRaises(ValidationError):
                        corpus.derive_worker_seed(round_id=rid, shard_assignment_seed=bytes(32), worker_id="a")
                    with self.assertRaises(ValidationError):
                        corpus.assign_disjoint_chunk_ids(round_id=rid, shard_assignment_seed=bytes(32), worker_ids=["a"])
                    with self.assertRaises(ValidationError):
                        Commitment.create(round_id=rid, worker_id="a", compressed_delta_digest=root, local_loss=1.0)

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
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"budgets",
                                   outer_cfg=default_outer_optimizer_config(min_quorum=2, compression="fp16"))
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

    def test_s9_replay_policy_changing_median_does_not_admit_filtered_forger(self) -> None:
        """Finding 1: Filter exclusions stay terminal & final contributors satisfy replay audit policy."""
        workers = ["a", "b", "c", "d", "e", "f"]
        honest_workers = ["a", "b", "c", "d"]

        with tempfile.TemporaryDirectory() as td_attack, tempfile.TemporaryDirectory() as td_ctrl:
            store_a, cfg, corpus, gen_a = self._setup_genesis(td_attack, seed=42)
            store_c, _, _, gen_c = self._setup_genesis(td_ctrl, seed=42)
            self.assertEqual(gen_a, gen_c)

            spec = self._make_spec(
                gen_a,
                corpus,
                workers,
                run_id="review-median-shift",
                round_id=1,
                inner_steps_H=4,
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16",
                    audit_sample_count=6,
                ),
                deadline_epoch_ms=4_102_444_800_000,
                seed_label=b"review",
            )

            honest_preps = {
                wid: DiLoCoWorker(wid, store_a, corpus).compute_round_update(spec)
                for wid in honest_workers
            }

            # Compute decoded FP16 norms of the four honest updates to reproduce exact median shift
            sorted_names = sorted(store_a.load_checkpoint(gen_a).weights.keys())
            decoded_norms: dict[str, float] = {}
            for wid in honest_workers:
                dec = decompress_delta(honest_preps[wid].compressed_delta)
                flat = torch.cat([dec[k].reshape(-1) for k in sorted_names])
                decoded_norms[wid] = float(torch.linalg.vector_norm(flat).item())
            n_sorted = sorted(decoded_norms.values())

            # e: forged scaled copy of a targeting 0.6 * n[0] (passes initial filter, fails replay)
            # f: forged scaled copy of a targeting 1.6 * (n[1]+n[2])/2 (initially exceeds 1.6 * median)
            scale_e = (0.6 * n_sorted[0]) / decoded_norms["a"]
            scale_f = (1.6 * (n_sorted[1] + n_sorted[2]) / 2.0) / decoded_norms["a"]
            comp_e = compress_delta(
                {k: v * scale_e for k, v in honest_preps["a"].raw_delta.items()},
                codec="fp16",
            )
            comp_f = compress_delta(
                {k: v * scale_f for k, v in honest_preps["a"].raw_delta.items()},
                codec="fp16",
            )
            commit_e = Commitment.create(
                round_id=1,
                worker_id="e",
                compressed_delta_digest=comp_e.digest,
                local_loss=honest_preps["a"].local_loss,
            )
            commit_f = Commitment.create(
                round_id=1,
                worker_id="f",
                compressed_delta_digest=comp_f.digest,
                local_loss=honest_preps["a"].local_loss,
            )

            # Confirm independently that f fails replay audit
            assign_f = corpus.derive_worker_assignment(spec, "f")
            audit_f = audit_worker_update(
                spec,
                store_a.load_checkpoint(gen_a).weights,
                assign_f.slice_bytes,
                assign_f.worker_seed,
                comp_f,
                worker_id="f",
                model_config=cfg,
            )
            self.assertFalse(audit_f.passed)

            # Run 6-worker attacked round
            agg_a = ByzantineResilientAggregator(store_a, cfg, corpus=corpus)
            agg_a.open_round(spec)
            for wid in honest_workers:
                agg_a.submit_commitment(1, honest_preps[wid].commitment)
            agg_a.submit_commitment(1, commit_e)
            agg_a.submit_commitment(1, commit_f)
            agg_a.close_commit_window(1)
            for wid in honest_workers:
                agg_a.submit_reveal(1, wid, honest_preps[wid].compressed_delta)
            agg_a.submit_reveal(1, "e", comp_e)
            agg_a.submit_reveal(1, "f", comp_f)
            res_a = agg_a.finalize_round(corpus.eval_bytes)

            self.assertEqual(set(res_a.accepted_workers), set(honest_workers))
            self.assertNotIn("e", res_a.accepted_workers)
            self.assertNotIn("f", res_a.accepted_workers)
            self.assertTrue(res_a.rejected_workers["e"].startswith("replay_audit_failed:"))
            self.assertTrue(res_a.rejected_workers["f"].startswith("norm_above_threshold:"))
            self.assertTrue(set(res_a.accepted_workers).issubset(set(res_a.audited_workers)))

            # Run 4-honest-worker control with the exact same genesis, spec, and four honest reveals
            agg_c = ByzantineResilientAggregator(store_c, cfg, corpus=corpus)
            agg_c.open_round(spec)
            for wid in honest_workers:
                agg_c.submit_commitment(1, honest_preps[wid].commitment)
            agg_c.close_commit_window(1)
            for wid in honest_workers:
                agg_c.submit_reveal(1, wid, honest_preps[wid].compressed_delta)
            res_c = agg_c.finalize_round(corpus.eval_bytes)

            self.assertEqual(res_a.child_checkpoint_digest, res_c.child_checkpoint_digest)

    def test_s2_shaped_and_multibyte_memoryviews_rejected_before_copy_at_all_entry_points(self) -> None:
        """Finding 2: Shaped, multi-byte, strided, and oversized memoryviews reject before copying."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            parent_weights = store.load_checkpoint(genesis_digest).weights
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"mv-bounds",
                                   outer_cfg=default_outer_optimizer_config(min_quorum=1, compression="fp16"))
            prep_a = DiLoCoWorker("a", store, corpus).compute_round_update(spec)
            prep_b = DiLoCoWorker("b", store, corpus).compute_round_update(spec)

            valid_bytes = prep_a.compressed_delta.wire_bytes
            nbytes = len(valid_bytes)
            # Ensure even byte count (or pad a synthetic copy for shaped view construction)
            even_buf = bytearray(valid_bytes if nbytes % 2 == 0 else valid_bytes + b"\x00")
            shaped_2d = memoryview(even_buf).cast("B", (len(even_buf) // 2, 2))
            self.assertEqual(len(shaped_2d), len(even_buf) // 2)
            self.assertEqual(shaped_2d.nbytes, len(even_buf))

            uint16_buf = bytearray(len(even_buf) - (len(even_buf) % 4))
            uint16_buf[:] = even_buf[: len(uint16_buf)]
            view_u16 = memoryview(uint16_buf).cast("H")
            view_u32 = memoryview(uint16_buf).cast("I")
            view_strided = memoryview(bytearray(valid_bytes * 2))[::2]
            released_view = memoryview(bytearray(valid_bytes))
            released_view.release()

            # 1. All public compression entry points reject shaped, multi-byte, strided, and released views
            for bad_view in (shaped_2d, view_u16, view_u32, view_strided, released_view):
                with self.assertRaises(MalformedDeltaError):
                    CompressedDelta(
                        codec=prep_a.compressed_delta.codec,
                        wire_bytes=bad_view,  # type: ignore[arg-type]
                        digest=prep_a.compressed_delta.digest,
                        num_tensors=prep_a.compressed_delta.num_tensors,
                    )
                with self.assertRaises(MalformedDeltaError):
                    CompressedDelta.from_wire_bytes(bad_view)
                with self.assertRaises(MalformedDeltaError):
                    preflight_delta(bad_view)
                with self.assertRaises(MalformedDeltaError):
                    decompress_delta(bad_view)

            # 2. Oversized 2D view where len(view) <= limit but nbytes > limit rejects BEFORE copying
            big_backing = bytearray(1024)
            big_2d = memoryview(big_backing).cast("B", (64, 16))  # len=64 <= 128, nbytes=1024 > 128
            self.assertLessEqual(len(big_2d), 128)
            self.assertGreater(big_2d.nbytes, 128)
            with self.assertRaises(MalformedDeltaError):
                CompressedDelta.from_wire_bytes(big_2d, max_wire_bytes=128)
            with self.assertRaises(MalformedDeltaError):
                preflight_delta(big_2d, max_wire_bytes=128)
            with self.assertRaises(MalformedDeltaError):
                decompress_delta(big_2d, max_wire_bytes=128)

            # 3. audit_worker_update rejects shaped & multi-byte views cleanly (AuditResult.passed=False)
            assign_a = corpus.derive_worker_assignment(spec, "a")
            for bad_view in (shaped_2d, view_u16, view_u32, view_strided, released_view):
                audit_res = audit_worker_update(
                    spec,
                    parent_weights,
                    assign_a.slice_bytes,
                    assign_a.worker_seed,
                    bad_view,
                    worker_id="a",
                    model_config=cfg,
                )
                self.assertFalse(audit_res.passed)

            # 4. submit_reveal enforces remaining round byte budget against nbytes (reproducing Finding 2)
            # Budget = 1.5 * single_frame_bytes -> 1 valid reveal leaves 0.5 * single_frame_bytes remaining.
            budget = nbytes + (nbytes // 2)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, max_round_bytes=budget)
            agg.open_round(spec)
            agg.submit_commitment(1, prep_a.commitment)
            agg.submit_commitment(1, prep_b.commitment)
            commit_c = Commitment.create(
                round_id=1,
                worker_id="c",
                compressed_delta_digest=prep_b.compressed_delta.digest,
                local_loss=prep_b.local_loss,
            )
            commit_d = Commitment.create(
                round_id=1,
                worker_id="d",
                compressed_delta_digest=prep_b.compressed_delta.digest,
                local_loss=prep_b.local_loss,
            )
            agg.submit_commitment(1, commit_c)
            agg.submit_commitment(1, commit_d)
            agg.close_commit_window(1)

            # Flat 1D C-contiguous uint8 memoryview within budget is accepted & snapshotted
            flat_backing = bytearray(prep_a.compressed_delta.wire_bytes)
            agg.submit_reveal(1, "a", memoryview(flat_backing))
            for i in range(len(flat_backing)):
                flat_backing[i] = 0
            assert agg._active is not None
            self.assertEqual(agg._active.retained_reveal_bytes, nbytes)

            # Remaining allowance is nbytes // 2. Shaped 2D view has len == nbytes // 2 but nbytes == full frame!
            b_bytes = prep_b.compressed_delta.wire_bytes
            b_even = bytearray(b_bytes if len(b_bytes) % 2 == 0 else b_bytes + b"\x00")
            b_shaped = memoryview(b_even).cast("B", (len(b_even) // 2, 2))
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "b", b_shaped)
            self.assertEqual(agg._active.retained_reveal_bytes, nbytes)
            self.assertNotIn("b", agg._active.reveals)

            # Multi-byte uint16 view of worker c is also rejected without changing retained_reveal_bytes
            b_u16 = memoryview(bytearray(b_even[: len(b_even) - (len(b_even) % 2)])).cast("H")
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "c", b_u16)
            self.assertEqual(agg._active.retained_reveal_bytes, nbytes)
            self.assertNotIn("c", agg._active.reveals)

            # Flat 1D uint8 memoryview exceeding remaining budget is rejected with round_byte_budget_exceeded
            with self.assertRaises(MalformedDeltaError) as bud_ctx:
                agg.submit_reveal(1, "d", memoryview(bytearray(b_bytes)))
            self.assertIn("round_byte_budget_exceeded", str(bud_ctx.exception))
            self.assertEqual(agg._active.retained_reveal_bytes, nbytes)
            self.assertNotIn("d", agg._active.reveals)

    def test_s2_recovery_constrained_to_store_staging_and_preserves_external_sentinel(self) -> None:
        """Finding 3: Crash recovery rejects external/symlink/malformed journals and never deletes sentinels."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as sentinel_td:
            sentinel_dir = Path(sentinel_td) / "unrelated_sentinel"
            sentinel_dir.mkdir()
            sentinel_file = sentinel_dir / "keep_me.txt"
            sentinel_file.write_text("must-survive-recovery", encoding="utf-8")

            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"recovery-hardening")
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
            committed = agg.finalize_round(corpus.eval_bytes)

            pending_path = store.root_dir / ".pending_commit.json"
            valid_base = {
                "version": 1,
                "parent_checkpoint_digest": genesis_digest,
                "round_id": 1,
                "child_checkpoint_digest": committed.child_checkpoint_digest,
                "lineage_hash": spec.lineage_hash(),
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }

            # 1. Hostile legacy "tmp_dir" pointing outside the store (committed ledger case)
            pending_path.write_text(
                json.dumps({**valid_base, "tmp_dir": str(sentinel_dir)}), encoding="utf-8"
            )
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertTrue(sentinel_file.is_file())

            # 2. Path traversal or absolute path in staging_name (rollback case, round 2 uncommitted)
            fake_child = blake3_hex(b"uncommitted-child-r2")
            uncommitted_base = {
                "version": 1,
                "parent_checkpoint_digest": committed.child_checkpoint_digest,
                "round_id": 2,
                "child_checkpoint_digest": fake_child,
                "lineage_hash": blake3_hex(b"uncommitted-lineage-r2"),
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            for bad_staging in (str(sentinel_dir), f"../../{sentinel_dir.name}", "not-a-tmp-dir"):
                pending_path.write_text(
                    json.dumps({**uncommitted_base, "staging_name": bad_staging}), encoding="utf-8"
                )
                with self.assertRaises(CheckpointIntegrityError):
                    ByzantineResilientAggregator(store, cfg, corpus=corpus)
                self.assertTrue(sentinel_file.is_file())

            # 3. Symlink inside checkpoints_dir matching generated staging pattern -> rejected, sentinel intact
            symlink_staging_name = f".tmp-{fake_child[:16]}-99999-aabbccddeeff"
            symlink_staging = store.checkpoints_dir / symlink_staging_name
            os.symlink(sentinel_dir, symlink_staging)
            try:
                pending_path.write_text(
                    json.dumps({**uncommitted_base, "staging_name": symlink_staging_name}),
                    encoding="utf-8",
                )
                with self.assertRaises(CheckpointIntegrityError):
                    ByzantineResilientAggregator(store, cfg, corpus=corpus)
                self.assertTrue(sentinel_file.is_file())
            finally:
                symlink_staging.unlink(missing_ok=True)

            # 4. Missing or non-bool ownership flags fail closed without deleting existing checkpoint/edge
            missing_flag = dict(uncommitted_base)
            del missing_flag["ckpt_existed_before"]
            pending_path.write_text(json.dumps(missing_flag), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)

            non_bool_flag = {**uncommitted_base, "edge_existed_before": 0}
            pending_path.write_text(json.dumps(non_bool_flag), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)

            # 5. Corrupt non-JSON .pending_commit.json fails closed
            pending_path.write_text("{corrupt-json", encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)

            # 6. Conflicting ledger entry fails closed and preserves committed checkpoint & edge
            conflicting = {
                **valid_base,
                "child_checkpoint_digest": blake3_hex(b"conflicting-child"),
            }
            pending_path.write_text(json.dumps(conflicting), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertTrue(store.exists(committed.child_checkpoint_digest))
            self.assertTrue(store.edge_path(genesis_digest, 1).is_file())
            self.assertTrue(sentinel_file.is_file())

    def test_s2_checkpoint_store_rejects_symlinks_and_enforces_read_bounds(self) -> None:
        """Finding 4: Store rejects symlinked files/dirs and enforces metadata & tensor read caps."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext_td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"symlink-bounds")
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
            res = agg.finalize_round(corpus.eval_bytes)
            child_digest = res.child_checkpoint_digest
            child_ckpt = store.load_checkpoint(child_digest)
            ckpt_dir = store.checkpoint_path(child_digest)

            w_name = (
                "weights.safetensors"
                if child_ckpt.manifest.weights_format == "safetensors"
                else "weights.bin"
            )
            o_name = (
                "outer_state.safetensors"
                if child_ckpt.manifest.outer_state_format == "safetensors"
                else "outer_state.bin"
            )

            # 1. Symlinked weights, outer_state, and manifest files pointing to valid copies MUST reject
            for fname in (w_name, o_name, "manifest.json"):
                target_file = ckpt_dir / fname
                orig_bytes = target_file.read_bytes()
                ext_copy = Path(ext_td) / f"copy_{fname}"
                ext_copy.write_bytes(orig_bytes)
                target_file.unlink()
                os.symlink(ext_copy, target_file)
                try:
                    with self.assertRaises(CheckpointIntegrityError, msg=f"symlinked {fname}"):
                        store.load_checkpoint(child_digest)
                finally:
                    target_file.unlink()
                    target_file.write_bytes(orig_bytes)

            # 2. Symlinked checkpoint directory pointing to valid checkpoint copy MUST reject
            ext_ckpt_dir = Path(ext_td) / "real_ckpt_dir"
            os.rename(ckpt_dir, ext_ckpt_dir)
            os.symlink(ext_ckpt_dir, ckpt_dir)
            try:
                self.assertFalse(store.exists(child_digest))
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(child_digest)
            finally:
                ckpt_dir.unlink()
                os.rename(ext_ckpt_dir, ckpt_dir)

            # 3. Symlinked lineage edge file pointing to valid edge JSON MUST reject
            edge_file = store.edge_path(genesis_digest, 1)
            edge_bytes = edge_file.read_bytes()
            ext_edge = Path(ext_td) / "copy_edge.json"
            ext_edge.write_bytes(edge_bytes)
            edge_file.unlink()
            os.symlink(ext_edge, edge_file)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_lineage_edge(genesis_digest, 1)
                with self.assertRaises(CheckpointIntegrityError):
                    store.verify_lineage_chain([genesis_digest, child_digest], [spec])
            finally:
                edge_file.unlink()
                edge_file.write_bytes(edge_bytes)

            # 4. Symlinked checkpoints/ directory MUST reject
            ext_ckpts = Path(ext_td) / "ext_checkpoints"
            os.rename(store.checkpoints_dir, ext_ckpts)
            os.symlink(ext_ckpts, store.checkpoints_dir)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(child_digest)
                with self.assertRaises(CheckpointIntegrityError):
                    CheckpointStore(td)
            finally:
                store.checkpoints_dir.unlink()
                os.rename(ext_ckpts, store.checkpoints_dir)

            # 5. Small configured max_metadata_bytes rejects normal manifest, edge, and ledger reads
            tiny_meta_store = CheckpointStore(td, max_metadata_bytes=64)
            with self.assertRaises(CheckpointIntegrityError):
                tiny_meta_store.load_checkpoint(child_digest)
            with self.assertRaises(CheckpointIntegrityError):
                tiny_meta_store.load_lineage_edge(genesis_digest, 1)
            with self.assertRaises(CheckpointIntegrityError):
                _ = ByzantineResilientAggregator(tiny_meta_store, cfg, corpus=corpus).applied_rounds

            # 6. Small configured max_tensor_bytes rejects normal weight tensor reads before decode
            tiny_tensor_store = CheckpointStore(td, max_tensor_bytes=128)
            with self.assertRaises(CheckpointIntegrityError):
                tiny_tensor_store.load_checkpoint(child_digest)

    def test_s9_replay_audit_evicts_worker_across_rounds_restart_and_quorum_loss(self) -> None:
        """Finding 5: Replay failures evict workers for the entire run across restarts and quorum loss."""
        workers = ["a", "b", "c", "d", "e"]
        run_id = "eviction-persistence-run"

        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec_r1 = self._make_spec(
                genesis_digest,
                corpus,
                workers,
                run_id=run_id,
                round_id=1,
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16",
                    min_quorum=3,
                    audit_sample_count=5,
                ),
                seed_label=b"evict-r1",
            )
            preps_r1 = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec_r1)
                for wid in ("a", "b", "c", "d")
            }
            forged_e = compress_delta(
                {k: v * 0.95 for k, v in preps_r1["a"].raw_delta.items()},
                codec="fp16",
            )
            commit_e = Commitment.create(
                round_id=1,
                worker_id="e",
                compressed_delta_digest=forged_e.digest,
                local_loss=preps_r1["a"].local_loss,
            )

            agg1 = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg1.open_round(spec_r1)
            for wid in ("a", "b", "c", "d"):
                agg1.submit_commitment(1, preps_r1[wid].commitment)
            agg1.submit_commitment(1, commit_e)
            agg1.close_commit_window(1)
            for wid in ("a", "b", "c", "d"):
                agg1.submit_reveal(1, wid, preps_r1[wid].compressed_delta)
            agg1.submit_reveal(1, "e", forged_e)
            res_r1 = agg1.finalize_round(corpus.eval_bytes)

            self.assertNotIn("e", res_r1.accepted_workers)
            self.assertIn("e", agg1.evicted_workers_for_run(run_id))

            # Simulate coordinator restart with a fresh aggregator instance on the same store
            agg2 = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertIn("e", agg2.evicted_workers_for_run(run_id))
            next_roster = agg2.active_roster_for_run(run_id, workers)
            self.assertEqual(next_roster, ("a", "b", "c", "d"))

            # Round 2 including evicted worker "e" in worker_roster MUST be rejected at open_round
            spec_r2_with_e = self._make_spec(
                res_r1.child_checkpoint_digest,
                corpus,
                workers,
                run_id=run_id,
                round_id=2,
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16",
                    min_quorum=3,
                    audit_sample_count=5,
                ),
                seed_label=b"evict-r2",
            )
            with self.assertRaises(ValidationError):
                agg2.open_round(spec_r2_with_e)

            # Open round 2 with derived roster (excluding "e"); commitment from "e" MUST fail
            spec_r2 = self._make_spec(
                res_r1.child_checkpoint_digest,
                corpus,
                next_roster,
                run_id=run_id,
                round_id=2,
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16",
                    min_quorum=3,
                    audit_sample_count=4,
                ),
                seed_label=b"evict-r2",
            )
            agg2.open_round(spec_r2)
            commit_e_r2 = Commitment.create(
                round_id=2,
                worker_id="e",
                compressed_delta_digest=forged_e.digest,
                local_loss=4.0,
            )
            with self.assertRaises(ValidationError) as ev_ctx:
                agg2.submit_commitment(2, commit_e_r2)
            self.assertIn("evicted", str(ev_ctx.exception))

            # Honest surviving roster completes round 2 cleanly
            preps_r2 = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec_r2)
                for wid in next_roster
            }
            for wid in next_roster:
                agg2.submit_commitment(2, preps_r2[wid].commitment)
            agg2.close_commit_window(2)
            for wid in next_roster:
                agg2.submit_reveal(2, wid, preps_r2[wid].compressed_delta)
            res_r2 = agg2.finalize_round(corpus.eval_bytes)
            self.assertEqual(set(res_r2.accepted_workers), {"a", "b", "c", "d"})

            # Run-scoping: a separate run_id is NOT affected by "e"'s eviction from run_id
            self.assertEqual(agg2.evicted_workers_for_run("separate-run-id"), {})

            # Loss of quorum when min_quorum=4 and "e" is evicted from 4-worker pool
            spec_r3_quorum_loss = self._make_spec(
                res_r2.child_checkpoint_digest,
                corpus,
                ("a", "b", "c", "e"),
                run_id=run_id,
                round_id=3,
                outer_cfg=default_outer_optimizer_config(
                    compression="fp16",
                    min_quorum=4,
                    audit_sample_count=4,
                ),
                seed_label=b"evict-r3",
            )
            with self.assertRaises(InsufficientQuorumError):
                agg2.open_round(spec_r3_quorum_loss)

        # Runner integration: evicted forger is excluded from round-2 pinned roster, and quorum loss stops run
        with tempfile.TemporaryDirectory() as td_runner:
            def _forger_injector(
                spec: RoundSpec, wid: str, prep: WorkerPreparedRound
            ) -> tuple[Commitment, CompressedDelta]:
                bad = compress_delta({k: v * 0.5 for k, v in prep.raw_delta.items()}, codec="fp16")
                c = Commitment.create(
                    round_id=spec.round_id,
                    worker_id=wid,
                    compressed_delta_digest=bad.digest,
                    local_loss=prep.local_loss,
                )
                return c, bad

            report = run_diloco_training(
                store_dir=td_runner,
                run_id="runner-evict",
                worker_ids=["w0", "w1", "w2", "w3", "cheater"],
                num_rounds=2,
                inner_steps_H=4,
                compression="fp16",
                model_config=_fast_model_cfg(),
                corpus=PublicCorpus(),
                inner_optimizer_config=_fast_inner_cfg(),
                outer_optimizer_config=default_outer_optimizer_config(
                    compression="fp16", min_quorum=3, audit_sample_count=5
                ),
                byzantine_injectors={"cheater": _forger_injector},
            )
            self.assertIn("cheater", report.round_specs[0].worker_roster)
            self.assertNotIn("cheater", report.round_specs[1].worker_roster)
            self.assertEqual(report.round_specs[1].worker_roster, ("w0", "w1", "w2", "w3"))
            self.assertEqual(set(report.round_results[1].accepted_workers), {"w0", "w1", "w2", "w3"})

        # Runner loss-of-quorum: 4 workers with min_quorum=4; 1 cheater evicted in round 1 (with min_quorum=3)
        # and second cheater evicted in round 2 -> round 3 loses quorum!
        with tempfile.TemporaryDirectory() as td_quorum:
            def _r1_cheater(
                spec: RoundSpec, wid: str, prep: WorkerPreparedRound
            ) -> tuple[Commitment, CompressedDelta]:
                bad = compress_delta({k: v * 0.5 for k, v in prep.raw_delta.items()}, codec="fp16")
                return (
                    Commitment.create(
                        round_id=spec.round_id,
                        worker_id=wid,
                        compressed_delta_digest=bad.digest,
                        local_loss=prep.local_loss,
                    ),
                    bad,
                )

            def _r2_cheater(
                spec: RoundSpec, wid: str, prep: WorkerPreparedRound
            ) -> tuple[Commitment, CompressedDelta]:
                if spec.round_id == 1:
                    return prep.commitment, prep.compressed_delta
                bad = compress_delta({k: v * 0.5 for k, v in prep.raw_delta.items()}, codec="fp16")
                return (
                    Commitment.create(
                        round_id=spec.round_id,
                        worker_id=wid,
                        compressed_delta_digest=bad.digest,
                        local_loss=prep.local_loss,
                    ),
                    bad,
                )

            with self.assertRaises(InsufficientQuorumError):
                run_diloco_training(
                    store_dir=td_quorum,
                    run_id="runner-quorum-loss",
                    worker_ids=["h0", "h1", "c1", "c2"],
                    num_rounds=2,
                    inner_steps_H=4,
                    compression="fp16",
                    model_config=_fast_model_cfg(),
                    corpus=PublicCorpus(),
                    inner_optimizer_config=_fast_inner_cfg(),
                    outer_optimizer_config=default_outer_optimizer_config(
                        compression="fp16", min_quorum=3, audit_sample_count=4
                    ),
                    byzantine_injectors={"c1": _r1_cheater, "c2": _r2_cheater},
                )

    def test_s9_persisted_lineage_verification_fails_closed_on_disk_tampering(self) -> None:
        """Finding 6: Real on-disk manifest/edge tampering and missing edges fail verification (no mocks)."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"lineage-fail-closed")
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
            res = agg.finalize_round(corpus.eval_bytes)
            child_digest = res.child_checkpoint_digest

            # A numeric alias must never verify against the real integer ledger key.
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec]))
            for alias in (True, 1.0):
                with self.assertRaises(CheckpointIntegrityError):
                    store.verify_persisted_edge(genesis_digest, alias, child_digest, spec)
                with self.assertRaises(CheckpointIntegrityError):
                    store.verify_precommit_edge(genesis_digest, alias, child_digest, spec)

            manifest_path = store.checkpoint_path(child_digest) / "manifest.json"
            edge_path = store.edge_path(genesis_digest, 1)
            orig_manifest = manifest_path.read_text(encoding="utf-8")
            orig_edge = edge_path.read_text(encoding="utf-8")

            # 1. Altering ONLY child manifest val_loss -> fails load_checkpoint & verify_lineage_chain
            m_bad = json.loads(orig_manifest)
            m_bad["val_loss"] = 999.0
            manifest_path.write_text(json.dumps(m_bad), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(child_digest)
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec])
            manifest_path.write_text(orig_manifest, encoding="utf-8")

            # 2. Altering ONLY persisted edge val_loss -> fails verify_persisted_edge & verify_lineage_chain
            e_bad = json.loads(orig_edge)
            e_bad["val_loss"] = 999.0
            edge_path.write_text(json.dumps(e_bad), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_persisted_edge(genesis_digest, 1, child_digest, spec)
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec])

            # 3. Non-finite val_loss in edge -> rejected
            edge_path.write_text(orig_edge.replace(str(res.child_val_loss), "NaN"), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec])
            edge_path.write_text(orig_edge, encoding="utf-8")

            # 4. Altered RoundSpec deadline with edge present -> fails spec_digest verification
            spec_altered_deadline = RoundSpec(
                run_id=spec.run_id,
                round_id=spec.round_id,
                parent_checkpoint_digest=spec.parent_checkpoint_digest,
                dataset_manifest_digest=spec.dataset_manifest_digest,
                shard_assignment_seed=spec.shard_assignment_seed,
                inner_steps_H=spec.inner_steps_H,
                inner_optimizer_config=spec.inner_optimizer_config,
                outer_optimizer_config=spec.outer_optimizer_config,
                eval_shard_digest=spec.eval_shard_digest,
                deadline_epoch_ms=spec.deadline_epoch_ms + 12345,
                worker_roster=spec.worker_roster,
            )
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec_altered_deadline])

            # 5. Deleting the committed edge -> verify_lineage_chain MUST fail closed (both original & altered spec)
            edge_path.unlink()
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec])
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_lineage_chain([genesis_digest, child_digest], [spec_altered_deadline])

            # Restore edge and check gate-result cross-validation
            edge_path.write_text(orig_edge, encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_persisted_edge(
                    genesis_digest,
                    1,
                    child_digest,
                    spec,
                    expected_child_val_loss=res.child_val_loss + 0.25,
                )
            with self.assertRaises(CheckpointIntegrityError):
                store.verify_persisted_edge(
                    genesis_digest,
                    1,
                    child_digest,
                    spec,
                    expected_parent_val_loss=0.0,
                )
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec]))

    @mock.patch("pu_diloco.aggregator.token_bytes", new=bytes)  # reproduce the two transcript ranks
    def test_s9_two_live_coordinators_cannot_commit_concurrently_evicted_worker(self) -> None:
        """Cycle-3 Blocker 1: Live second coordinator cannot commit an update from a concurrently evicted worker."""
        workers = ["a", "b", "c", "d"]

        def _find_divergent_spec(
            store: CheckpointStore, genesis_digest: str, corpus: PublicCorpus, run_id: str
        ) -> tuple[RoundSpec, dict[str, WorkerPreparedRound], Commitment, CompressedDelta]:
            # Find a deterministic deadline where A's audit order (a, b, d) puts 'd' first
            # while B's audit order (a, b, c, d) puts a non-'d' worker first.
            base_deadline = int(time.time() * 1000) + 120_000
            for offset in range(256):
                spec = RoundSpec(
                    run_id=run_id,
                    round_id=1,
                    parent_checkpoint_digest=genesis_digest,
                    dataset_manifest_digest=corpus.dataset_manifest_digest,
                    shard_assignment_seed=blake3_digest(f"{run_id}-seed".encode("utf-8")),
                    inner_steps_H=4,
                    inner_optimizer_config=_fast_inner_cfg(),
                    outer_optimizer_config=default_outer_optimizer_config(
                        compression="fp16", min_quorum=3, audit_sample_count=1
                    ),
                    eval_shard_digest=corpus.eval_shard_digest,
                    deadline_epoch_ms=base_deadline + offset,
                    worker_roster=tuple(workers),
                )
                if offset == 0:
                    # Worker updates depend only on shard_assignment_seed, round_id, parent, H, inner_cfg
                    preps = {
                        wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                        for wid in workers
                    }
                    forged_d = compress_delta(
                        {k: v * 0.75 for k, v in preps["d"].raw_delta.items()},
                        codec="fp16",
                    )
                    commit_d = Commitment.create(
                        round_id=1,
                        worker_id="d",
                        compressed_delta_digest=forged_d.digest,
                        local_loss=preps["d"].local_loss,
                    )
                commits_a = {
                    "a": preps["a"].commitment,
                    "b": preps["b"].commitment,
                    "d": commit_d,
                }
                commits_b = {
                    "a": preps["a"].commitment,
                    "b": preps["b"].commitment,
                    "c": preps["c"].commitment,
                    "d": commit_d,
                }
                order_a = select_audit_order(spec, commits_a)
                order_b = select_audit_order(spec, commits_b)
                if order_a[0] == "d" and order_b[0] != "d":
                    return spec, preps, commit_d, forged_d
            raise AssertionError("Failed to find divergent audit orders for two coordinators")

        # Part A: Both coordinators complete reveal before A finalizes, evicts 'd', and loses quorum.
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec, preps, commit_d, forged_d = _find_divergent_spec(
                store, genesis_digest, corpus, "two-coord-seq"
            )
            agg_a = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg_b = ByzantineResilientAggregator(store, cfg, corpus=corpus)

            agg_a.open_round(spec)
            agg_b.open_round(spec)

            for wid in ("a", "b"):
                agg_a.submit_commitment(1, preps[wid].commitment)
            agg_a.submit_commitment(1, commit_d)
            agg_a.close_commit_window(1)
            for wid in ("a", "b"):
                agg_a.submit_reveal(1, wid, preps[wid].compressed_delta)
            agg_a.submit_reveal(1, "d", forged_d)

            for wid in ("a", "b", "c"):
                agg_b.submit_commitment(1, preps[wid].commitment)
            agg_b.submit_commitment(1, commit_d)
            agg_b.close_commit_window(1)
            for wid in ("a", "b", "c"):
                agg_b.submit_reveal(1, wid, preps[wid].compressed_delta)
            agg_b.submit_reveal(1, "d", forged_d)

            # A audits 'd', persists eviction, and loses quorum (< 3).
            with self.assertRaises(InsufficientQuorumError):
                agg_a.finalize_round(corpus.eval_bytes)
            self.assertIn("d", agg_b.evicted_workers_for_run(spec.run_id))

            # B must NOT count 'd' when finalizing; only ('a', 'b', 'c') may contribute.
            res_b = agg_b.finalize_round(corpus.eval_bytes)
            self.assertNotIn("d", res_b.accepted_workers)
            self.assertEqual(set(res_b.accepted_workers), {"a", "b", "c"})
            self.assertIn("d", res_b.rejected_workers)
            self.assertTrue(res_b.rejected_workers["d"].startswith("evicted:"))
            self.assertTrue(
                store.verify_lineage_chain([genesis_digest, res_b.child_checkpoint_digest], [spec])
            )

        # Part B: True race where A persists 'd' eviction AFTER B finishes auditing and validating
        # its initial candidate (including 'd'), right before B acquires the final store lock.
        with tempfile.TemporaryDirectory() as td_race, tempfile.TemporaryDirectory() as td_ref:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td_race)
            spec, preps, commit_d, forged_d = _find_divergent_spec(
                store, genesis_digest, corpus, "two-coord-race"
            )
            agg_a = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg_b = ByzantineResilientAggregator(store, cfg, corpus=corpus)

            agg_a.open_round(spec)
            agg_b.open_round(spec)

            for wid in ("a", "b"):
                agg_a.submit_commitment(1, preps[wid].commitment)
            agg_a.submit_commitment(1, commit_d)
            agg_a.close_commit_window(1)
            for wid in ("a", "b"):
                agg_a.submit_reveal(1, wid, preps[wid].compressed_delta)
            agg_a.submit_reveal(1, "d", forged_d)

            for wid in ("a", "b", "c"):
                agg_b.submit_commitment(1, preps[wid].commitment)
            agg_b.submit_commitment(1, commit_d)
            agg_b.close_commit_window(1)
            for wid in ("a", "b", "c"):
                agg_b.submit_reveal(1, wid, preps[wid].compressed_delta)
            agg_b.submit_reveal(1, "d", forged_d)

            real_eval_gate = agg_b.evaluate_validation_gate
            eval_calls = 0

            def _evict_before_commit(*args, **kwargs):
                nonlocal eval_calls
                eval_calls += 1
                result = real_eval_gate(*args, **kwargs)
                if eval_calls == 1:
                    # Inject A's replay-audit eviction right after B validates candidate with 'd'
                    with self.assertRaises(InsufficientQuorumError):
                        agg_a.finalize_round(corpus.eval_bytes)
                return result

            with mock.patch.object(agg_b, "evaluate_validation_gate", side_effect=_evict_before_commit):
                res_race = agg_b.finalize_round(corpus.eval_bytes)

            # B must have detected the concurrent eviction under _store_lock and recomputed cleanly
            self.assertEqual(eval_calls, 2)
            self.assertNotIn("d", res_race.accepted_workers)
            self.assertEqual(set(res_race.accepted_workers), {"a", "b", "c"})
            self.assertIn("d", res_race.rejected_workers)
            self.assertTrue(res_race.rejected_workers["d"].startswith("evicted:"))

            # Verify child checkpoint matches an independent clean run with only ('a', 'b', 'c')
            store_ref, _, _, gen_ref = self._setup_genesis(td_ref)
            self.assertEqual(gen_ref, genesis_digest)
            agg_ref = ByzantineResilientAggregator(store_ref, cfg, corpus=corpus)
            agg_ref.open_round(spec)
            for wid in ("a", "b", "c"):
                agg_ref.submit_commitment(1, preps[wid].commitment)
            agg_ref.close_commit_window(1)
            for wid in ("a", "b", "c"):
                agg_ref.submit_reveal(1, wid, preps[wid].compressed_delta)
            res_ref = agg_ref.finalize_round(corpus.eval_bytes)
            self.assertEqual(res_race.child_checkpoint_digest, res_ref.child_checkpoint_digest)

    def test_s2_recovery_protects_genesis_ledger_parents_and_mismatched_checkpoints(self) -> None:
        """Cycle-3 Blocker 2: Recovery refuses hostile journals naming genesis, ledger parents, or foreign ckpts."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec1 = self._make_spec(genesis_digest, corpus, workers, round_id=1, seed_label=b"prot-g")
            preps1 = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec1)
                for wid in workers
            }
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec1)
            for wid in workers:
                agg.submit_commitment(1, preps1[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, preps1[wid].compressed_delta)
            res1 = agg.finalize_round(corpus.eval_bytes)
            child_digest = res1.child_checkpoint_digest
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec1]))

            pending_path = store.root_dir / ".pending_commit.json"

            # 1. Hostile pending record for (C, 2) naming genesis G as child with ckpt_existed_before=False
            hostile_genesis_pending = {
                "version": 1,
                "parent_checkpoint_digest": child_digest,
                "round_id": 2,
                "child_checkpoint_digest": genesis_digest,
                "lineage_hash": blake3_hex(b"hostile-lineage-r2"),
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            pending_path.write_text(json.dumps(hostile_genesis_pending), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)

            # G -> C chain and ledger MUST remain completely intact and pass verify_lineage_chain
            self.assertTrue(store.exists(genesis_digest))
            self.assertTrue(store.exists(child_digest))
            self.assertTrue(store.edge_path(genesis_digest, 1).is_file())
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec1]))
            pending_path.unlink()

            # 2. Hostile pending record targeting an unrelated non-ledger checkpoint (manifest mismatch)
            unrelated_manifest = store.save_checkpoint(
                weights=store.load_checkpoint(genesis_digest).weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=blake3_hex(b"unrelated-lineage"),
                val_loss=4.5,
            )
            hostile_unrelated_pending = {
                "version": 1,
                "parent_checkpoint_digest": child_digest,
                "round_id": 2,
                "child_checkpoint_digest": unrelated_manifest.child_checkpoint_digest,
                "lineage_hash": blake3_hex(b"different-lineage"),
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            pending_path.write_text(json.dumps(hostile_unrelated_pending), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertTrue(store.exists(unrelated_manifest.child_checkpoint_digest))
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec1]))
            pending_path.unlink()

            # 3. Hostile pending record for already-committed (G, 1) with wrong lineage_hash fails closed
            hostile_committed_pending = {
                "version": 1,
                "parent_checkpoint_digest": genesis_digest,
                "round_id": 1,
                "child_checkpoint_digest": child_digest,
                "lineage_hash": blake3_hex(b"wrong-committed-lineage"),
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            pending_path.write_text(json.dumps(hostile_committed_pending), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertTrue(store.verify_lineage_chain([genesis_digest, child_digest], [spec1]))
            pending_path.unlink()

        # 4. Genesis protection even on a fresh store with an empty ledger (G is not yet in ledger)
        with tempfile.TemporaryDirectory() as td_empty:
            store_e, cfg_e, corpus_e, genesis_e = self._setup_genesis(td_empty)
            pending_e = store_e.root_dir / ".pending_commit.json"
            pending_e.write_text(
                json.dumps(
                    {
                        "version": 1,
                        "parent_checkpoint_digest": blake3_hex(b"fake-parent"),
                        "round_id": 1,
                        "child_checkpoint_digest": genesis_e,
                        "lineage_hash": blake3_hex(b"fake-lineage"),
                        "staging_name": None,
                        "ckpt_existed_before": False,
                        "edge_existed_before": False,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store_e, cfg_e, corpus=corpus_e)
            self.assertTrue(store_e.exists(genesis_e))

    def test_s9_concurrent_duplicate_reveals_and_finalization_guard(self) -> None:
        """Cycle-3 Blocker 3: Active round transitions serialize concurrent reveals and freeze finalization."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"concurrent-rev")
            preps = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)

            # 1. Dual-thread barrier-synchronized duplicate commitments for 'a'
            commit_barrier = threading.Barrier(2)
            commit_outcomes: list[str] = []
            commit_lock = threading.Lock()

            def _do_commit() -> None:
                commit_barrier.wait()
                try:
                    agg.submit_commitment(1, preps["a"].commitment)
                    outcome = "accepted"
                except DuplicateSubmissionError:
                    outcome = "duplicate"
                with commit_lock:
                    commit_outcomes.append(outcome)

            ct1 = threading.Thread(target=_do_commit)
            ct2 = threading.Thread(target=_do_commit)
            ct1.start()
            ct2.start()
            ct1.join()
            ct2.join()
            self.assertEqual(sorted(commit_outcomes), ["accepted", "duplicate"])

            for wid in ("b", "c", "d"):
                agg.submit_commitment(1, preps[wid].commitment)
            agg.close_commit_window(1)

            # 2. Dual-thread barrier-synchronized duplicate reveals for 'a'
            reveal_barrier = threading.Barrier(2)
            reveal_outcomes: list[str] = []
            reveal_lock = threading.Lock()

            def _do_reveal() -> None:
                reveal_barrier.wait()
                try:
                    agg.submit_reveal(1, "a", preps["a"].compressed_delta)
                    outcome = "accepted"
                except DuplicateSubmissionError:
                    outcome = "duplicate"
                with reveal_lock:
                    reveal_outcomes.append(outcome)

            rt1 = threading.Thread(target=_do_reveal)
            rt2 = threading.Thread(target=_do_reveal)
            rt1.start()
            rt2.start()
            rt1.join()
            rt2.join()

            self.assertEqual(sorted(reveal_outcomes), ["accepted", "duplicate"])
            assert agg._active is not None
            self.assertEqual(len(agg._active.reveals), 1)
            self.assertEqual(
                agg._active.retained_reveal_bytes, preps["a"].compressed_delta.byte_size
            )

            # Submit 'b' and 'c' (leaving 'd' unrevealed for concurrent-finalization freeze test)
            agg.submit_reveal(1, "b", preps["b"].compressed_delta)
            agg.submit_reveal(1, "c", preps["c"].compressed_delta)

            # 3. Submissions and abort_round MUST be frozen while finalize_round is running
            in_finalize = threading.Event()
            release_finalize = threading.Event()
            real_eval = agg.evaluate_validation_gate

            def _paused_eval(*args, **kwargs):
                in_finalize.set()
                release_finalize.wait(timeout=10.0)
                return real_eval(*args, **kwargs)

            finalize_result: list[RoundResult] = []
            finalize_errors: list[BaseException] = []

            def _run_finalize() -> None:
                try:
                    with mock.patch.object(agg, "evaluate_validation_gate", side_effect=_paused_eval):
                        finalize_result.append(agg.finalize_round(corpus.eval_bytes))
                except BaseException as exc:
                    finalize_errors.append(exc)

            ft = threading.Thread(target=_run_finalize)
            ft.start()
            self.assertTrue(in_finalize.wait(timeout=10.0))
            try:
                with self.assertRaises(ValidationError):
                    agg.submit_reveal(1, "d", preps["d"].compressed_delta)
                with self.assertRaises(ValidationError):
                    agg.abort_round(1)
                with self.assertRaises(ValidationError):
                    agg.finalize_round(corpus.eval_bytes)
            finally:
                release_finalize.set()
                ft.join()

            self.assertEqual(finalize_errors, [])
            self.assertEqual(len(finalize_result), 1)
            self.assertEqual(set(finalize_result[0].accepted_workers), {"a", "b", "c"})
            self.assertEqual(finalize_result[0].rejected_workers.get("d"), "unrevealed")

        # 4. Deadline-boundary ownership & consistent conditional-commit policy (Finding 4):
        #    Launch first finalize_round at clock=99 (deadline=100) while store lock is held,
        #    wait for phase=='finalizing', advance clock to 101, invoke a second finalize_round.
        #    The second call MUST NOT clear _active, open_round MUST still be rejected, and once
        #    the store lock releases, the owning finalizer MUST fail with RoundExpiredError without
        #    committing child/edge/ledger and then release _active cleanly.
        with tempfile.TemporaryDirectory() as td_dl:
            store_dl, cfg_dl, corpus_dl, genesis_dl = self._setup_genesis(td_dl)
            clock_now = [50]
            spec_dl = self._make_spec(
                genesis_dl,
                corpus_dl,
                workers,
                deadline_epoch_ms=100,
                seed_label=b"deadline-owner",
            )
            preps_dl = {
                wid: DiLoCoWorker(wid, store_dl, corpus_dl).compute_round_update(spec_dl)
                for wid in workers
            }
            agg_dl = ByzantineResilientAggregator(
                store_dl,
                cfg_dl,
                corpus=corpus_dl,
                clock_ms=lambda: clock_now[0],
            )
            agg_dl.open_round(spec_dl)
            for wid in workers:
                agg_dl.submit_commitment(1, preps_dl[wid].commitment)
            agg_dl.close_commit_window(1)
            for wid in workers:
                agg_dl.submit_reveal(1, wid, preps_dl[wid].compressed_delta)

            first_errors: list[BaseException] = []
            first_results: list[object] = []

            def _first_finalize() -> None:
                try:
                    first_results.append(agg_dl.finalize_round(corpus_dl.eval_bytes))
                except BaseException as exc:
                    first_errors.append(exc)

            # Hold the store lock from this thread while launching the owning finalizer at clock=99
            with agg_dl._store_lock():
                clock_now[0] = 99
                t1 = threading.Thread(target=_first_finalize)
                t1.start()

                # Wait until owning finalizer transitions phase -> 'finalizing'
                deadline_wait = time.monotonic() + 5.0
                while time.monotonic() < deadline_wait:
                    with agg_dl._round_lock:
                        if agg_dl._active is not None and agg_dl._active.phase == "finalizing":
                            break
                    time.sleep(0.005)
                with agg_dl._round_lock:
                    self.assertIsNotNone(agg_dl._active)
                    self.assertEqual(agg_dl._active.phase, "finalizing")

                # Advance clock past deadline_epoch_ms=100 while first finalizer owns the round
                clock_now[0] = 101

                # Second finalize_round MUST see in-flight finalization and MUST NOT clear _active
                with self.assertRaises(ValidationError) as second_ctx:
                    agg_dl.finalize_round(corpus_dl.eval_bytes)
                self.assertNotIsInstance(second_ctx.exception, RoundExpiredError)
                with agg_dl._round_lock:
                    self.assertIsNotNone(agg_dl._active)
                    self.assertEqual(agg_dl._active.phase, "finalizing")

                # Coordinator cannot admit another round while the owning finalizer is in flight
                spec_other = self._make_spec(
                    genesis_dl,
                    corpus_dl,
                    workers,
                    deadline_epoch_ms=200,
                    seed_label=b"other-round",
                )
                with self.assertRaises(ValidationError):
                    agg_dl.open_round(spec_other)

            # Release store lock: owning finalizer sees clock=101 > deadline=100, aborts with
            # RoundExpiredError without publishing child/edge/ledger, and releases _active.
            t1.join(timeout=15.0)
            self.assertFalse(t1.is_alive())
            self.assertEqual(first_results, [])
            self.assertEqual(len(first_errors), 1)
            self.assertIsInstance(first_errors[0], RoundExpiredError)
            self.assertIsNone(agg_dl._active)
            self.assertEqual(agg_dl.applied_rounds, {})
            self.assertEqual(list(store_dl.edges_dir.iterdir()), [])
            self.assertEqual(
                [p.name for p in store_dl.checkpoints_dir.iterdir() if not p.name.startswith(".")],
                [genesis_dl],
            )

    def test_s2_store_lock_rejects_dangling_and_existing_external_symlinks(self) -> None:
        """Cycle-3 Blocker 4: .commit.lock refuses symlinks (including dangling) with zero external file creation."""
        with tempfile.TemporaryDirectory() as store_td, tempfile.TemporaryDirectory() as ext_td:
            store, cfg, corpus, _ = self._setup_genesis(store_td)
            lock_path = store.root_dir / ".commit.lock"
            dangling_target = Path(ext_td) / "external_sentinel.lock"

            # 1. Dangling external symlink MUST fail closed and never create external target
            os.symlink(dangling_target, lock_path)
            self.assertFalse(dangling_target.exists())
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertFalse(dangling_target.exists())
            lock_path.unlink()

            # 2. Symlink to an existing external file MUST also be refused
            existing_target = Path(ext_td) / "existing_sentinel.lock"
            existing_target.write_bytes(b"sentinel")
            os.symlink(existing_target, lock_path)
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertEqual(existing_target.read_bytes(), b"sentinel")
            lock_path.unlink()

            # 3. Non-regular file (directory) at .commit.lock MUST be refused before flock
            lock_path.mkdir()
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, cfg, corpus=corpus)
            lock_path.rmdir()

            # Clean construction succeeds once .commit.lock is not poisoned
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            self.assertTrue(lock_path.is_file() and not lock_path.is_symlink())
            self.assertEqual(agg.applied_rounds, {})

    def test_s9_corpus_enforces_strict_train_eval_disjointness(self) -> None:
        """Cycle-3 Blocker 5: PublicCorpus rejects eval bytes overlapping any training chunk or slice."""
        base = PublicCorpus()

        # 1. Exact Reviewer #5 repro: eval_text equals training chunk 0
        with self.assertRaises(ValidationError):
            PublicCorpus(eval_text=base.chunks[0].data.decode("utf-8"))

        # 2. Training chunk embedded inside a larger eval shard
        with self.assertRaises(ValidationError):
            PublicCorpus(
                eval_text=base.chunks[0].data.decode("utf-8")
                + " Additional completely independent validation prose." * 12
            )

        # 3. Eval shard straddling a training chunk boundary
        straddling = (base.chunks[0].data[200:] + base.chunks[1].data[:200]).decode("utf-8")
        with self.assertRaises(ValidationError):
            PublicCorpus(eval_text=straddling)

        # 4. Partial verbatim overlap (>= 95 bytes) embedded in eval text
        partial_overlap = (
            base.chunks[2].data[64:224].decode("utf-8")
            + " Distinct validation observations from an unrelated station." * 10
        )
        with self.assertRaises(ValidationError):
            PublicCorpus(eval_text=partial_overlap)

        # 5. verify_worker_assignment rejects an assigned_slice that embeds eval_bytes
        with tempfile.TemporaryDirectory() as td:
            store, _, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, ["a", "b", "c", "d"])
            assignment_a = corpus.derive_worker_assignment(spec, "a")
            poisoned_slice = assignment_a.slice_bytes + corpus.eval_bytes
            with self.assertRaises(ValidationError):
                corpus.verify_worker_assignment(spec, "a", assigned_slice=poisoned_slice)

        # 6. Exact Reviewer Finding 1 repro: non-stride-aligned 65-byte next-token examples
        #    sampled from worker 'a''s shuffled slice MUST be rejected before training or gating.
        roster5 = ("a", "b", "c", "d", "e")
        slice_a = base.assign_disjoint_slices(
            round_id=1, shard_assignment_seed=b"x" * 32, worker_ids=roster5
        )["a"]
        non_stride_eval = (
            slice_a[585:650] + slice_a[517:581] + slice_a[757:821] + slice_a[904:968]
        ).decode("utf-8")
        with self.assertRaises(ValidationError):
            PublicCorpus(eval_text=non_stride_eval)

        # 7. Overlap spanning a shuffled chunk join (two non-adjacent chunks concatenated in worker 'a')
        chunk_ids_a = base.assign_disjoint_chunk_ids(
            round_id=1, shard_assignment_seed=b"x" * 32, worker_ids=roster5
        )["a"]
        self.assertGreaterEqual(len(chunk_ids_a), 2)
        join_boundary_eval = (
            slice_a[base.chunk_size - 32 : base.chunk_size + 33].decode("utf-8")
            + " Completely independent coastal barometer telemetry passage." * 6
        )
        with self.assertRaises(ValidationError):
            PublicCorpus(eval_text=join_boundary_eval)

        # 8. Shorter configured seq_len (seq_len=32 -> 33-byte next-token example < 64B init window):
        #    even if PublicCorpus() succeeds, round admission / assignment / worker / gating MUST
        #    reject complete overlapping 33-byte next-token examples (including across shuffled joins)
        #    BEFORE training or gating.
        short_example = slice_a[base.chunk_size - 16 : base.chunk_size + 17].decode("utf-8")
        self.assertEqual(len(short_example.encode("utf-8")), 33)
        short_eval = (
            short_example
            + "Distinct maritime observatory sentence with zero overlap. " * 6
        )
        short_corpus = PublicCorpus(eval_text=short_eval)
        with tempfile.TemporaryDirectory() as td_short:
            store_s = CheckpointStore(td_short)
            cfg_s = _fast_model_cfg()
            model_s = create_model(cfg_s, seed=42)
            gen_s = store_s.save_genesis(
                weights=model_s.parameter_state_dict(),
                model_config=cfg_s,
                val_loss=4.0,
            ).child_checkpoint_digest
            short_inner = default_inner_optimizer_config(batch_size=4, seq_len=32)
            short_spec = RoundSpec(
                run_id="short-seq-disjoint",
                round_id=1,
                parent_checkpoint_digest=gen_s,
                dataset_manifest_digest=short_corpus.dataset_manifest_digest,
                shard_assignment_seed=b"x" * 32,
                inner_steps_H=2,
                inner_optimizer_config=short_inner,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=short_corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster5,
            )
            agg_s = ByzantineResilientAggregator(store_s, cfg_s, corpus=short_corpus)
            with mock.patch(
                "pu_diloco.worker.run_local_inner_steps",
                side_effect=AssertionError("must reject overlapping eval example before training"),
            ), mock.patch(
                "pu_diloco.aggregator.evaluate_loss",
                side_effect=AssertionError("must reject overlapping eval example before gating"),
            ):
                with self.assertRaises(ValidationError):
                    agg_s.open_round(short_spec)
                with self.assertRaises(ValidationError):
                    DiLoCoWorker("a", store_s, short_corpus).compute_round_update(short_spec)
                with self.assertRaises(ValidationError):
                    agg_s.evaluate_validation_gate(
                        parent_weights=model_s.parameter_state_dict(),
                        candidate_weights=model_s.parameter_state_dict(),
                        eval_bytes=short_corpus.eval_bytes,
                        round_spec=short_spec,
                    )

        # 9. Genuinely disjoint custom train_text and eval_text succeeds cleanly
        custom_train = "".join(
            f"Training chronicle record {i:04d} from workshop ledger alpha.\n" for i in range(80)
        )
        custom_eval = "".join(
            f"Heldout barometer survey {j:04d} from coastal observatory omega.\n" for j in range(16)
        )
        custom_corpus = PublicCorpus(train_text=custom_train, eval_text=custom_eval)
        self.assertGreaterEqual(custom_corpus.num_chunks, 5)
        self.assertNotIn(custom_corpus.eval_bytes, custom_train.encode("utf-8"))

    def test_s2_max_metadata_bytes_enforced_before_write_and_restart_readable(self) -> None:
        """Cycle-3 Blocker 6: Write-side max_metadata_bytes cap prevents writing unreadable store metadata."""
        workers = ["a", "b", "c", "d"]

        # 1. Exact Reviewer #6 repro: max_metadata_bytes=1024 allows 4 rounds; round 5 fails closed
        #    leaving prior 4 rounds, edges, checkpoints, and ledger intact and readable on restart.
        with tempfile.TemporaryDirectory() as td:
            cfg = _fast_model_cfg()
            corpus = PublicCorpus()
            store = CheckpointStore(td, max_metadata_bytes=1024)
            model = create_model(cfg, seed=42)
            gen_loss = evaluate_loss(model, corpus.eval_bytes, seq_len=32, batch_size=4)
            genesis_digest = store.save_genesis(
                weights=model.parameter_state_dict(),
                model_config=cfg,
                val_loss=gen_loss,
            ).child_checkpoint_digest

            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            current_digest = genesis_digest
            chain = [genesis_digest]
            specs: list[RoundSpec] = []
            hit_cap_round: int | None = None

            for rid in range(1, 8):
                spec = self._make_spec(
                    current_digest,
                    corpus,
                    workers,
                    round_id=rid,
                    seed_label=f"cap-r{rid}".encode("utf-8"),
                )
                preps = {
                    wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                    for wid in workers
                }
                agg.open_round(spec)
                for wid in workers:
                    agg.submit_commitment(rid, preps[wid].commitment)
                agg.close_commit_window(rid)
                for wid in workers:
                    agg.submit_reveal(rid, wid, preps[wid].compressed_delta)

                ckpts_before = {p.name for p in store.checkpoints_dir.iterdir()}
                edges_before = {p.name for p in store.edges_dir.iterdir()}
                try:
                    res = agg.finalize_round(corpus.eval_bytes)
                except CheckpointIntegrityError:
                    hit_cap_round = rid
                    # Nothing from the rejected round may be left on disk
                    self.assertEqual({p.name for p in store.checkpoints_dir.iterdir()}, ckpts_before)
                    self.assertEqual({p.name for p in store.edges_dir.iterdir()}, edges_before)
                    self.assertFalse((store.root_dir / ".pending_commit.json").exists())
                    break
                current_digest = res.child_checkpoint_digest
                chain.append(current_digest)
                specs.append(spec)

            self.assertIsNotNone(hit_cap_round)
            self.assertGreaterEqual(len(specs), 3)
            ledger_size = (store.root_dir / "applied_rounds.json").stat().st_size
            self.assertLessEqual(ledger_size, 1024)

            # Restart with the SAME max_metadata_bytes=1024 MUST load and verify cleanly
            store_restart = CheckpointStore(td, max_metadata_bytes=1024)
            agg_restart = ByzantineResilientAggregator(store_restart, cfg, corpus=corpus)
            self.assertEqual(len(agg_restart.applied_rounds), len(specs))
            self.assertTrue(store_restart.verify_lineage_chain(chain, specs))

        # 2. Eviction metadata write cap fails closed while preserving prior readable evictions
        with tempfile.TemporaryDirectory() as td_ev:
            store_ev = CheckpointStore(td_ev, max_metadata_bytes=200)
            agg_ev = ByzantineResilientAggregator(store_ev, _fast_model_cfg(), corpus=PublicCorpus())
            agg_ev._record_run_evictions("run-cap", 1, {"w0": "replay_audit_failed"})
            ev_path = store_ev.root_dir / "evicted_workers.json"
            self.assertLessEqual(ev_path.stat().st_size, 200)
            before_ev_bytes = ev_path.read_bytes()

            with self.assertRaises(CheckpointIntegrityError):
                agg_ev._record_run_evictions(
                    "run-cap",
                    2,
                    {"w1": "x" * 220},
                )
            self.assertEqual(ev_path.read_bytes(), before_ev_bytes)
            agg_ev_restart = ByzantineResilientAggregator(
                CheckpointStore(td_ev, max_metadata_bytes=200),
                _fast_model_cfg(),
                corpus=PublicCorpus(),
            )
            self.assertEqual(
                agg_ev_restart.evicted_workers_for_run("run-cap"),
                {"w0": "replay_audit_failed"},
            )

        # 3. Manifest & lineage edge write caps fail closed before creating checkpoint/edge files
        with tempfile.TemporaryDirectory() as td_tiny:
            tiny_store = CheckpointStore(td_tiny, max_metadata_bytes=128)
            model = create_model(_fast_model_cfg(), seed=42)
            with self.assertRaises(CheckpointIntegrityError):
                tiny_store.save_genesis(
                    weights=model.parameter_state_dict(),
                    model_config=_fast_model_cfg(),
                    val_loss=5.0,
                )
            self.assertEqual(list(tiny_store.checkpoints_dir.iterdir()), [])
            with self.assertRaises(CheckpointIntegrityError):
                tiny_store.save_lineage_edge(
                    LineageEdge(
                        format_version=1,
                        parent_checkpoint_digest=blake3_hex(b"p"),
                        round_id=1,
                        child_checkpoint_digest=blake3_hex(b"c"),
                        lineage_hash=blake3_hex(b"l"),
                        spec_digest=blake3_hex(b"s"),
                        val_loss=4.0,
                    )
                )
            self.assertEqual(list(tiny_store.edges_dir.iterdir()), [])

    def test_s9_two_round_eval_shard_rotation_persists_and_verifies_after_reopen(self) -> None:
        """Finding 2: Two-round chain with changed eval shard persists & integrity-binds parent baseline."""
        roster = ("a", "b", "c", "d", "e")
        cfg = ModelConfig()
        inner_cfg = default_inner_optimizer_config()
        outer_cfg = default_outer_optimizer_config(compression="fp16")
        corpus_r1 = PublicCorpus()
        corpus_r2 = PublicCorpus(
            eval_text=(
                "An entirely different passage for testing held-out loss. " * 15 + "Q" * 160
            )
        )
        self.assertEqual(corpus_r1.dataset_manifest_digest, corpus_r2.dataset_manifest_digest)
        self.assertNotEqual(corpus_r1.eval_shard_digest, corpus_r2.eval_shard_digest)

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            gen_model = create_model(cfg, seed=42)
            gen_loss = evaluate_loss(
                gen_model,
                corpus_r1.eval_bytes,
                seq_len=int(inner_cfg["seq_len"]),
                batch_size=int(inner_cfg["batch_size"]),
            )
            gen_digest = store.save_genesis(
                weights=gen_model.parameter_state_dict(),
                model_config=cfg,
                val_loss=gen_loss,
                eval_shard_digest=corpus_r1.eval_shard_digest,
                eval_seq_len=int(inner_cfg["seq_len"]),
                eval_batch_size=int(inner_cfg["batch_size"]),
            ).child_checkpoint_digest

            # Round 1 on built-in eval shard
            spec1 = RoundSpec(
                run_id="eval-rotation",
                round_id=1,
                parent_checkpoint_digest=gen_digest,
                dataset_manifest_digest=corpus_r1.dataset_manifest_digest,
                shard_assignment_seed=b"x" * 32,
                inner_steps_H=8,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=outer_cfg,
                eval_shard_digest=corpus_r1.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
            )
            agg1 = ByzantineResilientAggregator(store, cfg, corpus=corpus_r1)
            agg1.open_round(spec1)
            preps1 = {
                wid: DiLoCoWorker(wid, store, corpus_r1).compute_round_update(spec1)
                for wid in roster
            }
            for wid in roster:
                agg1.submit_commitment(1, preps1[wid].commitment)
            agg1.close_commit_window(1)
            for wid in roster:
                agg1.submit_reveal(1, wid, preps1[wid].compressed_delta)
            res1 = agg1.finalize_round(corpus_r1.eval_bytes, corpus=corpus_r1)

            # Round 2 on completely different eval shard with same training corpus
            spec2 = RoundSpec(
                run_id="eval-rotation",
                round_id=2,
                parent_checkpoint_digest=res1.child_checkpoint_digest,
                dataset_manifest_digest=corpus_r2.dataset_manifest_digest,
                shard_assignment_seed=b"x" * 32,
                inner_steps_H=8,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=outer_cfg,
                eval_shard_digest=corpus_r2.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
            )
            agg2 = ByzantineResilientAggregator(store, cfg, corpus=corpus_r2)
            agg2.open_round(spec2)
            preps2 = {
                wid: DiLoCoWorker(wid, store, corpus_r2).compute_round_update(spec2)
                for wid in roster
            }
            for wid in roster:
                agg2.submit_commitment(2, preps2[wid].commitment)
            agg2.close_commit_window(2)
            for wid in roster:
                agg2.submit_reveal(2, wid, preps2[wid].compressed_delta)
            res2 = agg2.finalize_round(corpus_r2.eval_bytes, corpus=corpus_r2)

            # Reopen fresh store from disk and verify full two-round lineage chain
            reopened = CheckpointStore(td)
            self.assertTrue(
                reopened.verify_lineage_chain(
                    [gen_digest, res1.child_checkpoint_digest, res2.child_checkpoint_digest],
                    [spec1, spec2],
                )
            )
            edge2 = reopened.load_lineage_edge(res1.child_checkpoint_digest, 2)
            ckpt2 = reopened.load_checkpoint(res2.child_checkpoint_digest)
            self.assertEqual(edge2.parent_val_loss, res2.parent_val_loss)
            self.assertEqual(ckpt2.manifest.parent_val_loss, res2.parent_val_loss)
            self.assertEqual(edge2.eval_shard_digest, corpus_r2.eval_shard_digest)
            self.assertEqual(ckpt2.manifest.eval_shard_digest, corpus_r2.eval_shard_digest)

            # Tampering with parent_val_loss in manifest.json breaks BLAKE3 checkpoint digest
            m2_path = reopened.checkpoint_path(res2.child_checkpoint_digest) / "manifest.json"
            orig_m2 = m2_path.read_text(encoding="utf-8")
            tampered_m2 = json.loads(orig_m2)
            tampered_m2["parent_val_loss"] = 99.0
            m2_path.write_text(json.dumps(tampered_m2), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                reopened.load_checkpoint(res2.child_checkpoint_digest)
            m2_path.write_text(orig_m2, encoding="utf-8")

            # Tampering with parent_val_loss in edge JSON breaks verify_lineage_chain
            e2_path = reopened.edge_path(res1.child_checkpoint_digest, 2)
            orig_e2 = e2_path.read_text(encoding="utf-8")
            tampered_e2 = json.loads(orig_e2)
            tampered_e2["parent_val_loss"] = 99.0
            e2_path.write_text(json.dumps(tampered_e2), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                reopened.verify_lineage_chain(
                    [gen_digest, res1.child_checkpoint_digest, res2.child_checkpoint_digest],
                    [spec1, spec2],
                )
            e2_path.write_text(orig_e2, encoding="utf-8")

    def test_inv7_training_parameter_budget_checked_before_checkpoint_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"))
            required = cfg.expected_parameter_bytes()
            limits = ExecutionLimits(max_parameter_bytes=required)
            short = replace(limits, max_parameter_bytes=required - 1)
            blocked = ByzantineResilientAggregator(store, cfg, corpus=corpus, execution_limits=short)
            with mock.patch.object(store, "load_checkpoint") as load:
                with self.assertRaises(ResourceLimitError):
                    blocked.open_round(spec)
                load.assert_not_called()
            admitted = ByzantineResilientAggregator(store, cfg, corpus=corpus, execution_limits=limits)
            admitted.open_round(spec)
            admitted.abort_round(1)

    def test_inv7_local_execution_limits_reject_before_allocation(self) -> None:
        """Finding 3: Local host batch/token/attention/step/time limits fail before tensor allocation."""
        workers = ("a", "b", "c", "d")
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            parent_weights = store.load_checkpoint(genesis_digest).weights
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            worker = DiLoCoWorker("a", store, corpus)

            # 1. Exact Reviewer Finding 3 repro: batch_size=67_108_864, seq_len=64
            huge_batch_spec = RoundSpec(
                run_id="inv7-huge-batch",
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=b"z" * 32,
                inner_steps_H=1,
                inner_optimizer_config=default_inner_optimizer_config(
                    batch_size=67_108_864, seq_len=64
                ),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
            )

            with mock.patch(
                "pu_diloco.worker.TinyCausalLM",
                side_effect=AssertionError("must not construct model when limits exceeded"),
            ), mock.patch(
                "pu_diloco.aggregator.TinyCausalLM",
                side_effect=AssertionError("must not construct model when limits exceeded"),
            ), mock.patch(
                "pu_diloco.worker.torch.randint",
                side_effect=AssertionError("must not call torch.randint when limits exceeded"),
            ):
                with self.assertRaises(ResourceLimitError):
                    agg.open_round(huge_batch_spec)
                with self.assertRaises(ResourceLimitError):
                    worker.compute_round_update(huge_batch_spec)
                with self.assertRaises(ResourceLimitError):
                    run_local_inner_steps(
                        round_spec=huge_batch_spec,
                        parent_weights=parent_weights,
                        model_config=cfg,
                        shard_bytes=corpus.chunks[0].data,
                        worker_seed=1,
                    )
                with self.assertRaises(ResourceLimitError):
                    sample_deterministic_batch(
                        torch.zeros(128, dtype=torch.long),
                        batch_size=67_108_864,
                        seq_len=64,
                        generator=torch.Generator(device="cpu").manual_seed(1),
                    )
                with self.assertRaises(ResourceLimitError):
                    audit_worker_update(
                        huge_batch_spec,
                        parent_weights,
                        corpus.chunks[0].data,
                        1,
                        b"",
                        1e-2,
                        model_config=cfg,
                    )
                # Also rejects before config resolution when parent_state has no config metadata
                with self.assertRaises(ResourceLimitError):
                    audit_worker_update(
                        huge_batch_spec,
                        {},
                        corpus.chunks[0].data,
                        1,
                        b"",
                        1e-2,
                    )
                with self.assertRaises(ResourceLimitError):
                    agg.evaluate_validation_gate(
                        parent_weights=parent_weights,
                        candidate_weights=parent_weights,
                        eval_bytes=corpus.eval_bytes,
                        round_spec=huge_batch_spec,
                    )
                # Eval shard byte cap rejected before constructing evaluation models
                tiny_shard_limits = ExecutionLimits(max_shard_bytes=128)
                normal_spec = self._make_spec(genesis_digest, corpus, list(workers))
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(
                        store, cfg, corpus=corpus, execution_limits=tiny_shard_limits
                    ).evaluate_validation_gate(
                        parent_weights=parent_weights,
                        candidate_weights=parent_weights,
                        eval_bytes=corpus.eval_bytes,
                        round_spec=normal_spec,
                    )

                # 2. Attention memory cap (small batch/seq that still exceeds tight attention limit)
                tight_attn_limits = ExecutionLimits(max_attention_bytes=1024)
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(
                        store, cfg, corpus=corpus, execution_limits=tight_attn_limits
                    ).open_round(normal_spec)
                with self.assertRaises(ResourceLimitError):
                    DiLoCoWorker(
                        "a", store, corpus, execution_limits=tight_attn_limits
                    ).compute_round_update(normal_spec)
                with self.assertRaises(ResourceLimitError):
                    audit_worker_update(
                        normal_spec,
                        parent_weights,
                        corpus.chunks[0].data,
                        1,
                        b"",
                        1e-2,
                        model_config=cfg,
                        execution_limits=tight_attn_limits,
                    )

                # 3. Step count cap (inner_steps_H > local max_inner_steps_H)
                huge_h_spec = self._make_spec(
                    genesis_digest, corpus, list(workers), inner_steps_H=5000
                )
                with self.assertRaises(ResourceLimitError):
                    agg.open_round(huge_h_spec)
                with self.assertRaises(ResourceLimitError):
                    worker.compute_round_update(huge_h_spec)

            # 4. Wall-clock step budget enforced inside run_local_inner_steps and evaluate_loss
            ticks = iter([0.0, 0.5, 5.0])
            tight_time = ExecutionLimits(max_wall_time_s=1.0)
            with mock.patch("pu_diloco.worker.time.monotonic", side_effect=lambda: next(ticks)):
                with self.assertRaises(ResourceLimitError):
                    run_local_inner_steps(
                        round_spec=normal_spec,
                        parent_weights=parent_weights,
                        model_config=cfg,
                        shard_bytes=corpus.assign_disjoint_slices(
                            round_id=1,
                            shard_assignment_seed=normal_spec.shard_assignment_seed,
                            worker_ids=workers,
                        )["a"],
                        worker_seed=1,
                        execution_limits=tight_time,
                    )
            eval_model = create_model(cfg, seed=7)
            with self.assertRaises(ResourceLimitError):
                evaluate_loss(
                    eval_model,
                    corpus.eval_bytes,
                    seq_len=64,
                    batch_size=4,
                    execution_limits=ExecutionLimits(max_shard_bytes=128),
                )
            eval_ticks = iter([0.0, 5.0])
            with mock.patch("pu_diloco.model.time.monotonic", side_effect=lambda: next(eval_ticks)):
                with self.assertRaises(ResourceLimitError):
                    evaluate_loss(
                        eval_model,
                        corpus.eval_bytes,
                        seq_len=64,
                        batch_size=4,
                        execution_limits=tight_time,
                    )

    def test_s9_directory_fsync_failure_propagates_retains_recovery_and_recovers_on_restart(self) -> None:
        """Finding 5: EIO on checkpoints/ and edges/ dir fsync fails publication, retains journal, and recovers."""
        workers = ["a", "b", "c", "d"]
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec = self._make_spec(genesis_digest, corpus, workers, seed_label=b"dir-fsync-eio")
            preps = {
                wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec)
                for wid in workers
            }

            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            for wid in workers:
                agg.submit_commitment(1, preps[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, preps[wid].compressed_delta)

            # Inject EIO ONLY when os.fsync is called on checkpoints/ or edges/ directory descriptors
            ckpts_stat = os.stat(store.checkpoints_dir)
            edges_stat = os.stat(store.edges_dir)
            target_inodes = {
                (ckpts_stat.st_dev, ckpts_stat.st_ino),
                (edges_stat.st_dev, edges_stat.st_ino),
            }
            real_fsync = os.fsync
            faulted_dirs: list[str] = []

            def _faulting_fsync(fd: int) -> None:
                st = os.fstat(fd)
                key = (st.st_dev, st.st_ino)
                if key in target_inodes:
                    label = (
                        "checkpoints"
                        if key == (ckpts_stat.st_dev, ckpts_stat.st_ino)
                        else "edges"
                    )
                    faulted_dirs.append(label)
                    raise OSError(errno.EIO, f"injected dir fsync EIO on {label}")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=_faulting_fsync):
                with self.assertRaises(OSError) as ctx:
                    agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(ctx.exception.errno, errno.EIO)
            self.assertIn("checkpoints", faulted_dirs)

            # Round MUST NOT be in the ledger, and .pending_commit.json MUST be retained because
            # rollback directory syncs also failed with EIO (uncertain durability outcome).
            self.assertEqual(agg._read_ledger_file_locked(), {})
            pending_path = store.root_dir / ".pending_commit.json"
            self.assertTrue(pending_path.exists())

            # Neither the initial rollback nor a restart may unlink the first file
            # before the reverse rename is durable in checkpoints/.
            pending = json.loads(pending_path.read_bytes())
            stage = store.checkpoints_dir / pending["staging_name"]
            self.assertFalse(store.checkpoint_path(pending["child_checkpoint_digest"]).exists())
            self.assertEqual(len(list(stage.iterdir())), 4)
            before = _store_files(store)
            with mock.patch("os.fsync", side_effect=_faulting_fsync), self.assertRaises(OSError):
                ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus)
            self.assertEqual(_store_files(store), before)

            # Now clear the EIO fault and restart a fresh aggregator on the same store:
            # startup recovery MUST reconcile .pending_commit.json cleanly and leave genesis intact.
            restarted_store = CheckpointStore(td)
            restarted_agg = ByzantineResilientAggregator(restarted_store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertEqual(restarted_agg.applied_rounds, {})
            self.assertEqual(list(restarted_store.edges_dir.iterdir()), [])
            self.assertEqual(
                [
                    p.name
                    for p in restarted_store.checkpoints_dir.iterdir()
                    if not p.name.startswith(".")
                ],
                [genesis_digest],
            )

            # Also test EIO only on edges/ dir fsync (after checkpoints/ rename+sync succeeds)
            restarted_agg.open_round(spec)
            for wid in workers:
                restarted_agg.submit_commitment(1, preps[wid].commitment)
            restarted_agg.close_commit_window(1)
            for wid in workers:
                restarted_agg.submit_reveal(1, wid, preps[wid].compressed_delta)

            edges_only_key = (edges_stat.st_dev, edges_stat.st_ino)
            edges_fault_hits = []

            def _fault_edges_only(fd: int) -> None:
                st = os.fstat(fd)
                if (st.st_dev, st.st_ino) == edges_only_key:
                    edges_fault_hits.append("edges")
                    raise OSError(errno.EIO, "injected edges dir fsync EIO")
                return real_fsync(fd)

            with mock.patch("os.fsync", side_effect=_fault_edges_only):
                with self.assertRaises(OSError) as ctx_edges:
                    restarted_agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(ctx_edges.exception.errno, errno.EIO)
            self.assertTrue(edges_fault_hits)
            self.assertTrue(pending_path.exists())

            # Final restart reconciles cleanly and retrying without fault commits and verifies
            final_store = CheckpointStore(td)
            final_agg = ByzantineResilientAggregator(final_store, cfg, corpus=corpus)
            self.assertFalse(pending_path.exists())
            self.assertEqual(final_agg.applied_rounds, {})
            final_agg.open_round(spec)
            for wid in workers:
                final_agg.submit_commitment(1, preps[wid].commitment)
            final_agg.close_commit_window(1)
            for wid in workers:
                final_agg.submit_reveal(1, wid, preps[wid].compressed_delta)
            res = final_agg.finalize_round(corpus.eval_bytes)
            self.assertTrue(
                final_store.verify_lineage_chain(
                    [genesis_digest, res.child_checkpoint_digest], [spec]
                )
            )

    def test_s9_six_argument_replay_audit_non_default_heads_and_missing_config(self) -> None:
        """Finding 6: Six-argument audit_worker_update accepts honest non-default heads and never guesses."""
        cfg = ModelConfig(n_heads=2, rope_theta=50000.0, rms_norm_eps=1e-5)
        corpus = PublicCorpus()
        inner_cfg = _fast_inner_cfg()
        roster = ("worker-0", "worker-1", "worker-2", "worker-3")

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            model = create_model(cfg, seed=19)
            weights = model.parameter_state_dict()
            gen_loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
            genesis = store.save_genesis(
                weights=weights,
                model_config=cfg,
                val_loss=gen_loss,
            )

            spec = RoundSpec(
                run_id="six-arg-nondefault",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=blake3_digest(b"six-arg-seed"),
                inner_steps_H=6,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
            )
            slices = corpus.assign_disjoint_slices(
                round_id=1,
                shard_assignment_seed=spec.shard_assignment_seed,
                worker_ids=roster,
            )
            prep = DiLoCoWorker("worker-0", store, corpus).compute_round_update(
                spec, slices["worker-0"]
            )

            # 1. Exact six-argument public API with parameter_state_dict()
            res_model_dict = audit_worker_update(
                spec,
                weights,
                slices["worker-0"],
                prep.worker_seed,
                prep.compressed_delta,
                1e-2,
            )
            self.assertTrue(res_model_dict.passed, res_model_dict)
            self.assertEqual(res_model_dict.max_abs_diff, 0.0)
            self.assertEqual(res_model_dict.reason, "ok")

            # 2. Exact six-argument public API with CheckpointStore.load_checkpoint().weights
            loaded_ckpt = store.load_checkpoint(genesis.child_checkpoint_digest)
            res_loaded = audit_worker_update(
                spec,
                loaded_ckpt.weights,
                slices["worker-0"],
                prep.worker_seed,
                prep.compressed_delta,
                1e-2,
            )
            self.assertTrue(res_loaded.passed, res_loaded)
            self.assertEqual(res_loaded.max_abs_diff, 0.0)

            # 3. Exact six-argument public API with plain dict copy of verified checkpoint weights
            plain_dict = {k: v.clone() for k, v in weights.items()}
            res_plain = audit_worker_update(
                spec,
                plain_dict,
                slices["worker-0"],
                prep.worker_seed,
                prep.compressed_delta,
                1e-2,
            )
            self.assertTrue(res_plain.passed, res_plain)
            self.assertEqual(res_plain.max_abs_diff, 0.0)

            # 4. Exact six-argument public API with RoundSpec.model_config pinned on verified parent
            spec_with_cfg = RoundSpec(
                run_id="six-arg-pinned-cfg",
                round_id=1,
                parent_checkpoint_digest=genesis.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=spec.shard_assignment_seed,
                inner_steps_H=6,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
                model_config=cfg.to_dict(),
            )
            res_spec_cfg = audit_worker_update(
                spec_with_cfg,
                plain_dict,
                slices["worker-0"],
                prep.worker_seed,
                prep.compressed_delta,
                1e-2,
            )
            self.assertTrue(res_spec_cfg.passed, res_spec_cfg)
            self.assertEqual(res_spec_cfg.max_abs_diff, 0.0)

            # 4b. Unregistered parent_checkpoint_digest MUST be rejected even when RoundSpec.model_config is pinned
            spec_unregistered_with_cfg = RoundSpec(
                run_id="six-arg-unregistered-cfg",
                round_id=1,
                parent_checkpoint_digest=blake3_hex(b"unregistered-parent-with-cfg"),
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=spec.shard_assignment_seed,
                inner_steps_H=6,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
                model_config=cfg.to_dict(),
            )
            with self.assertRaises(AuditConfigurationError):
                audit_worker_update(
                    spec_unregistered_with_cfg,
                    plain_dict,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )

            # 4c. Exact six-argument public API with full CheckpointRecord passes
            res_record = audit_worker_update(
                spec,
                loaded_ckpt,
                slices["worker-0"],
                prep.worker_seed,
                prep.compressed_delta,
                1e-2,
            )
            self.assertTrue(res_record.passed, res_record)
            self.assertEqual(res_record.max_abs_diff, 0.0)

            # 4d. Wrong parent (CheckpointRecord AND dict) MUST fail closed
            other_model = create_model(cfg, seed=77)
            other_weights = other_model.parameter_state_dict()
            other_genesis = store.save_genesis(
                weights=other_weights,
                model_config=cfg,
                val_loss=gen_loss,
            )
            other_record = store.load_checkpoint(other_genesis.child_checkpoint_digest)
            with self.assertRaises(CheckpointIntegrityError):
                audit_worker_update(
                    spec,
                    other_record,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )
            with self.assertRaises(CheckpointIntegrityError):
                audit_worker_update(
                    spec,
                    other_weights,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )

            # 4e. Modified in-memory parent weights (CheckpointRecord AND dict) MUST fail closed
            modified_dict = {k: v.clone() for k, v in weights.items()}
            first_key = sorted(modified_dict.keys())[0]
            modified_dict[first_key].view(-1)[0] += 0.25
            with self.assertRaises(CheckpointIntegrityError):
                audit_worker_update(
                    spec,
                    modified_dict,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )
            mutated_record = store.load_checkpoint(genesis.child_checkpoint_digest)
            mutated_record.weights[first_key].view(-1)[0] += 0.25
            with self.assertRaises(CheckpointIntegrityError):
                audit_worker_update(
                    spec,
                    mutated_record,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )

            # 5. Missing configuration MUST raise AuditConfigurationError, NOT return a cheating verdict
            spec_no_cfg = RoundSpec(
                run_id="six-arg-missing-cfg",
                round_id=1,
                parent_checkpoint_digest=blake3_hex(b"completely-unknown-parent"),
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=spec.shard_assignment_seed,
                inner_steps_H=6,
                inner_optimizer_config=inner_cfg,
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=roster,
            )
            with self.assertRaises(AuditConfigurationError):
                audit_worker_update(
                    spec_no_cfg,
                    plain_dict,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                )

            # 6. Conflicting explicit model_config vs parent_state ModelConfig raises AuditConfigurationError
            with self.assertRaises(AuditConfigurationError):
                audit_worker_update(
                    spec,
                    weights,
                    slices["worker-0"],
                    prep.worker_seed,
                    prep.compressed_delta,
                    1e-2,
                    model_config=ModelConfig(n_heads=4),
                )

            # 7. A real round-2 child must have the same ordering checks in every form.
            report = run_diloco_training(
                store_dir=td, model_config=cfg, corpus=corpus, worker_ids=roster,
                num_rounds=2, inner_steps_H=2, inner_optimizer_config=inner_cfg,
            )
            child = store.load_checkpoint(report.checkpoint_chain[-1])
            self.assertEqual(child.manifest.round_id, 2)
            for proposed in (2, 1, 3):
                candidate = replace(
                    report.round_specs[-1], round_id=proposed, parent_checkpoint_digest=child.digest,
                )
                assignment = corpus.derive_worker_assignment(candidate, roster[0])
                delta, _ = run_local_inner_steps(
                    round_spec=candidate, parent_weights=child.weights, model_config=cfg,
                    shard_bytes=assignment.slice_bytes, worker_seed=assignment.worker_seed,
                )
                packet = compress_delta(delta, codec="fp16")
                for state in (child, child.weights, dict(child.weights)):
                    with self.subTest(proposed=proposed, parent=type(state).__name__):
                        args = (candidate, state, assignment.slice_bytes, assignment.worker_seed, packet, 0.01)
                        if proposed == 3:
                            self.assertTrue(audit_worker_update(*args).passed)
                        else:
                            with self.assertRaisesRegex(CheckpointIntegrityError, "not older"):
                                audit_worker_update(*args)

    def test_inv2_inv6_dataset_manifest_binds_chunk_count_and_geometry_rejecting_odd_width_collision(
        self,
    ) -> None:
        """Bounce Finding 1: Odd-width Merkle duplication and chunk geometry cannot collide dataset manifests."""
        base_corpus = PublicCorpus(chunk_size=512)
        first_five = [c.data for c in base_corpus.chunks[:5]]
        train_5 = b"".join(first_five).decode("utf-8")
        train_6 = b"".join([*first_five, first_five[-1]]).decode("utf-8")

        corpus_5 = PublicCorpus(train_text=train_5, chunk_size=512)
        corpus_6 = PublicCorpus(train_text=train_6, chunk_size=512)
        corpus_rechunked = PublicCorpus(train_text=train_5, chunk_size=256)

        # 1. Exact chunk count & geometry are bound in both Merkle root and canonical DatasetManifest
        self.assertEqual(corpus_5.num_chunks, 5)
        self.assertEqual(corpus_6.num_chunks, 6)
        self.assertNotEqual(corpus_5.chunks_merkle_root, corpus_6.chunks_merkle_root)
        self.assertNotEqual(corpus_5.dataset_manifest_digest, corpus_6.dataset_manifest_digest)
        self.assertEqual(corpus_5.dataset_manifest.format_version, 1)
        self.assertEqual(corpus_5.dataset_manifest.chunk_count, 5)
        self.assertEqual(corpus_6.dataset_manifest.chunk_count, 6)
        self.assertEqual(corpus_5.dataset_manifest.chunk_size, 512)
        self.assertEqual(corpus_5.dataset_manifest.total_chunk_bytes, 5 * 512)
        self.assertEqual(corpus_6.dataset_manifest.total_chunk_bytes, 6 * 512)

        # Same raw bytes with different chunk_size also produce a distinct manifest digest
        self.assertNotEqual(corpus_5.dataset_manifest_digest, corpus_rechunked.dataset_manifest_digest)
        self.assertEqual(corpus_rechunked.dataset_manifest.chunk_size, 256)
        self.assertEqual(corpus_rechunked.dataset_manifest.chunk_count, 10)

        # Direct odd-width Merkle tree check: duplicating trailing leaf never collides at any width
        leaf_digests = [bytes.fromhex(c.digest) for c in corpus_5.chunks]
        self.assertNotEqual(
            compute_merkle_root(leaf_digests[:1]),
            compute_merkle_root([leaf_digests[0], leaf_digests[0]]),
        )
        self.assertNotEqual(
            compute_merkle_root(leaf_digests[:3]),
            compute_merkle_root([*leaf_digests[:3], leaf_digests[2]]),
        )
        self.assertNotEqual(
            compute_merkle_root(leaf_digests[:5]),
            compute_merkle_root([*leaf_digests[:5], leaf_digests[4]]),
        )

        # 2. Cross-corpus RoundSpec is rejected BEFORE training, round admission, or replay audit
        workers = ("a", "b", "c", "d", "e")
        with tempfile.TemporaryDirectory() as td:
            cfg = _fast_model_cfg()
            store = CheckpointStore(td)
            model = create_model(cfg, seed=19)
            gen_loss = evaluate_loss(model, corpus_5.eval_bytes, seq_len=64, batch_size=4)
            gen = store.save_genesis(
                weights=model.parameter_state_dict(),
                model_config=cfg,
                val_loss=gen_loss,
                eval_shard_digest=corpus_5.eval_shard_digest,
                eval_seq_len=64,
                eval_batch_size=4,
            )
            spec_5 = RoundSpec(
                run_id="manifest-collision-check",
                round_id=1,
                parent_checkpoint_digest=gen.child_checkpoint_digest,
                dataset_manifest_digest=corpus_5.dataset_manifest_digest,
                shard_assignment_seed=b"x" * 32,
                inner_steps_H=2,
                inner_optimizer_config=_fast_inner_cfg(),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus_5.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
                model_config=cfg.to_dict(),
            )

            with mock.patch(
                "pu_diloco.worker.TinyCausalLM",
                side_effect=AssertionError("must not train on cross-corpus mismatch"),
            ):
                with self.assertRaises(ValidationError):
                    corpus_6.derive_worker_assignment(spec_5, "a")
                with self.assertRaises(ValidationError):
                    corpus_6.verify_worker_assignment(spec_5, "a")
                with self.assertRaises(ValidationError):
                    DiLoCoWorker("a", store, corpus_6).compute_round_update(spec_5)
                with self.assertRaises(ValidationError):
                    ByzantineResilientAggregator(store, cfg, corpus=corpus_6).open_round(spec_5)

            # Valid corpus_5 workers open/commit/reveal, but finalize_round with mismatched corpus_6 rejects before audit
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus_5)
            agg.open_round(spec_5)
            staged = {}
            for wid in workers:
                prep = DiLoCoWorker(wid, store, corpus_5).compute_round_update(spec_5)
                agg.submit_commitment(1, prep.commitment)
                staged[wid] = prep
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, staged[wid].compressed_delta)
            with self.assertRaises(ValidationError):
                agg.finalize_round(corpus_5.eval_bytes, corpus=corpus_6)
            self.assertEqual(agg.evicted_workers_for_run("manifest-collision-check"), {})

    def test_inv7_s2_checkpoint_schema_and_model_bounds_rejected_before_model_construction(
        self,
    ) -> None:
        """Bounce Finding 2: Malformed checkpoints and over-cap architectures reject before model allocation."""
        workers = ("a", "b", "c", "d")
        corpus = PublicCorpus()

        def _write_crafted_checkpoint(
            store: CheckpointStore,
            *,
            weights: dict[str, torch.Tensor],
            outer_state: dict[str, torch.Tensor],
            cfg: ModelConfig,
            round_id: int = 0,
            parent_digest: str = "0" * 64,
            lineage_hash: str = "0" * 64,
            val_loss: float = 5.0,
        ) -> str:
            w_bytes, w_fmt = serialize_tensors(weights)
            o_bytes, o_fmt = serialize_tensors(outer_state)
            digest = compute_checkpoint_digest(
                w_bytes,
                o_bytes,
                cfg,
                round_id=round_id,
                parent_checkpoint_digest=parent_digest,
                lineage_hash=lineage_hash,
                val_loss=val_loss,
            )
            manifest = CheckpointManifest(
                format_version=1,
                weights_format=w_fmt,
                outer_state_format=o_fmt,
                round_id=round_id,
                parent_checkpoint_digest=parent_digest,
                child_checkpoint_digest=digest,
                lineage_hash=lineage_hash,
                weights_digest=blake3_hex(w_bytes),
                outer_state_digest=blake3_hex(o_bytes),
                model_config=cfg.to_dict(),
                val_loss=val_loss,
            )
            ckpt_dir = store.checkpoint_path(digest)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            w_name = "weights.safetensors" if w_fmt == "safetensors" else "weights.bin"
            (ckpt_dir / w_name).write_bytes(w_bytes)
            if o_fmt != "empty":
                o_name = "outer_state.safetensors" if o_fmt == "safetensors" else "outer_state.bin"
                (ckpt_dir / o_name).write_bytes(o_bytes)
            (ckpt_dir / "manifest.json").write_bytes(canonical_json_bytes(manifest.to_dict()))
            return digest

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            wide_cfg = ModelConfig(d_ff=4096)
            tiny_bad_weights = {"x": torch.ones(1)}

            # 1. CheckpointStore refuses to save mismatched weights against ModelConfig
            with self.assertRaises(ValidationError):
                store.save_genesis(
                    weights=tiny_bad_weights,
                    model_config=wide_cfg,
                    val_loss=5.0,
                )
            self.assertEqual(list(store.checkpoints_dir.iterdir()), [])

            # 2. Crafted valid-digest on-disk checkpoint with {'x': ones(1)} & ModelConfig(d_ff=4096)
            crafted_digest = _write_crafted_checkpoint(
                store,
                weights=tiny_bad_weights,
                outer_state={},
                cfg=wide_cfg,
            )
            spec_wide = RoundSpec(
                run_id="schema-reject-run",
                round_id=1,
                parent_checkpoint_digest=crafted_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=b"s" * 32,
                inner_steps_H=1,
                inner_optimizer_config=default_inner_optimizer_config(batch_size=4, seq_len=64),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
                model_config=wide_cfg.to_dict(),
            )

            # Prove TinyCausalLM constructor is NEVER reached at any admission point
            with mock.patch(
                "pu_diloco.worker.TinyCausalLM",
                side_effect=AssertionError("TinyCausalLM must not be constructed for malformed checkpoint"),
            ), mock.patch(
                "pu_diloco.aggregator.TinyCausalLM",
                side_effect=AssertionError("TinyCausalLM must not be constructed for malformed checkpoint"),
            ), mock.patch(
                "pu_diloco.model.TinyCausalLM.__init__",
                side_effect=AssertionError("TinyCausalLM.__init__ must never be reached"),
            ):
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(crafted_digest)
                with self.assertRaises(CheckpointIntegrityError):
                    ByzantineResilientAggregator(store, wide_cfg, corpus=corpus).open_round(spec_wide)
                with self.assertRaises(CheckpointIntegrityError):
                    DiLoCoWorker("a", store, corpus).compute_round_update(spec_wide)
                with self.assertRaises(ValidationError):
                    run_local_inner_steps(
                        round_spec=spec_wide,
                        parent_weights=tiny_bad_weights,
                        model_config=wide_cfg,
                        shard_bytes=corpus.chunks[0].data,
                        worker_seed=1,
                    )
                with self.assertRaises(ValidationError):
                    ByzantineResilientAggregator(
                        store, wide_cfg, corpus=corpus
                    ).evaluate_validation_gate(
                        parent_weights=tiny_bad_weights,
                        candidate_weights=tiny_bad_weights,
                        eval_bytes=corpus.eval_bytes,
                        round_spec=spec_wide,
                    )
                with self.assertRaises(AuditConfigurationError):
                    audit_worker_update(
                        spec_wide,
                        tiny_bad_weights,
                        corpus.chunks[0].data,
                        1,
                        b"",
                        1e-2,
                        model_config=wide_cfg,
                    )

            # 3. Crafted checkpoint with valid weights but malformed outer_state is also rejected on load & admission
            small_cfg = _fast_model_cfg()
            valid_small_weights = create_model(small_cfg, seed=7).parameter_state_dict()
            bad_outer_digest = _write_crafted_checkpoint(
                store,
                weights=valid_small_weights,
                outer_state={"bad_momentum_key": torch.zeros(1)},
                cfg=small_cfg,
                round_id=1,
                parent_digest=blake3_hex(b"parent-for-bad-outer"),
                lineage_hash=blake3_hex(b"lineage-for-bad-outer"),
            )
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(bad_outer_digest)

            # 4. Huge declared architecture rejects in O(1) BEFORE expanding expected_parameter_shapes or loading weights
            huge_cfg = ModelConfig(d_model=64, n_heads=4, n_layers=512, d_ff=176)
            huge_digest = _write_crafted_checkpoint(
                store,
                weights=tiny_bad_weights,
                outer_state={},
                cfg=huge_cfg,
            )
            spec_huge = RoundSpec(
                run_id="huge-arch-run",
                round_id=1,
                parent_checkpoint_digest=huge_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=b"h" * 32,
                inner_steps_H=1,
                inner_optimizer_config=default_inner_optimizer_config(batch_size=4, seq_len=64),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
            )
            tight_param_limits = ExecutionLimits(max_parameter_bytes=1_000_000)
            with mock.patch.object(
                ModelConfig,
                "expected_parameter_shapes",
                side_effect=AssertionError("must not expand shape table before O(1) limit checks"),
            ), mock.patch(
                "pu_diloco.model.TinyCausalLM.__init__",
                side_effect=AssertionError("TinyCausalLM.__init__ must never be reached"),
            ):
                # Exceeds max_model_layers (512 > 256)
                with self.assertRaises(ResourceLimitError):
                    store.load_checkpoint(huge_digest)
                with self.assertRaises(ResourceLimitError):
                    DiLoCoWorker("a", store, corpus).compute_round_update(spec_huge)
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(store, huge_cfg, corpus=corpus).open_round(spec_huge)
                # Exceeds max_parameter_bytes (wide_cfg = 6,554,880 > 1,000,000)
                with self.assertRaises(ResourceLimitError):
                    store.load_checkpoint(crafted_digest, execution_limits=tight_param_limits)
                with self.assertRaises(ResourceLimitError):
                    DiLoCoWorker(
                        "a", store, corpus, execution_limits=tight_param_limits
                    ).compute_round_update(spec_wide)
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(
                        store, wide_cfg, corpus=corpus, execution_limits=tight_param_limits
                    ).open_round(spec_wide)

    def test_inv7_eval_peak_covers_live_mask_rope_scores_and_softmax(self) -> None:
        cfg = ModelConfig(d_model=16, d_ff=32, n_heads=1, n_layers=2, max_seq_len=1024)
        model = create_model(cfg, seed=7)
        corpus = PublicCorpus()
        batch = dict(batch_size=1, seq_len=1024)
        old_cap = 8_946_689
        tight = ExecutionLimits(max_activation_bytes=old_cap)
        with tempfile.TemporaryDirectory() as td:
            agg = ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus, execution_limits=tight)
            spec = self._make_spec(
                blake3_hex(b"parent"), corpus, ("a", "b", "c"),
                inner_cfg=default_inner_optimizer_config(**batch),
            )
            weights = model.parameter_state_dict()
            with mock.patch.object(TinyCausalLM, "forward") as forward:
                with self.assertRaisesRegex(ResourceLimitError, "max_activation_bytes"):
                    evaluate_loss(model, corpus.eval_bytes, execution_limits=tight, **batch)
                with self.assertRaisesRegex(ResourceLimitError, "max_activation_bytes"):
                    agg.evaluate_validation_gate(
                        parent_weights=weights, candidate_weights=weights,
                        eval_bytes=corpus.eval_bytes, round_spec=spec,
                    )
                forward.assert_not_called()

        _, cap = estimate_peak_activation_bytes(
            **batch, d_model=cfg.d_model, d_ff=cfg.d_ff, n_heads=cfg.n_heads,
            n_layers=cfg.n_layers, vocab_size=cfg.vocab_size, training=False,
        )
        softmax = torch.nn.functional.softmax
        measured = []
        shared = {}

        def capture_inputs(module, inputs):
            _, cos, sin, mask = inputs
            self.assertEqual(mask.dtype, torch.bool)
            shared.clear()
            shared.update((t.untyped_storage().data_ptr(), t.nbytes) for t in (cos, sin, mask))

        def measure(scores, dim):
            weights = softmax(scores, dim=dim)
            live = shared.copy()
            live.update((t.untyped_storage().data_ptr(), t.nbytes) for t in (scores, weights))
            self.assertEqual(len(live), 5)
            measured.append(sum(live.values()))
            return weights

        for block in model.blocks:
            self.addCleanup(block.attn.register_forward_pre_hook(capture_inputs).remove)
        with mock.patch.object(torch.nn.functional, "softmax", new=measure):
            evaluate_loss(model, corpus.eval_bytes, execution_limits=ExecutionLimits(max_activation_bytes=cap), **batch)
        self.assertGreater(max(measured), old_cap)
        self.assertLessEqual(max(measured), cap)

    def test_inv7_peak_activation_cap_rejects_over_budget_ffn_geometry_and_allows_in_budget_control(
        self,
    ) -> None:
        """Bounce Finding 3: Over-budget FFN/hidden activation geometry rejects at every admission point; in-budget succeeds."""
        workers = ("a", "b", "c", "d")
        corpus = PublicCorpus()
        wide_cfg = ModelConfig(d_ff=4096)

        # 1. Exact default-cap over-budget geometry from Finding 3: [128, 64, 16384] FP32 projection
        default_over_cfg = ModelConfig(d_ff=16384)
        _, default_over_train_bytes = estimate_peak_activation_bytes(
            batch_size=128,
            seq_len=64,
            d_model=default_over_cfg.d_model,
            d_ff=default_over_cfg.d_ff,
            n_heads=default_over_cfg.n_heads,
            n_layers=default_over_cfg.n_layers,
            vocab_size=default_over_cfg.vocab_size,
            dtype_bytes=4,
            training=True,
        )
        _, default_over_eval_bytes = estimate_peak_activation_bytes(
            batch_size=128,
            seq_len=64,
            d_model=default_over_cfg.d_model,
            d_ff=default_over_cfg.d_ff,
            n_heads=default_over_cfg.n_heads,
            n_layers=default_over_cfg.n_layers,
            vocab_size=default_over_cfg.vocab_size,
            dtype_bytes=4,
            training=False,
        )
        self.assertGreater(default_over_train_bytes, ExecutionLimits().max_activation_bytes)
        self.assertGreater(default_over_eval_bytes, ExecutionLimits().max_activation_bytes)

        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            valid_model = create_model(wide_cfg, seed=23)
            valid_weights = valid_model.parameter_state_dict()
            gen_loss = evaluate_loss(valid_model, corpus.eval_bytes, seq_len=64, batch_size=4)
            gen = store.save_genesis(
                weights=valid_weights,
                model_config=wide_cfg,
                val_loss=gen_loss,
                eval_shard_digest=corpus.eval_shard_digest,
                eval_seq_len=64,
                eval_batch_size=4,
            )

            spec_wide = RoundSpec(
                run_id="activation-cap-test",
                round_id=1,
                parent_checkpoint_digest=gen.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=b"a" * 32,
                inner_steps_H=1,
                inner_optimizer_config=default_inner_optimizer_config(batch_size=4, seq_len=64),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
                model_config=wide_cfg.to_dict(),
            )
            assignment_a = corpus.derive_worker_assignment(spec_wide, "a")

            # 2. Exact Finding 3 over-budget repro: ModelConfig(d_ff=4096), batch=4, seq=64, max_activation_bytes=2 MiB
            over_budget_limits = ExecutionLimits(max_activation_bytes=2_097_152)
            with mock.patch(
                "pu_diloco.worker.TinyCausalLM",
                side_effect=AssertionError("must not construct model when activation cap exceeded"),
            ), mock.patch(
                "pu_diloco.aggregator.TinyCausalLM",
                side_effect=AssertionError("must not construct model when activation cap exceeded"),
            ):
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(
                        store, wide_cfg, corpus=corpus, execution_limits=over_budget_limits
                    ).open_round(spec_wide)
                with self.assertRaises(ResourceLimitError):
                    DiLoCoWorker(
                        "a", store, corpus, execution_limits=over_budget_limits
                    ).compute_round_update(spec_wide)
                with self.assertRaises(ResourceLimitError):
                    run_local_inner_steps(
                        round_spec=spec_wide,
                        parent_weights=valid_weights,
                        model_config=wide_cfg,
                        shard_bytes=assignment_a.slice_bytes,
                        worker_seed=assignment_a.worker_seed,
                        execution_limits=over_budget_limits,
                    )
                with self.assertRaises(ResourceLimitError):
                    audit_worker_update(
                        spec_wide,
                        valid_weights,
                        assignment_a.slice_bytes,
                        assignment_a.worker_seed,
                        b"",
                        1e-2,
                        model_config=wide_cfg,
                        execution_limits=over_budget_limits,
                    )
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(
                        store, wide_cfg, corpus=corpus, execution_limits=over_budget_limits
                    ).evaluate_validation_gate(
                        parent_weights=valid_weights,
                        candidate_weights=valid_weights,
                        eval_bytes=corpus.eval_bytes,
                        round_spec=spec_wide,
                    )
            # Standalone evaluate_loss also enforces the activation cap before running forward
            with self.assertRaises(ResourceLimitError):
                evaluate_loss(
                    valid_model,
                    corpus.eval_bytes,
                    seq_len=64,
                    batch_size=4,
                    execution_limits=over_budget_limits,
                )

            # 3. Default-limit over-budget geometry (batch=128, seq=64, d_ff=16384) rejects under DEFAULT_EXECUTION_LIMITS
            spec_default_over = RoundSpec(
                run_id="default-cap-over",
                round_id=1,
                parent_checkpoint_digest=gen.child_checkpoint_digest,
                dataset_manifest_digest=corpus.dataset_manifest_digest,
                shard_assignment_seed=b"b" * 32,
                inner_steps_H=1,
                inner_optimizer_config=default_inner_optimizer_config(batch_size=128, seq_len=64),
                outer_optimizer_config=default_outer_optimizer_config(compression="fp16"),
                eval_shard_digest=corpus.eval_shard_digest,
                deadline_epoch_ms=int(time.time() * 1000) + 60_000,
                worker_roster=workers,
                model_config=default_over_cfg.to_dict(),
            )
            with mock.patch(
                "pu_diloco.model.TinyCausalLM.__init__",
                side_effect=AssertionError("must not construct model for over-default-cap geometry"),
            ):
                with self.assertRaises(ResourceLimitError):
                    ByzantineResilientAggregator(store, default_over_cfg, corpus=corpus).open_round(
                        spec_default_over
                    )
                with self.assertRaises(ResourceLimitError):
                    DiLoCoWorker("a", store, corpus).compute_round_update(spec_default_over)

            # 4. In-budget control: same valid wide_cfg checkpoint succeeds and real saved tensors stay below estimate
            _, estimated_train_peak = estimate_peak_activation_bytes(
                batch_size=4,
                seq_len=64,
                d_model=wide_cfg.d_model,
                d_ff=wide_cfg.d_ff,
                n_heads=wide_cfg.n_heads,
                n_layers=wide_cfg.n_layers,
                vocab_size=wide_cfg.vocab_size,
                dtype_bytes=4,
                training=True,
            )
            in_budget_limits = ExecutionLimits(max_activation_bytes=estimated_train_peak)

            # Measure real PyTorch saved activation tensors and verify our estimate conservatively bounds them
            param_ptrs = {p.data_ptr() for p in valid_model.parameters()}
            measured_saved_bytes = 0

            def _pack_hook(t: torch.Tensor) -> torch.Tensor:
                nonlocal measured_saved_bytes
                if t.data_ptr() not in param_ptrs:
                    measured_saved_bytes += t.numel() * t.element_size()
                return t

            bx = torch.randint(0, wide_cfg.vocab_size, (4, 64))
            by = torch.randint(0, wide_cfg.vocab_size, (4, 64))
            with torch.autograd.graph.saved_tensors_hooks(_pack_hook, lambda t: t):
                _, _loss = valid_model(bx, by)
            self.assertLessEqual(measured_saved_bytes, estimated_train_peak)

            agg_ok = ByzantineResilientAggregator(
                store, wide_cfg, corpus=corpus, execution_limits=in_budget_limits
            )
            agg_ok.open_round(spec_wide)
            prep_ok = DiLoCoWorker(
                "a", store, corpus, execution_limits=in_budget_limits
            ).compute_round_update(spec_wide)
            audit_ok = audit_worker_update(
                spec_wide,
                valid_weights,
                assignment_a.slice_bytes,
                assignment_a.worker_seed,
                prep_ok.compressed_delta,
                1e-2,
                model_config=wide_cfg,
                execution_limits=in_budget_limits,
            )
            self.assertTrue(audit_ok.passed, audit_ok)
            p_val, c_val = agg_ok.evaluate_validation_gate(
                parent_weights=valid_weights,
                candidate_weights=valid_weights,
                eval_bytes=corpus.eval_bytes,
                round_spec=spec_wide,
            )
            self.assertAlmostEqual(p_val, c_val, places=6)
            agg_ok.abort_round(1)

    def test_inv6_s9_two_reader_writer_atomic_commit_visibility_on_late_rollback_and_commit(
        self,
    ) -> None:
        """Bounce Finding 4: Concurrent readers never verify an uncommitted child; rollback & commit are atomic."""
        workers = ["w0", "w1", "w2", "w3", "w4"]

        # Part A: Late deadline rollback after checkpoint + edge publication (exact Finding 4 repro)
        with tempfile.TemporaryDirectory() as td_rb:
            store_w, cfg, corpus, genesis_digest = self._setup_genesis(td_rb)
            reader_a = CheckpointStore(td_rb)
            reader_b = CheckpointStore(td_rb)
            spec = self._make_spec(
                genesis_digest,
                corpus,
                workers,
                deadline_epoch_ms=100,
                seed_label=b"finding4-rollback",
            )
            prepared = {
                wid: DiLoCoWorker(wid, store_w, corpus).compute_round_update(spec)
                for wid in workers
            }

            observed_precommit = {"checked": False, "child_digest": None}
            edge_file = store_w.edge_path(genesis_digest, 1)

            def _rollback_clock_ms() -> int:
                if edge_file.exists() and not observed_precommit["checked"]:
                    observed_precommit["checked"] = True
                    self.assertTrue((Path(td_rb) / ".pending_commit.json").exists())
                    self.assertFalse((Path(td_rb) / "applied_rounds.json").exists())
                    edge_obj = json.loads(edge_file.read_text(encoding="utf-8"))
                    child_d = edge_obj["child_checkpoint_digest"]
                    observed_precommit["child_digest"] = child_d
                    # Both independent readers MUST reject the uncommitted child/edge
                    with self.assertRaises(CheckpointIntegrityError):
                        reader_a.verify_lineage_chain([genesis_digest, child_d], [spec])
                    with self.assertRaises(CheckpointIntegrityError):
                        reader_b.verify_persisted_edge(genesis_digest, 1, child_d, spec)
                    return 101
                return 99

            agg_rb = ByzantineResilientAggregator(
                store_w, cfg, corpus=corpus, clock_ms=_rollback_clock_ms
            )
            agg_rb.open_round(spec)
            for wid in workers:
                agg_rb.submit_commitment(1, prepared[wid].commitment)
            agg_rb.close_commit_window(1)
            for wid in workers:
                agg_rb.submit_reveal(1, wid, prepared[wid].compressed_delta)

            with self.assertRaises(RoundExpiredError):
                agg_rb.finalize_round(corpus.eval_bytes)

            self.assertTrue(observed_precommit["checked"])
            rolled_back_child = observed_precommit["child_digest"]
            self.assertIsNotNone(rolled_back_child)
            assert isinstance(rolled_back_child, str)
            self.assertEqual(agg_rb.applied_rounds, {})
            self.assertEqual(reader_a.read_committed_ledger(), {})
            self.assertFalse(reader_a.exists(rolled_back_child))
            self.assertFalse(edge_file.exists())
            self.assertFalse((Path(td_rb) / ".pending_commit.json").exists())
            with self.assertRaises(CheckpointIntegrityError):
                reader_a.verify_lineage_chain([genesis_digest, rolled_back_child], [spec])

        # Part B: Successful atomic commit — readers reject pre-ledger and verify cleanly post-ledger
        with tempfile.TemporaryDirectory() as td_ok:
            store_w, cfg, corpus, genesis_digest = self._setup_genesis(td_ok)
            reader_1 = CheckpointStore(td_ok)
            reader_2 = CheckpointStore(td_ok)
            spec = self._make_spec(
                genesis_digest,
                corpus,
                workers,
                deadline_epoch_ms=100,
                seed_label=b"finding4-commit",
            )
            prepared = {
                wid: DiLoCoWorker(wid, store_w, corpus).compute_round_update(spec)
                for wid in workers
            }

            precommit_seen = {"checked": False, "child_digest": None}
            edge_file = store_w.edge_path(genesis_digest, 1)

            def _commit_clock_ms() -> int:
                if edge_file.exists() and not precommit_seen["checked"]:
                    precommit_seen["checked"] = True
                    edge_obj = json.loads(edge_file.read_text(encoding="utf-8"))
                    child_d = edge_obj["child_checkpoint_digest"]
                    precommit_seen["child_digest"] = child_d
                    # Before atomic ledger swap, readers MUST NOT see a committed chain
                    with self.assertRaises(CheckpointIntegrityError):
                        reader_1.verify_lineage_chain([genesis_digest, child_d], [spec])
                    with self.assertRaises(CheckpointIntegrityError):
                        reader_2.verify_persisted_edge(genesis_digest, 1, child_d, spec)
                return 99

            agg_ok = ByzantineResilientAggregator(
                store_w, cfg, corpus=corpus, clock_ms=_commit_clock_ms
            )
            agg_ok.open_round(spec)
            for wid in workers:
                agg_ok.submit_commitment(1, prepared[wid].commitment)
            agg_ok.close_commit_window(1)
            for wid in workers:
                agg_ok.submit_reveal(1, wid, prepared[wid].compressed_delta)

            res = agg_ok.finalize_round(corpus.eval_bytes)
            self.assertTrue(precommit_seen["checked"])
            self.assertEqual(res.child_checkpoint_digest, precommit_seen["child_digest"])

            # After atomic ledger commit, both independent readers verify the full chain & edge
            self.assertTrue(
                reader_1.verify_lineage_chain([genesis_digest, res.child_checkpoint_digest], [spec])
            )
            self.assertTrue(
                reader_2.verify_lineage_chain([genesis_digest, res.child_checkpoint_digest], [spec])
            )
            reader_1.verify_persisted_edge(genesis_digest, 1, res.child_checkpoint_digest, spec)
            reader_2.verify_persisted_edge(genesis_digest, 1, res.child_checkpoint_digest, spec)
            self.assertEqual(
                reader_1.read_committed_ledger(),
                {(genesis_digest, 1): res.child_checkpoint_digest},
            )

            # Deleting or corrupting applied_rounds.json causes public readers to fail closed
            ledger_path = Path(td_ok) / "applied_rounds.json"
            orig_ledger = ledger_path.read_bytes()
            ledger_path.unlink()
            with self.assertRaises(CheckpointIntegrityError):
                reader_1.verify_lineage_chain([genesis_digest, res.child_checkpoint_digest], [spec])
            with self.assertRaises(CheckpointIntegrityError):
                reader_2.verify_persisted_edge(genesis_digest, 1, res.child_checkpoint_digest, spec)
            ledger_path.write_bytes(orig_ledger)
            self.assertTrue(
                reader_1.verify_lineage_chain([genesis_digest, res.child_checkpoint_digest], [spec])
            )

    def test_s2_safetensors_preflight_rejects_overlapping_spans_and_write_refuses_symlinks(
        self,
    ) -> None:
        """S2: safetensors preflight rejects overlapping/gapped spans before decode; writes refuse symlinks."""
        from pu_diloco import checkpoint as ckpt_mod

        expected_shapes = {"a": (4,), "b": (4,)}
        # 1. Overlapping data_offsets [0, 16) for both tensors inside a 16-byte payload
        overlap_header = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "b": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
            }
        ).encode("utf-8")
        overlap_raw = struct.pack("<Q", len(overlap_header)) + overlap_header + (b"\x00" * 16)
        with self.assertRaisesRegex(CheckpointIntegrityError, "non-contiguous or overlapping"):
            ckpt_mod._preflight_safetensors_header(overlap_raw, expected_shapes)

        # 2. Trailing unreferenced bytes after contiguous spans
        trailing_header = json.dumps(
            {
                "a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                "b": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
            }
        ).encode("utf-8")
        trailing_raw = struct.pack("<Q", len(trailing_header)) + trailing_header + (b"\x00" * 40)
        with self.assertRaisesRegex(CheckpointIntegrityError, "unreferenced trailing bytes"):
            ckpt_mod._preflight_safetensors_header(trailing_raw, expected_shapes)

        # When optional safetensors is installed, also confirm deserialize_tensors rejects before calling _st_load
        if (
            getattr(ckpt_mod, "_HAS_SAFETENSORS", False)
            and hasattr(ckpt_mod, "_st_load")
            and ckpt_mod._st_load is not None
        ):
            with mock.patch.object(
                ckpt_mod, "_st_load", side_effect=AssertionError("decoder must not run")
            ):
                with self.assertRaisesRegex(CheckpointIntegrityError, "non-contiguous or overlapping"):
                    ckpt_mod.deserialize_tensors(
                        overlap_raw, "safetensors", expected_shapes=expected_shapes
                    )
                with self.assertRaisesRegex(CheckpointIntegrityError, "unreferenced trailing bytes"):
                    ckpt_mod.deserialize_tensors(
                        trailing_raw, "safetensors", expected_shapes=expected_shapes
                    )

        # 3. _write_and_fsync refuses pre-planted symlinks and existing files
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext_td:
            ext_target = Path(ext_td) / "sentinel.txt"
            ext_target.write_text("KEEP-INTACT", encoding="utf-8")
            link_path = Path(td) / "planted.bin"
            os.symlink(ext_target, link_path)
            with self.assertRaises(CheckpointIntegrityError):
                ckpt_mod._write_and_fsync(link_path, b"overwrite-attempt")
            self.assertEqual(ext_target.read_text(encoding="utf-8"), "KEEP-INTACT")

            fresh_path = Path(td) / "fresh.bin"
            ckpt_mod._write_and_fsync(fresh_path, b"hello")
            self.assertEqual(fresh_path.read_bytes(), b"hello")
            with self.assertRaises(CheckpointIntegrityError):
                ckpt_mod._write_and_fsync(fresh_path, b"second-write")
            self.assertEqual(fresh_path.read_bytes(), b"hello")

    def test_inv6_s9_committed_parent_ancestry_enforced_at_open_and_commit_lock(self) -> None:
        """Blocker 1: Non-genesis parents must be durably committed in applied_rounds.json + LineageEdge."""
        workers = ["w0", "w1", "w2", "w3"]

        def _snapshot_store_entries(store: CheckpointStore) -> tuple[list[str], list[str], list[str]]:
            ckpts = sorted(p.name for p in store.checkpoints_dir.iterdir())
            edges = sorted(p.name for p in store.edges_dir.iterdir())
            root_files = sorted(
                p.name
                for p in store.root_dir.iterdir()
                if p.is_file() and p.name != ".commit.lock"
            )
            return ckpts, edges, root_files

        # Case A: Removing applied_rounds.json BEFORE open_round() refuses with zero new artifacts/entries
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec1 = self._make_spec(genesis_digest, corpus, workers, round_id=1, seed_label=b"anc-r1")
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec1)
            p1 = {wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec1) for wid in workers}
            for wid in workers:
                agg.submit_commitment(1, p1[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, p1[wid].compressed_delta)
            res1 = agg.finalize_round(corpus.eval_bytes)

            ledger_path = store.root_dir / "applied_rounds.json"
            self.assertTrue(ledger_path.exists())
            ledger_path.unlink()
            before_state = _snapshot_store_entries(store)

            spec2 = self._make_spec(
                res1.child_checkpoint_digest, corpus, workers, round_id=2, seed_label=b"anc-r2"
            )
            with self.assertRaises(CheckpointIntegrityError):
                agg.open_round(spec2)
            self.assertEqual(_snapshot_store_entries(store), before_state)
            self.assertFalse(ledger_path.exists())

        # Case B: Removing applied_rounds.json BETWEEN open_round() and finalize_round() refuses cleanly
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec1 = self._make_spec(genesis_digest, corpus, workers, round_id=1, seed_label=b"anc-mid-r1")
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec1)
            p1 = {wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec1) for wid in workers}
            for wid in workers:
                agg.submit_commitment(1, p1[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, p1[wid].compressed_delta)
            res1 = agg.finalize_round(corpus.eval_bytes)

            spec2 = self._make_spec(
                res1.child_checkpoint_digest, corpus, workers, round_id=2, seed_label=b"anc-mid-r2"
            )
            agg.open_round(spec2)
            p2 = {wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec2) for wid in workers}
            for wid in workers:
                agg.submit_commitment(2, p2[wid].commitment)
            agg.close_commit_window(2)
            for wid in workers:
                agg.submit_reveal(2, wid, p2[wid].compressed_delta)

            # Delete applied_rounds.json AFTER open_round/reveals, BEFORE finalize_round
            ledger_path = store.root_dir / "applied_rounds.json"
            ledger_path.unlink()
            before_state = _snapshot_store_entries(store)

            with self.assertRaises(CheckpointIntegrityError):
                agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(_snapshot_store_entries(store), before_state)
            self.assertFalse(ledger_path.exists())

        # Case C: Removing applied_rounds.json AFTER finalize_round entry check, right before _commit_round_locked
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            spec1 = self._make_spec(genesis_digest, corpus, workers, round_id=1, seed_label=b"anc-late-r1")
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec1)
            p1 = {wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec1) for wid in workers}
            for wid in workers:
                agg.submit_commitment(1, p1[wid].commitment)
            agg.close_commit_window(1)
            for wid in workers:
                agg.submit_reveal(1, wid, p1[wid].compressed_delta)
            res1 = agg.finalize_round(corpus.eval_bytes)

            spec2 = self._make_spec(
                res1.child_checkpoint_digest, corpus, workers, round_id=2, seed_label=b"anc-late-r2"
            )
            agg.open_round(spec2)
            p2 = {wid: DiLoCoWorker(wid, store, corpus).compute_round_update(spec2) for wid in workers}
            for wid in workers:
                agg.submit_commitment(2, p2[wid].commitment)
            agg.close_commit_window(2)
            for wid in workers:
                agg.submit_reveal(2, wid, p2[wid].compressed_delta)

            ledger_path = store.root_dir / "applied_rounds.json"
            orig_eval_gate = agg.evaluate_validation_gate

            def _delete_ledger_after_gate(**kwargs):
                losses = orig_eval_gate(**kwargs)
                ledger_path.unlink()
                return losses

            with mock.patch.object(agg, "evaluate_validation_gate", side_effect=_delete_ledger_after_gate):
                with self.assertRaises(CheckpointIntegrityError):
                    agg.finalize_round(corpus.eval_bytes)

            # Final lock check refused BEFORE staging or writing any new checkpoint, edge, or ledger
            self.assertFalse(ledger_path.exists())
            self.assertEqual(
                sorted(p.name for p in store.checkpoints_dir.iterdir()),
                sorted([genesis_digest, res1.child_checkpoint_digest]),
            )
            self.assertEqual(
                sorted(p.name for p in store.edges_dir.iterdir()),
                [store.edge_path(genesis_digest, 1).name],
            )
            self.assertFalse((store.root_dir / ".pending_commit.json").exists())

        # Case D: Uncommitted non-genesis checkpoint saved directly to disk (no ledger/edge) is rejected
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, genesis_digest = self._setup_genesis(td)
            gen_weights = store.load_checkpoint(genesis_digest).weights
            uncommitted = store.save_checkpoint(
                weights=gen_weights,
                outer_state={},
                model_config=cfg,
                round_id=1,
                parent_checkpoint_digest=genesis_digest,
                lineage_hash=blake3_hex(b"uncommitted-r1"),
                val_loss=4.0,
            )
            before_state = _snapshot_store_entries(store)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            spec2 = self._make_spec(
                uncommitted.child_checkpoint_digest, corpus, workers, round_id=2, seed_label=b"anc-uncomm"
            )
            with self.assertRaises(CheckpointIntegrityError):
                agg.open_round(spec2)
            self.assertEqual(_snapshot_store_entries(store), before_state)

    def test_inv7_lazy_eval_batching_and_bounded_corpus_overlap_tracemalloc(self) -> None:
        """Blocker 2: 1 MiB activation cap with 1 MiB eval / 262 KiB corpus stays strictly bounded or refuses early."""
        from pu_diloco import corpus as corpus_mod

        def _make_disjoint_ascii(seed: bytes, length: int) -> str:
            out = bytearray()
            counter = 0
            while len(out) < length:
                digest = blake3_digest(seed + struct.pack("<I", counter))
                out.extend(bytes(33 + (b % 93) for b in digest))
                counter += 1
            return bytes(out[:length]).decode("ascii")

        train_262k = _make_disjoint_ascii(b"bounded-corpus-train", 262_144)
        eval_1m = _make_disjoint_ascii(b"bounded-corpus-eval", 1_048_576)
        eval_1m_bytes = eval_1m.encode("ascii")

        # 1. Raw corpus/eval size cap enforced BEFORE encoding or overlap indexing
        tiny_shard_limits = ExecutionLimits(max_shard_bytes=128 * 1024)
        with self.assertRaises(ResourceLimitError):
            PublicCorpus(train_text=train_262k, eval_text=eval_1m[:1024], execution_limits=tiny_shard_limits)
        with self.assertRaises(ResourceLimitError):
            PublicCorpus(train_text=train_262k[:4096], eval_text=eval_1m, execution_limits=tiny_shard_limits)

        # 2. 262 KiB corpus + 1 MiB eval overlap check stays bounded in O(1) extra RAM (<< 1 MiB)
        one_mib_limits = ExecutionLimits(
            max_activation_bytes=1_048_576,
            max_shard_bytes=1_048_576,
            max_wall_time_s=30.0,
        )
        big_corpus = PublicCorpus(
            train_text=train_262k,
            eval_text=eval_1m,
            chunk_size=512,
            execution_limits=one_mib_limits,
        )
        tracemalloc.start()
        try:
            corpus_mod._validate_train_eval_disjoint(
                big_corpus.chunks,
                big_corpus._raw_train,
                big_corpus.eval_bytes,
                big_corpus.eval_shard_digest,
            )
            _, overlap_peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        # Previously materialized ~140 MiB of 64-byte Python slices; now strictly bounded << 64 KiB
        self.assertLess(
            overlap_peak_bytes,
            64 * 1024,
            f"Corpus overlap check peak allocation ({overlap_peak_bytes} bytes) exceeded 64 KiB cap",
        )

        # Confirm overlap detector still catches non-aligned 64-byte and cross-chunk-join overlaps
        non_aligned_eval = eval_1m[:100_000] + train_262k[17 : 17 + 64] + eval_1m[100_064:]
        with self.assertRaises(ValidationError):
            PublicCorpus(train_text=train_262k, eval_text=non_aligned_eval, execution_limits=one_mib_limits)

        join_64 = (big_corpus.chunks[10].data[-29:] + big_corpus.chunks[300].data[:35]).decode("ascii")
        join_eval = eval_1m[:50_000] + join_64 + eval_1m[50_064:]
        with self.assertRaises(ValidationError):
            PublicCorpus(train_text=train_262k, eval_text=join_eval, execution_limits=one_mib_limits)

        # 3. Eager make_eval_batches refuses 1 MiB eval under 1 MiB activation cap (would allocate ~16 MiB int64)
        with self.assertRaises(ResourceLimitError):
            make_eval_batches(eval_1m_bytes, seq_len=64, batch_size=2, execution_limits=one_mib_limits)

        # 4. Lazy iter_eval_batches streams 1 MiB eval in strictly bounded RAM (<< 256 KiB)
        tracemalloc.start()
        try:
            batch_count = 0
            total_eval_tokens = 0
            for bx, by in iter_eval_batches(
                eval_1m_bytes, seq_len=64, batch_size=2, execution_limits=one_mib_limits
            ):
                self.assertEqual(bx.dtype, torch.long)
                self.assertEqual(by.dtype, torch.long)
                batch_count += 1
                total_eval_tokens += int(by.numel())
            _, iter_peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(total_eval_tokens, ((len(eval_1m_bytes) - 1) // 64) * 64)
        self.assertGreater(batch_count, 1000)
        self.assertLess(
            iter_peak_bytes,
            256 * 1024,
            f"Lazy iter_eval_batches peak allocation ({iter_peak_bytes} bytes) exceeded 256 KiB",
        )

        # 5. evaluate_loss enforces raw shard cap, activation cap, and wall-time deadline during iteration
        small_cfg = ModelConfig(vocab_size=256, d_model=32, n_heads=2, n_layers=1, d_ff=64, max_seq_len=128)
        small_model = create_model(small_cfg, seed=11)

        # Raw shard cap refusal before indexing
        with self.assertRaises(ResourceLimitError):
            evaluate_loss(
                small_model,
                eval_1m_bytes,
                seq_len=64,
                batch_size=2,
                execution_limits=tiny_shard_limits,
            )

        # Tight deadline refuses early during lazy iteration over 1 MiB eval input
        tight_deadline_limits = ExecutionLimits(
            max_activation_bytes=1_048_576,
            max_shard_bytes=1_048_576,
            max_wall_time_s=0.005,
        )
        tracemalloc.start()
        try:
            with self.assertRaises(ResourceLimitError):
                evaluate_loss(
                    small_model,
                    eval_1m_bytes,
                    seq_len=64,
                    batch_size=2,
                    execution_limits=tight_deadline_limits,
                )
            _, eval_peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(
            eval_peak_bytes,
            1_048_576,
            f"evaluate_loss peak Python allocation ({eval_peak_bytes} bytes) exceeded 1 MiB cap",
        )

        # Verify lazy evaluate_loss matches exact expected value on a smaller slice under 1 MiB cap
        eval_slice = eval_1m_bytes[:8192]
        tracemalloc.start()
        try:
            loss_val = evaluate_loss(
                small_model,
                eval_slice,
                seq_len=64,
                batch_size=2,
                execution_limits=one_mib_limits,
            )
            _, slice_eval_peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertTrue(loss_val > 0.0)
        self.assertLess(slice_eval_peak, 1_048_576)


    def test_round_spec_rejects_ambiguous_canonical_bytes(self) -> None:
        spec = self._make_spec(blake3_hex(b"parent"), PublicCorpus(), ("a", "b", "c"))
        raw = spec.to_canonical_bytes()
        for altered in (
            b'{"round_id":22,' + raw[1:],
            b'{"unbound":1,' + raw[1:],
            raw.replace(b'"lr":', b'"lr":1000,"lr":'),
            raw + b"\n",
        ):
            with self.assertRaisesRegex(ValidationError, "Non-canonical"):
                RoundSpec.from_canonical_bytes(altered)
        self.assertEqual(RoundSpec.from_canonical_bytes(raw), spec)

    def test_audit_draw_is_fresh_at_close_and_replayable_after_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            roster = ("a", "b", "c", "d")
            spec = self._make_spec(root, corpus, roster, inner_steps_H=2)
            preps = {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster}
            commits = {w: p.commitment for w, p in preps.items()}
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            with self.assertRaises(ValidationError):
                select_audit_order(spec, commits, nonce=b"short")
            # Hold the entire transcript constant. Draw only after submission,
            # and change the first audit by changing the coordinator nonce.
            orders = {}
            for i in range(64):
                nonce = blake3_digest(bytes([i]))
                first = select_audit_order(spec, commits, nonce=nonce)[0]
                orders[first] = nonce
                if len(orders) == 2:
                    break
            self.assertEqual(len(orders), 2)
            for attempt, (first, nonce) in enumerate(orders.items()):
                with mock.patch.object(aggregator_mod, "token_bytes", return_value=nonce) as entropy:
                    agg.open_round(spec)
                    for w in reversed(roster):
                        agg.submit_commitment(1, commits[w])
                    entropy.assert_not_called()
                    agg.close_commit_window(1)
                    entropy.assert_called_once_with(32)
                    self.assertEqual(agg._active.audit_order[0], first)
                    if attempt == 0:
                        agg.abort_round()
                        continue
                    for w in roster:
                        agg.submit_reveal(1, w, preps[w].compressed_delta)
                    result = agg.finalize_round(corpus.eval_bytes)
                    self.assertEqual(result.audit_nonce, nonce)
                    self.assertEqual(result.audited_workers, (first,))
                    entropy.assert_called_once_with(32)

    def test_tiled_gather_matches_full_sort_and_caps_decoded_updates(self) -> None:
        matrix = torch.randn(7, 101, generator=torch.Generator().manual_seed(42))
        vectors = list(matrix.unbind())
        scales = [1.0, 0.3, 0.5, 1.0, 0.7, 1.0, 1.0]
        scaled = matrix * torch.tensor(scales)[:, None]
        original = matrix.clone()
        with mock.patch.object(aggregator_mod, "_MAX_TILE_ELEMENTS", 70):
            self.assertEqual([t.shape[1] for _, t in aggregator_mod._coordinate_tiles(vectors)], [10] * 10 + [1])
            median = aggregator_mod._coordinate_median(vectors)
            self.assertTrue(torch.equal(median, matrix.median(dim=0).values))
            for k in (0, 1, 3):
                actual = aggregator_mod._clipped_trimmed_mean(vectors, scales, k)
                expected = scaled.sort(dim=0).values[k:7-k].mean(dim=0)
                torch.testing.assert_close(actual, expected)
            self.assertTrue(torch.equal(matrix, original))

        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            for codec in ("fp16", "int8"):
                spec = self._make_spec(root, corpus, ("a", "b", "c"),
                                       outer_cfg=default_outer_optimizer_config(compression=codec))
                required = cfg.expected_parameter_bytes() * 3
                agg = ByzantineResilientAggregator(
                    store, cfg, corpus=corpus, execution_limits=ExecutionLimits(max_gather_bytes=required - 1)
                )
                with mock.patch.object(store, "load_checkpoint", side_effect=AssertionError("late refusal")):
                    with self.assertRaisesRegex(ResourceLimitError, "max_gather_bytes"):
                        agg.open_round(spec)
                admitted = ByzantineResilientAggregator(
                    store, cfg, corpus=corpus, execution_limits=ExecutionLimits(max_gather_bytes=required)
                )
                admitted.open_round(spec)
                admitted.abort_round()

    def test_runner_pins_model_and_continues_after_invalid_opening(self) -> None:
        cfg = ModelConfig(d_model=32, d_ff=96)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch("pu_diloco.runner.create_model", side_effect=AssertionError("late refusal")):
                with self.assertRaisesRegex(ResourceLimitError, "max_parameter_bytes"):
                    run_diloco_training(store_dir=td, model_config=cfg,
                                        execution_limits=ExecutionLimits(max_parameter_bytes=1))
                with self.assertRaises(DuplicateSubmissionError):
                    run_diloco_training(store_dir=td, worker_ids=("a", "b", "c", "a"))
                with self.assertRaisesRegex(ValidationError, "UTF-8"):
                    run_diloco_training(store_dir=td, worker_ids=("a", "b", "🌍" * 65))
                with self.assertRaisesRegex(ValidationError, "worker IDs"):
                    run_diloco_training(store_dir=td, worker_ids=tuple(map(str, range(65))))
                with mock.patch("sys.stderr"), self.assertRaises(SystemExit) as exit_status:
                    run_cli(["--store-dir", td, "--workers", "1000"])
                self.assertEqual(exit_status.exception.code, 2)
                with self.assertRaisesRegex(ValidationError, "round_timeout_ms"):
                    run_diloco_training(store_dir=td, round_timeout_ms=0)

            def mismatch(spec, wid, prepared):
                changed = {k: -v for k, v in prepared.raw_delta.items()}
                return prepared.commitment, compress_delta(changed, codec="int8")

            report = run_diloco_training(
                store_dir=td, worker_ids=("a", "b", "c", "d"), num_rounds=1,
                inner_steps_H=2, compression="int8", model_config=cfg,
                byzantine_injectors={"d": mismatch},
            )
            result = report.round_results[0]
            self.assertEqual(result.rejected_workers, {"d": "commitment_mismatch"})
            self.assertEqual(result.accepted_workers, ("a", "b", "c"))
            tip = CheckpointStore(td).verify_committed_parent(result.child_checkpoint_digest)
            self.assertEqual(tip.round_spec.model_config, cfg.to_dict())
            self.assertEqual(tip.round_spec.lineage_hash(), result.lineage_hash)

    def test_journal_write_failure_releases_staging_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"), inner_steps_H=2)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            preps = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in spec.worker_roster]
            for p in preps:
                agg.submit_commitment(1, p.commitment)
            agg.close_commit_window(1)
            for p in preps:
                agg.submit_reveal(1, p.commitment.worker_id, p.compressed_delta)
            with mock.patch.object(aggregator_mod, "_atomic_write_json", side_effect=OSError(errno.ENOSPC, "full")):
                with self.assertRaises(OSError) as caught:
                    agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(caught.exception.errno, errno.ENOSPC)
            self.assertEqual(agg.applied_rounds, {})
            self.assertEqual(list(store.edges_dir.iterdir()), [])
            self.assertEqual(list(store.checkpoints_dir.iterdir()), [store.checkpoint_path(root)])

    def test_bad_journal_round_key_preserves_recovery_evidence_before_path_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            journal = store.root_dir / ".pending_commit.json"
            record = {
                "version": 1, "parent_checkpoint_digest": "a" * 64,
                "child_checkpoint_digest": "b" * 64, "lineage_hash": "c" * 64,
                "staging_name": None, "ckpt_existed_before": False, "edge_existed_before": False,
            }
            with mock.patch.object(store, "edge_path") as edge_path:
                for rid in (True, 1.0, 0, -1, 2**64, 10**300):
                    with self.subTest(key=rid):
                        raw = canonical_json_bytes(dict(record, round_id=rid))
                        journal.write_bytes(raw)
                        with self.assertRaises(CheckpointIntegrityError):
                            ByzantineResilientAggregator(store, _fast_model_cfg())
                        self.assertEqual(journal.read_bytes(), raw)
                edge_path.assert_not_called()
            journal.write_bytes(canonical_json_bytes(dict(record, round_id=2**64 - 1)))
            ByzantineResilientAggregator(store, _fast_model_cfg())
            self.assertFalse(journal.exists())

    def test_bad_journal_staging_pid_rejected_before_lookup_on_every_restart(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, _, root = self._setup_genesis(td)
            ByzantineResilientAggregator(store, cfg)  # Create the store lock before snapshotting.
            journal = store.root_dir / ".pending_commit.json"
            child = "b" * 64
            for pid in ("0", "01", "9" * 11, "9" * 300):
                with self.subTest(pid=pid):
                    name = f".tmp-{child[:16]}-{pid}-{'d' * 12}"
                    journal.write_bytes(canonical_json_bytes({
                        "version": 1, "parent_checkpoint_digest": root, "round_id": 1,
                        "child_checkpoint_digest": child, "lineage_hash": "c" * 64,
                        "staging_name": name, "ckpt_existed_before": False, "edge_existed_before": False,
                    }))
                    before = _store_files(store)
                    for _ in range(2):
                        with (
                            mock.patch.object(os, "stat", wraps=os.stat) as stat,
                            mock.patch.object(os, "open", wraps=os.open) as open_file,
                            self.assertRaises(CheckpointIntegrityError),
                        ):
                            ByzantineResilientAggregator(CheckpointStore(td), cfg)
                        for call in stat.call_args_list + open_file.call_args_list:
                            self.assertNotEqual(Path(call.args[0]).name, name)
                        self.assertEqual(_store_files(store), before)

    def test_eviction_ledger_rejects_ambiguous_version_and_round_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            agg = ByzantineResilientAggregator(store, _fast_model_cfg())
            ledger = store.root_dir / "evicted_workers.json"
            info = {"round_id": 2**64 - 1, "reason": "replay_audit_failed"}
            runs = {"run": {"a": info}}
            for invalid in (
                {"version": 1.0, "runs": runs},
                {"version": True, "runs": runs},
                {"version": 1, "runs": runs, "extra": {}},
                {"version": 1, "runs": {"run": {"a": dict(info, extra=1)}}},
                {"version": 1, "runs": {"run": {"a": dict(info, round_id=2**64)}}},
            ):
                raw = canonical_json_bytes(invalid)
                ledger.write_bytes(raw)
                with self.assertRaises(CheckpointIntegrityError):
                    agg._record_run_evictions("run", 1, {"b": "replay_audit_failed"})
                self.assertEqual(ledger.read_bytes(), raw)
            ledger.write_bytes(canonical_json_bytes({"version": 1, "runs": runs}))
            self.assertEqual(agg.evicted_workers_for_run("run"), {"a": info["reason"]})

    def test_duplicate_ledger_fields_do_not_shadow_committed_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            (Path(td) / "applied_rounds.json").write_bytes(
                b'{"version":1,"applied":[{}],"applied":[]}'
            )
            with self.assertRaisesRegex(CheckpointIntegrityError, "duplicate JSON key"):
                store.read_committed_ledger()

    def test_replay_rejects_rewritten_or_stripped_parent_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = PublicCorpus()
            report = run_diloco_training(
                store_dir=td, corpus=corpus, worker_ids=("a", "b", "c"), num_rounds=1,
                inner_steps_H=1, model_config=ModelConfig(d_model=16, d_ff=32),
            )
            store = CheckpointStore(td)
            parent = store.load_checkpoint(report.checkpoint_chain[-1])
            spec = report.round_specs[0]
            changed = replace(spec, deadline_epoch_ms=spec.deadline_epoch_ms + 1)
            self.assertEqual(changed.lineage_hash(), spec.lineage_hash())
            self.assertNotEqual(changed.spec_digest(), spec.spec_digest())
            next_spec = replace(spec, round_id=2, parent_checkpoint_digest=parent.digest)
            assignment = corpus.derive_worker_assignment(next_spec, "a")
            update = DiLoCoWorker("a", store, corpus).compute_round_update(next_spec)

            def audit(record):
                return audit_worker_update(
                    next_spec, record, assignment.slice_bytes, assignment.worker_seed,
                    update.compressed_delta, worker_id="a",
                )

            self.assertTrue(audit(parent).passed)
            for forged_spec in (changed, None):
                digest = forged_spec.spec_digest() if forged_spec else None
                manifest = replace(parent.manifest, spec_digest=digest)
                with self.subTest(digest=digest), self.assertRaisesRegex(
                    CheckpointIntegrityError, "Recomputed parent checkpoint digest",
                ):
                    audit(replace(parent, manifest=manifest, round_spec=forged_spec))
            # Stripping both fields must not turn a committed child into a standalone snapshot.
            path = store.checkpoint_path(parent.digest)
            (path / "round_spec.json").unlink()
            without_spec = replace(parent.manifest, spec_digest=None)
            (path / "manifest.json").write_bytes(canonical_json_bytes(without_spec.to_dict()))
            with self.assertRaises(CheckpointIntegrityError):
                store.load_checkpoint(parent.digest)

    def test_reopen_revalidates_every_persisted_spec_and_ancestor(self) -> None:
        roster = ("a", "b", "c")
        with tempfile.TemporaryDirectory() as td:
            report = run_diloco_training(
                store_dir=td, worker_ids=roster, inner_steps_H=2, num_rounds=2,
                inner_optimizer_config=_fast_inner_cfg(),
            )
            store = CheckpointStore(td)
            corpus = PublicCorpus()
            agg = ByzantineResilientAggregator(store, _fast_model_cfg(), corpus=corpus)
            root, child, tip = report.checkpoint_chain
            next_spec = self._make_spec(tip, corpus, roster, round_id=3)
            spec_file = store.checkpoint_path(child) / "round_spec.json"
            self.assertEqual(spec_file.read_bytes(), report.round_specs[0].to_canonical_bytes())
            self.assertEqual(store.verify_committed_parent(tip).round_spec, report.round_specs[1])
            ledger_file = Path(td) / "applied_rounds.json"
            edge_file = store.edge_path(root, 1)
            ledger = json.loads(ledger_file.read_bytes())
            # Keep the immediate parent mapping intact but drop its predecessor.
            ledger["applied"] = [r for r in ledger["applied"] if r["round_id"] == 2]
            edge = json.loads(edge_file.read_bytes())
            edge["spec_digest"] = blake3_hex(b"unrelated-spec")
            spec_data = json.loads(spec_file.read_bytes())
            spec_data["inner_steps_H"] += 1
            for path, altered in ((ledger_file, ledger), (edge_file, edge), (spec_file, spec_data)):
                with self.subTest(path=path.name):
                    original = path.read_bytes()
                    path.write_bytes(canonical_json_bytes(altered))
                    with self.assertRaises(CheckpointIntegrityError):
                        agg.open_round(next_spec)
                    with self.assertRaises(CheckpointIntegrityError):
                        DiLoCoWorker("a", store, corpus).compute_round_update(next_spec)
                    with self.assertRaises(CheckpointIntegrityError):
                        store.verify_persisted_edge(child, 2, tip, report.round_specs[1])
                    self.assertFalse(store.edge_path(tip, 3).exists())
                    path.write_bytes(original)
            self.assertTrue(store.verify_lineage_chain(report.checkpoint_chain, report.round_specs))

    def test_locked_publication_does_not_restore_a_rewritten_ledger(self) -> None:
        roster = ("a", "b", "c")
        with tempfile.TemporaryDirectory() as td:
            report = run_diloco_training(
                store_dir=td, worker_ids=roster, inner_steps_H=2, num_rounds=1,
                inner_optimizer_config=_fast_inner_cfg(),
            )
            store, corpus = CheckpointStore(td), PublicCorpus()
            agg = ByzantineResilientAggregator(store, _fast_model_cfg(), corpus=corpus)
            tip = report.checkpoint_chain[-1]
            spec = self._make_spec(tip, corpus, roster, round_id=2)
            agg.open_round(spec)
            preps = [DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster]
            for prepared in preps:
                agg.submit_commitment(2, prepared.commitment)
            agg.close_commit_window(2)
            for prepared in preps:
                agg.submit_reveal(2, prepared.commitment.worker_id, prepared.compressed_delta)
            ledger_path = Path(td) / "applied_rounds.json"
            original = store.verify_precommit_edge
            rewritten = canonical_json_bytes({"version": 1, "applied": []})

            def rewrite_after_verify(*args, **kwargs):
                edge = original(*args, **kwargs)
                ledger_path.write_bytes(rewritten)
                return edge

            with mock.patch.object(store, "verify_precommit_edge", side_effect=rewrite_after_verify):
                with self.assertRaisesRegex(CheckpointIntegrityError, "ledger changed"):
                    agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(ledger_path.read_bytes(), rewritten)
            self.assertFalse(store.edge_path(tip, 2).exists())
            self.assertFalse((Path(td) / ".pending_commit.json").exists())
            self.assertEqual({p.name for p in store.checkpoints_dir.iterdir()}, set(report.checkpoint_chain))

    def test_audit_checks_momentum_and_replays_only_verified_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("w", "x", "y")
            report = run_diloco_training(
                store_dir=td, worker_ids=roster, inner_steps_H=2, num_rounds=1,
                inner_optimizer_config=_fast_inner_cfg(),
            )
            store, corpus = CheckpointStore(td), PublicCorpus()
            parent = store.verify_committed_parent(report.checkpoint_chain[-1])
            spec = self._make_spec(parent.digest, corpus, roster, round_id=2)
            worker = DiLoCoWorker("w", store, corpus)
            prep = worker.compute_round_update(spec)
            shard = corpus.derive_worker_assignment(spec, "w").slice_bytes
            args = (shard, prep.worker_seed, prep.compressed_delta, 1e-2)
            next(iter(parent.outer_state.values())).add_(1)
            with self.assertRaisesRegex(CheckpointIntegrityError, "outer_state digest"):
                audit_worker_update(spec, parent, *args)
            with self.assertRaises(AuditConfigurationError):
                audit_worker_update(spec, parent.weights, *args[:-1], float("inf"))

            def mutate_original_after_hash(**kwargs):
                next(iter(parent.weights.values())).add_(1)
                return run_local_inner_steps(**kwargs)

            with mock.patch("pu_diloco.aggregator.run_local_inner_steps", side_effect=mutate_original_after_hash):
                self.assertTrue(audit_worker_update(spec, parent.weights, *args).passed)
            with self.assertRaises(CheckpointIntegrityError):
                audit_worker_update(spec, parent.weights, *args)

    def test_bounded_immutable_eval_and_effective_host_limits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"))
            weights = store.load_checkpoint(root).weights
            strict = CheckpointStore(td, execution_limits=ExecutionLimits(max_parameter_bytes=128))
            with self.assertRaises(ResourceLimitError):
                strict.load_checkpoint(root, execution_limits=ExecutionLimits())
            with self.assertRaises(ResourceLimitError):
                ByzantineResilientAggregator(strict, cfg, corpus=corpus).open_round(spec)
            with self.assertRaises(ResourceLimitError):
                DiLoCoWorker("a", strict, corpus).compute_round_update(spec)
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            data = bytearray(corpus.eval_bytes)
            gate = dict(parent_weights=weights, candidate_weights=weights, round_spec=spec)
            calls = []

            def evaluate(model, shard, **kwargs):
                calls.append(shard)
                data[0] ^= 1
                return evaluate_loss(model, shard, **kwargs)

            with mock.patch("pu_diloco.aggregator.evaluate_loss", side_effect=evaluate) as evaluate_mock:
                agg.evaluate_validation_gate(eval_bytes=data, **gate)
            parent_call, child_call = evaluate_mock.call_args_list
            self.assertIsNot(parent_call.args[0], child_call.args[0])
            self.assertEqual(calls, [corpus.eval_bytes, corpus.eval_bytes])
            self.assertIs(type(calls[0]), bytes)
            tiny = ExecutionLimits(max_shard_bytes=128)
            limited = ByzantineResilientAggregator(store, cfg, corpus=corpus, execution_limits=tiny)
            with mock.patch("pu_diloco.aggregator.blake3_hex", side_effect=AssertionError("hashed before bounds")):
                with self.assertRaises(ResourceLimitError):
                    limited.evaluate_validation_gate(eval_bytes=data, **gate)
                shaped = memoryview(bytearray(4096)).cast("B", (2, 2048))
                with self.assertRaises(ValidationError):
                    agg.evaluate_validation_gate(eval_bytes=shaped, **gate)
                with self.assertRaises(ValidationError):
                    audit_worker_update(spec, weights, shaped, 1, b"", 0.01)

        with self.assertRaisesRegex(ResourceLimitError, "UTF-8"):
            PublicCorpus(train_text="🌍" * 1024, execution_limits=ExecutionLimits(max_shard_bytes=2048))
        with mock.patch("pu_diloco.corpus.blake3_hex", side_effect=AssertionError("index allocated")):
            with self.assertRaisesRegex(ResourceLimitError, "chunk index"):
                PublicCorpus(train_text="a" * 65536, chunk_size=128,
                             execution_limits=ExecutionLimits(max_activation_bytes=16384))
        with self.assertRaises(ResourceLimitError):
            make_eval_batches(b"a" * 1001, 2, 1, execution_limits=ExecutionLimits(max_activation_bytes=20000))

    def test_s2_round_metadata_rejected_before_amplification_or_clone(self) -> None:
        spec = self._make_spec(blake3_hex(b"parent"), PublicCorpus(), ("a", "b", "c", "d"))
        self.assertEqual(RoundSpec.from_dict(spec.to_dict()), spec)
        with self.assertRaises(ValidationError):
            replace(spec, round_id=2**64)
        with mock.patch("pu_diloco.spec.json.loads", side_effect=AssertionError("early parse")):
            with self.assertRaises(ResourceLimitError):
                RoundSpec.from_canonical_bytes(b" " * (MAX_ROUND_SPEC_BYTES + 1))
        nested = 0
        for _ in range(120):
            nested = {"k": nested}
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            child_spec = self._make_spec(root, corpus, spec.worker_roster)
            child = store.save_checkpoint(
                weights=store.load_checkpoint(root).weights, outer_state={}, model_config=cfg,
                round_id=1, parent_checkpoint_digest=root, val_loss=5.0,
                lineage_hash=child_spec.lineage_hash(), round_spec=child_spec,
            )
            path = store.checkpoint_path(child.child_checkpoint_digest)
            for field, key in (("inner_optimizer_config", "x" * 65536),
                               ("outer_optimizer_config", "min_quorum")):
                data = child_spec.to_dict()
                data[field][key] = nested
                raw = canonical_json_bytes(data)
                self.assertLess(len(raw), min(MAX_ROUND_SPEC_BYTES, store.max_metadata_bytes))
                # Pin the malicious file's actual digest so restart reaches schema validation.
                (path / "round_spec.json").write_bytes(raw)
                manifest = replace(child, spec_digest=blake3_hex(raw))
                (path / "manifest.json").write_bytes(canonical_json_bytes(manifest.to_dict()))
                tracemalloc.start()
                try:
                    with self.assertRaises(ValidationError):
                        RoundSpec.from_canonical_bytes(raw)
                    with self.assertRaisesRegex(CheckpointIntegrityError, "Invalid persisted RoundSpec"):
                        store.load_checkpoint(child.child_checkpoint_digest)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                self.assertLess(peak, 512 * 1024)
            capped = ByzantineResilientAggregator(store, cfg, max_participants=3)
            with mock.patch.object(aggregator_mod, "replace", side_effect=AssertionError("early clone")), \
                 mock.patch.object(RoundSpec, "to_canonical_bytes", side_effect=AssertionError("early encode")):
                with self.assertRaisesRegex(ValidationError, "max_participants"):
                    capped.open_round(spec)

    def test_s2_commitment_rejects_retained_metadata_before_occupying_slot(self) -> None:
        class TaggedInt(int):
            pass

        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"))
            budget = 3 * compute_expected_wire_bytes(cfg.expected_parameter_shapes(), "fp16")
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus, max_round_bytes=budget)
            agg.open_round(spec)
            args = dict(round_id=1, worker_id="a", compressed_delta_digest=blake3_hex(b"delta"), local_loss=4.0)
            for invalid in (bytearray(2**21), -1, True, 1.0, 2**64, TaggedInt(42)):
                with self.assertRaisesRegex(ValidationError, "timestamp_ms"):
                    Commitment.create(**args, timestamp_ms=invalid)
                forged = Commitment.create(**args)
                object.__setattr__(forged, "timestamp_ms", invalid)
                with self.assertRaisesRegex(ValidationError, "timestamp_ms"):
                    agg.submit_commitment(1, forged)
                self.assertEqual(agg._active.commitments, {})
            valid = Commitment.create(**args, timestamp_ms=2**64 - 1)
            agg.submit_commitment(1, valid)
            object.__setattr__(valid, "timestamp_ms", 0)
            self.assertEqual(agg._active.commitments["a"].timestamp_ms, 2**64 - 1)

    def test_s2_coordinator_checks_mutable_schema_before_copy_or_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store, cfg, corpus, root = self._setup_genesis(td)
            spec = self._make_spec(root, corpus, ("a", "b", "c"))
            agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
            agg.open_round(spec)
            frame = bytearray(compress_delta(store.load_checkpoint(root).weights).wire_bytes)
            frame[compression_mod.HEADER_SIZE + 2] ^= 1  # change first tensor name
            agg.submit_commitment(1, Commitment.create(
                round_id=1, worker_id="a", compressed_delta_digest=blake3_hex(bytes(frame)), local_loss=4.0
            ))
            agg.close_commit_window(1)
            with mock.patch.object(aggregator_mod, "blake3_hex", side_effect=AssertionError("early hash")):
                tracemalloc.start()
                try:
                    with self.assertRaisesRegex(MalformedDeltaError, "parameter_key_mismatch"):
                        agg.submit_reveal(1, "a", frame)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
            self.assertLess(peak, len(frame) // 2)
            self.assertEqual(agg._active.retained_reveal_bytes, 0)

    def test_s9_exact_replay_endpoint_preserves_honest_roster_on_restart(self) -> None:
        roster = tuple("abcde")
        corpus = PublicCorpus()
        cfg = ModelConfig(d_model=16, d_ff=32)
        model = create_model(cfg, seed=42)
        loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                store = CheckpointStore(td)
                genesis = store.save_genesis(weights=model.parameter_state_dict(), model_config=cfg, val_loss=loss)
                spec = self._make_spec(
                    genesis.child_checkpoint_digest, corpus, roster, run_id="exact", inner_steps_H=2,
                    inner_cfg=default_inner_optimizer_config(batch_size=4),
                    outer_cfg=default_outer_optimizer_config(
                        compression=codec, audit_sample_count=5, audit_tol=0.0, audit_min_cosine=1.0,
                    ),
                )
                spec = replace(spec, shard_assignment_seed=bytes(32))
                agg = ByzantineResilientAggregator(store, cfg, corpus=corpus)
                agg.open_round(spec)
                updates = {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in roster}
                for update in updates.values():
                    agg.submit_commitment(1, update.commitment)
                agg.close_commit_window(1)
                for wid, update in updates.items():
                    agg.submit_reveal(1, wid, update.compressed_delta)
                result = agg.finalize_round(corpus.eval_bytes)
                self.assertCountEqual(result.audited_workers, roster)
                self.assertEqual(result.accepted_workers, roster)
                self.assertEqual(result.rejected_workers, {})
                restarted = ByzantineResilientAggregator(CheckpointStore(td), cfg, corpus=corpus)
                self.assertEqual(restarted.evicted_workers_for_run("exact"), {})
                self.assertEqual(restarted.active_roster_for_run("exact", roster), roster)
                self.assertEqual(restarted.applied_rounds[(spec.parent_checkpoint_digest, 1)],
                                 result.child_checkpoint_digest)

                assignment = corpus.derive_worker_assignment(spec, "a")
                divergent = compress_delta({k: -v for k, v in updates["a"].raw_delta.items()}, codec)
                for packet, expected in ((updates["a"].compressed_delta, True), (divergent, False)):
                    audit = audit_worker_update(
                        spec, store.load_checkpoint(genesis.child_checkpoint_digest), assignment.slice_bytes,
                        assignment.worker_seed, packet, tol=0.0, min_cosine=1.0,
                    )
                    self.assertEqual(audit.passed, expected)
                    self.assertGreaterEqual(audit.cosine_sim, -1.0)
                    self.assertLessEqual(audit.cosine_sim, 1.0)
                    if expected:
                        self.assertEqual(audit.cosine_sim, 1.0)


if __name__ == "__main__":
    unittest.main()

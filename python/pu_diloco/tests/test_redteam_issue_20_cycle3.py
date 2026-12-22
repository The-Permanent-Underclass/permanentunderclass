"""Red-team cycle 3: metadata self-consistency, API type-confusion and wire fuzz.

Two regression tests intentionally encode bugs found in cycle 3:
  * `test_persisted_round_spec_deadline_tamper_without_digest_change`
  * `test_commitment_create_bad_digest_raises_protocol_error`
  * `test_shard_assignment_rejects_non_string_worker_ids`
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from pu_diloco.aggregator import ByzantineResilientAggregator
from pu_diloco.checkpoint import CheckpointStore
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
from pu_diloco.hash_utils import blake3_hex, blake3_pure, canonical_json_bytes
from pu_diloco.model import ModelConfig
from pu_diloco.runner import run_diloco_training
from pu_diloco.spec import (
    CheckpointIntegrityError,
    Commitment,
    DiLoCoError,
    DuplicateSubmissionError,
    MalformedDeltaError,
    RoundSpec,
    ValidationError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
)
from pu_diloco.worker import DiLoCoWorker


def setUpModule() -> None:
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


_CFG = ModelConfig(vocab_size=256, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=128)


def _inner() -> dict:
    return default_inner_optimizer_config(
        lr=4e-3, weight_decay=0.01, clip_norm=1.0, batch_size=4, seq_len=64
    )


def _train_one(td: str, roster=("a", "b", "c"), *, codec="fp16"):
    return run_diloco_training(
        store_dir=td,
        run_id="rt3",
        worker_ids=roster,
        num_rounds=1,
        inner_steps_H=1,
        compression=codec,
        model_config=_CFG,
        model_seed=7,
        inner_optimizer_config=_inner(),
        outer_optimizer_config=default_outer_optimizer_config(
            compression=codec, audit_sample_count=len(roster), audit_tol=1e-2
        ),
    )


def _setup_round(td: str, roster=("a", "b", "c", "d"), *, codec="fp16"):
    corpus = PublicCorpus()
    store = CheckpointStore(td)
    report = _train_one(td, roster=roster, codec=codec)
    genesis_digest = report.checkpoint_chain[0]
    spec = RoundSpec(
        run_id="rt3-next",
        round_id=2,
        parent_checkpoint_digest=report.checkpoint_chain[-1],
        dataset_manifest_digest=corpus.dataset_manifest_digest,
        shard_assignment_seed=bytes(reversed(range(32))),
        inner_steps_H=1,
        inner_optimizer_config=_inner(),
        outer_optimizer_config=default_outer_optimizer_config(
            compression=codec, audit_sample_count=len(roster), audit_tol=1e-2
        ),
        eval_shard_digest=corpus.eval_shard_digest,
        deadline_epoch_ms=int(time.time() * 1000) + 120_000,
        worker_roster=roster,
        model_config=_CFG.to_dict(),
    )
    return store, corpus, report, spec


class TestCycle3MetadataTamper(unittest.TestCase):
    """INV-6/S2: checkpoint path digest must bind the whole persisted RoundSpec."""

    def test_persisted_round_spec_deadline_tamper_without_digest_change(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            report = _train_one(td)
            store = CheckpointStore(td)
            root, child = report.checkpoint_chain
            original = report.round_specs[0]

            spec_path = store.checkpoint_path(child) / "round_spec.json"
            manifest_path = store.checkpoint_path(child) / "manifest.json"
            edge_path = store.edge_path(root, 1)

            # Tamper ONLY the submission deadline (excluded from hyperparams_hash),
            # then update the unauthenticated spec_digest fields so every per-file
            # schema check passes while the child checkpoint path stays unchanged.
            spec_data = json.loads(spec_path.read_bytes())
            spec_data["deadline_epoch_ms"] = original.deadline_epoch_ms + 999_999
            raw_spec = canonical_json_bytes(spec_data)
            tampered_spec = RoundSpec.from_canonical_bytes(raw_spec)
            self.assertNotEqual(tampered_spec.deadline_epoch_ms, original.deadline_epoch_ms)
            self.assertEqual(tampered_spec.lineage_hash(), original.lineage_hash())

            manifest_data = json.loads(manifest_path.read_bytes())
            manifest_data["spec_digest"] = blake3_hex(raw_spec)
            raw_manifest = canonical_json_bytes(manifest_data)

            edge_data = json.loads(edge_path.read_bytes())
            edge_data["spec_digest"] = blake3_hex(raw_spec)
            raw_edge = canonical_json_bytes(edge_data)

            spec_path.write_bytes(raw_spec)
            manifest_path.write_bytes(raw_manifest)
            edge_path.write_bytes(raw_edge)

            load_accepted = error = None
            try:
                rec = store.load_checkpoint(child)
                load_accepted = rec.round_spec is not None and rec.round_spec.deadline_epoch_ms != original.deadline_epoch_ms
            except CheckpointIntegrityError as exc:
                error = str(exc)
            self.assertFalse(
                load_accepted,
                f"tampered deadline accepted under original child digest {child} (err={error})",
            )

            parent_accepted = error = None
            try:
                rec = store.verify_committed_parent(child)
                parent_accepted = rec.round_spec is not None and rec.round_spec.deadline_epoch_ms != original.deadline_epoch_ms
            except CheckpointIntegrityError as exc:
                error = str(exc)
            self.assertFalse(
                parent_accepted,
                f"verify_committed_parent accepted tampered spec (err={error})",
            )

            chain_accepted = error = None
            try:
                chain_accepted = store.verify_lineage_chain([root, child], [tampered_spec])
            except CheckpointIntegrityError as exc:
                error = str(exc)
            self.assertFalse(
                chain_accepted,
                f"verify_lineage_chain accepted coordinated deadline tamper (err={error})",
            )

            # Restore original files to prove original chain still verifies cleanly.
            spec_path.write_bytes(original.to_canonical_bytes())
            manifest_path.write_bytes(canonical_json_bytes({**manifest_data, "spec_digest": original.spec_digest()}))
            edge_path.write_bytes(canonical_json_bytes({**edge_data, "spec_digest": original.spec_digest()}))
            self.assertTrue(store.verify_lineage_chain([root, child], [original]))


class TestCycle3StructuredErrors(unittest.TestCase):
    def test_commitment_create_bad_digest_raises_protocol_error(self) -> None:
        with self.assertRaises((ValidationError, DiLoCoError)):
            Commitment.create(
                round_id=1,
                worker_id="a",
                compressed_delta_digest="not-a-digest",
                local_loss=1.0,
            )

    def test_shard_assignment_rejects_non_string_worker_ids(self) -> None:
        corpus = PublicCorpus()
        for bad_workers in (["a", 1], "abc"):
            with self.subTest(worker_ids=bad_workers):
                with self.assertRaises((ValidationError, DiLoCoError)):
                    corpus.assign_disjoint_chunk_ids(
                        round_id=1,
                        shard_assignment_seed=bytes(32),
                        worker_ids=bad_workers,
                    )


class TestCycle3WireBombsAndNonFiniteReveal(unittest.TestCase):
    def test_wire_length_prefix_duplicates_truncation_and_decoded_cap(self) -> None:
        # 1. Header says 200 MiB payload, only header exists.
        bomb = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 200 * 1024 * 1024)
        with self.assertRaises(MalformedDeltaError):
            preflight_delta(bomb)

        # 2. All prefix truncations of real int8 frame with 70 and 33 elements.
        delta = {"a": torch.arange(70, dtype=torch.float32), "bb": torch.randn(33)}
        cd = compress_delta(delta, codec="int8")
        raw = cd.wire_bytes
        for cut in range(len(raw)):
            with self.subTest(cut=cut), self.assertRaises(MalformedDeltaError):
                decompress_delta(
                    raw[:cut],
                    expected_codec="int8",
                    expected_shapes={"a": (70,), "bb": (33,)},
                )

        # 3. Duplicate tensor name in an otherwise exact-length frame.
        body = (
            struct.pack("<H", 1) + b"a" + struct.pack("<B", 1) + struct.pack("<I", 1) + b"\x00\x00"
            + struct.pack("<H", 1) + b"a" + struct.pack("<B", 1) + struct.pack("<I", 1) + b"\x00\x00"
        )
        dup = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 2, len(body)) + body
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(dup)

        # 4. One trailing byte after a valid frame rejected.
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(raw + b"\x00")

        # 5. Wrong block_size for codec rejected.
        bad_blk = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_INT8_BLK32, 16, 1, 0)
        with self.assertRaises(MalformedDeltaError):
            preflight_delta(bad_blk)

    def test_nonfinite_int8_scales_rejected_by_reveal_and_aggregate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, report, spec = _setup_round(td, roster=roster, codec="int8")
            agg = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = {
                w: DiLoCoWorker(w, store, corpus).compute_round_update(spec)
                for w in roster
            }
            poison = {k: torch.full_like(v, float("inf")) for k, v in prepared["d"].raw_delta.items()}
            comp = compress_delta(poison, codec="int8", allow_nonfinite=True)
            bad_commit = Commitment.create(
                round_id=2, worker_id="d",
                compressed_delta_digest=comp.digest, local_loss=prepared["d"].local_loss,
            )
            for w in ("a", "b", "c"):
                agg.submit_commitment(2, prepared[w].commitment)
            agg.submit_commitment(2, bad_commit)
            agg.close_commit_window(2)
            for w in ("a", "b", "c"):
                agg.submit_reveal(2, w, prepared[w].compressed_delta)
            agg.submit_reveal(2, "d", comp)
            res = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
            self.assertEqual(set(res.accepted_workers), {"a", "b", "c"})
            self.assertEqual(res.rejected_workers.get("d"), "non_finite_values")
            self.assertTrue(store.verify_lineage_chain(
                [report.checkpoint_chain[0], report.checkpoint_chain[-1], res.child_checkpoint_digest],
                [report.round_specs[0], spec],
            ))

    def test_symlinked_manifest_roundspec_and_weights_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            report = _train_one(td)
            store = CheckpointStore(td)
            child = report.checkpoint_chain[-1]
            ckpt_dir = store.checkpoint_path(child)
            for fname in ("manifest.json", "round_spec.json", next(
                p.name for p in ckpt_dir.iterdir() if p.name.startswith("weights.")
            )):
                target = ckpt_dir / fname
                original = target.read_bytes()
                outside = Path(ext) / f"copy-{fname}"
                outside.write_bytes(original)
                target.unlink()
                os.symlink(outside, target)
                try:
                    with self.subTest(file=fname), self.assertRaises(CheckpointIntegrityError):
                        store.load_checkpoint(child)
                finally:
                    target.unlink()
                    target.write_bytes(original)
            self.assertEqual(store.load_checkpoint(child).digest, child)


class TestCycle3HashParity(unittest.TestCase):
    def test_pure_blake3_multichunk_matches_native_or_vectors(self) -> None:
        try:
            import blake3 as native
        except ImportError:
            native = None
        lengths = (0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4096, 16385)
        seed = bytes(range(251))
        for n in lengths:
            data = (seed * ((n // len(seed)) + 1))[:n]
            pure = blake3_pure(data).hex()
            if native is not None:
                self.assertEqual(pure, native.blake3(data).hexdigest(), f"len={n}")
            else:
                self.assertEqual(len(pure), 64)
        self.assertEqual(
            blake3_pure(b"").hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        )


if __name__ == "__main__":
    unittest.main()

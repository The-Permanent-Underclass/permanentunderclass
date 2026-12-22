"""Adversarial red-team regression suite for Issue #20 (`pu-diloco`).

Covers S1 (no implicit network), S2 (bounded wire/checkpoint parsing, path/symlink
escapes, malformed metadata), S5/S6 (commit-reveal, replay, canary/log hygiene),
S7/S10 (closed op table, no pickle, limit admission), S9 (Byzantine updates,
duplicates, validation gate, audit eviction) and concurrency races.
"""

from __future__ import annotations

import json
import os
import pickle
import socket
import struct
import sys
import tempfile
import threading
import time
import tracemalloc
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from unittest import mock

_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from pu_diloco import checkpoint as checkpoint_mod
from pu_diloco import compression as compression_mod
from pu_diloco.aggregator import (
    ByzantineResilientAggregator,
    audit_worker_update,
)
from pu_diloco.checkpoint import (
    CheckpointStore,
    deserialize_tensors,
    parse_store_json,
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
from pu_diloco.corpus import (
    DatasetChunk,
    PublicCorpus,
    _example_crosses_chunk_join,
    _has_chunk_join_overlap_bytes,
    _has_substring_overlap_bounded,
)
from pu_diloco.hash_utils import (
    blake3_hex,
    blake3_pure,
    canonical_json_bytes,
    compute_commit_digest,
    compute_lineage_hash,
)
from pu_diloco.model import (
    ModelConfig,
    create_model,
    evaluate_loss,
)
from pu_diloco.runner import run_diloco_training
from pu_diloco.spec import (
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DiLoCoError,
    DuplicateRoundError,
    DuplicateSubmissionError,
    ExecutionLimits,
    MalformedDeltaError,
    ResourceLimitError,
    RoundSpec,
    UncommittedWorkerError,
    ValidationError,
    ValidationGateError,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
    snapshot_flat_bytes,
    validate_execution_limits,
)
from pu_diloco.worker import DiLoCoWorker


def setUpModule() -> None:
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


_SMALL_CFG = ModelConfig(vocab_size=256, d_model=16, n_heads=4, n_layers=2, d_ff=32, max_seq_len=128)


def _inner_cfg() -> dict:
    return default_inner_optimizer_config(lr=4e-3, weight_decay=0.01, clip_norm=1.0, batch_size=4, seq_len=64)


def _setup_round(
    td: str,
    roster: tuple[str, ...] = ("a", "b", "c", "d"),
    *,
    codec: str = "fp16",
    outer_overrides: dict | None = None,
    H: int = 1,
    run_id: str = "rt-run",
    round_id: int = 1,
):
    corpus = PublicCorpus()
    store = CheckpointStore(td)
    model = create_model(_SMALL_CFG, seed=7)
    loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
    genesis = store.save_genesis(
        weights=model.parameter_state_dict(),
        model_config=_SMALL_CFG,
        val_loss=loss,
        eval_shard_digest=corpus.eval_shard_digest,
        eval_seq_len=64,
        eval_batch_size=4,
    )
    outer = default_outer_optimizer_config(
        compression=codec,
        audit_sample_count=len(roster),
        audit_tol=1e-2,
    )
    if outer_overrides:
        outer.update(outer_overrides)
    spec = RoundSpec(
        run_id=run_id,
        round_id=round_id,
        parent_checkpoint_digest=genesis.child_checkpoint_digest,
        dataset_manifest_digest=corpus.dataset_manifest_digest,
        shard_assignment_seed=bytes(range(32)),
        inner_steps_H=H,
        inner_optimizer_config=_inner_cfg(),
        outer_optimizer_config=outer,
        eval_shard_digest=corpus.eval_shard_digest,
        deadline_epoch_ms=int(time.time() * 1000) + 120_000,
        worker_roster=roster,
        model_config=_SMALL_CFG.to_dict(),
    )
    return store, corpus, genesis, spec


def _prepare(store, corpus, spec, workers):
    return {
        w: DiLoCoWorker(w, store, corpus).compute_round_update(spec)
        for w in workers
    }


class TestRedTeamWireFrames(unittest.TestCase):
    """S2: length-prefix bombs, truncations, corruptions, aliases and nonfinite codecs."""

    def test_length_prefix_and_shape_bombs_bounded_before_alloc(self) -> None:
        cfg = _SMALL_CFG
        valid = compress_delta({"a": torch.ones(8)}, "fp16")

        # Header claims 200 MiB payload but only 16 bytes exist.
        bomb = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 200 * 1024 * 1024)
        # 4096 named tiny tensors + trailing byte: full scan then bounded reject.
        payload = bytearray()
        for i in range(compression_mod.MAX_TENSORS):
            nb = f"t{i}".encode()
            payload += struct.pack("<H", len(nb)) + nb + struct.pack("<B", 1) + struct.pack("<I", 1)
            payload += struct.pack("<H", 1)  # one fp16 element
        payload += b"\x00"
        many = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0,
            compression_mod.MAX_TENSORS, len(payload),
        ) + bytes(payload)
        # Shape says 2^16 x 2^16 = 4B elements but wire has 2 bytes.
        nb = b"x"
        huge_shape = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1,
            2 + len(nb) + 1 + 8 + 2,
        ) + struct.pack("<H", len(nb)) + nb + struct.pack("<BIIHH", 2, 65536, 65536, 0, 0)
        # Shape dims overflowing signed 32/64-bit product checks.
        overflow_shape_body = (
            struct.pack("<H", 1) + b"y" + struct.pack("<BII", 2, 0xFFFFFFFF, 0xFFFFFFFF) + b"\x00\x00"
        )
        overflow_shape = struct.pack(
            HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, len(overflow_shape_body)
        ) + overflow_shape_body

        for label, frame in (
            ("payload_len_bomb", bomb),
            ("4095_tensor_frame", many),
            ("huge_shape", huge_shape),
            ("overflow_shape", overflow_shape),
        ):
            with self.subTest(label=label):
                tracemalloc.start()
                try:
                    with self.assertRaises(MalformedDeltaError):
                        decompress_delta(frame)
                    peak = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
                # Never allocate 200 MiB / 4B elements from a tiny frame.
                self.assertLess(peak, 4 * 1024 * 1024)

        # Every proper prefix of a valid frame must be rejected, full frame accepted.
        raw = valid.wire_bytes
        for cut in range(len(raw)):
            with self.assertRaises(MalformedDeltaError):
                decompress_delta(raw[:cut])
        self.assertIn("a", decompress_delta(raw))

        # Trailing bytes, wrong codec/version/magic, non-UTF8 name, duplicate name, zero dim.
        mutations = [
            raw + b"\x00",
            struct.pack(HEADER_FMT, b"BAD!", WIRE_VERSION, CODEC_FP16, 0, 1, len(raw) - 16) + raw[16:],
            struct.pack(HEADER_FMT, WIRE_MAGIC, 2, CODEC_FP16, 0, 1, len(raw) - 16) + raw[16:],
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, 99, 0, 1, len(raw) - 16) + raw[16:],
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_INT8_BLK32, 0, 1, len(raw) - 16) + raw[16:],
        ]
        for frame in mutations:
            with self.assertRaises(MalformedDeltaError):
                decompress_delta(frame)

        bad_name_body = struct.pack("<H", 2) + b"\xff\xfe" + struct.pack("<B", 1) + struct.pack("<I", 1) + b"\x00\x00"
        bad_name = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, len(bad_name_body)) + bad_name_body
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(bad_name)

        dup_body = (
            struct.pack("<H", 1) + b"z" + struct.pack("<B", 1) + struct.pack("<I", 1) + b"\x00\x00"
        ) * 2
        dup = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 2, len(dup_body)) + dup_body
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(dup)

        zero_body = struct.pack("<H", 1) + b"z" + struct.pack("<B", 1) + struct.pack("<I", 0) + b""
        zero = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, len(zero_body)) + zero_body
        with self.assertRaises(MalformedDeltaError):
            decompress_delta(zero)

    def test_structured_fuzz_and_mutable_alias_snapshot(self) -> None:
        import random

        rng = random.Random(2020)
        delta = {"a": torch.randn(3, 4), "bb": torch.randn(5)}
        for codec in ("fp16", "int8"):
            raw = compress_delta(delta, codec).wire_bytes
            for _ in range(400):
                b = bytearray(raw)
                op = rng.randrange(4)
                if op == 0 and b:
                    b[rng.randrange(len(b))] ^= 1 << rng.randrange(8)
                elif op == 1:
                    b = b[: rng.randrange(len(b) + 1)]
                elif op == 2:
                    b.extend(rng.randbytes(rng.randint(1, 17)))
                else:
                    p = rng.randrange(max(1, len(b)))
                    b[p : p + rng.randint(1, 8)] = rng.randbytes(rng.randint(0, 8))
                try:
                    preflight_delta(bytes(b))
                    decompress_delta(bytes(b))
                except (MalformedDeltaError, ValidationError):
                    pass

        # Subclass / alias mutation: snapshot must reject mutation while hashing.
        frame = bytearray(compress_delta({"x": torch.ones(32)}).wire_bytes)
        cd = CompressedDelta.from_wire_bytes(frame)
        frame[:] = b"\x00" * len(frame)
        self.assertNotEqual(cd.wire_bytes, bytes(frame))
        self.assertEqual(len(decompress_delta(cd)["x"]), 32)

        # Non-finite markers survive quantization and are caught after decompress.
        for codec in ("fp16", "int8"):
            for val in (float("nan"), float("inf"), float("-inf")):
                comp = compress_delta(
                    {"x": torch.tensor([1.0, val, 2.0])}, codec=codec, allow_nonfinite=True
                )
                out = decompress_delta(comp, expected_shapes={"x": (3,)}, expected_codec=codec)["x"]
                self.assertTrue(bool(torch.isnan(out).any()) or bool(torch.isinf(out).any()))

        with self.assertRaises(ValidationError):
            compress_delta({"x": torch.tensor([1e5])}, codec="fp16")


class TestRedTeamCorpusAndHash(unittest.TestCase):
    """INV-2/INV-6/S2: hashing, canonical JSON, eval isolation and join overlap."""

    def test_blake3_fallback_parity_across_chunk_boundaries(self) -> None:
        self.assertEqual(
            blake3_pure(b"").hex(),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262",
        )
        self.assertEqual(
            blake3_pure(b"abc").hex(),
            "6437b3ac38465133ffb63b75273a8db548c558465d79db03fd359c6cd5bd9d85",
        )
        try:
            import blake3 as native
        except ImportError:  # pragma: no cover
            native = None
        if native is not None:
            import random

            rng = random.Random(7)
            for n in (0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4097, 12345):
                data = rng.randbytes(n)
                self.assertEqual(blake3_pure(data), native.blake3(data).digest())
                self.assertEqual(blake3_pure(memoryview(data).cast("B")), native.blake3(data).digest())

        # Domain-separated commit/lineage digests change with every bound field.
        d = blake3_hex(b"delta")
        base = compute_commit_digest(1, "w", d, 1.5)
        variants = {
            compute_commit_digest(2, "w", d, 1.5),
            compute_commit_digest(1, "w2", d, 1.5),
            compute_commit_digest(1, "w", blake3_hex(b"delta2"), 1.5),
            compute_commit_digest(1, "w", d, 1.5000001),
        }
        self.assertEqual(len(variants), 4)
        self.assertNotIn(base, variants)
        for bad in (True, 0, -1, 2**64, 1.0):
            with self.assertRaises(ValueError):
                compute_commit_digest(bad, "w", d, 1.5)
        hp = blake3_hex(b"hp")
        hp_bytes = bytes.fromhex(hp)
        l1 = compute_lineage_hash("0" * 64, "1" * 64, 1, hp_bytes)
        l2 = compute_lineage_hash("0" * 64, "1" * 64, 2, hp_bytes)
        self.assertNotEqual(l1, l2)

    def test_canonical_json_and_store_parser_reject_nan_duplicates(self) -> None:
        with self.assertRaises(ValueError):
            canonical_json_bytes({"x": float("nan")})
        with self.assertRaises(CheckpointIntegrityError):
            parse_store_json(b'{"a":1,"a":2}', "dup")
        with self.assertRaises(CheckpointIntegrityError):
            parse_store_json(b'{"a":{"k":1,"k":1}}', "dup-nested")
        # Valid spec roundtrips canonically and rejects non-canonical spellings.
        with tempfile.TemporaryDirectory() as td:
            store, corpus, genesis, spec = _setup_round(td)
            raw = spec.to_canonical_bytes()
            self.assertEqual(RoundSpec.from_canonical_bytes(raw), spec)
            remarshal = json.loads(raw)
            remarshal["worker_roster"] = list(reversed(remarshal["worker_roster"]))
            with self.assertRaises(ValidationError):
                RoundSpec.from_canonical_bytes(json.dumps(remarshal).encode())
            with self.assertRaises(ValidationError):
                RoundSpec.from_canonical_bytes(raw + b" ")

    def test_eval_overlap_across_shuffled_chunk_join_rejected(self) -> None:
        train = b"a" * 96 + b"K" * 32 + b"b" * 128 + b"c" * 128 + b"d" * 128 + b"M" * 32 + b"e" * 96
        eval_overlap = b"Z" * 120 + b"K" * 32 + b"M" * 32 + b"Q" * 120
        eval_clean = b"Z" * 120 + b"R" * 32 + b"S" * 32 + b"Q" * 120
        self.assertEqual(len(train), 640)
        with self.assertRaisesRegex(ValidationError, "chunk join"):
            PublicCorpus(train_text=train.decode(), eval_text=eval_overlap.decode(), chunk_size=128)
        ok = PublicCorpus(train_text=train.decode(), eval_text=eval_clean.decode(), chunk_size=128)
        self.assertEqual(ok.num_chunks, 5)
        self.assertNotEqual(ok.dataset_manifest_digest, "")

        # Property check overlap helpers against brute force on structured random inputs.
        import random

        rng = random.Random(11)
        alpha = [b"a", b"aa", b"K" * 8, b"ab", b"b"]
        for _ in range(300):
            w = rng.choice([2, 3, 5, 8])
            chunks = tuple(
                DatasetChunk(i, b"".join(rng.choice(alpha) for _ in range(rng.randint(3, 8)))[:20], "0" * 64)
                for i in range(rng.randint(2, 4))
            )
            ev = b"".join(rng.choice(alpha) for _ in range(rng.randint(0, 6)))[:25]

            def brute_join(cc, e, ww):
                for i, ca in enumerate(cc):
                    for j, cb in enumerate(cc):
                        if i == j:
                            continue
                        s = ca.data + cb.data
                        B = len(ca.data)
                        for k in range(max(0, len(e) - ww + 1)):
                            es = e[k : k + ww]
                            p = s.find(es)
                            while p != -1:
                                if p < B < p + ww:
                                    return True
                                p = s.find(es, p + 1)
                return False

            self.assertEqual(_has_chunk_join_overlap_bytes(chunks, ev, w), brute_join(chunks, ev, w))
            self.assertEqual(_has_substring_overlap_bounded(chunks[0].data, ev, w), any(
                chunks[0].data[i : i + w] in ev for i in range(max(0, len(chunks[0].data) - w + 1))
            ))
            if 2 <= len(ev) <= 8:
                ex = chunks[0].data + chunks[1].data
                window = ev[: len(ev)]
                def brute_ex(cc, win):
                    for i, ca in enumerate(cc):
                        for j, cb in enumerate(cc):
                            if i == j:
                                continue
                            s = ca.data + cb.data
                            B = len(ca.data)
                            p = s.find(win)
                            while p != -1:
                                if p < B < p + len(win):
                                    return True
                                p = s.find(win, p + 1)
                    return False

                self.assertEqual(
                    _example_crosses_chunk_join(chunks, window), brute_ex(chunks, window)
                )

    def test_worker_assignment_tamper_eval_swap_and_seed_swap_rejected(self) -> None:
        td = tempfile.mkdtemp()
        try:
            store, corpus, genesis, spec = _setup_round(td, roster=("a", "b", "c", "d"))
            assignments = {w: corpus.derive_worker_assignment(spec, w) for w in spec.worker_roster}
            tok = "a"
            tok_slice = assignments[tok].slice_bytes
            other_slice = assignments["b"].slice_bytes
            self.assertNotEqual(tok_slice, other_slice)
            # Eval shard swap / bit flip / wrong seed all rejected.
            with self.assertRaises(ValidationError):
                corpus.verify_worker_assignment(spec, tok, corpus.eval_bytes)
            with self.assertRaises(ValidationError):
                corpus.verify_worker_assignment(spec, tok, tok_slice[:-1] + bytes([tok_slice[-1] ^ 1]))
            with self.assertRaises(ValidationError):
                corpus.verify_worker_assignment(spec, tok, tok_slice, worker_seed=assignments[tok].worker_seed ^ 1)
            # Duplicate worker ids / swapped eval digest rejected.
            with self.assertRaises(ValidationError):
                corpus.assign_disjoint_chunk_ids(
                    round_id=1, shard_assignment_seed=bytes(32), worker_ids=["a", "a"]
                )
            swapped = replace(spec, eval_shard_digest=blake3_hex(b"other-eval"))
            with self.assertRaises(ValidationError):
                corpus.derive_worker_assignment(swapped, tok)
        finally:
            import shutil

            shutil.rmtree(td, ignore_errors=True)


class TestRedTeamCheckpointAndRecovery(unittest.TestCase):
    """S2: content addressing, symlink/path escapes, malformed headers/journal."""

    def test_checkpoint_symlinks_traversal_and_header_bombs(self) -> None:
        cfg = _SMALL_CFG
        weights = create_model(cfg, seed=3).parameter_state_dict()
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            store = CheckpointStore(td)
            manifest = store.save_genesis(weights=weights, model_config=cfg, val_loss=5.0)
            digest = manifest.child_checkpoint_digest
            ckpt_dir = store.checkpoint_path(digest)

            # Traversal / absolute / NUL digests and staging names.
            for bad in ("../" + "a" * 61, "/" + "b" * 63, "A" * 64, digest[:-1] + " ", ""):
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(bad)
            for bad in ("../evil", "a/b", ".", "..", "x\x00y", ".tmp-" + digest[:16] + "-1-zz"):
                with self.assertRaises(CheckpointIntegrityError):
                    store.resolve_staging_dir(bad, expected_child_digest=digest)

            # Header length bombs / truncated JSON / overlapping safetensors spans.
            with self.assertRaises(CheckpointIntegrityError):
                deserialize_tensors(struct.pack("<Q", 1 << 62), "safetensors", expected_shapes={"x": (1,)})
            with self.assertRaises(CheckpointIntegrityError):
                deserialize_tensors(struct.pack("<Q", 8) + b"12345678", "safetensors", expected_shapes={"x": (1,)})
            header = json.dumps({
                "a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
                "b": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]},
            }).encode()
            overlap = struct.pack("<Q", len(header)) + header + b"\x00" * 8
            with self.assertRaises(CheckpointIntegrityError):
                deserialize_tensors(overlap, "safetensors", expected_shapes={"a": (2,), "b": (2,)})

            # Fallback codec random fuzz only raises structured integrity errors.
            import random

            rng = random.Random(33)
            for _ in range(400):
                raw = rng.randbytes(rng.randint(0, 64))
                try:
                    deserialize_tensors(raw, "pu-tensors-v1", expected_shapes={"x": (2,)})
                except (CheckpointIntegrityError, ValidationError):
                    pass

            # Symlinked staging directory / edge target / checkpoint file.
            bad_stage = store.checkpoints_dir / (".tmp-" + digest[:16] + "-1-" + "a" * 12)
            os.symlink(Path(ext), bad_stage)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.resolve_staging_dir(bad_stage.name, expected_child_digest=digest)
            finally:
                bad_stage.unlink()

            # Seed a lineage edge then swap it for a symlink to a valid external copy.
            import shutil

            edge_target = store.edge_path(genesis_parent := "0" * 64, 1)
            # Build a valid-looking edge via public serializer values (minimal schema).
            edge_json = {
                "format_version": 1,
                "parent_checkpoint_digest": genesis_parent,
                "round_id": 1,
                "child_checkpoint_digest": blake3_hex(b"child"),
                "lineage_hash": blake3_hex(b"lineage"),
                "spec_digest": blake3_hex(b"spec"),
                "val_loss": 1.0,
            }
            ext_edge = Path(ext) / "edge.json"
            ext_edge.write_text(json.dumps(edge_json), encoding="utf-8")
            os.symlink(ext_edge, edge_target)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_lineage_edge(genesis_parent, 1)
            finally:
                edge_target.unlink()

            # One-bit flip in weights still rejected.
            w_path = ckpt_dir / (
                "weights.safetensors" if manifest.weights_format == "safetensors" else "weights.bin"
            )
            orig = w_path.read_bytes()
            mut = bytearray(orig)
            mut[len(mut) // 2] ^= 1
            w_path.write_bytes(bytes(mut))
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(digest)
            finally:
                w_path.write_bytes(orig)
            self.assertEqual(store.load_checkpoint(digest).manifest, manifest)

            # No pickle anywhere in checkpoint load/save path.
            with mock.patch.object(pickle, "loads", side_effect=AssertionError("pickle loads")), \
                 mock.patch.object(pickle, "load", side_effect=AssertionError("pickle load")):
                self.assertEqual(store.load_checkpoint(digest).manifest, manifest)
                store.save_checkpoint(
                    weights=weights, outer_state={k: torch.zeros_like(v) for k, v in weights.items()},
                    model_config=cfg, round_id=1,
                    parent_checkpoint_digest=digest, lineage_hash=blake3_hex(b"l1"), val_loss=4.9,
                )

    def test_pending_journal_symlink_and_malformed_schema_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            store = CheckpointStore(td)
            target = Path(td) / ".pending_commit.json"
            ext_file = Path(ext) / "pending.json"
            ext_file.write_text("{}")
            os.symlink(ext_file, target)
            try:
                with self.assertRaises(CheckpointIntegrityError):
                    ByzantineResilientAggregator(store, _SMALL_CFG)
            finally:
                target.unlink()
            # A structurally invalid pending schema (round_id >= u64) must fail closed.
            bad = {
                "version": 1,
                "parent_checkpoint_digest": "a" * 64,
                "round_id": 2**64,
                "child_checkpoint_digest": "b" * 64,
                "lineage_hash": "c" * 64,
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            target.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, _SMALL_CFG)


class TestRedTeamByzantineAndCommitReveal(unittest.TestCase):
    """S5/S9: poisoned updates, commit-reveal, replay audit, validation gate."""

    def test_poison_100x_negated_nan_filtered_and_lineage_advances(self) -> None:
        for codec in ("fp16", "int8"):
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as td:
                honest = ("h0", "h1", "h2", "h3")
                roster = honest + ("b100", "bneg", "bnan")
                store, corpus, genesis, spec = _setup_round(td, roster=roster, codec=codec, H=1)
                agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
                agg.open_round(spec)
                prepared = _prepare(store, corpus, spec, roster)

                submissions = {}
                for w in honest:
                    submissions[w] = prepared[w].compressed_delta
                for w, mutate in (
                    ("b100", lambda d: {k: v * 100.0 for k, v in d.items()}),
                    ("bneg", lambda d: {k: -v for k, v in d.items()}),
                    ("bnan", lambda d: {k: torch.full_like(v, float("nan")) for k, v in d.items()}),
                ):
                    poisoned = mutate(prepared[w].raw_delta)
                    comp = compress_delta(
                        poisoned, codec=codec, allow_nonfinite=(w == "bnan")
                    )
                    submissions[w] = comp
                    submissions[w + "_commit"] = Commitment.create(
                        round_id=1, worker_id=w, compressed_delta_digest=comp.digest,
                        local_loss=prepared[w].local_loss,
                    )

                for w in roster:
                    commit = (
                        submissions[w + "_commit"]
                        if w + "_commit" in submissions
                        else prepared[w].commitment
                    )
                    agg.submit_commitment(1, commit)
                agg.close_commit_window(1)
                for w in roster:
                    agg.submit_reveal(1, w, submissions[w])

                result = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
                self.assertEqual(set(result.accepted_workers), set(honest))
                self.assertTrue({"b100", "bneg", "bnan"} <= set(result.rejected_workers))
                self.assertTrue(result.rejected_workers["b100"].startswith("norm_above_threshold"))
                self.assertTrue(result.rejected_workers["bneg"].startswith("cosine_below_threshold"))
                self.assertEqual(result.rejected_workers["bnan"], "non_finite_values")
                self.assertEqual(set(result.accepted_workers) & set(result.rejected_workers), set())

                child = store.load_checkpoint(result.child_checkpoint_digest)
                self.assertEqual(child.manifest.parent_checkpoint_digest, genesis.child_checkpoint_digest)
                self.assertTrue(store.verify_lineage_chain(
                    [genesis.child_checkpoint_digest, result.child_checkpoint_digest], [spec]
                ))
                # Parent still intact and duplicate round reopen is idempotently rejected.
                self.assertEqual(
                    store.load_checkpoint(genesis.child_checkpoint_digest).manifest, genesis
                )
                fresh = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
                with self.assertRaises(DuplicateRoundError):
                    fresh.open_round(spec)

    def test_commit_reveal_mismatch_uncommitted_duplicate_and_malformed_frame(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(
                td, roster=roster, codec="fp16", H=1, outer_overrides={"min_quorum": 2}
            )
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = _prepare(store, corpus, spec, roster)
            for w in roster:
                agg.submit_commitment(1, prepared[w].commitment)
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_commitment(1, prepared["a"].commitment)
            agg.close_commit_window(1)
            with self.assertRaises(UncommittedWorkerError):
                agg.submit_reveal(1, "rogue", prepared["a"].compressed_delta)

            # "a" alters delta after commitment -> immediate terminal mismatch.
            tampered = compress_delta({k: v * 1.7 for k, v in prepared["a"].raw_delta.items()}, "fp16")
            with self.assertRaises(CommitmentMismatchError):
                agg.submit_reveal(1, "a", tampered)
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "a", prepared["a"].compressed_delta)

            # "d" submits a bogus frame after committing to its real delta -> mismatch terminal.
            bomb = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 200 * 1024 * 1024)
            for w in ("b", "c"):
                agg.submit_reveal(1, w, prepared[w].compressed_delta)
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "d", bomb)
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "d", prepared["d"].compressed_delta)
            res = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
            self.assertEqual(set(res.accepted_workers), {"b", "c"})
            self.assertEqual(res.rejected_workers.get("a"), "commitment_mismatch")
            self.assertTrue(str(res.rejected_workers.get("d")).startswith("malformed_delta"))

    def test_malformed_reveal_bound_to_commitment_rejected_without_retaining(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(td, roster=roster, codec="fp16", H=1)
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = _prepare(store, corpus, spec, roster)
            for w in ("a", "b", "c"):
                agg.submit_commitment(1, prepared[w].commitment)
            # Craft a valid-commitment frame then flip a payload bit before reveal.
            probe = prepared["d"].compressed_delta.wire_bytes
            corrupt = probe[:-1]  # header payload_len now exceeds actual bytes
            corrupt_digest = blake3_hex(corrupt)
            bad_commit = Commitment.create(
                round_id=1, worker_id="d", compressed_delta_digest=corrupt_digest,
                local_loss=prepared["d"].local_loss,
            )
            agg.submit_commitment(1, bad_commit)
            agg.close_commit_window(1)
            for w in ("a", "b", "c"):
                agg.submit_reveal(1, w, prepared[w].compressed_delta)
            retained_before = agg._active.retained_reveal_bytes
            # Wrong shape/codec flipped payload is rejected at preflight (not retained).
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "d", bytes(corrupt))
            self.assertEqual(agg._active.retained_reveal_bytes, retained_before)
            res = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
            self.assertEqual(set(res.accepted_workers), {"a", "b", "c"})
            self.assertIn("d", res.rejected_workers)

    def test_replay_audit_catches_forged_update_and_validation_gate_blocks_degradation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(
                td, roster=roster, codec="fp16", H=1, outer_overrides={"audit_tol": 1e-2}
            )
            assignment = corpus.derive_worker_assignment(spec, "a")
            honest = DiLoCoWorker("a", store, corpus).compute_round_update(spec)
            parent_ckpt = store.load_checkpoint(genesis.child_checkpoint_digest)
            ok = audit_worker_update(
                spec, parent_ckpt, assignment.slice_bytes, assignment.worker_seed,
                honest.compressed_delta, tol=1e-2,
            )
            self.assertTrue(ok.passed, ok.reason)

            forged_delta = {k: v * 1.07 for k, v in honest.raw_delta.items()}
            forged = compress_delta(forged_delta, "fp16")
            bad = audit_worker_update(
                spec, parent_ckpt, assignment.slice_bytes, assignment.worker_seed,
                forged, tol=1e-2,
            )
            self.assertFalse(bad.passed)
            # Swapped seed also fails deterministic replay.
            wrong_seed = audit_worker_update(
                spec, parent_ckpt, assignment.slice_bytes, assignment.worker_seed ^ 0x55,
                honest.compressed_delta, tol=1e-2,
            )
            self.assertFalse(wrong_seed.passed)

            # Full round: d submits near-norm forged delta; audit_sample_count=4 evicts it.
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = _prepare(store, corpus, spec, roster)
            forged_d = compress_delta({k: v * 1.07 for k, v in prepared["d"].raw_delta.items()}, "fp16")
            for w in roster:
                if w == "d":
                    commit = Commitment.create(
                        round_id=1, worker_id="d", compressed_delta_digest=forged_d.digest,
                        local_loss=prepared[w].local_loss,
                    )
                else:
                    commit = prepared[w].commitment
                agg.submit_commitment(1, commit)
            agg.close_commit_window(1)
            for w in roster:
                agg.submit_reveal(1, w, forged_d if w == "d" else prepared[w].compressed_delta)
            res = agg.finalize_round(corpus.eval_bytes, corpus=corpus)
            self.assertNotIn("d", res.accepted_workers)
            self.assertTrue(res.rejected_workers["d"].startswith("replay_audit_failed"))
            self.assertEqual(set(res.accepted_workers), {"a", "b", "c"})
            fresh = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            self.assertIn("d", fresh.evicted_workers_for_run(spec.run_id))
            self.assertEqual(fresh.active_roster_for_run(spec.run_id, roster), ("a", "b", "c"))

            # Validation gate blocks catastrophic candidate without mutating ledger.
            parent_weights = store.load_checkpoint(genesis.child_checkpoint_digest).weights
            candidate = {k: v.detach().clone() for k, v in parent_weights.items()}
            candidate["lm_head.weight"] = torch.zeros_like(candidate["lm_head.weight"])
            candidate["lm_head.weight"][0, :] = 100.0
            ledger_before = store.read_committed_ledger()
            with self.assertRaises(ValidationGateError):
                agg.evaluate_validation_gate(
                    parent_weights=parent_weights,
                    candidate_weights=candidate,
                    eval_bytes=corpus.eval_bytes,
                    round_spec=spec,
                )
            self.assertEqual(store.read_committed_ledger(), ledger_before)

    def test_concurrent_duplicate_reveals_and_finalizers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(td, roster=roster, codec="int8", H=1)
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = _prepare(store, corpus, spec, roster)
            for w in roster:
                agg.submit_commitment(1, prepared[w].commitment)
            agg.close_commit_window(1)

            results: list[str] = []
            errs: list[Exception] = []
            lock = threading.Lock()
            barrier = threading.Barrier(4, timeout=15)
            frame = prepared["a"].compressed_delta

            def reveal_same():
                barrier.wait()
                try:
                    agg.submit_reveal(1, "a", frame)
                    with lock:
                        results.append("ok")
                except DuplicateSubmissionError as exc:
                    with lock:
                        errs.append(exc)

            threads = [threading.Thread(target=reveal_same) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(20)
            self.assertEqual(len(results), 1, errs)
            self.assertEqual(len(errs), 3)
            self.assertEqual(agg._active.retained_reveal_bytes, frame.byte_size)
            for w in ("b", "c", "d"):
                agg.submit_reveal(1, w, prepared[w].compressed_delta)

            outcomes = []
            b2 = threading.Barrier(2, timeout=15)

            def fin():
                b2.wait()
                try:
                    outcomes.append(agg.finalize_round(corpus.eval_bytes, corpus=corpus))
                except ValidationError as exc:
                    outcomes.append(exc)

            t1, t2 = threading.Thread(target=fin), threading.Thread(target=fin)
            t1.start(); t2.start(); t1.join(30); t2.join(30)
            oks = [o for o in outcomes if not isinstance(o, Exception)]
            fails = [o for o in outcomes if isinstance(o, Exception)]
            self.assertEqual(len(oks), 1, outcomes)
            self.assertEqual(len(fails), 1)
            ledger = store.read_committed_ledger()
            self.assertEqual(len(ledger), 1)
            self.assertEqual(ledger[(genesis.child_checkpoint_digest, 1)], oks[0].child_checkpoint_digest)


class TestRedTeamS1S7S10(unittest.TestCase):
    """S1 no network/DNS, S7 failover-independent local run, S10 closed ops/limits/canary."""

    def test_s1_no_socket_or_dns_during_full_training_round(self) -> None:
        def forbid(*a, **k):
            raise AssertionError("network/DNS call forbidden in production path")

        with tempfile.TemporaryDirectory() as td, \
             mock.patch.object(socket, "socket", forbid), \
             mock.patch.object(socket, "create_connection", forbid), \
             mock.patch.object(socket, "getaddrinfo", forbid), \
             mock.patch.object(socket, "gethostbyname", forbid), \
             mock.patch.object(socket, "gethostbyname_ex", forbid):
            report = run_diloco_training(
                store_dir=td,
                run_id="rt-network",
                worker_ids=("h0", "h1", "h2", "h3"),
                num_rounds=1,
                inner_steps_H=1,
                compression="fp16",
                model_config=_SMALL_CFG,
                model_seed=11,
                inner_optimizer_config=_inner_cfg(),
                outer_optimizer_config=default_outer_optimizer_config(
                    compression="fp16", audit_sample_count=4
                ),
            )
            self.assertEqual(len(report.checkpoint_chain), 2)
            store = CheckpointStore(td)
            self.assertTrue(store.verify_lineage_chain(report.checkpoint_chain, report.round_specs))
            # Canary/no prompt text in result metadata or error reasons.
            res = report.round_results[0]
            for text in (
                json.dumps(res.rejected_workers),
                str(res.accepted_workers),
                str(report.checkpoint_chain),
            ):
                self.assertNotIn("When the autumn equinox arrived", text)
                self.assertNotIn("CANARY", text)

    def test_s2_s10_limits_and_closed_op_table_reject_bombs_before_alloc(self) -> None:
        # Closed codec/format table rejects arbitrary op/pickle tags.
        cfg = _SMALL_CFG
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            weights = create_model(cfg, seed=1).parameter_state_dict()
            with self.assertRaises((ValidationError, CheckpointIntegrityError)):
                deserialize_tensors(b"anything", "pickle")
            with self.assertRaises(ValidationError):
                compress_delta({"x": torch.ones(2)}, codec="python-kernel")
            # Oversized/overflow model and batch limits fail before tensor allocation.
            bad_cfg = ModelConfig(vocab_size=10_000_000, d_model=65_536, n_heads=256, n_layers=256, d_ff=65_536)
            tracemalloc.start()
            try:
                with self.assertRaises(ResourceLimitError):
                    bad_cfg.validate_limits()
                limit_spec = RoundSpec(
                    run_id="limits", round_id=1, parent_checkpoint_digest="0" * 64,
                    dataset_manifest_digest="1" * 64, shard_assignment_seed=bytes(32),
                    inner_steps_H=1, inner_optimizer_config=_inner_cfg(),
                    outer_optimizer_config=default_outer_optimizer_config(),
                    eval_shard_digest="2" * 64, deadline_epoch_ms=1, worker_roster=("a", "b", "c"),
                )
                with self.assertRaises(ResourceLimitError):
                    validate_execution_limits(
                        limit_spec,
                        d_model=bad_cfg.d_model, d_ff=bad_cfg.d_ff, n_heads=bad_cfg.n_heads,
                        vocab_size=bad_cfg.vocab_size, max_model_seq_len=bad_cfg.max_seq_len,
                        n_layers=bad_cfg.n_layers, limits=ExecutionLimits(),
                    )
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 2 * 1024 * 1024)

            # Oversized raw shard and non-flat memoryview must be rejected before copy.
            huge_view = memoryview(bytearray(1024)).cast("H")
            with self.assertRaises(ValidationError):
                snapshot_flat_bytes(huge_view, label="shard", max_bytes=2048)
            with self.assertRaises(ResourceLimitError):
                snapshot_flat_bytes(bytearray(4096), label="shard", max_bytes=2048)

            # Rejecting a 64 MiB oversized shard never allocates/copies it.
            huge = bytes(3 * 1024 * 1024)
            tracemalloc.start()
            try:
                with self.assertRaises(ResourceLimitError):
                    snapshot_flat_bytes(huge, label="shard", max_bytes=1024 * 1024)
                peak = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertLess(peak, 256 * 1024)


class TestRedTeamStrictSchemaBugs(unittest.TestCase):
    """Regression tests exposing type-confused round IDs and malformed store metadata."""

    def test_bool_round_id_must_not_close_or_abort_active_round(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(td, roster=roster, H=1)
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            with self.assertRaises(ValidationError):
                agg.close_commit_window(True)
            # State machine must still be in commit phase.
            self.assertEqual(agg._active.phase, "commit")
            with self.assertRaises(ValidationError):
                agg.abort_round(True)
            self.assertIsNotNone(agg._active)

    def test_float_round_id_on_submit_reveal_must_raise_diloco_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            roster = ("a", "b", "c", "d")
            store, corpus, genesis, spec = _setup_round(td, roster=roster, H=1)
            agg = ByzantineResilientAggregator(store, _SMALL_CFG, corpus=corpus)
            agg.open_round(spec)
            prepared = _prepare(store, corpus, spec, roster)
            for w in roster:
                agg.submit_commitment(1, prepared[w].commitment)
            agg.close_commit_window(1)
            with self.assertRaises(ValidationError):
                agg.submit_reveal(1.0, "a", prepared["a"].compressed_delta)
            self.assertEqual(agg._active.retained_reveal_bytes, 0)
            # Integer round still works after bad call.
            agg.submit_reveal(1, "a", prepared["a"].compressed_delta)
            self.assertEqual(agg._active.retained_reveal_bytes, prepared["a"].compressed_delta.byte_size)

    def test_pending_journal_oversize_round_id_raises_integrity_not_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            pending = {
                "version": 1,
                "parent_checkpoint_digest": "a" * 64,
                "round_id": int("9" * 300),
                "child_checkpoint_digest": "b" * 64,
                "lineage_hash": "c" * 64,
                "staging_name": None,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            (Path(td) / ".pending_commit.json").write_text(json.dumps(pending), encoding="utf-8")
            with self.assertRaises(CheckpointIntegrityError):
                ByzantineResilientAggregator(store, _SMALL_CFG)

    def test_evictions_version_bool_must_be_integrity_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            (Path(td) / "evicted_workers.json").write_text(
                json.dumps({"version": True, "runs": {}}), encoding="utf-8"
            )
            agg = ByzantineResilientAggregator(store, _SMALL_CFG)
            with self.assertRaises(CheckpointIntegrityError):
                agg.evicted_workers_for_run("some-run")


if __name__ == "__main__":
    unittest.main()

"""Red-team cycle 4: admission-budget math, canonical spec caps, wire mutation matrix,
commitment domain separation, recovery journal ownership, and eviction/retention edges.

All tests are permanent regression attacks over public or explicitly pinned boundaries.
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parents[2])
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

import torch

from pu_diloco.aggregator import (
    ByzantineResilientAggregator,
    select_audit_order,
)
from pu_diloco.checkpoint import (
    CheckpointStore,
    LineageEdge,
    compute_checkpoint_digest,
    parse_applied_rounds_ledger,
)
from pu_diloco.compression import (
    CODEC_FP16,
    CODEC_INT8_BLK32,
    HEADER_FMT,
    INT8_BLOCK_SIZE,
    MAX_NAME_BYTES,
    WIRE_MAGIC,
    WIRE_VERSION,
    CompressedDelta,
    compress_delta,
    decompress_delta,
    preflight_delta,
    validate_wire_buffer,
)
from pu_diloco.corpus import PublicCorpus
from pu_diloco.hash_utils import blake3_hex, canonical_json_bytes, compute_commit_digest
from pu_diloco.model import ModelConfig, create_model, evaluate_loss
from pu_diloco.spec import (
    CheckpointIntegrityError,
    Commitment,
    CommitmentMismatchError,
    DiLoCoError,
    DuplicateSubmissionError,
    ExecutionLimits,
    InsufficientQuorumError,
    MalformedDeltaError,
    ResourceLimitError,
    RoundSpec,
    ValidationError,
    WeightRows,
    default_inner_optimizer_config,
    default_outer_optimizer_config,
    preflight_training_shard,
    snapshot_flat_bytes,
    snapshot_worker_roster,
)
from pu_diloco.worker import DiLoCoWorker


def setUpModule() -> None:
    unittest.addModuleCleanup(torch.set_num_threads, torch.get_num_threads())
    torch.set_num_threads(1)


_CFG = ModelConfig(vocab_size=256, d_model=8, n_heads=2, n_layers=1, d_ff=8, max_seq_len=128)


def _inner() -> dict:
    return default_inner_optimizer_config(
        lr=4e-3, weight_decay=0.01, clip_norm=1.0, batch_size=4, seq_len=64
    )


def _outer(codec: str = "fp16", **overrides) -> dict:
    cfg = default_outer_optimizer_config(
        compression=codec, audit_sample_count=3, audit_tol=1e-2
    )
    cfg.update(overrides)
    return cfg


def _spec(corpus: PublicCorpus, parent: str, roster=("a", "b", "c"), **kw) -> RoundSpec:
    params = dict(
        run_id="rt4",
        round_id=1,
        parent_checkpoint_digest=parent,
        dataset_manifest_digest=corpus.dataset_manifest_digest,
        shard_assignment_seed=bytes(range(32)),
        inner_steps_H=1,
        inner_optimizer_config=_inner(),
        outer_optimizer_config=_outer(kw.pop("codec", "fp16")),
        eval_shard_digest=corpus.eval_shard_digest,
        deadline_epoch_ms=int(time.time() * 1000) + 120_000,
        worker_roster=roster,
        model_config=_CFG.to_dict(),
    )
    params.update(kw)
    return RoundSpec(**params)


def _genesis(store: CheckpointStore, corpus: PublicCorpus, seed: int = 7) -> str:
    model = create_model(_CFG, seed=seed)
    loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
    manifest = store.save_genesis(
        weights=model.parameter_state_dict(),
        model_config=_CFG,
        val_loss=loss,
        eval_shard_digest=corpus.eval_shard_digest,
        eval_seq_len=64,
        eval_batch_size=4,
    )
    return manifest.child_checkpoint_digest


def _pack_frame(
    codec_id: int,
    block_size: int,
    tensors: list[tuple[bytes, tuple[int, ...], bytes]],
    *,
    num_tensors_override: int | None = None,
    trailing: bytes = b"",
) -> bytes:
    payload = bytearray()
    for name, shape, data in tensors:
        nb = name.encode() if isinstance(name, str) else name
        payload += struct.pack("<H", len(nb)) + nb
        payload += struct.pack("<B", len(shape))
        for dim in shape:
            payload += struct.pack("<I", dim)
        payload += data
    payload += trailing
    header = struct.pack(
        HEADER_FMT,
        WIRE_MAGIC,
        WIRE_VERSION,
        codec_id,
        block_size,
        len(tensors) if num_tensors_override is None else num_tensors_override,
        len(payload),
    )
    return header + bytes(payload)


class TestCycle4ShardAdmission(unittest.TestCase):
    def test_packed_row_rounding_and_every_budget_boundary(self) -> None:
        corpus = PublicCorpus()
        spec = _spec(corpus, blake3_hex(b"parent"))
        # Partial MX blocks pad per row, never sharing a scale block across rows.
        cases = (
            ("MXFP4", 1, 17),
            ("MXFP4", 31, 17),
            ("MXFP4", 32, 17),
            ("MXFP4", 33, 34),
            ("MXFP8", 1, 33),
            ("MXFP8", 32, 33),
            ("MXFP8", 33, 66),
            ("FP16", 33, 66),
            ("BF16", 7, 14),
            ("FP32", 9, 36),
        )
        for dtype, width, per_row in cases:
            with self.subTest(dtype=dtype, width=width):
                group = WeightRows(dtype, rows=5, width=width, resident_rows=3, trainable=True)
                budget = preflight_training_shard(
                    spec,
                    weights=(group,),
                    boundary_shape=(2, 3),
                    boundary_dtype="BF16",
                    max_storage_bytes=10**9,
                    max_active_bytes=10**9,
                    kv_bytes_per_token=7,
                    recurrent_bytes_per_sequence=11,
                    num_experts=4,
                    top_k=2,
                )
                self.assertEqual(budget.storage_bytes, 5 * per_row)
                self.assertEqual(budget.resident_weight_bytes, 3 * per_row)
                self.assertEqual(budget.update_bytes, 5 * width * 4)
                self.assertEqual(budget.gather_bytes, 3 * 5 * width * 4)

        # Huge widths/rows still use Python bigints and reject by the cap, not overflow.
        huge = WeightRows("MXFP4", rows=2**63, width=2**32, resident_rows=0, trainable=True)
        with self.assertRaises(ResourceLimitError):
            preflight_training_shard(
                spec, weights=(huge,), boundary_shape=(1,), boundary_dtype="FP32",
                max_storage_bytes=1024, max_active_bytes=1024,
            )
        # Paged weights count trainable rows in the update gather even with resident_rows=0.
        paged = WeightRows("FP32", rows=10, width=8, resident_rows=0, trainable=True)
        with self.assertRaises(ResourceLimitError):
            preflight_training_shard(
                spec, weights=(paged,), boundary_shape=(1,), boundary_dtype="FP32",
                max_storage_bytes=10**9, max_active_bytes=10**9,
                limits=ExecutionLimits(max_gather_bytes=3 * 10 * 8 * 4 - 1),
            )

        bad_calls = (
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6, kv_bytes_per_token=-1),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6, kv_bytes_per_token=2**64),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(True,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,) * 9, boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(2**32,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 2**64, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, 1),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=True, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6, num_experts=4, top_k=0),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6, num_experts=2**31 + 1, top_k=1),
            dict(weights="not-a-tuple", boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6),
            dict(weights=(WeightRows("FP32", 1, 1, 1, True),), boundary_shape=(1,), boundary_dtype="FP32",
                 max_storage_bytes=10**6, max_active_bytes=10**6, limits=None),
        )
        for kwargs in bad_calls:
            with self.subTest(kwargs=kwargs), self.assertRaises((ValidationError, ResourceLimitError)):
                preflight_training_shard(spec, **kwargs)

        # A draft spec without roster cannot preflight a sharded participant.
        draft = replace(spec, worker_roster=())
        with self.assertRaises(ValidationError):
            preflight_training_shard(
                draft,
                weights=(WeightRows("FP32", 1, 1, 1, True),),
                boundary_shape=(1,), boundary_dtype="FP32",
                max_storage_bytes=10**6, max_active_bytes=10**6,
            )


class TestCycle4SpecAndCommitment(unittest.TestCase):
    def test_roster_snapshot_and_optional_caps_are_strict_and_canonical(self) -> None:
        corpus = PublicCorpus()
        roster = ["w3", "w1", "w2"]
        spec = _spec(corpus, "0" * 64, roster=roster)
        roster.append("late")
        self.assertEqual(spec.worker_roster, ("w1", "w2", "w3"))
        # Seed/config aliases are detached from caller containers.
        seed = bytearray(range(32))
        mutable_inner = _inner()
        mutable_model = _CFG.to_dict()
        aliased = RoundSpec(
            run_id="rt4-alias", round_id=1, parent_checkpoint_digest="0" * 64,
            dataset_manifest_digest=corpus.dataset_manifest_digest,
            shard_assignment_seed=seed, inner_steps_H=1,
            inner_optimizer_config=mutable_inner,
            outer_optimizer_config=_outer(max_participants=8, max_round_bytes=4096),
            eval_shard_digest=corpus.eval_shard_digest,
            deadline_epoch_ms=123, worker_roster=["a", "b", "c"],
            model_config=mutable_model,
        )
        seed[0] = 0xFF
        mutable_inner["lr"] = 999.0
        mutable_model["d_model"] = 999
        self.assertEqual(aliased.shard_assignment_seed, bytes(range(32)))
        self.assertEqual(aliased.inner_optimizer_config["lr"], 4e-3)
        self.assertEqual(aliased.model_config["d_model"], 8)
        roundtrip = RoundSpec.from_canonical_bytes(aliased.to_canonical_bytes())
        self.assertEqual(roundtrip, aliased)
        self.assertEqual(roundtrip.outer_optimizer_config["max_participants"], 8)
        self.assertEqual(roundtrip.outer_optimizer_config["max_round_bytes"], 4096)

        # Optional caps reject bools, zero, out-of-range and below-quorum values.
        for override in (
            {"max_participants": True}, {"max_participants": 0}, {"max_participants": 2},
            {"max_participants": 2**64}, {"max_round_bytes": False},
            {"max_round_bytes": 0}, {"max_round_bytes": 2**64},
        ):
            with self.subTest(override=override), self.assertRaises(ValidationError):
                _spec(corpus, "0" * 64, outer_optimizer_config=_outer(**override))

        # Canonical bytes reject duplicate keys, alternate whitespace/seed case and extras.
        good = aliased.to_canonical_bytes()
        seed_hex = bytes(range(32)).hex()
        objects = [
            good,
            b'{"run_id":"rt4-alias","run_id":"rt4-alias"}',
            good.replace(seed_hex.encode(), seed_hex.upper().encode(), 1),
            good.replace(b",", b", ", 1),
            good[:-1] + b',"extra":1}',
        ]
        self.assertIsInstance(RoundSpec.from_canonical_bytes(objects[0]), RoundSpec)
        for raw in objects[1:]:
            with self.subTest(raw=raw[:80]), self.assertRaises((ValidationError, ResourceLimitError)):
                RoundSpec.from_canonical_bytes(raw)

        # Roster bounds and duplicate/non-str/oversize worker IDs.
        self.assertEqual(snapshot_worker_roster(["b", "a"]), ("a", "b"))
        with self.assertRaises(ValidationError):
            snapshot_worker_roster(["a", "a"])
        with self.assertRaises(ValidationError):
            snapshot_worker_roster(["a", 1])
        with self.assertRaises(ResourceLimitError):
            snapshot_worker_roster(["x"] * 1025)

    def test_commitment_field_types_and_domain_separation(self) -> None:
        digest = "ab" * 32
        base = Commitment.create(
            round_id=1, worker_id="a", compressed_delta_digest=digest,
            local_loss=1.5, timestamp_ms=10,
        )
        self.assertEqual(
            base.commit_digest,
            compute_commit_digest(1, "a", digest, 1.5),
        )
        # Same numeric loss with int vs float commits identically.
        self.assertEqual(
            Commitment.create(
                round_id=1, worker_id="a", compressed_delta_digest=digest,
                local_loss=1, timestamp_ms=0,
            ).commit_digest,
            compute_commit_digest(1, "a", digest, 1.0),
        )
        # Every bound field changes the commitment domain.
        variants = (
            compute_commit_digest(2, "a", digest, 1.5),
            compute_commit_digest(1, "b", digest, 1.5),
            compute_commit_digest(1, "a", "cd" * 32, 1.5),
            compute_commit_digest(1, "a", digest, 1.5000000001),
        )
        for variant in variants:
            self.assertNotEqual(variant, base.commit_digest)

        for kwargs in (
            dict(round_id=True, worker_id="a", compressed_delta_digest=digest, local_loss=1.0),
            dict(round_id=2**64, worker_id="a", compressed_delta_digest=digest, local_loss=1.0),
            dict(round_id=1, worker_id="", compressed_delta_digest=digest, local_loss=1.0),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest.upper(), local_loss=1.0),
            dict(round_id=1, worker_id="a", compressed_delta_digest="zz" * 32, local_loss=1.0),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=float("nan")),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=float("inf")),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=True),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=10**400),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=1.0, timestamp_ms=-1),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=1.0, timestamp_ms=True),
            dict(round_id=1, worker_id="a", compressed_delta_digest=digest, local_loss=1.0, timestamp_ms=2**64),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(DiLoCoError):
                Commitment.create(**kwargs)

        # Forwarding a changed digest must fail Commitment.verify, not silently accept.
        with self.assertRaises(CommitmentMismatchError):
            Commitment(
                round_id=1, worker_id="a", compressed_delta_digest="cd" * 32,
                local_loss=1.5, commit_digest=base.commit_digest,
            )


class TestCycle4WireMutations(unittest.TestCase):
    def test_truncations_bitflips_and_hostile_frames_never_escape_protocol_errors(self) -> None:
        delta = {
            "z": torch.linspace(-0.5, 0.5, 33),
            "a": torch.linspace(-1.0, 1.0, 70).reshape(7, 10),
        }
        for codec in ("fp16", "int8"):
            cd = compress_delta(delta, codec=codec)
            raw = cd.wire_bytes
            for cut in range(len(raw)):
                with self.subTest(codec=codec, cut=cut), self.assertRaises(MalformedDeltaError):
                    preflight_delta(raw[:cut])
            # Every single-bit mutation either stays schema-valid (payload bit) or is rejected.
            for pos in range(0, len(raw), max(1, len(raw) // 40)):
                for bit in (0, 3, 7):
                    mut = bytearray(raw)
                    mut[pos] ^= 1 << bit
                    try:
                        preflight_delta(bytes(mut))
                        out = decompress_delta(bytes(mut))
                        self.assertEqual(len(out), 2)
                        self.assertEqual(sorted(tuple(t.shape) for t in out.values()), [(7, 10), (33,)])
                    except MalformedDeltaError:
                        pass

        # Crafted structured bombs.
        name = b"x"
        hdr = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 2)
        crafted = [
            # duplicate names
            _pack_frame(CODEC_FP16, 0, [("x", (1,), b"\x00\x00"), ("x", (1,), b"\x00\x00")]),
            # invalid UTF-8 name
            _pack_frame(CODEC_FP16, 0, [(b"\xff\xfe", (1,), b"\x00\x00")]),
            # empty name
            _pack_frame(CODEC_FP16, 0, [(b"", (1,), b"\x00\x00")]),
            # name_len > MAX_NAME_BYTES
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 2 + MAX_NAME_BYTES + 1 + 1 + 4 + 2)
            + struct.pack("<H", MAX_NAME_BYTES + 1) + b"n" * (MAX_NAME_BYTES + 1) + struct.pack("<BIH", 1, 1, 0),
            # rank > 8
            _pack_frame(CODEC_FP16, 0, [("x", (1,) * 9, b"\x00" * 18)]),
            # zero dimension
            _pack_frame(CODEC_FP16, 0, [("x", (1, 0), b"")]),
            # trailing byte
            _pack_frame(CODEC_FP16, 0, [("x", (1,), b"\x00\x00")], trailing=b"\x00"),
            # wrong block size for int8 / fp16
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_INT8_BLK32, 16, 1, 0),
            # bad magic/version/codec
            struct.pack(HEADER_FMT, b"NOPE", WIRE_VERSION, CODEC_FP16, 0, 1, 0),
            struct.pack(HEADER_FMT, WIRE_MAGIC, 2, CODEC_FP16, 0, 1, 0),
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, 9, 0, 1, 0),
            # num_tensors 0 / over MAX_TENSORS
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 0, 0),
            struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 4097, 0),
            # numel overflow (u32 max squared-ish) with matching claimed payload=0
            _pack_frame(CODEC_FP16, 0, [("x", (65536, 65536), b"")], num_tensors_override=1),
            # short header payload count mismatch
            hdr + b"\x00" * 100,
        ]
        for frame in crafted:
            with self.subTest(frame=frame[:24]), self.assertRaises(MalformedDeltaError):
                preflight_delta(frame)

        # K=32 tail boundary exact decode for int8 (31/32/33 elements).
        for n in (1, 31, 32, 33, 64, 65):
            t = torch.arange(n, dtype=torch.float32) * 0.25 - 1.0
            frame = compress_delta({"t": t}, codec="int8")
            self.assertEqual(frame.byte_size, 16 + 2 + 1 + 1 + 4 + ((n + INT8_BLOCK_SIZE - 1) // INT8_BLOCK_SIZE) * 4 + n + 0)
            out = decompress_delta(frame, expected_codec="int8", expected_shapes={"t": (n,)})
            self.assertLess(float((out["t"] - t).abs().max().item()), 0.06)

        # Wrapper metadata tamper via frozen object.__setattr__ must be rejected at preflight.
        good = compress_delta({"x": torch.ones(4)}, "fp16")
        for field, value in (("codec", "int8"), ("num_tensors", 2)):
            forged = compress_delta({"x": torch.ones(4)}, "fp16")
            object.__setattr__(forged, field, value)
            with self.assertRaises(MalformedDeltaError):
                preflight_delta(forged)

        # Hostile memoryviews / released views fail structured.
        mv_str = memoryview(b"1234").cast("H")
        with self.assertRaises(MalformedDeltaError):
            validate_wire_buffer(mv_str)
        mv_2d = memoryview(b"1234").cast("B", (2, 2))
        with self.assertRaises(MalformedDeltaError):
            validate_wire_buffer(mv_2d)
        mv_noncontig = memoryview(b"abcdef")[::2]
        with self.assertRaises(MalformedDeltaError):
            validate_wire_buffer(mv_noncontig)
        mv_released = memoryview(b"abcd")
        mv_released.release()
        with self.assertRaises(MalformedDeltaError):
            validate_wire_buffer(mv_released)
        # Mutable alias snapshot: mutate original bytearray after wrapping.
        alias = bytearray(good.wire_bytes)
        wrapped = CompressedDelta.from_wire_bytes(alias)
        alias[0] ^= 0xFF
        self.assertEqual(wrapped.wire_bytes, good.wire_bytes)
        self.assertEqual(decompress_delta(wrapped)["x"].tolist(), [1.0, 1.0, 1.0, 1.0])


class TestCycle4CheckpointRecoveryAndLedger(unittest.TestCase):
    def test_ledger_duplicate_children_and_pending_v2_ownership_checks(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            corpus = PublicCorpus()
            parent = _genesis(store, corpus)
            spec = _spec(corpus, parent)
            model = create_model(_CFG, seed=9)
            weights = model.parameter_state_dict()
            loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
            manifest, tmp_dir = store.stage_checkpoint(
                weights=weights,
                outer_state={k: torch.zeros_like(v) for k, v in weights.items()},
                model_config=_CFG,
                round_id=1,
                parent_checkpoint_digest=parent,
                lineage_hash=spec.lineage_hash(),
                val_loss=loss,
                parent_val_loss=loss,
                eval_shard_digest=spec.eval_shard_digest,
                eval_seq_len=64,
                eval_batch_size=4,
                round_spec=spec,
            )
            child = manifest.child_checkpoint_digest
            # Duplicate child mapped by two different ledger keys is rejected.
            bad_ledger = canonical_json_bytes({
                "version": 1,
                "applied": [
                    {"parent_checkpoint_digest": parent, "round_id": 1, "child_checkpoint_digest": child},
                    {"parent_checkpoint_digest": "1" * 64, "round_id": 1, "child_checkpoint_digest": child},
                ],
            })
            with self.assertRaises(CheckpointIntegrityError):
                parse_applied_rounds_ledger(bad_ledger)
            # Ledger entry self-mapping and genesis digest rejected.
            for parent_bad, child_bad in ((parent, parent), ("0" * 64, child), (parent, "0" * 64)):
                raw = canonical_json_bytes({
                    "version": 1,
                    "applied": [{
                        "parent_checkpoint_digest": parent_bad,
                        "round_id": 1,
                        "child_checkpoint_digest": child_bad,
                    }],
                })
                with self.subTest(parent=parent_bad, child=child_bad), \
                     self.assertRaises(CheckpointIntegrityError):
                    parse_applied_rounds_ledger(raw)

            # Pending v2 identity must match the live staging directory inode.
            ident = store.staged_identity(tmp_dir.name)
            pending_path = Path(td) / ".pending_commit.json"
            base_pending = {
                "version": 2,
                "staging_identity": [ident.st_dev, ident.st_ino],
                "parent_checkpoint_digest": parent,
                "round_id": 1,
                "child_checkpoint_digest": child,
                "lineage_hash": spec.lineage_hash(),
                "staging_name": tmp_dir.name,
                "ckpt_existed_before": False,
                "edge_existed_before": False,
            }
            for bad_change in (
                {"staging_identity": [ident.st_dev, ident.st_ino + 1]},
                {"staging_identity": [ident.st_dev]},
                {"staging_identity": [True, ident.st_ino]},
                {"staging_name": None},
                {"staging_name": "../" + child[:16] + "-1-" + "a" * 12},
                {"round_id": True},
            ):
                bad = {**base_pending, **bad_change}
                pending_path.write_bytes(canonical_json_bytes(bad))
                with self.subTest(change=bad_change), self.assertRaises(CheckpointIntegrityError):
                    ByzantineResilientAggregator(store, _CFG)
            pending_path.unlink(missing_ok=True)
            # Original staged checkpoint remains usable and publishes cleanly.
            self.assertTrue(store.publish_staged_checkpoint(manifest, tmp_dir))
            self.assertEqual(store.load_checkpoint(child).manifest, manifest)

    def test_genesis_spec_binding_and_edge_schema_type_confusion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            corpus = PublicCorpus()
            store = CheckpointStore(td)
            model = create_model(_CFG, seed=5)
            weights = model.parameter_state_dict()
            loss = evaluate_loss(model, corpus.eval_bytes, seq_len=64, batch_size=4)
            manifest = store.save_genesis(weights=weights, model_config=_CFG, val_loss=loss)
            child = manifest.child_checkpoint_digest
            # Genesis must never carry a spec binding presence byte.
            with self.assertRaises(ValidationError):
                compute_checkpoint_digest(
                    b"w", b"", _CFG, round_id=0, parent_checkpoint_digest="0" * 64,
                    lineage_hash="0" * 64, spec_digest="a" * 64,
                )
            # Non-genesis standalone vs spec-bound addresses are domain-separated.
            a = compute_checkpoint_digest(
                b"w", b"o", _CFG, round_id=1, parent_checkpoint_digest=child,
                lineage_hash="b" * 64, spec_digest=None, val_loss=1.0,
            )
            b = compute_checkpoint_digest(
                b"w", b"o", _CFG, round_id=1, parent_checkpoint_digest=child,
                lineage_hash="b" * 64, spec_digest="c" * 64, val_loss=1.0,
            )
            self.assertNotEqual(a, b)
            # Manifest tampering: swapped format, bad eval context, bool round_id.
            ck = store.checkpoint_path(child)
            original = (ck / "manifest.json").read_bytes()
            mdata = json.loads(original)
            for change in (
                {"weights_format": "pu-tensors-v1"},
                {"outer_state_format": "pu-tensors-v1"},
                {"round_id": True},
                {"eval_seq_len": True},
                {"parent_val_loss": float("nan")},
                {"val_loss": float("inf")},
                {"model_config": {**mdata["model_config"], "extra": 1}},
            ):
                altered = {**mdata, **change}
                (ck / "manifest.json").write_bytes(json.dumps(altered).encode())
                with self.subTest(change=change), self.assertRaises(CheckpointIntegrityError):
                    store.load_checkpoint(child)
            (ck / "manifest.json").write_bytes(original)
            self.assertEqual(store.load_checkpoint(child).digest, child)

            # Edge parser rejects missing/extra fields and bool/oversized round/keys.
            base_edge = {
                "format_version": 1,
                "parent_checkpoint_digest": child,
                "round_id": 1,
                "child_checkpoint_digest": "d" * 64,
                "lineage_hash": "e" * 64,
                "spec_digest": "f" * 64,
                "val_loss": 1.0,
            }
            self.assertIsInstance(LineageEdge.from_dict(base_edge), LineageEdge)
            for change in (
                {"round_id": True},
                {"round_id": 0},
                {"round_id": 2**64},
                {"val_loss": True},
                {"val_loss": float("nan")},
                {"spec_digest": "F" * 64},
                {"parent_val_loss": True},
            ):
                with self.subTest(change=change), self.assertRaises(CheckpointIntegrityError):
                    LineageEdge.from_dict({**base_edge, **change})
            for key in base_edge:
                missing = {k: v for k, v in base_edge.items() if k != key}
                with self.subTest(missing=key), self.assertRaises(CheckpointIntegrityError):
                    LineageEdge.from_dict(missing)


class TestCycle4AggregatorAttacks(unittest.TestCase):
    def test_pending_eviction_roster_cap_and_oversize_reveal_retention(self) -> None:
        corpus = PublicCorpus()
        with tempfile.TemporaryDirectory() as td:
            store = CheckpointStore(td)
            parent = _genesis(store, corpus)
            agg = ByzantineResilientAggregator(store, _CFG, corpus=corpus)
            # Pin an eviction for "d" in this run and verify roster/window exclusion.
            agg._record_run_evictions("rt4", 1, {"d": "replay_audit_failed"})
            self.assertEqual(agg.evicted_workers_for_run("rt4"), {"d": "replay_audit_failed"})
            self.assertEqual(agg.active_roster_for_run("rt4", ["a", "b", "c", "d"]), ("a", "b", "c"))
            with self.assertRaises(ValidationError):
                agg.open_round(_spec(corpus, parent, roster=("a", "b", "c", "d")))
            # Outer max_participants cap rejects before admitting the round.
            tight = _spec(
                corpus, parent, roster=("a", "b", "c", "d"),
                outer_optimizer_config=_outer(max_participants=3),
            )
            with self.assertRaises(ValidationError):
                agg.open_round(tight)
            spec = _spec(corpus, parent, roster=("a", "b", "c"))
            agg.open_round(spec)
            prepared = {w: DiLoCoWorker(w, store, corpus).compute_round_update(spec) for w in ("a", "b", "c")}
            for w in ("a", "b", "c"):
                agg.submit_commitment(1, prepared[w].commitment)
            agg.close_commit_window(1)

            # Worker "a" commits a header-only 128 MiB length-prefix bomb; reveal is rejected
            # before copying and no bytes are retained.
            bomb = struct.pack(HEADER_FMT, WIRE_MAGIC, WIRE_VERSION, CODEC_FP16, 0, 1, 128 * 1024 * 1024)
            bomb_commit = Commitment.create(
                round_id=1, worker_id="a",
                compressed_delta_digest=blake3_hex(bomb), local_loss=1.0,
            )
            # Replace a's commitment transcript entry -> first reject duplicate; use new round-free check:
            # submit_reveal of a mismatched frame must still be rejected against original commitment.
            with self.assertRaises(ValidationError):
                agg.submit_commitment(1, bomb_commit)
            with self.assertRaises(MalformedDeltaError):
                agg.submit_reveal(1, "a", bomb)
            self.assertEqual(agg._active.retained_reveal_bytes, 0)
            self.assertIn("a", agg._active.rejected_workers)
            # Terminal rejection: cannot retry with an honest reveal.
            with self.assertRaises(DuplicateSubmissionError):
                agg.submit_reveal(1, "a", prepared["a"].compressed_delta)

            # Worker "b" reveals via a mutable bytearray; snapshot is immutable.
            mutable = bytearray(prepared["b"].compressed_delta.wire_bytes)
            agg.submit_reveal(1, "b", mutable)
            expected_len = prepared["b"].compressed_delta.byte_size
            mutable[:] = b"\x00" * len(mutable)
            self.assertEqual(agg._active.retained_reveal_bytes, expected_len)
            # Worker "c" reveal succeeds; finalize still commits with a? a is rejected; b+c=2 < quorum 3.
            agg.submit_reveal(1, "c", prepared["c"].compressed_delta)
            with self.assertRaises(InsufficientQuorumError):
                agg.finalize_round(corpus.eval_bytes)
            self.assertEqual(store.read_committed_ledger(), {})

    def test_audit_order_commits_secret_nonce_and_filters_degenerate_vectors(self) -> None:
        corpus = PublicCorpus()
        spec = _spec(corpus, "0" * 64, roster=("a", "b", "c"))
        prepared = {
            w: Commitment.create(
                round_id=1, worker_id=w,
                compressed_delta_digest=blake3_hex(w.encode() * 32),
                local_loss=1.0 + i,
            )
            for i, w in enumerate(("a", "b", "c"))
        }
        zero = select_audit_order(spec, prepared, nonce=bytes(32))
        nonce = bytes(range(32))
        first = select_audit_order(spec, prepared, nonce=nonce)
        self.assertEqual(len(first), 3)
        self.assertEqual(set(first), {"a", "b", "c"})
        # Nonce changes rank across distinct secret nonces; bad nonce types/lengths rejected.
        orders = {select_audit_order(spec, prepared, nonce=bytes([i] * 32)) for i in range(16)}
        self.assertGreater(len(orders), 1)
        self.assertEqual(first, select_audit_order(spec, prepared, nonce=nonce))
        for bad_nonce in (b"", b"\x00" * 31, b"\x00" * 33, bytearray(32), 32):
            with self.subTest(nonce=bad_nonce), self.assertRaises(ValidationError):
                select_audit_order(spec, prepared, nonce=bad_nonce)

        # Degenerate filter: all-zero/NaN-safe math returns rejections, never accepts zeros.
        fn = ByzantineResilientAggregator._filter_and_compute_clip_scales
        good = [
            ("a", torch.tensor([1.0, 0.0])),
            ("b", torch.tensor([1.1, 0.1])),
            ("c", torch.tensor([0.9, -0.1])),
        ]
        survivors, scales, rejected, med = fn(
            good, norm_low_mult=0.1, norm_high_mult=1.6, norm_clip_mult=1.5, min_cosine=0.05
        )
        self.assertEqual(set(survivors), {"a", "b", "c"})
        self.assertTrue(all(0.0 < s <= 1.0 for s in scales))
        self.assertGreater(med, 0.0)
        # 100x, negated, zero, and orthogonal outliers rejected.
        poisoned = good + [
            ("x100", torch.tensor([100.0, 0.0])),
            ("neg", torch.tensor([-1.0, 0.0])),
            ("zero", torch.tensor([0.0, 0.0])),
        ]
        survivors, _, rejected, _ = fn(
            poisoned, norm_low_mult=0.1, norm_high_mult=1.6, norm_clip_mult=1.5, min_cosine=0.05
        )
        self.assertEqual(set(survivors), {"a", "b", "c"})
        self.assertEqual(set(rejected), {"x100", "neg", "zero"})
        # All-zero pool fails closed with zero survivors.
        survivors, _, rejected, med = fn(
            [("a", torch.zeros(3)), ("b", torch.zeros(3)), ("c", torch.zeros(3))],
            norm_low_mult=0.1, norm_high_mult=1.6, norm_clip_mult=1.5, min_cosine=0.05,
        )
        self.assertEqual(survivors, [])
        self.assertEqual(med, 0.0)
        self.assertEqual(set(rejected), {"a", "b", "c"})


if __name__ == "__main__":
    unittest.main()

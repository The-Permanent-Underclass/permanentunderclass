"""Content-addressed, immutable BLAKE3 checkpoint store with zero-pickle persistence."""

from __future__ import annotations

import json
import math
import os
import secrets
import shutil
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from pu_diloco.compression import _le_bytes_to_tensor, _tensor_to_le_bytes
from pu_diloco.hash_utils import (
    blake3_digest,
    blake3_hex,
    canonical_json_bytes,
    validate_hex_digest,
)
from pu_diloco.model import ModelConfig
from pu_diloco.spec import (
    GENESIS_DIGEST,
    CheckpointIntegrityError,
    RoundSpec,
    ValidationError,
)

try:
    from safetensors.torch import load as _st_load  # type: ignore[import-not-found]
    from safetensors.torch import save as _st_save  # type: ignore[import-not-found]

    _HAS_SAFETENSORS = True
except ImportError:  # pragma: no cover - fallback tested directly
    _HAS_SAFETENSORS = False

CHECKPOINT_DOMAIN = b"pu-checkpoint-v1"
FALLBACK_MAGIC = b"PUTS"
FALLBACK_VERSION = 1


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _serialize_tensors_fallback(state: dict[str, torch.Tensor]) -> bytes:
    """Deterministic zero-pickle canonical FP32 binary tensor encoding."""
    names = sorted(state.keys())
    buf = bytearray()
    buf.extend(struct.pack("<4sHI", FALLBACK_MAGIC, FALLBACK_VERSION, len(names)))
    for name in names:
        t = state[name].detach().cpu().to(torch.float32).contiguous()
        nb = name.encode("utf-8")
        buf.extend(struct.pack("<H", len(nb)))
        buf.extend(nb)
        buf.extend(struct.pack("<B", t.ndim))
        for d in t.shape:
            buf.extend(struct.pack("<I", int(d)))
        buf.extend(_tensor_to_le_bytes(t.view(-1)))
    return bytes(buf)


def _deserialize_tensors_fallback(raw: bytes) -> dict[str, torch.Tensor]:
    if len(raw) < 10:
        raise CheckpointIntegrityError("Truncated fallback tensor buffer")
    magic, version, num_tensors = struct.unpack_from("<4sHI", raw, 0)
    if magic != FALLBACK_MAGIC or version != FALLBACK_VERSION:
        raise CheckpointIntegrityError("Invalid fallback tensor magic or version")
    offset = 10
    out: dict[str, torch.Tensor] = {}
    for _ in range(num_tensors):
        if offset + 2 > len(raw):
            raise CheckpointIntegrityError("Truncated tensor name length")
        (name_len,) = struct.unpack_from("<H", raw, offset)
        offset += 2
        if offset + name_len + 1 > len(raw):
            raise CheckpointIntegrityError("Truncated tensor name or ndim")
        name = raw[offset : offset + name_len].decode("utf-8")
        offset += name_len
        (ndim,) = struct.unpack_from("<B", raw, offset)
        offset += 1
        if offset + ndim * 4 > len(raw):
            raise CheckpointIntegrityError("Truncated tensor shape")
        shape = struct.unpack_from(f"<{ndim}I", raw, offset)
        offset += ndim * 4
        numel = 1
        for d in shape:
            numel *= d
        nbytes = numel * 4
        if offset + nbytes > len(raw):
            raise CheckpointIntegrityError("Truncated tensor data")
        arr = _le_bytes_to_tensor(raw[offset : offset + nbytes], torch.float32)
        offset += nbytes
        out[name] = arr.reshape(shape).clone()
    if offset != len(raw):
        raise CheckpointIntegrityError("Trailing bytes in fallback tensor buffer")
    return out


def serialize_tensors(
    state: dict[str, torch.Tensor],
    *,
    use_safetensors: bool | None = None,
) -> tuple[bytes, str]:
    """Deterministically serialize a state dict using safetensors (or canonical binary fallback)."""
    if not state:
        return b"", "empty"
    canonical = {
        k: state[k].detach().cpu().to(torch.float32).contiguous()
        for k in sorted(state.keys())
    }
    want_st = _HAS_SAFETENSORS if use_safetensors is None else use_safetensors
    if want_st:
        if not _HAS_SAFETENSORS:
            raise ValidationError("safetensors requested but package is not installed")
        return bytes(_st_save(canonical)), "safetensors"
    return _serialize_tensors_fallback(canonical), "pu-tensors-v1"


def deserialize_tensors(raw: bytes, fmt: str) -> dict[str, torch.Tensor]:
    """Deserialize tensors from verified bytes (zero pickle)."""
    if fmt == "empty":
        if raw != b"":
            raise CheckpointIntegrityError("Expected empty bytes for 'empty' tensor format")
        return {}
    if fmt == "safetensors":
        if not _HAS_SAFETENSORS:
            raise CheckpointIntegrityError("Cannot load safetensors checkpoint without safetensors")
        try:
            loaded = _st_load(raw)
        except Exception as exc:
            raise CheckpointIntegrityError(f"Failed to decode safetensors: {exc}") from exc
        return {k: v.detach().cpu().to(torch.float32).contiguous().clone() for k, v in loaded.items()}
    if fmt == "pu-tensors-v1":
        return _deserialize_tensors_fallback(raw)
    raise CheckpointIntegrityError(f"Unsupported tensor format {fmt!r}")


def compute_checkpoint_digest(
    weights_bytes: bytes,
    outer_state_bytes: bytes,
    model_config: ModelConfig,
    *,
    round_id: int = 0,
    parent_checkpoint_digest: str = GENESIS_DIGEST,
    lineage_hash: str = GENESIS_DIGEST,
) -> str:
    """Compute content-addressed 32-byte BLAKE3 checkpoint digest bound to lineage identity."""
    if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
        raise ValidationError(f"round_id must be a non-negative integer, got {round_id!r}")
    try:
        parent_bytes = validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
        lineage_bytes = validate_hex_digest(lineage_hash, "lineage_hash")
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc
    w_hash = blake3_digest(weights_bytes)
    o_hash = blake3_digest(outer_state_bytes)
    cfg_hash = blake3_digest(canonical_json_bytes(model_config.to_dict()))
    return blake3_hex(
        CHECKPOINT_DOMAIN
        + w_hash
        + o_hash
        + cfg_hash
        + struct.pack("<Q", round_id)
        + parent_bytes
        + lineage_bytes
    )


@dataclass(frozen=True)
class CheckpointManifest:
    """Immutable metadata written alongside each content-addressed checkpoint."""

    format_version: int
    weights_format: str
    outer_state_format: str
    round_id: int
    parent_checkpoint_digest: str
    child_checkpoint_digest: str
    lineage_hash: str
    weights_digest: str
    outer_state_digest: str
    model_config: dict[str, Any]
    val_loss: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckpointManifest:
        try:
            return cls(
                format_version=int(data["format_version"]),
                weights_format=str(data["weights_format"]),
                outer_state_format=str(data["outer_state_format"]),
                round_id=int(data["round_id"]),
                parent_checkpoint_digest=str(data["parent_checkpoint_digest"]),
                child_checkpoint_digest=str(data["child_checkpoint_digest"]),
                lineage_hash=str(data["lineage_hash"]),
                weights_digest=str(data["weights_digest"]),
                outer_state_digest=str(data["outer_state_digest"]),
                model_config=dict(data["model_config"]),
                val_loss=float(data["val_loss"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointIntegrityError(f"Malformed checkpoint manifest: {exc}") from exc


@dataclass(frozen=True)
class LineageEdge:
    """Immutable persisted lineage edge binding (parent, round_id) -> child checkpoint."""

    format_version: int
    parent_checkpoint_digest: str
    round_id: int
    child_checkpoint_digest: str
    lineage_hash: str
    spec_digest: str
    val_loss: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LineageEdge:
        try:
            edge = cls(
                format_version=int(data["format_version"]),
                parent_checkpoint_digest=str(data["parent_checkpoint_digest"]),
                round_id=int(data["round_id"]),
                child_checkpoint_digest=str(data["child_checkpoint_digest"]),
                lineage_hash=str(data["lineage_hash"]),
                spec_digest=str(data["spec_digest"]),
                val_loss=float(data["val_loss"]),
            )
            validate_hex_digest(edge.parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(edge.child_checkpoint_digest, "child_checkpoint_digest")
            validate_hex_digest(edge.lineage_hash, "lineage_hash")
            validate_hex_digest(edge.spec_digest, "spec_digest")
            if edge.round_id < 1 or not math.isfinite(edge.val_loss):
                raise ValueError("Invalid round_id or non-finite val_loss in LineageEdge")
            return edge
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckpointIntegrityError(f"Malformed lineage edge: {exc}") from exc


@dataclass(frozen=True)
class CheckpointRecord:
    """Loaded and BLAKE3-verified checkpoint tensors and manifest."""

    manifest: CheckpointManifest
    weights: dict[str, torch.Tensor]
    outer_state: dict[str, torch.Tensor]


def _write_and_fsync(path: Path, data: bytes) -> None:
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


class CheckpointStore:
    """Immutable, atomic, BLAKE3 content-addressed checkpoint and lineage edge store."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.checkpoints_dir = self.root_dir / "checkpoints"
        self.edges_dir = self.root_dir / "edges"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.edges_dir.mkdir(parents=True, exist_ok=True)

    def checkpoint_path(self, digest: str) -> Path:
        try:
            validate_hex_digest(digest, "checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        return self.checkpoints_dir / digest

    def edge_path(self, parent_checkpoint_digest: str, round_id: int) -> Path:
        try:
            validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
        except ValueError as exc:
            raise CheckpointIntegrityError(str(exc)) from exc
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 1:
            raise CheckpointIntegrityError(f"Invalid round_id for lineage edge: {round_id!r}")
        return self.edges_dir / f"{parent_checkpoint_digest}_r{round_id}.json"

    def exists(self, digest: str) -> bool:
        return (self.checkpoint_path(digest) / "manifest.json").is_file()

    def stage_checkpoint(
        self,
        *,
        weights: dict[str, torch.Tensor],
        outer_state: dict[str, torch.Tensor] | None,
        model_config: ModelConfig,
        round_id: int,
        parent_checkpoint_digest: str,
        lineage_hash: str,
        val_loss: float,
    ) -> tuple[CheckpointManifest, Path]:
        """Serialize and fsync a candidate checkpoint into a hidden staging directory."""
        if not weights:
            raise ValidationError("weights state dict cannot be empty")
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
            raise ValidationError(f"round_id must be a non-negative integer, got {round_id!r}")
        if isinstance(val_loss, bool) or not isinstance(val_loss, (int, float)) or not math.isfinite(float(val_loss)):
            raise ValidationError(f"val_loss must be finite, got {val_loss!r}")
        try:
            validate_hex_digest(parent_checkpoint_digest, "parent_checkpoint_digest")
            validate_hex_digest(lineage_hash, "lineage_hash")
        except ValueError as exc:
            raise ValidationError(str(exc)) from exc

        weights_bytes, weights_fmt = serialize_tensors(weights)
        outer_bytes, outer_fmt = serialize_tensors(outer_state or {})
        child_digest = compute_checkpoint_digest(
            weights_bytes,
            outer_bytes,
            model_config,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            lineage_hash=lineage_hash,
        )
        if round_id >= 1 and child_digest == parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Invalid self-referential checkpoint digest {child_digest} for round {round_id}"
            )

        manifest = CheckpointManifest(
            format_version=1,
            weights_format=weights_fmt,
            outer_state_format=outer_fmt,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            child_checkpoint_digest=child_digest,
            lineage_hash=lineage_hash,
            weights_digest=blake3_hex(weights_bytes),
            outer_state_digest=blake3_hex(outer_bytes),
            model_config=model_config.to_dict(),
            val_loss=float(val_loss),
        )

        tmp_dir = self.checkpoints_dir / f".tmp-{child_digest[:16]}-{os.getpid()}-{secrets.token_hex(6)}"
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            w_filename = "weights.safetensors" if weights_fmt == "safetensors" else "weights.bin"
            _write_and_fsync(tmp_dir / w_filename, weights_bytes)
            if outer_fmt != "empty":
                o_filename = (
                    "outer_state.safetensors" if outer_fmt == "safetensors" else "outer_state.bin"
                )
                _write_and_fsync(tmp_dir / o_filename, outer_bytes)
            _write_and_fsync(tmp_dir / "manifest.json", canonical_json_bytes(manifest.to_dict()))
            _fsync_dir(tmp_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        return manifest, tmp_dir

    def publish_staged_checkpoint(
        self,
        manifest: CheckpointManifest,
        tmp_dir: Path,
    ) -> bool:
        """Atomically move a staged checkpoint into place, rejecting any conflicting existing manifest.

        Returns True if a new checkpoint directory was created, False if an identical
        checkpoint already existed.
        """
        target_dir = self.checkpoint_path(manifest.child_checkpoint_digest)
        try:
            if target_dir.exists():
                existing = self.load_checkpoint(manifest.child_checkpoint_digest)
                if existing.manifest != manifest:
                    raise CheckpointIntegrityError(
                        f"Conflicting checkpoint metadata for existing digest "
                        f"{manifest.child_checkpoint_digest}: "
                        f"existing(round_id={existing.manifest.round_id}, "
                        f"parent={existing.manifest.parent_checkpoint_digest}, "
                        f"lineage={existing.manifest.lineage_hash}) != "
                        f"new(round_id={manifest.round_id}, "
                        f"parent={manifest.parent_checkpoint_digest}, "
                        f"lineage={manifest.lineage_hash})"
                    )
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return False
            os.rename(tmp_dir, target_dir)
            _fsync_dir(self.checkpoints_dir)
            return True
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    def save_checkpoint(
        self,
        *,
        weights: dict[str, torch.Tensor],
        outer_state: dict[str, torch.Tensor] | None,
        model_config: ModelConfig,
        round_id: int,
        parent_checkpoint_digest: str,
        lineage_hash: str,
        val_loss: float,
    ) -> CheckpointManifest:
        """Atomically persist an immutable BLAKE3-addressed checkpoint."""
        manifest, tmp_dir = self.stage_checkpoint(
            weights=weights,
            outer_state=outer_state,
            model_config=model_config,
            round_id=round_id,
            parent_checkpoint_digest=parent_checkpoint_digest,
            lineage_hash=lineage_hash,
            val_loss=val_loss,
        )
        self.publish_staged_checkpoint(manifest, tmp_dir)
        return manifest

    def save_lineage_edge(self, edge: LineageEdge) -> bool:
        """Persist an immutable lineage edge, rejecting any conflicting existing edge.

        Returns True if a new edge file was created, False if an identical edge existed.
        """
        target = self.edge_path(edge.parent_checkpoint_digest, edge.round_id)
        if target.exists():
            existing = self.load_lineage_edge(edge.parent_checkpoint_digest, edge.round_id)
            if existing != edge:
                raise CheckpointIntegrityError(
                    f"Conflicting lineage edge for ({edge.parent_checkpoint_digest[:12]}..., "
                    f"round_id={edge.round_id}): existing child={existing.child_checkpoint_digest}, "
                    f"new child={edge.child_checkpoint_digest}"
                )
            return False
        tmp_path = self.edges_dir / f".tmp-edge-{os.getpid()}-{secrets.token_hex(6)}.json"
        try:
            _write_and_fsync(tmp_path, canonical_json_bytes(edge.to_dict()))
            try:
                os.link(tmp_path, target)
            except FileExistsError:
                existing = self.load_lineage_edge(edge.parent_checkpoint_digest, edge.round_id)
                if existing != edge:
                    raise CheckpointIntegrityError(
                        f"Conflicting lineage edge for ({edge.parent_checkpoint_digest[:12]}..., "
                        f"round_id={edge.round_id})"
                    )
                return False
            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
            _fsync_dir(self.edges_dir)
            return True
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def load_lineage_edge(self, parent_checkpoint_digest: str, round_id: int) -> LineageEdge:
        path = self.edge_path(parent_checkpoint_digest, round_id)
        if not path.is_file():
            raise CheckpointIntegrityError(
                f"Lineage edge ({parent_checkpoint_digest}, round_id={round_id}) not found"
            )
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointIntegrityError(f"Corrupted lineage edge {path.name}: {exc}") from exc
        edge = LineageEdge.from_dict(data)
        if edge.parent_checkpoint_digest != parent_checkpoint_digest or edge.round_id != round_id:
            raise CheckpointIntegrityError(
                f"Lineage edge file {path.name} contents do not match its key"
            )
        return edge

    def verify_persisted_edge(
        self,
        parent_checkpoint_digest: str,
        round_id: int,
        child_checkpoint_digest: str,
        round_spec: RoundSpec,
    ) -> LineageEdge:
        """Reload and strictly verify persisted parent, child, and lineage edge from disk."""
        if round_spec.parent_checkpoint_digest != parent_checkpoint_digest:
            raise CheckpointIntegrityError("RoundSpec parent_checkpoint_digest mismatch")
        if round_spec.round_id != round_id:
            raise CheckpointIntegrityError("RoundSpec round_id mismatch")
        if child_checkpoint_digest == parent_checkpoint_digest:
            raise CheckpointIntegrityError("Child checkpoint digest cannot equal parent checkpoint digest")

        parent = self.load_checkpoint(parent_checkpoint_digest)
        child = self.load_checkpoint(child_checkpoint_digest)
        edge = self.load_lineage_edge(parent_checkpoint_digest, round_id)

        if round_id <= parent.manifest.round_id:
            raise CheckpointIntegrityError(
                f"Non-increasing round_id {round_id} <= parent round_id {parent.manifest.round_id}"
            )
        expected_lineage = round_spec.lineage_hash()
        expected_spec_digest = round_spec.spec_digest()
        if edge.child_checkpoint_digest != child_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Persisted edge child {edge.child_checkpoint_digest} != {child_checkpoint_digest}"
            )
        if edge.lineage_hash != expected_lineage:
            raise CheckpointIntegrityError(
                f"Persisted edge lineage_hash {edge.lineage_hash} != {expected_lineage}"
            )
        if edge.spec_digest != expected_spec_digest:
            raise CheckpointIntegrityError(
                f"Persisted edge spec_digest {edge.spec_digest} != {expected_spec_digest}"
            )
        if child.manifest.parent_checkpoint_digest != parent_checkpoint_digest:
            raise CheckpointIntegrityError(
                f"Persisted child parent {child.manifest.parent_checkpoint_digest} != {parent_checkpoint_digest}"
            )
        if child.manifest.round_id != round_id:
            raise CheckpointIntegrityError(
                f"Persisted child round_id {child.manifest.round_id} != {round_id}"
            )
        if child.manifest.lineage_hash != expected_lineage:
            raise CheckpointIntegrityError(
                f"Persisted child lineage_hash {child.manifest.lineage_hash} != {expected_lineage}"
            )
        if child.manifest.model_config != parent.manifest.model_config:
            raise CheckpointIntegrityError("Persisted child model_config differs from parent")
        return edge

    def save_genesis(
        self,
        *,
        weights: dict[str, torch.Tensor],
        model_config: ModelConfig,
        val_loss: float,
    ) -> CheckpointManifest:
        """Persist round-0 genesis checkpoint."""
        return self.save_checkpoint(
            weights=weights,
            outer_state={},
            model_config=model_config,
            round_id=0,
            parent_checkpoint_digest=GENESIS_DIGEST,
            lineage_hash=GENESIS_DIGEST,
            val_loss=val_loss,
        )

    def load_checkpoint(self, digest: str) -> CheckpointRecord:
        """Load and strictly verify BLAKE3 integrity of a stored checkpoint."""
        ckpt_dir = self.checkpoint_path(digest)
        manifest_path = ckpt_dir / "manifest.json"
        if not manifest_path.is_file():
            raise CheckpointIntegrityError(f"Checkpoint {digest} not found in store")

        try:
            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointIntegrityError(f"Corrupted manifest.json for {digest}: {exc}") from exc

        manifest = CheckpointManifest.from_dict(manifest_data)
        if manifest.child_checkpoint_digest != digest:
            raise CheckpointIntegrityError(
                f"Manifest child_checkpoint_digest {manifest.child_checkpoint_digest} != {digest}"
            )

        w_filename = "weights.safetensors" if manifest.weights_format == "safetensors" else "weights.bin"
        w_path = ckpt_dir / w_filename
        if not w_path.is_file():
            raise CheckpointIntegrityError(f"Missing {w_filename} in checkpoint {digest}")
        weights_bytes = w_path.read_bytes()
        if blake3_hex(weights_bytes) != manifest.weights_digest:
            raise CheckpointIntegrityError(
                f"BLAKE3 mismatch for {w_filename} in checkpoint {digest}"
            )

        if manifest.outer_state_format == "empty":
            outer_bytes = b""
        else:
            o_filename = (
                "outer_state.safetensors"
                if manifest.outer_state_format == "safetensors"
                else "outer_state.bin"
            )
            o_path = ckpt_dir / o_filename
            if not o_path.is_file():
                raise CheckpointIntegrityError(f"Missing {o_filename} in checkpoint {digest}")
            outer_bytes = o_path.read_bytes()
        if blake3_hex(outer_bytes) != manifest.outer_state_digest:
            raise CheckpointIntegrityError(
                f"BLAKE3 mismatch for outer_state in checkpoint {digest}"
            )

        cfg = ModelConfig.from_dict(manifest.model_config)
        recomputed = compute_checkpoint_digest(
            weights_bytes,
            outer_bytes,
            cfg,
            round_id=manifest.round_id,
            parent_checkpoint_digest=manifest.parent_checkpoint_digest,
            lineage_hash=manifest.lineage_hash,
        )
        if recomputed != digest:
            raise CheckpointIntegrityError(
                f"Recomputed checkpoint digest {recomputed} != expected {digest}"
            )

        weights = deserialize_tensors(weights_bytes, manifest.weights_format)
        outer_state = deserialize_tensors(outer_bytes, manifest.outer_state_format)
        return CheckpointRecord(manifest=manifest, weights=weights, outer_state=outer_state)

    def verify_lineage_chain(
        self,
        checkpoint_digests: list[str] | tuple[str, ...],
        round_specs: list[RoundSpec] | tuple[RoundSpec, ...],
    ) -> bool:
        """Verify an entire genesis -> ... -> tip BLAKE3 checkpoint lineage chain."""
        if len(checkpoint_digests) != len(round_specs) + 1:
            raise CheckpointIntegrityError(
                f"Expected {len(round_specs) + 1} checkpoints for {len(round_specs)} rounds, "
                f"got {len(checkpoint_digests)}"
            )
        genesis = self.load_checkpoint(checkpoint_digests[0])
        if genesis.manifest.round_id != 0 or genesis.manifest.parent_checkpoint_digest != GENESIS_DIGEST:
            raise CheckpointIntegrityError("Genesis checkpoint must have round_id=0 and zero parent")

        prev_round_id = genesis.manifest.round_id
        for idx, spec in enumerate(round_specs, start=1):
            parent_digest = checkpoint_digests[idx - 1]
            child_digest = checkpoint_digests[idx]
            if child_digest == parent_digest:
                raise CheckpointIntegrityError(
                    f"Round {spec.round_id} child digest equals parent digest {parent_digest}"
                )
            if spec.parent_checkpoint_digest != parent_digest:
                raise CheckpointIntegrityError(
                    f"Round {spec.round_id} spec parent {spec.parent_checkpoint_digest} "
                    f"!= chain parent {parent_digest}"
                )
            if spec.round_id <= prev_round_id:
                raise CheckpointIntegrityError(
                    f"Non-increasing round_id {spec.round_id} <= {prev_round_id}"
                )
            child = self.load_checkpoint(child_digest)
            if child.manifest.parent_checkpoint_digest != parent_digest:
                raise CheckpointIntegrityError(
                    f"Checkpoint {child_digest} parent mismatch: "
                    f"{child.manifest.parent_checkpoint_digest} != {parent_digest}"
                )
            if child.manifest.round_id != spec.round_id:
                raise CheckpointIntegrityError(
                    f"Checkpoint {child_digest} round_id {child.manifest.round_id} != {spec.round_id}"
                )
            expected_lineage = spec.lineage_hash()
            if child.manifest.lineage_hash != expected_lineage:
                raise CheckpointIntegrityError(
                    f"Checkpoint {child_digest} lineage_hash mismatch: "
                    f"{child.manifest.lineage_hash} != {expected_lineage}"
                )
            if self.edge_path(parent_digest, spec.round_id).is_file():
                self.verify_persisted_edge(parent_digest, spec.round_id, child_digest, spec)
            prev_round_id = child.manifest.round_id
        return True

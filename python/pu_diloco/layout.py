"""Manifest-driven storage and state reservations for a DiLoCo pipeline stage.

Shapes omit the batch axis. Boundary and KV tensors also omit the token
axis. A recurrent tensor has one fixed-size state per sequence. Weight rows
can be partially resident, e.g. a paged embedding table. MX payloads use
padded blocks of 32 values and one E8M0 scale per block, per row.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod


@dataclass(frozen=True)
class StageTensor:
    name: str
    role: str
    shape: tuple[int, ...]
    dtype: str
    resident_rows: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Stage tensor requires a name")
        if self.role not in ("weight", "boundary", "kv", "recurrent"):
            raise ValueError("Unknown stage tensor role")
        if self.dtype not in ("FP32", "BF16", "FP16", "MXFP4", "MXFP8"):
            raise ValueError("Unknown stage tensor dtype")
        if not isinstance(self.shape, (tuple, list)) or not 1 <= len(self.shape) <= 8:
            raise ValueError("Invalid stage tensor rank")
        if any(type(d) is not int or not 1 <= d < 2**32 for d in self.shape):
            raise ValueError("Invalid stage tensor dimension")
        object.__setattr__(self, "shape", tuple(self.shape))
        if self.resident_rows is not None and (
            self.role != "weight" or type(self.resident_rows) is not int
            or not 0 <= self.resident_rows <= self.rows
        ):
            raise ValueError("Invalid weight residency")

    @property
    def rows(self) -> int:
        return prod(self.shape[:-1])

    @property
    def row_bytes(self) -> int:
        width = self.shape[-1]
        if self.dtype in ("MXFP4", "MXFP8"):
            return ((width + 31) // 32) * (17 if self.dtype == "MXFP4" else 33)
        return width * (4 if self.dtype == "FP32" else 2)


@dataclass(frozen=True)
class StageReservation:
    storage_bytes: int
    resident_weight_bytes: int
    state_bytes: int

    @property
    def active_vram_bytes(self) -> int:
        return self.resident_weight_bytes + self.state_bytes


@dataclass(frozen=True)
class StageLayout:
    tensors: tuple[StageTensor, ...]
    num_experts: int = 0
    top_k: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.tensors, (tuple, list)) or not self.tensors:
            raise ValueError("Empty stage layout")
        if not all(isinstance(t, StageTensor) for t in self.tensors):
            raise ValueError("Stage layout requires typed tensors")
        object.__setattr__(self, "tensors", tuple(self.tensors))
        if len({t.name for t in self.tensors}) != len(self.tensors):
            raise ValueError("Duplicate stage tensor name")
        if type(self.num_experts) is not int or type(self.top_k) is not int:
            raise ValueError("Invalid router geometry")
        if (self.num_experts, self.top_k) != (0, 0) and not (
            1 <= self.top_k <= min(32, self.num_experts) and self.num_experts <= 2**31
        ):
            raise ValueError("Expected dense stage or 1 <= top_k <= min(num_experts, 32)")

    @classmethod
    def from_dict(cls, data: dict) -> StageLayout:
        if not isinstance(data, dict) or not isinstance(data.get("tensors"), list):
            raise ValueError("Invalid stage layout")
        fields = dict(data)
        fields["tensors"] = tuple(StageTensor(**t) for t in fields["tensors"])
        return cls(**fields)

    def reserve(self, batch_size: int, seq_len: int) -> StageReservation:
        if any(type(n) is not int or n < 1 for n in (batch_size, seq_len)):
            raise ValueError("Invalid stage batch geometry")
        storage = resident = 0
        # Per selected expert: int32 ID and FP32 router weight.
        state = batch_size * seq_len * self.top_k * 8
        for tensor in self.tensors:
            size = tensor.rows * tensor.row_bytes
            if tensor.role == "weight":
                storage += size
                rows = tensor.rows if tensor.resident_rows is None else tensor.resident_rows
                resident += rows * tensor.row_bytes
            else:
                state += batch_size * (1 if tensor.role == "recurrent" else seq_len) * size
        return StageReservation(storage, resident, state)

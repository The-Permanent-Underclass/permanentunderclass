"""Aggregate capacity input. No routes, peer records or per-peer speed rankings."""

import math
import re
from collections import Counter
from dataclasses import dataclass

from ._inputs import integer, mapping, read_json

_FIELDS = {
    "class_name", "count", "memory_bytes", "unified_memory", "usable_memory_bytes",
    "runtime_overhead_bytes", "workspace_bytes", "safety_reserve_bytes", "pending_bytes",
    "uplink_mbps", "mem_bw_gbps", "compute_tflops",
}


@dataclass(frozen=True)
class Slot:
    class_name: str
    usable_bytes: int
    workspace_bytes: int
    pending_bytes: int
    uplink_mbps: float
    mem_bw_gbps: float
    compute_tflops: float

    @property
    def available(self):
        return self.usable_bytes - self.pending_bytes


def _rate(bucket, field, default):
    value = bucket.get(field, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"expected positive finite {field}")
    return value


def load_fleet(path):
    """Return a histogram of interchangeable slots, including pending reservations."""
    data = read_json(path)
    if isinstance(data, dict) and data.keys() in ({"classes"}, {"hardware_classes"}):
        data = next(iter(data.values()))
    if not isinstance(data, list) or not data:
        raise ValueError("expected an aggregate classes array")
    fleet = Counter()
    for bucket in data:
        # Closed schema at every level. Never echo a rejected key or value.
        if mapping(bucket, "class").keys() - _FIELDS:
            raise ValueError("forbidden field in hardware class")
        name = bucket.get("class_name")
        if not isinstance(name, str) or not re.fullmatch(r"[\w][\w +()-]{0,95}", name, re.ASCII):
            raise ValueError("invalid hardware class label")
        count = integer(bucket.get("count"), "count", 1)
        memory = integer(bucket.get("memory_bytes"), "memory_bytes", 1)
        unified = bucket.get("unified_memory", False)
        if not isinstance(unified, bool):
            raise ValueError("unified_memory must be boolean")
        runtime = integer(bucket.get("runtime_overhead_bytes", 1_500_000_000), "runtime_overhead_bytes")
        workspace = integer(bucket.get("workspace_bytes", 1_000_000_000), "workspace_bytes")
        # Unified memory already withholds 25% for the OS and fragmentation.
        reserve = integer(bucket.get("safety_reserve_bytes", 0 if unified else 128 << 20),
                          "safety_reserve_bytes")
        usable = (memory * 3 // 4 if unified else memory) - runtime - workspace - reserve
        if "usable_memory_bytes" in bucket:
            usable = integer(bucket["usable_memory_bytes"], "usable_memory_bytes")
            if usable > memory:
                raise ValueError("usable memory exceeds physical memory")
        pending = bucket.get("pending_bytes", 0)
        if isinstance(pending, list):
            if len(pending) != count:
                raise ValueError("pending_bytes length must equal count")
            reservations = Counter(integer(p, "pending_bytes") for p in pending)
        else:
            reservations = {integer(pending, "pending_bytes"): count}
        rates = (_rate(bucket, "uplink_mbps", 4.0), _rate(bucket, "mem_bw_gbps", 500.0),
                 _rate(bucket, "compute_tflops", 50.0))
        for pending_bytes, copies in reservations.items():
            fleet[Slot(name, usable, workspace, pending_bytes, *rates)] += copies
    return fleet

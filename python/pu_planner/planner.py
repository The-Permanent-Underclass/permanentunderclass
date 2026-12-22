"""Byte-constrained pipeline planning over aggregate hardware classes."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from itertools import accumulate

from .fleet import Slot
from .model import RATES, Model


class Infeasible(Exception):
    """No legal cut plan fits the available fleet."""


# One decode step: BF16 hidden states, one isolated Tor stream per hop.
_RTT = 0.200
_STREAM_WINDOW = 500 * 498  # DATA cells * usable relay payload bytes
_CIRCUIT_MBPS = 4.0
_GUARD_MBPS = 10.0


def _hop(payload, uplink):
    bandwidth = min(uplink, _CIRCUIT_MBPS, _GUARD_MBPS, _STREAM_WINDOW / _RTT / 1e6)
    return _RTT / 2 + payload / (bandwidth * 1e6)


@dataclass(slots=True)
class _Path:
    cost: float
    end: int
    slot: Slot | None = None
    previous: "_Path | None" = None


class _Problem:
    def __init__(self, model, batch, kv, remote, forbidden):
        self.length = len(model.layer_weight_bytes)
        if any(type(c) is not int or not 0 < c < self.length for c in forbidden):
            raise ValueError("forbidden cuts must be internal layer boundaries")
        self.cuts = [c for c in range(self.length + 1) if c not in forbidden]
        weights = list(model.layer_weight_bytes)
        shared = model.shared_boundary_bytes
        weights[-1] += shared["norm"]
        if remote:
            weights[0] += shared["embed"]
            weights[-1] += shared["lm_head"]
        self.weights = list(accumulate(weights, initial=0))
        self.kv = kv
        self.payload = batch * model.hidden_size * 2
        self.flops_per_byte = 2 * batch * 64 / RATES[model.weight_dtype]

    def required(self, start, end):
        return self.weights[end] - self.weights[start] + (end - start) * self.kv

    def seconds(self, slot, weights, traffic):
        read = traffic / (slot.mem_bw_gbps * 1e9)
        flops = weights * self.flops_per_byte
        compute = flops / (slot.compute_tflops * 1e12)
        return max(read, compute) + _hop(self.payload, slot.uplink_mbps)

    def ends(self, capacity, start_index):
        start = self.cuts[start_index]
        for i in range(start_index + 1, len(self.cuts)):
            end = self.cuts[i]
            if self.required(start, end) > capacity:
                break
            yield end


def _ordered(problem, slots, targets=None):
    """Prefix DP with optional skips. A snapshot prevents reusing a slot."""
    paths = {0: _Path(0, 0)}
    for i, slot in enumerate(slots):
        target = targets[i] if targets is not None else None
        next_paths = paths.copy()
        for j, start in enumerate(problem.cuts[:-1]):
            if start not in paths:
                continue
            prev = paths[start]
            for end in problem.ends(slot.available, j):
                # Minimize L1 deviation, subtracting the constant cost of skipping
                # every slot. A skip is then free, even for a nonzero quota.
                if target is None:
                    weights = problem.weights[end] - problem.weights[start]
                    delta = problem.seconds(slot, weights, problem.required(start, end))
                else:
                    delta = abs(end - start - target) - target
                cost = prev.cost + delta
                if end not in next_paths or cost < next_paths[end].cost:
                    next_paths[end] = _Path(cost, end, slot, prev)
        paths = next_paths
    return paths.get(problem.length)


def _largest_remainder(problem, fleet):
    # Compute quotas on the entire histogram before dropping redundant zeroes.
    total = sum(s.available * n for s, n in fleet.items())
    buckets = sorted(fleet, key=lambda s: -s.available)
    quotas = {s: divmod(problem.length * s.available, total) for s in buckets}
    left = problem.length - sum(quotas[s][0] * fleet[s] for s in buckets)
    bonuses = {}
    for s in sorted(buckets, key=lambda s: -quotas[s][1]):
        bonuses[s] = min(fleet[s], left)
        left -= bonuses[s]
    slots, targets = [], []
    for s in buckets:
        for i in range(min(problem.length, fleet[s])):
            slots.append(s)
            targets.append(quotas[s][0] + (i < bonuses[s]))
    return _ordered(problem, slots, targets)


def _equivalent_slots(problem, fleet):
    """Merge equal-cost slots admitting exactly the same set of spans.

    A thousand distinct pending byte counts can describe just a few useful
    capacities. Retain the original records for exact reservation reporting.
    """
    largest = max(s.available for s in fleet)
    demands = sorted({problem.required(start, end)
                      for i, start in enumerate(problem.cuts)
                      for end in problem.ends(largest, i)})
    groups = {}
    for slot, count in fleet.items():
        rank = bisect_right(demands, slot.available)
        if rank:
            key = (rank, slot.mem_bw_gbps, slot.compute_tflops, _hop(problem.payload, slot.uplink_mbps))
            groups.setdefault(key, Counter())[slot] = count
    return {next(iter(group)): group for group in groups.values()}


# Fixed inventory budget, independent of fleet size. At most 12 counters
# can fit; the 13th cheapest edge is therefore always unconstrained.
_STATE_LIMIT = 4096


def _shortlists(problem, fleet):
    """Rank each distinct (weights, KV) workload only once."""
    largest = max((slot.available for slot in fleet), default=0)
    rankings = {}
    edges = []
    for i, start in enumerate(problem.cuts):
        for end in problem.ends(largest, i):
            demand = problem.required(start, end)
            weights = problem.weights[end] - problem.weights[start]
            key = weights, demand
            if key not in rankings:
                costs = ((problem.seconds(s, weights, demand), s) for s in fleet if s.available >= demand)
                rankings[key] = nsmallest(_STATE_LIMIT.bit_length(), costs, key=lambda pair: pair[0])
            edges.append((start, end, rankings[key]))
    return edges


def _shortest(problem, fleet, edges, strides):
    """Relax legal cuts in topological order. Each inventory digit counts one bucket."""
    paths = {c: {} for c in problem.cuts}
    paths[0][0] = _Path(0, 0)
    for start, end, choices in edges:
        for seconds, slot in choices:
            step = strides.get(slot, 0)
            count = fleet[slot]
            for used, prev in paths[start].items():
                if step and used // step % (count + 1) == count:
                    continue
                key = used + step
                cost = prev.cost + seconds
                old = paths[end].get(key)
                if old is None or cost < old.cost:
                    paths[end][key] = _Path(cost, end, slot, prev)
            # A slower edge cannot improve on a free inventory transition.
            if not step:
                break
    return min(paths[problem.length].values(), key=lambda p: p.cost, default=None)


def _ring_dp(problem, fleet):
    """Add inventory constraints only when the minimum-time path exceeds stock.

    A relaxed optimum that fits is also optimal with all counts enforced.
    For many binding inventories shortlist both capacity orders with skips
    rather than growing the state space or enumerating cycles.
    """
    edges = _shortlists(problem, fleet)
    strides = {}
    states = 1
    while states <= _STATE_LIMIT:
        path = _shortest(problem, fleet, edges, strides)
        demand = Counter()
        current = path
        while current and current.slot:
            demand[current.slot] += 1
            current = current.previous
        overdrawn = [s for s in demand if demand[s] > fleet[s]]
        if not overdrawn:
            return path
        for slot in overdrawn:
            strides[slot] = states
            states *= fleet[slot] + 1
            if states > _STATE_LIMIT:
                break
    slots = [s for s in sorted(fleet, key=lambda s: -s.available)
             for _ in range(min(fleet[s], len(problem.cuts) - 1))]
    candidates = (_ordered(problem, slots), _ordered(problem, reversed(slots)))
    return min((p for p in candidates if p), key=lambda p: p.cost, default=None)


def plan(model: Model, fleet, *, ctx_len=4096, batch_size=1, strategy="dp",
         forbidden_cuts=(), remote_boundary=False):
    """Return a JSON-ready stage plan or raise Infeasible. Never assign peers."""
    result = model.summary(ctx_len, batch_size)
    kv = result["model_summary"]["kv_bytes_per_layer"]
    problem = _Problem(model, batch_size, kv, remote_boundary, set(forbidden_cuts))
    fleet = {s: n for s, n in fleet.items() if s.available > 0}
    if strategy not in ("dp", "largest-remainder"):
        raise ValueError("unknown strategy")
    if sum(s.available * n for s, n in fleet.items()) < problem.required(0, problem.length):
        raise Infeasible("insufficient aggregate capacity")
    path = None
    if strategy == "largest-remainder":
        path = _largest_remainder(problem, fleet)
    if path is None:
        # A fixed proportional order can strand a large indivisible block.
        groups = _equivalent_slots(problem, fleet)
        path = _ring_dp(problem, {s: sum(g.values()) for s, g in groups.items()})
        records = {s: g.elements() for s, g in groups.items()}
        current = path
        while current and current.slot:
            current.slot = next(records[current.slot])
            current = current.previous
    if path is None:
        raise Infeasible("no legal split fits available memory")

    stages = []
    # The client ingress is constant across paths. Each stage pays one egress.
    seconds = _hop(problem.payload, _CIRCUIT_MBPS)
    while path.previous:
        start, end, slot = path.previous.end, path.end, path.slot
        weights = problem.weights[end] - problem.weights[start]
        cache = (end - start) * kv
        required = weights + cache
        seconds += problem.seconds(slot, weights, required)
        stages.append({
            "class_name": slot.class_name, "layer_start": start, "layer_end": end,
            "weight_bytes": weights, "kv_bytes": cache, "workspace_bytes": slot.workspace_bytes,
            "pending_bytes": slot.pending_bytes, "total_required_bytes": required,
            "available_bytes": slot.available, "headroom_bytes": slot.available - required,
        })
        path = path.previous
    stages.reverse()
    for i, stage in enumerate(stages):
        stage["stage_index"] = i
    result.update(strategy=strategy, client_local_boundary=not remote_boundary,
                  stages=stages, stage_count=len(stages), t_ring_ms=seconds * 1000)
    return result

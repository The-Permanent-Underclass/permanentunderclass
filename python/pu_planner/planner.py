"""Byte-constrained pipeline planning over aggregate hardware classes."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, replace
from heapq import nlargest, nsmallest
from itertools import accumulate, islice, pairwise
from math import isfinite

from ._cpu import cpu_plan
from ._inputs import Infeasible, InputError, SearchExhausted
from .fleet import Slot
from .model import RATES, Model


# One decode step: BF16 hidden states, one isolated Tor stream per hop.
_RTT = 0.200
_STREAM_WINDOW = 500 * 498  # DATA cells * usable relay payload bytes
_CIRCUIT_MBPS = 4.0
_GUARD_MBPS = 10.0


def _finite_time(value):
    if not isfinite(value):
        raise InputError("timing exceeds finite range")
    return value


def _link_bytes_per_second(uplink):
    return min(uplink * 1e6, _CIRCUIT_MBPS * 1e6, _GUARD_MBPS * 1e6, _STREAM_WINDOW / _RTT)


def _hop(payload, link):
    return _finite_time(_RTT / 2 + payload / link)


@dataclass(slots=True)
class _Path:
    cost: float
    end: int
    slot: Slot | None = None
    previous: "_Path | None" = None


class _Problem:
    def __init__(self, model, summary, remote, forbidden):
        self.length = len(model.layer_weight_bytes)
        self.cuts = [c for c in range(self.length + 1) if c not in forbidden]
        weights = list(summary["layer_active_weight_bytes"])
        self.offloaded = list(accumulate((s - w for s, w in zip(model.layer_weight_bytes, weights)), initial=0))
        shared = model.shared_boundary_bytes
        weights[-1] += shared["norm"]
        self.alias = model.head_alias_bytes if remote else 0
        if remote:
            weights[0] += shared["embed"]
            weights[-1] += shared["lm_head"] + self.alias
        self.weights = list(accumulate(weights, initial=0))
        self.kv = list(accumulate(summary["layer_kv_bytes"], initial=0))
        self.recurrent = list(accumulate(summary["layer_recurrent_bytes"], initial=0))
        self.memory = [w + k + r for w, k, r in zip(self.weights, self.kv, self.recurrent)]
        self.blocks = [self.required(a, b) for a, b in pairwise(self.cuts)]
        batch = summary["batch_size"]
        self.payloads = [batch * n for n in summary["boundary_bytes_per_token"]]
        self.flops_per_byte = 2 * batch * 64 / RATES[model.weight_dtype]

    def _shared_copy(self, start, end):
        # A slot is consumed once. Only a single full-span stage can share
        # the input embedding with the output head on the same remote host.
        return self.alias if start == 0 and end == self.length else 0

    def weight_bytes(self, start, end):
        return self.weights[end] - self.weights[start] - self._shared_copy(start, end)

    def required(self, start, end):
        return self.memory[end] - self.memory[start] - self._shared_copy(start, end)

    def timer(self, slot):
        """Bind class rates once; the outgoing payload depends on the cut."""
        bandwidth = slot.mem_bw_gbps * 1e9
        throughput = slot.compute_tflops * 1e12
        link = _link_bytes_per_second(slot.uplink_mbps)

        def seconds(weights, traffic, end):
            read = traffic / bandwidth
            compute = weights * self.flops_per_byte / throughput
            return _finite_time(max(read, compute) + _hop(self.payloads[end], link))

        return seconds

    def ends(self, capacity, start_index):
        start = self.cuts[start_index]
        for i in range(start_index + 1, len(self.cuts)):
            end = self.cuts[i]
            if self.required(start, end) > capacity:
                break
            yield end


def _top_slots(fleet, limit, key):
    """Take at most limit copies without expanding the histogram."""
    slots = []
    for slot in nlargest(limit, fleet, key=key):
        slots.extend([slot] * min(fleet[slot], limit - len(slots)))
        if len(slots) == limit:
            break
    return slots


def _check_capacity(blocks, fleet):
    """Check nested sets of eligible slots before either planning strategy.

    At most one slot per indivisible block can be useful. For each demand
    threshold, all blocks at or above it must fit in slots at or above it.
    Compare cumulative bytes, not counts: several blocks may share a slot.
    """
    slots = _top_slots(fleet, len(blocks), key=lambda s: s.available)
    capacities = [s.available for s in slots]
    eligible = required = i = 0
    for demand in sorted(blocks, reverse=True):
        required += demand
        while i < len(capacities) and capacities[i] >= demand:
            eligible += capacities[i]
            i += 1
        if required > eligible:
            raise Infeasible("insufficient capacity for indivisible blocks")


def _ordered(problem, slots, targets=None):
    """Prefix DP with optional skips. A snapshot prevents reusing a slot."""
    paths = {0: _Path(0, 0)}
    for i, slot in enumerate(slots):
        target = targets[i] if targets is not None else None
        seconds = problem.timer(slot)
        next_paths = paths.copy()
        for j, start in enumerate(problem.cuts[:-1]):
            if start not in paths:
                continue
            prev = paths[start]
            for end in problem.ends(slot.available, j):
                # Minimize L1 deviation, subtracting the constant cost of skipping
                # every slot. A skip is then free, even for a nonzero quota.
                if target is None:
                    weights = problem.weight_bytes(start, end)
                    delta = seconds(weights, problem.required(start, end), end)
                else:
                    delta = abs(end - start - target) - target
                cost = _finite_time(prev.cost + delta)
                if end not in next_paths or cost < next_paths[end].cost:
                    next_paths[end] = _Path(cost, end, slot, prev)
        paths = next_paths
    return paths.get(problem.length)


def _largest_remainder(problem, fleet):
    # Keep the full denominator. Beyond the largest L slots every floor is
    # zero, and among zero floors the remainders follow capacity order.
    # Hence no omitted slot wins a layer. Ties retain histogram order.
    total = sum(s.available * n for s, n in fleet.items())
    slots = _top_slots(fleet, problem.length, key=lambda s: s.available)
    quotas = [divmod(problem.length * s.available, total) for s in slots]
    targets = [whole for whole, _ in quotas]
    left = problem.length - sum(targets)
    for i in nlargest(left, range(len(slots)), key=lambda i: quotas[i][1]):
        targets[i] += 1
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
            key = (rank, slot.mem_bw_gbps, slot.compute_tflops, _link_bytes_per_second(slot.uplink_mbps))
            groups.setdefault(key, Counter())[slot] = count
    # Round planning capacity down to the largest span it can actually host.
    # This also coalesces residual inventories across performance classes in
    # the capacity DP. Restore the original records before reporting bytes.
    representatives = {}
    for (rank, *_), group in groups.items():
        slot = next(iter(group))
        budget = demands[rank - 1] + slot.pending_bytes
        representatives[replace(slot, usable_bytes=budget)] = group
    return representatives


# Fixed inventory budget, independent of fleet size. At most 12 counters
# can fit; the 13th cheapest edge is therefore always unconstrained.
_STATE_LIMIT = 4096
# Long manifests can make even a few counters expensive. Bound the work
# per inventory refinement as well as the number of states at each cut.
_TRANSITION_LIMIT = 300_000


def _shortlists(problem, fleet):
    """Rank each distinct (weights, KV) workload only once."""
    limit = _STATE_LIMIT.bit_length()
    timers = [(s.available, s, problem.timer(s)) for s in fleet]
    # Traffic always includes the weights. If every class is read-bound
    # even without KV and pays the same hop, bandwidth orders *all* spans.
    by_bandwidth = (len({_link_bytes_per_second(s.uplink_mbps) for s in fleet}) == 1
                    and all(problem.flops_per_byte * (s.mem_bw_gbps * 1e9) <= s.compute_tflops * 1e12
                            for s in fleet))
    if by_bandwidth:
        timers.sort(key=lambda row: row[1].mem_bw_gbps, reverse=True)
    largest = max((s.available for s in fleet), default=0)
    rankings = {}
    edges = []
    for i, start in enumerate(problem.cuts):
        for end in problem.ends(largest, i):
            demand = problem.required(start, end)
            weights = problem.weight_bytes(start, end)
            key = weights, demand, problem.payloads[end]
            if key not in rankings:
                costs = ((seconds(weights, demand, end), s) for size, s, seconds in timers if size >= demand)
                if by_bandwidth:
                    rankings[key] = list(islice(costs, limit))
                else:
                    rankings[key] = nsmallest(limit, costs, key=lambda pair: pair[0])
            edges.append((start, end, rankings[key]))
    return edges


def _shortest(problem, fleet, edges, strides):
    """Relax legal cuts in topological order. Each inventory digit counts one bucket."""
    paths = {c: {} for c in problem.cuts}
    paths[0][0] = _Path(0, 0)
    budget = _TRANSITION_LIMIT
    for start, end, choices in edges:
        for seconds, slot in choices:
            # Count only reachable states. The first, unconstrained pass
            # visits at most one state per edge and supplies the repair path.
            budget -= len(paths[start])
            if strides and budget < 0:
                return None
            step = strides.get(slot, 0)
            count = fleet[slot]
            for used, prev in paths[start].items():
                if step and used // step % (count + 1) == count:
                    continue
                key = used + step
                cost = _finite_time(prev.cost + seconds)
                old = paths[end].get(key)
                if old is None or cost < old.cost:
                    paths[end][key] = _Path(cost, end, slot, prev)
            # A slower edge cannot improve on a free inventory transition.
            if not step:
                break
    return min(paths[problem.length].values(), key=lambda p: p.cost, default=None)


# At each stage expand at most this many residual inventories. Compact the
# next frontier during generation, not after materializing every successor.
_CAPACITY_WIDTH = 128


def _trim(states):
    # Maximize remaining slack (free bytes minus suffix demand), then reach.
    return {key: states[key] for key in nlargest(_CAPACITY_WIDTH, states, key=states.get)}


def _capacity_cuts(problem, slots):
    """Bounded capacity DP independent of speed or slot order.

    For identical residual capacities the furthest prefix dominates: any
    shorter prefix's continuation can be trimmed to start there. A stage
    consumes one slot and advances at least one legal block.
    """
    cuts = problem.cuts
    prefix = list(accumulate(problem.blocks, initial=0))
    suffix_max = list(accumulate(reversed(problem.blocks), max))[::-1]
    capacities = tuple(s.available for s in reversed(slots))
    # Slot rounding can remove slack even after the initial capacity check.
    slack = sum(capacities) - prefix[-1]
    if slack < 0 or not capacities or capacities[-1] < suffix_max[0]:
        return None
    trimmed = False
    frontier = {capacities: (slack, 0, (0,))}
    while frontier:
        following = {}
        for remaining, (slack, start, path) in frontier.items():
            last = start
            for i, capacity in enumerate(remaining):
                # For equal reach consume the smallest fit: the larger slot
                # can replace it anywhere in the suffix.
                end = bisect_right(prefix, prefix[start] + capacity) - 1
                if end == last:
                    continue
                if end == len(cuts) - 1:
                    return [*path, cuts[end]]
                last = end
                waste = capacity - (prefix[end] - prefix[start])
                if waste > slack:
                    continue
                rest = remaining[:i] + remaining[i + 1:]
                if not rest or rest[-1] < suffix_max[end]:
                    continue
                if rest not in following or following[rest][1] < end:
                    following[rest] = (slack - waste, end, (*path, cuts[end]))
                    if len(following) == 2 * _CAPACITY_WIDTH:
                        trimmed = True
                        following = _trim(following)
        if len(following) > _CAPACITY_WIDTH:
            trimmed = True
            following = _trim(following)
        frontier = following
    if trimmed:
        raise SearchExhausted('capacity frontier pruned before finding a plan')
    return None


def _fit_cuts(problem, fleet, cuts):
    """Assign the most demanding spans first, then optimize in that order.

    Fitting slots form nested sets. Choosing the cheapest fit for the largest
    outstanding span cannot strand a smaller span: their slots can be swapped.
    """
    stock = fleet.copy()
    timers = {s: problem.timer(s) for s in stock}
    order = [None] * (len(cuts) - 1)
    demands = [problem.required(a, b) for a, b in zip(cuts, cuts[1:])]
    for i in sorted(range(len(demands)), key=demands.__getitem__, reverse=True):
        weights = problem.weight_bytes(cuts[i], cuts[i + 1])
        slot = min((s for s in stock if s.available >= demands[i]),
                   key=lambda s: timers[s](weights, demands[i], cuts[i + 1]), default=None)
        if slot is None:
            return None
        order[i] = slot
        stock[slot] -= 1
        if not stock[slot]:
            del stock[slot]
    return _ordered(problem, order)


def _repair(problem, fleet, path):
    """Shortlist timed orders, then check capacity without ordering constraints."""
    # At most one slot per block. Replacing a sorted subsequence with the
    # largest capacities preserves feasibility in either monotone order.
    # _fit_cuts still considers every class, including faster small slots.
    total = problem.required(0, problem.length)
    slots = _top_slots(fleet, len(problem.blocks),
                       key=lambda s: (s.available, -problem.timer(s)(problem.weight_bytes(0, problem.length),
                                                                    total, problem.length)))

    # Try to preserve the timed DP's cuts even when it overdraws a class.
    cuts = []
    while path:
        cuts.append(path.end)
        path = path.previous
    candidates = (_fit_cuts(problem, fleet, cuts[::-1]),
                  _ordered(problem, slots), _ordered(problem, reversed(slots)))
    best = min((p for p in candidates if p), key=lambda p: p.cost, default=None)
    if best:
        return best
    # Neither capacity order nor the timed cuts prove infeasibility.
    cuts = _capacity_cuts(problem, slots)
    return _fit_cuts(problem, fleet, cuts) if cuts else None


def _ring_dp(problem, fleet):
    """Add inventory constraints only when the minimum-time path exceeds stock.

    A relaxed optimum that fits is also optimal with all counts enforced.
    Exhausting the inventory budget triggers bounded capacity repair.
    """
    edges = _shortlists(problem, fleet)
    strides = {}
    states = 1
    previous = None
    while True:
        path = _shortest(problem, fleet, edges, strides)
        if path is None:
            return _repair(problem, fleet, previous) if previous else None
        previous = path
        demand = Counter()
        current = path
        while current and current.slot:
            demand[current.slot] += 1
            current = current.previous
        overdrawn = [s for s in demand if demand[s] > fleet[s]]
        if not overdrawn:
            return path
        if not strides:
            # If even the entire timing shortlist lacks the required bytes,
            # no amount of counter refinement can yield a stocked path on it.
            listed = {s for _, _, choices in edges for _, s in choices}
            if sum(s.available * fleet[s] for s in listed) < problem.required(0, problem.length):
                return _repair(problem, fleet, path)
        for slot in overdrawn:
            strides[slot] = states
            states *= fleet[slot] + 1
            if states > _STATE_LIMIT:
                return _repair(problem, fleet, path)


def plan(model: Model, fleet, *, ctx_len=4096, batch_size=1, strategy="dp",
         forbidden_cuts=(), remote_boundary=False, profile='offline', split=None):
    """Estimate aggregate placement or check a fixed local CPU split. Never assign peers."""
    result = model.summary(ctx_len, batch_size)
    forbidden = set(forbidden_cuts)
    if profile not in ('offline', 'local-cpu') or (split is not None and profile != 'local-cpu'):
        raise InputError('invalid planner profile or split')
    if any(type(c) is not int or not 0 < c < len(model.layer_weight_bytes) for c in forbidden):
        raise InputError('forbidden cuts must be internal layer boundaries')
    for slot in fleet:
        slot.validate_rates()
    if strategy not in ("dp", "largest-remainder"):
        raise InputError("unknown strategy")
    fleet = {s: n for s, n in fleet.items() if s.available > 0 and n > 0}
    # Fully offloaded layers can require zero resident bytes but still need a slot.
    if not fleet:
        raise Infeasible("no available capacity")
    if profile == 'local-cpu':
        result.update(cpu_plan(model, fleet, result['model_summary'], split, remote_boundary, forbidden))
        return result
    problem = _Problem(model, result['model_summary'], remote_boundary, forbidden)
    # The sum of separate endpoint blocks is only a lower bound when
    # co-location is impossible. Never prune an exact single-host fit.
    if not problem.alias or not any(s.available >= problem.required(0, problem.length) for s in fleet):
        _check_capacity(problem.blocks, fleet)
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
    seconds = _hop(problem.payloads[0], _link_bytes_per_second(_CIRCUIT_MBPS))
    while path.previous:
        start, end, slot = path.previous.end, path.end, path.slot
        weights = problem.weight_bytes(start, end)
        cache = problem.kv[end] - problem.kv[start]
        recurrent = problem.recurrent[end] - problem.recurrent[start]
        required = problem.required(start, end)
        seconds += problem.timer(slot)(weights, required, end)
        stages.append({
            "class_name": slot.class_name, "layer_start": start, "layer_end": end,
            "storage_bytes": weights + problem.offloaded[end] - problem.offloaded[start],
            "weight_bytes": weights, "kv_bytes": cache, "recurrent_bytes": recurrent,
            "output_bytes": problem.payloads[end], "workspace_bytes": slot.workspace_bytes,
            "pending_bytes": slot.pending_bytes, "total_required_bytes": required,
            "available_bytes": slot.available, "headroom_bytes": slot.available - required,
        })
        path = path.previous
    stages.reverse()
    for i, stage in enumerate(stages):
        stage["stage_index"] = i
    shared = model.shared_boundary_bytes
    result.update(profile=profile, strategy=strategy, client_local_boundary=not remote_boundary,
                  client_weight_bytes=0 if remote_boundary else shared['embed'] + shared['lm_head'],
                  stages=stages, stage_count=len(stages), t_ring_ms=_finite_time(seconds * 1000))
    return result

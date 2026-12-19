"""Offline memory exercise. Each machine holds one stage copy, active or spare.

Layer indices start at zero. A cut at k places layers below k on its left.
Fleet bins count distinct machines by usable memory. No machine IDs or routes.
"""

import argparse
import json
from itertools import accumulate, combinations
from pathlib import Path

EXAMPLE = Path(__file__).resolve().parent / "experiments" / "placement.json"
FIELDS = {
    "layer_mib", "allowed_cuts", "max_layers", "workspace_mib",
    "kv_mib_per_layer", "replicas", "spares_per_stage", "fleet",
}


def integer(value, name, high=10**9):
    if type(value) is not int or not 1 <= value <= high:
        raise ValueError(f"{name} must be an integer between 1 and {high}")
    return value


def validate(case):
    if not isinstance(case, dict) or set(case) != FIELDS:
        raise ValueError("expected exactly " + ", ".join(sorted(FIELDS)))
    for key, low, high in (("layer_mib", 2, 4096), ("allowed_cuts", 0, 16), ("fleet", 1, 256)):
        if not isinstance(case[key], list) or not low <= len(case[key]) <= high:
            raise ValueError(f"{key} must be a list of {low} to {high} entries")
    for key in ("workspace_mib", "kv_mib_per_layer", "replicas", "spares_per_stage"):
        integer(case[key], key)
    for size in case["layer_mib"]:
        integer(size, "layer_mib")
    last = len(case["layer_mib"]) - 1
    integer(case["max_layers"], "max_layers", last)
    previous = 0
    for cut in case["allowed_cuts"]:
        if integer(cut, "allowed_cuts", last) <= previous:
            raise ValueError("allowed_cuts must be strictly increasing")
        previous = cut
    seen = set()
    for group in case["fleet"]:
        if not isinstance(group, dict) or set(group) != {"available_mib", "count"}:
            raise ValueError("each fleet bin needs only available_mib and count")
        capacity = integer(group["available_mib"], "available_mib")
        integer(group["count"], "count")
        if capacity in seen:
            raise ValueError("use a single bin per memory size")
        seen.add(capacity)


def plan(case):
    """Return (start, exclusive end, MiB per copy) rows or None if infeasible."""
    validate(case)
    cuts = case["allowed_cuts"]
    width = case["replicas"] + case["spares_per_stage"]
    # The k largest demands need k * width machines of at least the kth size.
    # Use that machine's capacity for each rank without expanding the histogram.
    capacities = []
    count = 0
    for group in sorted(case["fleet"], key=lambda row: -row["available_mib"]):
        count += group["count"]
        while len(capacities) < min(count // width, len(cuts) + 1):
            capacities.append(group["available_mib"])

    sizes = [weight + case["kv_mib_per_layer"] for weight in case["layer_mib"]]
    prefix = list(accumulate(sizes, initial=0))
    # At most 2**16 subsets. Ties go to the earliest cuts in layer order.
    for stages in range(2, len(capacities) + 1):
        for interior in combinations(cuts, stages - 1):
            edges = (0,) + interior + (len(sizes),)
            spans = list(zip(edges, edges[1:]))
            if any(end - start > case["max_layers"] for start, end in spans):
                continue
            rows = [(a, b, prefix[b] - prefix[a] + case["workspace_mib"]) for a, b in spans]
            demands = sorted((row[2] for row in rows), reverse=True)
            if all(need <= have for need, have in zip(demands, capacities)):
                return rows
    return None


def unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def load_case(path):
    with path.open("rb") as source:
        raw = source.read(131073)
    if len(raw) > 131072:
        raise ValueError("input exceeds 128 KiB")
    return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path, nargs="?", default=EXAMPLE)
    args = parser.parse_args()
    try:
        case = load_case(args.case)
        rows = plan(case)
    except (ValueError, OSError, RecursionError) as error:
        parser.error(str(error))
    if rows is None:
        print("No feasible placement under the supplied memory and cut constraints.")
        return 1
    active, spare = case["replicas"], case["spares_per_stage"]
    print(f"Memory only | {len(rows)} stages | {len(rows) * (active + spare)} distinct machines")
    print(f"Per stage | active copies {active} | reserved spares {spare}")
    for start, end, size in rows:
        print(f"Layers [{start}, {end}) | {size} MiB per copy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

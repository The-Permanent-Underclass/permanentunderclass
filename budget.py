"""Offline arithmetic for the historical replicated-stage protocol only."""

import argparse
import json
from fractions import Fraction
from math import comb
from pathlib import Path

DEFAULT = Path(__file__).parent / "experiments" / "routes.json"
MAX_SHARE = Fraction(1, 10)
TARGET = Fraction(1, 1000)


def estimate(*, stages, replicas, lifetime_draws, one_way_ms,
             compute_ms, accepted_tenths):
    """Assume the same certified ceiling and draw cap at every stage."""
    for name, value, minimum, maximum in [
        ("stages", stages, 2, 4096),
        ("replicas", replicas, 2, 256),
        ("lifetime_draws", lifetime_draws, replicas, 4096),
        ("one_way_ms", one_way_ms, 1, 1000000),
        ("compute_ms", compute_ms, 0, 1000000),
        ("accepted_tenths", accepted_tenths, 10, 10000),
    ]:
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")

    crossings = 1 + 2 * stages
    transport_ms = crossings * one_way_ms
    step_ms = transport_ms + compute_ms
    capture = min(Fraction(1), stages * comb(lifetime_draws, replicas) * MAX_SHARE ** replicas)
    return {
        "crossings": crossings,
        "transport_ms": transport_ms,
        "step_ms": step_ms,
        "accepted_per_second": Fraction(100 * accepted_tenths, step_ms),
        "seconds_per_thousand": Fraction(10 * step_ms, accepted_tenths),
        "capture": capture,
        "within_bound": capture <= TARGET,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenarios", nargs="?", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        cases = json.loads(args.scenarios.read_text(encoding="utf-8"))
        if not isinstance(cases, dict) or not cases:
            raise ValueError("expected a nonempty object of named scenarios")
        results = [(name, estimate(**params)) for name, params in cases.items()]
    except (OSError, TypeError, ValueError) as error:
        parser.error(str(error))

    print("Illustrations only | whole stages | assumed 10% per draw | target <= 0.001")
    for name, row in results:
        verdict = "within arithmetic limit" if row["within_bound"] else "EXCEEDS LIMIT"
        print(f"{name}: {row['crossings']} crossings, {row['transport_ms']} ms transport, "
              f"{row['step_ms']} ms/step, {float(row['accepted_per_second']):.3f} tokens/s, "
              f"{float(row['seconds_per_thousand']):.1f} s/1k tokens, "
              f"bound {float(row['capture']):.6g} ({verdict})")
    print("No peer eligibility, ownership, bandwidth, prefill, failure or payment checks.")


if __name__ == "__main__":
    main()

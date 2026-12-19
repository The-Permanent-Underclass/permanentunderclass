"""Three public examples of one decision rule. No client, network or model.

Expected pieces are hand-checked answers for these examples. A real checker
would need independently verified inputs, execution and identity evidence.
"""

from dataclasses import dataclass
from fractions import Fraction
from typing import Iterable, Tuple


@dataclass(frozen=True)
class Piece:
    slot: str
    values: Tuple[int, ...]


@dataclass(frozen=True)
class Example:
    name: str
    expected: Tuple[Piece, ...]


INFERENCE = Example("Inference", (Piece("A", (2, -1)), Piece("B", (3, 1, 3, -4))))
TRAINING = Example("Training", (Piece("A", (-2,)), Piece("B", (-4,))))
COMPUTE = Example("Compute", (Piece("A", (2,)), Piece("B", (6,))))


def check(example: Example, arrivals: Iterable[Piece]) -> Tuple[int, ...]:
    """Reject incomplete, duplicated or incorrect pieces before combining."""
    required = {piece.slot: piece.values for piece in example.expected}
    seen = {}
    for piece in arrivals:
        if piece.slot not in required or piece.slot in seen:
            raise ValueError("unexpected or duplicate assignment")
        if (any(type(x) is not int for x in piece.values)
                or piece.values != required[piece.slot]):
            raise ValueError("piece disagrees with the public control")
        seen[piece.slot] = piece.values
    if seen.keys() != required.keys():
        raise ValueError("missing assignment")
    return tuple(value for slot in required for value in seen[slot])


def inference():
    # Six scores from a two-column matrix and the public vector (2, -1).
    rows = ((1, 0), (0, 1), (2, 1), (1, 1), (1, -1), (-1, 2))

    def scores(part):
        return tuple(2 * x - y for x, y in part)

    # Arrival order must not change vocabulary order.
    pieces = (Piece("B", scores(rows[2:])), Piece("A", scores(rows[:2])))
    scores_in_order = check(INFERENCE, pieces)
    return scores_in_order.index(max(scores_in_order))  # first maximum wins


def training():
    # One scalar weight and two examples, with half squared error.
    weight = 1
    pieces = [Piece(slot, (x * (weight * x - target),))
              for slot, x, target in (("A", 1, 3), ("B", 2, 4))]
    gradients = check(TRAINING, pieces)
    return weight - Fraction(1, 3) * Fraction(sum(gradients), len(gradients))


def compute():
    return sum(check(COMPUTE, [Piece("A", (sum((3, -1)),)), Piece("B", (sum((4, 2)),))]))


def main():
    print("Local examples only. One process, public constants, no private inputs.")
    print(f"Inference   Both ranges match the control. Selected index {inference()}.")
    print(f"Training    Two gradients agree with the control. Weight 1 becomes {training()}.")
    print(f"Compute     Two partial sums agree with the control. Total {compute()}.")
    try:
        check(INFERENCE, [INFERENCE.expected[0]])
    except ValueError as error:
        print(f"Refused     {error}. No result.")
    else:
        raise AssertionError("an incomplete result was accepted")
    print("Privacy     No approved operator separation or prompt protection. Dispatch blocked.")


if __name__ == "__main__":
    main()

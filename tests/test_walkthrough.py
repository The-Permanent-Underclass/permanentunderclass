import unittest
from itertools import permutations

from experiments.walkthrough import (
    COMPUTE, INFERENCE, TRAINING, Piece, check, compute, inference, training,
)


class WalkthroughTests(unittest.TestCase):
    def test_known_answers(self):
        self.assertEqual(inference(), 2)
        self.assertEqual(training(), 2)
        self.assertEqual(compute(), 8)

    def test_arrival_order_preserves_the_plan(self):
        for example in (INFERENCE, TRAINING, COMPUTE):
            ordered = tuple(x for p in example.expected for x in p.values)
            for arrivals in permutations(example.expected):
                with self.subTest(example=example.name, arrivals=arrivals):
                    self.assertEqual(check(example, arrivals), ordered)

    def test_bad_pieces_never_produce_a_result(self):
        for example in (INFERENCE, TRAINING, COMPUTE):
            a, b = example.expected
            changed = Piece("B", (b.values[0] + 1,) + b.values[1:])
            for arrivals in ((), (a,), (b,), (a, a, b), (a, changed), (a, Piece("C", b.values)),
                             (a, Piece("B", ())), (a, Piece("B", tuple(map(float, b.values))))):
                with self.subTest(example=example.name, arrivals=arrivals):
                    with self.assertRaises(ValueError):
                        check(example, arrivals)

    def test_a_matching_token_does_not_excuse_changed_scores(self):
        a, b = INFERENCE.expected
        # Only the final score changes. The position of the maximum stays put.
        with self.assertRaisesRegex(ValueError, "disagrees"):
            check(INFERENCE, [a, Piece("B", b.values[:-1] + (-5,))])

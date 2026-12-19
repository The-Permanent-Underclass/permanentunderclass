import unittest
from fractions import Fraction

from experiments.budget import DEFAULT, estimate
from experiments.fixtures import load_fixture


class BudgetTests(unittest.TestCase):
    def case(self, **changes):
        params = dict(stages=8, replicas=5, lifetime_draws=6, one_way_ms=100,
                      compute_ms=350, accepted_tenths=10)
        return estimate(**{**params, **changes})

    def test_published_timing(self):
        example = self.case(replicas=3, lifetime_draws=3)
        self.assertEqual(example["crossings"], 17)
        self.assertEqual(example["step_ms"], 2050)
        self.assertEqual(example["accepted_per_second"], Fraction(20, 41))
        self.assertEqual(example["capture"], Fraction(8, 1000))
        self.assertFalse(example["within_bound"])

    def test_more_draws_do_not_come_free(self):
        self.assertEqual(self.case()["capture"], Fraction(48, 100000))
        self.assertTrue(self.case()["within_bound"])
        riskier = self.case(lifetime_draws=10)
        self.assertEqual(riskier["capture"], Fraction(2016, 100000))
        self.assertFalse(riskier["within_bound"])
        self.assertEqual(self.case(replicas=2, lifetime_draws=20)["capture"], 1)

    def test_equality_at_limit(self):
        self.assertTrue(self.case(stages=10, replicas=4, lifetime_draws=4)["within_bound"])
        self.assertFalse(self.case(stages=11, replicas=4, lifetime_draws=4)["within_bound"])

    def test_speculative_and_instant_compute(self):
        self.assertEqual(self.case(compute_ms=0)["seconds_per_thousand"], 1700)
        result = self.case(accepted_tenths=25)
        self.assertEqual(result["seconds_per_thousand"], 820)
        self.assertEqual(result["capture"], self.case()["capture"])

    def test_input_contract(self):
        for key, value in [("stages", 1), ("replicas", 0), ("lifetime_draws", 4),
                           ("compute_ms", -1), ("one_way_ms", True), ("accepted_tenths", 9)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.case(**{key: value})

    def test_all_examples_parse(self):
        cases = load_fixture(DEFAULT)
        self.assertTrue(cases)
        for case in cases.values():
            estimate(**case)

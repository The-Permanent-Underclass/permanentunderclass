import json
import unittest

from planner import EXAMPLE, load_case, plan, unique_keys


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.case = load_case(EXAMPLE)

    def test_example_uses_small_bins_and_breaks_ties_by_earliest_cut(self):
        expected = [(0, 2, 2560), (2, 4, 2560), (4, 8, 4864)]
        self.assertEqual(plan(self.case), expected)
        self.case["fleet"].reverse()
        self.assertEqual(plan(self.case), expected)

    def test_one_large_group_cannot_cover_two_stages(self):
        self.case["allowed_cuts"] = [4]
        self.assertIsNone(plan(self.case))
        self.case["fleet"][0]["count"] = 8
        self.assertEqual(plan(self.case), [(0, 4, 4864), (4, 8, 4864)])

    def test_spares_are_exclusive_and_groups_can_span_bins(self):
        self.case["fleet"][1]["count"] = 7
        self.assertIsNone(plan(self.case))
        self.case["fleet"][0]["count"] += 1
        self.assertEqual(len(plan(self.case)), 3)

    def test_kv_and_workspace_count_against_every_copy(self):
        self.case["fleet"][1]["available_mib"] = 2560
        self.assertIsNotNone(plan(self.case))
        self.case["kv_mib_per_layer"] += 1
        self.assertIsNone(plan(self.case))

    def test_layer_cap_and_legal_boundaries(self):
        self.case["fleet"][0]["count"] = 16
        self.case["max_layers"] = 3
        self.assertEqual(len(plan(self.case)), 4)
        self.case["allowed_cuts"] = [2, 6]
        self.assertIsNone(plan(self.case))

    def test_heterogeneous_weights(self):
        self.case["layer_mib"] = [1000, 900, 700, 1200, 950, 1000, 1300, 750]
        self.assertEqual(plan(self.case), [(0, 2, 2412), (2, 4, 2412), (4, 8, 4768)])

    def test_malformed_cases(self):
        for change in (
            {"replicas": True}, {"spares_per_stage": 0}, {"layer_mib": [1000, -1]},
            {"allowed_cuts": [3, 3]}, {"allowed_cuts": [8]}, {"max_layers": 8},
            {"workspace_mib": 1.5}, {"kv_mib_per_layer": "128"}, {"route": []},
            {"fleet": [{"available_mib": 3000, "count": 10, "id": "forbidden"}]},
            {"fleet": [{"available_mib": 3000, "count": 5}] * 2},
            {"layer_mib": [1] * 18, "allowed_cuts": list(range(1, 18))},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                plan(dict(self.case, **change))
        with self.assertRaises(ValueError):
            json.loads('{"replicas":1,"replicas":3}', object_pairs_hook=unique_keys)


if __name__ == "__main__":
    unittest.main()

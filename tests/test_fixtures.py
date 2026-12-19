import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.fixtures import MAX_BYTES, load_fixture


class FixtureTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "case.json"

    def test_every_included_json_fixture_parses(self):
        experiments = Path(__file__).resolve().parents[1] / "experiments"
        for fixture in experiments.rglob("*.json"):
            with self.subTest(fixture=fixture):
                load_fixture(fixture)

    def test_limit_is_inclusive_and_measured_in_bytes(self):
        self.path.write_bytes(b"{}" + b" " * (MAX_BYTES - 2))
        self.assertEqual(load_fixture(self.path), {})
        self.path.write_bytes(b"{}" + b" " * (MAX_BYTES - 1))
        with self.assertRaisesRegex(ValueError, "128 KiB"):
            load_fixture(self.path)

    def test_reject_ambiguous_or_invalid_input(self):
        for raw in (b'{"x":1,"x":2}', b'{"case":{"copies":3,"copies":4}}',
                    b"[NaN]", b"[Infinity]", b'"\xff"', b"{"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.path.write_bytes(raw)
                load_fixture(self.path)

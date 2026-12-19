"""Exercise the same commands that a new contributor runs from the root."""

import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


class CommandTests(unittest.TestCase):
    def invoke(self, module, *args):
        return subprocess.run(
            [sys.executable, "-m", "experiments." + module, *args],
            cwd=ROOT, text=True, capture_output=True, timeout=15,
        )

    def test_walkthrough(self):
        result = self.invoke("walkthrough")
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in ("index 2.", "Weight 1 becomes 2.", "Total 8.",
                         "missing assignment", "Dispatch blocked."):
            self.assertIn(expected, result.stdout)

    def test_included_placement(self):
        result = self.invoke("planner")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("3 stages | 12 distinct machines", result.stdout)

    def test_included_routes(self):
        result = self.invoke("budget")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("17 crossings, 1700 ms transport", result.stdout)
        self.assertIn("EXCEEDS LIMIT", result.stdout)

    def test_a_missing_test_file_must_fail(self):
        result = subprocess.run(
            [sys.executable, "check.py", "tests/test_nonexistent_example_9341.py"],
            cwd=ROOT, text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("no tests found", result.stderr)

    def test_invalid_fixture_cannot_print_a_result(self):
        with TemporaryDirectory() as directory:
            fixture = Path(directory) / "duplicate.json"
            fixture.write_text('{"copies":1,"copies":3}', encoding="utf-8")
            for module in ("planner", "budget"):
                with self.subTest(module=module):
                    result = self.invoke(module, str(fixture))
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("duplicate JSON key", result.stderr)
                    self.assertEqual(result.stdout, "")

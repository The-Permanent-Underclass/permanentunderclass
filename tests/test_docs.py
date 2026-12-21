import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from check import check_docs, valid_link


class DocumentationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        (self.root / "docs").mkdir()
        self.page = self.root / "docs" / "start.md"
        self.page.write_text("# What now?\n```\n# Ignored\n```\n## What now?\n", encoding="utf-8")
        (self.root / "README.md").write_text("# Start here\n\n> Shared mission.\n", encoding="utf-8")
        (self.root / "INVARIANTS.md").write_text("# Invariants\n\n> Shared mission.\n", encoding="utf-8")

    def test_local_paths_and_headings(self):
        for link in ("../README.md#start-here", "../", "start.md", "#what-now", "#what-now-1"):
            with self.subTest(link=link):
                self.assertTrue(valid_link(self.page, link, self.root))
        for link in (
            "../readme.md", "../../README.md", "#ignored", "#missing", "absent.md",
            "/README.md", "//example.org", "file:///tmp/x",
        ):
            with self.subTest(link=link):
                self.assertFalse(valid_link(self.page, link, self.root))

    def test_upstream_source_requires_a_full_revision(self):
        repo = "https://github.com/example/project/"
        self.assertTrue(valid_link(self.page, repo + "issues"))
        for kind in ("blob", "tree"):
            base = repo + kind + "/"
            self.assertTrue(valid_link(self.page, base + "a" * 40 + "/src"))
            for revision in ("main", "v1", "a" * 7):
                with self.subTest(revision=revision, kind=kind):
                    self.assertFalse(valid_link(self.page, base + revision + "/src"))

    def test_mission_parity_required(self):
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertTrue(check_docs(self.root))
            (self.root / "INVARIANTS.md").write_text("# Invariants\n\n> Different mission.\n", encoding="utf-8")
            self.assertFalse(check_docs(self.root))

"""Run the repository test suite and verify Markdown links, anchors, and invariants parity."""

import argparse
import re
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent
LINK = re.compile(r"\]\(([^)]+)\)")
UPSTREAM = re.compile(r"/[^/]+/[^/]+/(?:blob|tree)/([^/]+)")
HEADING = re.compile(r"^#{1,6}\s+(.+)$")


def prose(source):
    """Yield (line_number, line) outside fenced code blocks."""
    fence = None
    for n, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~") and fence in (None, marker):
            fence = None if fence else marker
        elif not fence:
            yield n, line


def anchors(source):
    """Compute GitHub-style heading anchor slugs, including repeated headings."""
    found = set()
    for _, line in prose(source):
        heading = HEADING.match(line)
        if heading:
            base = re.sub(r"[^\w -]", "", heading[1].strip().lower()).replace(" ", "-")
            slug = base
            suffix = 0
            while slug in found:
                suffix += 1
                slug = f"{base}-{suffix}"
            found.add(slug)
    return found


def valid_link(source, link, root=ROOT):
    """Validate local paths/anchors offline and require pinned SHAs on GitHub blob/tree URLs."""
    try:
        url = urlsplit(link)
    except ValueError:
        return False
    if url.scheme == "https" and url.netloc:
        match = UPSTREAM.match(url.path) if url.hostname == "github.com" else None
        return not match or bool(re.fullmatch("[0-9a-f]{40}", match[1]))
    path = unquote(url.path)
    if url.scheme or url.netloc or url.query or path.startswith("/") or ":" in path or "\\" in path:
        return False
    target = source.parent if path else source
    for part in Path(path).parts:
        if part == "..":
            if target == root:
                return False
            target = target.parent
        else:
            # GitHub paths are case-sensitive even on Windows checkouts.
            if not target.is_dir() or part not in {p.name for p in target.iterdir()}:
                return False
            target = target / part
            if target.is_symlink() or root not in target.resolve().parents:
                return False
    if target.is_dir():
        target = target / "README.md"
    if not target.is_file() or target.is_symlink():
        return False
    return not url.fragment or (target.suffix == ".md" and unquote(url.fragment) in anchors(target))


def check_docs(root=ROOT):
    """Verify all engineering Markdown links/anchors and README/INVARIANTS mission parity."""
    failures = []
    count = 0
    files = list(root.glob("*.md"))
    for directory in ("docs", ".github"):
        target_dir = root / directory
        if target_dir.is_dir():
            files.extend(target_dir.rglob("*.md"))
    for source in sorted(files):
        for n, line in prose(source):
            for link in LINK.findall(line):
                count += 1
                if not valid_link(source, link, root):
                    failures.append(f"{source.relative_to(root)}:{n} invalid or unpinned link {link}")
    missions = [
        next((line for _, line in prose(root / name) if line.startswith("> ")), "")
        for name in ("README.md", "INVARIANTS.md")
    ]
    if not missions[0] or missions[0] != missions[1]:
        failures.append("The opening mission quotes in README.md and INVARIANTS.md must match.")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"Checked mission parity and {count} Markdown links offline.")
    return not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("test", nargs="?", type=Path, help="one test file, e.g. tests/test_docs.py")
    requested = parser.parse_args().test
    pattern = "test_*.py"
    if requested:
        if requested.parent != Path("tests") or not re.fullmatch(r"test_\w+\.py", requested.name):
            parser.error("expected a file named tests/test_<name>.py")
        pattern = requested.name
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), pattern=pattern)
    if not suite.countTestCases():
        parser.error(f"no tests found for tests/{pattern}")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    docs_ok = check_docs()
    return 0 if result.wasSuccessful() and docs_ok else 1


if __name__ == "__main__":
    sys.exit(main())

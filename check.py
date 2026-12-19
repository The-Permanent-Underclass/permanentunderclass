"""Run the offline tests and check the repository's Markdown conventions."""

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
    """The project uses inline links, ATX headings and fenced code blocks."""
    fence = None
    for n, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        marker = line.lstrip()[:3]
        if marker in ("```", "~~~") and fence in (None, marker):
            fence = None if fence else marker
        elif not fence:
            yield n, line


def anchors(source):
    """Support simple GitHub heading slugs, including repeated headings."""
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
    """Check paths and fragments offline. Require pinned GitHub source links."""
    url = urlsplit(link)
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
            # GitHub paths are case-sensitive, even on a Windows checkout.
            if not target.is_dir() or part not in {p.name for p in target.iterdir()}:
                return False
            target = target / part
            if target.is_symlink() or root not in target.resolve().parents:
                return False
    if not target.is_file():
        return False
    return not url.fragment or (target.suffix == ".md" and unquote(url.fragment) in anchors(target))


def check_docs(root=ROOT):
    failures = []
    count = 0
    files = list(root.glob("*.md"))
    for directory in ("docs", "experiments", ".github"):
        files.extend((root / directory).rglob("*.md"))
    for source in sorted(files):
        for n, line in prose(source):
            for link in LINK.findall(line):
                count += 1
                if not valid_link(source, link, root):
                    failures.append(f"{source.relative_to(root)}:{n} invalid or unpinned link {link}")
    missions = [next((line for _, line in prose(root / name) if line.startswith("> ")), "")
                for name in ("README.md", "CHARTER.md")]
    if not missions[0] or missions[0] != missions[1]:
        failures.append("The opening mission quotes in README.md and CHARTER.md must match.")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"Checked the mission and {count} Markdown links offline. External pages were not fetched.")
    return not failures


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    docs_ok = check_docs()
    sys.exit(0 if result.testsRun and result.wasSuccessful() and docs_ok else 1)

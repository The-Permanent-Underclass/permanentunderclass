"""Run the offline tests and check local documentation references."""

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LINK = re.compile(r"\]\(([^)]+)\)")
UPSTREAM = re.compile(r"https://github.com/[^/]+/[^/]+/(?:blob|tree)/([^/]+)")


def check_links():
    failures = []
    count = 0
    files = list(ROOT.glob("*.md"))
    for directory in ("docs", "experiments", ".github"):
        files.extend((ROOT / directory).rglob("*.md"))
    for source in sorted(files):
        for n, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            for link in LINK.findall(line):
                count += 1
                if link.startswith("https://"):
                    match = UPSTREAM.match(link)
                    if not match or re.fullmatch("[0-9a-f]{40}", match[1]):
                        continue
                elif ":" not in link and not link.startswith(("/", "#")):
                    target = (source.parent / link.split("#", 1)[0]).resolve()
                    if ROOT in target.parents and target.is_file():
                        continue
                failures.append(f"{source.relative_to(ROOT)}:{n} invalid or unpinned link {link}")
    for failure in failures:
        print(failure, file=sys.stderr)
    print(f"Checked {count} link targets for local files or URL format. No network used.")
    return not failures


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    links_ok = check_links()
    sys.exit(0 if result.testsRun and result.wasSuccessful() and links_ok else 1)

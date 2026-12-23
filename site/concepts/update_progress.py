"""Fetch live GitHub status for The-Permanent-Underclass/permanentunderclass and regenerate progress.html + index summary."""

from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

REPO = "The-Permanent-Underclass/permanentunderclass"
GH_URL = f"https://github.com/{REPO}"
HERE = Path(__file__).resolve().parent
SITE = HERE / "welcome"

THEME_BTN = (
    '<button class="theme" type="button" role="switch" aria-checked="false" '
    'aria-label="Dark mode" title="Light or dark" hidden>'
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 7a5 5 0 1 0 0 10a5 5 0 0 0 0-10zM11 1h2v4h-2z'
    'M11 19h2v4h-2zM1 11h4v2h-4zM19 11h4v2h-4zM3.5 4.9l1.4-1.4 2.9 2.9-1.4 1.4zM16.2 17.6l1.4-1.4 2.9 2.9-1.4 1.4z'
    'M3.5 19.1l2.9-2.9 1.4 1.4-2.9 2.9zM16.2 6.4l2.9-2.9 1.4 1.4-2.9 2.9z"/></svg>'
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20.5 14.6A9 9 0 0 1 9.4 3.5a9 9 0 1 0 11.1 11.1z"/></svg></button>'
)


def gh_get(path):
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "permanentunderclass-progress-board",
    }
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}{path}", headers=headers)
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            if err.code in (500, 502, 503, 504) and attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
            raise


def esc(s):
    return html.escape(str(s), quote=True)


def short_date(iso_str):
    if not iso_str:
        return ""
    return iso_str[:10]


def main():
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    open_issues = [i for i in gh_get("/issues?state=open&per_page=50") if "pull_request" not in i]
    closed_issues = [i for i in gh_get("/issues?state=closed&per_page=50") if "pull_request" not in i]
    commits = gh_get("/commits?sha=main&per_page=10")
    try:
        runs = gh_get("/actions/runs?branch=main&per_page=5").get("workflow_runs", [])
    except urllib.error.URLError:
        runs = []

    gfi = [i for i in open_issues if any(l["name"] == "good first issue" for l in i.get("labels", []))]
    other_open = [i for i in open_issues if i not in gfi]

    ci_label = "Active"
    ci_url = f"{GH_URL}/actions"
    for r in runs:
        if r.get("name") == "Checks":
            st = r.get("conclusion") or r.get("status") or "running"
            ci_label = {"success": "Passing", "in_progress": "Running", "queued": "Queued"}.get(st, st.title())
            ci_url = r.get("html_url") or ci_url
            break

    def render_issue_row(issue):
        num = issue["number"]
        title = esc(issue["title"])
        url = esc(issue["html_url"])
        labels = [l["name"] for l in issue.get("labels", [])]
        pills = []
        for lb in labels[:3]:
            cls = "pill pill-gfi" if lb == "good first issue" else "pill"
            pills.append(f'<span class="{cls}">{esc(lb)}</span>')
        return (
            f'<li><div><a href="{url}">#{num} · {title}</a></div>'
            f'<div class="board-meta">{"".join(pills)}</div></li>'
        )

    def render_commit_row(c):
        sha = esc(c["sha"][:7])
        msg = esc(c["commit"]["message"].splitlines()[0][:96])
        date = esc(short_date(c["commit"]["author"]["date"]))
        url = esc(c["html_url"])
        return (
            f'<li><div><a href="{url}"><code>{sha}</code> {msg}</a></div>'
            f'<div class="board-meta">{date}</div></li>'
        )

    gfi_html = "\n".join(render_issue_row(i) for i in gfi) or "<li><div>No open good first issues right now.</div></li>"
    open_html = "\n".join(render_issue_row(i) for i in other_open) or "<li><div>No other open issues right now.</div></li>"
    commits_html = "\n".join(render_commit_row(c) for c in commits[:8])

    progress_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Progress · permanent underclass</title>
<meta name="robots" content="noindex">
<link rel="stylesheet" href="style.css">
<script src="theme.js"></script>
<script src="art.js" defer></script>
</head>
<body class="progress">
<a class="skip" href="#content">Skip to content</a>
<header class="masthead" id="top"><div class="wrap"><a class="logo" href="index.html">permanent underclass</a><button class="menu-button" type="button" data-menu aria-expanded="false" aria-controls="menu">Menu</button><nav id="menu" aria-label="Main"><a href="how-it-works.html">How it works</a><a href="privacy.html">Privacy</a><a href="architecture.html">Architecture</a><a href="technical.html">Technical</a><a href="docs.html">Docs</a><a href="progress.html" aria-current="page">Progress</a><a href="contribute.html">Contribute</a></nav>{THEME_BTN}</div></header>
<main id="content" tabindex="-1">
<section class="intro mint short"><div class="wrap"><div class="split"><h1>Live progress</h1><div class="text">
  <p class="lead">Automatically generated from GitHub—showing what is built, what is verified in CI, and which issues are open right now.</p>
  <p>Last updated: <strong>{esc(now_utc)}</strong> · <a href="{esc(ci_url)}">GitHub Actions CI: {esc(ci_label)}</a></p></div></div></div></section>
<nav class="local" data-spy aria-label="On this page"><div class="wrap"><a href="#snapshot">Snapshot</a><a href="#starter">Good first issues</a><a href="#open">Active M2</a><a href="#recent">Recent commits</a></div></nav>
<section class="band" id="snapshot"><div class="wrap">
  <h2>Snapshot</h2>
  <div class="board-stats">
    <div><span class="stat-val">{len(closed_issues)}</span><span class="stat-lbl">Completed issues</span></div>
    <div><span class="stat-val">{len(gfi)}</span><span class="stat-lbl">Good first issues open</span></div>
    <div><span class="stat-val">{len(open_issues)}</span><span class="stat-lbl">Total open issues</span></div>
    <div><span class="stat-val">{esc(ci_label)}</span><span class="stat-lbl">Linux CI status</span></div>
  </div>
</div></section>
<section class="band grey" id="starter"><div class="wrap">
  <div class="split"><h2>Good first issues</h2><div class="text"><p>Small, self-contained tasks built for first-time contributors and their coding agents. Comment on an issue to claim it.</p></div></div>
  <ul class="board-list">
{gfi_html}
  </ul>
</div></section>
<section class="band" id="open"><div class="wrap">
  <div class="split"><h2>Active module &amp; cleanup tracks</h2><div class="text"><p>Open engineering issues across multi-host Tor pilots, GPU and Apple Silicon workers, decentralized discovery, local API, and codebase simplification.</p></div></div>
  <ul class="board-list">
{open_html}
  </ul>
</div></section>
<section class="band grey" id="recent"><div class="wrap">
  <div class="split"><h2>Latest shipped commits</h2><div class="text"><p>Recent verified changes merged to <code>main</code> on <a href="{GH_URL}">GitHub</a>.</p></div></div>
  <ul class="board-list">
{commits_html}
  </ul>
</div></section>
<section class="next"><div class="wrap"><h2>Pick an issue and ship your first PR</h2><a class="button" href="contribute.html">5-minute contributor guide</a></div></section></main>
<footer><div class="wrap"><a class="logo" href="index.html">permanent underclass</a><nav aria-label="Footer"><a href="how-it-works.html">How it works</a><a href="privacy.html">Privacy</a><a href="architecture.html">Architecture</a><a href="technical.html">Technical</a><a href="docs.html">Docs</a><a href="progress.html">Progress</a><a href="contribute.html">Contribute</a><a href="{GH_URL}">GitHub</a></nav><a href="mailto:support@permanentunderclass.me">support@permanentunderclass.me</a><a href="#top">Back to top</a></div></footer>
</body>
</html>
"""
    (SITE / "progress.html").write_text(progress_html, encoding="utf-8")

    # Also update the summary strip on index.html between markers
    idx_path = SITE / "index.html"
    idx = idx_path.read_text(encoding="utf-8")
    summary = (
        "<!-- PROGRESS_SUMMARY_START -->\n"
        '  <div class="board-stats">\n'
        f'    <div><span class="stat-val">{len(closed_issues)}</span><span class="stat-lbl">Completed issues</span></div>\n'
        f'    <div><span class="stat-val">{len(gfi)}</span><span class="stat-lbl">Good first issues open</span></div>\n'
        f'    <div><span class="stat-val">{len(open_issues)}</span><span class="stat-lbl">Total open issues</span></div>\n'
        f'    <div><span class="stat-val">{esc(ci_label)}</span><span class="stat-lbl">Linux CI · updated {esc(now_utc[:10])}</span></div>\n'
        "  </div>\n"
        "  <!-- PROGRESS_SUMMARY_END -->"
    )
    updated = re.sub(
        r"<!-- PROGRESS_SUMMARY_START -->.*?<!-- PROGRESS_SUMMARY_END -->",
        summary,
        idx,
        flags=re.S,
    )
    assert updated != idx or "PROGRESS_SUMMARY_START" in idx
    idx_path.write_text(updated, encoding="utf-8")
    print(f"Updated progress.html and index.html ({len(closed_issues)} closed, {len(open_issues)} open, {len(gfi)} good first issues, CI={ci_label}).")


if __name__ == "__main__":
    main()

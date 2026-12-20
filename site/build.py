"""Build only the public, static site. Optional preview listens on loopback."""

import argparse
import hashlib
import html
import json
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from string import Template
from urllib.parse import urlsplit

SOURCE = Path(__file__).resolve().parent
ORIGIN = "https://permanentunderclass.me"
PAGES = {
    "index": ("permanent underclass",
              "Frontier open-weight AI on computers people already own: splits, onion cuts, independent replay, Monero. No accounts, no hub."),
    "how-it-works": ("How it works",
                     "Six steps per turn: plan, admit, cut, check, commit, recover. Byte sizes, crossing counts and what the 4-core box donates."),
    "privacy": ("Privacy",
                "Operator view table: token ids, activations, cache, receipts. 7 authorities, 5-of-7, 0.001 over the lineage at 10% weight per draw."),
    "research": ("Fixtures",
                 "Three integer fixtures, one refusal each: argmax over replayed scores, one weight update, one bounded sum. Flip what B does."),
    "contribute": ("Contribute",
                   "Claim a help-wanted issue, add a fixture and its fail case, run check.py, push a PR. Python 3.9 stdlib only."),
    "404": ("Page not found", "Old address. Start from the six-step loop, the operator view or the three fixtures."),
}
NAV = ("how-it-works", "privacy", "research", "contribute")
FILES = (
    "favicon.svg",
    "fonts/IBMPlexSans-Light.woff2",
    "fonts/IBMPlexSans-Regular.woff2",
    "fonts/IBMPlexSans-SemiBold.woff2",
    "fonts/LICENSE.txt",
)
TYPES = {
    ".css": "text/css", ".js": "text/javascript", ".html": "text/html",
    ".svg": "image/svg+xml", ".woff2": "font/woff2", ".txt": "text/plain",
    ".xml": "application/xml",
}


def versioned(source, out):
    data = (SOURCE / "assets" / source).read_bytes()
    digest = hashlib.sha256(data).hexdigest()[:12]
    name = Path(source)
    filename = f"{name.stem}-{digest}{name.suffix}"
    (out / filename).write_bytes(data)
    return "/" + filename


def build(out):
    """Create a new directory, never deploy the repository or walk a source tree."""
    out.mkdir(parents=True)
    for name in FILES:
        target = out / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(SOURCE / "assets" / name, target)
    shutil.copyfile(SOURCE / "vercel.json", out / "vercel.json")
    css = versioned("style.css", out)
    example = versioned("example.js", out)
    layout = Template((SOURCE / "template.html").read_text(encoding="utf-8"))
    urls = []
    for key, (label, description) in PAGES.items():
        def nav_item(page):
            current = ' aria-current="page"' if page == key else ""
            return f'<a href="/{page}"{current}>{PAGES[page][0]}</a>'

        is_home = key == "index"
        url = ORIGIN + "/" + ("" if is_home else key)
        if key != "404":
            urls.append(url)
        title = label if is_home else f"{label} · permanent underclass"
        page = layout.substitute(
            title=html.escape(title), description=html.escape(description, quote=True),
            metadata=(f'<link rel="canonical" href="{url}">\n  <meta property="og:url" content="{url}">'
                      if key != "404" else '<meta name="robots" content="noindex">'),
            css=css, script=(f'<script defer src="{example}"></script>' if key == "research" else ""),
            nav="\n        ".join(map(nav_item, NAV)), page=key,
            content=(SOURCE / "pages" / f"{key}.html").read_text(encoding="utf-8").strip(),
        )
        (out / f"{key}.html").write_text(page, encoding="utf-8")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {ORIGIN}/sitemap.xml\n", encoding="utf-8")
    entries = "".join(f"  <url><loc>{url}</loc></url>\n" for url in urls)
    (out / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + entries + "</urlset>\n", encoding="utf-8")


def serve(out, port):
    config = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    headers = config["headers"][0]["headers"]
    routes = {"/" + ("" if key == "index" else key): out / f"{key}.html" for key in PAGES}

    class Preview(BaseHTTPRequestHandler):
        def do_GET(self):
            # Look up asset hashes again after a rebuild. Never serve source files.
            assets = {"/" + p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.suffix in TYPES}
            url = urlsplit(self.path).path
            path = routes.get(url) or assets.get(url)
            body = path or out / "404.html"
            data = body.read_bytes()
            self.send_response(200 if path else 404)
            for header in headers:
                self.send_header(header["key"], header["value"])
            self.send_header("Content-Type", TYPES[body.suffix])
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with ThreadingHTTPServer(("127.0.0.1", port), Preview) as server:
        print(f"Preview at http://127.0.0.1:{port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=4173)
    args = parser.parse_args()
    public = SOURCE / "dist"
    if public.exists():
        # Only the dedicated, ignored output directory is disposable.
        if public.resolve() != public or not (public / "vercel.json").is_file():
            parser.error("unexpected output directory, inspect site/dist before rebuilding")
        shutil.rmtree(public)
    build(public)
    print("Built site/dist")
    if args.serve:
        serve(public, args.port)

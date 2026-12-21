"""Build the public static site for permanentunderclass.me. Decoupled from core CI."""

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
    "index": (
        "permanent underclass",
        "Permissionless, Tor-native distributed inference and distributed training for frontier open-weight AI on consumer hardware.",
    ),
    "how-it-works": (
        "How it works",
        "Two-plane architecture: Rust Tor v3 transport and BLAKE3 shard verification paired with isolated PyTorch inference and DiLoCo training workers.",
    ),
    "invariants": (
        "Invariants",
        "Eight frozen architectural invariants: dual inference + training, Tor v3 anonymity, fail-closed Tier 0/Tier 1 confidentiality, verified execution, and donor safety.",
    ),
    "roadmap": (
        "Roadmap",
        "Concrete engineering milestones from M0 two-node tensor splits and M1 Tor v3 isolation through frontier MoE inference and distributed WAN training.",
    ),
    "contribute": (
        "Contribute",
        "Claim an M0 or M1 engineering issue in Rust or Python/PyTorch, include a negative security test, and open a PR.",
    ),
    "404": (
        "Page not found",
        "Page not found. Explore the architecture, frozen invariants, roadmap, or contributor guide.",
    ),
}
NAV = ("how-it-works", "invariants", "roadmap", "contribute")
FILES = (
    "favicon.svg",
    "fonts/IBMPlexSans-Light.woff2",
    "fonts/IBMPlexSans-Regular.woff2",
    "fonts/IBMPlexSans-SemiBold.woff2",
    "fonts/LICENSE.txt",
)
TYPES = {
    ".css": "text/css",
    ".html": "text/html",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".txt": "text/plain",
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
    """Build static output directory with hash-versioned assets."""
    out.mkdir(parents=True)
    for name in FILES:
        target = out / name
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(SOURCE / "assets" / name, target)
    shutil.copyfile(SOURCE / "vercel.json", out / "vercel.json")
    css = versioned("style.css", out)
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
            title=html.escape(title),
            description=html.escape(description, quote=True),
            metadata=(
                f'<link rel="canonical" href="{url}">\n  <meta property="og:url" content="{url}">'
                if key != "404"
                else '<meta name="robots" content="noindex">'
            ),
            css=css,
            nav="\n        ".join(map(nav_item, NAV)),
            page=key,
            content=(SOURCE / "pages" / f"{key}.html").read_text(encoding="utf-8").strip(),
        )
        (out / f"{key}.html").write_text(page, encoding="utf-8")
    (out / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {ORIGIN}/sitemap.xml\n", encoding="utf-8")
    entries = "".join(f"  <url><loc>{url}</loc></url>\n" for url in urls)
    (out / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + entries
        + "</urlset>\n",
        encoding="utf-8",
    )


def serve(out, port):
    config = json.loads((out / "vercel.json").read_text(encoding="utf-8"))
    headers = config["headers"][0]["headers"]
    routes = {"/" + ("" if key == "index" else key): out / f"{key}.html" for key in PAGES}

    class Preview(BaseHTTPRequestHandler):
        def do_GET(self):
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
        if public.resolve() != public or not (public / "vercel.json").is_file():
            parser.error("unexpected output directory, inspect site/dist before rebuilding")
        shutil.rmtree(public)
    build(public)
    print("Built site/dist")
    if args.serve:
        serve(public, args.port)

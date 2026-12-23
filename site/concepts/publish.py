"""Package site/concepts/welcome as the live site, in site/dist. Preview it under the live headers with --serve."""

import argparse
import hashlib
import json
import re
import shutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "welcome"
OUT = HERE.parent / "dist"
ORIGIN = "https://permanentunderclass.me"
DESCRIPTIONS = json.loads((SOURCE / "descriptions.json").read_text(encoding="utf-8"))
TYPES = {".css": "text/css", ".js": "text/javascript", ".html": "text/html", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".txt": "text/plain", ".xml": "application/xml"}


def once(text, old, new):
    assert text.count(old) == 1, f"expected exactly one {old!r}, found {text.count(old)}"
    return text.replace(old, new)


def build():
    if OUT.exists():
        assert (OUT / "vercel.json").is_file(), "unexpected site/dist, look inside before rebuilding"
        shutil.rmtree(OUT)
    OUT.mkdir()
    shutil.copytree(SOURCE / "fonts", OUT / "fonts")
    shutil.copyfile(HERE.parent / "assets" / "favicon.svg", OUT / "favicon.svg")
    shutil.copyfile(SOURCE / "vercel.json", OUT / "vercel.json")
    shutil.copytree(HERE.parent / "office" / "api", OUT / "api")
    names = {}
    for name in ("style.css", "theme.js", "art.js", "office.css", "office-feed.js", "office.js"):
        data = (SOURCE / name).read_text(encoding="utf-8").replace("url(fonts/", "url(/fonts/").encode()
        stem, ext = name.split(".")
        names[name] = f"/{stem}-{hashlib.sha256(data).hexdigest()[:12]}.{ext}"
        (OUT / names[name][1:]).write_bytes(data)
    pages = {key: (SOURCE / f"{key}.html").read_text(encoding="utf-8") for key in DESCRIPTIONS if key != "404"}
    # The 404 page is the shared header and footer around one short message.
    shell = pages["contribute"].replace(' aria-current="page"', "")
    start, end = shell.index("<main"), shell.index("</main>")
    message = '<main id="content" tabindex="-1"><section class="missing"><div class="wrap"><h1>Page not found</h1><p class="lead">There’s nothing at this address.</p><p><a class="button" href="index.html">Go to the home page</a></p></div></section>'
    pages["404"] = re.sub(r"<title>.*?</title>", "<title>Page not found · permanent underclass</title>", shell[:start] + message + shell[end:])
    urls = []
    for key, page in pages.items():
        title, url, text = re.search(r"<title>(.*?)</title>", page)[1], ORIGIN + "/" + ("" if key == "index" else key), DESCRIPTIONS[key]
        meta = [f'<meta name="description" content="{text}">', f'<meta property="og:title" content="{title}">', f'<meta property="og:description" content="{text}">',
                '<meta property="og:site_name" content="permanent underclass">', '<meta property="og:type" content="website">', '<meta name="twitter:card" content="summary">',
                '<meta name="theme-color" content="#ffffff" media="(prefers-color-scheme: light)">', '<meta name="theme-color" content="#000c2e" media="(prefers-color-scheme: dark)">']
        if key in ("404", "office"):  # the office is reachable by its address only: no links, no sitemap, no search engines
            meta.append('<meta name="robots" content="noindex">')
        else:
            urls.append(url)
            meta += [f'<link rel="canonical" href="{url}">', f'<meta property="og:url" content="{url}">']
        meta += ['<link rel="icon" href="/favicon.svg" type="image/svg+xml">', *(f'<link rel="preload" as="font" type="font/woff2" href="/fonts/IBMPlexSans-{w}.woff2" crossorigin>' for w in ("Regular", "SemiBold"))]
        page = once(page, '<meta name="robots" content="noindex">', "\n".join(meta))
        for name, address in names.items():
            if key == "office" or not name.startswith("office"):
                page = once(page, f'"{name}"', f'"{address}"')
        page = page.replace('href="index.html"', 'href="/"')
        page = re.sub(r'href="(how-it-works|privacy|architecture|technical|docs|progress|contribute)\.html(#[\w-]+)?"', lambda m: f'href="/{m[1]}{m[2] or ""}"', page)
        assert not re.search(r"""<style|<script>|<[^>]+\s(style|on\w+)\s*=""", page), f"inline style or script in {key}: the live security policy blocks it"
        assert ".html\"" not in page and ".html#" not in page, f"unconverted link in {key}"
        (OUT / f"{key}.html").write_bytes(page.encode())
    (OUT / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {ORIGIN}/sitemap.xml\n", encoding="utf-8")
    (OUT / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n' + "".join(f"  <url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n", encoding="utf-8")


def serve(port):
    rules = json.loads((OUT / "vercel.json").read_text(encoding="utf-8"))["headers"]

    class Preview(BaseHTTPRequestHandler):
        def do_GET(self):
            path = urlsplit(self.path).path
            files = {"/" + p.relative_to(OUT).as_posix(): p for p in OUT.rglob("*") if p.suffix in TYPES}
            found = files.get("/index.html" if path == "/" else path) or files.get(path + ".html")
            body = (found or OUT / "404.html").read_bytes()
            self.send_response(200 if found else 404)
            # Like Vercel: every matching rule applies, and a later one replaces the same header from an earlier one.
            headers = {h["key"]: h["value"] for rule in rules if rule["source"] in ("/(.*)", path) for h in rule["headers"]}
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Type", TYPES[(found or OUT / "404.html").suffix])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    print(f"Preview at http://127.0.0.1:{port}/", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Preview).serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=4190)
    args = parser.parse_args()
    build()
    print("Built site/dist")
    if args.serve:
        serve(args.port)

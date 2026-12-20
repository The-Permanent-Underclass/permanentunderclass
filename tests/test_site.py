"""Check the public build without a browser, dependencies or network."""

import json
import runpy
import unittest
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]
SITE = runpy.run_path(str(ROOT / "site" / "build.py"))


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = []
        self.links = []
        self.resources = []
        self.tags = []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        values = dict(attrs)
        if "id" in values:
            self.ids.append(values["id"])
        if tag == "a":
            self.links.append(values["href"])
        if "src" in values:
            self.resources.append(values["src"])
        if tag == "link" and values["rel"] != "canonical":
            self.resources.append(values["href"])


class SiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.out = Path(directory.name) / "dist"
        SITE["build"](cls.out)
        cls.pages = {"/" if p.stem == "index" else "/" + p.stem: Page(p)
                     for p in cls.out.glob("*.html")}

    def test_mission_matches_the_charter(self):
        charter = (ROOT / "CHARTER.md").read_text(encoding="utf-8")
        mission = next(line[2:] for line in charter.splitlines() if line.startswith("> "))
        self.assertIn(mission, (self.out / "index.html").read_text(encoding="utf-8"))

    def test_navigation_and_fragments(self):
        self.assertEqual(set(self.pages), {"/", "/research", "/privacy", "/how-it-works",
                                           "/contribute", "/404"})
        for route, doc in self.pages.items():
            self.assertEqual(doc.tags.count("h1"), 1, route)
            self.assertEqual(doc.tags.count("main"), 1, route)
            self.assertEqual(len(doc.ids), len(set(doc.ids)), route)
            for link in doc.links:
                with self.subTest(route=route, link=link):
                    url = urlsplit(link)
                    if url.scheme:
                        self.assertIn(url.scheme, ("https", "mailto"))
                        self.assertFalse(link.startswith("https://github.com/ethan03805/permanentunderclass"))
                        continue
                    self.assertFalse(url.netloc)
                    target = self.pages[url.path or route]
                    if url.fragment:
                        self.assertIn(url.fragment, target.ids)

    def test_only_local_resources_and_public_output(self):
        for route, doc in self.pages.items():
            self.assertFalse(set(doc.tags) & {"form", "iframe", "video", "canvas", "img"}, route)
            self.assertEqual(doc.tags.count("script"), int(route == "/research"))
            for resource in doc.resources:
                self.assertTrue(resource.startswith("/") and not resource.startswith("//"))
                path = (self.out / resource[1:]).resolve()
                self.assertIn(self.out, path.parents)
                self.assertTrue(path.is_file(), resource)
        files = {p.relative_to(self.out).as_posix() for p in self.out.rglob("*") if p.is_file()}
        expected = set(SITE["FILES"]) | {p + ".html" for p in SITE["PAGES"]}
        expected.update({"robots.txt", "sitemap.xml", "vercel.json"})
        for pattern in ("style-*.css", "example-*.js"):
            matching = list(self.out.glob(pattern))
            self.assertEqual(len(matching), 1)
            expected.add(matching[0].name)
        self.assertEqual(files, expected)

    def test_sitemap_and_retired_routes(self):
        sitemap = ElementTree.parse(self.out / "sitemap.xml")
        urls = {loc.text for loc in sitemap.findall(".//{*}loc")}
        self.assertEqual(urls, {SITE["ORIGIN"] + p for p in self.pages if p != "/404"})
        config = json.loads((self.out / "vercel.json").read_text(encoding="utf-8"))
        redirects = {r["source"]: r["destination"] for r in config["redirects"]}
        for destination in redirects.values():
            self.assertIn(destination, self.pages)
        for old in ("/node", "/costs", "/limits", "/watch", "/transcript", "/tour", "/giving", "/status"):
            self.assertIn(old, redirects)
            self.assertNotIn(old, self.pages)

// Runs the built site with its real headers, the real feed API and an in-memory stand-in for Redis. Nothing leaves this machine.
//   python site/concepts/publish.py && node site/office/dev.mjs
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { extname, join, normalize } from "node:path";

const dist = fileURLToPath(new URL("../dist/", import.meta.url)), port = Number(process.env.PORT) || 4192;
const TYPES = { ".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".txt": "text/plain", ".xml": "application/xml" };
const rules = JSON.parse(await readFile(join(dist, "vercel.json"), "utf8")).headers, saved = new Map();
const body = async req => { const parts = []; for await (const p of req) parts.push(p); return Buffer.concat(parts); };

const redis = createServer(async (req, res) => {
  const out = JSON.parse(await body(req)).map(([op, key, value]) => ({ result: op === "SET" ? (saved.set(key, value), "OK") : saved.get(key) ?? null }));
  res.setHeader("Content-Type", "application/json"); res.end(JSON.stringify(out));
});
await new Promise(ok => redis.listen(0, "127.0.0.1", ok));
process.env.KV_REST_API_URL = `http://127.0.0.1:${redis.address().port}`; process.env.KV_REST_API_TOKEN = "local";
process.env.OFFICE_INGEST_TOKEN ||= "local-development-token-not-a-secret";
const api = await import(new URL("api/office.mjs", import.meta.url));

createServer(async (req, res) => {
  const url = new URL(req.url, `http://127.0.0.1:${port}`);
  for (const r of rules) if (r.source === "/(.*)" || r.source === url.pathname) for (const h of r.headers) res.setHeader(h.key, h.value);
  if (url.pathname === "/api/office") {
    const handler = api[req.method]; if (!handler) { res.statusCode = 405; return res.end(); }
    const r = await handler(new Request(url, { method: req.method, headers: req.headers, body: req.method === "POST" ? await body(req) : undefined }));
    res.statusCode = r.status; r.headers.forEach((v, k) => res.setHeader(k, v)); return res.end(Buffer.from(await r.arrayBuffer()));
  }
  const path = normalize(url.pathname === "/" ? "/index.html" : extname(url.pathname) ? url.pathname : url.pathname + ".html");
  try { const file = await readFile(join(dist, path)); res.setHeader("Content-Type", TYPES[extname(path)] || "application/octet-stream"); res.end(file); }
  catch { res.statusCode = 404; res.setHeader("Content-Type", "text/html"); res.end(await readFile(join(dist, "404.html"))); }
}).listen(port, "127.0.0.1", () => console.log(`Office at http://127.0.0.1:${port}/office`));

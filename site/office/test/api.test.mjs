import assert from "node:assert/strict";
import { createServer } from "node:http";
import { test, before, after } from "node:test";
import { GET, POST, cleanSnapshot, leaks } from "../api/office.mjs";

const saved = new Map(), token = "t".repeat(40), url = "https://x.test/api/office"; let server;
before(async () => {
  server = createServer(async (req, res) => { let b = ""; for await (const c of req) b += c; res.end(JSON.stringify(JSON.parse(b).map(([op, k, v]) => ({ result: op === "SET" ? (saved.set(k, v), "OK") : saved.get(k) ?? null })))); });
  await new Promise(ok => server.listen(0, "127.0.0.1", ok));
});
after(() => server.close());
const connect = () => { process.env.KV_REST_API_URL = `http://127.0.0.1:${server.address().port}`; process.env.KV_REST_API_TOKEN = "x"; process.env.OFFICE_INGEST_TOKEN = token; };
const post = (body, auth = `Bearer ${token}`) => POST(new Request(url, { method: "POST", headers: { authorization: auth }, body: typeof body === "string" ? body : JSON.stringify(body) }));
const base = () => ({ schema_version: 1, generated_at: "2026-12-22T05:30:00Z", desks: [], actors: [{ actor_id: "hermes", kind: "orchestrator", label: "Hermes", state: "idle" }] });

test("says so when no store is connected", async () => { delete process.env.KV_REST_API_URL; assert.equal((await GET(new Request(url))).status, 503); });
test("refuses writes without the right token", async () => {
  connect(); for (const auth of ["", "Bearer ", "Bearer wrong", `Bearer ${token}x`]) assert.equal((await post({ snapshot: base() }, auth)).status, 401);
  process.env.OFFICE_INGEST_TOKEN = "short"; assert.equal((await post({ snapshot: base() }, "Bearer short")).status, 401); process.env.OFFICE_INGEST_TOKEN = ""; assert.equal((await post({ snapshot: base() }, "Bearer ")).status, 401); assert.equal(saved.size, 0);
});
test("refuses malformed bodies", async () => { connect(); assert.equal((await post("{nope")).status, 400); assert.equal((await post({ snapshot: { ...base(), schema_version: 2 } })).status, 422); assert.equal((await post({ snapshot: base(), people: "x" })).status, 422); assert.equal((await post("x".repeat(1_000_001))).status, 413); });
test("stores, serves and revalidates", async () => {
  connect(); assert.equal((await post({ snapshot: base(), people: { generated_at: "2026-12-22T05:30:00Z", people: [{ actor_id: "gh-a", label: "a" }] } })).status, 200);
  const r = await GET(new Request(url)), body = await r.json(); assert.equal(body.actors[0].label, "Hermes"); assert.ok(body.received_at); assert.match(r.headers.get("vercel-cdn-cache-control"), /max-age=3/);
  assert.equal((await GET(new Request(url, { headers: { "if-none-match": r.headers.get("etag") } }))).status, 304); assert.equal((await (await GET(new Request(url + "?part=people"))).json()).people[0].label, "a");
});
test("keeps only named fields and drops anything that looks private", () => {
  const s = base(); s.secret = "x"; s.actors[0].prompt = "x"; s.actors[0].action_summary = "ssh 10.0.0.4"; s.actors.push({ actor_id: "x", kind: "root", label: "x" }); s.office_config = { env: "x", active_models: ["ok-model", "sk-abcdefghijklmnop1234"] };
  s.desks = [{ desk_id: "issue-1", title: "Read /home/me/key", github_url: "https://evil.test/github.com/", branch: "a b", stage: "REVIEW_R2" }];
  assert.deepEqual(cleanSnapshot(s), { ...base(), generated_at: "2026-12-22T05:30:00.000Z", desks: [{ desk_id: "issue-1", stage: "REVIEW_R2" }], office_config: { active_models: ["ok-model"] } });
});
test("tells private text from ordinary text", () => {
  for (const s of ["100.64.0.1", "fe80::1:2:3", "+1 (312) 555-0147", "312-555-0147", "a@b.co", "x.ts.net", "ghp_abcdefghijklmnop", "cat /opt/x", "API_KEY=1", "eyJhbGciOiJIUzI1NiJ9"]) assert.ok(leaks(s), s);
  for (const s of ["Running the tests for #19", "[M1] Implement Rust Tor v3 onion dialer/listener (pu-net)", "[M0] Build BLAKE3 content-addressed safetensors shard splitter", "deepseek-v4-1-flash-1214-uncensored", "Rust supervisor <-> Python/PyTorch worker IPC", "Write/read path at 10:30"]) assert.ok(!leaks(s), s);
});

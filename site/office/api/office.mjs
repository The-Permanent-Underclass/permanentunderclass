// The office feed. The collector POSTs a snapshot; every visitor GETs the same cached copy.
// The collector already redacts. This file does it again from scratch: only the fields named here can ever be stored or served.
import { createHash, timingSafeEqual } from "node:crypto";

const MAX_BODY = 1_000_000, MEMO_MS = 2000;
const store = () => ({ url: process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL, token: process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN });

// ---------- Allowlist
const LEAKS = [
  /\b\d{1,3}(\.\d{1,3}){3}\b/, /\b[0-9a-f]{1,4}(:[0-9a-f]{0,4}){3,}\b/i, // addresses
  /\+\d[\d\s().-]{7,}/, /\(?\b\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b/, // phone numbers
  /[\w.+-]+@[\w-]+\.\w+/, /\.ts\.net\b/i, // email, tailnet names
  /\b(sk|pk|rk|gh[a-z]|github_pat|glpat|xox[a-z]|hf|AKIA|ASIA|AIza|Bearer|eyJ)[-_ ]?[A-Za-z0-9_-]{12,}/, /PRIVATE KEY/, // credentials
  /(^|[\s"'(=])(~|\/(home|opt|root|workspace|etc|var|usr|srv|mnt|tmp|proc))\//, /\b\w*(TOKEN|SECRET|PASSWORD|API_?KEY)\w*\s*[=:]/i, // paths, settings
];
export const leaks = s => LEAKS.some(r => r.test(s));
const text = max => v => { if (typeof v !== "string") return; const s = v.replace(/[\u0000-\u001f\u007f\u200b-\u200f\u2028-\u202e\u2066-\u2069]/g, " ").trim().slice(0, max); return s && !leaks(s) ? s : undefined; };
const match = re => v => typeof v === "string" && re.test(v) && !leaks(v) ? v : undefined;
const oneOf = (...all) => v => all.includes(v) ? v : undefined;
const count = v => Number.isFinite(v) && v >= 0 && v < 1e13 ? Math.round(v) : undefined;
const time = v => typeof v === "string" && /^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|[+-]\d\d:\d\d)$/.test(v) && !isNaN(Date.parse(v)) ? new Date(v).toISOString() : undefined;
const id = match(/^[A-Za-z0-9][\w.-]{0,63}$/), slug = match(/^[a-z][a-z0-9-]{0,31}$/), model = match(/^[A-Za-z0-9][\w.:/-]{0,79}$/);
const github = match(/^https:\/\/github\.com\/[A-Za-z0-9-]{1,39}(\/[\w.-]+){0,4}(\?[\w=%+&:-]*)?$/);
const list = (max, of) => v => Array.isArray(v) ? v.slice(0, max).map(of).filter(x => x !== undefined) : [];
const shape = (fields, ...required) => v => {
  if (!v || typeof v !== "object" || Array.isArray(v)) return;
  const out = {};
  for (const [k, clean] of Object.entries(fields)) { if (!Object.hasOwn(v, k)) continue; const c = clean(v[k]); if (c !== undefined) out[k] = c; }
  return required.every(k => k in out) ? out : undefined;
};

const KIND = oneOf("orchestrator", "ai_author", "ai_reviewer", "ai_redteam", "ai_docs", "ai_researcher", "human_contributor");
const STATE = oneOf("idle", "waiting", "thinking", "coding", "testing", "reviewing", "redteaming", "merging", "communicating", "paused");
const actor = shape({
  actor_id: id, kind: KIND, label: text(40), model_badge: model, avatar_theme: slug, host_label: slug, state: STATE, home_zone: slug, zone: slug,
  current_target_desk: id, action_summary: text(90), tokens_used_total: count, updated_at: time,
}, "actor_id", "kind", "label");
const desk = shape({
  desk_id: id, wing: slug, milestone: text(80), issue_number: count, title: text(140), branch: match(/^[\w./-]{1,100}$/), stage: match(/^[A-Z][A-Z_]{0,30}(_R\d{1,3})?$/), status: match(/^[A-Z][A-Z_]{0,30}$/),
  cycle: count, verdict: oneOf("PASS", "FAIL", "EXPLOITED"), redteam_shields: count, merge_sha: match(/^[0-9a-f]{7,40}$/), github_url: github, public_pr_url: github, updated_at: time,
}, "desk_id");
const event = shape({ id, ts: time, type: slug, actor_id: id, desk_id: id, summary: text(120), github_url: github }, "id", "ts", "type", "summary");
const milestone = shape({ name: text(80), open: count, closed: count, github_url: github }, "name");
export const cleanSnapshot = shape({
  schema_version: oneOf(1), generated_at: time, people_rev: id,
  office_config: shape({
    builder_hosts: list(32, shape({ id: slug, cpu_cores: count, ram_gb: count, ram_avail_gb: count, max_workers: count, hard_cap: count }, "id")),
    research_status: match(/^[A-Z_]{1,24}$/), research_counts: shape({ done: count, open: count, review: count }), active_models: list(32, model),
    milestones: list(24, milestone), redteam_tests: count,
  }),
  desks: list(200, desk), actors: list(400, actor), recent_events: list(40, event),
}, "schema_version", "generated_at", "desks", "actors");
export const cleanPeople = shape({
  generated_at: time, total: count,
  people: list(1500, shape({ actor_id: id, label: match(/^[A-Za-z0-9-]{1,39}$/), state: STATE, district: text(80), action_summary: text(90), github_url: github, updated_at: time }, "actor_id", "label")),
}, "generated_at", "people");

// ---------- Storage: any Redis with an Upstash-style REST endpoint
async function redis(...commands) {
  const { url, token } = store();
  const r = await fetch(`${url}/pipeline`, { method: "POST", headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" }, body: JSON.stringify(commands), signal: AbortSignal.timeout(5000) });
  if (!r.ok) throw new Error(`store answered ${r.status}`);
  const all = await r.json();
  if (all.some(x => x.error)) throw new Error("store refused a command");
  return all.map(x => x.result);
}
const memo = new Map(); // a random query string can dodge the CDN, but not this
async function read(key) {
  const hit = memo.get(key);
  if (hit && Date.now() - hit.at < MEMO_MS) return hit.value;
  const value = redis(["GET", key]).then(r => r[0]);
  memo.set(key, { at: Date.now(), value });
  value.catch(() => memo.delete(key));
  return value;
}

const json = (status, body, headers = {}) => new Response(typeof body === "string" ? body : JSON.stringify(body), { status, headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store", ...headers } });
const digest = s => createHash("sha256").update(s).digest();

export async function GET(request) {
  if (!store().url) return json(503, { error: "not_connected" });
  const people = new URL(request.url).searchParams.get("part") === "people";
  let saved;
  try { saved = await read(people ? "office:people" : "office:snapshot"); } catch (e) { console.error("office read failed:", e.message); return json(502, { error: "store_unavailable" }); }
  if (!saved) return json(503, { error: "not_connected" });
  const etag = `"${digest(saved).toString("hex").slice(0, 20)}"`, cache = { ETag: etag, "Cache-Control": "public, max-age=0, must-revalidate", "Vercel-CDN-Cache-Control": people ? "max-age=30, stale-while-revalidate=120" : "max-age=3, stale-while-revalidate=5" };
  return request.headers.get("if-none-match") === etag ? new Response(null, { status: 304, headers: cache }) : json(200, saved, cache);
}

export async function POST(request) {
  const secret = process.env.OFFICE_INGEST_TOKEN || "", given = (request.headers.get("authorization") || "").replace(/^Bearer /, "");
  if (secret.length < 32 || !timingSafeEqual(digest(secret), digest(given))) return json(401, { error: "unauthorized" });
  if (!store().url) return json(503, { error: "not_connected" });
  if (Number(request.headers.get("content-length")) > MAX_BODY) return json(413, { error: "too_large" });
  const raw = await request.text();
  if (raw.length > MAX_BODY) return json(413, { error: "too_large" });
  let body; try { body = JSON.parse(raw); } catch { return json(400, { error: "invalid_json" }); }
  const snapshot = cleanSnapshot(body?.snapshot), people = body?.people === undefined ? null : cleanPeople(body.people);
  if (!snapshot || people === undefined) return json(422, { error: "invalid_snapshot" });
  snapshot.received_at = new Date().toISOString(); // the page judges freshness by this clock, not the collector's
  const writes = [["SET", "office:snapshot", JSON.stringify(snapshot)]];
  if (people) writes.push(["SET", "office:people", JSON.stringify(people)]);
  try { await redis(...writes); } catch (e) { console.error("office write failed:", e.message); return json(502, { error: "store_unavailable" }); }
  memo.clear();
  return json(200, { ok: true, desks: snapshot.desks.length, actors: snapshot.actors.length });
}

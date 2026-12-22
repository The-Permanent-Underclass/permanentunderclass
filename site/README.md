# Site

Static 6-page website for `permanentunderclass.me` using pure HTML, CSS, and locally hosted IBM Plex Sans fonts (zero JavaScript, zero frameworks).

`site/` is intentionally decoupled from `check.py` so marketing/copy updates never block core engineering CI.

## Build & preview locally

```sh
python site/build.py            # writes site/dist/
python site/build.py --serve    # serves http://127.0.0.1:4173
```

## Deploy

`site/dist/` is disposable and ignored by git. Stage only the contents of `site/dist/` for Vercel deployment and verify headers and redirects before promoting.

## The office page

`/office` shows the agents and contributors at work. It is unlisted: nothing links to it, and it is left out of the sitemap and search engines. It is the one page that makes a network request, and only to its own origin (`/api/office`).

| Part | Where | What it does |
| --- | --- | --- |
| Page | `concepts/welcome/office.{html,css,js}`, `office-feed.js` | Draws the floor from the feed. Add `?demo` for a made-up day, `?crowd=1500` for a load test. |
| Feed API | `office/api/office.mjs` | Vercel Function. Accepts authenticated snapshots, strips every field not on its allowlist, serves one CDN-cached copy to everyone. |
| Collector | `office/collector/collector.py` | Runs next to the agents. Outbound HTTPS only. Sends words from its own source code, never prompts, commands or file contents. |

New models, stages, jobs, builders and contributors appear without code changes. A model's look comes from `LOOKS` in `office.js`; unknown ones get a stable generated look.

```sh
python site/concepts/publish.py && node site/office/dev.mjs   # http://127.0.0.1:4192/office, with a local store
python site/office/test/test_collector.py
node --test site/office/test/api.test.mjs
```

Going live needs a Redis store connected to the Vercel project (`KV_REST_API_URL`, `KV_REST_API_TOKEN`) and one shared secret, `OFFICE_INGEST_TOKEN`, set on both sides. Until data arrives the page says it is a demo.

Install the collector on the orchestrator host as `/opt/office-collector/collector.py` with `office-collector.service` and a filled-in `/etc/office-collector/env` (see `collector.env.example`). Run `collector.py once` first: it prints exactly what would be published and sends nothing.

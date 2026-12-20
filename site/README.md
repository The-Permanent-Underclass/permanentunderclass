# Site

Static build, 6 pages, no framework. `site/pages/<name>.html` is the body; `template.html` is the shell; `build.py` stamps assets by hash and writes `dist/`.

```sh
python site/build.py            # -> site/dist
python site/build.py --serve    # -> http://127.0.0.1:4173
python check.py                 # includes tests/test_site.py
```

Edit `pages/*.html`, `assets/style.css`, `assets/example.js`, or `PAGES` in `build.py` for titles + meta. Keep `example.js` in lockstep with [walkthrough.py](../experiments/walkthrough.py): same inputs, same three outcomes, same refusal.

## Rules the test enforces

- one `<h1>` per page, ids unique, every internal `/route#frag` resolves
- `script` only on `/research`; no `img`, `form`, `iframe`, `canvas`
- assets are local, hash-versioned, and nothing but `dist/` ships
- `index.html` contains the CHARTER mission line verbatim
- retired routes stay in `vercel.json` redirects

Copy: technical first, no marketing adjectives, numbers in the prose. Same voice rules as the md ([AGENTS](../AGENTS.md#writing)).

## Deploy

`dist/` is disposable. Stage *only* its contents into a fresh `site/` dir under an empty release root (the existing Vercel project for permanentunderclass.me expects that layout). Check the staged hashes, headers, redirects, then promote the same build. Check apex + www. Rollback = previous deployment.

[Front page](pages/index.html) · [Privacy page](pages/privacy.html) · [How it works](pages/how-it-works.html)

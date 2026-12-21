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

# Public website

The [public site](https://permanentunderclass.me/) explains the mission and lets people try the three public examples. It uses the original IBM Plex Sans files and [font license](assets/fonts/LICENSE.txt). The only graphic is the existing favicon.

## Make a change

- Edit one page in [pages](pages/index.html), the shared [template](template.html) or the [styles](assets/style.css).
- Edit the [browser example](assets/example.js) alongside the [Python walkthrough](../experiments/walkthrough.py). Keep the two calculations and refusal cases aligned.
- Use public, synthetic inputs. No tracking, hosted fonts, third-party scripts, prompt forms, internal links to private research or unverified claims about a running network.

From the repository root, use Python 3.9 or newer with no extra packages.

```sh
python check.py
python site/build.py --serve
```

Open `http://127.0.0.1:4173/`. Run `python site/build.py` again after an edit and refresh. The local preview serves only built files. Redirects for retired addresses are configured in [vercel.json](vercel.json) and tested on the staged deployment.

Check narrow and wide views, keyboard navigation, each track with all three outcomes and the explanations with JavaScript disabled. Links to individual examples use `/research#inference`, `/research#training` and `/research#compute`.

## Publish only the public output

[The builder](build.py) generates a disposable `site/dist/` directory from named inputs. A build is local. A Git push alone does not release this site. Never upload the checkout or a parent directory containing other projects.

For an authorized release, verify the revision and inspect the generated files. Place only the contents of `site/dist/` inside a fresh staging directory named `site/` under an otherwise empty release root. The existing Vercel project for `permanentunderclass.me` expects this layout. Confirm the project and current production deployment before staging. Keep the old deployment available for rollback.

Stage for production without assigning the domain. Verify the staged pages, asset hashes, headers, examples and redirects. Promote the same tested build. Repeat the checks on the apex and www addresses. No changes to repository visibility, domain ownership or access settings are needed.

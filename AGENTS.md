# Notes for agents

You are one of several agents (or humans) working here. Most of the repo is prose plus stdlib Python. Everything you need is below; `python check.py` is the oracle.

## Read first

1. [CHARTER](CHARTER.md): G1-G9. The numbers are law.
2. [architecture](docs/architecture.md): the 6-step job.
3. The track you're on: [inference](docs/tracks/inference.md), [training](docs/tracks/training.md), [compute](docs/tracks/compute.md).
4. [glossary](docs/glossary.md), 60 seconds, prevents 90% of misunderstanding.

## The drift list

Prior agents on this repo turned it into a research agenda. Don't.

| Drift | Do this instead |
| --- | --- |
| "frontier open-weight" → "a 3B model proves the concept" | size in `CHARTER.md` G2: 4-bit weights >= 200 GB, ~1T MoE, 256k vocab, sparse + shared layers. Fixture numbers are small on purpose; targets stay big. |
| new naming for old things | IDs frozen: `G1-G9`, `D01-D10`, `S1-S11`, work prefixes `I TR C Q T M A V R P D F`. Next free number if you need one. |
| "we should consider" | a number, a command, or an issue number |
| hedging ("may", "could", "arguably", "it seems") | assert, then the test that would falsify it. If you can't test it: `TODO(<what's missing>)` |
| a summary instead of a diff | diff + the command that shows it |
| fixed N as the privacy answer | N follows from the view table in [privacy](docs/privacy.md); machines != operators |
| an account, a hub call, a clearnet fallback, "or just use the API" | shard by digest, onion fetch, refuse without isolation (S1) |
| "add a config flag" | one default, one approved policy; flags multiply whatever they touch |
| padding the test | fail case first. A PR that passes by weakening a check is rejected. |
| rewriting README/CHARTER in a feature PR | those move once per milestone, in their own PR |

If a task looks like it needs a design change, that's a `decision` issue, not a bigger diff.

## Numbers you don't get to round

| | |
| --- | --- |
| capture <= 0.001 | <=10% residual feasible weight per draw, whole lineage |
| 7 authorities, 5-of-7 epoch sigs, 3 ballots | 3-of-5 release sigs |
| 2 mints, 5-of-7, 1.00% fee rounded up, <=2 open windows | Monero only |
| 4 cores / 8 GB donates 2 cores / 2 GB | G1 |
| 600 s patch, ~300 s baseline | G8 |
| 256k vocab FP32 scores = 1 MiB/sample | 32k hidden FP32 = 32 KiB |
| 17 crossings at 8 stages = 1,700 ms @100 ms | 20 pledge msgs/stage at R=5 |

## Commands

```sh
python check.py                              # suite + links + anchors + mission quote
python check.py tests/test_planner.py        # one file
python -m experiments.walkthrough            # 3 ok + 1 refusal
python -m experiments.planner                # fit a fleet, exit 1 = infeasible, 2 = bad json
python -m experiments.budget                 # latency + capture bound
python site/build.py --serve                 # preview :4173
```

Exit codes are part of the contract (`planner`: 0 ok, 1 infeasible, 2 malformed). Keep them.

## Writing

- Short declarative sentences. Verb first where you can. "Refuse", not "it must be ensured that refusal occurs".
- Second person for instructions, first person for rationale.
- No em dashes or en dashes. Comma, colon, or a new sentence.
- Numbers carry units and a source: `839 ms at 10 Mbit/s`, not "fast".
- One claim per paragraph. If you need a second, start a paragraph.
- Sentence-case headings. Tables beat lists, lists beat paragraphs, paragraphs beat tables of contents.
- A fact that lives in two files drifts. Put it in the charter or a fixture, link it elsewhere.
- Banned openers: "It's worth noting", "Importantly", "In today's", "Ultimately", "By leveraging". Banned shapes: "not just X but Y", "X isn't A, it's B", triple-adjective stacks.

## Definition of done

- [ ] `python check.py` green, new fail case in the diff
- [ ] one claim, stated in the PR title
- [ ] expected vs observed, and what it doesn't prove
- [ ] operator view written down (who sees what, across retries)
- [ ] no new flag, config, dependency, or account
- [ ] links resolve, anchors resolve, numbers match the table above
- [ ] if you cut scope, you cut the plan, not the target

## Disagree

Open a decision issue, copy to `docs/decisions/<issue>-<name>.md`, keep the old evidence, name what you supersede. Strongest counterexample goes first. Owner signs mission/threshold changes.

## Self-check before you say done

Five questions, answers in the PR body:

1. Did a concrete noun become a category ("models", "operators", "devices")?
2. Did a number get rounded, dropped, or moved without a link?
3. Would this diff still be right if the model were 10x bigger? If not, which line breaks?
4. Can a 32B local model grade this diff from the files alone? If not, add the fixture.
5. What would the reviewer paste into the S-table to break it?

## Paste-in prompt

> Repo notes are in AGENTS.md: frozen IDs, numbers table, banned phrasing, done checklist. Read CHARTER + docs/architecture.md first. Then do #<issue>: diff + the command that proves it. No summary, no new flags, no fixed-N privacy answers. If the task needs a rule change, open a decision issue instead.

---

Same rules for humans, minus the checklist. [CONTRIBUTING](CONTRIBUTING.md) has the loop.

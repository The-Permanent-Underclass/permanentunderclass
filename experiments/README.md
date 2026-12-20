# Offline experiments

Start at the repository root with an unmodified checkout and Python 3.9 or newer. On Windows substitute `py -3` if needed. No virtual environment or package installation is required.

```sh
python check.py
python -m experiments.walkthrough
python -m experiments.budget
python -m experiments.planner
```

These are deterministic calculations. They send no traffic and load no model. Use a separate path under the ignored `local/` directory for your own inputs. Do not put participant identities or real routes in them.

Both calculators use the same [fixture reader](fixtures.py). Use local UTF-8 JSON up to 128 KiB with unique keys. Each experiment must also validate its own fields, types and limits.

The calculators now live here. The previous root commands `python budget.py` and `python planner.py` are replaced by the module commands above.

## What is a checked step?

[The walkthrough](walkthrough.py) uses fixed public inputs and known answers in one process. Run the first check with `python check.py tests/test_walkthrough.py`.

| Track | Control | Result |
| --- | --- | --- |
| [Inference](../docs/tracks/inference.md) | Reassemble two score ranges in planned order | First maximum at index 2 |
| [Training](../docs/tracks/training.md) | Check two gradients and apply one update | Weight 1 becomes 2 |
| [Compute](../docs/tracks/compute.md) | Check two partial sums | Total 8 |
| Failure | Leave one assignment out | Refuse the result |

This example has no cryptography, separate operators, durable state or transport. The actors are labels in a teaching example. No operator threshold is known. All three tracks share the [privacy requirement](../docs/privacy.md).

## Can the model fit?

`python -m experiments.planner experiments/placement.json` enumerates legal cuts in a synthetic eight-layer model. Each copy reserves the sum of its weights, key/value cache at a fixed context length and a fixed workspace. A larger application must also reserve guest and runtime overhead. Subtract other commitments from available capacity first.

| Input | Meaning |
| --- | --- |
| `layer_mib`, `allowed_cuts`, `max_layers` | Ordered weight sizes, sorted legal interior boundaries and mandatory layer cap. A cut at 2 ends the first span before layer 2. |
| `workspace_mib`, `kv_mib_per_layer` | Fixed per-copy overhead and per-layer cache in MiB. |
| `replicas`, `spares_per_stage` | Active copies and dedicated spare machines for this memory exercise. Neither value is a draw budget. |
| `fleet` | Histogram of available MiB and distinct machine counts. No IDs, location, rank or runtime telemetry. |

The example needs four machines per stage. Each four-layer span needs 4,864 MiB, but only four machines can fit one. Two such spans would need eight large machines. The smallest feasible layout uses `[0,2)`, `[2,4)` and `[4,8)` on twelve machines including spares. None of its spans fits the reference small volunteer. That is a reason to test row assignments.

**Try a falsification.** Reduce the smaller machine count from eight to seven in a copy. Expect exit 1 for infeasible placement. Restoring eight and raising the large count to eight admits two stages. Exit 2 means malformed input. The search considers at most 16 candidate cuts. “Infeasible” applies only to supplied candidates and memory limits. A fit proves nothing about arithmetic compatibility, independent ownership, eligibility, topology or speed.

## Can the route meet its time and risk budgets?

`python -m experiments.budget experiments/routes.json` reproduces the earlier [replicated-stage schedule](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/inference.md#decode-step-latency). Inputs are integers. `one_way_ms` is one sequential crossing. Use one-way delay here. `compute_ms` is the total serial compute cost per step. `accepted_tenths` is the average number of accepted tokens per step times ten. For example, 25 represents 2.5.

For S stages and delay d, one client send, S pledge exchanges and S onward sends including the final return take `(1 + 2S) × d`. Add compute once. Divide the accepted tokens by the elapsed seconds. Parallel fanout, equal delay, adequate bandwidth, timely installation and no failures are optimistic assumptions. In reality more replicas and wider drafts can increase step cost.

For uniform replica count R and lifetime draws D per stage, the [archived whole-stage bound](https://github.com/ethan03805/permanentunderclass/blob/a4ac5c616e894c22d49f1295f2996bee177bab41/site/content/technical/anonymity.md) reduces to `min(1, S × choose(D,R) × 0.1^R)`. Count every possible R-member subset drawn during the conversation. A fixed coalition must control at most 10% of the remaining feasible weight at each draw. The arithmetic never establishes this premise. It cannot certify grouped CPU/GPU execution, independent operators or prompt privacy.

| Eight stages at 100 ms per crossing | Conditional upper bound | Interpretation |
| --- | ---: | --- |
| Three replicas, three draws | 0.008 | Published timing illustration exceeds the target. |
| Five replicas, six draws | 0.00048 | Inside the arithmetic limit if the assumptions hold. |
| Five replicas, ten draws | 0.02016 | More chances to replace workers exceed the limit. |

At 350 ms of compute the example takes 2.05 seconds per step. Even free computation leaves 1.70 seconds. Four accepted tokens per step at unchanged cost would take 512.5 seconds for 1,000 tokens, leaving 87.5 seconds for everything else in a ten-minute task. This is a sensitivity test. No four-token acceptance rate has been measured here.

**Try a falsification.** For a measured task with N generated tokens, fixed overhead H seconds and an optimistic maximum of A accepted tokens per step, compute `H + ceil(N / A) × transport_seconds` using a justified lower bound for transport. If this exceeds 600 seconds, that schedule cannot meet the target under those assumptions. Do not substitute a median for a guaranteed lower bound. Account for each turn separately when prompt and tool boundaries force extra steps.

## What to record

Use the [result template](result-template.md). Label work as calculation, synthetic fixture, single-host test, dedicated-network measurement or public field trial. Record mixed scopes separately. A result that rules out a configuration is useful. The [next trial](transport.md) replaces assumed costs with observations.

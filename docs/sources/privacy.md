# Protected arithmetic candidates

Q2 in one table. All unapproved. Public fixtures + established libraries.

| Route | Good question | Why it's not shipped |
| --- | --- | --- |
| split layers/rows | fits + fast? | ids decode; [acts](https://arxiv.org/abs/2503.09022) + [grads](https://arxiv.org/abs/1906.08935) leak |
| MPC (3PC/secret share) | can 3 boxes hide the prompt from any 1? | [models differ](https://csrc.nist.gov/projects/pec/pec-tools): pin threshold, roles, active-failure + retry history maps to operators |
| client holds a share | remote rarely sees a full set? | client mem/net: measure rounds + preprocess; [MP-SPDZ](https://mp-spdz.readthedocs.io/en/latest/readme.html) configs differ |
| HE / encrypted eval | only client decrypts? | computational not perfect; exact rounding + active cheat still needs check; [OpenFHE assumptions](https://openfhe-development.readthedocs.io/en/latest/sphinx_rsts/intro/security.html) |

## Scale anchors

- [PUMA T6](https://arxiv.org/pdf/2307.12533v3#page=9): LLaMA-7B, 8 in / 1 out token: 200.473 s, 1.794 GB, 3x128 threads, 1 TB RAM each, 1 curious party.
- [Sylph T1](https://arxiv.org/html/2601.18511v2): Llama-3-8B prefill 128 enc tokens 20 s, 18 s per out token, 8x RTX PRO 6000, approx nonlinear.

Different trust, model, hw. Neither is our ceiling.

## First comparison

One op: fixed-shape matmul -> nonlinear -> cache write. Freeze expected before running. Report bytes, rounds, setup, peak RSS both sides, error, recovery, full remote view, checker view separately. Three rows: local control / readable control (must fail G9) / candidate. Infeasible is a valid result; don't soften the target to make a table.

[Privacy spec](../privacy.md) · [Decisions](../decisions.md#open-blockers) · [Q1/Q2 issues](https://github.com/ethan03805/permanentunderclass-network/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22+label%3Aprivacy)

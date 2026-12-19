# Candidate approaches to private work

The [operator rule](../privacy.md) determines which evidence matters. All backends remain unapproved. Test only public fixtures and established libraries under documented assumptions.

| Approach | Useful question | Why release remains blocked |
| --- | --- | --- |
| Split layers or rows | Can ordinary machines hold and execute the work? | Token IDs can be decoded. Even [intermediate activations](https://arxiv.org/abs/2503.09022) and [training gradients](https://arxiv.org/abs/1906.08935) can expose inputs. |
| Secure multiparty computation | Can an established protocol hide inputs from one operator with a specified set of roles? | [Security models differ](https://csrc.nist.gov/projects/pec/pec-tools). Pin the corruption threshold, allowed roles and behavior under active failure. A coalition limit on parties needs a defensible mapping to real operators, including retries. |
| Requester participates in protected computation | Can the requester retain a necessary secret, so remote parties never receive a complete set of pieces? | The requester has finite memory and bandwidth. Measure its online rounds and preprocessing. [MP-SPDZ](https://mp-spdz.readthedocs.io/en/latest/readme.html) offers several benchmark configurations with different assumptions. None automatically proves the full application safe. |
| Computation on encrypted data | Could clients keep the only decryption keys and obtain a checked result? | [Homomorphic evaluation](https://csrc.nist.gov/projects/pec/fhe) can support this experiment. Computational privacy is weaker than the proposed perfect-privacy target. Correctness, metadata, exact arithmetic and active manipulation still require review. [OpenFHE states its security assumptions](https://openfhe-development.readthedocs.io/en/latest/sphinx_rsts/intro/security.html). |

## Calibrate expectations

- [PUMA, table 6 and threat model](https://arxiv.org/pdf/2307.12533v3#page=9) reports a LLaMA-7B case with eight input tokens and one output token taking 200.473 seconds and 1.794 GB of communication. The three servers each had 128 threads and 1 TB of RAM. The paper assumes at most one protocol-following curious party.
- [Sylph, table I](https://arxiv.org/html/2601.18511v2) reports 20 seconds for Llama-3-8B prefill on 128 encrypted input tokens and 18 seconds per output token on eight RTX PRO 6000 GPUs. The implementation approximates nonlinear operations.

These results use different trust, model and hardware assumptions. Neither measures our proposed system or sets a universal speed limit.

## First comparison

Use one public, fixed-shape operation, one nonlinear step and one state update. Fix the expected numerical behavior before testing. Record bytes, rounds, total setup, peak memory on both sides, errors, recovery and the complete remote view. Check verifier visibility separately. Include a fully local control, a readable control that must fail privacy review, and a tested refusal when no qualifying design exists. Report infeasibility rather than silently changing the privacy target.

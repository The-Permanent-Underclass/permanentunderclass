# How Permanent Underclass would work

Imagine asking for help with code on a laptop that cannot hold the model. Other people have spare memory and CPU time. The hard part is letting them do useful work without giving any one of them your prompt or trusting their answer.

**Today a real request stops on the laptop.** We can demonstrate how to split and check public examples. We cannot yet establish the privacy or independent ownership required to send someone’s work away.

## One job, from start to finish

```mermaid
flowchart TD
    A["Client plans locally"] --> B{"Privacy checks pass?"}
    B -->|No or unknown| C["Stop before contact"]
    B -->|Yes| D["Send protected pieces over Tor"]
    D --> E["Workers compute"]
    D --> F["Independent checkers replay"]
    E --> G{"All work verified?"}
    F --> G
    G -->|No| H["Discard the attempt"]
    H -->|Safe retry| B
    H -->|No safe retry| I["Keep last accepted state"]
    G -->|Yes| J["Client records the decision"]
    J --> K["Return result and settle"]

    classDef gate fill:#e6efff,stroke:#345f9d,color:#142e56
    classDef stop fill:#ffede4,stroke:#b85b2a,color:#732d11
    classDef accept fill:#dcf5ea,stroke:#297657,color:#104734
    class B,G gate
    class C,I stop
    class J,K accept
```

1. **Plan the work.** A public plan describes the model or operation, the pieces it needs and how to check them. It contains no request or chosen people. A directory certifies eligibility. The client chooses the participants.
2. **Protect the input.** The client must establish that no single operator can run the whole job or recover the prompt, even across multiple roles and attempts. A node is a machine. An operator is whoever controls it. [The minimum safe number of operators is unknown](privacy.md).
3. **Compute and check.** Each worker gets only its permitted piece. Independent checkers derive what should have been done and repeat it without seeing private data. All connections between machines use Tor. A missing piece stops dependent work.
4. **Commit once.** The client checks the evidence and saves its decision before showing a result or signing for work. A failure can trigger a bounded retry from the last accepted state. The client must recheck privacy at each turn or retry, even with the same people.

## What changes with the job?

| | Inference | Training | Compute |
| --- | --- | --- | --- |
| User asks | What comes next? | How should the model change? | What is the result of this operation? |
| A piece might be | A few rows of a model calculation | A contribution to one update | A range of numbers to sum |
| Commit means | Keep the chosen token and model state | Advance one model version exactly once | Return one checked result |
| First experiment | [Six scores](tracks/inference.md) | [One weight](tracks/training.md) | [Two partial sums](tracks/compute.md) |

Run `python -m experiments.walkthrough` from the root. All three examples use fixed public numbers. No data leaves the process. Checking a known answer illustrates one rule. It cannot demonstrate independent ownership or confidentiality.

## What we take from existing projects

| Project | Idea to keep | Boundary we draw |
| --- | --- | --- |
| [EXO](sources/exo.md) | Fit pieces to available memory and carry the exact state required between layers. | Its normal request distribution gives participating machines the prompt. Keep its discovery and request path out. |
| [Petals](sources/petals.md) | Balance consecutive layers, reserve cache space and recover lost work. | Use capacity estimates offline. Public discovery and fastest-peer selection conflict with the anonymity policy. |
| [dfin](sources/dfin.md) | Test small Rust adapters for layer execution, authenticated onion connections and cancellation. | Direct routes, readable relays and one trusted hub are excluded. Moving just the first and last layers to the client is insufficient. |
| [Earlier Permanent Underclass](sources/project.md) | Verified model pieces, independent replay, limited spending and recovery. | Readable inputs are public-test controls. Historical security calculations do not prove the new design. |

## What is settled?

The [charter](../CHARTER.md) fixes the goals. The [contracts](contracts.md) separate planning, route admission, computation, verification, client decisions and payment. Each can be tested independently. No remote role can approve its own work or override admission.

The [open questions](decisions.md) include protected computation, anonymous evidence of independent control, exact verification at consumer scale and useful speed. The [roadmap](roadmap.md) lets people work on those questions in parallel.

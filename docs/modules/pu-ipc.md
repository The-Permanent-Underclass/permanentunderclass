# pu-ipc: run one transformer across two isolated workers

[Run the example](#4-quick-start-and-real-usage) · [Read a frame](#local-wire-format) · [Diagnose a failure](#errors-receipts-and-exit-status) · [Run the tests](#6-file-and-test-map)

## 1. Plain-English overview

Imagine two people finishing a calculation in sequence. The first has instructions for steps 1 and 2. The second has steps 3 and 4. Each keeps a notebook so they don't have to redo yesterday's work. A coordinator passes the intermediate numbers between them and checks the page numbers. If the first person turns the page and the second disappears, the coordinator must not hand back a half-finished answer.

That is the problem **inter-process communication (IPC)** solves here. A language model turns small pieces of text (**tokens**) into numbers, transforms those numbers through a series of **layers**, then scores possible next tokens. Permanent Underclass needs to split the layers without giving each worker the whole model, access to the network, or permission to run code supplied with a job.

Issue #18 implements the [M0 worker split](../../ROADMAP.md) **on one Linux machine**. `pu-ipc` names this boundary, not a Cargo package. The Rust binary is `pu-supervisor`; the Python entry point is `python.pu_worker.SplitModel`. Two separate CPU workers run real PyTorch layers. The client gets either a complete result or an error. It never gets just the first worker's answer.

## 2. Where it fits in the system

```text
                     One host, four processes

 Local application + SplitModel (Python)
 text -> tokenizer -> token IDs -> embedding       final norm -> scores -> next token
                                      |                ^
                           stdin pipe |                | stdout pipe
                                      v                |
 manifest.json + config.json ---> pu-supervisor (Rust) <--- local shard store
                                  |     ^           |     ^
                         1. send  |     | 2. return |     | 4. return
                                  |     |   3. send |     |
                                  v     |           v     |
                            Worker A (Python)   Worker B (Python)
                            layers [0, k)       layers [k, L)
                            own cache           own cache
                            own Unix socket     own Unix socket
```

`L` is the layer count. The **cut** `k` is the first layer assigned to B. With `L = 4` and `k = 2`, A runs layers 0 and 1; B runs 2 and 3. Each group of layers is a **stage**. The workers never talk directly. Rust checks A's result before passing it to B and checks B's result before returning it to the client.

Only intermediate arrays (**hidden states**), positions, cache markers and control data cross the worker channels. The client keeps the tokenizer, input lookup table, final normalization, vocabulary projection and sampling. A worker sees numbers derived from the prompt. **This is Tier 0, not confidential execution.** Those numbers can reveal content.

In the [node architecture](../../ARCHITECTURE.md), peer traffic belongs to the Rust transport plane. This program neither listens for peers nor opens a Tor route. It uses [pu-shards](pu-shards.md) for weights, [pu-proto](pu-proto.md) for frames and [pu-sandbox](pu-sandbox.md) for process isolation. It does not implement network retries, a durable commit journal or [training](../TRAINING.md).

## 3. How it works

### From a store to two ready workers

`SplitModel` starts the binary with six **positional** arguments. This is a private pipe interface, not an interactive prompt:

```text
pu-supervisor MANIFEST CONFIG CUT PYTHON WORKER_PACKAGE SITE_PACKAGES
```

The client supplies absolute manifest and config paths, the decimal cut, `sys.executable`, the directory containing `worker.py` and `sysconfig.get_path('purelib')`. The three runtime paths are trusted local choices, never fields in a request.

The **store** holds files of model parameters (weight shards) and a packing list (`manifest.json`). The original Hugging Face (HF) configuration tells the workers how to use those numbers.

1. **Check the plan.** `Plan::prepare` reads the manifest and a regular HF `config.json` of at most 16 MiB. The BLAKE3 fingerprint of the exact config bytes must match `config_digest`. Even adding a space changes the digest. Rust cross-checks dimensions, cache layout, tying and expert settings. Both ranges must be nonempty, `k` must be in `legal_cut_indices`, and no shard may straddle the cut. Several whole shards can belong to one stage.
2. **Verify what will actually be read.** Rust creates a private `0700` temporary directory with separate `a`, `b` and `client` trees. It copies regular files of the declared sizes, including each chunk index (`32 × n_chunks` bytes), marks the copies read-only and calls `verify_shard_entry` on the copies. All three trees pass verification before either worker starts. Allow temporary disk space for a copy of the store's shards and indexes.
3. **Describe each stage.** A `Stage` holds its root, layer range, 16-byte commitment and memory charges. Its `stage.json` gives the worker a model ID, stage ID, range, read-only shard paths, resolved decoder settings, dimensions and storage/state accounting. It does not pass the full HF configuration or import model code.
4. **Launch and load.** `Supervisor` starts two `SandboxedWorker`s. Each gets a separate `AF_UNIX` socketpair, with the worker end on file descriptor 0 for both reads and writes. Rust sends `LoadStage` with the first 16 bytes of BLAKE3 over that worker's `stage.json`. `Worker.dispatch` checks the digest, constructs `DecoderStage` and echoes the commitment. A second load is invalid.
5. **Announce readiness.** Only after both echoes match does Rust write one JSON line to stdout. Keys: `pids`, `shared`, `width`, `layers`, `heads`, `hidden_size`, `vocab`, `tied`, `eps`. The client reads up to 1 MiB for this line and loads its own verified `model.embed_tokens.weight`, `model.norm.weight` and `lm_head.weight`. If embeddings are tied and the head is absent, it reuses the embedding matrix. Subsequent messages are binary.

### What the workers compute

The executable subset is causal `llama` or `qwen2` with SiLU, full attention, positive finite RMSNorm epsilon, even nonzero head dimension, and a positive query-head count divisible by the positive key/value-head count. If supplied, layer labels must be `full_attention`, `attention`, `gqa` or `mha`.

- **Causality:** A position may see itself and earlier positions, never the future. This makes cached rows reusable. Missing `is_causal` defaults to `true`; an explicit value must be Boolean `true`, including inside `text_config`.
- **Position encoding:** Rust resolves `rope_parameters` and `rope_scaling` independently against `rope_theta` (default `10000`). Only default rotary position encoding (RoPE) is supported. Conflicting declarations, inconsistent nested settings, unsupported scaling and bases outside the positive normal FP32 range fail admission. Only the resolved base reaches the stage.
- **Weights:** `read_weights` opens `.safetensors` with `safe_open` on CPU. `take_weight` consumes named tensors of the required shape and converts FP32, BF16 or FP16 to FP32. Missing, duplicate or leftover weights fail loading. The stage checks stored tensor bytes against `storage_bytes` and requires `0 <= active_vram_bytes <= storage_bytes`. This accounting does not enable GPU execution.
- **Block weights:** With a companion `<weight_name>_scale`, `expand_mx` expands row-wise MXFP4 (E2M1, low nibble first) or MXFP8 (E4M3). Each group of up to 32 columns has one E8M0 byte `s` multiplying values by `2^(s-127)`; `255` is invalid. A 33-column FP4 row needs 17 packed bytes and 2 scale bytes.

For each `DecoderLayer`, RMSNorm rescales the input by `weight / sqrt(mean(x²) + eps)`. Linear projections form queries, keys and values, with optional projection biases. RoPE rotates queries and keys by position. The layer appends keys and values to its **KV cache** (the notebook), then runs scaled dot-product attention over the visible prefix. Equal head counts give multi-head attention (MHA); grouped-query attention (GQA) shares KV heads across queries.

The layer adds the projected attention result to the input, normalizes again and adds a feed-forward result. `SwiGLU` computes `down(silu(gate(x)) * up(x))`. If `mlp.gate.weight` exists, `RoutedMLP` instead selects the highest-scoring `top_k` experts per token, applies softmax over those scores and sums the weighted SwiGLU outputs. `1 <= top_k <= min(expert_count, 32)`. Routing stays inside the stage.

**Layout support is broader than kernel support.** The wire width is `hidden_size × state_width_multiplier`. `StateLayout` can size growing FP32 rows and fixed recurrent bytes separately. This decoder requires width equal to `hidden_size` and a per-layer KV shape of `[2, kv_heads, head_dim]`. It rejects recurrent state, MLA, attention-residual blocks, sliding/sparse windows and Engram storage rather than substituting ordinary attention.

### One session, one request at a time

`Attempt` owns at most one live `Reservation`. Rust records the last acknowledged cursor for **each** stage because A can be ahead of B during a failure. The **cursor** is the number of input positions already processed, not the number of tokens sampled.

```text
ready  -- reserve ------------> active (pos = 0)
active -- forward(T) ---------> active (pos += T)
active -- rewind(new_pos) ----> active (pos = new_pos, generation += 1)
active -- free ---------------> ready  (workers stay loaded)

Any uncertain or partial transition --> close assignment and reap both workers
```

| Public Python call | Effect |
| --- | --- |
| `SplitModel(manifest, config, split, *, supervisor='pu-supervisor', timeout_ms=10000)` | Start one assignment. `split` must be a Python `int` satisfying `0 < split < 2³²`, not a Boolean, float or string. Use `with` to guarantee cleanup. |
| `reserve(max_tokens, batch_size=1, *, nonce=None, attempt_id=1, generation=0)` | Reserve the **total** input length per batch item, including prompt and later inputs. Default nonce: 16 random bytes. Explicit nonce: 16-byte `bytes`; attempt: `u64`; generation: `u32`. |
| `forward(token_ids)` | Accept a nonempty CPU strided `int32` or `int64` tensor `[batch, T]`, with reserved batch size and IDs in `[0, vocab)`. Non-contiguous views are valid. Return FP32 logits (vocabulary scores) `[batch, T, vocab]`, even inside CPU autocast. |
| `rewind(new_pos)` | Set the logical end to `0 <= new_pos <= pos`. No KV rows are copied. Increment generation even when the position is unchanged. |
| `free()` | Drop the session's KV and anchor history. Keep both workers available for another reservation. Requires a live session. |
| `generate(text, tokenizer, count, *, seed=None)` | From idle, encode locally, reserve prompt length plus `count`, sample exactly `count` times and free in `finally` if still active. Decode only the new IDs. Greedy by default; a seed selects categorical sampling with a local PyTorch generator. Negative count raises `ValueError`. |
| `close()` / context exit | Close the pipes, wait up to 5 seconds for Rust, then kill and wait if needed. Do not reuse the assignment. |

**Prefill** sends several prompt tokens together. For each row the causal mask permits only keys up to that row's position. **Decode** usually sends one selected token; the cached prefix is already available, so no multi-row mask is needed. `LayerState.append` overwrites any discarded tail and exposes only the new prefix. The client applies final RMSNorm and the vocabulary projection locally and checks that the logits are finite before advancing `pos`.

### How rewind rejects old work

Each stage starts with a 32-byte zero **anchor** at cursor 0. For each zero-based position `p`, it records:

```text
anchor[p + 1] = BLAKE3(anchor[p] || LE32(p) || LE32(layer_start) || LE32(layer_end))
```

Rust predicts both chains, sends each worker its own previous anchor and checks the returned one. The client tracks only B's chain. A three-token draft after a six-token prompt advances the cursor from 6 to 9. `rewind(6)` selects the stored anchor at 6 in constant time. The next append on B in the four-layer example hashes `anchor[6]` followed by `(6, 2, 4)` as three little-endian `u32`s.

The discarded request had **the same starting cursor and anchor**. Incrementing `generation` makes it stale. Generation cannot wrap past `2³²-1`. After `free`, Rust and each worker remember the greatest `(generation, attempt_id)` for that nonce. Reuse requires a strictly greater pair, comparing generation first. For example, `(8, 5)` after `(8, 5)` fails; `(8, 6)` or `(9, 0)` succeeds. The channel keeps up to 4,096 distinct nonces. It refuses a 4,097th rather than forgetting old entries.

### Local wire format

This is the [local inference opset](../PROTOCOL.md#local-inference-opset-1), not the entire network protocol. Rust uses `pu_proto::Frame` and `SessionQuota`; Python uses `wire.Frame`, `Meta`, `encode` and `receive`. All integers are little-endian. There are two different numbers to check: the **opcode** says what to do; the **frame kind** says how to read the bytes.

```text
request on either link:  opset:u16 = 1 | opcode:u16 | PU01 frame
worker reply:                                          PU01 frame
client pipe reply:                                     PU01 frame | receipt:3 bytes
PU01 frame:              "PU01":4 | version:u16 = 1 | kind:u16 | payload_len:u32 | payload
```

The 12-byte header's length excludes the header, 4-byte operation prefix and 3-byte receipt. `SessionMeta` is **42 bytes** in order: `nonce[16]`, `attempt_id:u64`, `generation:u32`, `stage_id:u16`, `seq_pos:u32`, `deadline_ms:u64` (absolute Unix milliseconds). The client uses stage 0. Rust sets stage 0 for A and 1 for B. Successful replies echo the request metadata, including the starting cursor and deadline.

| Opcode | PU01 kind and payload | Success |
| --- | --- | --- |
| `2 LoadStage` | `1 Hello`: 16-byte stage commitment | Echo. Supervisor only; forbidden on the client pipe. |
| `3 ReserveKv` | `2 ReserveKv`: metadata + `max_tokens:u32` = 46 bytes. Here `seq_pos` carries **batch size**. | Echo after allocation; cursor starts at 0. |
| `4 StageFwd` (`Forward`) | `3 ForwardReq`: cut below | `4 ForwardResp`: same layout, updated hidden states and anchor. |
| `7 RewindKv` | `2 ReserveKv`: 46 bytes. `seq_pos` is the current cursor; `max_tokens` carries the **new cursor**. | Echo the old metadata and target; use the next generation thereafter. |
| `8 FreeSession` | `7 Cancel`: metadata only, 42 bytes | Echo after releasing state. |
| No request opcode | `10 Error`: `code:u16`, 2 bytes | No partial tensor. |

A forward payload has a **171-byte prefix** followed by two row-major arrays. Let `B` be batch size, `T` tokens in this call and `W` boundary width.

| Payload offset | Bytes | Contents |
| ---: | ---: | --- |
| 0 | 42 | Session metadata |
| 42 | 1 | Flags = 0. No logits, expert IDs, router weights or draft mask. |
| 43 | 32 | Stage anchor |
| 75 | 48 | Hidden descriptor: tag 2, FP32, rank 3, `[B,T,W]` |
| 123 | 48 | Position descriptor: tag 3, int32, rank 2, `[B,T]` |
| 171 | `4 × B × T × W` | Finite hidden values |
| After hidden | `4 × B × T` | Consecutive positions `pos` through `pos + T - 1`, repeated per batch item |

Each `TensorDescV1` contains `dtype:u8`, `rank:u8`, 2 zero bytes, four `u32` dimensions (unused axes zero), 16 reserved zero bytes, `data_bytes:u32`, `scale_bytes:u32` (zero here), then CRC32C of the preceding 44 bytes. The checksum covers the **descriptor**, not the tensor data.

**Worked frame:** `[1,6,64]` needs 1,536 hidden bytes and 24 position bytes. Payload = `171 + 1536 + 24 = 1731` bytes. The request is `4 + 12 + 1731 = 1747` bytes, a worker reply is 1,743 bytes and the client reply is 1,746 bytes. The `[1,6,256]` logits occupy 6,144 bytes locally and never travel on either link.

### Memory and time limits

| Check | Limit and reason |
| --- | --- |
| Reservation | Positive `u32` batch and token counts; tokens at most `min(max_position_embeddings, 2³¹-1)`. Each stage must fit **256 MiB** of state. |
| Forward payload | `171 + 4 × B × T × (W + 1) <= 67,108,864` bytes (64 MiB). Rust also limits each worker reply to the expected payload size. |
| Attention workspace | `B × heads × T × (pos + T) <= 2²⁵` scores. A small wire frame can still require a large attention matrix. |
| Client logits | `4 × B × T × vocab <= 268,435,456` bytes (256 MiB). The client checks capacity, cut, scores and logits **before embedding lookup**. Split a long prefill into smaller consecutive calls if the total still fits the reservation. |
| Worker exchange | At most 30,000 ms per exchange, shortened by the remaining request deadline. Loading has no session metadata and gets 30,000 ms. A timer can interrupt a blocked write or partial reply. |
| Worker lifetime | Per worker: 4 GiB address-space/data limit, 60 CPU seconds, 120 seconds wall time, 128 open descriptors and a 64-task budget including the initial process. `free()` does not restart these clocks. |

For capacity `N`, Rust charges each stage `B × (N × row_bytes + fixed_bytes) + 64 × (N + 1)`. It uses the larger of the manifest's per-token charge and the FP32 execution row. The 64 bytes cover **both** anchors, including cursor 0. Each worker independently checks its allocated layer layouts plus `32 × (N + 1)` for its own chain.

For two layers, two KV heads and head dimension 16, the FP32 row is `2 layers × 2 (K,V) × 2 heads × 16 × 4 = 512` bytes. With batch 1 and capacity 14, that is 7,168 bytes of KV per stage, plus 960 bytes of supervisor history for the two chains. This is separate from weight storage and temporary attention memory.

## 4. Quick start and real usage

Use little-endian 64-bit Linux on `x86_64`, `aarch64` or `riscv64`. The sandbox needs Landlock ABI 1+, seccomp user notification, `openat2`, `close_range` and procfs. Use a trusted system CPython with its standard library under `/usr/lib` and a virtual environment with **CPU** PyTorch. Run from the repository root with a current Rust toolchain. For example, on a host with `/usr/bin/python3` and `venv`:

```sh
VENV_ROOT=$(mktemp -d)
/usr/bin/python3 -m venv "$VENV_ROOT/venv"
. "$VENV_ROOT/venv/bin/activate"
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install numpy safetensors blake3 transformers tokenizers pytest
cargo build -p pu-supervisor -p pu-shards
pytest -q python/pu_worker/tests/test_split.py::test_prefill_and_eight_cached_decode_steps
```

The test creates a small Llama locally. No model download or hub credentials are needed. It checks four distinct process IDs and compares **all logits** against Hugging Face recomputing the whole prefix without a cache: absolute error at most `1e-4`, relative tolerance zero, and identical greedy next IDs. It sends six prompt tokens plus eight single-token inputs. Sampling the next ID does not itself consume a cache row.

### Run the split yourself

This example uses the same model dimensions and prompt. The weights are randomly initialized, so the useful result is agreement with the reference, not meaningful prose. It uses Cargo's default `target/debug` directory.

```sh
python - <<'PY'
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from python.pu_worker import AttemptFailed, Rejected, SplitModel

torch.set_num_threads(1)
torch.manual_seed(1729)
bins = Path('target/debug')
config = LlamaConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                     num_attention_heads=4, num_key_value_heads=2, vocab_size=256,
                     max_position_embeddings=128, rms_norm_eps=1e-6,
                     tie_word_embeddings=False, is_causal=True)
with TemporaryDirectory() as tmp, torch.inference_mode():
    hf, store = Path(tmp) / 'hf', Path(tmp) / 'split'
    ref = LlamaForCausalLM(config).eval()
    ref.save_pretrained(hf)
    manifest = store / 'manifest.json'
    run([bins / 'pu-shards', 'split', '--input', hf, '--output', store,
         '--ranges', '0-2,2-4'], check=True)
    run([bins / 'pu-shards', 'verify', '--manifest', manifest], check=True)
    with SplitModel(manifest, hf / 'config.json', 2,
                    supervisor=bins / 'pu-supervisor') as model:
        model.reserve(14)
        prompt = torch.tensor([[1, 103, 29, 87, 2, 61]])
        scores = model.forward(prompt)
        torch.testing.assert_close(scores, ref(prompt, use_cache=False).logits,
                                   rtol=0, atol=1e-4)
        next_id = scores[:, -1].argmax(-1, keepdim=True)
        expected = model.forward(next_id)
        model.rewind(6)
        model.forward(torch.tensor([[4, 9, 17]]))  # provisional draft
        model.rewind(6)
        assert torch.equal(model.forward(next_id), expected)
        try:
            model.rewind(8)  # target exceeds the current cursor, 7
        except AttemptFailed:
            raise  # terminal: the assignment cannot be reused
        except Rejected as error:
            assert error.code == 2 and model.pos == 7
        else:
            raise AssertionError('invalid rewind accepted')
        model.free()
        print(tuple(scores.shape), list(model.last_receipt))
PY
```

The final line is `(1, 6, 256) [0, 3, 2]`: no live session, both workers acknowledged release, two sandboxes still loaded until context exit.

For an existing compatible store, supply its original config and a matching **local** tokenizer. This helper returns the completion only:

```python
from python.pu_worker import SplitModel

def complete(manifest, config, cut, tokenizer, text):
    with SplitModel(manifest, config, cut, supervisor='target/debug/pu-supervisor') as model:
        return model.generate(text, tokenizer, count=8, seed=123)
```

Omit `seed` for greedy selection. `generate(..., count=8)` makes eight sampling decisions: one after prefill and seven after feeding back a sampled ID. Unlike the nine-forward reference test, it does not feed the eighth sampled ID back into the model.

## 5. Security and failure defenses

### Errors, receipts and exit status

**Catch `AttemptFailed` before `Rejected`.** It subclasses `Rejected`, but the recovery actions differ. A plain `Rejected` leaves the cursor unchanged. Correct the input or reduce the request size. An `AttemptFailed` means discard the entire assignment, create a new `SplitModel` and rebuild any needed prefix from trusted client state. No automatic retry occurs.

| Code | Python wire name | Example and outcome |
| ---: | --- | --- |
| 1 | `ERR_UNSUPPORTED_OP` | Unsupported opset, opcode, opcode/kind pair or client `LoadStage`. No operation dispatched. |
| 2 | `ERR_INVALID` | Wrong token type, out-of-vocabulary ID, wrong cut width, nonfinite input, bad positions or rewind past the cursor. |
| 3 | `ERR_STALE` | Missing/duplicate session, wrong identity, generation, cursor, stage or anchor, replay, or deadline already expired at admission. |
| 4 | `ERR_CAP` | Reservation, frame-size precheck, scores, logits, nonce table or generation limit exceeded. |
| 5 | `ERR_ATTEMPT` | Terminal: worker error, death, timeout in flight, dishonest response or uncertain local transition. Python also reports 5 for failed readiness or a failed post-acknowledgement update. |

A worker `Error` during an exchange is terminal to the supervisor, even if that worker reports code 2. A may already have advanced. Rust tries `FreeSession` at each stage's last acknowledged cursor with a fresh 500 ms deadline per stage, then shuts down both process groups before sending code 5. If the **client** fails after Rust acknowledged a transition, the client closes the pipes instead of pretending the operation was rejected.

Every binary client reply ends with three `u8` values, exposed as `last_receipt`: `[active_sessions, free_acks, reservations]`. The mask sets bit 0 for A (value `1`) and bit 1 for B (value `2`) only after validated free echoes. A new accepted reserve resets it. `reservations` counts sandbox workers, not KV sessions.

- `[1, 0, 2]`: active session, two workers. This can remain the **last receipt** after a later client-side projection failure; `close()` resets the live counters to zero.
- `[0, 3, 2]`: normal `free()`. Both workers remain reusable.
- `[0, 1, 0]`: only A acknowledged cleanup, for example after B was killed. `[0, 2, 0]` is the converse. `[0, 3, 0]` is possible if both workers could acknowledge an abort.

**Process status is not the RPC result.** Normal input closure and a successfully reported terminal code 5 both exit `0`. A launch/admission failure or unreadable PU01 frame after the operation prefix exits `1` with `ERR_SUPERVISOR` on stderr. Failed startup produces no readiness line; a malformed frame can end the stream without an error reply. Unsupported targets exit `1` with `ERR_UNSUPPORTED_PLATFORM: no worker sandbox for this target` before reading arguments, opening weights or starting Python.

### What the permanent red-team tests prove

The [invariants](../../INVARIANTS.md) and [negative security suite](../../SECURITY.md) define the wider guarantees. The Rust `rt18_*` tests use a scripted worker to control exactly how it misbehaves. Python tests exercise the wire reader, worker dispatcher and real sandboxed model. Together they cover these local failure paths:

| Boundary | Fault injected and observed result |
| --- | --- |
| `INV-7` / `S2` — bounded reads | Oversize headers including `0xffffffff`, wrong fixed lengths, every truncated prefix of a sample forward, malformed dimensions and damaged descriptors fail without accepting partial tensors. The Python reader stops at 12 bytes for header bombs. Rust reaps both workers on a broken client frame. Expanded token views are checked before gathering embeddings. |
| `INV-2`, `INV-7` / `S2` — input files | Traversal, absolute paths, directory/file symlinks, FIFO, missing or short files, one-bit changes to a shard or chunk index, swapped config, noncausal attention and conflicting RoPE never reach readiness. Verification proves agreement with the supplied manifest, **not publisher identity**. Authenticate the manifest separately. |
| `INV-5` / `S3`, `S5` — cache consistency | Wrong positions, optional tensors, stale identities, deadlines and anchors do not advance the session. Replaying a discarded draft fails even at the same cursor. Rewind and re-append match the no-draft result. Both nonce tables reject entry 4,097 without evicting protection. |
| `INV-5`, `INV-7` / `S5`, `S10` — partial work | Fake replies with NaN, bad metadata/anchor, extra bytes, huge length or explicit error abort. A failed B reserve frees A. Real `SIGKILL` of either worker and `SIGSTOP` of B during reserve/rewind return code 5, zero live counters and no remaining worker PIDs. Tests use a 500 ms client timeout and require return in under 4 seconds. |
| `INV-5` / `S3`, `S5` — bad numerical results | NaN in B's down projection or the client's final norm closes the assignment. A finite, correctly shaped but wrong activation is **not** ruled out: anchors bind positions and layer ranges, not tensor contents. Reference tests are not runtime replay verification. |
| `INV-3`, `INV-7` / `S1`, `S10` — worker confinement | The sandbox probe cannot open an Internet socket, connect to loopback, resolve a test hostname, read `/etc/passwd` or write beside scratch. A scratch write succeeds. This tests worker isolation, not Tor peer authentication. |
| `INV-4`, `INV-7` / `S6` — disclosure | A 16-byte canary nonce does not appear in captured logs during kill/stop or malformed-input cases. Protocol pipes are private data channels, not logs. No Tier 1 confidentiality or attestation is provided. |

### What the worker can access

- **Code:** The launcher clears the inherited environment and runs trusted CPython with `-IBS` (isolated, no bytecode writes, no automatic `site` processing). The worker adds the selected package and site-packages to the interpreter's runtime search path, not scratch or weights. No pickle, `torch.load`, remote Python or uploaded kernels are accepted.
- **Files:** Landlock grants read-only access to the assigned stage and runtime, plus read access to `/dev/urandom` for initialization. Scratch allows 64 create attempts, at most 1 MiB per file. Core dumps are disabled, worker stdout is discarded and worker stderr is counted rather than forwarded.
- **System calls:** Seccomp denies new network sockets. The Python-specific `ioctl` allowance is only `FIOCLEX` (mark close-on-exec). Network namespaces and read-only bind mounts add isolation where available. Missing mandatory controls stop launch instead of starting an unsandboxed worker.

This is the inference side of `INV-1`. Peer selection (`S4`), directory availability (`S7`), Tier 1 admission (`S8`) and poisoned-gradient filtering (`INV-6`, `S9`) belong outside this module. No training or arbitrary-code opcode is enabled here.

## 6. File and test map

Paths are relative to the repository root. The supervisor and Python package are new; the sandbox files extend the existing Linux launcher.

| File | Responsibility |
| --- | --- |
| [crates/pu-supervisor/Cargo.toml](../../crates/pu-supervisor/Cargo.toml) | Binary package and target-specific Rust dependencies. |
| [crates/pu-supervisor/src/main.rs](../../crates/pu-supervisor/src/main.rs) | Compile-time platform selection and process entry. |
| [crates/pu-supervisor/src/unsupported.rs](../../crates/pu-supervisor/src/unsupported.rs) | Refuse targets without the sandbox. |
| [crates/pu-supervisor/src/launcher/mod.rs](../../crates/pu-supervisor/src/launcher/mod.rs) | Arguments, allowed operations, timed exchanges, readiness, request loop and receipts. |
| [crates/pu-supervisor/src/launcher/plan.rs](../../crates/pu-supervisor/src/launcher/plan.rs) | Config, snapshots, stage layout and budgets; causal, RoPE and sizing unit tests. |
| [crates/pu-supervisor/src/launcher/session.rs](../../crates/pu-supervisor/src/launcher/session.rs) | Reservation, relay, rewind, replay guards and abort; freshness and anchor unit tests. |
| [crates/pu-supervisor/tests/redteam_issue_18.rs](../../crates/pu-supervisor/tests/redteam_issue_18.rs) | Scripted worker, sandbox probes, malformed traffic, replay, timeout and partial-transition tests. |
| [crates/pu-supervisor/tests/unsupported.rs](../../crates/pu-supervisor/tests/unsupported.rs) | Refusal with empty and complete argument lists on unsupported targets. |
| [crates/pu-sandbox/src/lib.rs](../../crates/pu-sandbox/src/lib.rs) | `PythonRuntime`, path separation and sandbox policy. |
| [crates/pu-sandbox/src/linux/filesystem.rs](../../crates/pu-sandbox/src/linux/filesystem.rs) | Pinned, read-only runtime paths and random source. |
| [crates/pu-sandbox/src/linux/filter.rs](../../crates/pu-sandbox/src/linux/filter.rs) | Narrow CPython close-on-exec syscall permission. |
| [crates/pu-sandbox/src/linux/launch.rs](../../crates/pu-sandbox/src/linux/launch.rs) | Isolated interpreter arguments and Python filter selection. |
| [crates/pu-sandbox/src/linux/mod.rs](../../crates/pu-sandbox/src/linux/mod.rs) | Regression test for matching the entire outstanding RPC. |
| [`python/pu_worker/__init__.py`](../../python/pu_worker/__init__.py) | Exports `SplitModel`, `Rejected` and `AttemptFailed`. |
| [python/pu_worker/client.py](../../python/pu_worker/client.py) | Client API, local weights, sampling, error handling and lifecycle. |
| [python/pu_worker/wire.py](../../python/pu_worker/wire.py) | Python PU01 subset, descriptors, limits and error constants. |
| [python/pu_worker/worker.py](../../python/pu_worker/worker.py) | Inherited descriptor loop, closed dispatch and stage session checks. |
| [python/pu_worker/model.py](../../python/pu_worker/model.py) | Weights, state layouts, CPU attention, dense and routed kernels. |
| [python/pu_worker/tests/test_contract.py](../../python/pu_worker/tests/test_contract.py) | Cut validation, state sizing, MX expansion, top-32 routing and invalid split tests. |
| [python/pu_worker/tests/test_split.py](../../python/pu_worker/tests/test_split.py) | Llama/Qwen2 reference, rewind, sampling, mixed weights, isolation and cleanup. |
| [python/pu_worker/tests/test_redteam_issue_18.py](../../python/pu_worker/tests/test_redteam_issue_18.py) | Wire and path attacks, nonce exhaustion, poisoned tensors, killed/stopped workers and canaries. |
| [.github/workflows/check.yml](../../.github/workflows/check.yml) | Runs the unsupported-target test on macOS. |

Run all workspace and Python tests from the repository root with the environment above active. The Rust adversarial worker uses the selected Python interpreter and its `blake3` package. The Python integration fixtures build both binaries.

```sh
cargo test --workspace --no-fail-fast
pytest -q
python3 check.py
git diff --check
```

For a focused run, or to reproduce just the permanent adversarial suites:

```sh
cargo test -p pu-supervisor -p pu-sandbox
pytest -q python/pu_worker/tests
cargo test -p pu-supervisor --test redteam_issue_18
pytest -q python/pu_worker/tests/test_redteam_issue_18.py
```

On macOS, run `cargo test -p pu-supervisor --test unsupported` instead. That target intentionally runs zero tests on supported Linux builds.

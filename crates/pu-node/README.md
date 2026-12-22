# pu-node

Build with `cargo build -p pu-node` on little-endian 64-bit Linux. Use a Python environment with CPU PyTorch, NumPy, safetensors, blake3 and tokenizers. The pilot also uses Transformers and the `tor` and `tor-gencert` executables. It requires no hub account or model download.

## Pilot

```sh
target/debug/pu-node pilot --live-tor --trials 1 --work-dir run --out-report run/report.json
(cd run && b3sum --check BLAKE3SUMS)
PU_NODE_LIVE_TOR=1 cargo test -p pu-node --test pilot
```

Use a fresh directory. Both modes run a private C-Tor testing network with an authority, relays, no exits and real onion services. `--live-tor` puts the client on a separate Tor instance. Only the Rust integration test `tests/process.rs` links the fast SOCKS/ControlPort test relay. The pilot generates a seeded four-layer HF Llama, verifies the split, and runs each arm `--trials` times (1–512). Each four-arm trial consumes eight of the 4,096 nonces on each Stage-0 donor, including dispute replay. Larger counts fail before setup. Inputs are synthetic public data.

TTFT includes client startup and admission. ITL measures successive post-commit deliveries. Detection runs from fault release to attempt cancellation; recovery ends at the first subsequent committed delivery. The corruption arm changes a single received activation before verification. The separate selection experiment flips one FP32 sign bit at a fixed stage before the private draw. It compares paired clean and perturbed cuts under one shadow draw per row. `single_draw` counts rows; `multi_draw` counts generations with at least one event. Each reports selection rate, TPR conditional on selection, and FPR on clean checks. A rate with no eligible observations is JSON `null`. The client sends each paired verdict on the private pilot pipe before deciding whether to commit. A control failure cancels the attempt and exits nonzero with `ERR_CONTROL_ABORTED`. The partial report sets `complete: false`, retains every observed draw (including a clean alarm), and excludes unfinished trials from latency and recovery claims. `observed_lengths` lists the nonempty draw counts used for the multi-draw odds. The upper risk bound is per fault arm, not per token. The inversion measurement searches the public embedding table using the decoded Stage-0 request. The report contains no route addresses or private material.

## Pinned inference

Use a `pu-shards` store, with the digest-bound HF `config.json` beside `manifest.json` or supplied via `--config`. Use `pu_net::NodeIdentity::generate()` and `save()` for each owner-only, 32-byte Ed25519 seed file. Distribute only `hex::encode(identity.public_key())`. Preconfigure a local C-Tor with `IsolateSOCKSAuth OnionTrafficOnly` on the SOCKS port and cookie authentication on the ControlPort. Pin the client with `--client-pubkey` or a `.client` sibling of the donor key containing that public key in hex.

```sh
pu-node donor --manifest store/manifest.json --stage-range 0-2 \
  --identity-key private/donor.key --client-pubkey "$CLIENT_PUBLIC_HEX" \
  --tor-socks 127.0.0.1:9050 --tor-control 127.0.0.1:9051 \
  --tor-cookie private/control_auth_cookie --worker-python python3 \
  --max-rss-bytes 4294967296 --max-wall-ms 120000 \
  --scratch-root private/scratch --peer-descriptor-out primary.json
```

The scratch root must exist. The descriptor is created without overwriting an existing file. Publish one descriptor per independent identity. A range is half-open and may not bisect a shard. A donor serves one pinned session at a time. Each cancellation tears down the sandbox; the next admission starts a fresh one. `--rpc-timeout-ms` sets the client’s per-row budget, including replay. Ordinary, witness and upstream dispute reservations get at least 30 seconds for cold startup.

After `LoadStage`, local opcode 1 (`Hello`, 16 zero request bytes) reads a 16-byte BLAKE3 profile from the sandbox. It binds the PyTorch build, active ATen ISA, thread and math settings, and FP32 kernel results. Every cold worker must reproduce it. The client derives the same profile locally and checks `arith_class_id` for every role before opening the journal or dialing. An incompatible profile fails with `ERR_NODE_ARITH_CLASS_MISMATCH`. The default is single-threaded baseline ATen dispatch. An explicit client `ATEN_CPU_CAPABILITY` override must still match the workers.

The route JSON contains `stages` in layer order. Each stage names a `primary`, a `standbys` array and an optional remote `checker` (alias `verifier`) for the same span. All identities must be distinct. A standby receives no traffic until a failure or dispute. It can then witness a remote disagreement or replace an excluded peer. An empty array permits inference but stops recovery if that span needs a replacement or witness.

Omit `checker` or set it to `null` for independent local replay. The client must hold the span's verified shards. It runs a fresh sandbox per such span and attempt, including dispute replay, with the donor's default 4 GiB RSS and 120 s wall limits. The sandbox computes every layer from the span input with its own KV state. Its CPU profile must match. Missing weights or a failed local verifier stop the request; the client never promotes a standby to fill an omitted checker role. A late local comparison aborts without banning either peer.

For example, construct one stage from donor files:

```sh
jq -s '{primary:.[0],checker:.[1],standbys:.[2:]}' primary.json checker.json backup.json > stage0.json
jq -s '{stages:.}' stage0.json stage1.json > route.json
pu-node client --manifest store/manifest.json --identity-key private/client.key \
  --tor-socks 127.0.0.1:9050 --route-plan route.json --journal private/turn.puj \
  --prompt-ids 17,83,152 --max-new-tokens 8 --verify-mode exact \
  --tier 0 --acknowledge-tier0-warning
```

Use `--prompt-file` instead of inline IDs to keep prompts out of shell history. A file is UTF-8 text if the store contains `tokenizer.json`, otherwise CSV IDs. Route and prompt files are limited to 1 MiB each, and the tokenizer to 128 MiB. These files must be regular files without symlinks in their paths. `--verify-mode spot --spot-prob 0.1` selects floating-point comparisons with a client-only secret. The independent checker advances its own cache on every row. The client checks discrete routing and the deterministic position chain even on unselected rows. A disagreement between two remote peers freezes the attempt for third-party replay. A mismatch against the trusted local replay excludes the primary directly. An invalid projection on a selected row excludes the sender directly and restarts from the committed prefix. The client emits one greedy token ID per line on stdout **after** journal sync. Keep this plaintext journal private. To resume with identical inputs, pass `--resume-from N` where `N` is the number of already consumed output IDs, not the prompt length. Tier 1 refuses locally.

## Integration boundaries

`build.rs` compiles the workspace supervisor's binary-only launcher and the client's private journal and route modules with small child adapters in Cargo's output directory. `main.rs` includes the client's admission module with a typed endpoint for Tor or local sandbox replay. The adapters use the original config validator, snapshot copying, IPC deadlines, wire links, dispute replay and PUJ1 writer. The client route wraps each `pu-net` stream to count submitted rows independently, so `Cancel` names the next position on that stream even after a partial pipeline step. The pilot reopens every completed journal through the public `pu-client` API. The donor uses the [closed worker opset](../../docs/PROTOCOL.md#local-inference-opset-1); manifest layout and state accounting do not authorize a missing mixer or recurrent kernel.

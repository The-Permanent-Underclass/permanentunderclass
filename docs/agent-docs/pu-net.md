# `pu-net`: Tor v3 Onion Transport, Stream Isolation & Pinned Ed25519 TLS

`pu-net` is the mandatory network transport crate for Permanent Underclass. Every production byte exchanged between two nodes—control RPCs, activation tensor cuts, verification spot-checks, DHT lookups, and shard transfers—travels through `pu-net` over Tor v3 onion circuits with per-session stream isolation and mutually pinned TLS 1.3 Ed25519 raw public keys.

---

## 1. Plain-English Overview

### The problem it solves

Permanent Underclass runs distributed AI inference and training across ordinary volunteer computers without accounts, logins, or a central coordinator. That creates four immediate network threats:

- **IP and identity leakage:** If nodes dialed IP addresses directly or asked the local OS to resolve domain names (DNS), ISPs, model hosts, and curious peers could immediately map who is running a job or donating hardware.
- **Session correlation:** Even over Tor, if two unrelated tasks share the same Tor circuit, the remote node or relay path can link them together.
- **Silent downgrade or clearnet fallback:** A flaky Tor proxy must *never* cause a node to "helpfully" fall back to a direct TCP connection or leak a DNS query.
- **Impersonation and memory attacks:** Even inside an onion circuit, an endpoint must prove cryptographically that it holds the exact Ed25519 private key matching its `.onion` address, and neither side can be allowed to flood the other's RAM with oversized frames or slow-drip connections.

### The everyday mental model

Think of `pu-net` as an **armored pneumatic-tube post office** inside a sealed building:

1. **The address *is* the recipient's wax seal (`OnionV3Addr`).** You cannot mail a letter to a street address (`1.1.1.1`) or look someone up in a public phone book (`example.com`). Every valid address is a 56-character cryptographic fingerprint that mathematically contains the recipient's 32-byte public key plus a checksum.
2. **No side doors to the street (`LoopbackProxyAddr`).** The daemon is physically incapable of dialing the open internet. The only sockets it can ever open go to your own machine (`127.0.0.1` or `[::1]`) to talk to your local Tor daemon.
3. **A fresh sealed tube for every job and role (`IsolationCred`).** Before sending a letter through Tor, `pu-net` attaches a unique 64-character single-scope ticket derived from `(session_nonce, role, circuit_slot)`. Tor uses that ticket to assign a separate onion circuit so different sessions and roles never share a path.
4. **Mutual wax-seal verification before opening the envelope (`tls.rs`).** Once the tube connects, both sender and receiver perform a TLS 1.3 handshake using raw Ed25519 keys (no certificate authorities, no system trust store). Neither side transmits a single application frame until *both* cryptographic proofs succeed and the server sends an encrypted `0x01` acceptance byte.
5. **Strict mailroom scales and automatic quarantine (`FramedPeerStream`).** Every envelope passes through [`pu-proto`](pu-proto.md) header-first validation and shared memory quotas, is sliced into Tor-friendly chunks on write, has hard wall-clock deadlines, and permanently seals ("poisons") the tube on the first protocol error.

`pu-net` compiles with `#![forbid(unsafe_code)]`, ships zero clearnet fallback paths, and never logs keys, cookies, credentials, peer addresses, or session nonces in error values.

---

## 2. Where It Fits in the System

`pu-net` forms the bottom layer of the **Rust Control & Transport Plane**, sitting directly between the local C-Tor daemon and [`pu-proto`](pu-proto.md) / `pu-node`. The isolated ML worker subprocess never links against `pu-net` and has zero network access (`INV-7`). See [ARCHITECTURE.md](../../ARCHITECTURE.md) and [docs/PROTOCOL.md](../PROTOCOL.md) for the full node diagram.

```mermaid
flowchart LR
    subgraph ClientNode["Client Node (Dials Out Only)"]
        CNode["pu-node\nSession Planner & Orchestrator"]
        CDial["pu-net::TorDialer\n1. Verify OnionV3Addr == expected_key\n2. SOCKS5 RFC 1929 Isolation Auth\n3. Mutual TLS 1.3 (RFC 7250 Ed25519)\n4. FramedPeerStream (pu-proto + Quota)"]
        CTor["Local C-Tor Daemon\n127.0.0.1:<socks>\nIsolateSOCKSAuth OnionTrafficOnly"]
        CNode <-->|"PU01 Frames"| CDial
        CDial <-->|"Loopback TCP\n(ATYP=0x03 .onion)"| CTor
    end

    subgraph DonorNode["Donor Node (Accepts Pinned Clients)"]
        DTor["Local C-Tor Daemon\nControlPort (Cookie Auth)\nADD_ONION ED25519-V3"]
        DListen["pu-net::TorListener\n1. Private 127.0.0.1:<ephemeral>\n2. Mutual TLS 1.3 (Pinned Client Key)\n3. Send 0x01 Acceptance Byte\n4. FramedPeerStream (pu-proto + Quota)"]
        DNode["pu-node Supervisor\n(Freshness, Routing, Sandbox)"]
        DTor <-->|"Loopback TCP"| DListen
        DListen <-->|"PU01 Frames"| DNode
    end

    CTor <-->|"Tor v3 Onion Circuit\n(Per-Session Isolated Streams)"| DTor
```

### Design boundaries

- **What `pu-net` owns:** Strict `.onion` v3 and loopback endpoint parsing, Ed25519 node identity & Unix `0600` key-file hygiene, deterministic per-scope SOCKS5 stream isolation, C-Tor supervision and ControlPort onion-service lifecycle (`ADD_ONION` / `DEL_ONION` / `GETINFO`), mutually pinned TLS 1.3 raw public keys, absolute per-operation deadlines, `239,024`-byte Tor write chunking, session-nonce binding, and thread-safe I/O cancellation.
- **What `pu-net` delegates to callers:** Checking `SessionMeta` freshness, stage assignment, and verification policy (`pu-node`); tensor schema validation and quota accounting mechanics ([`pu-proto`](pu-proto.md)); and Tier 1 confidential compute admission (`INV-4`, `S8`). Tor and TLS protect **network anonymity and transport authenticity (`INV-3`)**—they do **not** provide Tier 1 content confidentiality against colluding route operators.

---

## 3. How It Works (Building Blocks & Design)

### 3.1 End-to-end connection lifecycle

When a client calls `TorDialer::dial_peer` and a donor calls `TorListener::accept`, the connection passes through six fail-closed stages before any `PU01` frame can be sent or received:

```text
Client (TorDialer::dial_peer)                     Donor (TorListener::accept)
-----------------------------                     ---------------------------
(1) Check peer.ed25519_pubkey() == expected_key
    (rejects BEFORE creating any socket)
(2) Build TLS 1.3 client config pinned to peer
    (rejects weak keys BEFORE any socket)
(3) TCP connect to 127.0.0.1:<socks> (3 s)
(4) SOCKS5 handshake over Tor (60 s):
    -> [5, 1, 2]  (RFC 1929 only, no NO-AUTH)
    <- [5, 2]
    -> [1, 32, user[32], 32, pass[32]]
    <- [1, 0]
    -> [5, 1, 0, 3, 62, "<56>.onion", port_be]    <-- Tor routes circuit to
    <- [5, 0, 0, ATYP, BND.ADDR, BND.PORT]            donor's 127.0.0.1:<ephemeral>
(5) Mutual TLS 1.3 RFC 7250 handshake (15 s)  <-> (5) Mutual TLS 1.3 RFC 7250 (15 s)
    (both verify exact 32 B Ed25519 SPKI +            (verifies pinned client key +
     strict Ed25519 transcript signature)              strict Ed25519 signature)
(6) Read 1-byte encrypted 0x01 acceptance     <-- (6) Write + flush encrypted 0x01
    (binds stream nonce = Some(iso.nonce))            (latches nonce on first frame)
                 |                                                 |
                 v                                                 v
         FramedPeerStream <==== Chunked PU01 Frames (<= 239,024 B writes) ====> FramedPeerStream
```

### 3.2 Strict addressing (`src/address.rs`)

`pu-net` splits network addresses into two disjoint types so peer addresses can never be resolved locally and Tor proxies can never point off-host:

#### `OnionV3Addr`

Represents a canonical, checksummed Tor v3 onion endpoint. It **never** implements `ToSocketAddrs` and never invokes OS DNS resolution.

- **Canonical string syntax:** `<56-char-RFC4648-base32>.onion:<port>`
  - Total length must be `64..=68` ASCII bytes.
  - Port must be `1..=65535` with all ASCII digits and no leading `'0'` (so `:0`, `:080`, `:+1`, `:65536`, trailing spaces, or `\r\n` fail with `NetError::InvalidOnion`).
  - Parsing accepts uppercase or lowercase base32 and `.onion:`; `hostname()` and `Display` always emit lowercase.
- **Decoded 35-byte binary layout** (56 base32 chars without padding):

| Byte offset | Width | Field | Validation rule |
| --- | ---: | --- | --- |
| `0..32` | 32 B | `ed25519_pubkey` | Peer's Ed25519 verifying key. Exposed via `ed25519_pubkey(&self) -> [u8; 32]`. |
| `32..34` | 2 B | `checksum` | Must equal `SHA3-256(b".onion checksum" \|\| pubkey \|\| [0x03])[0..2]`. |
| `34` | 1 B | `version` | Must equal `0x03` (rejects v2 16-char addresses and all other versions). |

#### `LoopbackProxyAddr`

The *only* socket address type `pu-net` will ever pass to `TcpStream::connect_timeout`:

- Accepts strictly canonical numeric loopback sockets: `127.0.0.1:<port>` or `[::1]:<port>` with `port != 0`.
- `FromStr` parses directly as `std::net::SocketAddr` (zero DNS) and enforces `addr.to_string() == input`.
- Rejects `127.0.0.2`, `0.0.0.0`, `[::]`, `[::ffff:127.0.0.1]`, scoped IPv6 (`[::1%1]`), non-canonical IPv6, hostnames (`localhost`, `proxy.local`), port `0`, and trailing whitespace with `NetError::InvalidProxy`.

### 3.3 Node identity & Unix key-file hygiene (`src/identity.rs`)

- **`NodeIdentity`:** Wraps `Arc<ed25519_dalek::SigningKey>`. Clones share one underlying 32-byte seed, and `ed25519-dalek`'s `zeroize` feature wipes the seed when the final `Arc` drops.
  - `generate()` reads 32 random bytes from `getrandom::fill` into a `Zeroizing<[u8; 32]>` buffer.
  - `peer_id() -> PeerId` (`[u8; 32]`) computes domain-separated `BLAKE3(b"pu-peer-id-v1" || public_key)`.
  - `onion_addr(port)` derives the canonical `OnionV3Addr` directly from `public_key()`.
  - Internal `tor_secret()` derives Tor's 64-byte `ADD_ONION ED25519-V3` expanded private key as `SHA-512(seed)` with RFC 8032 scalar clamping (`secret[0] &= 248`, `secret[31] &= 63`, `secret[31] |= 64`), stored in `Zeroizing<[u8; 64]>`.
- **Unix persistence (`save` / `load`) and secret reader (`read_secret`):**
  - `save(path)` creates a brand-new file with `O_CREAT | O_EXCL` (`create_new(true)`) and mode `0o600`, writes all 32 seed bytes, and calls `sync_all()`. It never overwrites an existing file or follows a dangling symlink.
  - `load(path)` (and `CTorBackend::from_cookie_file`) opens with `O_NOFOLLOW | O_NONBLOCK` and rejects any file that is not a regular file, not exactly **32 bytes**, not mode `0o600` (`mode & 0o7777 != 0o600`), has `nlink != 1` (hardlink), or is not owned by `geteuid()`.

### 3.4 Stream isolation, striping & SOCKS5 (`src/socks.rs`)

#### Roles, striping, and `IsolationCred`

Every circuit dial requires an `IsolationCred` bound immutably to `(nonce: [u8; 16], role: StreamRole, slot: u8)`:

| `StreamRole` variant | Discriminant (`u8`) | Typical traffic |
| --- | ---: | --- |
| `Control` | `1` | Session setup, KV reservation, cancellation |
| `Activation` | `2` | Forward/backward activation tensor cuts |
| `Audit` | `3` | Independent replay / spot-check verification |
| `Bulk` | `4` | Shard fetch and checkpoint synchronization |
| `Dht` | `5` | Decentralized peer discovery lookups |

- **`Striping::new(q, s)`** enforces `q in 1..=4` isolated circuit groups and `s in 1..=2` parallel streams per group (max 8 streams across 4 slots). `circuit_slots()` yields each slot `0..q` repeated `s` times (e.g., `Striping::new(4, 2)` yields `[0, 0, 1, 1, 2, 2, 3, 3]`).
- **Deterministic derivation (`IsolationCred::new`):** Rejects `slot >= 4` (`InvalidConfig`). Packs an 18-byte `Zeroizing` context `nonce[16] || role_u8[1] || slot[1]`, derives a 32-byte key via `blake3::derive_key("pu-tor-iso-v1", &context)`, and lowercase-hex encodes it into 64 printable ASCII bytes (`Zeroizing<[u8; 64]>`):
  - **Username:** bytes `0..32` (32 lowercase hex chars)
  - **Password:** bytes `32..64` (32 lowercase hex chars)
- **Scope validation:** `from_parts(nonce, role, slot, user, pass)` rejects empty halves with `MissingStreamIsolation` and any mismatch with the expected derived credential with `IsolationReuse`. `validate_for(nonce, role, slot)` checks exact scope equality (`IsolationReuse` on mismatch).

#### Strict SOCKS5 wire handshake (RFC 1928 + RFC 1929)

`socks::connect` runs under a **60-second** absolute deadline and never accepts unauthenticated proxying or local DNS resolution:

| Step | Direction | Exact bytes | Failure condition & error |
| --- | :---: | --- | --- |
| 1. Method offer | Client -> Tor | `[0x05, 0x01, 0x02]` (3 B) | Only offers RFC 1929 (`0x02`); never offers `NO AUTH (0x00)`. |
| 2. Method choice | Tor -> Client | `[0x05, 0x02]` (2 B) | Anything else (including `[5, 0]` or `[5, 255]`) -> `MissingStreamIsolation`. |
| 3. RFC 1929 auth | Client -> Tor | `[0x01, 32, user[32], 32, pass[32]]` (67 B, zeroized) | Short write / EOF -> `TorUnavailable`. |
| 4. Auth status | Tor -> Client | `[0x01, 0x00]` (2 B) | Anything else -> `MissingStreamIsolation`. |
| 5. CONNECT req | Client -> Tor | `[0x05, 0x01, 0x00, 0x03, 62, "<56>.onion"[62], port_be[2]]` (69 B) | Always uses `ATYP = 0x03` (DOMAINNAME) so Tor resolves remotely. |
| 6. CONNECT reply | Tor -> Client | `[0x05, 0x00, 0x00, ATYP, BND.ADDR, BND.PORT]` | Must start with `[5, 0, 0, 1\|3\|4]`; rejects `ATYP=3` with `len == 0` -> `SocksProtocol`. `BND.ADDR`/`BND.PORT` are consumed strictly to align the TLS stream and are **never** dialed or resolved. |

### 3.5 Tor configuration, ControlPort & supervision (`src/control.rs`)

#### `TorBackend` trait

`TorBackend` is a frozen trait (`Send + Sync`) exposing three methods so an embedded Arti backend can replace C-Tor later without changing callers:

- `open_stream(&self, peer: &OnionV3Addr, iso: &IsolationCred) -> Result<TorStream, NetError>`
- `listen(&self, identity: NodeIdentity, virtual_port: u16) -> Result<TorListener, NetError>`
- `circuit_established(&self) -> Result<bool, NetError>`

`TorStream` has no public constructors or raw I/O methods—callers cannot smuggle arbitrary TCP sockets into `TorDialer` or `FramedPeerStream`.

#### `TorConfig` & hardened `torrc`

`TorConfig::new(socks, control, policy)` rejects `socks == control` (`InvalidConfig`). `torrc()` emits the exact hardened configuration:

```text
SafeLogging 1
ExitRelay 0
ExitPolicy reject *:*
ClientOnly 1
DNSPort 0
AutomapHostsOnResolve 0
SocksPort 127.0.0.1:<socks> IsolateSOCKSAuth OnionTrafficOnly
ControlPort 127.0.0.1:<control>
CookieAuthentication 1
NumEntryGuards <1 for GuardPolicy::PolicyA | 2 for GuardPolicy::PolicyB>
```

#### `CTorBackend` supervision & ControlPort protocol

- **`CTorBackend::spawn(config, data_dir)` (Unix):**
  1. Checks `data_dir` via `symlink_metadata()` (must be an actual directory, not a symlink, `mode & 0o077 == 0`, owned by `geteuid()`), then canonicalizes it.
  2. Picks a fresh random 16-byte hex filename `control-<32hex>` inside `data_dir` for `--CookieAuthFile` so a stale cookie can never attach the supervisor to an older Tor process.
  3. Spawns `tor -f - --DataDirectory <dir> --CookieAuthFile <cookie> --__OwningControllerProcess <pid> --DisableNetwork 0`, feeds `config.torrc()` on stdin, discards stdout/stderr, and polls every 50 ms for up to **10 seconds** until the 32-byte `0600` cookie file appears and `GETINFO status/circuit-established` succeeds.
  4. Stores the child in `Arc<Supervisor>`, cloned into every `TorStream` and `TorListener`. Before each loopback connect, `supervisor.check()` verifies the child is still running (blocking port-reuse hijacks). When the final handle drops, `Supervisor::drop` kills and reaps `tor` and removes the cookie file.
- **ControlPort wire commands (3 s deadline, 128-byte max line, CRLF required, empty buffer required after `250 OK\r\n`):**
  - **Auth:** `AUTHENTICATE <64 lowercase hex chars>\r\n` (exact 79-byte `Zeroizing<[u8; 79]>`) -> expects `250 OK\r\n`.
  - **Status:** `GETINFO status/circuit-established\r\n` -> accepts only `250-status/circuit-established=0\r\n` or `=1\r\n` followed by `250 OK\r\n`.
  - **Register service (`listen`):** Binds a private ephemeral `127.0.0.1:0` `TcpListener`, sends `ADD_ONION ED25519-V3:<base64(64B_tor_secret)> Port=<vport>,127.0.0.1:<lport>\r\n` (deliberately omitting `Detach` so dropping the control socket or crashing auto-revokes the onion service), and verifies exact `250-ServiceID=<expected_56char_id>\r\n` + `250 OK\r\n`.
  - **Unregister (`TorListener::shutdown` / `Drop`):** Sends `DEL_ONION <service_id>\r\n` and verifies `250 OK\r\n`.

### 3.6 Mutually pinned Ed25519 TLS 1.3 (`src/tls.rs`)

Inside every Tor circuit, `pu-net` establishes a strict mutual TLS 1.3 channel using `rustls` with the `aws_lc_rs` crypto provider (and `prefer-post-quantum` key exchange enabled in `Cargo.toml`):

- **TLS 1.3 only:** Protocol versions are pinned to `&[&rustls::version::TLS13]`; TLS 1.2 signature verification callbacks always return `BadSignature`.
- **RFC 7250 Raw Public Keys only:** Both client and server advertise and require Ed25519 SubjectPublicKeyInfo (`SPKI`) raw public keys (`requires_raw_public_keys() == true`). Zero X.509 certificate parsing, zero system CA roots, zero WebPKI, zero SNI (`enable_sni = false`), zero session resumption (`Resumption::disabled()`), zero TLS 1.3 tickets (`send_tls13_tickets = 0`), and non-empty OCSP stapling is rejected.
- **Strict pinning (`Pin`):**
  - Validates the expected 32-byte key with `VerifyingKey::from_bytes` and rejects weak/small-order keys (`is_weak()` -> `NetError::PinnedKeyMismatch`).
  - Requires `chain.is_empty()` and byte-for-byte equality against `public_key_to_spki(&alg_id::ED25519, key)`.
  - Verifies the TLS 1.3 `CertificateVerify` handshake signature with `VerifyingKey::verify_strict` under `SignatureScheme::ED25519`.
- **Post-handshake acceptance byte (`0x01`):** In TLS 1.3, the client finishes its handshake before the server verifies the client's `CertificateVerify` message. To prevent an unauthenticated client from transmitting a `PU01` frame (or believing the handshake succeeded before the server rejected its pin), the server writes and flushes a single encrypted byte `0x01` after verifying the client, and the client blocks reading that exact `0x01` byte before returning `FramedPeerStream`. Any mismatch, EOF, or `AccessDenied` alert fails the handshake before `PU01` framing begins.

### 3.7 Framed `PU01` I/O, deadlines, chunking & cancellation (`src/stream.rs`)

#### Absolute per-operation deadlines (`TimedSocket`)

Every socket operation sets an absolute `Instant` deadline (`Instant::now() + timeout`). A malicious peer dripping 1 byte per second **cannot** keep a connection open past its deadline:

| Operation | Absolute deadline |
| --- | ---: |
| TCP connect to local SOCKS5 or ControlPort | `3 s` |
| ControlPort command + response | `3 s` |
| SOCKS5 handshake & onion circuit connect | `60 s` |
| Mutual TLS 1.3 handshake + `0x01` acceptance byte | `15 s` |
| `FramedPeerStream::write_frame` / `read_frame` | `120 s` |
| `FramedPeerStream::shutdown` (TLS `close_notify`) | `3 s` |

#### `FrameLimits` & Tor cell chunking

`FrameLimits` binds per-frame payload limits, shared session quotas, and write chunk sizes:

- `FrameLimits::new(max_payload, quota)`: requires `1 <= max_payload <= MAX_LOGICAL_FRAME_BYTES` (`67,108,864` B = 64 MiB, excluding the 12-byte `PU01` header). `Default` uses `64 MiB` for both `max_payload` and `SessionQuota`.
- Clone `FrameLimits` across all streams of one session (done automatically by `TorDialer::dial_striped`) so every stream accounts against the same atomic `Arc<SessionQuota>`.
- `with_chunk_bytes(bytes)`: sets the TLS write chunk size within `1..=TOR_MAX_FLOW_CHUNK_PAYLOAD` (`239,024` B = 480 Tor cells, the default). `write_frame` writes and flushes slices of at most `chunk_bytes` bytes; these are transport write chunks, not extra `PU01` frames.

#### `FramedPeerStream` invariants

- **Pre-allocation outbound & inbound quota enforcement:**
  - `write_frame` computes the exact payload length of variable-sized frames (`ForwardReq`, `ForwardResp`, `VerifyReq`, `VerifyResp`, `ShardFetch`), enforces `<= max_payload`, and reserves `SessionQuota` *before* copying tensor payloads into a wire buffer, verifying exact encoded length parity.
  - `read_frame` reads only the 12-byte `FrameHeader` first, validates `FrameHeader::decode` and `payload_len <= max_payload`, and then streams `header.chain(&mut channel)` directly into `pu_proto::Frame::read_from` with `&self.limits.quota`.
- **Session-nonce binding:** Dialed streams start bound to `Some(iso.nonce)`. Accepted streams latch onto the nonce of the first `Hello` or `SessionMeta`-bearing frame. Any later inbound or outbound frame with a mismatched nonce is rejected with `NetError::IsolationReuse`.
- **Fail-closed stream poisoning:** Both `write_frame` and `read_frame` take ownership of the inner TLS channel (`self.channel.take()`) and only put it back on success. Any partial write, timeout, quota overflow, bad header, or nonce mismatch permanently closes the stream; subsequent calls return `NetError::Closed`.
- **Thread-safe cancellation (`CancelHandle`):** Obtained via `stream.cancel_handle()`. Holds only a `Weak<TcpStream>` and `Arc<AtomicBool>`, so it never keeps sockets alive or exposes raw I/O. Calling `cancel()` sets the flag and calls `tcp.shutdown(Shutdown::Both)` to wake blocked reads/writes immediately; `read_frame` also checks the flag *after* decoding in case plaintext was already buffered inside `rustls`.

### 3.8 Complete `NetError` catalog (`src/lib.rs`)

Error messages are fixed static strings and **never** embed peer input, onion addresses, keys, cookies, or credentials (`S6`):

| Variant | Display text | Raised when |
| --- | --- | --- |
| `InvalidOnion` | `"invalid v3 onion endpoint"` | Non-v3 `.onion`, clearnet IP/hostname, bad base32/checksum/version, or invalid/zero port. |
| `InvalidProxy` | `"invalid loopback proxy endpoint"` | Non-loopback IP, hostname, non-canonical IPv6, port `0`, or trailing characters. |
| `InvalidConfig` | `"invalid Tor configuration"` | `socks == control`, invalid `Striping` (`q` not in `1..=4`, `s` not in `1..=2`), `slot >= 4`, invalid `FrameLimits` / `chunk_bytes`, or unsafe Tor `data_dir` permissions/type. |
| `TorUnavailable` | `"Tor unavailable"` | Local Tor proxy/control port refused, timed out, EOF during SOCKS/control, `tor` failed to spawn/bootstrap, or supervised child exited. |
| `ControlProtocol` | `"invalid Tor control response"` | Non-`250 OK` reply, missing `\r\n`, line > 128 B, unexpected pipelined trailing bytes, invalid `circuit-established` value, or `ADD_ONION` ServiceID mismatch. |
| `SocksProtocol` | `"SOCKS5 connect rejected"` | Non-zero SOCKS5 `REP`, bad `VER`/`RSV`/`ATYP`, or zero-length `BND.ADDR` domain. |
| `MissingStreamIsolation` | `"SOCKS5 isolation required"` | Empty username/password in `from_parts`, or proxy declined RFC 1929 auth (e.g., offered `NO AUTH 0x00` or rejected credentials). |
| `IsolationReuse` | `"isolation scope mismatch"` | `IsolationCred` used for a different `(nonce, role, slot)`, or a `PU01` frame carried a different `session_nonce` than the stream's bound nonce. |
| `Identity` | `"identity unavailable or insecure"` | OS CSPRNG failure, existing file on `save()`, or `load()` rejected symlink, hardlink, wrong owner, wrong length (!= 32 B), or non-`0600` mode. |
| `PinnedKeyMismatch` | `"peer key mismatch"` | `peer.ed25519_pubkey() != expected_key`, weak Ed25519 key, wrong peer raw public key during TLS 1.3 handshake, or peer sent `AccessDenied` alert. |
| `TlsHandshake` | `"TLS handshake failed"` | Non-TLS-1.3 peer, garbage bytes, invalid `CertificateVerify` signature, handshake timeout, or invalid/missing `0x01` acceptance byte. |
| `Closed` | `"stream closed"` | Stream was cancelled via `CancelHandle`, shut down, or poisoned by a prior error. |
| `Frame(ProtoError)` | *(transparent from `pu-proto`)* | Header/schema/CRC/quota/I/O error from [`pu-proto`](pu-proto.md). |

---

## 4. Quick Start & Real Usage Examples

### 4.1 Dialing a peer and sending a `PU01` frame (client)

Matches the compile-checked doc example in [`crates/pu-net/TRANSPORT.md`](../../crates/pu-net/TRANSPORT.md):

```rust
use pu_net::{
    CTorBackend, FrameLimits, GuardPolicy, IsolationCred, LoopbackProxyAddr, NetError,
    NodeIdentity, OnionV3Addr, StreamRole, TorConfig, TorDialer,
};
use pu_proto::{Frame, SessionQuota};
use std::{path::Path, sync::Arc};

fn connect_and_hello(
    peer: OnionV3Addr,
    expected_key: [u8; 32],
    nonce: [u8; 16],
) -> Result<(), NetError> {
    // 1. Configure local loopback-only Tor ports and guard policy.
    let cfg = TorConfig::new(
        LoopbackProxyAddr::new(9050)?,
        LoopbackProxyAddr::new(9051)?,
        GuardPolicy::PolicyA,
    )?;

    // 2. Spawn a supervised C-Tor using a persistent owner-only (0700) data_dir.
    let backend = Arc::new(CTorBackend::spawn(cfg, Path::new("tor-data"))?);

    // 3. Load this node's 0600 Ed25519 seed and build a dialer.
    let identity = NodeIdentity::load(Path::new("node.key"))?;
    let dialer = TorDialer::new(backend, identity);

    // 4. Cap individual frames at 4 MiB and total in-flight session payloads at 16 MiB.
    let limits = FrameLimits::new(4 << 20, Arc::new(SessionQuota::new(16 << 20)))?;
    let iso = IsolationCred::new(nonce, StreamRole::Activation, 0)?;

    // 5. Dial over an isolated onion circuit with mutual pinned TLS 1.3.
    let mut stream = dialer.dial_peer(&peer, &expected_key, &iso, limits)?;
    stream.write_frame(&Frame::Hello { nonce })?;
    let reply = stream.read_frame()?;
    assert_eq!(*reply, Frame::Hello { nonce });

    stream.shutdown()
}
```

### 4.2 Opening striped circuits across a shared quota

```rust
use pu_net::{FrameLimits, OnionV3Addr, StreamRole, Striping, TorDialer};
use pu_proto::SessionQuota;
use std::sync::Arc;

fn open_activation_stripes(
    dialer: &TorDialer,
    peer: &OnionV3Addr,
    nonce: [u8; 16],
) -> Result<(), pu_net::NetError> {
    // q = 2 isolated circuit slots, s = 2 streams per slot -> 4 streams total,
    // all sharing one 16 MiB SessionQuota.
    let limits = FrameLimits::new(4 << 20, Arc::new(SessionQuota::new(16 << 20)))?;
    let stripes = Striping::new(2, 2)?;
    let streams = dialer.dial_striped(peer, nonce, StreamRole::Activation, stripes, limits)?;
    assert_eq!(streams.len(), 4);
    Ok(())
}
```

### 4.3 Hosting an onion listener and accepting a pinned client (donor)

```rust
use pu_net::{CTorBackend, FrameLimits, NodeIdentity, TorBackend};
use pu_proto::SessionQuota;
use std::sync::Arc;

fn serve_one_client(
    backend: &CTorBackend,
    donor_id: NodeIdentity,
    expected_client_pubkey: [u8; 32],
) -> Result<(), pu_net::NetError> {
    // Registers ADD_ONION ED25519-V3 on virtual port 4443 via ControlPort.
    let listener = backend.listen(donor_id, 4443)?;
    let _onion_address = listener.address().to_string();

    let limits = FrameLimits::new(4 << 20, Arc::new(SessionQuota::new(16 << 20)))?;
    let mut stream = listener.accept(&expected_client_pubkey, limits)?;

    // Optional: grab a CancelHandle to interrupt blocked reads from another thread.
    let _cancel = stream.cancel_handle()?;

    let incoming = stream.read_frame()?;
    stream.write_frame(&incoming)?;
    stream.shutdown()?;

    // Sends DEL_ONION and verifies "250 OK".
    listener.shutdown()
}
```

### 4.4 Running the test suite (mock harness, offline C-Tor, and live Tor testnet)

```sh
# Run all 31 pu-net tests + doc-test (uses the #[cfg(test)] loopback SOCKS5/ControlPort
# harness, the Linux seccomp S1 tripwire, and offline C-Tor if `tor` is in PATH):
cargo test -p pu-net

# Run only the S1 kernel-syscall tripwire:
cargo test -p pu-net --test s1

# Run all 15 permanent red-team regression tests:
cargo test -p pu-net --test redteam_issue_21

# Optional: also run the two-process four-stream tensor exchange through a
# bootstrapped Tor testnet (client and service daemons):
PU_NET_TEST_COOKIE=/path/to/service/control_auth_cookie \
PU_NET_TEST_CONTROL=127.0.0.1:9051 \
PU_NET_TEST_SOCKS=127.0.0.1:9050 \
cargo test -p pu-net two_process_exchange
```

---

## 5. Security & Failure Defenses (Invariants & Red-Team Coverage)

### Invariant and security-suite mapping

| Threat / Failure | Plain-English defense in `pu-net` | Invariant / Test ID |
| --- | --- | --- |
| Clearnet IP dial or external DNS leak | `OnionV3Addr` requires valid 56-char checksummed v3 `.onion`; `LoopbackProxyAddr` requires numeric `127.0.0.1` or `[::1]`; SOCKS5 sends `ATYP=0x03` `.onion` hostname; `torrc` sets `DNSPort 0`, `AutomapHostsOnResolve 0`, `OnionTrafficOnly`. Linux `seccomp` tripwire traps `socket`/`connect`/`sendto`/`sendmsg`/`sendmmsg` on policy refusals. | `INV-3`, `S1` |
| Dead Tor proxy or control port | Fails immediately with `NetError::TorUnavailable` (3 s connect timeout); zero clearnet or LAN fallback; supervised `CTorBackend` checks child liveness before every connect. | `INV-3`, `S1` |
| Dropped or reused stream isolation | SOCKS5 offers only RFC 1929 (`[5, 1, 2]`), rejecting `NO AUTH (0x00)`; credentials are derived per `(nonce, role, slot)` via BLAKE3 `"pu-tor-iso-v1"`; streams enforce single-session nonce binding on every inbound and outbound frame. | `INV-3`, `S1` |
| MITM / wrong peer key / TLS downgrade | TLS 1.3 only with RFC 7250 raw Ed25519 public keys; weak keys rejected; client checks `peer.ed25519_pubkey() == expected_key` pre-socket; server sends encrypted `0x01` only after verifying client `CertificateVerify` before any `PU01` frame flows. | `INV-3`, `S1` |
| Oversized frame headers, tensor bombs & slow-loris | 12-byte header validated against `FrameLimits::max_payload` and `SessionQuota` before body allocation; absolute `TimedSocket` deadlines prevent 1-byte drips; any read/write error poisons the stream to `Closed`. | `INV-7`, `S2` |
| Secret leakage in memory, disk, or logs | Seeds, expanded Tor secrets, cookies, and SOCKS credentials use `Zeroizing` / `ed25519-dalek` zeroize-on-drop; Unix secret files enforce `0600`, regular file, 32 B, `O_NOFOLLOW`, `O_NONBLOCK`, `nlink == 1`, `uid == geteuid()`; `NetError` strings contain zero secrets or peer data; `torrc` enables `SafeLogging 1`. | `INV-3`, `S6` |
| Stale onion service after crash | `ADD_ONION` deliberately omits `Detach`, so closing the ControlPort socket or crashing the process automatically revokes the hidden service. | `INV-3` |
| Tier 0 vs. Tier 1 confusion | `pu-net` provides anonymous, mutually authenticated transport (`INV-3`) and explicitly delegates Tier 1 TEE / confidential-route admission to the caller (`INV-4`, `S8`). | `INV-4`, `S8` |

### Permanent red-team & negative regression tests

Every attack vector below is locked into CI permanently across `crates/pu-net/tests/s1.rs` and `crates/pu-net/tests/redteam_issue_21.rs`:

| Test function | What attack or failure it proves is blocked |
| --- | --- |
| `s1_reject_before_socket_or_dns` (`tests/s1.rs`) | Installs a Linux `seccomp` BPF trap on `socket`/`connect`/`sendto`/`sendmsg`/`sendmmsg` and proves clearnet IPs, DNS hostnames, v2 onions, non-loopback proxies, wrong pin pre-checks, empty credentials, and scope mismatches fail with **zero** network syscalls. |
| `redteam_onion_parser_checksum_ports_and_clearnet` | Mutates every bit in the 2-byte SHA3-256 checksum, every non-`0x03` version byte, and every pubkey bit without checksum repair; rejects IPs, DNS names, v2 onions, invalid base32, leading-zero/overflow/control-char ports. |
| `redteam_loopback_proxy_strict_numeric_only` | Rejects `0.0.0.0`, `127.0.0.2`, private LAN IPs, `[::]`, `[::ffff:127.0.0.1]`, link-local/scoped IPv6, hostnames, non-canonical IPv6, port `0`, and CRLF injection. |
| `redteam_isolation_cred_tamper_and_scope` | Mutates every single bit in username/password, swaps halves, truncates/extends to 31/33 B, changes case, tests empty halves, verifies all 60 `(nonce, role, slot)` tuples are disjoint, and rejects `slot >= 4` and cross-scope reuse. |
| `redteam_socks_malformed_and_noauth_fail_closed` | Verifies client only offers `[5, 1, 2]`; rejects `NO AUTH [5, 0]`, `[5, 255]`, bad RFC 1929 status/version, truncations, bad CONNECT `VER`/`REP`/`RSV`, truncated IPv4/IPv6/255-byte domain `BND.ADDR`, zero-length domain, and verifies exact consumption of `BND` before TLS `ClientHello`. |
| `redteam_control_protocol_pipelining_and_failures` | Rejects ControlPort auth failure, missing `\r\n`, > 128 B overlong lines, invalid `circuit-established=2`, trailing pipelined `EXTRA` bytes after `250 OK`, missing/extra `250 OK`, and EOF; checks exact 79-byte `AUTHENTICATE <64hex>\r\n`. |
| `redteam_listen_add_onion_and_del_onion_fail_closed` | Verifies `ADD_ONION` sends the clamped 64-byte expanded Ed25519 secret (not the 32-byte seed) and numeric `127.0.0.1` target; rejects wrong `ServiceID`, extra trailing data, or missing `250 OK` (closing the non-detached controller); propagates `DEL_ONION` errors. |
| `redteam_tls_garbage_wrong_key_wrong_acceptance_and_recovery` | Rejects cleartext HTTP garbage, stalled partial TLS records, wrong server/client Ed25519 keys, and a malicious server sending `0x00` acceptance byte followed by a valid `Hello`; verifies listener recovers and accepts a subsequent valid pinned client. |
| `redteam_header_bombs_truncation_and_poisoning` | Rejects 5-byte truncated headers, bad magic/version/unknown types, 4 GiB / 64 MiB / 4 MiB+1 over-cap headers from the 12-byte header alone, quota bombs before reading body, and verifies full quota release plus stream poisoning to `Closed`. |
| `redteam_malformed_tensor_schema_flags_and_lengths` | Repairs descriptor CRC32C to exercise deep semantic checks: reserved flags, mutually exclusive `DENSE \| TOP_K`, rank 0/5, zero dim, `u32` shape overflow, dtype/data-byte mismatch, invalid dtype tag, reserved descriptor byte, bad CRC, trailing bytes, and truncated data. |
| `redteam_bad_hello_payload_and_client_frame_errors` | Rejects oversized/trailing `Hello` immediately without waiting for remaining bytes, coalesced `Hello` + `ShardFetch`, cross-session nonce mismatches in both directions, mid-body truncation (verifying quota release), and mirrored attacks from a raw malicious TLS server. |
| `redteam_chunk_boundaries_quota_and_frame_limits` | Tests chunk split boundaries (`0`, `1`, `1023`, `1024`, `1025`, `4096` with `chunk_bytes = 1024`), exact `max_payload` vs. `+1`, and wire-size parity for all optional tensor and `LogitsOut` variants. |
| `redteam_shared_quota_race_never_oversubscribes` | Barrier-synchronized 32-thread contention test against a 1,000-byte shared `SessionQuota`, proving total reserved bytes never exceed the budget and release completely. |
| `redteam_key_files_and_cookie_hygiene` | Tests `0600` save/load, no-overwrite, dangling-symlink save refusal, symlink read refusal, hardlink (`nlink = 2`) refusal, `0644`/`0640`/`0700` mode rejection, 31/33-byte lengths, non-blocking FIFO rejection, cookie reader parity, and `spawn` rejection of symlink/file/`0750` data directories. |
| `redteam_torrc_policy_and_striping` | Audits every hardened `torrc` directive, guard counts for `PolicyA`/`PolicyB`, striping bounds (`q in 1..=4`, `s in 1..=2`), and `slot < 4`. |
| `redteam_s1_no_syscalls_for_policy_refusals` | Seccomp-trapped verification that wrong pin, port-0 listen, clearnet-onion parse, malformed auth, and isolation reuse all refuse locally with zero network syscalls. |

---

## 6. File & Test Map

All 13 files added by Issue #21 live strictly under `crates/pu-net/`:

| File | Responsibility |
| --- | --- |
| [`crates/pu-net/Cargo.toml`](../../crates/pu-net/Cargo.toml) | Crate manifest: `rustls` (no default features, `aws_lc_rs`, `prefer-post-quantum`), `ed25519-dalek` (`zeroize`), `blake3`, `sha2`, `sha3`, `pu-proto`, Unix `rustix`, and Linux test `seccompiler`. |
| [`crates/pu-net/TRANSPORT.md`](../../crates/pu-net/TRANSPORT.md) | Crate-level rustdoc guide (included by `src/lib.rs` and compile-checked as a doc-test). |
| [`crates/pu-net/src/lib.rs`](../../crates/pu-net/src/lib.rs) | `#![forbid(unsafe_code)]`, public re-exports, and the 13-variant `NetError` enum. |
| [`crates/pu-net/src/address.rs`](../../crates/pu-net/src/address.rs) | `OnionV3Addr` (56-char base32 + SHA3-256 v3 checksum) and `LoopbackProxyAddr` (strict numeric `127.0.0.1` / `[::1]`). |
| [`crates/pu-net/src/identity.rs`](../../crates/pu-net/src/identity.rs) | `NodeIdentity`, `PeerId`, Tor 64-byte clamped expanded secret, and Unix `0600` `save` / `load` / `read_secret`. |
| [`crates/pu-net/src/socks.rs`](../../crates/pu-net/src/socks.rs) | `StreamRole`, `Striping`, BLAKE3 `"pu-tor-iso-v1"` `IsolationCred`, and strict RFC 1928/1929 SOCKS5 client. |
| [`crates/pu-net/src/control.rs`](../../crates/pu-net/src/control.rs) | `GuardPolicy`, `TorConfig`, hardened `torrc`, `TorBackend` trait, `CTorBackend`, `Supervisor`, and cookie-authenticated ControlPort (`AUTHENTICATE`, `GETINFO`, `ADD_ONION`, `DEL_ONION`). |
| [`crates/pu-net/src/tls.rs`](../../crates/pu-net/src/tls.rs) | Mutual TLS 1.3 RFC 7250 raw Ed25519 public-key pinning, `0x01` acceptance byte, and 2 unit tests (`tls::tests`). |
| [`crates/pu-net/src/stream.rs`](../../crates/pu-net/src/stream.rs) | `TimedSocket`, `TorStream`, `TorDialer`, `TorListener`, `FrameLimits`, `CancelHandle`, and `FramedPeerStream` (`PU01` framing, chunking, nonce binding, poisoning). |
| [`crates/pu-net/src/tests.rs`](../../crates/pu-net/src/tests.rs) | 7 unit tests: offline C-Tor lifecycle, dead proxy/control, SOCKS5 & ControlPort fault injection, checksum/peer-id, Unix key-file hygiene, `torrc` & striping bounds. |
| [`crates/pu-net/src/tests/harness.rs`](../../crates/pu-net/src/tests/harness.rs) | `#[cfg(test)]` loopback SOCKS5 + ControlPort relay and 6 integration-style unit tests including two-process four-stream tensor exchange (`two_process_exchange`), key mismatch, quotas, and cancellation. |
| [`crates/pu-net/tests/s1.rs`](../../crates/pu-net/tests/s1.rs) | 1 integration test: Linux `seccomp` network-syscall tripwire for `S1` policy refusals. |
| [`crates/pu-net/tests/redteam_issue_21.rs`](../../crates/pu-net/tests/redteam_issue_21.rs) | 15 permanent adversarial red-team regression tests covering parsing, isolation, SOCKS5, ControlPort, TLS pinning, framing/OOM, chunking, concurrency, file hygiene, and syscalls. |

### Verification commands

```sh
cargo test -p pu-net            # 15 unit + 1 S1 + 15 red-team + 1 doc-test
python3 check.py                # repository docs, links, anchors & mission parity
git diff --check                # whitespace / merge-marker check
```

[Architecture](../../ARCHITECTURE.md) · [Invariants](../../INVARIANTS.md) · [Protocol](../PROTOCOL.md) · [`pu-proto`](pu-proto.md) · [Security](../../SECURITY.md) · [Roadmap](../../ROADMAP.md)

//! One ReserveKv echo per pinned stream. A request names the first layer in
//! its assigned span. Responses stream in layer order (stage_id = layer index),
//! one PU01 cut per opaque state anchor. No extra round trip per layer.
use crate::{Boundary, ClientError, Donor, Manifest, Snapshot, StagePool};
use pu_net::{
    CancelHandle, FrameLimits, FramedPeerStream, IsolationCred, PeerId, StreamRole, TorDialer,
};
use pu_proto::{Cut, Frame, MsgType, SessionMeta, SessionQuota, MAX_VERIFY_FRAME_BYTES};
use pu_verify::{ArithmeticClass, ExactVerifier, StepEvidence, VerifyVerdict};
use std::{
    sync::{mpsc, Arc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

pub(crate) enum Fault {
    Local(ClientError),
    Peer(PeerId),
}
impl From<ClientError> for Fault {
    fn from(value: ClientError) -> Self {
        Self::Local(value)
    }
}
type Rpc<T> = Result<T, Fault>;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(u64::MAX, |d| d.as_millis() as u64)
}

// pu-net owns all I/O. Its cancellation handles interrupt even a blocked
// read_exact. Use one absolute monotonic budget across send, stale drops and
// both replies; wall-clock shifts must not extend an RPC.
fn bounded<T>(
    handles: Vec<CancelHandle>,
    budget: Duration,
    work: impl FnOnce(Instant) -> Rpc<T>,
) -> Rpc<T> {
    let end = Instant::now() + budget;
    thread::scope(|scope| {
        let (done, wait) = mpsc::channel::<()>();
        thread::Builder::new()
            .spawn_scoped(scope, move || {
                if let Err(mpsc::RecvTimeoutError::Timeout) =
                    wait.recv_timeout(end.saturating_duration_since(Instant::now()))
                {
                    for handle in handles {
                        handle.cancel();
                    }
                }
            })
            .map_err(|_| ClientError::Runtime)?;
        let result = work(end);
        drop(done);
        result
    })
}

pub(super) fn current(actual: &SessionMeta, expected: &SessionMeta, now: u64) -> bool {
    actual == expected
        && actual
            .validate_freshness(
                &expected.session_nonce,
                expected.attempt_id,
                expected.generation,
                now,
            )
            .is_ok()
}

// Keep the local monotonic limit independent of both the peer's timestamp
// and the scheduling of the cancellation thread.
#[derive(Clone, Copy)]
struct Expected {
    meta: SessionMeta,
    end: Instant,
}

impl Expected {
    fn expired(self) -> bool {
        Instant::now() >= self.end || now_ms() >= self.meta.deadline_ms
    }
}

struct Link {
    stream: FramedPeerStream,
    peer: PeerId,
    class: ArithmeticClass,
    assignment: SessionMeta,
}

impl Link {
    fn handle(&self) -> Rpc<CancelHandle> {
        self.stream
            .cancel_handle()
            .map_err(|_| Fault::Peer(self.peer))
    }

    fn send(&mut self, frame: &Frame) -> Rpc<()> {
        self.stream
            .write_frame(frame)
            .map_err(|_| Fault::Peer(self.peer))
    }

    fn receive<T>(
        &mut self,
        kind: MsgType,
        expected: Expected,
        consume: impl FnOnce(&Frame) -> Rpc<T>,
    ) -> Rpc<T> {
        let failed = || Fault::Peer(self.peer);
        loop {
            if expected.expired() {
                return Err(failed());
            }
            let reply = self.stream.read_frame().map_err(|_| failed())?;
            let meta = reply.session_meta().ok_or_else(failed)?;
            if Instant::now() >= expected.end {
                return Err(failed());
            }
            if !current(meta, &expected.meta, now_ms()) {
                continue;
            }
            if reply.msg_type() != kind {
                return Err(failed());
            }
            return consume(&reply);
        }
    }

    fn evidence<T>(
        &mut self,
        kind: MsgType,
        expected: Expected,
        consume: impl FnOnce(StepEvidence<'_>) -> Rpc<T>,
    ) -> Rpc<T> {
        let (peer, class) = (self.peer, self.class);
        self.receive(kind, expected, |frame| {
            let evidence = StepEvidence::from_response(frame, peer, class, [0; 8], None, None)
                .map_err(|_| Fault::Peer(peer))?;
            consume(evidence)
        })
    }

    fn reserve(&mut self, max_tokens: u32, timeout: Duration) -> Rpc<()> {
        bounded(vec![self.handle()?], timeout, |end| {
            let meta = SessionMeta {
                deadline_ms: now_ms().saturating_add(timeout.as_millis() as u64),
                ..self.assignment
            };
            let request = Frame::ReserveKv { meta, max_tokens };
            self.send(&request)?;
            let peer = self.peer;
            self.receive(MsgType::ReserveKv, Expected { meta, end }, |reply| {
                if *reply != request {
                    return Err(Fault::Peer(peer));
                }
                Ok(())
            })
        })
    }
}

// Both frame permits remain charged during comparison. Only verified data
// reaches the callback, including when rebuilding a cache after a restart.
fn verified_layer(
    primary: &mut Link,
    audit: &mut Link,
    expected: Expected,
    boundary: Boundary,
    replay_anchor: Option<[u8; 32]>,
    accept: impl FnOnce(&Cut),
) -> Rpc<()> {
    let validate = |e: &StepEvidence<'_>| {
        if !boundary.accepts(e.cut, expected.meta.seq_pos)
            || replay_anchor.is_some_and(|anchor| anchor != e.cut.kv_anchor)
            || expected.expired()
        {
            return Err(Fault::Peer(e.peer));
        }
        Ok(())
    };
    primary.evidence(MsgType::ForwardResp, expected, |left| {
        validate(&left)?;
        audit.evidence(MsgType::VerifyResp, expected, |right| {
            validate(&right)?;
            if ExactVerifier::verify(&left, &right) != Ok(VerifyVerdict::Match) {
                // pu-verify checks digest equality before numeric validity. On
                // disagreement only, isolate each sender's layout and finite
                // value checks. Self-comparison can reject, never authorize.
                for evidence in [&left, &right] {
                    if ExactVerifier::verify(evidence, evidence) != Ok(VerifyVerdict::Match) {
                        return Err(Fault::Peer(evidence.peer));
                    }
                }
                // Two individually valid but different results: replace the
                // primary under the exact-replay policy.
                return Err(Fault::Peer(left.peer));
            }
            if expected.expired() {
                return Err(Fault::Peer(left.peer));
            }
            accept(left.cut);
            Ok(())
        })
    })
}

pub(crate) struct Route {
    dialer: TorDialer,
    limits: FrameLimits,
    links: Vec<Link>,
    timeout: Duration,
}

impl Route {
    pub fn new(dialer: TorDialer, timeout: Duration) -> crate::Result<Self> {
        if timeout < Duration::from_millis(1) || timeout > Duration::from_secs(120) {
            return Err(ClientError::InvalidPlan);
        }
        let quota = Arc::new(SessionQuota::new(MAX_VERIFY_FRAME_BYTES * 2));
        Ok(Self {
            dialer,
            limits: FrameLimits::new(MAX_VERIFY_FRAME_BYTES, quota)
                .map_err(|_| ClientError::InvalidPlan)?,
            links: Vec::new(),
            timeout,
        })
    }

    pub fn admit(&mut self, pools: &mut [StagePool], state: &Snapshot, max_tokens: u32) -> Rpc<()> {
        for pool in pools.iter_mut() {
            pool.replace_banned(&state.banned_peers)?;
        }
        for pool in pools {
            // IsolationCred is deterministic in (nonce, role, slot) and pu-net
            // binds the frame nonce to it. Derive a fresh sub-session per
            // attempt and span. Primary and audit use distinct SOCKS roles.
            let mut hash = blake3::Hasher::new_derive_key("pu-client-assignment-v1");
            hash.update(&state.session_nonce)
                .update(&state.generation.to_le_bytes())
                .update(&state.attempt_id.to_le_bytes())
                .update(&pool.layers.start.to_le_bytes());
            let assignment = SessionMeta {
                session_nonce: *hash.finalize().as_bytes().first_chunk().unwrap(),
                generation: state.generation,
                attempt_id: state.attempt_id,
                stage_id: pool.layers.start,
                seq_pos: 0,
                deadline_ms: 0,
            };
            for (peer, role) in [
                (&pool.primary, StreamRole::Activation),
                (&pool.verifier, StreamRole::Audit),
            ] {
                self.connect(peer, role, assignment)?;
                self.links
                    .last_mut()
                    .unwrap()
                    .reserve(max_tokens, self.timeout)?;
            }
        }
        Ok(())
    }

    fn connect(&mut self, donor: &Donor, role: StreamRole, assignment: SessionMeta) -> Rpc<()> {
        let iso = IsolationCred::new(assignment.session_nonce, role, 0)
            .map_err(|_| ClientError::Runtime)?;
        let peer = donor.peer_id();
        let stream = self
            .dialer
            .dial_peer(
                &donor.address,
                &donor.address.ed25519_pubkey(),
                &iso,
                self.limits.clone(),
            )
            .map_err(|_| Fault::Peer(peer))?;
        self.links.push(Link {
            stream,
            peer,
            class: donor.class,
            assignment,
        });
        Ok(())
    }

    /// C0-direct, downstream first. No relaying through the failed stage and
    /// no dependency on acknowledgements. Close all circuits even on timeout.
    pub fn cancel(&mut self, position: u32) {
        let mut links = std::mem::take(&mut self.links);
        if links.is_empty() {
            return;
        }
        let timeout = self.timeout.min(Duration::from_secs(1));
        let deadline_ms = now_ms().saturating_add(timeout.as_millis() as u64);
        let handles = links.iter().filter_map(|l| l.handle().ok()).collect();
        let _ = bounded(handles, timeout, |_| {
            for link in links.iter_mut().rev() {
                let meta = SessionMeta {
                    seq_pos: position,
                    deadline_ms,
                    ..link.assignment
                };
                let _ = link.send(&Frame::Cancel { meta });
            }
            Ok(())
        });
    }

    pub fn forward(
        &mut self,
        pools: &[StagePool],
        manifest: &Manifest,
        position: u32,
        mut input: Cut,
        anchors: &mut [[u8; 32]],
        replay_target: Option<&[[u8; 32]]>,
    ) -> Rpc<Cut> {
        let (pairs, rest) = self.links.as_chunks_mut::<2>();
        if !rest.is_empty() || pairs.len() != pools.len() {
            return Err(ClientError::InvalidStateTransition.into());
        }
        for (pool, [primary, audit]) in pools.iter().zip(pairs) {
            let meta = SessionMeta {
                seq_pos: position,
                deadline_ms: now_ms().saturating_add(self.timeout.as_millis() as u64),
                ..primary.assignment
            };
            // Input anchors name this stage's previous cache, not the output
            // of its upstream neighbor. Never forward logits or sampled IDs.
            input.kv_anchor = anchors[pool.layers.end as usize - 1];
            input = bounded(
                vec![primary.handle()?, audit.handle()?],
                self.timeout,
                |end| {
                    let request = Frame::ForwardReq { meta, cut: input };
                    primary.send(&request)?;
                    let Frame::ForwardReq { cut, .. } = request else {
                        unreachable!()
                    };
                    audit.send(&Frame::VerifyReq { meta, cut })?;
                    let mut output = None;
                    for layer in pool.layers.clone() {
                        let i = layer as usize;
                        let expected = Expected {
                            meta: SessionMeta {
                                stage_id: layer,
                                ..meta
                            },
                            end,
                        };
                        verified_layer(
                            primary,
                            audit,
                            expected,
                            manifest.layers[i].output,
                            replay_target.map(|target| target[i]),
                            |cut| {
                                anchors[i] = cut.kv_anchor;
                                if layer + 1 == pool.layers.end {
                                    output = Some(copy_boundary(cut));
                                }
                            },
                        )?;
                    }
                    output.ok_or(Fault::Local(ClientError::InvalidPlan))
                },
            )?;
        }
        Ok(input)
    }
}

// ReceivedFrame borrows its stream's quota. Keep only the verified final
// boundary for the next hop; all other evidence dies with the permits.
fn copy_boundary(cut: &Cut) -> Cut {
    fn copy(t: &pu_proto::TensorCut) -> pu_proto::TensorCut {
        pu_proto::TensorCut {
            dtype: t.dtype,
            shape: t.shape.clone(),
            data: t.data.clone(),
        }
    }
    Cut {
        hidden_states: copy(&cut.hidden_states),
        position_ids: copy(&cut.position_ids),
        moe_expert_ids: cut.moe_expert_ids.as_ref().map(copy),
        moe_router_weights: cut.moe_router_weights.as_ref().map(copy),
        kv_anchor: cut.kv_anchor,
        draft_mask: None,
        logits_out: None,
    }
}

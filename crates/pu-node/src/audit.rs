// Policy-aware entry points in pu-client's route module. Keep both quota
// permits until verification ends; no disputed layer reaches the next span.
use super::{assignment, bounded, copy_boundary, now_ms, Dispute, Expected, Fault, Route, Rpc};
use crate::{
    client::Local,
    pilot::{Measurement, Trial},
    verify::{self, CheckError, Policy},
    worker, ClientError, Snapshot, StagePool,
};
use pu_net::{FrameLimits, StreamRole, TorDialer};
use pu_proto::{Cut, Frame, MsgType, SessionMeta, SessionQuota};
use pu_verify::StepEvidence;
use std::{sync::Arc, time::Duration};

impl Expected {
    // Link::receive already enforces both deadlines on peer I/O. Expiry
    // during local validation cannot identify a faulty endpoint.
    fn local<T>(self, result: Rpc<T>) -> Rpc<T> {
        if self.expired() {
            return Err(ClientError::Runtime.into());
        }
        result
    }

    fn verdict(
        self,
        policy: &Policy,
        stage: u16,
        primary: &StepEvidence,
        checker: &StepEvidence,
    ) -> Rpc<bool> {
        let result = policy.accepts(stage, primary, checker);
        self.local(result.map_err(Fault::from))
    }
}

#[cfg(test)]
#[test]
fn timely_matching_responses_with_late_local_verdict_do_not_ban_or_commit() {
    use crate::{tests::class, CommitJournal, Mode};
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("commit");
    let mut journal = CommitJournal::create(&path, [1; 32], [2; 32], 1, &[3]).unwrap();
    let policy = Policy::new(Mode::Exact, 1., 1).unwrap();
    // Model two completed reads, then a verdict after just one clock's
    // deadline. No sleep or scheduler race determines either outcome.
    let now = Instant::now();
    let arrival = now - Duration::from_millis(1);
    for (end, deadline_ms) in [(now, u64::MAX), (now + Duration::from_secs(60), 110)] {
        let meta = SessionMeta {
            deadline_ms,
            ..crate::tests::meta()
        };
        let cut = || crate::model::row(&1f32.to_le_bytes(), 0, 1);
        let primary = Frame::ForwardResp { meta, cut: cut() };
        let checker = Frame::VerifyResp { meta, cut: cut() };
        let evidence = |frame, peer| {
            StepEvidence::from_response(frame, peer, class(), [0; 8], None, None).unwrap()
        };
        let left = evidence(&primary, [1; 32]);
        let right = evidence(&checker, [2; 32]);
        for reply in [left, right] {
            assert!(super::current(&reply.meta, &meta, 100) && arrival < end);
        }
        assert!(policy.accepts(0, &left, &right).unwrap());
        let result = Expected { meta, end }
            .verdict(&policy, 0, &left, &right)
            .and_then(|_| journal.commit(4, &[[5; 32]]).map_err(Fault::from));
        assert!(matches!(result, Err(Fault::Local(ClientError::Runtime))));
    }
    drop(journal);
    let journal = CommitJournal::recover(path).unwrap();
    assert!(journal.snapshot().generated_tokens().is_empty());
    assert!(journal.snapshot().banned_peers.is_empty());
    assert_eq!(journal.snapshot().generation, 0);
}

// Keep position, router evidence and anchors unchanged. Only one FP32
// sign bit differs between the paired clean and faulty observations.
fn perturbed(input: &Cut) -> Cut {
    let mut cut = copy_boundary(input);
    cut.hidden_states.data[3] ^= 0x80;
    cut
}

impl From<CheckError> for Fault {
    fn from(error: CheckError) -> Self {
        match error {
            CheckError::InvalidEvidence(peer) => Self::Peer(peer),
            CheckError::Local => Self::Local(ClientError::Runtime),
        }
    }
}

pub(crate) struct Audit {
    pub policy: Policy,
    pub measurement: Measurement,
}

impl Route {
    pub(crate) fn for_model(
        dialer: TorDialer,
        timeout: Duration,
        model: &crate::model::Model,
    ) -> crate::Result<Self> {
        let mut route = Self::new(super::pu_net::TorDialer(dialer), timeout)?;
        let cap = model.frame_limit();
        // Two charged replies (primary and audit), each at most one row.
        route.limits = FrameLimits::new(cap, Arc::new(SessionQuota::new(2 * cap)))
            .map_err(|_| ClientError::InvalidPlan)?;
        Ok(route)
    }

    pub(super) fn admission_timeout(&self) -> Duration {
        self.timeout.max(Duration::from_secs(30))
    }

    // Dial first so independent sandboxes can load concurrently, including
    // during dispute replay. Never mutate the route's decode timeout.
    pub(super) fn reserve_pairs(
        &mut self,
        pools: &[StagePool],
        state: &Snapshot,
        limit: u32,
        scope: &[u8],
    ) -> Rpc<()> {
        let timeout = self.admission_timeout();
        for pool in pools {
            let meta = assignment(state, pool.layers.start, scope);
            for (peer, role) in [
                (&pool.primary, StreamRole::Activation),
                (&pool.verifier, StreamRole::Audit),
            ] {
                let mut link = self.connect(peer, role, meta)?;
                link.stream.span = pool.layers.len();
                self.links.push(link);
            }
        }
        for link in &mut self.links {
            link.reserve(limit, timeout)?;
        }
        Ok(())
    }

    pub(crate) fn reserve_all(
        &mut self,
        pools: &[StagePool],
        state: &Snapshot,
        limit: u32,
    ) -> Rpc<()> {
        self.reserve_pairs(pools, state, limit, b"")
    }

    pub(crate) fn cancel_all(&mut self) {
        let mut links = std::mem::take(&mut self.links);
        if links.is_empty() {
            return;
        }
        // Deliver every downstream Cancel before draining any in-flight
        // replies. Both passes share a single bounded teardown budget.
        let budget = self.timeout.min(Duration::from_secs(1));
        let deadline_ms = now_ms().saturating_add(budget.as_millis() as u64);
        let handles = links.iter().filter_map(|link| link.handle().ok()).collect();
        let _ = bounded(handles, budget, |_| {
            for link in links.iter_mut().rev() {
                // The cursor adapter supplies the actual position per stream.
                let meta = SessionMeta {
                    deadline_ms,
                    ..link.assignment
                };
                let _ = link.send(&Frame::Cancel { meta });
            }
            for link in &mut links {
                link.stream.discard_pending();
            }
            Ok(())
        });
    }
}

impl Audit {
    pub(crate) fn row(
        &mut self,
        route: &mut Route,
        local: &Local<'_>,
        pools: &[StagePool],
        state: &Snapshot,
        (pos, token): (u32, u32),
        anchors: &mut [[u8; 32]],
    ) -> Rpc<Cut> {
        let mut input = crate::embedded_row(local, token, pos)?;
        let target = state.replay_target(pos);
        let timeout = route.timeout;
        let (pairs, remainder) = route.links.as_chunks_mut::<2>();
        if !remainder.is_empty() || pairs.len() != pools.len() {
            return Err(ClientError::InvalidStateTransition.into());
        }
        for (index, (pool, [primary, checker])) in pools.iter().zip(pairs).enumerate() {
            let stage = index as u16;
            let last = usize::from(pool.layers.end - 1);
            input.kv_anchor = anchors[last];
            let meta = SessionMeta {
                seq_pos: pos,
                deadline_ms: now_ms().saturating_add(timeout.as_millis() as u64),
                ..primary.assignment
            };
            input = bounded(vec![primary.handle()?, checker.handle()?], timeout, |end| {
                let request = Frame::ForwardReq { meta, cut: input };
                if index == 0 {
                    self.measurement
                        .invert(&request, &mut local.boundary.borrow_mut(), token)
                        .map_err(|_| ClientError::LocalModel)?;
                }
                let deadline = Expected { meta, end };
                deadline.local(Ok(()))?;
                primary.send(&request)?;
                let Frame::ForwardReq { cut, .. } = request else {
                    unreachable!()
                };
                let request = Frame::VerifyReq { meta, cut };
                checker.send(&request)?;
                let Frame::VerifyReq { cut: ref input, .. } = request else {
                    unreachable!()
                };
                let mut output = None;
                for id in pool.layers.clone() {
                    let expected = Expected {
                        meta: SessionMeta {
                            stage_id: id,
                            ..meta
                        },
                        end,
                    };
                    let i = usize::from(id);
                    // The position chain is deterministic, not an opaque vote.
                    // Reject a bad primary before waiting for a second peer.
                    let next = worker::anchor(anchors[i], expected.meta);
                    let check = |e: &StepEvidence<'_>| {
                        if !verify::valid(local.model, e.cut, expected.meta)
                            || e.cut.kv_anchor != next
                            || target.is_some_and(|a| a[i] != e.cut.kv_anchor)
                        {
                            return Err(Fault::Peer(e.peer));
                        }
                        Ok(())
                    };
                    primary.evidence(MsgType::ForwardResp, expected, |left| {
                        expected.local(check(&left))?;
                        checker.evidence(MsgType::VerifyResp, expected, |right| {
                            expected.local(check(&right))?;
                            let mut left = left;
                            let modified;
                            if id == pool.layers.start {
                                if self.measurement.trial == Some(Trial::Control) {
                                    let fault = (stage == crate::pilot::TARGET)
                                        .then(|| perturbed(left.cut));
                                    // Persist the paired verdict on the private pilot pipe
                                    // before the production gate can abort this row.
                                    if let Some(probe) =
                                        self.policy.probe(stage, &left, &right, fault.as_ref())?
                                    {
                                        self.measurement
                                            .observe(probe)
                                            .map_err(|_| ClientError::Runtime)?;
                                    }
                                }
                                if self.measurement.inject(stage, pos) {
                                    modified = perturbed(left.cut);
                                    left.cut = &modified;
                                }
                            }
                            if !expected.verdict(&self.policy, stage, &left, &right)? {
                                // A locally replayed reference is trusted. Two remote
                                // peers instead require an independent witness.
                                if matches!(
                                    pool.verifier.address,
                                    crate::replay::Endpoint::Local(_)
                                ) {
                                    return Err(Fault::Peer(left.peer));
                                }
                                return Err(Fault::Dispute(Box::new(Dispute {
                                    layer: id,
                                    position: pos,
                                    request: copy_boundary(input),
                                    primary: copy_boundary(left.cut),
                                    audit: copy_boundary(right.cut),
                                })));
                            }
                            if let Some(log) = &mut self.measurement.transcript {
                                log.verified(left.meta, left.cut)?;
                            }
                            anchors[i] = left.cut.kv_anchor;
                            if i == last {
                                let mut boundary = copy_boundary(left.cut);
                                boundary.moe_expert_ids = None;
                                boundary.moe_router_weights = None;
                                output = Some(boundary);
                            }
                            Ok(())
                        })
                    })?;
                    deadline.local(Ok(()))?;
                }
                output.ok_or(Fault::Local(ClientError::InvalidPlan))
            })?;
        }
        if target.is_some() {
            if let Some(log) = &mut self.measurement.transcript {
                log.compare(
                    state.generation,
                    state.committed_prefix.len(),
                    anchors.len(),
                )?;
            }
        }
        Ok(input)
    }
}

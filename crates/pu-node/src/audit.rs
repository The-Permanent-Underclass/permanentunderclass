// Policy-aware entry points in pu-client's route module. Keep both quota
// permits until verification ends; no disputed layer reaches the next span.
use super::{assignment, bounded, copy_boundary, now_ms, Dispute, Expected, Fault, Route, Rpc};
use crate::{
    client::Local,
    pilot::{Measurement, Trial},
    verify::{self, Policy},
    ClientError, Snapshot, StagePool,
};
use pu_net::StreamRole;
use pu_proto::{Cut, Frame, MsgType, SessionMeta};
use std::time::Duration;

pub(crate) struct Audit {
    pub policy: Policy,
    pub measurement: Measurement,
}

impl Route {
    // Launch the independent sandboxes concurrently. A cold start has its own
    // admission deadline; it is not governed by the decode ITL budget.
    pub(crate) fn reserve_all(
        &mut self,
        pools: &[StagePool],
        state: &Snapshot,
        limit: u32,
    ) -> Rpc<()> {
        if self.timeout >= Duration::from_secs(30) {
            return self.admit(pools, state, limit);
        }
        for pool in pools {
            let meta = assignment(state, pool.layers.start, b"");
            for (peer, role) in [
                (&pool.primary, StreamRole::Activation),
                (&pool.verifier, StreamRole::Audit),
            ] {
                self.links.push(self.connect(peer, role, meta)?);
            }
        }
        for link in &mut self.links {
            link.reserve(limit, self.timeout.max(Duration::from_secs(30)))?;
        }
        Ok(())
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
                    primary.evidence(MsgType::ForwardResp, expected, |left| {
                        checker.evidence(MsgType::VerifyResp, expected, |right| {
                            for e in [&left, &right] {
                                if !verify::valid(local.model, e.cut, expected.meta)
                                    || target.is_some_and(|a| a[i] != e.cut.kv_anchor)
                                {
                                    return Err(Fault::Peer(e.peer));
                                }
                            }
                            let mut left = left;
                            let mut modified;
                            if id == pool.layers.start {
                                if self.measurement.trial == Some(Trial::Control) {
                                    self.policy
                                        .probe(stage, &left, &right)
                                        .map_err(|_| ClientError::Runtime)?;
                                }
                                if self.measurement.inject(stage, pos) {
                                    modified = copy_boundary(left.cut);
                                    verify::perturb(&mut modified);
                                    left.cut = &modified;
                                }
                            }
                            if left.cut.kv_anchor != right.cut.kv_anchor
                                || (self.policy.selected(pos, stage)
                                    && !self
                                        .policy
                                        .compare(&left, &right)
                                        .map_err(|_| ClientError::Runtime)?)
                            {
                                return Err(Fault::Dispute(Box::new(Dispute {
                                    layer: id,
                                    position: pos,
                                    request: copy_boundary(input),
                                    primary: copy_boundary(left.cut),
                                    audit: copy_boundary(right.cut),
                                })));
                            }
                            if expected.expired() {
                                return Err(Fault::Peer(left.peer));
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
                }
                output.ok_or(Fault::Local(ClientError::InvalidPlan))
            })?;
        }
        Ok(input)
    }
}

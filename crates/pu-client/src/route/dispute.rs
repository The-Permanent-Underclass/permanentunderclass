//! A dispute is evidence for exclusion only. Never commit, sample, recurse
//! into another dispute, or carry these scratch reservations into failover.
use super::{assignment, bounded, copy_boundary, now_ms, Expected, Fault, Link, Route, Rpc};
use crate::{embedded_row, ClientError, Donor, LocalModel, Snapshot, StagePool};
use pu_net::{PeerId, StreamRole};
use pu_proto::{Cut, Frame, MsgType, SessionMeta};
use pu_verify::{ExactVerifier, StepEvidence, VerifyVerdict};

const UNRESOLVED: ClientError = ClientError::UnresolvedDispute;
const SCOPE: &[u8] = b"dispute";

#[cfg(test)]
#[test]
fn retry_rotates_witness_scope_without_advancing_the_prefix() {
    use crate::CommitJournal;
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let mut journal = CommitJournal::create(&path, [1; 32], [2; 32], 2, &[3]).unwrap();
    journal.commit(4, &[[5; 32], [6; 32]]).unwrap();
    let original = assignment(journal.snapshot(), 1, b"");
    let first = assignment(journal.snapshot(), 1, SCOPE);
    assert!(original.session_nonce != first.session_nonce);
    journal.rotate(Some([7; 32])).unwrap();
    drop(journal);

    let journal = CommitJournal::recover(path).unwrap();
    let saved = journal.snapshot();
    let retry = assignment(saved, 1, SCOPE);
    assert_eq!(retry.generation, first.generation + 1);
    assert!(retry.attempt_id != first.attempt_id);
    assert!(retry.session_nonce != first.session_nonce);
    assert!(saved.banned_peers == [[7; 32]]);
    assert!(saved.committed_prefix == [3, 4]);
    assert!(saved.kv_anchors == [[5; 32], [6; 32]]);
    assert_eq!(saved.sampler_state.draws, 1);
}

pub(crate) struct Dispute {
    pub(super) layer: u16,
    pub(super) position: u32,
    pub(super) request: Cut,
    pub(super) primary: Cut,
    pub(super) audit: Cut,
}

impl Route {
    /// One isolated challenge. Preserve peer attribution for the coordinator
    /// and release every scratch reservation before returning any verdict.
    pub(crate) fn challenge(
        &mut self,
        pools: &[StagePool],
        state: &Snapshot,
        model: &impl LocalModel,
        dispute: &Dispute,
    ) -> Rpc<PeerId> {
        let index = pools
            .iter()
            .position(|p| p.layers.contains(&dispute.layer))
            .ok_or(UNRESOLVED)?;
        let (upstream, rest) = pools.split_at(index);
        let pool = &rest[0];
        // Admission has already checked disjoint identities, class pins and
        // capacities and removed all durable bans from the standby pool.
        let standby = &pool.standbys[pool.standby_index()?];
        let max_tokens = model.manifest().max_tokens;
        let mut witness = self.connect(
            standby,
            StreamRole::Audit,
            assignment(state, pool.layers.start, SCOPE),
        )?;
        let result = witness
            .reserve(max_tokens, self.timeout)
            .and_then(|()| self.open_pairs(upstream, state, max_tokens, SCOPE))
            .and_then(|()| dispute.replay(self, &mut witness, upstream, pool, state, model));
        self.links.push(witness);
        self.cancel(state.committed_prefix.len() as u32);
        result
    }
}

impl Dispute {
    fn replay(
        &self,
        route: &mut Route,
        witness: &mut Link,
        upstream: &[StagePool],
        pool: &StagePool,
        state: &Snapshot,
        model: &impl LocalModel,
    ) -> Rpc<PeerId> {
        let manifest = model.manifest();
        let mut anchors = vec![[0; 32]; manifest.layers.len()];
        let last = usize::from(pool.layers.end - 1);
        let timeout = route.timeout;
        let mut decision = None;
        let mut audit_row = |pos: u32, cut, anchors: &mut [[u8; 32]]| {
            let target = state.replay_target(pos);
            let meta = SessionMeta {
                seq_pos: pos,
                deadline_ms: now_ms().saturating_add(timeout.as_millis() as u64),
                ..witness.assignment
            };
            bounded(vec![witness.handle()?], timeout, |end| {
                witness.send(&Frame::VerifyReq { meta, cut })?;
                for layer in pool.layers.clone() {
                    let j = usize::from(layer);
                    let expected = Expected {
                        meta: SessionMeta {
                            stage_id: layer,
                            ..meta
                        },
                        end,
                    };
                    witness.evidence(MsgType::VerifyResp, expected, |e| {
                        if !manifest.layers[j].output.accepts(e.cut, pos)
                            || target.is_some_and(|a| a[j] != e.cut.kv_anchor)
                            || ExactVerifier::verify(&e, &e) != Ok(VerifyVerdict::Match)
                        {
                            return Err(Fault::Peer(e.peer));
                        }
                        anchors[j] = e.cut.kv_anchor;
                        if pos == self.position && layer == self.layer {
                            decision = Some(outlier(pool, &self.primary, &self.audit, &e)?);
                        }
                        Ok(())
                    })?;
                    if expected.expired() {
                        return Err(Fault::Peer(witness.peer));
                    }
                }
                Ok(())
            })
        };
        let prefix = state
            .committed_prefix
            .get(..self.position as usize)
            .ok_or(UNRESOLVED)?;
        for (i, &token) in prefix.iter().enumerate() {
            let pos = i as u32;
            let row = embedded_row(model, token, pos)?;
            let mut input = route.forward(
                upstream,
                manifest,
                pos,
                row,
                &mut anchors,
                state.replay_target(pos),
            )?;
            input.kv_anchor = anchors[last];
            audit_row(pos, input, &mut anchors)?;
        }
        // Challenge the identical verified input, not either disputed
        // response. Require the rebuilt cache to name the same state.
        if self.request.kv_anchor != anchors[last] {
            return Err(UNRESOLVED.into());
        }
        audit_row(self.position, copy_boundary(&self.request), &mut anchors)?;
        decision.ok_or(UNRESOLVED.into())
    }
}

// Link has checked freshness and the identity of each response in its own
// scope. Bind the two local reference cuts to this exact challenge operation;
// do not accept or re-read any frame from the cancelled streams.
fn outlier(pool: &StagePool, primary: &Cut, audit: &Cut, replay: &StepEvidence<'_>) -> Rpc<PeerId> {
    let compare = |donor: &Donor, cut: &Cut| {
        let reference = StepEvidence {
            peer: donor.peer_id(),
            arith_class: donor.class,
            cut,
            ..*replay
        };
        ExactVerifier::verify(&reference, replay)
    };
    use VerifyVerdict::{Match, Mismatch};
    match (
        compare(&pool.primary, primary),
        compare(&pool.verifier, audit),
    ) {
        (Ok(Match), Ok(Mismatch(_))) => Ok(pool.verifier.peer_id()),
        (Ok(Mismatch(_)), Ok(Match)) => Ok(pool.primary.peer_id()),
        _ => Err(UNRESOLVED.into()),
    }
}

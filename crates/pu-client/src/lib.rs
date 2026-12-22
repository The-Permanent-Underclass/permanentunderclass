//! Client-local inference boundary and durable, exact-replay PU01 sessions.
//! Supply a trusted [`LocalModel`] and a pinned [`StagePool`] for each span.
//! [`FailoverCoordinator::reveal_token`] is the sole output path. A journal is
//! private plaintext: place it in an owner-only directory on durable storage.
//! After a crash use [`CommitJournal::recover`], catch up from the consumer's
//! cursor in [`Snapshot::generated_tokens`], then call [`Plan::resume`].
//!
//! # Stage contract
//! Assignments pin the full layer span and arithmetic class before dialing.
//! PU01 `ReserveKv` is acknowledged by an exact echo. One forward (or audit)
//! request names the first layer. The peer streams one response per layer in
//! order, using that layer's index as `stage_id` and its opaque state digest
//! as `kv_anchor`. Only the final verified boundary goes to the next span.
//! The wire session nonce is specific to the durable session, generation,
//! attempt and span; activation and audit use separate isolation roles.
//! A finite disagreement freezes both streams. A third same-class donor
//! independently rebuilds the span from the committed prefix and audits the
//! disputed request. Only a unique exact match identifies an outlier. Neither
//! disputed result is forwarded. If a witness disconnects, journal its ban
//! and retry the same challenge on a fresh isolated attempt. Local Tor failures
//! never evict a donor.
//!
//! # Testing
//! `cargo test -p pu-client` uses process-isolated workers behind a test-only
//! SOCKS/ControlPort relay. With `tor` installed it also checks offline onion
//! registration. Set `PU_NET_TEST_COOKIE`, `PU_NET_TEST_CONTROL` and
//! `PU_NET_TEST_SOCKS` as for pu-net's `two_process_exchange` to additionally
//! run the control, middle-process kill, auditor dispute and witness retry over
//! live onion circuits.
#![forbid(unsafe_code)]

mod journal;
mod model;
mod route;
#[cfg(test)]
mod tests;

pub use journal::{CommitJournal, Snapshot};
pub use model::*;
use pu_net::{PeerId, TorDialer};
use pu_proto::{Cut, DType, TensorCut};
use route::{Fault, Route};
use std::{path::Path, time::Duration};

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum ClientError {
    #[error("invalid session transition")]
    InvalidStateTransition,
    #[error("invalid manifest or assignment")]
    InvalidPlan,
    #[error("attested route required")]
    ConfidentialRouteUnavailable,
    #[error("local model failure")]
    LocalModel,
    #[error("context exhausted")]
    ContextLimit,
    #[error("journal unavailable")]
    JournalIo,
    #[error("journal integrity failure")]
    CorruptJournal,
    #[error("no eligible replacement")]
    StandbysExhausted,
    #[error("Tor unavailable")]
    TorUnavailable,
    #[error("Tor stream isolation required")]
    MissingStreamIsolation,
    #[error("unresolved exact replay dispute")]
    UnresolvedDispute,
    #[error("local runtime failure")]
    Runtime,
}

pub type Result<T> = std::result::Result<T, ClientError>;
fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|_| ClientError::Runtime)?;
    Ok(bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionState {
    Idle,
    Planned,
    Admitted,
    Provisional,
    Verified,
    Committed,
    Reconciled,
    FailoverRecovering,
    Aborted,
}

impl SessionState {
    pub fn transition(&mut self, next: Self) -> Result<()> {
        use SessionState::*;
        match (*self, next) {
            (Idle, Planned)
            | (Planned | FailoverRecovering, Admitted)
            | (Admitted | Reconciled, Provisional)
            | (Provisional, Verified)
            | (Verified, Committed)
            | (Committed, Reconciled)
            | (Provisional | Verified, FailoverRecovering)
            | (
                Idle | Planned | Admitted | Provisional | Verified | Committed | Reconciled
                | FailoverRecovering,
                Aborted,
            ) => {
                *self = next;
                Ok(())
            }
            _ => Err(ClientError::InvalidStateTransition),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    /// Network anonymity only. Donors can observe intermediate activations.
    NetworkAnonymous,
    Confidential,
}

pub struct Plan<M> {
    pub model: M,
    pub stages: Vec<StagePool>,
    pub tier: Tier,
    pub dialer: TorDialer,
    pub rpc_timeout: Duration,
}

/// A synchronous, single-writer session. No public provisional token accessor.
pub struct FailoverCoordinator<M> {
    state: SessionState,
    model: M,
    stages: Vec<StagePool>,
    route: Route,
    journal: CommitJournal,
    tail: Option<TensorCut>,
}

struct Candidate {
    token: u32,
    tail: TensorCut,
    anchors: Vec<[u8; 32]>,
}

impl<M: LocalModel> Plan<M> {
    fn validate(&self) -> Result<()> {
        if self.tier != Tier::NetworkAnonymous {
            return Err(ClientError::ConfidentialRouteUnavailable);
        }
        self.model.manifest().validate(&self.stages)
    }

    pub fn start(
        self,
        path: impl AsRef<Path>,
        prompt: &str,
        seed: [u8; 32],
    ) -> Result<FailoverCoordinator<M>> {
        self.validate()?;
        let manifest = self.model.manifest();
        let ids = self.model.tokenize(prompt)?;
        if ids.is_empty()
            || ids.len() >= manifest.max_tokens as usize
            || ids.iter().any(|&id| id >= manifest.vocab_size)
        {
            return Err(ClientError::LocalModel);
        }
        let route = Route::new(self.dialer, self.rpc_timeout)?;
        let journal = CommitJournal::create(
            path.as_ref(),
            manifest.model_id_hash,
            seed,
            manifest.layers.len() as u16,
            &ids,
        )?;
        FailoverCoordinator::planned(self.model, self.stages, route, journal)
    }

    pub fn resume(self, mut journal: CommitJournal) -> Result<FailoverCoordinator<M>> {
        self.validate()?;
        let manifest = self.model.manifest();
        let snapshot = journal.snapshot();
        if snapshot.model_id_hash != manifest.model_id_hash
            || snapshot.kv_anchors.len() != manifest.layers.len()
            || snapshot.committed_prefix.len() > manifest.max_tokens as usize
            || snapshot
                .committed_prefix
                .iter()
                .any(|&id| id >= manifest.vocab_size)
        {
            return Err(ClientError::InvalidPlan);
        }
        let route = Route::new(self.dialer, self.rpc_timeout)?;
        journal.rotate(None)?;
        FailoverCoordinator::planned(self.model, self.stages, route, journal)
    }
}

impl<M: LocalModel> FailoverCoordinator<M> {
    fn planned(
        model: M,
        stages: Vec<StagePool>,
        route: Route,
        journal: CommitJournal,
    ) -> Result<Self> {
        let mut state = SessionState::Idle;
        state.transition(SessionState::Planned)?;
        Ok(Self {
            state,
            model,
            stages,
            route,
            journal,
            tail: None,
        })
    }

    pub fn state(&self) -> SessionState {
        self.state
    }
    pub fn snapshot(&self) -> &Snapshot {
        self.journal.snapshot()
    }

    /// Verify and cache the next sampled row before sealing it, so anchors
    /// correspond to the entire committed prefix, including the revealed token.
    pub fn reveal_token(&mut self) -> Result<u32> {
        if self.state == SessionState::Aborted {
            return Err(ClientError::InvalidStateTransition);
        }
        let result = self.advance();
        if result.is_err() {
            self.state.transition(SessionState::Aborted)?;
            self.tail = None;
            self.route
                .cancel(self.journal.snapshot().committed_prefix.len() as u32);
        }
        result
    }

    fn advance(&mut self) -> Result<u32> {
        use SessionState::*;
        let pos = self.snapshot().committed_prefix.len() as u32;
        if pos >= self.model.manifest().max_tokens {
            return Err(ClientError::ContextLimit);
        }
        loop {
            let failed = match self.attempt() {
                Ok(Candidate {
                    token,
                    tail,
                    anchors,
                }) => {
                    self.state.transition(Verified)?;
                    self.journal.commit(token, &anchors)?;
                    self.state.transition(Committed)?;
                    self.tail = Some(tail);
                    self.state.transition(Reconciled)?;
                    return Ok(token);
                }
                Err(Fault::Local(error)) => return Err(error),
                Err(Fault::Peer(peer)) => {
                    self.freeze(pos)?;
                    peer
                }
                Err(Fault::Dispute(dispute)) => {
                    self.freeze(pos)?;
                    self.resolve_dispute(&dispute)?
                }
            };
            self.journal.rotate(Some(failed))?;
        }
    }

    fn resolve_dispute(&mut self, dispute: &route::Dispute) -> Result<PeerId> {
        // Stay frozen and retain the original evidence across retries. A lost
        // witness is not a vote, even if the original fault was transient.
        loop {
            match self
                .route
                .challenge(&self.stages, self.journal.snapshot(), &self.model, dispute)
            {
                Ok(outlier) => return Ok(outlier),
                Err(Fault::Peer(peer)) => {
                    self.journal.rotate(Some(peer))?;
                    self.exclude_banned()?;
                }
                Err(Fault::Local(error)) => return Err(error),
                // Conflicting upstream evidence cannot settle this challenge.
                Err(Fault::Dispute(_)) => return Err(ClientError::UnresolvedDispute),
            }
        }
    }

    fn exclude_banned(&mut self) -> Result<()> {
        let bans = &self.journal.snapshot().banned_peers;
        for pool in &mut self.stages {
            pool.replace_banned(bans)?;
        }
        Ok(())
    }

    fn freeze(&mut self, position: u32) -> Result<()> {
        // A failed reservation has no admitted attempt to freeze.
        if matches!(
            self.state,
            SessionState::Provisional | SessionState::Verified
        ) {
            self.state.transition(SessionState::FailoverRecovering)?;
        }
        self.tail = None;
        self.route.cancel(position);
        Ok(())
    }

    fn attempt(&mut self) -> std::result::Result<Candidate, Fault> {
        use SessionState::*;
        if matches!(self.state, Planned | FailoverRecovering) {
            self.exclude_banned()?;
            self.route.admit(
                &self.stages,
                self.journal.snapshot(),
                self.model.manifest().max_tokens,
            )?;
            self.state.transition(Admitted)?;
        }
        self.state.transition(Provisional)?;
        let manifest = self.model.manifest();
        let snapshot = self.journal.snapshot();
        let mut anchors = snapshot.kv_anchors.clone();
        let pos = snapshot.committed_prefix.len() as u32;
        let mut row = |token, position, anchors: &mut [[u8; 32]], target: Option<&[[u8; 32]]>| {
            let input = embedded_row(&self.model, token, position)?;
            self.route
                .forward(&self.stages, manifest, position, input, anchors, target)
                .map(|cut| cut.hidden_states)
        };
        let mut tail = self.tail.take();
        if tail.is_none() {
            anchors.fill([0; 32]);
            for (index, &token) in snapshot.committed_prefix.iter().enumerate() {
                let position = index as u32;
                tail = Some(row(
                    token,
                    position,
                    &mut anchors,
                    snapshot.replay_target(position),
                )?);
            }
        }
        let logits = self
            .model
            .norm_and_head(&tail.ok_or(ClientError::LocalModel)?)?;
        let token = snapshot
            .sampler_state
            .sample(&logits, manifest.vocab_size)?;
        let output = row(token, pos, &mut anchors, None)?;
        Ok(Candidate {
            token,
            tail: output,
            anchors,
        })
    }
}

fn embedded_row(model: &impl LocalModel, token: u32, position: u32) -> Result<Cut> {
    let input = Cut {
        hidden_states: model.embed(token, position)?,
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: position.to_le_bytes().to_vec(),
        },
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        kv_anchor: [0; 32],
        logits_out: None,
    };
    if !model.manifest().embedding.accepts(&input, position) {
        return Err(ClientError::LocalModel);
    }
    Ok(input)
}

impl<M> Drop for FailoverCoordinator<M> {
    fn drop(&mut self) {
        self.route
            .cancel(self.journal.snapshot().committed_prefix.len() as u32);
    }
}

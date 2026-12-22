use crate::{
    check_values, validate_layout, ArithmeticClass, CalibTableV1, ExactVerifier, SpotCheckPolicy,
    StepEvidence, ToleranceVerifier, VerifyError, VerifyVerdict,
};
use pu_proto::{registry::OpParamsV1, Cut, Frame, SessionMeta};
use std::{
    collections::{HashMap, HashSet},
    fmt,
};

pub type PeerId = [u8; 32];

#[derive(Default)]
pub struct PeerBanList(HashSet<PeerId>);

impl PeerBanList {
    pub fn contains(&self, peer: &PeerId) -> bool {
        self.0.contains(peer)
    }
}

#[derive(Clone, Copy)]
pub enum VerificationMode {
    Exact,
    OptimisticSpotCheck(SpotCheckPolicy),
}

/// Local outstanding RPC. Keep both classes and the tolerance selector pinned
/// even when the private draw does not require a replay.
pub struct StepPlan {
    pub op: OpParamsV1,
    pub primary_class: ArithmeticClass,
    pub replay_class: ArithmeticClass,
}

impl StepPlan {
    pub fn meta(&self) -> SessionMeta {
        SessionMeta {
            session_nonce: self.op.session_nonce,
            attempt_id: self.op.attempt_id,
            generation: self.op.generation,
            stage_id: self.op.stage_id,
            seq_pos: self.op.seq_pos,
            deadline_ms: self.op.deadline_unix_ms,
        }
    }

    pub fn verify_request(&self, input: Cut) -> Frame {
        Frame::VerifyReq {
            meta: self.meta(),
            cut: input,
        }
    }
}

/// Only a controlled audit supplies ground truth. Production failures alone
/// cannot distinguish Byzantine output from honest numerical disagreement.
#[derive(Clone, Copy, Default)]
pub enum AuditLabel {
    #[default]
    Unknown,
    Honest,
    Corrupted,
}

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerificationCounters {
    pub steps: u64,
    pub selections: u64,
    pub selected_corrupt: u64,
    pub selected_honest: u64,
    pub true_positives: u64,
    pub false_alarms: u64,
    pub aborts: u64,
    pub banned_rejections: u64,
    pub stale_drops: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[must_use]
pub enum SessionVerificationOutcome {
    Verified,
    NotSelected,
    AbortAttempt {
        failed_peer: PeerId,
        reason: VerifyError,
    },
    PeerBanned,
    Stale,
}

impl fmt::Debug for SessionVerificationOutcome {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Verified => f.write_str("Verified"),
            Self::NotSelected => f.write_str("NotSelected"),
            Self::AbortAttempt { reason, .. } => {
                f.debug_tuple("AbortAttempt").field(reason).finish()
            }
            Self::PeerBanned => f.write_str("PeerBanned"),
            Self::Stale => f.write_str("Stale"),
        }
    }
}

pub struct VerificationEngine {
    nonce: [u8; 16],
    secret: [u8; 32],
    mode: VerificationMode,
    calib: CalibTableV1,
    bans: PeerBanList,
    counters: VerificationCounters,
    attempt: Option<(u32, u64)>,
    frozen: bool,
    last_position: HashMap<u16, u32>,
}

impl VerificationEngine {
    pub fn new(
        nonce: [u8; 16],
        session_secret: [u8; 32],
        mode: VerificationMode,
        calib: CalibTableV1,
    ) -> Self {
        Self {
            nonce,
            secret: session_secret,
            mode,
            calib,
            bans: PeerBanList::default(),
            counters: VerificationCounters::default(),
            attempt: None,
            frozen: false,
            last_position: HashMap::new(),
        }
    }

    pub fn bans(&self) -> &PeerBanList {
        &self.bans
    }
    pub fn counters(&self) -> VerificationCounters {
        self.counters
    }

    /// Query locally after primary commitment to decide whether to send VerifyReq.
    pub fn selected(&self, plan: &StepPlan) -> bool {
        match self.mode {
            VerificationMode::Exact => true,
            VerificationMode::OptimisticSpotCheck(p) => {
                p.select_step(&self.secret, plan.op.seq_pos.into(), plan.op.stage_id)
            }
        }
    }

    fn fresh(&mut self, meta: SessionMeta, now_ms: u64) -> bool {
        if meta.session_nonce != self.nonce || now_ms >= meta.deadline_ms {
            return false;
        }
        if let Some((generation, id)) = self.attempt {
            if meta.generation < generation {
                return false;
            }
            if meta.generation == generation {
                return !self.frozen
                    && id == meta.attempt_id
                    && self
                        .last_position
                        .get(&meta.stage_id)
                        .is_none_or(|&pos| meta.seq_pos > pos);
            }
        }
        self.attempt = Some((meta.generation, meta.attempt_id));
        self.frozen = false;
        self.last_position.clear();
        true
    }

    fn check(
        &self,
        plan: &StepPlan,
        primary: &StepEvidence,
        replay: Option<&StepEvidence>,
        selected: bool,
    ) -> Result<(), VerifyError> {
        if primary.arith_class != plan.primary_class {
            return Err(VerifyError::ArithmeticClassMismatch);
        }
        if let VerificationMode::OptimisticSpotCheck(policy) = self.mode {
            if !policy.admits(plan.op.stage_id) {
                return Err(VerifyError::InvalidPolicy);
            }
            if primary.eps_tol_id != plan.op.eps_tol_id {
                return Err(VerifyError::InvalidCalibration);
            }
            if !selected {
                self.calib
                    .lookup(plan.primary_class, plan.replay_class, plan.op.eps_tol_id)?;
                validate_layout(primary.cut)?;
                primary.sketch.ok_or(VerifyError::MissingSketch)?;
                return check_values(primary);
            }
        }
        let replay = replay.ok_or(VerifyError::MissingReplay)?;
        if replay.peer == primary.peer {
            return Err(VerifyError::MissingReplay);
        }
        if replay.arith_class != plan.replay_class {
            return Err(VerifyError::ArithmeticClassMismatch);
        }
        let verdict = match self.mode {
            VerificationMode::Exact => ExactVerifier::verify(primary, replay)?,
            VerificationMode::OptimisticSpotCheck(_) => {
                ToleranceVerifier::verify(primary, replay, &self.calib)?
            }
        };
        match verdict {
            VerifyVerdict::Match => Ok(()),
            VerifyVerdict::Mismatch(kind) => Err(VerifyError::Mismatch(kind)),
        }
    }

    /// Pass the trusted outstanding operation, not metadata copied from a reply.
    /// An abort freezes the entire generation, not just this stage. A new local
    /// generation can replay the committed prefix but never clears session bans.
    pub fn process_step(
        &mut self,
        plan: &StepPlan,
        primary: &StepEvidence,
        replay: Option<&StepEvidence>,
        now_ms: u64,
        label: AuditLabel,
    ) -> SessionVerificationOutcome {
        use SessionVerificationOutcome::*;
        if self.bans.contains(&primary.peer) || replay.is_some_and(|e| self.bans.contains(&e.peer))
        {
            self.counters.banned_rejections += 1;
            return PeerBanned;
        }
        // Discard late responses before they can ban the current replacement.
        let expected = plan.meta();
        if primary.meta != expected
            || replay.is_some_and(|e| e.meta != expected)
            || !self.fresh(expected, now_ms)
        {
            self.counters.stale_drops += 1;
            return Stale;
        }
        self.counters.steps += 1;
        let selected = self.selected(plan);
        if selected {
            self.counters.selections += 1;
            match label {
                AuditLabel::Honest => self.counters.selected_honest += 1,
                AuditLabel::Corrupted => self.counters.selected_corrupt += 1,
                AuditLabel::Unknown => (),
            }
        }
        if let Err(reason) = self.check(plan, primary, replay, selected) {
            self.bans.0.insert(primary.peer);
            self.frozen = true;
            self.counters.aborts += 1;
            if selected
                && matches!(
                    reason,
                    VerifyError::Mismatch(_) | VerifyError::NonFinite | VerifyError::InvalidTensor
                )
            {
                match label {
                    AuditLabel::Honest => self.counters.false_alarms += 1,
                    AuditLabel::Corrupted => self.counters.true_positives += 1,
                    AuditLabel::Unknown => (),
                }
            }
            return AbortAttempt {
                failed_peer: primary.peer,
                reason,
            };
        }
        self.last_position.insert(plan.op.stage_id, plan.op.seq_pos);
        if selected {
            Verified
        } else {
            NotSelected
        }
    }
}

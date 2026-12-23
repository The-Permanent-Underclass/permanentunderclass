use crate::{model::Model, random, Fallible, Mode};
use pu_net::PeerId;
use pu_proto::{Cut, DType, SessionMeta};
use pu_verify::{
    ArithmeticClass, CalibEntryV1, CalibTableV1, ExactVerifier, JlSketch, SpotCheckPolicy,
    StepEvidence, ToleranceVerifier, VerifyError, VerifyVerdict,
};
use serde::Serialize;

#[cfg(test)]
mod tests;

// Only a calculation on one authenticated response can identify a bad peer.
// Pairwise disagreement still needs adjudication; policy errors stay local.
#[cfg_attr(test, derive(Debug))]
pub enum CheckError {
    InvalidEvidence(PeerId),
    Local,
}
type Check<T> = Result<T, CheckError>;

impl From<VerifyError> for CheckError {
    fn from(_: VerifyError) -> Self {
        Self::Local
    }
}

// The network boundary is already FP32. JL input is the actual unquantized
// tensor, never a reconstruction from a block codec.
fn sketch(evidence: &StepEvidence) -> Check<JlSketch> {
    let meta = evidence.meta;
    let values: Vec<_> = evidence
        .cut
        .hidden_states
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    JlSketch::project(
        &meta.session_nonce,
        meta.seq_pos.into(),
        meta.stage_id,
        &values,
    )
    .map_err(|err| match err {
        // Even finite FP32 inputs can overflow a projected coordinate.
        VerifyError::NonFinite | VerifyError::InvalidTensor => {
            CheckError::InvalidEvidence(evidence.peer)
        }
        _ => CheckError::Local,
    })
}

pub fn valid(model: &Model, cut: &Cut, meta: SessionMeta) -> bool {
    let k = model.top_k(meta.stage_id.into());
    let route = match (&cut.moe_expert_ids, &cut.moe_router_weights) {
        (None, None) => k == 0,
        (Some(ids), Some(w))
            if k > 0
                && ids.dtype == DType::Int32
                && w.dtype == DType::FP32
                && ids.shape == [1, 1, k]
                && w.shape == ids.shape
                && ids.data.len() == k as usize * 4
                && w.data.len() == ids.data.len() =>
        {
            let picks = ids.data.as_chunks::<4>().0;
            // The closed routed SwiGLU kernel normalizes the selected scores
            // in FP32. Bound roundoff without accepting all-zero routing.
            let mut sum = 0.0f64;
            picks.iter().enumerate().all(|(i, id)| {
                u32::from_le_bytes(*id) < model.manifest.num_routed_experts
                    && !picks[..i].contains(id)
            }) && w.data.as_chunks::<4>().0.iter().all(|b| {
                let weight = f32::from_le_bytes(*b);
                sum += f64::from(weight);
                (0.0..=1.0).contains(&weight)
            }) && (sum - 1.0).abs() <= f64::from(f32::EPSILON) * f64::from(k + 2)
        }
        _ => false,
    };
    route
        && cut.hidden_states.dtype == DType::FP32
        && cut.hidden_states.shape == [1, 1, model.width]
        && cut.hidden_states.data.len() == model.width as usize * 4
        && cut.position_ids.dtype == DType::Int32
        && cut.position_ids.shape == [1, 1]
        && cut.position_ids.data == meta.seq_pos.to_le_bytes()
        && cut.logits_out.is_none()
        && cut.draft_mask.is_none()
        && cut
            .hidden_states
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|b| f32::from_le_bytes(*b).is_finite())
}

/// One completed shadow draw. `None` means the draw missed the target,
/// not that the verifier failed to detect a selected perturbation.
#[derive(Serialize, serde::Deserialize)]
pub struct Probe {
    pub position: u32,
    pub stage: u16,
    pub clean_alarm: bool,
    pub detection: Option<bool>,
}

pub struct Policy {
    spot: Option<SpotCheckPolicy>,
    secret: [u8; 32],
    experiment: SpotCheckPolicy,
    admitted: Option<Vec<ArithmeticClass>>,
}
fn pinned(a: &StepEvidence, b: &StepEvidence) -> Check<(CalibEntryV1, CalibTableV1)> {
    let entry = CalibEntryV1::conservative(a.arith_class, b.arith_class)?;
    let mut table = CalibTableV1::default();
    table.insert(entry)?;
    Ok((entry, table))
}
fn tolerance(
    a: &StepEvidence,
    b: &StepEvidence,
    entry: CalibEntryV1,
    table: &CalibTableV1,
    left: &JlSketch,
    right: &JlSketch,
) -> Check<bool> {
    let a = StepEvidence {
        sketch: Some(left),
        eps_tol_id: entry.eps_tol_id,
        ..*a
    };
    let b = StepEvidence {
        sketch: Some(right),
        eps_tol_id: entry.eps_tol_id,
        ..*b
    };
    Ok(ToleranceVerifier::verify(&a, &b, table)? == VerifyVerdict::Match)
}
impl Policy {
    pub fn new(mode: Mode, p: f64, stages: u16) -> Fallible<Self> {
        let policy = SpotCheckPolicy::new(p)?;
        Ok(Self {
            spot: (mode == Mode::Spot).then_some(policy),
            secret: random()?,
            experiment: SpotCheckPolicy::wave(stages, 1)?,
            admitted: None,
        })
    }
    pub fn admit(&mut self, classes: impl IntoIterator<Item = ArithmeticClass>) {
        self.admitted = Some(classes.into_iter().collect());
    }
    // Every checker maintains its own cache, even on unselected positions.
    // The selection secret never leaves this client.
    pub fn accepts(&self, stage: u16, a: &StepEvidence, b: &StepEvidence) -> Check<bool> {
        if a.peer == b.peer || a.meta != b.meta || a.arith_class != b.arith_class {
            return Err(CheckError::Local);
        }
        // A local admission failure must not turn a disagreement into a peer fault.
        if self.spot.is_some()
            && self
                .admitted
                .as_ref()
                .is_some_and(|classes| classes.get(usize::from(stage)) != Some(&a.arith_class))
        {
            return Err(CheckError::Local);
        }
        // Sampling controls only the floating-point comparison. Both peers
        // already sent discrete routing evidence; never ignore a disagreement.
        if a.cut.moe_expert_ids != b.cut.moe_expert_ids
            || a.cut.kv_anchor != b.cut.kv_anchor
            || a.cut.position_ids != b.cut.position_ids
        {
            return Ok(false);
        }
        let Some(spot) = self.spot else {
            return self.compare(a, b);
        };
        // Project the primary even when the draw misses.
        let (entry, table) = pinned(a, b)?;
        let left = sketch(a)?;
        if !spot.select_step(&self.secret, a.meta.seq_pos.into(), stage) {
            return Ok(true);
        }
        let right = sketch(b)?;
        tolerance(a, b, entry, &table, &left, &right)
    }
    pub fn compare(&self, a: &StepEvidence, b: &StepEvidence) -> Check<bool> {
        if a.peer == b.peer {
            return Err(CheckError::Local);
        }
        if self.spot.is_none() {
            return Ok(ExactVerifier::verify(a, b)? == VerifyVerdict::Match);
        }
        let (entry, table) = pinned(a, b)?;
        let left = sketch(a)?;
        let right = sketch(b)?;
        tolerance(a, b, entry, &table, &left, &right)
    }
    // Matched clean/fault arms on the same real cut. Exactly one random
    // stage per wave, one fixed target. Never send the probe downstream.
    pub fn probe(
        &self,
        stage: u16,
        a: &StepEvidence,
        b: &StepEvidence,
        fault: Option<&Cut>,
    ) -> Check<Option<Probe>> {
        if !self
            .experiment
            .select_step(&self.secret, a.meta.seq_pos.into(), stage)
        {
            return Ok(None);
        }
        self.compare_draw(stage, a, b, fault).map(Some)
    }

    pub fn compare_draw(
        &self,
        stage: u16,
        a: &StepEvidence,
        b: &StepEvidence,
        fault: Option<&Cut>,
    ) -> Check<Probe> {
        let clean_alarm = !self.compare(a, b)?;
        let detection = match fault {
            // A synthetic probe must never be evidence against a real peer.
            Some(cut) => Some(
                !self
                    .compare(&StepEvidence { cut, ..*a }, b)
                    .map_err(|_| CheckError::Local)?,
            ),
            None => None,
        };
        Ok(Probe {
            position: a.meta.seq_pos,
            stage,
            clean_alarm,
            detection,
        })
    }
}

#[cfg(test)]
pub fn evidence(
    peer: PeerId,
    class: ArithmeticClass,
    meta: SessionMeta,
    cut: &Cut,
) -> StepEvidence<'_> {
    StepEvidence {
        peer,
        meta,
        arith_class: class,
        cut,
        eps_tol_id: [0; 8],
        token_id: None,
        sketch: None,
    }
}

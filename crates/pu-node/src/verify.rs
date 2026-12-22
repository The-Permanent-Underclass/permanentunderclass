use crate::{model::Model, random, Fallible, Mode};
#[cfg(test)]
use pu_net::PeerId;
use pu_proto::{Cut, DType, SessionMeta};
#[cfg(test)]
use pu_verify::ArithmeticClass;
use pu_verify::{
    CalibEntryV1, CalibTableV1, ExactVerifier, JlSketch, SpotCheckPolicy, StepEvidence,
    ToleranceVerifier, VerifyVerdict,
};
use serde::Serialize;

// The network boundary is already FP32. JL input is the actual unquantized
// tensor, never a reconstruction from a block codec.
fn sketch(meta: SessionMeta, cut: &Cut) -> Fallible<JlSketch> {
    let values: Vec<_> = cut
        .hidden_states
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    Ok(JlSketch::project(
        &meta.session_nonce,
        meta.seq_pos.into(),
        meta.stage_id,
        &values,
    )?)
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

#[derive(Default, Serialize, serde::Deserialize)]
pub struct Counts {
    pub draws: u64,
    pub selections: u64,
    pub detected: u64,
    pub clean: u64,
    pub false_alarms: u64,
}

pub struct Policy {
    spot: Option<SpotCheckPolicy>,
    secret: [u8; 32],
    experiment: SpotCheckPolicy,
    pub counts: Counts,
}
impl Policy {
    pub fn new(mode: Mode, p: f64, stages: u16) -> Fallible<Self> {
        let policy = SpotCheckPolicy::new(p)?;
        Ok(Self {
            spot: (mode == Mode::Spot).then_some(policy),
            secret: random()?,
            experiment: SpotCheckPolicy::wave(stages, 1)?,
            counts: Counts::default(),
        })
    }
    // Every checker maintains its own cache, even on unselected positions.
    // The selection secret never leaves this client.
    pub fn accepts(&self, stage: u16, a: &StepEvidence, b: &StepEvidence) -> Fallible<bool> {
        // Sampling controls only the floating-point comparison. Both peers
        // already sent discrete routing evidence; never ignore a disagreement.
        if a.peer == b.peer || a.meta != b.meta || a.arith_class != b.arith_class {
            return Err("assignment".into());
        }
        if a.cut.moe_expert_ids != b.cut.moe_expert_ids
            || a.cut.kv_anchor != b.cut.kv_anchor
            || a.cut.position_ids != b.cut.position_ids
        {
            return Ok(false);
        }
        if self
            .spot
            .is_some_and(|p| !p.select_step(&self.secret, a.meta.seq_pos.into(), stage))
        {
            return Ok(true);
        }
        self.compare(a, b)
    }
    pub fn compare(&self, a: &StepEvidence, b: &StepEvidence) -> Fallible<bool> {
        if a.peer == b.peer {
            return Err("independence".into());
        }
        if self.spot.is_none() {
            return Ok(ExactVerifier::verify(a, b)? == VerifyVerdict::Match);
        }
        let entry = CalibEntryV1::conservative(a.arith_class, b.arith_class)?;
        let mut table = CalibTableV1::default();
        table.insert(entry)?;
        let left = sketch(a.meta, a.cut)?;
        let right = sketch(b.meta, b.cut)?;
        let a = StepEvidence {
            sketch: Some(&left),
            eps_tol_id: entry.eps_tol_id,
            ..*a
        };
        let b = StepEvidence {
            sketch: Some(&right),
            eps_tol_id: entry.eps_tol_id,
            ..*b
        };
        Ok(ToleranceVerifier::verify(&a, &b, &table)? == VerifyVerdict::Match)
    }
    // Matched clean/fault arms on the same real cut. Exactly one random
    // stage per wave, one fixed target. Never send the probe downstream.
    pub fn probe(
        &mut self,
        stage: u16,
        a: &StepEvidence,
        b: &StepEvidence,
        fault: Option<&Cut>,
    ) -> Fallible<()> {
        // The caller injected the fault before the draw. Count unselected
        // injections in the selection denominator, never in conditional TPR.
        self.counts.draws += u64::from(fault.is_some());
        if !self
            .experiment
            .select_step(&self.secret, a.meta.seq_pos.into(), stage)
        {
            return Ok(());
        }
        self.counts.clean += 1;
        self.counts.false_alarms += u64::from(!self.compare(a, b)?);
        if let Some(cut) = fault {
            self.counts.selections += 1;
            self.counts.detected += u64::from(!self.compare(&StepEvidence { cut, ..*a }, b)?);
        }
        Ok(())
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

//! Client-side PU01 verification. Borrow cuts while their session quota permits
//! are live. Classes, operation parameters, and peer identities come from the
//! local admitted route, never from a donor's choice of calibration.
//!
//! # Session flow
//! 1. Build [`StepPlan`] from the admitted operation. Pin a validated
//!    [`CalibEntryV1`] and its `eps_tol_id` before an optimistic session.
//! 2. The worker projects the flattened pre-quantization boundary with
//!    [`JlSketch::project`] using `seq_pos` as the step index. Carry the 256 B
//!    sidecar with the corresponding authenticated result. PU01 cut bytes and
//!    the manifest's combined recurrent/KV anchor remain unchanged.
//! 3. After primary commitment, call [`VerificationEngine::selected`]. On a
//!    draw, replay the input on an independent peer with [`StepPlan::verify_request`].
//! 4. Supply both results to [`VerificationEngine::process_step`]. Pass
//!    [`AuditLabel::Unknown`] outside labeled experiments. On abort, discard
//!    all provisionals, replace the failed peer and increment the generation.
//!
//! A [`SessionVerificationOutcome::Verified`] or policy-authorized
//! [`SessionVerificationOutcome::NotSelected`] advances a provisional only.
//! Journal the committed prefix, sampler state and cache anchors before reveal.
#![forbid(unsafe_code)]

mod calibration;
mod numeric;
mod policy;
mod session;
mod sketch;
#[cfg(test)]
mod tests;

pub use calibration::*;
pub use policy::*;
pub use session::*;
pub use sketch::*;

use numeric::Residuals;
use pu_proto::{Cut, DType, Frame, LogitsOut, SessionMeta, TensorCut};
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MismatchKind {
    ExactBitDigestMismatch,
    TensorLayoutMismatch,
    TokenMismatch,
    ExpertRoutingMismatch,
    KvAnchorMismatch,
    PositionMismatch,
    DraftMismatch,
    AbsoluteError,
    RelativeL2,
    Cosine,
    TopKOverlap,
    SketchMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[must_use]
pub enum VerifyVerdict {
    Match,
    Mismatch(MismatchKind),
}

/// S6: closed diagnostics only. No input bytes, identities, positions or scores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum VerifyError {
    #[error("verification mismatch: {0:?}")]
    Mismatch(MismatchKind),
    #[error("arithmetic class mismatch")]
    ArithmeticClassMismatch,
    #[error("missing calibration")]
    CalibrationMissing,
    #[error("invalid calibration")]
    InvalidCalibration,
    #[error("invalid tensor")]
    InvalidTensor,
    #[error("non-finite value")]
    NonFinite,
    #[error("invalid policy")]
    InvalidPolicy,
    #[error("session or operation mismatch")]
    SessionMismatch,
    #[error("missing pre-quantization sketch")]
    MissingSketch,
    #[error("missing independent replay")]
    MissingReplay,
}

#[derive(Clone, Copy)]
pub struct StepEvidence<'a> {
    /// Authenticated peer of the response stream, not a field in its payload.
    pub peer: PeerId,
    pub meta: SessionMeta,
    pub arith_class: ArithmeticClass,
    pub eps_tol_id: [u8; 8],
    pub cut: &'a Cut,
    pub token_id: Option<u32>,
    /// Mandatory in optimistic mode, including during calibration.
    pub sketch: Option<&'a JlSketch>,
}

impl<'a> StepEvidence<'a> {
    pub fn from_response(
        frame: &'a Frame,
        peer: PeerId,
        arith_class: ArithmeticClass,
        eps_tol_id: [u8; 8],
        token_id: Option<u32>,
        sketch: Option<&'a JlSketch>,
    ) -> Result<Self, VerifyError> {
        match frame {
            Frame::ForwardResp { meta, cut } | Frame::VerifyResp { meta, cut } => Ok(Self {
                peer,
                meta: *meta,
                arith_class,
                eps_tol_id,
                cut,
                token_id,
                sketch,
            }),
            _ => Err(VerifyError::SessionMismatch),
        }
    }
}

/// Hash the exact descriptor identity and bytes, including block padding and
/// scales. The domain, dtype and rank precede the LE u32 dimensions.
pub fn exact_tensor_digest(t: &TensorCut) -> Result<[u8; 32], VerifyError> {
    let desc = t.descriptor().map_err(|_| VerifyError::InvalidTensor)?;
    let mut h = blake3::Hasher::new();
    h.update(b"pu-exact-tensor-v1")
        .update(&[t.dtype as u8, desc.rank]);
    for dim in &t.shape {
        h.update(&dim.to_le_bytes());
    }
    h.update(&t.data);
    Ok(*h.finalize().as_bytes())
}

fn layout(t: &TensorCut, types: &[DType], rank: usize, prefix: &[u32]) -> Result<(), VerifyError> {
    if !types.contains(&t.dtype) || t.shape.len() != rank || !t.shape.starts_with(prefix) {
        return Err(VerifyError::InvalidTensor);
    }
    t.descriptor().map_err(|_| VerifyError::InvalidTensor)?;
    Ok(())
}

// Also validate locally generated evidence, which may not have crossed the
// framer. A wide residual stream is one manifest-sized trailing dimension.
fn validate_layout(c: &Cut) -> Result<(), VerifyError> {
    use DType::*;
    let h = &c.hidden_states;
    layout(h, &[FP32, BF16, FP16, Int8B32, Int4B32, Fp8B32], 3, &[])?;
    let tokens = &h.shape[..2];
    let batch = &h.shape[..1];
    layout(&c.position_ids, &[Int32], 2, tokens)?;
    if let Some(ids) = &c.moe_expert_ids {
        layout(ids, &[Int32], 3, tokens)?;
        if ids.shape[2] > 32 {
            return Err(VerifyError::InvalidTensor);
        }
    }
    if let Some(w) = &c.moe_router_weights {
        let ids = c
            .moe_expert_ids
            .as_ref()
            .ok_or(VerifyError::InvalidTensor)?;
        layout(w, &[FP32], 3, &ids.shape)?;
    }
    if let Some(mask) = &c.draft_mask {
        layout(mask, &[Uint8, Int32], 2, batch)?;
    }
    match &c.logits_out {
        Some(LogitsOut::Dense(t)) => layout(t, &[FP32, BF16], 3, batch)?,
        Some(LogitsOut::TopK { indices, values }) => {
            layout(indices, &[Int32], 3, batch)?;
            layout(values, &[FP32, BF16], 3, &indices.shape)?;
        }
        None => (),
    }
    Ok(())
}

fn float_tensors(c: &Cut) -> impl Iterator<Item = &TensorCut> {
    let scores = c.logits_out.as_ref().map(|l| match l {
        LogitsOut::Dense(t) | LogitsOut::TopK { values: t, .. } => t,
    });
    std::iter::once(&c.hidden_states)
        .chain(&c.moe_router_weights)
        .chain(scores)
}

fn top_indices(c: &Cut) -> Option<&TensorCut> {
    match &c.logits_out {
        Some(LogitsOut::TopK { indices, .. }) => Some(indices),
        _ => None,
    }
}

fn check_pair(a: &StepEvidence, b: &StepEvidence) -> Result<(), VerifyError> {
    use MismatchKind::*;
    use VerifyError::Mismatch;
    if a.meta != b.meta {
        return Err(VerifyError::SessionMismatch);
    }
    if a.token_id != b.token_id {
        return Err(Mismatch(TokenMismatch));
    }
    let (x, y) = (a.cut, b.cut);
    validate_layout(x)?;
    validate_layout(y)?;
    if x.moe_expert_ids != y.moe_expert_ids {
        return Err(Mismatch(ExpertRoutingMismatch));
    }
    if x.position_ids != y.position_ids {
        return Err(Mismatch(PositionMismatch));
    }
    if x.draft_mask != y.draft_mask {
        return Err(Mismatch(DraftMismatch));
    }
    if a.arith_class == b.arith_class && x.kv_anchor != y.kv_anchor {
        return Err(Mismatch(KvAnchorMismatch));
    }
    if x.moe_router_weights.is_some() != y.moe_router_weights.is_some()
        || x.logits_out.is_some() != y.logits_out.is_some()
        || top_indices(x).is_some() != top_indices(y).is_some()
        || float_tensors(x)
            .zip(float_tensors(y))
            .any(|(u, v)| u.shape != v.shape || u.dtype != v.dtype)
    {
        return Err(Mismatch(TensorLayoutMismatch));
    }
    Ok(())
}

fn check_values(e: &StepEvidence) -> Result<(), VerifyError> {
    if let Some(s) = e.sketch {
        s.validate()?;
    }
    for t in float_tensors(e.cut) {
        numeric::check_finite(t)?;
    }
    Ok(())
}

fn verdict(result: Result<(), VerifyError>) -> Result<VerifyVerdict, VerifyError> {
    match result {
        Ok(()) => Ok(VerifyVerdict::Match),
        Err(VerifyError::Mismatch(reason)) => Ok(VerifyVerdict::Mismatch(reason)),
        Err(e) => Err(e),
    }
}

pub struct ExactVerifier;
impl ExactVerifier {
    pub fn verify(
        primary: &StepEvidence,
        replay: &StepEvidence,
    ) -> Result<VerifyVerdict, VerifyError> {
        if primary.arith_class != replay.arith_class {
            return Err(VerifyError::ArithmeticClassMismatch);
        }
        if let Err(e) = check_pair(primary, replay) {
            return verdict(Err(e));
        }
        let tensors = |c| float_tensors(c).chain(top_indices(c));
        for (a, b) in tensors(primary.cut).zip(tensors(replay.cut)) {
            if exact_tensor_digest(a)? != exact_tensor_digest(b)? {
                return Ok(VerifyVerdict::Mismatch(
                    MismatchKind::ExactBitDigestMismatch,
                ));
            }
        }
        // Digest first: distinct NaN payloads are bit mismatches. Identical
        // poison is still never valid evidence, even from matching kernels.
        check_values(primary)?;
        if primary.sketch.map(JlSketch::encode).transpose()?
            != replay.sketch.map(JlSketch::encode).transpose()?
        {
            return Ok(VerifyVerdict::Mismatch(MismatchKind::SketchMismatch));
        }
        Ok(VerifyVerdict::Match)
    }
}

fn measure(a: &StepEvidence, b: &StepEvidence) -> Result<Residuals, VerifyError> {
    check_pair(a, b)?;
    let (Some(left), Some(right)) = (a.sketch, b.sketch) else {
        return Err(VerifyError::MissingSketch);
    };
    let mut residuals = numeric::compare(&a.cut.hidden_states, &b.cut.hidden_states)?;
    residuals.jl_rel_l2 = numeric::sketch_distance(&left.0, &right.0)?;
    if let (Some(x), Some(y)) = (&a.cut.moe_router_weights, &b.cut.moe_router_weights) {
        residuals.include(numeric::compare(x, y)?);
    }
    if let (Some(x), Some(y)) = (&a.cut.logits_out, &b.cut.logits_out) {
        residuals.include(numeric::logits(x, y)?);
    }
    Ok(residuals)
}

pub struct ToleranceVerifier;
impl ToleranceVerifier {
    pub fn verify(
        primary: &StepEvidence,
        replay: &StepEvidence,
        calib: &CalibTableV1,
    ) -> Result<VerifyVerdict, VerifyError> {
        if primary.eps_tol_id != replay.eps_tol_id {
            return Err(VerifyError::InvalidCalibration);
        }
        let entry = calib.lookup(primary.arith_class, replay.arith_class, primary.eps_tol_id)?;
        verdict(measure(primary, replay).and_then(|r| {
            use MismatchKind::*;
            let failure = if r.abs > entry.eps_abs.into() {
                AbsoluteError
            } else if r.rel_l2 > entry.eps_rel_l2.into() {
                RelativeL2
            } else if r.cos_loss > entry.eps_cos.into() {
                Cosine
            } else if r.rank_loss > 1.0 - f64::from(entry.min_topk_overlap) {
                TopKOverlap
            } else if r.jl_rel_l2 > entry.jl_eps_rel_l2.into() {
                SketchMismatch
            } else {
                return Ok(());
            };
            Err(VerifyError::Mismatch(failure))
        }))
    }
}

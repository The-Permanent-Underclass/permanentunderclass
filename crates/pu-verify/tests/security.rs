#![forbid(unsafe_code)]
mod common;
use common::*;
use pu_proto::{DType, LogitsOut, TensorCut};
use pu_verify::{MismatchKind::*, SessionVerificationOutcome::*, *};

fn optimistic() -> VerificationMode {
    VerificationMode::OptimisticSpotCheck(SpotCheckPolicy::new(1.).unwrap())
}

fn entry() -> CalibEntryV1 {
    CalibEntryV1::new(GPU, CPU, 0.016, 0.003, 0.000005, 0.95, 0.004).unwrap()
}

fn assert_abort(
    mode: VerificationMode,
    calib: CalibTableV1,
    p: &StepPlan,
    a: &StepEvidence,
    b: &StepEvidence,
    reason: VerifyError,
) {
    let mut engine = VerificationEngine::new(NONCE, SECRET, mode, calib);
    let outcome = engine.process_step(p, a, Some(b), 1, AuditLabel::Corrupted);
    assert_eq!(
        outcome,
        AbortAttempt {
            failed_peer: a.peer,
            reason
        }
    );
    assert!(!format!("{outcome:?}").contains("[1, 1,"));
    assert!(engine.bans().contains(&a.peer));
    assert!(!engine.bans().contains(&b.peer));
    assert_eq!(
        engine.process_step(p, a, Some(b), 1, AuditLabel::Corrupted),
        PeerBanned
    );
    let counters = engine.counters();
    assert_eq!(
        (
            counters.selections,
            counters.aborts,
            counters.banned_rejections
        ),
        (1, 1, 1)
    );
    assert_eq!(counters.false_alarms, 0);
    if matches!(reason, VerifyError::Mismatch(_) | VerifyError::NonFinite) {
        assert_eq!(counters.true_positives, 1);
    }
}

fn spot_abort(a: &Output, b: &Output, reason: VerifyError) {
    let pin = entry();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    assert_abort(
        optimistic(),
        table(pin),
        &p,
        &a.evidence(&p, true),
        &b.evidence(&p, false),
        reason,
    );
}

fn logits(out: &mut Output) -> &mut TensorCut {
    match out.cut.logits_out.as_mut().unwrap() {
        LogitsOut::Dense(t) | LogitsOut::TopK { values: t, .. } => t,
    }
}

#[test]
fn s3_tail_bit_flip_preserves_argmax_and_token_but_aborts_and_bans() {
    let p = plan(4, CPU, CPU, [0; 8]);
    let mut primary = output(4, false, DType::FP32, false);
    let replay = output(4, false, DType::FP32, false);
    let before = floats(logits(&mut primary));
    let argmax = |v: &[f32]| {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0
    };
    let tail = before
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    logits(&mut primary).data[4 * tail] ^= 1;
    let after = floats(logits(&mut primary));
    assert_eq!(before[tail].to_bits() ^ after[tail].to_bits(), 1);
    assert_ne!(tail, argmax(&before));
    assert_eq!(argmax(&before), argmax(&after));
    assert_eq!(primary.token, argmax(&after) as u32);
    assert_eq!(primary.token, replay.token);
    let (a, b) = (primary.evidence(&p, true), replay.evidence(&p, false));
    assert_eq!(
        ExactVerifier::verify(&a, &b),
        Ok(VerifyVerdict::Mismatch(ExactBitDigestMismatch))
    );
    assert_abort(
        VerificationMode::Exact,
        CalibTableV1::default(),
        &p,
        &a,
        &b,
        VerifyError::Mismatch(ExactBitDigestMismatch),
    );
}

#[test]
fn s3_every_discrete_route_is_exact_even_with_honest_drift() {
    let mut a = output(4, true, DType::FP32, true);
    let b = output(4, true, DType::FP32, false);
    let pin = entry();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    assert_eq!(
        ToleranceVerifier::verify(&a.evidence(&p, true), &b.evidence(&p, false), &table(pin)),
        Ok(VerifyVerdict::Match)
    );
    let ids = a.cut.moe_expert_ids.as_mut().unwrap();
    assert_eq!(ids.shape, [1, 1, 32]);
    ids.data[31 * 4] ^= 1;
    spot_abort(&a, &b, VerifyError::Mismatch(ExpertRoutingMismatch));
    a.cut.moe_expert_ids.as_mut().unwrap().data[31 * 4] ^= 1;
    a.token ^= 1;
    spot_abort(&a, &b, VerifyError::Mismatch(TokenMismatch));
    a.token ^= 1;
    a.cut.moe_router_weights.as_mut().unwrap().data[..4].copy_from_slice(&0.9f32.to_le_bytes());
    spot_abort(&a, &b, VerifyError::Mismatch(AbsoluteError));
}

#[test]
fn s3_relative_noise_and_pre_quant_only_tampering_are_independent() {
    let reference = output(4, false, DType::FP32, false);
    let hidden = floats(&reference.cut.hidden_states);
    let pin = CalibEntryV1::new(GPU, CPU, 1., 0.003, 1., 1., 0.004).unwrap();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    for fraction in [0.005f32, 0.01, 0.02, 0.05] {
        let perturbed: Vec<_> = hidden.iter().map(|x| x * (1. + fraction)).collect();
        let mut a = output(4, false, DType::FP32, false);
        a.cut.hidden_states.data = perturbed.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_abort(
            optimistic(),
            table(pin),
            &p,
            &a.evidence(&p, true),
            &reference.evidence(&p, false),
            VerifyError::Mismatch(RelativeL2),
        );
        // Keep all compressed bytes identical and corrupt *only* the pre-quant state.
        let mut a = output(4, false, DType::Int8B32, false);
        let b = output(4, false, DType::Int8B32, false);
        a.sketch = JlSketch::project(&NONCE, 4, 2, &perturbed).unwrap();
        assert!(a.cut == b.cut);
        spot_abort(&a, &b, VerifyError::Mismatch(SketchMismatch));
    }
}

#[test]
fn s3_nonfinite_either_side_including_nan_payload_bits() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let b = output(4, true, DType::FP32, false);
        for which in 0..4 {
            let mut a = output(4, true, DType::FP32, false);
            let bytes = bad.to_le_bytes();
            match which {
                0 => a.cut.hidden_states.data[..4].copy_from_slice(&bytes),
                1 => a.sketch.0[63] = bad,
                2 => logits(&mut a).data[..4].copy_from_slice(&bytes),
                _ => a.cut.moe_router_weights.as_mut().unwrap().data[..4].copy_from_slice(&bytes),
            }
            spot_abort(&a, &b, VerifyError::NonFinite);
            spot_abort(&b, &a, VerifyError::NonFinite);
        }
    }
    let p = plan(4, CPU, CPU, [0; 8]);
    let mut x = output(4, false, DType::FP32, false);
    let mut y = output(4, false, DType::FP32, false);
    logits(&mut x).data[..4].copy_from_slice(&0x7fc00001u32.to_le_bytes());
    logits(&mut y).data[..4].copy_from_slice(&0x7fc00002u32.to_le_bytes());
    let a = x.evidence(&p, true);
    assert_eq!(
        ExactVerifier::verify(&a, &y.evidence(&p, false)),
        Ok(VerifyVerdict::Mismatch(ExactBitDigestMismatch))
    );
    assert_eq!(ExactVerifier::verify(&a, &a), Err(VerifyError::NonFinite));
}

#[test]
fn s3_no_fallback_on_unknown_or_tampered_calibration() {
    let pin = entry();
    let mut p = plan(4, GPU, CPU, pin.eps_tol_id);
    let out = output(4, false, DType::FP32, false);
    let (a, mut b) = (out.evidence(&p, true), out.evidence(&p, false));
    for field in 0..4 {
        let mut invalid = pin;
        match field {
            0 => invalid.entry_hash[31] ^= 1,
            1 => invalid.eps_tol_id[0] ^= 1,
            2 => invalid.eps_abs += 0.01,
            _ => invalid.class_b[9] ^= 1,
        }
        let mut calib = CalibTableV1::default();
        assert_eq!(calib.insert(invalid), Err(VerifyError::InvalidCalibration));
        assert_abort(
            optimistic(),
            calib,
            &p,
            &a,
            &b,
            VerifyError::CalibrationMissing,
        );
    }
    b.eps_tol_id[0] ^= 1;
    assert_abort(
        optimistic(),
        table(pin),
        &p,
        &a,
        &b,
        VerifyError::InvalidCalibration,
    );
    b.eps_tol_id = pin.eps_tol_id;
    p.op.eps_tol_id[1] ^= 1;
    assert_abort(
        optimistic(),
        table(pin),
        &p,
        &a,
        &b,
        VerifyError::InvalidCalibration,
    );
}

#[test]
fn s3_exact_router_logits_positions_anchor_and_draft() {
    let p = plan(4, CPU, CPU, [0; 8]);
    let reference = output(4, true, DType::FP32, false);
    for (i, reason) in [
        ExactBitDigestMismatch,
        ExactBitDigestMismatch,
        ExactBitDigestMismatch,
        PositionMismatch,
        KvAnchorMismatch,
        DraftMismatch,
    ]
    .into_iter()
    .enumerate()
    {
        let mut a = output(4, true, DType::FP32, false);
        match i {
            0 => a.cut.moe_router_weights.as_mut().unwrap().data[0] ^= 1,
            1 => logits(&mut a).data[0] ^= 1,
            2 => {
                if let Some(LogitsOut::TopK { indices, .. }) = &mut a.cut.logits_out {
                    indices.data[0] ^= 1;
                }
            }
            3 => a.cut.position_ids.data[0] ^= 1,
            4 => a.cut.kv_anchor[31] ^= 1,
            _ => {
                a.cut.draft_mask = Some(TensorCut {
                    shape: vec![1, 1],
                    dtype: DType::Uint8,
                    data: vec![1],
                })
            }
        }
        assert_eq!(
            ExactVerifier::verify(&a.evidence(&p, true), &reference.evidence(&p, false)),
            Ok(VerifyVerdict::Mismatch(reason))
        );
    }
}

#[test]
fn s3_rank_and_cosine_gates_cannot_be_bypassed_with_loose_magnitude_limits() {
    for moe in [false, true] {
        let b = output(4, moe, DType::FP32, false);
        let mut a = output(4, moe, DType::FP32, false);
        let scores = logits(&mut a);
        let vals = floats(scores);
        let mut order: Vec<_> = (0..vals.len()).collect();
        order.sort_by(|&i, &j| vals[j].total_cmp(&vals[i]));
        scores.data.as_chunks_mut::<4>().0.swap(order[1], order[2]);
        let pin = CalibEntryV1::new(GPU, CPU, 100., 10., 1., 1., 0.).unwrap();
        let p = plan(4, GPU, CPU, pin.eps_tol_id);
        assert_abort(
            optimistic(),
            table(pin),
            &p,
            &a.evidence(&p, true),
            &b.evidence(&p, false),
            VerifyError::Mismatch(TopKOverlap),
        );
        let mut a = output(4, moe, DType::FP32, false);
        a.cut.hidden_states.data[3] ^= 128;
        let pin = CalibEntryV1::new(GPU, CPU, 100., 10., 0., 1., 0.).unwrap();
        let p = plan(4, GPU, CPU, pin.eps_tol_id);
        assert_abort(
            optimistic(),
            table(pin),
            &p,
            &a.evidence(&p, true),
            &b.evidence(&p, false),
            VerifyError::Mismatch(Cosine),
        );
    }
}

#[test]
fn calibration_bounds_rank_loss_and_rejects_mixed_or_discrete_samples() {
    let mut a = output(4, true, DType::FP32, true);
    let b = output(4, true, DType::FP32, false);
    logits(&mut a).data.as_chunks_mut::<4>().0.swap(1, 2);
    let mut p = plan(4, GPU, CPU, [0; 8]);
    let sample = (a.evidence(&p, true), b.evidence(&p, false));
    for margin in [0.5, f64::INFINITY, f64::NAN] {
        assert_eq!(
            calibrate_from_samples(&[sample], margin),
            Err(VerifyError::InvalidCalibration)
        );
    }
    let mut mixed = sample;
    mixed.0.arith_class = CPU;
    assert_eq!(
        calibrate_from_samples(&[sample, mixed], 1.),
        Err(VerifyError::ArithmeticClassMismatch)
    );
    let mut bad = sample;
    bad.0.token_id = None;
    assert_eq!(
        calibrate_from_samples(&[bad], 1.),
        Err(VerifyError::Mismatch(TokenMismatch))
    );
    let pin = calibrate_from_samples(&[sample], 1.).unwrap();
    assert_eq!(pin.min_topk_overlap, 14. / 16.);
    p.op.eps_tol_id = pin.eps_tol_id;
    assert_eq!(
        ToleranceVerifier::verify(&a.evidence(&p, true), &b.evidence(&p, false), &table(pin)),
        Ok(VerifyVerdict::Match)
    );
}

#[test]
fn s3_malformed_local_tensors_and_missing_sketch_fail_closed() {
    let pin = entry();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    let b = output(4, true, DType::FP32, false);
    let mut primary = b.evidence(&p, true);
    primary.sketch = None;
    assert_abort(
        optimistic(),
        table(pin),
        &p,
        &primary,
        &b.evidence(&p, false),
        VerifyError::MissingSketch,
    );
    for i in 0..6 {
        let mut a = output(4, true, DType::FP32, false);
        match i {
            0 => a.cut.hidden_states.shape = vec![u32::MAX; 3],
            1 => a.cut.hidden_states.data.push(0),
            2 => a.cut.hidden_states.dtype = DType::Int32,
            3 => a.cut.hidden_states.shape.clear(),
            4 => {
                let ids = a.cut.moe_expert_ids.as_mut().unwrap();
                ids.shape[2] = 33;
                ids.data.extend_from_slice(&0i32.to_le_bytes());
            }
            _ => logits(&mut a).shape[1] = 0,
        }
        spot_abort(&a, &b, VerifyError::InvalidTensor);
    }
    let bf16 = output(4, true, DType::BF16, false);
    spot_abort(&bf16, &b, VerifyError::Mismatch(TensorLayoutMismatch));
}

#[test]
fn s3_selection_requires_an_independent_pinned_replay() {
    let pin = entry();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    let out = output(4, false, DType::FP32, false);
    let a = out.evidence(&p, true);
    let b = out.evidence(&p, false);
    for replay in [None, Some(StepEvidence { peer: a.peer, ..b })] {
        let mut engine = VerificationEngine::new(NONCE, SECRET, optimistic(), table(pin));
        assert_eq!(
            engine.process_step(&p, &a, replay.as_ref(), 1, AuditLabel::Unknown),
            AbortAttempt {
                failed_peer: a.peer,
                reason: VerifyError::MissingReplay
            }
        );
        assert!(engine.bans().contains(&a.peer));
        assert_eq!(engine.counters().true_positives, 0);
    }
    let wrong = StepEvidence {
        arith_class: GPU,
        ..b
    };
    assert_abort(
        optimistic(),
        table(pin),
        &p,
        &a,
        &wrong,
        VerifyError::ArithmeticClassMismatch,
    );
}

#[test]
fn s3_unselected_primary_still_requires_finite_data_and_a_pinned_profile() {
    let pin = entry();
    let policy = SpotCheckPolicy::wave(4, 1).unwrap();
    let mut p = plan(4, GPU, CPU, pin.eps_tol_id);
    p.op.stage_id = (0..4)
        .find(|&s| !policy.select_step(&SECRET, 4, s))
        .unwrap();
    let mut out = output(4, false, DType::FP32, false);
    out.sketch =
        JlSketch::project(&NONCE, 4, p.op.stage_id, &floats(&out.cut.hidden_states)).unwrap();
    for (pins, reason) in [
        (CalibTableV1::default(), VerifyError::CalibrationMissing),
        (table(pin), VerifyError::NonFinite),
    ] {
        if reason == VerifyError::NonFinite {
            out.sketch.0[1] = f32::NAN;
        }
        let mut engine = VerificationEngine::new(
            NONCE,
            SECRET,
            VerificationMode::OptimisticSpotCheck(policy),
            pins,
        );
        let a = out.evidence(&p, true);
        assert_eq!(
            engine.process_step(&p, &a, None, 1, AuditLabel::Corrupted),
            AbortAttempt {
                failed_peer: a.peer,
                reason
            }
        );
        assert_eq!(engine.counters().selections, 0);
        assert_eq!(engine.counters().true_positives, 0);
        assert!(engine.bans().contains(&a.peer));
    }
}

#[test]
fn s5_abort_freezes_generation_rejects_late_replies_and_retains_bans() {
    let mut p = plan(4, CPU, CPU, [0; 8]);
    let out = output(4, false, DType::FP32, false);
    let mut a = out.evidence(&p, true);
    let mut b = out.evidence(&p, false);
    let mut engine = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::Exact,
        CalibTableV1::default(),
    );
    let run =
        |engine: &mut VerificationEngine, p: &StepPlan, a: &StepEvidence, b: &StepEvidence| {
            engine.process_step(p, a, Some(b), 42, AuditLabel::Unknown)
        };
    assert_eq!(
        engine.process_step(&p, &a, Some(&b), 1000, AuditLabel::Unknown),
        Stale
    );
    a.token_id = None;
    assert!(matches!(run(&mut engine, &p, &a, &b), AbortAttempt { .. }));
    a.peer = [3; 32];
    a.token_id = b.token_id;
    assert_eq!(run(&mut engine, &p, &a, &b), Stale);
    p.op.attempt_id += 1;
    p.op.generation += 1;
    assert_eq!(run(&mut engine, &p, &a, &b), Stale);
    a.meta = p.meta();
    assert_eq!(run(&mut engine, &p, &a, &b), Stale);
    assert!(!engine.bans().contains(&a.peer));
    b.meta = p.meta();
    assert_eq!(run(&mut engine, &p, &a, &b), Verified);
    assert_eq!(run(&mut engine, &p, &a, &b), Stale);
    a.peer = [1; 32];
    assert_eq!(run(&mut engine, &p, &a, &b), PeerBanned);
    let mut independent = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::Exact,
        CalibTableV1::default(),
    );
    assert_eq!(run(&mut independent, &p, &a, &b), Verified);
}

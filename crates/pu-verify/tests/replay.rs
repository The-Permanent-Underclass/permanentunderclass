#![forbid(unsafe_code)]
mod common;
use common::*;
use pu_proto::{DType, Frame, SessionQuota};
use pu_verify::{SessionVerificationOutcome::*, *};

const POSITIONS: [u32; 9] = [0, 4, 5, 6, 7, 8, 9, 10, 11];
const CODECS: [DType; 3] = [DType::FP32, DType::BF16, DType::Int8B32];

#[test]
fn exact_pu01_prefill_and_eight_cached_decodes() {
    let quota = SessionQuota::new(1024 * 1024);
    for moe in [false, true] {
        for dtype in CODECS {
            let class = ArithmeticClass { dtype, ..CPU };
            let mut engine = VerificationEngine::new(
                NONCE,
                SECRET,
                VerificationMode::Exact,
                CalibTableV1::default(),
            );
            for pos in POSITIONS {
                let p = plan(pos, class, class, [0; 8]);
                let left = output(pos, moe, dtype, false);
                let right = output(pos, moe, dtype, false);
                let request = p.verify_request(output(pos, moe, dtype, false).cut);
                let wire = request.encode().unwrap();
                let request = Frame::decode(&wire, &quota).unwrap();
                assert!(matches!(*request, Frame::VerifyReq { .. }));
                assert!(
                    StepEvidence::from_response(&request, [2; 32], class, [0; 8], None, None)
                        .is_err()
                );
                let response = Frame::VerifyResp {
                    meta: *request.session_meta().unwrap(),
                    cut: right.cut,
                };
                let wire = response.encode().unwrap();
                let response = Frame::decode(&wire, &quota).unwrap();
                let a = left.evidence(&p, true);
                let b = StepEvidence::from_response(
                    &response,
                    [2; 32],
                    class,
                    [0; 8],
                    Some(right.token),
                    Some(&right.sketch),
                )
                .unwrap();
                assert_eq!(
                    engine.process_step(&p, &a, Some(&b), 1, AuditLabel::Honest),
                    Verified
                );
                let wrong = StepEvidence {
                    arith_class: GPU,
                    ..b
                };
                assert_eq!(
                    ExactVerifier::verify(&a, &wrong),
                    Err(VerifyError::ArithmeticClassMismatch)
                );
            }
            assert_eq!(engine.counters().selections, 9);
            assert_eq!(engine.counters().false_alarms, 0);
            assert_eq!(quota.remaining_bytes(), 1024 * 1024);
        }
    }
}

#[test]
fn calibrated_cross_backend_cuts_and_reproducible_selection() {
    for dtype in CODECS {
        let cpu = ArithmeticClass { dtype, ..CPU };
        let gpu = ArithmeticClass { dtype, ..GPU };
        let calibration: Vec<_> = [false, true]
            .into_iter()
            .flat_map(|moe| {
                POSITIONS[..5].iter().map(move |&pos| {
                    (
                        plan(pos, gpu, cpu, [0; 8]),
                        output(pos, moe, dtype, true),
                        output(pos, moe, dtype, false),
                    )
                })
            })
            .collect();
        let samples: Vec<_> = calibration
            .iter()
            .map(|(p, left, right)| (left.evidence(p, true), right.evidence(p, false)))
            .collect();
        let pin = calibrate_from_samples(&samples, 2.0).unwrap();
        assert!(pin.jl_eps_rel_l2 > 0.001 && pin.jl_eps_rel_l2 < 0.005);
        assert_eq!(pin.min_topk_overlap, 1.);
        if dtype == DType::FP32 {
            assert!(pin.eps_abs > 0. && pin.eps_cos > 0. && pin.eps_rel_l2 > 0.);
        }
        for moe in [false, true] {
            let policy = SpotCheckPolicy::new(0.6).unwrap();
            let mut engine = VerificationEngine::new(
                NONCE,
                SECRET,
                VerificationMode::OptimisticSpotCheck(policy),
                table(pin),
            );
            let mut selected = 0;
            for pos in POSITIONS {
                let p = plan(pos, gpu, cpu, pin.eps_tol_id);
                let primary = output(pos, moe, dtype, true);
                let replay = output(pos, moe, dtype, false);
                let (a, b) = (primary.evidence(&p, true), replay.evidence(&p, false));
                // Also test every held-out row independent of the random draw.
                assert_eq!(
                    ToleranceVerifier::verify(&a, &b, &table(pin)),
                    Ok(VerifyVerdict::Match),
                    "{dtype:?}, moe={moe}, pos={pos}"
                );
                let draw = policy.select_step(&SECRET, pos.into(), p.op.stage_id);
                assert_eq!(draw, engine.selected(&p));
                selected += u64::from(draw);
                assert_eq!(
                    engine.process_step(&p, &a, draw.then_some(&b), 1, AuditLabel::Honest),
                    if draw { Verified } else { NotSelected }
                );
            }
            assert!((1..9).contains(&selected));
            assert_eq!(
                engine.counters(),
                VerificationCounters {
                    steps: 9,
                    selections: selected,
                    selected_honest: selected,
                    ..Default::default()
                }
            );
        }
    }
}

#[test]
fn selection_is_not_detection_and_unknown_is_not_an_alarm() {
    let entry = CalibEntryV1::conservative(CPU, CPU).unwrap();
    let policy = SpotCheckPolicy::wave(4, 2).unwrap();
    let mut engine = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::OptimisticSpotCheck(policy),
        table(entry),
    );
    let out = output(4, false, DType::FP32, false);
    let mut expected = VerificationCounters::default();
    for i in 0..100u32 {
        let mut p = plan(4, CPU, CPU, entry.eps_tol_id);
        p.op.generation += i;
        p.op.stage_id = (i % 4) as u16;
        let mut a = out.evidence(&p, true);
        a.peer = [i as u8 + 10; 32];
        let b = out.evidence(&p, false);
        let label = match (i / 4) % 4 {
            0 => AuditLabel::Honest,
            1 => AuditLabel::Unknown,
            _ => AuditLabel::Corrupted,
        };
        let detected = (i / 4) % 4 != 3;
        if detected {
            a.token_id = None;
        }
        let result = engine.process_step(&p, &a, Some(&b), 1, label);
        expected.steps += 1;
        if policy.select_step(&SECRET, 4, p.op.stage_id) {
            expected.selections += 1;
            if detected {
                assert!(matches!(result, AbortAttempt { .. }));
                expected.aborts += 1;
            } else {
                assert_eq!(result, Verified);
            }
            match label {
                AuditLabel::Corrupted => {
                    expected.selected_corrupt += 1;
                    expected.true_positives += u64::from(detected);
                }
                AuditLabel::Honest => {
                    expected.selected_honest += 1;
                    expected.false_alarms += u64::from(detected);
                }
                AuditLabel::Unknown => (),
            }
        } else {
            assert_eq!(result, NotSelected);
        }
    }
    assert_eq!(expected.selections, 50);
    assert!(expected.true_positives > 0 && expected.true_positives < expected.selected_corrupt);
    assert_eq!(engine.counters(), expected);
}

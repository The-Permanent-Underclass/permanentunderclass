#![forbid(unsafe_code)]
//! Adversarial regression tests for Issue #24 (pu-verify).
//! Every test here attacks a boundary: malformed codecs, sparse logits,
//! calibration, selection, session replay, and wire mutation bombs.

mod common;
use common::*;
use pu_proto::registry::OpParamsV1;
use pu_proto::{Cut, DType, Frame, LogitsOut, SessionQuota, TensorCut};
use pu_verify::*;
use std::panic::{catch_unwind, AssertUnwindSafe};

fn clone_tensor(t: &TensorCut) -> TensorCut {
    TensorCut {
        dtype: t.dtype,
        shape: t.shape.clone(),
        data: t.data.clone(),
    }
}

fn clone_logits(l: &LogitsOut) -> LogitsOut {
    match l {
        LogitsOut::Dense(t) => LogitsOut::Dense(clone_tensor(t)),
        LogitsOut::TopK { indices, values } => LogitsOut::TopK {
            indices: clone_tensor(indices),
            values: clone_tensor(values),
        },
    }
}

fn clone_cut(c: &Cut) -> Cut {
    Cut {
        hidden_states: clone_tensor(&c.hidden_states),
        position_ids: clone_tensor(&c.position_ids),
        moe_expert_ids: c.moe_expert_ids.as_ref().map(clone_tensor),
        moe_router_weights: c.moe_router_weights.as_ref().map(clone_tensor),
        draft_mask: c.draft_mask.as_ref().map(clone_tensor),
        kv_anchor: c.kv_anchor,
        logits_out: c.logits_out.as_ref().map(clone_logits),
    }
}

fn clone_plan(p: &StepPlan) -> StepPlan {
    StepPlan {
        op: OpParamsV1 {
            session_nonce: p.op.session_nonce,
            attempt_id: p.op.attempt_id,
            generation: p.op.generation,
            eps_tol_id: p.op.eps_tol_id,
            seq_pos: p.op.seq_pos,
            max_tokens: p.op.max_tokens,
            stage_id: p.op.stage_id,
            flags: p.op.flags,
            req_id: p.op.req_id,
            deadline_unix_ms: p.op.deadline_unix_ms,
        },
        primary_class: p.primary_class,
        replay_class: p.replay_class,
    }
}

fn zero_entry(_dtype: DType) -> CalibEntryV1 {
    CalibEntryV1::new(CPU, CPU, 0., 0., 0., 1., 0.).unwrap()
}

fn exact_mode() -> VerificationMode {
    VerificationMode::Exact
}

fn spot1() -> VerificationMode {
    VerificationMode::OptimisticSpotCheck(SpotCheckPolicy::new(1.).unwrap())
}

fn logits_tensor(out: &mut Output) -> &mut TensorCut {
    match out.cut.logits_out.as_mut().unwrap() {
        LogitsOut::Dense(t) | LogitsOut::TopK { values: t, .. } => t,
    }
}

fn set_hidden(base: &Output, dtype: DType, shape: Vec<u32>, data: Vec<u8>) -> Output {
    let mut out = Output {
        cut: clone_cut(&base.cut),
        sketch: base.sketch,
        token: base.token,
    };
    out.cut.hidden_states = TensorCut { dtype, shape, data };
    out
}

fn byte_tensor(dtype: DType, shape: Vec<u32>, data: Vec<u8>) -> TensorCut {
    TensorCut { dtype, shape, data }
}

fn no_router_cut_topk(ids: &[u32], scores: &[f32]) -> Output {
    let base = output(4, false, DType::FP32, false);
    let mut out = Output {
        cut: clone_cut(&base.cut),
        sketch: base.sketch,
        token: base.token,
    };
    let k = ids.len() as u32;
    let shape = vec![1, 1, k];
    out.cut.moe_expert_ids = None;
    out.cut.moe_router_weights = None;
    out.cut.logits_out = Some(LogitsOut::TopK {
        indices: byte_tensor(
            DType::Int32,
            shape.clone(),
            ids.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
        values: byte_tensor(
            DType::FP32,
            shape,
            scores.iter().flat_map(|x| x.to_le_bytes()).collect(),
        ),
    });
    out
}

// ---------------------------------------------------------------------------
// S2: wire bombs, truncated frames, every single payload-bit flip.
// ---------------------------------------------------------------------------

#[test]
fn rt_s2_wire_length_bombs_truncation_and_exhaustive_payload_bitflip() {
    let p = plan(4, CPU, CPU, [0; 8]);
    let truthful = output(4, true, DType::BF16, false);
    let response = Frame::VerifyResp {
        meta: p.meta(),
        cut: clone_cut(&truthful.cut),
    };
    let wire = response.encode().unwrap();
    let quota = SessionQuota::new(1 << 20);

    // Header length bomb for a VerifyResp (cap 4 MiB, max u32 must fail pre-alloc).
    let mut bomb = wire.clone();
    bomb[8..12].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(Frame::decode(&bomb, &quota).is_err());
    let mut bomb = wire.clone();
    bomb[8..12].copy_from_slice(&(4 * 1024 * 1024u32 + 1).to_le_bytes());
    assert!(Frame::decode(&bomb, &quota).is_err());
    // Truncated header and every truncated prefix.
    for n in 0..wire.len() {
        assert!(
            Frame::decode(&wire[..n], &quota).is_err(),
            "truncation {n} accepted"
        );
    }
    // Trailing bytes rejected.
    let mut extra = wire.clone();
    extra.push(0);
    assert!(Frame::decode(&extra, &quota).is_err());
    // Quota is enforced before body allocation.
    let tiny = SessionQuota::new(16);
    assert!(Frame::decode(&wire, &tiny).is_err());
    assert_eq!(tiny.remaining_bytes(), 16);

    // Every single payload bit flip must not decode to the same honest evidence.
    let primary = truthful.evidence(&p, true);
    let pin = zero_entry(DType::BF16);
    for i in 12..wire.len() {
        for bit in 0..8u8 {
            let mut bad = wire.clone();
            bad[i] ^= 1 << bit;
            let decoded = Frame::decode(&bad, &quota);
            let Ok(frame) = decoded else { continue };
            let replay = StepEvidence::from_response(
                &frame,
                [2; 32],
                CPU,
                [0; 8],
                Some(truthful.token),
                Some(&truthful.sketch),
            );
            let Ok(replay) = replay else { continue };
            assert!(
                !matches!(
                    ExactVerifier::verify(&primary, &replay),
                    Ok(VerifyVerdict::Match)
                ),
                "wire byte {i} bit {bit} slipped past exact"
            );
            // BF16 has no ignored padding logical elements; zero-tol must reject too.
            let calib = table(pin);
            assert!(
                !matches!(
                    ToleranceVerifier::verify(&primary, &replay, &calib),
                    Ok(VerifyVerdict::Match)
                ),
                "wire byte {i} bit {bit} slipped past tolerance"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// S2: malformed local layouts / overflows never panic and fail closed.
// ---------------------------------------------------------------------------

#[test]
fn rt_s2_malformed_layout_overflow_and_truncation_matrix() {
    let pin = CalibEntryV1::new(GPU, CPU, 1., 1., 1., 0., 1.).unwrap();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    let b = output(4, true, DType::FP32, false);
    let b_ev = b.evidence(&p, false);
    let calib = table(pin);

    let mut cases: Vec<(&str, Output)> = Vec::new();
    macro_rules! push {
        ($name:expr, $f:expr) => {{
            let mut a = Output {
                cut: clone_cut(&b.cut),
                sketch: b.sketch,
                token: b.token,
            };
            $f(&mut a);
            cases.push(($name, a));
        }};
    }
    push!("hidden huge product", |a: &mut Output| {
        a.cut.hidden_states.shape = vec![u32::MAX, u32::MAX, u32::MAX];
    });
    push!("hidden zero axis", |a: &mut Output| {
        a.cut.hidden_states.shape[2] = 0;
    });
    push!("hidden rank4", |a: &mut Output| {
        a.cut.hidden_states.shape.push(1);
    });
    push!("hidden short data", |a: &mut Output| {
        a.cut.hidden_states.data.pop();
    });
    push!("hidden extra data", |a: &mut Output| {
        a.cut.hidden_states.data.push(0);
    });
    push!("hidden bad dtype", |a: &mut Output| {
        a.cut.hidden_states.dtype = DType::Int32;
    });
    push!("position wrong prefix", |a: &mut Output| {
        a.cut.position_ids.shape[1] = 2;
        a.cut.position_ids.data.extend_from_slice(&0u32.to_le_bytes());
    });
    push!("ids top_k=33", |a: &mut Output| {
        let ids = a.cut.moe_expert_ids.as_mut().unwrap();
        ids.shape[2] = 33;
        ids.data.extend_from_slice(&0i32.to_le_bytes());
    });
    push!("ids zero experts", |a: &mut Output| {
        let ids = a.cut.moe_expert_ids.as_mut().unwrap();
        ids.shape[2] = 0;
        ids.data.clear();
    });
    push!("router without ids", |a: &mut Output| {
        a.cut.moe_expert_ids = None;
    });
    push!("router shape mismatch", |a: &mut Output| {
        let w = a.cut.moe_router_weights.as_mut().unwrap();
        w.shape = vec![1, 1, 1];
        w.data.truncate(4);
    });
    push!("router wrong dtype", |a: &mut Output| {
        a.cut.moe_router_weights.as_mut().unwrap().dtype = DType::BF16;
    });
    push!("dense logits rank2", |a: &mut Output| {
        if let Some(LogitsOut::TopK { values, .. }) = &mut a.cut.logits_out {
            let mut t = clone_tensor(values);
            t.shape = vec![1, 97];
            t.data.truncate(97 * 4);
            a.cut.logits_out = Some(LogitsOut::Dense(t));
        }
    });
    push!("topk indices non-int32", |a: &mut Output| {
        if let Some(LogitsOut::TopK { indices, .. }) = &mut a.cut.logits_out {
            indices.dtype = DType::Uint8;
        }
    });
    push!("topk values shape mismatch", |a: &mut Output| {
        if let Some(LogitsOut::TopK { values, .. }) = &mut a.cut.logits_out {
            values.shape[2] -= 1;
            values.data.truncate(31 * 4);
        }
    });
    push!("draft mask rank1", |a: &mut Output| {
        a.cut.draft_mask = Some(byte_tensor(DType::Uint8, vec![1], vec![1]));
    });
    push!("draft mask bad dtype", |a: &mut Output| {
        a.cut.draft_mask = Some(byte_tensor(DType::FP32, vec![1, 1], vec![0; 4]));
    });

    for (name, a) in cases {
        let a_ev = a.evidence(&p, true);
        let exact = catch_unwind(AssertUnwindSafe(|| ExactVerifier::verify(&a_ev, &b_ev)));
        let tol = catch_unwind(AssertUnwindSafe(|| {
            ToleranceVerifier::verify(&a_ev, &b_ev, &calib)
        }));
        assert!(exact.is_ok(), "exact panicked on {name}: {exact:?}");
        assert!(tol.is_ok(), "tolerance panicked on {name}: {tol:?}");
        assert!(
            !matches!(exact.unwrap(), Ok(VerifyVerdict::Match)),
            "exact accepted malformed {name}"
        );
        assert!(
            !matches!(tol.unwrap(), Ok(VerifyVerdict::Match)),
            "tolerance accepted malformed {name}"
        );
        // Engine must abort and ban, never panic.
        let mut engine = VerificationEngine::new(NONCE, SECRET, spot1(), table(pin));
        let outcome = engine.process_step(&p, &a_ev, Some(&b.evidence(&p, false)), 1, AuditLabel::Corrupted);
        assert!(matches!(outcome, SessionVerificationOutcome::AbortAttempt { .. }), "{name}: {outcome:?}");
        assert!(engine.bans().contains(&[1; 32]));
    }
}

// ---------------------------------------------------------------------------
// Codecs: FP16/Int4/Fp8/Int8/BF16/FP32 boundaries, NaN/Inf, padding.
// ---------------------------------------------------------------------------

#[test]
fn rt_codec_boundaries_nonfinite_and_padding_strictness() {
    let base = output(4, false, DType::FP32, false);

    // FP16: 1.0 x32, subnormal/negative max, NaN/Inf poison.
    let fp16_ones: Vec<u8> = (0..32u16)
        .flat_map(|_| 0x3c00u16.to_le_bytes())
        .collect();
    let fp16 = set_hidden(&base, DType::FP16, vec![1, 1, 32], fp16_ones.clone());
    let pin = zero_entry(DType::FP16);
    let p = plan(4, CPU, CPU, pin.eps_tol_id);
    let e = fp16.evidence(&p, true);
    let e2 = fp16.evidence(&p, false);
    assert_eq!(ExactVerifier::verify(&e, &e2), Ok(VerifyVerdict::Match));
    assert_eq!(ToleranceVerifier::verify(&e, &e2, &table(pin)), Ok(VerifyVerdict::Match));
    for poison in [0x7c00u16, 0xfc00, 0x7e00, 0x7c01, 0xffff] {
        let mut bad = fp16_ones.clone();
        bad[..2].copy_from_slice(&poison.to_le_bytes());
        let poisoned = set_hidden(&base, DType::FP16, vec![1, 1, 32], bad);
        let be = poisoned.evidence(&p, true);
        assert_eq!(
            ToleranceVerifier::verify(&be, &e2, &table(pin)),
            Err(VerifyError::NonFinite),
            "fp16 poison {poison:#x}"
        );
        assert_eq!(
            ExactVerifier::verify(&be, &e2),
            Ok(VerifyVerdict::Mismatch(MismatchKind::ExactBitDigestMismatch))
        );
    }
    // Mutate one mantissa bit: bit-flip is a different finite value.
    let mut fp16_flip = fp16_ones.clone();
    fp16_flip[1] ^= 1;
    let flipped = set_hidden(&base, DType::FP16, vec![1, 1, 32], fp16_flip);
    assert_ne!(
        ToleranceVerifier::verify(&flipped.evidence(&p, true), &e2, &table(pin)),
        Ok(VerifyVerdict::Match)
    );

    // Int8B32: scale BF16 1.0, logical +1s, one scale NaN / negative.
    let mut int8 = vec![1u8; 32];
    int8.extend_from_slice(&[0x80, 0x3f]); // 1.0
    let i8o = set_hidden(&base, DType::Int8B32, vec![1, 1, 32], int8.clone());
    let pin8 = zero_entry(DType::Int8B32);
    let p8 = plan(4, CPU, CPU, pin8.eps_tol_id);
    assert_eq!(
        ToleranceVerifier::verify(&i8o.evidence(&p8, true), &i8o.evidence(&p8, false), &table(pin8)),
        Ok(VerifyVerdict::Match)
    );
    let mut nan_scale = int8.clone();
    nan_scale[32..34].copy_from_slice(&[0xc0, 0x7f]); // BF16 quiet NaN
    let no = set_hidden(&base, DType::Int8B32, vec![1, 1, 32], nan_scale);
    assert_eq!(
        ToleranceVerifier::verify(&no.evidence(&p8, true), &i8o.evidence(&p8, false), &table(pin8)),
        Err(VerifyError::NonFinite)
    );
    let mut neg_scale = int8.clone();
    neg_scale[32..34].copy_from_slice(&[0x80, 0xbf]); // -1.0
    let ng = set_hidden(&base, DType::Int8B32, vec![1, 1, 32], neg_scale);
    assert_eq!(
        ToleranceVerifier::verify(&ng.evidence(&p8, true), &i8o.evidence(&p8, false), &table(pin8)),
        Err(VerifyError::InvalidTensor)
    );

    // Int4B32: padding nibble mutation is exact-rejected but tolerance-ignored.
    let mut int4 = vec![0x11u8; 16];
    int4.extend_from_slice(&[0x80, 0x3f]);
    let i4 = set_hidden(&base, DType::Int4B32, vec![1, 1, 32], int4);
    let pin4 = zero_entry(DType::Int4B32);
    let p4 = plan(4, CPU, CPU, pin4.eps_tol_id);
    let mut pad = vec![0x11u8; 16];
    pad.extend_from_slice(&[0x80, 0x3f]);
    // shape has 1 logical nibble; byte 1 is padding.
    let i4pad = set_hidden(&base, DType::Int4B32, vec![1, 1, 1], pad.clone());
    let i4pad_alt = set_hidden(
        &base,
        DType::Int4B32,
        vec![1, 1, 1],
        {
            let mut v = pad.clone();
            v[1] ^= 0x0f;
            v
        },
    );
    assert_eq!(
        ExactVerifier::verify(&i4pad.evidence(&p4, true), &i4pad_alt.evidence(&p4, false)),
        Ok(VerifyVerdict::Mismatch(MismatchKind::ExactBitDigestMismatch))
    );
    // Logical value is the same (padding nibble ignored) -> tolerance passes.
    assert_eq!(
        ToleranceVerifier::verify(
            &i4pad.evidence(&p4, true),
            &i4pad_alt.evidence(&p4, false),
            &table(pin4)
        ),
        Ok(VerifyVerdict::Match)
    );
    let _ = i4;

    // Fp8B32 E4M3FN: 1.0 x32 then NaN byte 0x7f, and -0 accepted.
    let mut fp8 = vec![0x38u8; 32];
    fp8.extend_from_slice(&[0x80, 0x3f]);
    let f8 = set_hidden(&base, DType::Fp8B32, vec![1, 1, 32], fp8.clone());
    let pinf = zero_entry(DType::Fp8B32);
    let pf = plan(4, CPU, CPU, pinf.eps_tol_id);
    assert_eq!(
        ToleranceVerifier::verify(&f8.evidence(&pf, true), &f8.evidence(&pf, false), &table(pinf)),
        Ok(VerifyVerdict::Match)
    );
    for bad in [0x7fu8, 0xff] {
        let mut poison = fp8.clone();
        poison[0] = bad;
        let po = set_hidden(&base, DType::Fp8B32, vec![1, 1, 32], poison);
        assert_eq!(
            ToleranceVerifier::verify(&po.evidence(&pf, true), &f8.evidence(&pf, false), &table(pinf)),
            Err(VerifyError::NonFinite)
        );
    }
}

// ---------------------------------------------------------------------------
// Sparse TopK: all 24 permutations, partial overlap, duplicates, K=1..32.
// ---------------------------------------------------------------------------

#[test]
fn rt_sparse_topk_permutations_duplicates_and_compaction_edges() {
    let pin = CalibEntryV1::new(CPU, CPU, 1e9, 1e9, 1., 1., 0.).unwrap();
    let p = plan(4, CPU, CPU, pin.eps_tol_id);
    let calib = table(pin);

    // Exhaust all 24 permutations of 4 (id, score) pairs.
    let ids = [5u32, 3, 7, 2];
    let scores = [9f32, 4., 2., 1.];
    let base = no_router_cut_topk(&ids, &scores);
    let mut perms = Vec::new();
    fn permute(v: &mut Vec<usize>, k: usize, out: &mut Vec<Vec<usize>>) {
        if k == v.len() {
            out.push(v.clone());
            return;
        }
        for i in k..v.len() {
            v.swap(k, i);
            permute(v, k + 1, out);
            v.swap(k, i);
        }
    }
    permute(&mut vec![0, 1, 2, 3], 0, &mut perms);
    assert_eq!(perms.len(), 24);
    let bev = base.evidence(&p, false);
    for order in &perms {
        let pid: Vec<u32> = order.iter().map(|&i| ids[i]).collect();
        let psc: Vec<f32> = order.iter().map(|&i| scores[i]).collect();
        let a = no_router_cut_topk(&pid, &psc);
        assert_eq!(
            ToleranceVerifier::verify(&a.evidence(&p, true), &bev, &calib),
            Ok(VerifyVerdict::Match),
            "perm {order:?}"
        );
    }

    // Partial overlap with all 4 unmatched patterns exercises left/right compaction.
    for (pid, psc) in [
        (vec![1u32, 3, 5, 7], vec![9., 4., 2., 1.]),
        (vec![3, 4, 5, 6], vec![9., 4., 2., 1.]),
        (vec![2, 4, 6, 8], vec![9., 4., 2., 1.]),
        (vec![0, 1, 2, 3], vec![9., 4., 2., 1.]),
    ] {
        let a = no_router_cut_topk(&pid, &psc);
        let r = ToleranceVerifier::verify(&a.evidence(&p, true), &bev, &calib).unwrap();
        assert!(
            matches!(r, VerifyVerdict::Mismatch(MismatchKind::TopKOverlap))
                || matches!(r, VerifyVerdict::Mismatch(MismatchKind::AbsoluteError)),
            "{pid:?} gave {r:?}"
        );
    }

    // Duplicate IDs in either side must be InvalidTensor.
    let dup = no_router_cut_topk(&[5, 5, 7, 2], &scores);
    assert_eq!(
        ToleranceVerifier::verify(&dup.evidence(&p, true), &bev, &calib),
        Err(VerifyError::InvalidTensor)
    );

    // K=1..=32 sweep with reversed and repeated patterns; no panics, match works.
    for k in 1..=32u32 {
        let ids: Vec<u32> = (0..k).map(|i| i * 3 + 1).collect();
        let scores: Vec<f32> = (0..k).map(|i| (k - i) as f32).collect();
        let a = no_router_cut_topk(&ids, &scores);
        let rev_ids: Vec<u32> = ids.iter().rev().copied().collect();
        let rev_scores: Vec<f32> = scores.iter().rev().copied().collect();
        let b = no_router_cut_topk(&rev_ids, &rev_scores);
        assert_eq!(
            ToleranceVerifier::verify(&a.evidence(&p, true), &b.evidence(&p, false), &calib),
            Ok(VerifyVerdict::Match),
            "k={k}"
        );
        if k > 1 {
            let mut swapped = scores.clone();
            swapped.swap(0, 1);
            let s = no_router_cut_topk(&ids, &swapped);
            // Same tokens, swapped scores: abs or rank must fire.
            assert_ne!(
                ToleranceVerifier::verify(&s.evidence(&p, true), &a.evidence(&p, false), &calib),
                Ok(VerifyVerdict::Match),
                "k={k} score swap accepted"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Calibration canonicalization, tamper matrix, outward rounding, no fallback.
// ---------------------------------------------------------------------------

#[test]
fn rt_calibration_tamper_outward_rounding_and_negative_zero() {
    let pin = CalibEntryV1::new(CPU, GPU, 0.01, 0.002, 0.00001, 0.95, 0.003).unwrap();
    assert_eq!(pin.validate(), Ok(()));
    // Reverse argument order canonicalizes to identical entry.
    assert_eq!(CalibEntryV1::new(GPU, CPU, 0.01, 0.002, 0.00001, 0.95, 0.003).unwrap(), pin);

    // Tamper every field/hash bit; insert must reject.
    for idx in 0..5 {
        let mut bad_values = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -1e-9];
        if idx == 2 || idx == 3 {
            bad_values.push(1.0000001);
        }
        for v in bad_values {
            let fields = match idx {
                0 => (v, 0., 0., 1., 0.),
                1 => (0., v, 0., 1., 0.),
                2 => (0., 0., v, 1., 0.),
                3 => (0., 0., 0., v, 0.),
                _ => (0., 0., 0., 1., v),
            };
            let bad = CalibEntryV1::new(CPU, GPU, fields.0, fields.1, fields.2, fields.3, fields.4);
            assert_eq!(
                bad,
                Err(VerifyError::InvalidCalibration),
                "idx {idx} value {v:?}"
            );
        }
    }
    for byte in [0usize, 31] {
        let mut h = pin;
        h.entry_hash[byte] ^= 1;
        let mut t = CalibTableV1::default();
        assert_eq!(t.insert(h), Err(VerifyError::InvalidCalibration));
        let mut id = pin;
        id.eps_tol_id[byte % 8] ^= 1;
        assert_eq!(t.insert(id), Err(VerifyError::InvalidCalibration));
        let mut eps = pin;
        eps.eps_abs = f32::from_bits(eps.eps_abs.to_bits() ^ 1);
        assert_eq!(t.insert(eps), Err(VerifyError::InvalidCalibration));
    }

    // Lookup reversed pair works, unknown ID/class fails closed.
    let t = table(pin);
    assert_eq!(t.lookup(GPU, CPU, pin.eps_tol_id), Ok(&pin));
    assert_eq!(t.lookup(CPU, GPU, [0; 8]), Err(VerifyError::CalibrationMissing));
    let custom = ArithmeticClass { backend_vendor: VendorId::Custom(9), ..CPU };
    assert_eq!(t.lookup(custom, CPU, pin.eps_tol_id), Err(VerifyError::CalibrationMissing));
    assert_eq!(
        CalibEntryV1::conservative(custom, CPU),
        Err(VerifyError::CalibrationMissing)
    );

    // Negative zero: distinct eps hash but identical numeric zero thresholds.
    let pos = CalibEntryV1::new(CPU, GPU, 0., 0., 0., 1., 0.).unwrap();
    let neg = CalibEntryV1::new(CPU, GPU, -0.0, -0.0, -0.0, 1., -0.0).unwrap();
    assert_ne!(pos.eps_tol_id, neg.eps_tol_id);
    let mut mixed = CalibTableV1::default();
    mixed.insert(pos).unwrap();
    mixed.insert(neg).unwrap();
    let out = output(4, false, DType::FP32, false);
    let pop = plan(4, CPU, GPU, pos.eps_tol_id);
    let pa = out.evidence(&pop, true);
    let pb = out.evidence(&pop, false);
    assert_eq!(
        ToleranceVerifier::verify(&pa, &pb, &mixed),
        Ok(VerifyVerdict::Match)
    );
    let mut flipped = Output {
        cut: clone_cut(&out.cut),
        sketch: out.sketch,
        token: out.token,
    };
    logits_tensor(&mut flipped).data[0] ^= 1;
    let fpb = flipped.evidence(&pop, false);
    let r = ToleranceVerifier::verify(&pa, &fpb, &mixed).unwrap();
    assert!(matches!(r, VerifyVerdict::Mismatch(_)), "-0.0 tolerance became loose: {r:?}");

    // calibrate_from_samples: rejection matrix + outward rounding never rejects samples.
    let mut base = output(4, true, DType::FP32, false);
    let drift = output(4, true, DType::FP32, true);
    let mut p = plan(4, GPU, CPU, [0; 8]);
    let noise = 0.000_123_456_789f64 as f32;
    for i in 0..base.cut.hidden_states.data.len() / 4 {
        let x = f32::from_le_bytes(base.cut.hidden_states.data[4 * i..4 * i + 4].try_into().unwrap());
        base.cut.hidden_states.data[4 * i..4 * i + 4]
            .copy_from_slice(&(x + noise).to_le_bytes());
    }
    base.sketch = JlSketch::project(&NONCE, 4, 2, &floats(&base.cut.hidden_states)).unwrap();
    let sample = (base.evidence(&p, true), drift.evidence(&p, false));
    for margin in [0.0, 0.999, -1., f64::NAN, f64::INFINITY] {
        assert_eq!(
            calibrate_from_samples(&[sample], margin),
            Err(VerifyError::InvalidCalibration),
            "margin {margin}"
        );
    }
    assert_eq!(calibrate_from_samples(&[], 1.), Err(VerifyError::InvalidCalibration));
    let mut no_sketch = sample;
    no_sketch.0.sketch = None;
    assert_eq!(
        calibrate_from_samples(&[no_sketch], 1.),
        Err(VerifyError::MissingSketch)
    );
    let fitted = calibrate_from_samples(&[sample], 1.0).unwrap();
    fitted.validate().unwrap();
    p.op.eps_tol_id = fitted.eps_tol_id;
    assert_eq!(
        ToleranceVerifier::verify(
            &base.evidence(&p, true),
            &drift.evidence(&p, false),
            &table(fitted)
        ),
        Ok(VerifyVerdict::Match)
    );
}

// ---------------------------------------------------------------------------
// JL sketch: determinism, linearity, tamper sensitivity, decode fuzz.
// ---------------------------------------------------------------------------

#[test]
fn rt_jl_sketch_tamper_and_domain_binding() {
    let x: Vec<f32> = (0..128).map(|i| (i as f32).sin() * 3.0).collect();
    let s = JlSketch::project(&NONCE, 9, 2, &x).unwrap();
    assert!(s == JlSketch::project(&NONCE, 9, 2, &x).unwrap());
    assert!(s != JlSketch::project(&NONCE, 10, 2, &x).unwrap());
    assert!(s != JlSketch::project(&NONCE, 9, 3, &x).unwrap());
    assert!(s != JlSketch::project(&[44; 16], 9, 2, &x).unwrap());

    // Single-element perturbation at the last index must move the sketch.
    let mut y = x.clone();
    let last = y.len() - 1;
    y[last] += 0.01 * y[last].abs().max(1.0);
    let sy = JlSketch::project(&NONCE, 9, 2, &y).unwrap();
    assert!(s != sy);
    let mut diff = 0f64;
    let mut norm = 0f64;
    for (a, b) in s.0.iter().zip(&sy.0) {
        diff += f64::from(*a - *b).powi(2);
        norm += f64::from(*a).powi(2);
    }
    assert!((diff.sqrt() / norm.sqrt().max(1e-12)) > 1e-4);

    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut poisoned = x.clone();
        poisoned[127] = bad;
        assert!(matches!(
            JlSketch::project(&NONCE, 9, 2, &poisoned),
            Err(VerifyError::NonFinite)
        ));
        let mut bytes = s.encode().unwrap();
        let off = 63 * 4;
        bytes[off..off + 4].copy_from_slice(&bad.to_le_bytes());
        assert!(matches!(JlSketch::decode(&bytes), Err(VerifyError::NonFinite)));
    }
    assert!(matches!(JlSketch::project(&NONCE, 0, 0, &[]), Err(VerifyError::InvalidTensor)));

    // Sketch tamper only (wire bytes equal) rejects with SketchMismatch.
    let reference = output(4, false, DType::Int8B32, false);
    let prequant = floats(&output(4, false, DType::FP32, false).cut.hidden_states);
    let pin = CalibEntryV1::new(GPU, CPU, 1., 1., 1., 0., 0.001).unwrap();
    let p = plan(4, GPU, CPU, pin.eps_tol_id);
    let mut primary = Output {
        cut: clone_cut(&reference.cut),
        sketch: reference.sketch,
        token: reference.token,
    };
    for (scale, expected_mismatch) in
        [(1.0f32, false), (1.0005, false), (1.002, true), (1.05, true)]
    {
        let scaled: Vec<f32> = prequant.iter().map(|v| v * scale).collect();
        primary.sketch = JlSketch::project(&NONCE, 4, 2, &scaled).unwrap();
        let r = ToleranceVerifier::verify(
            &primary.evidence(&p, true),
            &reference.evidence(&p, false),
            &table(pin),
        )
        .unwrap();
        assert_eq!(
            matches!(r, VerifyVerdict::Mismatch(MismatchKind::SketchMismatch)),
            expected_mismatch,
            "scale {scale} gave {r:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Spot-check selection probabilities and wave exactness.
// ---------------------------------------------------------------------------

#[test]
fn rt_spot_selection_boundaries_domains_and_wave_invariants() {
    for p in [0., -0., -0.1, 1.0000001, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(matches!(SpotCheckPolicy::new(p), Err(VerifyError::InvalidPolicy)), "p={p}");
    }
    let always = SpotCheckPolicy::new(1.).unwrap();
    for step in 0..2000u64 {
        assert!(always.select_step(&SECRET, step, 0));
        assert!(always.select_step(&SECRET, step, u16::MAX));
    }
    let half = SpotCheckPolicy::new(0.5).unwrap();
    let mut hits = 0;
    for step in 0..10_000u64 {
        hits += u64::from(half.select_step(&SECRET, step, 2));
    }
    assert!((4800..5200).contains(&hits), "bias hit {hits}");
    // Domain separation: stage tag changes draw; secret/step changes draw.
    assert_ne!(
        (0..64).map(|s| half.select_step(&SECRET, s, 1)).collect::<Vec<_>>(),
        (0..64).map(|s| half.select_step(&SECRET, s, 2)).collect::<Vec<_>>()
    );
    assert_ne!(
        (0..64).map(|s| half.select_step(&SECRET, s, 1)).collect::<Vec<_>>(),
        (0..64).map(|s| half.select_step(&[9; 32], s, 1)).collect::<Vec<_>>()
    );
    // p = 2^-32 should not be rounded up to p=1 or left always false.
    let one_word = SpotCheckPolicy::new(1.0 / 4294967296.0).unwrap();
    let rare_hits: u32 = (0..10_000u64)
        .map(|s| u32::from(one_word.select_step(&SECRET, s, 0)))
        .sum();
    assert_eq!(rare_hits, 0); // expected 2.3e-6 over 10k; exact draw should be ~never

    for (s, k) in [(0, 0), (5, 0), (5, 6), (1, 2)] {
        assert!(matches!(SpotCheckPolicy::wave(s, k), Err(VerifyError::InvalidPolicy)));
    }
    for (stages, shadows) in [(1u16, 1u16), (2, 1), (2, 2), (17, 5), (64, 64), (64, 1)] {
        let pol = SpotCheckPolicy::wave(stages, shadows).unwrap();
        assert!(!pol.select_step(&SECRET, 0, stages));
        for step in 0..200u64 {
            let n = (0..stages)
                .filter(|&stage| pol.select_step(&SECRET, step, stage))
                .count();
            assert_eq!(n, usize::from(shadows), "stages={stages} k={shadows} step={step}");
        }
        // Same secret+step reproducible; different step often differs when k<stages.
        let a: Vec<_> = (0..stages).map(|s| pol.select_step(&SECRET, 7, s)).collect();
        let b: Vec<_> = (0..stages).map(|s| pol.select_step(&SECRET, 7, s)).collect();
        assert_eq!(a, b);
        if shadows < stages {
            let c: Vec<_> = (0..stages).map(|s| pol.select_step(&SECRET, 8, s)).collect();
            assert_ne!(a, c);
        }
    }
}

// ---------------------------------------------------------------------------
// S3/S5: session fences, late replies, ban persistence, counters.
// ---------------------------------------------------------------------------

#[test]
fn rt_session_failover_bans_late_replies_and_deadline_boundary() {
    let p = plan(4, CPU, CPU, [0; 8]);
    let out4 = output(4, true, DType::FP32, false);
    let a = out4.evidence(&p, true);
    let b = out4.evidence(&p, false);
    let mut engine = VerificationEngine::new(
        NONCE,
        SECRET,
        exact_mode(),
        CalibTableV1::default(),
    );
    // Deadline is exclusive: now == deadline is stale and must not ban.
    assert_eq!(
        engine.process_step(&p, &a, Some(&b), 1000, AuditLabel::Unknown),
        SessionVerificationOutcome::Stale
    );
    // Wrong session nonce stale.
    let mut wrong_nonce = plan(4, CPU, CPU, [0; 8]);
    wrong_nonce.op.session_nonce[0] ^= 1;
    let wa = out4.evidence(&wrong_nonce, true);
    let wb = out4.evidence(&wrong_nonce, false);
    assert_eq!(
        engine.process_step(&wrong_nonce, &wa, Some(&wb), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Stale
    );
    assert_eq!(
        engine.process_step(&p, &a, Some(&b), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Verified
    );
    // Duplicate / regressed position same stage stale; same pos other stage ok.
    assert_eq!(
        engine.process_step(&p, &a, Some(&b), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Stale
    );
    let mut stage3 = clone_plan(&p);
    stage3.op.stage_id = 3;
    let a3 = out4.evidence(&stage3, true);
    let b3 = out4.evidence(&stage3, false);
    assert_eq!(
        engine.process_step(&stage3, &a3, Some(&b3), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Verified
    );

    // Abort at pos 5 freezes generation and bans peer [1;32].
    let p5 = plan(5, CPU, CPU, [0; 8]);
    let out5 = output(5, true, DType::FP32, false);
    let a5 = StepEvidence { token_id: Some(999), ..out5.evidence(&p5, true) };
    let b5 = out5.evidence(&p5, false);
    assert!(matches!(
        engine.process_step(&p5, &a5, Some(&b5), 1, AuditLabel::Corrupted),
        SessionVerificationOutcome::AbortAttempt { .. }
    ));
    assert!(engine.bans().contains(&[1; 32]));
    // Late reply from old generation/attempt after freeze is Stale, not banned.
    let p6 = plan(6, CPU, CPU, [0; 8]);
    let out6 = output(6, true, DType::FP32, false);
    let mut a6 = out6.evidence(&p6, true);
    a6.peer = [7; 32];
    let mut b6 = out6.evidence(&p6, false);
    b6.peer = [8; 32];
    assert_eq!(
        engine.process_step(&p6, &a6, Some(&b6), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Stale
    );
    assert!(!engine.bans().contains(&[2; 32]));

    // Replacement generation: new attempt, new peer, replays committed prefix.
    let mut rep = plan(5, CPU, CPU, [0; 8]);
    rep.op.generation = 2;
    rep.op.attempt_id = 9;
    let mut ra5 = out5.evidence(&rep, true);
    ra5.peer = [7; 32];
    let mut rb5 = out5.evidence(&rep, false);
    rb5.peer = [8; 32];
    assert_eq!(
        engine.process_step(&rep, &ra5, Some(&rb5), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Verified
    );
    // Banned peer stays banned across generations (even with fresh metadata).
    let mut old_peer = ra5;
    old_peer.peer = [1; 32];
    assert_eq!(
        engine.process_step(&rep, &old_peer, Some(&rb5), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::PeerBanned
    );
    // Banned replay peer short-circuits without poisoning primary or state.
    let mut p6rep = clone_plan(&rep);
    p6rep.op.seq_pos = 6;
    let mut ra6 = out6.evidence(&p6rep, true);
    ra6.peer = [7; 32];
    let mut rb6 = out6.evidence(&p6rep, false);
    rb6.peer = [1; 32];
    assert_eq!(
        engine.process_step(&p6rep, &ra6, Some(&rb6), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::PeerBanned
    );
    assert!(!engine.bans().contains(&[7; 32]));
    let rb6_ok = out6.evidence(&p6rep, false);
    assert_eq!(
        engine.process_step(&p6rep, &ra6, Some(&rb6_ok), 1, AuditLabel::Unknown),
        SessionVerificationOutcome::Verified
    );

    let c = engine.counters();
    assert_eq!(c.steps, 5);
    assert_eq!(c.aborts, 1);
    assert_eq!(c.banned_rejections, 2);
    assert!(c.stale_drops >= 3);

    // Abort debug never prints peer bytes (S6).
    let msg = format!(
        "{:?}",
        SessionVerificationOutcome::AbortAttempt {
            failed_peer: [0xde; 32],
            reason: VerifyError::Mismatch(MismatchKind::ExactBitDigestMismatch)
        }
    );
    assert!(!msg.contains("222"));
    assert_eq!(
        VerifyError::NonFinite.to_string(),
        "non-finite value"
    );
}

// ---------------------------------------------------------------------------
// Deterministic fuzz: mutated cuts never panic; exact never false-matches.
// ---------------------------------------------------------------------------

struct Xor(u64);
impl Xor {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn pick(&mut self, n: usize) -> usize {
        (self.next() as usize) % n
    }
}

#[test]
fn rt_fuzz_mutated_cuts_never_panic_and_exact_never_matches() {
    let mut rng = Xor(0x5eed_2026_0024_aaaa);
    let pin = CalibEntryV1::new(CPU, CPU, 4., 4., 1., 0., 4.).unwrap();
    for iter in 0..300 {
        let dtype = [DType::FP32, DType::BF16, DType::Int8B32][iter % 3];
        let moe = iter % 2 == 0;
        let pos = 4 + (iter % 8) as u32;
        let p = plan(pos, CPU, CPU, pin.eps_tol_id);
        let honest = output(pos, moe, dtype, false);
        let mut mutated = Output {
            cut: clone_cut(&honest.cut),
            sketch: honest.sketch,
            token: honest.token,
        };
        match rng.next() % 12 {
            0 => {
                let d = &mut mutated.cut.hidden_states.data;
                let i = rng.pick(d.len());
                d[i] ^= 1 << (rng.next() % 8);
            }
            1 => {
                let d = &mut logits_tensor(&mut mutated).data;
                let i = rng.pick(d.len());
                d[i] ^= 1 << (rng.next() % 8);
            }
            2 => {
                if let Some(ids) = &mut mutated.cut.moe_expert_ids {
                    let i = rng.pick(ids.data.len());
                    ids.data[i] ^= 1;
                    } else {
                    mutated.cut.position_ids.data[0] ^= 1;
                    }
            }
            3 => {
                if let Some(w) = &mut mutated.cut.moe_router_weights {
                    let i = rng.pick(w.data.len());
                    w.data[i] ^= 1;
                    } else {
                    mutated.cut.kv_anchor[7] ^= 1;
                    }
            }
            4 => {
                mutated.cut.kv_anchor[rng.pick(32)] ^= 1;
            }
            5 => {
                mutated.token ^= 1;
            }
            6 => {
                let idx = rng.pick(64);
                let bits = mutated.sketch.0[idx].to_bits() ^ (1 << (rng.next() % 23));
                mutated.sketch.0[idx] = f32::from_bits(bits);
            }
            7 => {
                // Malformed shape / dtype.
                let shape = &mut mutated.cut.hidden_states.shape;
                let si = rng.pick(shape.len());
                shape[si] = shape[si].wrapping_add(1);
            }
            8 => {
                mutated.cut.hidden_states.dtype =
                    [DType::Int32, DType::Uint8, DType::FP16, DType::Fp8B32][rng.pick(4)];
            }
            9 => {
                let keep = rng.pick(mutated.cut.hidden_states.data.len());
                mutated.cut.hidden_states.data.truncate(keep);
            }
            10 => {
                mutated.cut.draft_mask = Some(byte_tensor(
                    DType::Uint8,
                    vec![1, 1],
                    vec![(rng.next() & 1) as u8],
                ));
            }
            _ => {
                mutated.cut.position_ids.data[0] ^= 0x80;
            }
        }
        let a = mutated.evidence(&p, true);
        let b = honest.evidence(&p, false);
        let ex = catch_unwind(AssertUnwindSafe(|| ExactVerifier::verify(&a, &b)));
        let tol = catch_unwind(AssertUnwindSafe(|| {
            ToleranceVerifier::verify(&a, &b, &table(pin))
        }));
        assert!(ex.is_ok(), "iter {iter} exact panicked: {ex:?}");
        assert!(tol.is_ok(), "iter {iter} tol panicked: {tol:?}");
        assert!(
            !matches!(ex.unwrap(), Ok(VerifyVerdict::Match)),
            "iter {iter} exact accepted tamper"
        );
    }
}

// ---------------------------------------------------------------------------
// Optional tensors / metadata mismatch matrix for tolerance mode.
// ---------------------------------------------------------------------------

#[test]
fn rt_tolerance_metadata_and_optional_tensor_matrix() {
    let pin = CalibEntryV1::new(CPU, CPU, 100., 100., 1., 0., 100.).unwrap();
    let p = plan(4, CPU, CPU, pin.eps_tol_id);
    let calib = table(pin);
    let base = output(4, true, DType::FP32, false);
    let bev = base.evidence(&p, false);

    let mut cases = Vec::new();
    macro_rules! push {
        ($name:expr, $f:expr) => {{
            let mut a = Output {
                cut: clone_cut(&base.cut),
                sketch: base.sketch,
                token: base.token,
            };
            $f(&mut a);
            cases.push(($name, a));
        }};
    }
    push!("token", |a: &mut Output| a.token ^= 1);
    push!("position", |a: &mut Output| a.cut.position_ids.data[0] ^= 1);
    push!("expert_id", |a: &mut Output| {
        a.cut.moe_expert_ids.as_mut().unwrap().data[0] ^= 1;
    });
    push!("kv_anchor", |a: &mut Output| a.cut.kv_anchor[0] ^= 1);
    push!("draft_presence", |a: &mut Output| {
        a.cut.draft_mask = Some(byte_tensor(DType::Uint8, vec![1, 1], vec![0]));
    });
    push!("router_absent", |a: &mut Output| {
        a.cut.moe_router_weights = None;
    });
    push!("logits_absent", |a: &mut Output| {
        a.cut.logits_out = None;
    });
    push!("logits_kind_swap", |a: &mut Output| {
        if let Some(LogitsOut::TopK { values, .. }) = &mut a.cut.logits_out {
            // Dense with same rank/prefix.
            let mut t = clone_tensor(values);
            t.shape = vec![1, 1, 16];
            a.cut.logits_out = Some(LogitsOut::Dense(t));
        }
    });
    for (name, a) in cases {
        let aev = a.evidence(&p, true);
        let r = catch_unwind(AssertUnwindSafe(|| {
            ToleranceVerifier::verify(&aev, &bev, &calib)
        }))
        .unwrap_or_else(|_| panic!("tolerance panicked on {name}"));
        assert!(
            !matches!(r, Ok(VerifyVerdict::Match)),
            "{name} unexpectedly matched: {r:?}"
        );
    }

    // Heterogeneous pair: kv anchor difference is NOT same-class binding (spec), but
    // moe ids / token / shape still must be exact.
    let hpin = CalibEntryV1::new(GPU, CPU, 100., 100., 1., 0., 100.).unwrap();
    let hp = plan(4, GPU, CPU, hpin.eps_tol_id);
    let mut a = Output {
        cut: clone_cut(&base.cut),
        sketch: base.sketch,
        token: base.token,
    };
    a.cut.kv_anchor[0] ^= 1;
    let r = ToleranceVerifier::verify(
        &a.evidence(&hp, true),
        &base.evidence(&hp, false),
        &table(hpin),
    );
    assert_eq!(r, Ok(VerifyVerdict::Match));
    a.cut.moe_expert_ids.as_mut().unwrap().data[0] ^= 1;
    let r = ToleranceVerifier::verify(
        &a.evidence(&hp, true),
        &base.evidence(&hp, false),
        &table(hpin),
    );
    assert_eq!(
        r,
        Ok(VerifyVerdict::Mismatch(MismatchKind::ExpertRoutingMismatch))
    );
}

// ---------------------------------------------------------------------------
// Unselected optimistic steps + engine counters/selection accounting.
// ---------------------------------------------------------------------------

#[test]
fn rt_unselected_primary_still_validated_and_counts_are_separated() {
    let pin = CalibEntryV1::new(GPU, CPU, 1., 1., 1., 0., 1.).unwrap();
    let policy = SpotCheckPolicy::wave(4, 1).unwrap();
    let mut p = plan(4, GPU, CPU, pin.eps_tol_id);
    p.op.stage_id = (0..4)
        .find(|&s| !policy.select_step(&SECRET, 4, s))
        .unwrap();
    let mut out = output(4, false, DType::FP32, false);
    out.sketch = JlSketch::project(&NONCE, 4, p.op.stage_id, &floats(&out.cut.hidden_states)).unwrap();
    let a = out.evidence(&p, true);

    // Missing calibration fails closed even when not selected.
    let mut engine = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::OptimisticSpotCheck(policy),
        CalibTableV1::default(),
    );
    assert!(matches!(
        engine.process_step(&p, &a, None, 1, AuditLabel::Corrupted),
        SessionVerificationOutcome::AbortAttempt {
            reason: VerifyError::CalibrationMissing,
            ..
        }
    ));
    assert_eq!(engine.counters().selections, 0);
    assert_eq!(engine.counters().true_positives, 0);

    // Fresh engine: missing sketch on unselected step fails.
    let no_sketch = StepEvidence { sketch: None, ..a };
    let mut engine2 = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::OptimisticSpotCheck(policy),
        table(pin),
    );
    assert!(matches!(
        engine2.process_step(&p, &no_sketch, None, 1, AuditLabel::Unknown),
        SessionVerificationOutcome::AbortAttempt {
            reason: VerifyError::MissingSketch,
            ..
        }
    ));
    // Same engine2 is frozen for grade? bans peer and gen frozen; new gen for clean not-selected.
    let mut engine3 = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::OptimisticSpotCheck(policy),
        table(pin),
    );
    let outcome = engine3.process_step(&p, &a, None, 1, AuditLabel::Honest);
    assert_eq!(outcome, SessionVerificationOutcome::NotSelected);
    let c = engine3.counters();
    assert_eq!(c.steps, 1);
    assert_eq!(c.selections, 0);
    assert_eq!(c.selected_honest, 0);
    assert_eq!(c.false_alarms, 0);
    assert_eq!(c.true_positives, 0);

    // Selected step with corrupt replay increments TP and abort.
    let policy1 = SpotCheckPolicy::new(1.).unwrap();
    let mut engine4 = VerificationEngine::new(
        NONCE,
        SECRET,
        VerificationMode::OptimisticSpotCheck(policy1),
        table(pin),
    );
    let b = output(4, false, DType::FP32, false);
    let mut primary = a;
    primary.token_id = Some(9999);
    let outcome = engine4.process_step(
        &p,
        &primary,
        Some(&b.evidence(&p, false)),
        1,
        AuditLabel::Corrupted,
    );
    assert!(matches!(outcome, SessionVerificationOutcome::AbortAttempt { .. }));
    let c = engine4.counters();
    assert_eq!((c.selections, c.selected_corrupt, c.true_positives), (1, 1, 1));
    assert_eq!(c.false_alarms, 0);
}

// ---------------------------------------------------------------------------
// S6: closed error formatting has no payload bytes.
// ---------------------------------------------------------------------------

#[test]
fn rt_s6_closed_errors_never_embed_evidence() {
    let errors = [
        VerifyError::Mismatch(MismatchKind::ExactBitDigestMismatch),
        VerifyError::ArithmeticClassMismatch,
        VerifyError::CalibrationMissing,
        VerifyError::InvalidCalibration,
        VerifyError::InvalidTensor,
        VerifyError::NonFinite,
        VerifyError::InvalidPolicy,
        VerifyError::SessionMismatch,
        VerifyError::MissingSketch,
        VerifyError::MissingReplay,
    ];
    for e in errors {
        let s = format!("{e} {e:?}");
        assert!(!s.contains("0x"));
        assert!(!s.contains("peer"));
        assert!(s.len() < 128);
    }
    let out = output(4, false, DType::FP32, false);
    let p = plan(4, CPU, CPU, [0; 8]);
    let a = out.evidence(&p, true);
    let mut b = out.evidence(&p, false);
    b.token_id = Some(777);
    let verdict = ExactVerifier::verify(&a, &b).unwrap();
    let s = format!("{verdict:?}");
    assert_eq!(s, "Mismatch(TokenMismatch)");
    assert!(!s.contains("777"));
}

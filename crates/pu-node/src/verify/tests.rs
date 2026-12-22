use super::*;
use crate::{
    model::row,
    route::Fault,
    tests::{class, meta},
};

fn draw(selected: bool) -> Policy {
    let mut policy = Policy::new(Mode::Spot, 0.1, 1).unwrap();
    let spot = policy.spot.unwrap();
    policy.secret = (0..=u8::MAX)
        .map(|i| [i; 32])
        .find(|key| spot.select_step(key, 0, 0) == selected)
        .unwrap();
    policy.admit([class()]);
    policy
}

fn activation(x: f32) -> Cut {
    let mut cut = row(&x.to_le_bytes().repeat(64), 0, 64);
    cut.kv_anchor = crate::worker::anchor([0; 32], meta());
    cut
}

#[test]
fn only_floating_comparison_is_sampled() {
    let a = activation(1.);
    let b = activation(2.);
    let primary = evidence([1; 32], class(), meta(), &a);
    let checker = evidence([2; 32], class(), meta(), &b);
    for selected in [false, true] {
        let policy = draw(selected);
        let matching = StepEvidence { cut: &a, ..checker };
        assert!(policy.accepts(0, &primary, &matching).unwrap());
        assert_eq!(policy.accepts(0, &primary, &checker).unwrap(), !selected);
    }
}

#[test]
fn unprojectable_primary_never_passes_a_missed_draw() {
    let a = activation(f32::MAX);
    let b = activation(1.);
    let primary = evidence([1; 32], class(), meta(), &a);
    let checker = evidence([2; 32], class(), meta(), &b);
    assert!(matches!(
        sketch(&primary),
        Err(CheckError::InvalidEvidence(_))
    ));
    for selected in [true, false] {
        let result = draw(selected).accepts(0, &primary, &checker);
        assert!(
            matches!(result, Err(CheckError::InvalidEvidence(id)) if id == primary.peer),
            "selected={selected}: {result:?}"
        );
    }
}

#[test]
fn missing_calibration_is_local_distinct_from_invalid_sender_projection() {
    let valid = activation(1.);
    let extreme = activation(f32::MAX);
    let a = evidence([1; 32], class(), meta(), &valid);
    let mut other = class();
    other.kernel_abi_version += 1;
    let b = evidence([2; 32], other, meta(), &extreme);
    let policy = draw(true);
    assert!(matches!(policy.compare(&a, &b), Err(CheckError::Local)));
    let bad_sender = evidence([2; 32], class(), meta(), &extreme);
    assert!(matches!(
        policy.accepts(0, &a, &bad_sender),
        Err(CheckError::InvalidEvidence(id)) if id == bad_sender.peer
    ));
}

#[test]
fn agreeing_unadmitted_classes_are_a_local_fault_before_projection() {
    let mut other = class();
    other.deterministic_flags ^= 1;
    let valid = activation(1.);
    let extreme = activation(f32::MAX);
    let checker = evidence([2; 32], other, meta(), &valid);
    for selected in [false, true] {
        for cut in [&valid, &extreme] {
            let primary = evidence([1; 32], other, meta(), cut);
            let error = draw(selected).accepts(0, &primary, &checker).unwrap_err();
            assert!(matches!(Fault::from(error), Fault::Local(_)));
        }
    }
}

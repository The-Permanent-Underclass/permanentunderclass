#![forbid(unsafe_code)]
use serde_json::Value;
use std::{fs, process::Command};

#[test]
fn excessive_trials_reject_before_creating_pilot_artifacts() {
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("run");
    let output = Command::new(env!("CARGO_BIN_EXE_pu-node"))
        .args(["pilot", "--trials", "513", "--work-dir"])
        .arg(&work)
        .arg("--out-report")
        .arg(work.join("report.json"))
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&output.stderr).contains("INVALID_ARGUMENTS"));
    assert!(!work.exists());
}

#[test]
fn live_tor_public_pilot() {
    if std::env::var_os("PU_NODE_LIVE_TOR").as_deref() != Some("1".as_ref()) {
        eprintln!("Set PU_NODE_LIVE_TOR=1 to run the private C-Tor pilot");
        return;
    }
    let tmp = tempfile::tempdir().unwrap();
    let work = tmp.path().join("run");
    let report = tmp.path().join("report.json");
    let output = Command::new(env!("CARGO_BIN_EXE_pu-node"))
        .args(["pilot", "--live-tor", "--work-dir"])
        .arg(&work)
        .arg("--out-report")
        .arg(&report)
        .args(["--trials", "1"])
        .output()
        .unwrap();
    let log = String::from_utf8(output.stderr).unwrap();
    assert!(output.stdout.is_empty());
    assert!(!log.contains("17,83,152") && !log.contains(".onion") && !log.contains(".key"));
    assert!(output.status.success(), "{log}");
    // Three stages: during the fault row, downstream peers have not
    // advanced. None of the responsive donors should reject a stale Cancel.
    let mut cancelled = 0;
    for event in log.lines().filter(|line| line.starts_with('{')) {
        let event: Value = serde_json::from_str(event).unwrap();
        assert_ne!(event["error_code"], 2, "{log}");
        assert_eq!(event["reservations"], 0);
        if event["cancelled"] == 1 {
            assert_eq!(event["error_code"], 0);
            cancelled += 1;
        }
    }
    // Control; corruption with three replay links; two outage arms each
    // losing only the victim. Publication probes do not reserve a session.
    assert_eq!(cancelled, 6 + (6 + 3 + 6) + 2 * (5 + 6), "{log}");
    let bytes = fs::read(report).unwrap();
    assert_eq!(bytes, fs::read(work.join("report.json")).unwrap());
    let r: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(r["evidence_tag"], "MEASURED");
    assert_eq!(r["complete"], true);
    assert_eq!(r["control_aborts"], 0);
    assert_eq!(r["n"], r["requested_trials"]);
    assert_eq!(r["separate_client_tor"], true);
    assert_eq!(r["greedy_match_rate"], 1.0);
    assert!(r["max_logit_linf"].as_f64().unwrap() <= 1e-4);
    assert!(r["tokens_per_trial"].as_u64().unwrap() >= 8);
    assert_eq!(r["roles"]["active"].as_array().unwrap().len(), 3);
    assert_eq!(r["roles"]["standby"], "backup-1");
    assert_eq!(
        r["roles"]["standbys"],
        serde_json::json!(["backup-0", "backup-1", "backup-2"])
    );
    assert_eq!(r["roles"]["checkers"][1], "shadow-1");
    for suite in ["control", "hard_crash", "silent_outage", "corruption"] {
        let cell = &r[suite];
        assert_eq!(cell["n"], 1);
        assert_eq!(cell["exact_match"], true);
        for metric in [
            "ttft_ms",
            "itl_ms",
            "total_generation_ms",
            "burst_cadence_ms",
        ] {
            let d = &cell[metric];
            assert!(d["p50"].as_f64().unwrap() > 0.);
            assert!(d["p95"].as_f64().unwrap() >= d["p50"].as_f64().unwrap());
        }
        if suite != "control" {
            assert_eq!(cell["matches_control"], true);
            for key in [
                "leaked_workers",
                "lost_tokens",
                "duplicated_tokens",
                "loss_trials",
            ] {
                assert_eq!(cell[key], 0);
            }
            assert!(cell["workers_checked"].as_u64().unwrap() >= 12);
            assert_eq!(cell["upper_risk_95"], 0.95);
            assert!(cell["confidence"]
                .as_str()
                .unwrap()
                .starts_with("0 losses in 1 trials"));
            assert!(cell["detection_delay_ms"]["p50"].as_f64().unwrap() > 0.);
            assert!(cell["recovery_ms"]["p50"].as_f64().unwrap() > 0.);
        }
    }
    assert!(
        r["silent_outage"]["detection_delay_ms"]["p50"]
            .as_f64()
            .unwrap()
            >= 1700.
    );
    let p = &r["perturbation"];
    let draws = p["single_draw"]["n"].as_u64().unwrap();
    assert!(draws >= 8);
    assert_eq!(draws, 3 + r["tokens_per_trial"].as_u64().unwrap());
    assert_eq!(
        p["multi_draw"]["observed_lengths"],
        serde_json::json!([draws])
    );
    assert_eq!(p["multi_draw"]["draws_per_trial"], draws);
    let selected = p["selections"].as_u64().unwrap();
    assert_eq!(
        p["single_draw"]["selection_rate"],
        selected as f64 / draws as f64
    );
    assert_eq!(p["single_draw"]["expected"], 1. / 3.);
    assert_eq!(
        p["multi_draw"]["selection_rate"],
        if selected > 0 { 1. } else { 0. }
    );
    assert!(
        (p["multi_draw"]["expected"].as_f64().unwrap() - (1. - (2.0f64 / 3.).powi(draws as i32)))
            .abs()
            < 1e-12
    );
    if selected > 0 {
        assert_eq!(p["tpr"], 1.);
    } else {
        assert!(p["tpr"].is_null());
    }
    assert_eq!(p["fpr"], 0.);
    for arm in ["single_draw", "multi_draw"] {
        assert_eq!(p[arm]["tpr"], p["tpr"]);
        assert_eq!(p[arm]["fpr"], 0.);
        assert_eq!(p[arm]["selections"], p[arm]["true_positives"]);
        assert_eq!(p[arm]["clean_checks"], p[arm]["n"]);
    }
    assert_eq!(r["stage0_inversion"]["n"], 3);
    assert_eq!(r["stage0_inversion"]["recovery_rate"], 1.);
    let sums = fs::read_to_string(work.join("BLAKE3SUMS")).unwrap();
    let mut names = vec![];
    for line in sums.lines() {
        let (hash, path) = line.split_once("  ").unwrap();
        assert_eq!(
            hash,
            blake3::hash(&fs::read(work.join(path)).unwrap())
                .to_hex()
                .as_str()
        );
        names.push(path);
    }
    assert_eq!(
        names,
        ["report.json", "store/config.json", "store/manifest.json"]
    );
}

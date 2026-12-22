use super::*;

#[derive(Default, Deserialize)]
struct Delivery {
    cursor: usize,
    token: u32,
    linf: f64,
    injected: bool,
    replay: Option<transcript::Replay>,
}

#[derive(Deserialize)]
struct Observation {
    probe: Probe,
    inverted: u64,
    tested: u64,
}

pub(super) struct Sample {
    trial: Trial,
    pub tokens: Vec<u32>,
    pub classes: Vec<String>,
    elapsed: Vec<Duration>,
    pub detection: Option<Duration>,
    pub recovery: Option<Duration>,
    pub workers_checked: usize,
    pub leaked_workers: usize,
    cursors: std::collections::HashSet<usize>,
    linf: f64,
    last: Delivery,
    pub aborted: bool,
    probes: Vec<Probe>,
    tested: u64,
    inverted: u64,
}
impl Sample {
    pub fn new(trial: Trial) -> Self {
        Self {
            trial,
            tokens: vec![],
            classes: vec![],
            elapsed: vec![],
            detection: None,
            recovery: None,
            workers_checked: 0,
            leaked_workers: 0,
            cursors: Default::default(),
            linf: 0.,
            last: Delivery::default(),
            aborted: false,
            probes: vec![],
            tested: 0,
            inverted: 0,
        }
    }
    pub fn check_replay(&self, generation: u32, layers: usize) -> Fallible<()> {
        match (self.trial, self.last.replay) {
            (Trial::Control, None) => Ok(()),
            (Trial::HardCrash | Trial::SilentOutage | Trial::Corruption, Some(r))
                if r.generation == generation
                    && r.rows == PROMPT.len() + FAULT_AT
                    && r.rows.checked_mul(layers) == Some(r.layer_outputs) =>
            {
                Ok(())
            }
            _ => Err("replay".into()),
        }
    }
    pub fn observe(&mut self, event: Value) -> Fallible<()> {
        if self.trial != Trial::Control || self.aborted {
            return Err("unexpected probe".into());
        }
        if event["control_aborted"] == true {
            self.aborted = true;
            return Ok(());
        }
        let Observation {
            probe,
            tested,
            inverted,
        } = serde_json::from_value(event)?;
        if probe.position as usize != self.probes.len()
            || probe.stage as usize >= STAGES.len()
            || probe.detection.is_some() != (probe.stage == TARGET)
            || tested as usize != (self.probes.len() + 1).min(PROMPT.len())
            || inverted > tested
            || inverted < self.inverted
        {
            return Err("probe".into());
        }
        self.probes.push(probe);
        self.tested = tested;
        self.inverted = inverted;
        Ok(())
    }
    pub fn record(&mut self, t: Duration, event: Value) -> Fallible<()> {
        let event: Delivery = serde_json::from_value(event)?;
        if event.cursor != self.tokens.len() + 1 || !self.cursors.insert(event.cursor) {
            return Err("cursor".into());
        }
        self.elapsed.push(t);
        self.tokens.push(event.token);
        self.linf = self.linf.max(event.linf);
        self.last = event;
        Ok(())
    }
}

fn distribution(times: impl Iterator<Item = Duration>) -> Value {
    let mut ms: Vec<_> = times.map(|t| t.as_secs_f64() * 1000.).collect();
    ms.sort_by(f64::total_cmp);
    let n = ms.len();
    json!({"n":n,"p50":ms[n.div_ceil(2)-1],"p95":ms[(95*n).div_ceil(100)-1]})
}
fn risk(n: usize) -> f64 {
    -(0.05f64.ln() / n as f64).exp_m1()
}
fn rate(success: u64, n: u64) -> Option<f64> {
    (n > 0).then(|| success as f64 / n as f64)
}

fn cell(samples: &[Sample], trial: Trial, reference: &Reference) -> Fallible<Value> {
    let rows: Vec<_> = samples
        .iter()
        .filter(|s| s.trial == trial && !s.aborted)
        .collect();
    let controls: Vec<_> = samples
        .iter()
        .filter(|s| s.trial == Trial::Control && !s.aborted)
        .collect();
    if rows.is_empty() && controls.is_empty() && samples.iter().any(|s| s.aborted) {
        return Ok(Value::Null);
    }
    let n = rows.len();
    let lost = rows.iter().filter(|s| s.tokens != reference.tokens).count();
    if rows.is_empty() || n != controls.len() || rows.iter().any(|s| s.tokens.len() != TOKENS) {
        return Err("samples".into());
    }
    let itl = distribution(
        rows.iter()
            .flat_map(|s| s.elapsed.windows(2).map(|t| t[1] - t[0])),
    );
    let mut cell = json!({
        "n": n,
        "ttft_ms": distribution(rows.iter().map(|s| s.elapsed[0])),
        "itl_ms": itl, "burst_cadence_ms": itl, "tokens_per_burst": 1,
        "total_generation_ms": distribution(rows.iter().map(|s| s.elapsed[TOKENS-1])),
        "max_logit_linf": rows.iter().map(|s| s.linf).fold(0.,f64::max),
        "exact_match": lost == 0,
    });
    if trial != Trial::Control {
        if rows.iter().any(|s| {
            s.detection.is_none()
                || s.recovery.is_none()
                || (trial == Trial::Corruption && !s.last.injected)
        }) {
            return Err("fault".into());
        }
        let replays: Vec<_> = rows.iter().filter_map(|s| s.last.replay).collect();
        if replays.len() != n {
            return Err("replay".into());
        }
        cell["replay"] = json!({
            "n": replays.len(),
            "committed_rows": replays.iter().map(|r| r.rows).sum::<usize>(),
            "exact_layer_outputs": replays.iter().map(|r| r.layer_outputs).sum::<usize>(),
            "comparison": "BLAKE3 of ordered verified layer tensors",
            "anchor_scope": "position_only"
        });
        cell["matches_control"] = json!(rows
            .iter()
            .zip(controls)
            .all(|(s, control)| s.tokens == control.tokens));
        cell["detection_delay_ms"] = distribution(rows.iter().filter_map(|s| s.detection));
        cell["recovery_ms"] = distribution(rows.iter().filter_map(|s| s.recovery));
        cell["lost_tokens"] = json!(rows
            .iter()
            .map(|s| s
                .tokens
                .iter()
                .zip(&reference.tokens)
                .filter(|(x, y)| x != y)
                .count())
            .sum::<usize>());
        // record() checks consecutive delivery cursors; fleet verifies the
        // complete output against a fresh independent journal recovery.
        cell["duplicated_tokens"] = json!(rows
            .iter()
            .map(|s| s.tokens.len() - s.cursors.len())
            .sum::<usize>());
        cell["workers_checked"] = json!(rows.iter().map(|s| s.workers_checked).sum::<usize>());
        cell["leaked_workers"] = json!(rows.iter().map(|s| s.leaked_workers).sum::<usize>());
        cell["loss_trials"] = json!(lost);
        if lost == 0 {
            cell["upper_risk_95"] = json!(risk(n));
            cell["confidence"] = json!(format!(
                "0 losses in {n} trials (95% upper risk bound <= {:.6}%)",
                (risk(n) * 1e8).ceil() / 1e6
            ));
        }
    }
    Ok(cell)
}

fn digest(file: &Path) -> Fallible<String> {
    let mut h = blake3::Hasher::new();
    h.update_reader(fs::File::open(file)?)?;
    Ok(h.finalize().to_hex().to_string())
}

pub(super) fn write(
    args: &Pilot,
    root: &Path,
    reference: &Reference,
    samples: &[Sample],
) -> Fallible<()> {
    let controls: Vec<_> = samples
        .iter()
        .filter(|s| s.trial == Trial::Control)
        .collect();
    let aborted = controls.iter().filter(|s| s.aborted).count();
    let rounds = PROMPT.len() + TOKENS;
    if controls.is_empty()
        || (aborted == 0 && controls.len() != args.trials as usize)
        || controls
            .iter()
            .any(|s| s.probes.len() > rounds || (!s.aborted && s.probes.len() != rounds))
    {
        return Err("observations".into());
    }
    let inverted = controls.iter().map(|s| s.inverted).sum::<u64>();
    let tested = controls.iter().map(|s| s.tested).sum::<u64>();
    // A partial control contributes every observed pair, including the last
    // one before cancellation. Never impute checks for its unexecuted tail.
    let lengths: Vec<_> = controls
        .iter()
        .map(|s| s.probes.len())
        .filter(|&n| n > 0)
        .collect();
    let draws = lengths.iter().sum::<usize>() as u64;
    let trials = lengths.len() as u64;
    let count = |predicate: fn(&Probe) -> bool| {
        let single = controls
            .iter()
            .flat_map(|s| &s.probes)
            .filter(|p| predicate(p))
            .count();
        let multi = controls
            .iter()
            .filter(|s| s.probes.iter().any(predicate))
            .count();
        (single as u64, multi as u64)
    };
    let (selected, any) = count(|p| p.detection.is_some());
    let (hits, any_hit) = count(|p| p.detection == Some(true));
    let (alarms, any_alarm) = count(|p| p.clean_alarm);
    let clean = draws;
    let p = 1. / STAGES.len() as f64;
    let expected = (trials > 0).then(|| {
        lengths
            .iter()
            .map(|&n| 1. - (1. - p).powf(n as f64))
            .sum::<f64>()
            / trials as f64
    });
    let uniform = lengths.first().filter(|n| lengths.iter().all(|k| k == *n));
    let matches = samples
        .iter()
        .flat_map(|s| s.tokens.iter().zip(&reference.tokens))
        .filter(|(x, y)| x == y)
        .count();
    let classes = &controls[0].classes;
    if samples.iter().any(|s| &s.classes != classes) {
        return Err("ARITH_CLASS_MISMATCH".into());
    }
    let manifest = root.join("store/manifest.json");
    let config = root.join("store/config.json");
    let report = json!({
        "evidence_tag":"MEASURED", "transport":"private C-Tor v3",
        "execution":{
            "backend":"cpu-fp32", "stage_arith_class_ids":classes,
            "worker_sources_blake3":crate::worker::source_id().to_hex().as_str()
        },
        "separate_client_tor":args.live_tor, "n":controls.len()-aborted,
        "requested_trials":args.trials,"control_aborts":aborted,"complete":aborted == 0,
        "roles":{
            "active":["primary-0","primary-1","primary-2"], "stage_ranges":STAGES,
            "standby":"backup-1", "standbys":["backup-0","backup-1","backup-2"],
            "checkers":["shadow-0","shadow-1","shadow-2"]
        },
        "manifest_blake3":digest(&manifest)?,"model_seed":1729,"tokens_per_trial":TOKENS,
        "greedy_match_rate":rate(matches as u64, samples.iter().map(|s| s.tokens.len() as u64).sum()),
        "max_logit_linf":samples.iter().filter(|s| !s.tokens.is_empty()).map(|s|s.linf).reduce(f64::max),
        "control":cell(samples,Trial::Control,reference)?,
        "hard_crash":cell(samples,Trial::HardCrash,reference)?,"silent_outage":cell(samples,Trial::SilentOutage,reference)?,
        "corruption":cell(samples,Trial::Corruption,reference)?,
        "perturbation":{
            "target_stage":TARGET, "selections":selected, "true_positives":hits, "tpr":rate(hits,selected),
            "clean_checks":clean, "false_alarms":alarms, "fpr":rate(alarms,clean),
            "single_draw":{
                "n":draws,"selection_rate":rate(selected,draws),"expected":p,
                "selections":selected,"true_positives":hits,"tpr":rate(hits,selected),
                "clean_checks":clean,"false_alarms":alarms,"fpr":rate(alarms,clean)
            },
            "multi_draw":{
                "n":trials, "draws_per_trial":uniform, "observed_lengths": lengths,
                "selection_rate":rate(any,trials),"expected":expected,
                "selections":any,"true_positives":any_hit,"tpr":rate(any_hit,any),
                "clean_checks":trials,"false_alarms":any_alarm,"fpr":rate(any_alarm,trials)
            }
        },
        "stage0_inversion":{"n":tested,"recovered":inverted,"recovery_rate":rate(inverted,tested)}
    });
    let path = root.join("report.json");
    let mut bytes = serde_json::to_vec_pretty(&report)?;
    bytes.push(b'\n');
    fs::File::create_new(&path)?.write_all(&bytes)?;
    if std::path::absolute(&args.out_report)? != path {
        fs::File::create_new(&args.out_report)?.write_all(&bytes)?;
    }
    let mut sums = fs::File::create_new(root.join("BLAKE3SUMS"))?;
    for file in [path, config, manifest] {
        writeln!(
            sums,
            "{}  {}",
            digest(&file)?,
            file.strip_prefix(root)?.display()
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denominators_are_trials_not_tokens() {
        assert_eq!(rate(0, 0), None);
        assert_eq!(rate(0, 2), Some(0.));
        for n in [1, 2, 10, 10000] {
            assert!((risk(n) - (1.0 - 0.05f64.powf(1.0 / n as f64))).abs() < 1e-14);
        }
    }
    #[test]
    fn clean_disagreement_before_first_commit_survives_control_abort() {
        use crate::{model, verify, Mode};
        use pu_verify::{ArithmeticClass, VendorId, WeightQuant};

        let policy = verify::Policy::new(Mode::Exact, 1., STAGES.len() as u16).unwrap();
        let class = ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: pu_proto::DType::FP32,
            weight_quant: WeightQuant::None,
            kernel_abi_version: 1,
            deterministic_flags: 1,
        };
        let mut sample = Sample::new(Trial::Control);
        // Fixed shadow draws on three prefill rows. Both clean producers sum
        // the same FP32 inputs; on row three their reduction order differs.
        for (pos, stage) in [TARGET, TARGET, 0].into_iter().enumerate() {
            let pos = pos as u32;
            let meta = pu_proto::SessionMeta {
                session_nonce: [1; 16],
                attempt_id: 1,
                generation: 0,
                stage_id: stage,
                seq_pos: pos,
                deadline_ms: u64::MAX,
            };
            let half = f32::EPSILON / 2.;
            let x = (1. + half) + half;
            let y = if pos == 2 { 1. + (half + half) } else { x };
            let left = model::row(&x.to_le_bytes(), pos, 1);
            let right = model::row(&y.to_le_bytes(), pos, 1);
            let fault = model::row(&(-x).to_le_bytes(), pos, 1);
            let a = verify::evidence([1; 32], class, meta, &left);
            let b = verify::evidence([2; 32], class, meta, &right);
            let probe = policy
                .compare_draw(stage, &a, &b, (stage == TARGET).then_some(&fault))
                .unwrap();
            let event = json!({"probe":probe, "tested":pos+1, "inverted":pos+1});
            sample.observe(event.clone()).unwrap();
            assert!(sample.observe(event).is_err(), "duplicate observation");
            assert_eq!(policy.accepts(stage, &a, &b).unwrap(), pos != 2);
        }
        sample.observe(json!({"control_aborted":true})).unwrap();
        assert!(sample.tokens.is_empty());
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path();
        fs::create_dir(root.join("store")).unwrap();
        for name in ["manifest.json", "config.json"] {
            fs::write(root.join("store").join(name), b"{}").unwrap();
        }
        let args = Pilot {
            work_dir: root.into(),
            out_report: root.join("report.json"),
            live_tor: false,
            trials: 1,
        };
        let reference = Reference {
            tokens: vec![1; TOKENS],
            logits: vec![],
        };
        write(&args, root, &reference, &[sample]).unwrap();
        let report: Value = serde_json::from_slice(&fs::read(args.out_report).unwrap()).unwrap();
        assert_eq!(report["complete"], false);
        assert_eq!(report["control_aborts"], 1);
        assert!(report["greedy_match_rate"].is_null());
        assert!(report["hard_crash"].is_null());
        let p = &report["perturbation"];
        for (arm, checks, selected) in [("single_draw", 3, 2), ("multi_draw", 1, 1)] {
            let cell = &p[arm];
            assert_eq!(cell["clean_checks"], checks);
            assert_eq!(cell["false_alarms"], 1);
            assert_eq!(cell["fpr"], 1. / f64::from(checks));
            assert_eq!(
                cell["selection_rate"],
                f64::from(selected) / f64::from(checks)
            );
            assert_eq!(cell["true_positives"], selected);
            assert_eq!(cell["tpr"], 1.);
        }
    }
    #[test]
    fn missing_or_duplicate_commit_cannot_be_counted_as_recovery() {
        let mut sample = Sample::new(Trial::HardCrash);
        let event = |cursor| json!({"cursor":cursor,"token":1,"linf":0.,"injected":false});
        sample.record(Duration::ZERO, event(1)).unwrap();
        assert!(sample.record(Duration::ZERO, event(1)).is_err());
        assert!(sample.record(Duration::ZERO, event(3)).is_err());
        let r = Reference {
            tokens: vec![1; TOKENS],
            logits: vec![],
        };
        assert!(cell(&[sample], Trial::HardCrash, &r).is_err());
    }
}

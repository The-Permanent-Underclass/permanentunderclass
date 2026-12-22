use super::*;

#[derive(Default, Deserialize)]
struct Delivery {
    cursor: usize,
    token: u32,
    linf: f64,
    inverted: u64,
    tested: u64,
    injected: bool,
    counts: Counts,
}

pub(super) struct Sample {
    trial: Trial,
    pub tokens: Vec<u32>,
    elapsed: Vec<Duration>,
    pub detection: Option<Duration>,
    pub recovery: Option<Duration>,
    pub workers_checked: usize,
    pub leaked_workers: usize,
    cursors: std::collections::HashSet<usize>,
    linf: f64,
    last: Delivery,
}
impl Sample {
    pub fn new(trial: Trial) -> Self {
        Self {
            trial,
            tokens: vec![],
            elapsed: vec![],
            detection: None,
            recovery: None,
            workers_checked: 0,
            leaked_workers: 0,
            cursors: Default::default(),
            linf: 0.,
            last: Delivery::default(),
        }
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
    let rows: Vec<_> = samples.iter().filter(|s| s.trial == trial).collect();
    let controls: Vec<_> = samples
        .iter()
        .filter(|s| s.trial == Trial::Control)
        .collect();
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
    if controls.is_empty()
        || controls.len() != args.trials as usize
        || controls.iter().any(|s| {
            let c = &s.last.counts;
            c.draws != (PROMPT.len() + TOKENS) as u64
                || c.clean != c.draws
                || c.detected > c.selections
                || c.selections > c.draws
                || c.false_alarms > c.clean
                || s.last.tested != PROMPT.len() as u64
                || s.last.inverted > s.last.tested
        })
    {
        return Err("observations".into());
    }
    let count = |get: fn(&Counts) -> u64| controls.iter().map(|s| get(&s.last.counts)).sum::<u64>();
    let draws = count(|c| c.draws);
    let selected = count(|c| c.selections);
    let clean = count(|c| c.clean);
    let hits = count(|c| c.detected);
    let alarms = count(|c| c.false_alarms);
    // Repeated draws have a different statistical unit: a whole generation
    // with at least one event, not the sum of its individual observations.
    let trials_with = |get: fn(&Counts) -> u64| {
        controls.iter().filter(|s| get(&s.last.counts) != 0).count() as u64
    };
    let any = trials_with(|c| c.selections);
    let any_hit = trials_with(|c| c.detected);
    let any_alarm = trials_with(|c| c.false_alarms);
    let trials = controls.len() as u64;
    let inverted = controls.iter().map(|s| s.last.inverted).sum::<u64>();
    let tested = controls.iter().map(|s| s.last.tested).sum::<u64>();
    let p = 1. / STAGES.len() as f64;
    let rounds = draws / controls.len() as u64;
    let matches = samples
        .iter()
        .flat_map(|s| s.tokens.iter().zip(&reference.tokens))
        .filter(|(x, y)| x == y)
        .count();
    let manifest = root.join("store/manifest.json");
    let config = root.join("store/config.json");
    let report = json!({
        "evidence_tag":"MEASURED", "transport":"private C-Tor v3",
        "separate_client_tor":args.live_tor, "n":args.trials,
        "roles":{
            "active":["primary-0","primary-1","primary-2"], "stage_ranges":STAGES,
            "standby":"backup-1", "checkers":["shadow-0","shadow-1","shadow-2"]
        },
        "manifest_blake3":digest(&manifest)?,"model_seed":1729,"tokens_per_trial":TOKENS,
        "greedy_match_rate":matches as f64/(samples.len()*TOKENS) as f64,
        "max_logit_linf":samples.iter().map(|s|s.linf).fold(0.,f64::max),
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
                "n":trials, "draws_per_trial":rounds,
                "selection_rate":rate(any,trials),"expected":1.-(1.-p).powf(rounds as f64),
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
    fn missing_or_duplicate_commit_cannot_be_counted_as_recovery() {
        let mut sample = Sample::new(Trial::HardCrash);
        let event = |cursor| json!({"cursor":cursor,"token":1,"linf":0.,"injected":false,"tested":0,"inverted":0,"counts":Counts::default()});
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

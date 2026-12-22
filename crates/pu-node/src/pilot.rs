use crate::{
    journal::Snapshot,
    model::{Boundary, Model},
    verify::Probe,
    Fallible, Pilot,
};
use clap::ValueEnum;
use pu_proto::{Frame, SessionQuota, MAX_VERIFY_FRAME_BYTES};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    io::{self, BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

#[cfg(test)]
mod compatibility;
mod fleet;
mod procfs;
mod report;
mod transcript;

const PROMPT: [u32; 3] = [17, 83, 152];
const TOKENS: usize = 8;
pub(crate) const TARGET: u16 = 1;
const FAULT_AT: usize = 3;
const STAGES: [&str; 3] = ["0-1", "1-3", "3-4"];

#[derive(Clone, Copy, PartialEq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Trial {
    Control,
    HardCrash,
    SilentOutage,
    Corruption,
}

// Stage 0 and its checker stay in the fleet for every arm. Each needs
// one reservation per attempt plus the upstream corruption dispute replay.
const ARMS: [(Trial, usize); 4] = [
    (Trial::Control, 1),
    (Trial::Corruption, 3),
    (Trial::SilentOutage, 2),
    (Trial::HardCrash, 2),
];

pub(crate) fn trial_limit(nonce_budget: usize) -> usize {
    nonce_budget / ARMS.iter().map(|(_, sessions)| sessions).sum::<usize>()
}

#[derive(Deserialize)]
struct Reference {
    tokens: Vec<u32>,
    logits: Vec<Vec<f32>>,
}

// Pilot-only synchronization is over the caller's private pipes. No diagnostic
// channel carries logits, prompts, activations, addresses or credentials.
pub struct Measurement {
    pub trial: Option<Trial>,
    reference: Vec<Vec<f32>>,
    recovered: u32,
    tested: u32,
    injected: bool,
    pub(crate) transcript: Option<Box<transcript::Transcript>>,
}
impl Measurement {
    pub fn new(trial: Option<Trial>, prompt: &[u32], model: &Model) -> Fallible<Self> {
        let mut reference = vec![];
        if trial.is_some() {
            if prompt != PROMPT || model.manifest.model_id != "pu-public-pilot-v1" {
                return Err("fixture".into());
            }
            let mut line = String::new();
            io::stdin().lock().take(1 << 20).read_line(&mut line)?;
            reference = serde_json::from_str(&line)?;
        }
        Ok(Self {
            trial,
            reference,
            recovered: 0,
            tested: 0,
            injected: false,
            transcript: trial
                .filter(|t| *t != Trial::Control)
                .map(|_| Box::default()),
        })
    }
    pub fn inject(&mut self, stage: u16, pos: u32) -> bool {
        if self.trial == Some(Trial::Corruption)
            && !self.injected
            && stage == TARGET
            && pos as usize == PROMPT.len() + FAULT_AT
        {
            self.injected = true;
            true
        } else {
            false
        }
    }
    pub fn invert(&mut self, request: &Frame, local: &mut Boundary, token: u32) -> Fallible<()> {
        if self.trial != Some(Trial::Control) || self.tested as usize >= PROMPT.len() {
            return Ok(());
        }
        let quota = SessionQuota::new(MAX_VERIFY_FRAME_BYTES);
        let wire = request.encode()?;
        let decoded = Frame::read_from(&mut wire.as_slice(), &quota)?;
        let Frame::ForwardReq { cut, .. } = &*decoded else {
            return Err("probe".into());
        };
        self.recovered += u32::from(local.nearest(&cut.hidden_states.data)? == token);
        self.tested += 1;
        Ok(())
    }
    pub fn observe(&self, probe: Probe) -> Fallible<()> {
        let event = json!({"probe":probe,"inverted":self.recovered,"tested":self.tested});
        writeln!(io::stdout().lock(), "{event}")?;
        Ok(())
    }
    pub fn failed_attempt(&self, local: bool) -> Fallible<()> {
        if self.trial == Some(Trial::Control) {
            // A replay is not a new independent observation.
            writeln!(io::stdout().lock(), "{{\"control_aborted\":true}}")?;
            return Err("control aborted".into());
        }
        if self.trial.is_some() && !local {
            writeln!(io::stdout().lock(), "{{\"detected\":true}}")?;
        }
        Ok(())
    }
    pub fn reveal(&mut self, token: u32, logits: &[f32], snapshot: &Snapshot) -> Fallible<()> {
        if self.trial.is_none() {
            writeln!(io::stdout().lock(), "{token}")?;
        } else {
            let cursor = snapshot.generated_tokens().len();
            let expected = self.reference.get(cursor - 1).ok_or("reference")?;
            if expected.len() != logits.len() {
                return Err("logits".into());
            }
            let linf = expected
                .iter()
                .zip(logits)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            let replay = self.transcript.as_mut().and_then(|log| {
                log.commit();
                log.replay
            });
            let event = json!({"token":token,"cursor":cursor,"linf":linf,"injected":self.injected,"replay":replay});
            writeln!(io::stdout().lock(), "{event}")?;
            if cursor == FAULT_AT && self.trial != Some(Trial::Control) {
                io::stdin().read_exact(&mut [0])?;
            }
        }
        Ok(())
    }
}

struct Process(Child);
impl Drop for Process {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Network {
    donor_socks: u16,
    control: u16,
    cookie: PathBuf,
    client_socks: u16,
    _tor: Process,
}
impl Network {
    fn launch(dir: &Path, live: bool) -> Fallible<Self> {
        let program = include_str!("../python/network.py");
        let mut tor = Process(
            Command::new("python3")
                .args(["-IB", "-c", program])
                .arg(dir)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?,
        );
        let mut line = String::new();
        BufReader::new(tor.0.stdout.take().ok_or("network")?).read_line(&mut line)?;
        let [socks, ctrl, cookie, client]: [String; 4] = serde_json::from_str(&line)?;
        Ok(Self {
            donor_socks: socks.parse()?,
            control: ctrl.parse()?,
            cookie: cookie.into(),
            client_socks: if live {
                client.parse()?
            } else {
                socks.parse()?
            },
            _tor: tor,
        })
    }
}
impl Drop for Network {
    fn drop(&mut self) {
        self._tor.0.stdin.take();
        let _ = self._tor.0.wait();
    }
}

fn build(dir: &Path) -> Fallible<Reference> {
    let hf = dir.join("hf");
    // Never let save_pretrained follow pre-existing links in a reused tree.
    fs::create_dir(&hf)?;
    let output = Command::new("python3")
        .args(["-IB", "-c", include_str!("../python/reference.py")])
        .arg(&hf)
        .arg(serde_json::to_string(&PROMPT)?)
        .arg(TOKENS.to_string())
        .output()?;
    if !output.status.success() {
        return Err("reference".into());
    }
    let reference: Reference = serde_json::from_slice(&output.stdout)?;
    if reference.tokens.len() != TOKENS || reference.logits.len() != TOKENS {
        return Err("reference".into());
    }
    let ranges = STAGES
        .iter()
        .map(|s| s.parse())
        .collect::<pu_shards::Result<Vec<_>>>()?;
    let store = dir.join("store");
    let mut options = pu_shards::SplitOptions::new(&hf, &store, ranges);
    options.model_id = Some("pu-public-pilot-v1".into());
    pu_shards::split_model(&options)?;
    pu_shards::verify_manifest_dir(&store)?;
    fs::copy(hf.join("config.json"), store.join("config.json"))?;
    Ok(reference)
}

pub fn run(args: Pilot) -> Fallible<()> {
    use rustix::process::{set_child_subreaper, Pid};
    set_child_subreaper(Pid::from_raw(1))?;
    fs::create_dir_all(&args.work_dir)?;
    let root = args.work_dir.canonicalize()?;
    let private = tempfile::Builder::new()
        .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
        .tempdir_in(&root)?;
    let reference = build(&root)?;
    let network = Network::launch(&private.path().join("tor"), args.live_tor)?;
    let mut fleet = fleet::Fleet::new(&root, private.path(), network)?;
    let mut results = Vec::new();
    for _ in 0..args.trials {
        for (trial, _) in ARMS {
            let sample = fleet.measure(trial, &reference)?;
            let aborted = sample.aborted;
            results.push(sample);
            if aborted {
                drop(fleet);
                report::write(&args, &root, &reference, &results)?;
                return Err("control aborted".into());
            }
        }
    }
    drop(fleet);
    report::write(&args, &root, &reference, &results)
}

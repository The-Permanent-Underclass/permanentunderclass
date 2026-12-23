use super::*;
use pu_net::{
    CTorBackend, FrameLimits, GuardPolicy, IsolationCred, LoopbackProxyAddr, NetError,
    NodeIdentity, OnionV3Addr, StreamRole, TorConfig, TorDialer,
};
use rustix::process::{kill_process, waitpid, Pid, Signal, WaitOptions};
use std::sync::Arc;
use std::thread::sleep;

struct Host {
    process: Process,
    descriptor: Value,
    peer: pu_net::PeerId,
}
impl Host {
    fn signal(&self, sig: Signal) -> Fallible<()> {
        kill_process(
            Pid::from_raw(self.process.0.id().try_into()?).ok_or("pid")?,
            sig,
        )?;
        Ok(())
    }
    fn worker(&self) -> Fallible<Pid> {
        procfs::worker(&self.process.0).map_err(|_| "worker".into())
    }
}
impl Drop for Host {
    fn drop(&mut self) {
        if self.process.0.try_wait().ok().flatten().is_some() {
            return;
        }
        let _ = self.signal(Signal::CONT);
        let _ = self.signal(Signal::TERM);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(4) {
            if self.process.0.try_wait().ok().flatten().is_some() {
                return;
            }
            sleep(Duration::from_millis(20));
        }
    }
}

pub struct Fleet<'a> {
    root: &'a Path,
    dir: &'a Path,
    client: NodeIdentity,
    hosts: Vec<Host>,
    network: Network,
    serial: usize,
}
fn addr(port: u16) -> String {
    format!("127.0.0.1:{port}")
}

impl<'a> Fleet<'a> {
    pub fn new(root: &'a Path, dir: &'a Path, network: Network) -> Fallible<Self> {
        let client = NodeIdentity::generate()?;
        client.save(&dir.join("client.key"))?;
        let mut fleet = Self {
            root,
            dir,
            client,
            hosts: vec![],
            network,
            serial: 0,
        };
        let mut pending = vec![];
        // Three disjoint groups in stage order: primary, checker, replacement.
        for span in STAGES.into_iter().chain(STAGES).chain(STAGES) {
            pending.push(fleet.spawn(span)?);
        }
        for (process, path) in pending {
            fleet.hosts.push(Self::ready(process, &path)?);
        }
        sleep(Duration::from_secs(10));
        for i in 0..fleet.hosts.len() {
            fleet.publish(i)?;
        }
        Ok(fleet)
    }
    // A negative HSDir result can outlive the private network. Republish a
    // fresh service before measurement rather than relaxing the TLS pin.
    fn publish(&mut self, i: usize) -> Fallible<()> {
        for attempt in 0..3 {
            if self.probe(&self.hosts[i])? {
                return Ok(());
            }
            if attempt == 2 {
                break;
            }
            let span = i % STAGES.len();
            let (process, path) = self.spawn(STAGES[span])?;
            self.hosts[i] = Self::ready(process, &path)?;
            sleep(Duration::from_secs(10));
        }
        Err("publication".into())
    }
    // ADD_ONION precedes publication. Retry only a SOCKS refusal on this
    // non-inference probe; no TLS, authentication or RPC error is retried.
    fn probe(&self, host: &Host) -> Fallible<bool> {
        let config = TorConfig::new(
            LoopbackProxyAddr::new(self.network.client_socks)?,
            LoopbackProxyAddr::new(self.network.control)?,
            GuardPolicy::PolicyA,
        )?;
        let backend = CTorBackend::from_cookie_file(config, &self.network.cookie)?;
        let dialer = TorDialer::new(Arc::new(backend), self.client.clone());
        let address: OnionV3Addr = host.descriptor["onion"]
            .as_str()
            .ok_or("address")?
            .parse()?;
        let expected = hex::decode(host.descriptor["ed25519_pubkey"].as_str().ok_or("pin")?)?
            .try_into()
            .map_err(|_| "pin")?;
        let until = Instant::now() + Duration::from_secs(12);
        loop {
            let nonce = crate::random()?;
            let scope = IsolationCred::new(nonce, StreamRole::Control, 0)?;
            match dialer.dial_peer(
                &address,
                &expected,
                &scope,
                FrameLimits::new(64, Arc::new(SessionQuota::new(64)))?,
            ) {
                Ok(mut stream) => {
                    let hello = Frame::Hello { nonce };
                    stream.write_frame(&hello)?;
                    if *stream.read_frame()? != hello {
                        return Err("hello".into());
                    }
                    return Ok(true);
                }
                Err(NetError::SocksProtocol) if Instant::now() < until => {
                    sleep(Duration::from_secs(3))
                }
                Err(NetError::SocksProtocol) => return Ok(false),
                Err(e) => return Err(e.into()),
            }
        }
    }
    fn spawn(&mut self, span: &str) -> Fallible<(Process, PathBuf)> {
        self.serial += 1;
        let dir = self.dir.join(format!("host-{}", self.serial));
        fs::create_dir(&dir)?;
        let key = dir.join("donor.key");
        NodeIdentity::generate()?.save(&key)?;
        let path = dir.join("public.json");
        let process = Command::new(std::env::current_exe()?)
            .arg("donor")
            .arg("--manifest")
            .arg(self.root.join("store/manifest.json"))
            .args([
                "--stage-range",
                span,
                "--client-pubkey",
                &hex::encode(self.client.public_key()),
            ])
            .arg("--identity-key")
            .arg(key)
            .args([
                "--tor-socks",
                &addr(self.network.donor_socks),
                "--tor-control",
                &addr(self.network.control),
            ])
            .arg("--tor-cookie")
            .arg(&self.network.cookie)
            .arg("--scratch-root")
            .arg(&dir)
            .arg("--peer-descriptor-out")
            .arg(&path)
            .args(["--max-wall-ms", "600000"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .spawn()?;
        Ok((Process(process), path))
    }
    fn ready(mut process: Process, file: &Path) -> Fallible<Host> {
        let start = Instant::now();
        while !file.exists() {
            if process.0.try_wait()?.is_some() || start.elapsed() > Duration::from_secs(45) {
                return Err("launch".into());
            }
            sleep(Duration::from_millis(30));
        }
        let host = Host {
            process,
            descriptor: serde_json::from_slice(&fs::read(file)?)?,
            peer: NodeIdentity::load(&file.with_file_name("donor.key"))?.peer_id(),
        };
        host.worker()?;
        Ok(host)
    }
    fn plan(&self, path: &Path) -> Fallible<()> {
        let mut stages = vec![];
        for i in 0..STAGES.len() {
            stages.push(json!({
                "primary": self.hosts[i].descriptor,
                "checker": self.hosts[i + STAGES.len()].descriptor,
                "standbys": [self.hosts[i + 2 * STAGES.len()].descriptor]
            }));
        }
        fs::write(path, serde_json::to_vec(&json!({"stages":stages}))?)?;
        Ok(())
    }
    pub fn measure(&mut self, trial: Trial, reference: &Reference) -> Fallible<report::Sample> {
        let target = TARGET as usize;
        if self.hosts[target].process.0.try_wait()?.is_some() {
            let (p, f) = self.spawn(STAGES[target])?;
            self.hosts[target] = Self::ready(p, &f)?;
            sleep(Duration::from_secs(10));
            self.publish(target)?;
        }
        let plan = self.dir.join("plan.json");
        self.plan(&plan)?;
        let journal = self.dir.join("trial.puj");
        let prompt = PROMPT.map(|p| p.to_string()).join(",");
        let mode = if trial == Trial::Corruption {
            "spot"
        } else {
            "exact"
        };
        let start = Instant::now();
        let child = Command::new(std::env::current_exe()?)
            .arg("client")
            .arg("--manifest")
            .arg(self.root.join("store/manifest.json"))
            .arg("--identity-key")
            .arg(self.dir.join("client.key"))
            .arg("--route-plan")
            .arg(plan)
            .arg("--journal")
            .arg(&journal)
            .args([
                "--tor-socks",
                &addr(self.network.client_socks),
                "--prompt-ids",
                &prompt,
                "--max-new-tokens",
                &TOKENS.to_string(),
                "--rpc-timeout-ms",
                "5000",
                "--acknowledge-tier0-warning",
                "--verify-mode",
                mode,
                "--spot-prob",
                "1",
                "--pilot-trial",
                trial.to_possible_value().ok_or("trial")?.get_name(),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut proc = Process(child);
        let input = proc.0.stdin.as_mut().ok_or("stdin")?;
        serde_json::to_writer(&mut *input, &reference.logits)?;
        writeln!(input)?;
        let events = BufReader::new(proc.0.stdout.take().ok_or("stdout")?);
        let mut sample = report::Sample::new(trial);
        let mut fault = None;
        let mut detected = None;
        let mut pids = vec![];
        for line in events.lines() {
            let event: Value = serde_json::from_str(&line?)?;
            let time = Instant::now();
            if sample.aborted {
                return Err("event after abort".into());
            }
            if event.get("probe").is_some() || event["control_aborted"] == true {
                sample.observe(event)?;
                continue;
            }
            if event["detected"] == true {
                if detected.is_some() || fault.is_none() {
                    return Err("unexpected failover".into());
                }
                detected = Some(time);
                continue;
            }
            sample.record(time - start, event)?;
            if sample.tokens.len() == FAULT_AT && trial != Trial::Control {
                for host in &self.hosts[..2 * STAGES.len()] {
                    pids.push(host.worker()?);
                }
                fault = Some(Instant::now());
                match trial {
                    Trial::HardCrash => self.hosts[target].signal(Signal::KILL)?,
                    Trial::SilentOutage => self.hosts[target].signal(Signal::STOP)?,
                    _ => (),
                }
                input.write_all(&[1])?;
            } else if sample.tokens.len() == FAULT_AT + 1 && trial != Trial::Control {
                let d = detected.ok_or("missed fault")?;
                sample.detection = Some(d - fault.ok_or("fault")?);
                sample.recovery = Some(time - d);
                // Prove that the named standby really joined the replacement
                // route; track the recovered workers through teardown too.
                for (i, host) in self.hosts.iter().enumerate() {
                    if (i < 2 * STAGES.len() && i != target) || i == 2 * STAGES.len() + target {
                        pids.push(host.worker()?);
                    }
                }
            }
        }
        let status = proc.0.wait()?;
        if status.code() != Some(i32::from(sample.aborted)) {
            return Err("client".into());
        }
        if trial == Trial::SilentOutage {
            self.hosts[target].signal(Signal::CONT)?;
            self.hosts[target].signal(Signal::TERM)?;
        }
        if matches!(trial, Trial::HardCrash | Trial::SilentOutage) {
            use std::os::unix::process::ExitStatusExt;
            let status = self.hosts[target].process.0.wait()?;
            if (trial == Trial::HardCrash && status.signal() != Some(Signal::KILL.as_raw()))
                || (trial == Trial::SilentOutage && !status.success())
            {
                return Err("missed fault".into());
            }
        }
        // A zombie is not success: the subreaper must wait for the orphan of
        // the killed watcher. Include all live children, not just the victim.
        for host in &mut self.hosts {
            if host.process.0.try_wait()?.is_none() {
                pids.extend(procfs::children(&host.process.0).map_err(|_| "worker scan")?);
            }
        }
        pids.sort_unstable_by_key(|pid| pid.as_raw_nonzero());
        pids.dedup();
        sample.workers_checked = pids.len();
        let until = Instant::now() + Duration::from_secs(5);
        loop {
            pids.retain(|pid| {
                let _ = waitpid(Some(*pid), WaitOptions::NOHANG);
                Path::new(&format!("/proc/{}", pid.as_raw_nonzero()))
                    .try_exists()
                    .unwrap_or(true)
            });
            if pids.is_empty() || Instant::now() >= until {
                break;
            }
            sleep(Duration::from_millis(20));
        }
        sample.leaked_workers = pids.len();
        if sample.leaked_workers != 0 {
            return Err("leak".into());
        }
        let log = pu_client::CommitJournal::recover(&journal)?;
        let state = log.snapshot();
        let expected_bans = if trial == Trial::Control {
            vec![]
        } else {
            vec![self.hosts[target].peer]
        };
        if state.generated_tokens() != sample.tokens
            || state.banned_peers != expected_bans
            || state.generation as usize != expected_bans.len()
        {
            return Err("journal".into());
        }
        sample.check_replay(state.generation, state.kv_anchors.len())?;
        // Admission checks the same class for the primary, checker and every
        // standby in each span. Retain only public class IDs, never peer IDs.
        for host in &self.hosts[..STAGES.len()] {
            let class = host.descriptor["arith_class_id"]
                .as_str()
                .ok_or("profile")?;
            sample.classes.push(class.to_owned());
        }
        drop(log);
        fs::remove_file(journal)?;
        Ok(sample)
    }
}

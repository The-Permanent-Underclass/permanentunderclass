use crate::{
    admission::{Layer, Router},
    donor::{peer_key, PeerDescriptor},
    model::{self, Model},
    pilot::Measurement,
    random,
    replay::{self, Endpoint},
    route::{audit::Audit, Fault, Route},
    verify::Policy,
    Boundary, Client, ClientError, CommitJournal, Donor, Fallible, LocalModel, Manifest, Result,
    Snapshot, StagePool,
};
use pu_client::SessionState;
use pu_net::{
    CTorBackend, GuardPolicy, LoopbackProxyAddr, NodeIdentity, OnionV3Addr, PeerId, TorConfig,
    TorDialer,
};
use pu_proto::{Cut, DType, TensorCut};
use serde::Deserialize;
use std::{
    cell::RefCell,
    io::{self, Write},
    path::Path,
    rc::Rc,
    sync::Arc,
    time::Duration,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RoutePlan {
    stages: Vec<Stage>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Stage {
    primary: PeerDescriptor,
    // Never infer a live verification assignment from the replacement list.
    #[serde(alias = "verifier")]
    checker: Option<PeerDescriptor>,
    standbys: Vec<PeerDescriptor>,
}

impl RoutePlan {
    // Reject non-onion input before starting even the local interpreter.
    fn check_addresses(&self) -> Fallible<()> {
        for stage in &self.stages {
            for peer in std::iter::once(&stage.primary)
                .chain(&stage.checker)
                .chain(&stage.standbys)
            {
                peer.onion.parse::<OnionV3Addr>()?;
            }
        }
        Ok(())
    }

    fn admit(
        self,
        model: &Rc<Model>,
        client: PeerId,
        cpu: model::CpuProfile,
        python: &Path,
        limit: u32,
    ) -> Fallible<Vec<StagePool>> {
        let mut pools = Vec::new();
        let mut start = 0;
        for s in self.stages {
            let r = s.primary.stage_range;
            model.check_range(r)?;
            if r.start != start {
                return Err("coverage".into());
            }
            let span = &model.manifest.per_layer_stats[r.start as usize..r.end as usize];
            let storage_bytes = span.iter().map(|s| s.total_bytes).sum();
            let class = model.class(r, cpu);
            let class_id = cpu.class_id(class);
            let pin = |d: PeerDescriptor| -> Fallible<Donor> {
                let address: OnionV3Addr = d.onion.parse()?;
                if peer_key(&d.ed25519_pubkey)? != address.ed25519_pubkey()
                    || d.stage_range != r
                    || d.model_digest != hex::encode(model.digest)
                {
                    return Err("pin".into());
                }
                if d.arith_class_id != class_id {
                    return Err("ARITH_CLASS_MISMATCH".into());
                }
                let donor = Donor {
                    address: Endpoint::Tor(address),
                    class,
                    storage_bytes,
                    available_memory: d.max_rss_bytes,
                };
                if donor.peer_id() == client {
                    return Err("self".into());
                }
                Ok(donor)
            };
            let primary = pin(s.primary)?;
            let standbys = s.standbys.into_iter().map(pin).collect::<Fallible<_>>()?;
            let verifier = match s.checker {
                Some(peer) => pin(peer)?,
                None => Donor {
                    address: Endpoint::Local(Box::new(replay::Checker::prepare(
                        model, cpu, r, python, limit,
                    )?)),
                    class,
                    storage_bytes,
                    available_memory: replay::RSS_BYTES,
                },
            };
            pools.push(StagePool {
                layers: r.start.try_into()?..r.end.try_into()?,
                primary,
                verifier,
                standbys,
            });
            start = r.end;
        }
        if start != model.manifest.num_layers {
            return Err("coverage".into());
        }
        Ok(pools)
    }
}

pub(crate) struct Local<'a> {
    pub model: &'a Model,
    pub boundary: RefCell<model::Boundary>,
    layout: Manifest,
    prompt: Vec<u32>,
}
impl<'a> Local<'a> {
    fn load(
        args: &Client,
        model: &'a Model,
        boundary: model::Boundary,
        cpu: model::CpuProfile,
    ) -> Fallible<Self> {
        let file = args
            .prompt_file
            .as_ref()
            .map(|path| model::bounded(path, 1 << 20))
            .transpose()?
            .map(String::from_utf8)
            .transpose()?;
        let prompt = args.prompt_ids.as_ref().or(file.as_ref()).ok_or("prompt")?;
        let context = boundary.context;
        let layout = Self::layout(model, context)?;
        let mut local = Self {
            model,
            boundary: RefCell::new(boundary),
            layout,
            prompt: Vec::new(),
        };
        local.prompt = local.tokenize(prompt)?;
        local.layout.max_tokens = u32::try_from(local.prompt.len())?
            .checked_add(args.max_new_tokens)
            .filter(|&limit| limit <= context)
            .ok_or(ClientError::ContextLimit)?;
        local.layout.model_id_hash = model.journal_id(
            cpu,
            &local.boundary.borrow(),
            args.verify_mode,
            args.spot_prob,
            local.layout.max_tokens,
        );
        Ok(local)
    }
    pub(crate) fn layout(model: &Model, max_tokens: u32) -> Fallible<Manifest> {
        let m = &model.manifest;
        let embedding = Boundary {
            width: model.width,
            dtype: DType::FP32,
            router: None,
        };
        let (_, kv_bytes_per_token) = model.kv_layout()?;
        let layers = m
            .per_layer_stats
            .iter()
            .map(|s| Layer {
                output: Boundary {
                    router: s.is_moe.then_some(Router {
                        experts: m.num_routed_experts,
                        top_k: m.num_experts_per_tok,
                    }),
                    ..embedding
                },
                legal_cut_after: m
                    .legal_cut_indices
                    .binary_search(&(s.layer_index + 1))
                    .is_ok(),
                storage_bytes: s.total_bytes,
                active_weight_bytes: s.active_vram_bytes.unwrap_or(s.total_bytes),
                kv_bytes_per_token,
                // V1 signs sizes, not the eviction schedule. Do not discount KV on a label alone.
                kv_window: None,
                recurrent_bytes: m.recurrent_state_bytes_per_layer,
            })
            .collect();
        Ok(Manifest {
            model_id_hash: model.digest,
            vocab_size: m.vocab_size,
            max_tokens,
            embedding,
            layers,
        })
    }
}
impl LocalModel for Local<'_> {
    fn manifest(&self) -> &Manifest {
        &self.layout
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        self.boundary
            .borrow_mut()
            .tokenize(prompt)
            .map_err(|_| ClientError::LocalModel)
    }
    fn embed(&self, token: u32, _pos: u32) -> Result<TensorCut> {
        self.boundary
            .borrow_mut()
            .embed(token)
            .map_err(|_| ClientError::LocalModel)
    }
    fn norm_and_head(&self, hidden: &TensorCut) -> Result<Vec<f32>> {
        self.boundary
            .borrow_mut()
            .logits(hidden)
            .map_err(|_| ClientError::LocalModel)
    }
}
pub(crate) fn embedded_row(model: &impl LocalModel, token: u32, pos: u32) -> Result<Cut> {
    let hidden = model.embed(token, pos)?;
    let row = model::activation(hidden, pos);
    if !model.manifest().embedding.accepts(&row, pos) {
        return Err(ClientError::LocalModel);
    }
    Ok(row)
}

struct Driver<'a> {
    route: Route,
    pools: Vec<StagePool>,
    local: Local<'a>,
    audit: Audit,
}

impl Driver<'_> {
    // pu-client attributes stream errors to the endpoint. A failed local
    // sandbox is never evidence for a peer ban, including during a dispute.
    fn classify(&self, fault: Fault) -> Fault {
        if let Fault::Peer(id) = fault {
            if self.pools.iter().any(|pool| {
                matches!(pool.verifier.address, Endpoint::Local(_)) && pool.verifier.peer_id() == id
            }) {
                return Fault::Local(ClientError::LocalModel);
            }
        }
        fault
    }

    fn exclude(&mut self, state: &Snapshot) -> Result<()> {
        for pool in &mut self.pools {
            pool.replace_banned(&state.banned_peers)?;
        }
        Ok(())
    }
    fn attempt(&mut self, journal: &mut CommitJournal) -> std::result::Result<(), Fault> {
        use SessionState::*;
        let mut phase = Idle;
        phase.transition(Planned)?;
        let limit = self.local.layout.max_tokens;
        self.exclude(journal.snapshot())?;
        self.route
            .reserve_all(&self.pools, journal.snapshot(), limit)?;
        phase.transition(Admitted)?;
        if let Some(log) = &mut self.audit.measurement.transcript {
            log.begin();
        }
        let mut anchors = vec![[0; 32]; self.local.layout.layers.len()];
        let mut tail = None;
        loop {
            phase.transition(Provisional)?;
            let state = journal.snapshot();
            let mut forward = |pos, token| {
                self.audit.row(
                    &mut self.route,
                    &self.local,
                    &self.pools,
                    state,
                    (pos, token),
                    &mut anchors,
                )
            };
            if tail.is_none() {
                for (i, &token) in state.committed_prefix.iter().enumerate() {
                    tail = Some(forward(i as u32, token)?);
                }
            }
            let logits = self
                .local
                .norm_and_head(&tail.as_ref().ok_or(ClientError::LocalModel)?.hidden_states)?;
            let token = greedy(&logits).ok_or(ClientError::LocalModel)?;
            let pos = state.committed_prefix.len() as u32;
            tail = Some(forward(pos, token)?);
            phase.transition(Verified)?;
            journal.commit(token, &anchors)?;
            phase.transition(Committed)?;
            self.audit
                .measurement
                .reveal(token, &logits, journal.snapshot())
                .map_err(|_| ClientError::Runtime)?;
            phase.transition(Reconciled)?;
            if pos + 1 == limit {
                return Ok(());
            }
        }
    }

    fn generate(&mut self, journal: &mut CommitJournal) -> Fallible<()> {
        loop {
            let outcome = self.attempt(journal).map_err(|e| self.classify(e));
            // Mark detection at the failed RPC/verdict. Cancellation belongs
            // to recovery, and must run even if the observation pipe closes.
            let observed = outcome.as_ref().err().map(|fault| {
                self.audit
                    .measurement
                    .failed_attempt(matches!(fault, Fault::Local(_)))
            });
            self.route.cancel_all();
            observed.transpose()?;
            let Err(fault) = outcome else { return Ok(()) };
            let failed = match fault {
                Fault::Peer(id) => id,
                Fault::Dispute(dispute) => loop {
                    // An independent witness must identify the outlier. A checker
                    // disagreement alone is not evidence against the primary.
                    let verdict = self.route.adjudicate(
                        &self.pools,
                        journal.snapshot(),
                        &self.local,
                        &dispute,
                    );
                    match verdict.map_err(|e| self.classify(e)) {
                        Ok(id) => break id,
                        Err(Fault::Peer(id)) => {
                            journal.rotate(Some(id))?;
                            self.exclude(journal.snapshot())?;
                        }
                        Err(_) => return Err(ClientError::UnresolvedDispute.into()),
                    }
                },
                Fault::Local(e) => return Err(e.into()),
            };
            journal.rotate(Some(failed))?;
        }
    }
}

fn greedy(logits: &[f32]) -> Option<u32> {
    if logits.iter().any(|x| !x.is_finite()) {
        return None;
    }
    logits
        .iter()
        .enumerate()
        .rev()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
}

fn journal(args: &Client, local: &Local<'_>) -> Fallible<Option<CommitJournal>> {
    let m = &local.layout;
    let Some(cursor) = args.resume_from else {
        return Ok(Some(CommitJournal::create(
            &args.journal,
            m.model_id_hash,
            random()?,
            m.layers.len().try_into()?,
            &local.prompt,
        )?));
    };
    let mut j = CommitJournal::recover(&args.journal)?;
    let s = j.snapshot();
    let ids = s.generated_tokens();
    if s.model_id_hash != m.model_id_hash {
        return Err("journal".into());
    }
    if s.kv_anchors.len() != m.layers.len()
        || !s.committed_prefix.starts_with(&local.prompt)
        || s.committed_prefix.len() != local.prompt.len() + ids.len()
        || s.committed_prefix.len() > m.max_tokens as usize
        || cursor > ids.len()
        || ids.iter().any(|&id| id >= m.vocab_size)
    {
        return Err("resume".into());
    }
    for id in &ids[cursor..] {
        writeln!(io::stdout().lock(), "{id}")?;
    }
    if s.committed_prefix.len() == m.max_tokens as usize {
        return Ok(None);
    }
    j.rotate(None)?;
    Ok(Some(j))
}

pub fn run(args: Client) -> Fallible<()> {
    let plan: RoutePlan = serde_json::from_slice(&model::bounded(&args.route_plan, 1 << 20)?)?;
    let model = Rc::new(Model::load(&args.common)?);
    let identity = NodeIdentity::load(&args.common.identity_key)?;
    plan.check_addresses()?;
    let mut policy = Policy::new(
        args.verify_mode,
        args.spot_prob,
        plan.stages.len().try_into()?,
    )?;
    let (boundary, cpu) = model::Boundary::start(&args, &model)?;
    let local = Local::load(&args, &model, boundary, cpu)?;
    let pools = plan.admit(
        &model,
        identity.peer_id(),
        cpu,
        &args.common.worker_python,
        local.layout.max_tokens,
    )?;
    policy.admit(pools.iter().map(|pool| pool.primary.class));
    local.layout.validate(&pools)?;
    let measurement = Measurement::new(args.pilot_trial, &local.prompt, &model)?;
    let Some(mut journal) = journal(&args, &local)? else {
        return Ok(());
    };
    // Dial-only backend: no ControlPort request or cookie is needed.
    let socks = args.common.tor_socks;
    let control = if socks == LoopbackProxyAddr::new(9051)? {
        LoopbackProxyAddr::new(9151)?
    } else {
        LoopbackProxyAddr::new(9051)?
    };
    let backend = CTorBackend::new(
        TorConfig::new(socks, control, GuardPolicy::PolicyA)?,
        &[0; 32],
    );
    let route = Route::for_model(
        TorDialer::new(Arc::new(backend), identity),
        Duration::from_millis(args.rpc_timeout_ms),
        &model,
    )?;
    Driver {
        route,
        pools,
        local,
        audit: Audit {
            policy,
            measurement,
        },
    }
    .generate(&mut journal)
}

use crate::{
    model::{self, Model},
    worker, DonorArgs, Fallible,
};
use pu_net::{
    CTorBackend, FrameLimits, FramedPeerStream, GuardPolicy, NodeIdentity, TorBackend, TorConfig,
};
use pu_proto::{Frame, SessionMeta, SessionQuota};
use pu_sandbox::SandboxedWorker;
use pu_shards::LayerRange;
use serde::{Deserialize, Serialize};
use signal_hook::consts::{SIGINT, SIGTERM};
use std::{
    collections::HashSet,
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

pub(crate) const MAX_SESSIONS: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PeerDescriptor {
    pub onion: String,
    pub ed25519_pubkey: String,
    pub stage_range: LayerRange,
    pub arith_class_id: String,
    pub model_digest: String,
    pub max_rss_bytes: u64,
}

// TorListener::accept constructs its TLS verifier before blocking on a
// connection. Reject unusable pins before ADD_ONION, not in the accept loop.
pub(crate) fn peer_key(hex_key: &str) -> Fallible<[u8; 32]> {
    let mut key = [0; 32];
    hex::decode_to_slice(hex_key, &mut key)?;
    if ed25519_dalek::VerifyingKey::from_bytes(&key)?.is_weak() {
        return Err("pin".into());
    }
    Ok(key)
}

fn limits(model: &Model) -> Fallible<FrameLimits> {
    // Reserve space for exactly one FP32 row plus PU01 metadata, descriptors,
    // position, anchor and both routing columns (up to 32 experts).
    let bytes = model.frame_limit();
    Ok(FrameLimits::new(bytes, Arc::new(SessionQuota::new(bytes)))?)
}

pub fn run(args: DonorArgs) -> Fallible<()> {
    let stop = Arc::new(AtomicBool::new(false));
    for sig in [SIGTERM, SIGINT] {
        signal_hook::flag::register(sig, stop.clone())?;
    }
    let model = Model::load(&args.common)?;
    let range = args.stage_range;
    model.check_range(range)?;
    let identity = NodeIdentity::load(&args.common.identity_key)?;
    let client = match &args.client_pubkey {
        Some(pin) => peer_key(pin)?,
        None => {
            let file = model::bounded(&args.common.identity_key.with_extension("client"), 128)?;
            peer_key(std::str::from_utf8(&file)?.trim())?
        }
    };
    if client == identity.public_key() {
        return Err("pin".into());
    }
    let config = TorConfig::new(
        args.common.tor_socks,
        args.tor_control,
        GuardPolicy::PolicyA,
    )?;
    let backend = CTorBackend::from_cookie_file(config, &args.tor_cookie)?;
    let assignment = worker::Assignment::prepare(&args, &model)?;
    let (context, _) = worker::settings(&model)?;
    let Some((worker, cpu)) = assignment.launch_unless_stopped(&stop)? else {
        return Ok(());
    };
    let mut warm = Some(worker);
    if stop.load(Ordering::Acquire) {
        return Ok(());
    }
    let listener = backend.listen(identity.clone(), 443)?;
    let descriptor = PeerDescriptor {
        onion: listener.address().to_string(),
        ed25519_pubkey: hex::encode(identity.public_key()),
        stage_range: range,
        arith_class_id: cpu.class_id(model.class(range, cpu)),
        model_digest: hex::encode(model.digest),
        max_rss_bytes: args.max_rss_bytes,
    };
    let dest = std::path::absolute(&args.peer_descriptor_out)?;
    let mut output = tempfile::NamedTempFile::new_in(dest.parent().ok_or("descriptor")?)?;
    serde_json::to_writer(&mut output, &descriptor)?;
    output.flush()?;
    output.persist_noclobber(&dest)?;
    // Blocking accept is isolated from signal handling. The owning control
    // connection is not detached: process death also revokes the onion.
    let (tx, rx) = mpsc::sync_channel(0);
    let limits = limits(&model)?;
    thread::Builder::new().spawn(move || loop {
        if let Ok(link) = listener.accept(&client, limits.clone()) {
            if tx.send(link).is_err() {
                break;
            }
        }
    })?;
    let mut used = HashSet::new();
    let poll = Duration::from_millis(30);
    while !stop.load(Ordering::Acquire) {
        let mut link = match rx.recv_timeout(poll) {
            Ok(stream) => stream,
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(_) => return Err("listener".into()),
        };
        let mut worker = match warm.take() {
            Some(w) if w.supervisor().active_reservations() > 0 => w,
            _ => match assignment.launch_unless_stopped(&stop)? {
                Some((worker, actual)) if actual == cpu => worker,
                Some(_) => return Err("profile".into()),
                None => break,
            },
        };
        let cancel = link.cancel_handle()?;
        let kill = worker.cancellation();
        let supervisor = worker.supervisor().clone();
        let mut session = Session {
            model: &model,
            assignment: &assignment,
            context,
            used: &mut used,
        };
        let ok = thread::scope(|scope| {
            let task = scope.spawn(|| match session.serve(&mut worker, &mut link) {
                Ok(()) => 0,
                Err(e) => match e.to_string().as_str() {
                    "admission" => 1,
                    "stale" => 2,
                    "cut" => 3,
                    "reply" => 4,
                    "exchange" => 5,
                    "reserve" => 6,
                    "session" => 7,
                    "expired" => 13,
                    _ => match e.downcast_ref::<pu_net::NetError>() {
                        Some(pu_net::NetError::Frame(_)) => 10,
                        Some(pu_net::NetError::IsolationReuse) => 11,
                        Some(pu_net::NetError::Closed) => 12,
                        _ => 8,
                    },
                },
            });
            while !task.is_finished() {
                if stop.load(Ordering::Acquire) || supervisor.active_reservations() == 0 {
                    kill.cancel();
                    cancel.cancel();
                    break;
                }
                thread::sleep(poll);
            }
            task.join().unwrap_or(9)
        });
        let _ = worker.shutdown();
        // One write even when several pilot donors share the same log pipe.
        let event = format!(
            "{{\"sessions\":1,\"cancelled\":{},\"error_code\":{ok},\"reservations\":{}}}\n",
            u8::from(ok == 0),
            supervisor.active_reservations()
        );
        let _ = std::io::stderr().write_all(event.as_bytes());
    }
    Ok(())
}

struct Session<'a> {
    model: &'a Model,
    assignment: &'a worker::Assignment,
    context: u32,
    used: &'a mut HashSet<[u8; 16]>,
}

impl Session<'_> {
    fn valid_input(&self, cut: &pu_proto::Cut, meta: SessionMeta) -> bool {
        // pu-client may include verified router evidence for the last layer
        // of the preceding span. Validate it; only activations enter IPC.
        if cut.moe_expert_ids.is_some() || cut.moe_router_weights.is_some() {
            return meta.stage_id.checked_sub(1).is_some_and(|stage_id| {
                crate::verify::valid(self.model, cut, SessionMeta { stage_id, ..meta })
            });
        }
        worker::valid(cut, self.model.width, meta.seq_pos)
    }

    fn serve(&mut self, worker: &mut SandboxedWorker, link: &mut FramedPeerStream) -> Fallible<()> {
        let stage = &self.assignment.stage;
        let range = stage.layers;
        let first = link.read_frame()?;
        let hello = if let Frame::Hello { nonce } = &*first {
            Some(*nonce)
        } else {
            None
        };
        let request = if let Some(nonce) = hello {
            drop(first);
            link.write_frame(&Frame::Hello { nonce })?;
            link.read_frame()?
        } else {
            first
        };
        let Frame::ReserveKv { meta, max_tokens } = *request else {
            return Err("reserve".into());
        };
        drop(request);
        if u32::from(meta.stage_id) != range.start
            || meta.seq_pos != 0
            || meta.deadline_ms <= worker::now()
            || max_tokens > self.context
            || !self.assignment.fits(max_tokens)
            || self.used.len() >= MAX_SESSIONS
            || !self.used.insert(meta.session_nonce)
        {
            return Err("admission".into());
        }
        worker::reserve(worker, range, meta, max_tokens)?;
        link.write_frame(&Frame::ReserveKv { meta, max_tokens })?;
        let mut anchors = vec![[0; 32]; range.len() as usize];
        let mut role = None;
        for pos in 0..=max_tokens {
            let request = link.read_frame()?;
            let m = *request.session_meta().ok_or("session")?;
            if m.generation != meta.generation || m.stage_id != meta.stage_id || m.seq_pos != pos {
                return Err("stale".into());
            }
            // A stopped donor can wake with an expired request at the correct
            // cursor. Count timeouts separately from stale session metadata.
            m.validate_freshness(
                &meta.session_nonce,
                meta.attempt_id,
                meta.generation,
                worker::now(),
            )
            .map_err(|e| match e {
                pu_proto::ProtoError::Expired => "expired",
                _ => "stale",
            })?;
            let (verify, cut) = match &*request {
                Frame::Cancel { .. } => return Ok(()),
                Frame::ForwardReq { cut, .. } => (false, cut),
                Frame::VerifyReq { cut, .. } => (true, cut),
                _ => return Err("op".into()),
            };
            if pos == max_tokens
                || *role.get_or_insert(verify) != verify
                || Some(&cut.kv_anchor) != anchors.last()
                || !self.valid_input(cut, m)
            {
                return Err("cut".into());
            }
            let mut row = cut.hidden_states.data.clone();
            drop(request);
            for (id, anchor) in (range.start..range.end).zip(&mut anchors) {
                let meta = SessionMeta {
                    stage_id: id.try_into()?,
                    ..m
                };
                let mut input = model::row(&row, pos, self.model.width);
                input.kv_anchor = *anchor;
                let cut = worker::forward(worker, self.model, meta, input)?;
                *anchor = cut.kv_anchor;
                row = cut.hidden_states.data.clone();
                let reply = if verify {
                    Frame::VerifyResp { meta, cut }
                } else {
                    Frame::ForwardResp { meta, cut }
                };
                link.write_frame(&reply)?;
            }
        }
        Err("quota".into())
    }
}

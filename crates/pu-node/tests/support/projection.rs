//! Pinned test peers forward to real sandboxed donors. Only the last layer
//! of the fourth generated row changes. No fault hooks in the node binary.
use super::{clean, client, proxy};
use pu_net::{
    CTorBackend, FrameLimits, GuardPolicy, IsolationCred, NodeIdentity, OnionV3Addr, StreamRole,
    TorBackend, TorConfig, TorDialer, TorListener,
};
use pu_proto::{Cut, Frame, SessionMeta, TensorCut};
use pu_verify::{JlSketch, VerifyError};
use serde_json::{json, Value};
use std::{fs, path::Path, sync::Arc, thread};

const FAULT_POS: u32 = 6; // three prompt rows and three committed tokens

fn perturb(meta: SessionMeta, original: &Cut, local: bool) -> Cut {
    // Align nine finite entries on the first JL coordinate. This overflows
    // after normalization for every session nonce, not just a lucky draw.
    let project = |row: &[f32]| {
        JlSketch::project(&meta.session_nonce, meta.seq_pos.into(), meta.stage_id, row)
    };
    let mut row = vec![0.; original.hidden_states.data.len() / 4];
    for i in 0..9 {
        let mut basis = vec![0.; row.len()];
        basis[i] = 1.;
        row[i] = f32::MAX.copysign(project(&basis).unwrap().0[0]);
    }
    assert!(row.iter().all(|x| x.is_finite()));
    assert!(matches!(project(&row), Err(VerifyError::NonFinite)));
    let tensor = |t: &TensorCut, data| TensorCut {
        dtype: t.dtype,
        shape: t.shape.clone(),
        data,
    };
    let data = if local {
        // The local checker must compare actual activations, not simply
        // validate the layout, finite values and correct anchor.
        let mut bytes = original.hidden_states.data.clone();
        bytes[0] ^= 1;
        bytes
    } else {
        row.into_iter().flat_map(f32::to_le_bytes).collect()
    };
    Cut {
        hidden_states: tensor(&original.hidden_states, data),
        position_ids: tensor(&original.position_ids, original.position_ids.data.clone()),
        kv_anchor: original.kv_anchor,
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        logits_out: None,
    }
}

pub struct Peers {
    faulty: TorListener,
    faulty_id: pu_net::PeerId,
    standby: TorListener,
    dialer: TorDialer,
    client: [u8; 32],
}

impl Peers {
    pub fn register(proxy: &mut proxy::Proxy, client: &NodeIdentity) -> Arc<Self> {
        let (socks, control) = proxy.endpoints();
        let config = TorConfig::new(socks, control, GuardPolicy::PolicyA).unwrap();
        let backend = Arc::new(CTorBackend::new(config, &[0; 32]));
        let mut publish = |id: NodeIdentity| {
            let address = id.onion_addr(443).unwrap();
            thread::scope(|scope| {
                let service = scope.spawn(|| backend.listen(id, 443).unwrap());
                proxy.register(address);
                service.join().unwrap()
            })
        };
        let faulty = NodeIdentity::generate().unwrap();
        Arc::new(Self {
            faulty_id: faulty.peer_id(),
            faulty: publish(faulty),
            standby: publish(NodeIdentity::generate().unwrap()),
            dialer: TorDialer::new(backend, client.clone()),
            client: client.public_key(),
        })
    }

    fn serve_at(
        &self,
        root: &Path,
        donor: &Value,
        checker: bool,
        local: bool,
        generation: u32,
        fault: (u32, bool),
    ) -> SessionMeta {
        let (fault_pos, fault_first) = fault;
        let listener = if generation == 0 {
            &self.faulty
        } else {
            &self.standby
        };
        let mut link = listener
            .accept(&self.client, FrameLimits::default())
            .unwrap();
        let reserve = link.read_frame().unwrap();
        let Frame::ReserveKv { meta, max_tokens } = *reserve else {
            panic!("missing reserve")
        };
        assert_eq!(meta.generation, generation);
        assert_eq!(meta.seq_pos, 0);
        if generation == 1 {
            // The replacement's very first reserve must follow durable rotation.
            // Its blocked echo keeps the writer quiescent while we copy the log.
            let copy = root.join("before-replay");
            fs::copy(root.join("commit"), &copy).unwrap();
            let journal = pu_client::CommitJournal::recover(&copy).unwrap();
            let state = journal.snapshot();
            assert_eq!(state.generation, 1);
            assert_eq!(state.attempt_id, meta.attempt_id);
            assert_eq!(
                state.generated_tokens().len(),
                fault_pos.saturating_sub(3) as usize
            );
            assert_eq!(state.banned_peers, [self.faulty_id]);
        }
        let address: OnionV3Addr = donor["onion"].as_str().unwrap().parse().unwrap();
        let role = if checker {
            StreamRole::Audit
        } else {
            StreamRole::Activation
        };
        let cred = IsolationCred::new(meta.session_nonce, role, 1).unwrap();
        let mut worker = self
            .dialer
            .dial_peer(
                &address,
                &address.ed25519_pubkey(),
                &cred,
                FrameLimits::default(),
            )
            .unwrap();
        worker.write_frame(&reserve).unwrap();
        drop(reserve);
        link.write_frame(&worker.read_frame().unwrap()).unwrap();
        let end = donor["stage_range"]["end"].as_u64().unwrap() as u16;
        let rows = if generation == 0 {
            fault_pos + 1
        } else {
            max_tokens
        };
        for pos in 0..rows {
            let request = link.read_frame().unwrap();
            assert!(matches!(
                (&*request, checker),
                (Frame::VerifyReq { .. }, true) | (Frame::ForwardReq { .. }, false)
            ));
            assert_eq!(request.session_meta().unwrap().seq_pos, pos);
            worker.write_frame(&request).unwrap();
            drop(request);
            for layer in meta.stage_id..end {
                let reply = worker.read_frame().unwrap();
                let faulty = generation == 0
                    && pos == fault_pos
                    && if fault_first {
                        layer == meta.stage_id
                    } else {
                        layer + 1 == end
                    };
                if faulty {
                    let changed = match &*reply {
                        Frame::ForwardResp { meta, cut } => Frame::ForwardResp {
                            meta: *meta,
                            cut: perturb(*meta, cut, local),
                        },
                        Frame::VerifyResp { meta, cut } => Frame::VerifyResp {
                            meta: *meta,
                            cut: perturb(*meta, cut, local),
                        },
                        _ => panic!("missing response"),
                    };
                    link.write_frame(&changed).unwrap();
                } else {
                    link.write_frame(&reply).unwrap();
                }
            }
        }
        let cancel = link.read_frame().unwrap();
        assert!(matches!(*cancel, Frame::Cancel { meta } if meta.seq_pos == rows));
        worker.write_frame(&cancel).unwrap();
        meta
    }

    fn serve(
        &self,
        root: &Path,
        donor: &Value,
        checker: bool,
        local: bool,
        generation: u32,
    ) -> SessionMeta {
        self.serve_at(root, donor, checker, local, generation, (FAULT_POS, false))
    }

    pub fn exercise(self: Arc<Self>, root: &Path, port: u16, plan: &Value, expected: &[u32]) {
        let stage = &plan["stages"][1];
        let descriptor = |listener: &TorListener| {
            let mut d = stage["primary"].clone();
            d["onion"] = json!(listener.address().to_string());
            d["ed25519_pubkey"] = json!(hex::encode(listener.address().ed25519_pubkey()));
            d
        };
        let faulty = descriptor(&self.faulty);
        let spare = descriptor(&self.standby);
        let healthy = &stage["checker"];
        for (checker, local) in [(false, false), (true, false), (false, true)] {
            let mut route = plan.clone();
            route["stages"][1] = if local {
                json!({"primary":faulty,"standbys":[spare]})
            } else if checker {
                json!({"primary":healthy,"verifier":faulty,"standbys":[spare]})
            } else {
                json!({"primary":faulty,"verifier":healthy,"standbys":[spare]})
            };
            fs::write(root.join("route.json"), route.to_string()).unwrap();
            let peers = self.clone();
            let backing = stage.clone();
            let dir = root.to_owned();
            let service = thread::spawn(move || {
                let failed = peers.serve(&dir, &backing["primary"], checker, local, 0);
                let replacement = peers.serve(&dir, &backing["standbys"][0], checker, local, 1);
                assert_ne!(failed.attempt_id, replacement.attempt_id);
                assert_ne!(failed.session_nonce, replacement.session_nonce);
            });
            let mode = if local { "exact" } else { "spot" };
            let result = client(root, port)
                .args([
                    "--acknowledge-tier0-warning",
                    "--verify-mode",
                    mode,
                    "--spot-prob",
                    "1",
                ])
                .output()
                .unwrap();
            clean(&result.stderr);
            assert!(
                result.status.success(),
                "recovery: checker={checker}, local={local}"
            );
            service.join().unwrap();
            let delivered: Vec<u32> = String::from_utf8(result.stdout)
                .unwrap()
                .lines()
                .map(|id| id.parse().unwrap())
                .collect();
            assert_eq!(delivered, expected);
            let path = root.join("commit");
            let journal = pu_client::CommitJournal::recover(&path).unwrap();
            assert_eq!(journal.snapshot().generated_tokens(), expected);
            assert_eq!(journal.snapshot().generation, 1);
            assert_eq!(journal.snapshot().banned_peers, [self.faulty_id]);
            drop(journal);
            fs::remove_file(path).unwrap();
        }
    }

    pub fn exercise_unselected_early(
        self: Arc<Self>,
        root: &Path,
        port: u16,
        backing: &Value,
        expected: &[u32],
    ) {
        let mut d = backing.clone();
        d["onion"] = json!(self.faulty.address().to_string());
        d["ed25519_pubkey"] = json!(hex::encode(self.faulty.address().ed25519_pubkey()));
        let mut spare = backing.clone();
        spare["onion"] = json!(self.standby.address().to_string());
        spare["ed25519_pubkey"] = json!(hex::encode(self.standby.address().ed25519_pubkey()));
        let route = json!({"stages":[{"primary":d,"standbys":[spare]}]});
        fs::write(root.join("route.json"), route.to_string()).unwrap();
        let peers = self.clone();
        let backing = backing.clone();
        let dir = root.to_owned();
        let service = thread::spawn(move || {
            let failed = peers.serve_at(&dir, &backing, false, false, 0, (0, true));
            let replacement = peers.serve_at(&dir, &backing, false, false, 1, (0, true));
            assert_ne!(failed.attempt_id, replacement.attempt_id);
            assert_ne!(failed.session_nonce, replacement.session_nonce);
        });
        let result = client(root, port)
            .args([
                "--acknowledge-tier0-warning",
                "--verify-mode",
                "spot",
                "--spot-prob",
                "1e-300",
            ])
            .output()
            .unwrap();
        clean(&result.stderr);
        assert!(result.status.success(), "unselected early fault failed");
        service.join().unwrap();
        let delivered: Vec<u32> = String::from_utf8(result.stdout)
            .unwrap()
            .lines()
            .map(|id| id.parse().unwrap())
            .collect();
        assert_eq!(delivered, expected);
        let path = root.join("commit");
        let journal = pu_client::CommitJournal::recover(&path).unwrap();
        assert_eq!(journal.snapshot().generated_tokens(), expected);
        assert_eq!(journal.snapshot().generation, 1);
        assert_eq!(journal.snapshot().banned_peers, [self.faulty_id]);
        drop(journal);
        fs::remove_file(path).unwrap();
    }
}

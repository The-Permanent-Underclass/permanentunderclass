use super::*;
use pu_net::NodeIdentity;
use pu_proto::SessionMeta;
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};

#[test]
fn state_machine_rejects_skips_duplicates_and_reopening() {
    use SessionState::*;
    let states = [
        Idle,
        Planned,
        Admitted,
        Provisional,
        Verified,
        Committed,
        Reconciled,
        FailoverRecovering,
        Aborted,
    ];
    for (index, source) in states.into_iter().enumerate() {
        for destination in states {
            let ordinary = index < 6 && states[index + 1] == destination;
            let recovery = matches!(
                (source, destination),
                (Provisional | Verified, FailoverRecovering)
                    | (FailoverRecovering, Admitted)
                    | (Reconciled, Provisional)
            );
            let mut state = source;
            if ordinary || recovery || (source != Aborted && destination == Aborted) {
                assert_eq!(state.transition(destination), Ok(()));
                assert_eq!(state, destination);
            } else {
                assert_eq!(
                    state.transition(destination),
                    Err(ClientError::InvalidStateTransition)
                );
                assert_eq!(state, source);
            }
        }
    }
}

#[test]
fn stale_future_spliced_and_expired_responses_are_not_current() {
    let expected = SessionMeta {
        session_nonce: [1; 16],
        attempt_id: 42,
        generation: 7,
        stage_id: 3,
        seq_pos: 29,
        deadline_ms: 100,
    };
    assert!(route::current(&expected, &expected, 99));
    assert!(!route::current(&expected, &expected, 100));
    for wrong in [
        SessionMeta {
            generation: 6,
            ..expected
        },
        SessionMeta {
            generation: 8,
            ..expected
        },
        SessionMeta {
            session_nonce: [2; 16],
            ..expected
        },
        SessionMeta {
            attempt_id: 41,
            ..expected
        },
        SessionMeta {
            stage_id: 2,
            ..expected
        },
        SessionMeta {
            seq_pos: 28,
            ..expected
        },
        SessionMeta {
            deadline_ms: 99,
            ..expected
        },
        SessionMeta {
            deadline_ms: 101,
            ..expected
        },
    ] {
        assert!(!route::current(&wrong, &expected, 99));
    }
}

fn donor(id: u8, quant: WeightQuant) -> Donor {
    let identity = NodeIdentity::from_seed(&[id; 32]);
    let peer = Donor {
        address: identity.onion_addr(443).unwrap(),
        class: ArithmeticClass {
            backend_vendor: VendorId::Custom(27),
            dtype: DType::BF16,
            weight_quant: quant,
            kernel_abi_version: 3,
            deterministic_flags: 1,
        },
        storage_bytes: 1 << 40,
        available_memory: (1 << 28) + 4096 + 17 * 512,
    };
    assert!(peer.peer_id() == identity.peer_id());
    peer
}

#[test]
fn witness_selection_excludes_durable_bans_and_preserves_spare_for_replacement() {
    let eligible = donor(3, WeightQuant::Mxfp8);
    let banned = donor(4, WeightQuant::Mxfp8);
    let witness = eligible.peer_id();
    let mut pool = StagePool {
        layers: 0..1,
        primary: donor(1, WeightQuant::Mxfp8),
        verifier: donor(2, WeightQuant::Mxfp8),
        standbys: vec![donor(4, WeightQuant::Mxfp8), eligible],
    };
    let primary = pool.primary.peer_id();
    pool.replace_banned(&[banned.peer_id()]).unwrap();
    assert!(pool.standbys[pool.standby_index().unwrap()].peer_id() == witness);
    pool.replace_banned(&[banned.peer_id(), pool.verifier.peer_id()])
        .unwrap();
    assert!(pool.primary.peer_id() == primary && pool.verifier.peer_id() == witness);
    assert_eq!(pool.standby_index(), Err(ClientError::StandbysExhausted));
}

fn hybrid() -> Manifest {
    Manifest {
        model_id_hash: [5; 32],
        vocab_size: 130_021,
        max_tokens: 180_000,
        embedding: Boundary {
            width: 5120,
            dtype: DType::BF16,
            router: None,
        },
        layers: vec![Layer {
            output: Boundary {
                width: 5120 * 6,
                dtype: DType::Fp8B32,
                router: Some(Router {
                    experts: 384,
                    top_k: 32,
                }),
            },
            legal_cut_after: true,
            storage_bytes: 1 << 40,
            active_weight_bytes: 1 << 28,
            recurrent_bytes: 4096,
            kv_bytes_per_token: 512,
            kv_window: Some(17),
        }],
    }
}

#[test]
fn manifest_uses_wide_boundaries_hybrid_state_and_resident_not_stored_bytes() {
    let mut manifest = hybrid();
    for quant in [WeightQuant::Mxfp4, WeightQuant::Mxfp8] {
        let mut pools = [StagePool {
            layers: 0..1,
            primary: donor(1, quant),
            verifier: donor(2, quant),
            standbys: vec![donor(3, quant)],
        }];
        assert!(manifest.validate(&pools).is_ok());
        pools[0].standbys[0].available_memory -= 1;
        assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
        pools[0].standbys.clear();
        pools[0].verifier.storage_bytes -= 1;
        assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
        pools[0].verifier = donor(1, quant);
        assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
        pools[0].verifier = donor(2, WeightQuant::Fp8);
        assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
    }
    let pools = [StagePool {
        layers: 0..1,
        primary: donor(1, WeightQuant::Mxfp4),
        verifier: donor(2, WeightQuant::Mxfp4),
        standbys: vec![],
    }];
    for top_k in [0, 33] {
        manifest.layers[0].output.router.as_mut().unwrap().top_k = top_k;
        assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
    }
    manifest.layers[0].output.router = None;
    manifest.layers[0].kv_bytes_per_token = u64::MAX;
    assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
    manifest.layers[0].kv_bytes_per_token = 0;
    assert!(manifest.validate(&pools).is_ok());
    manifest.layers[0].legal_cut_after = false;
    assert_eq!(manifest.validate(&pools), Err(ClientError::InvalidPlan));
}

#[test]
fn manifest_checks_exact_router_arity_expert_domain_and_no_remote_logits() {
    let boundary = hybrid().layers[0].output;
    let shape = vec![1, 1, boundary.width];
    let mut cut = Cut {
        hidden_states: TensorCut {
            dtype: boundary.dtype,
            data: vec![0; boundary.dtype.expected_bytes(&shape).unwrap()],
            shape,
        },
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: 5i32.to_le_bytes().to_vec(),
        },
        moe_expert_ids: Some(TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1, 32],
            data: (0i32..32).flat_map(i32::to_le_bytes).collect(),
        }),
        moe_router_weights: Some(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, 32],
            data: (1f32 / 32.).to_le_bytes().repeat(32),
        }),
        kv_anchor: [0; 32],
        logits_out: None,
        draft_mask: None,
    };
    assert!(boundary.accepts(&cut, 5));
    assert!(!boundary.accepts(&cut, 6));
    cut.moe_expert_ids.as_mut().unwrap().data[..4].copy_from_slice(&384i32.to_le_bytes());
    assert!(!boundary.accepts(&cut, 5));
    cut.moe_expert_ids.as_mut().unwrap().data[..4].copy_from_slice(&0i32.to_le_bytes());
    cut.moe_expert_ids.as_mut().unwrap().shape[2] = 31;
    assert!(!boundary.accepts(&cut, 5));
    cut.moe_expert_ids.as_mut().unwrap().shape[2] = 32;
    cut.logits_out = Some(pu_proto::LogitsOut::Dense(TensorCut {
        dtype: DType::FP32,
        shape: vec![1, 1, 1],
        data: vec![0; 4],
    }));
    assert!(!boundary.accepts(&cut, 5));
}

#[test]
fn sampling_is_counter_based_and_rejects_invalid_local_outputs() {
    let sampler = SamplerState {
        seed: [7; 32],
        draws: 12,
    };
    let logits = [-100.0, 1.0, 0.0];
    let token = sampler.sample(&logits, 3).unwrap();
    assert!(token == 1 || token == 2);
    assert!(sampler.sample(&logits, 3) == Ok(token));
    assert!(sampler.sample(&logits, 4).is_err());
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert!(sampler.sample(&[1.0, value], 2).is_err());
    }
}

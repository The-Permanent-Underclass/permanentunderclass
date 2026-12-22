use super::*;

const CPU: ArithmeticClass = ArithmeticClass {
    backend_vendor: VendorId::CpuRef,
    dtype: DType::BF16,
    weight_quant: WeightQuant::Mxfp8,
    kernel_abi_version: 1,
    deterministic_flags: 0x10203040,
};
const GPU: ArithmeticClass = ArithmeticClass {
    backend_vendor: VendorId::AppleMetal,
    ..CPU
};

#[test]
fn canonical_class_pin_includes_every_field_and_extension_namespace() {
    let mut canonical = b"pu-arith-class-v1".to_vec();
    canonical.extend([5, 0, 0, 1, 5, 1, 0, 0, 0, 0x40, 0x30, 0x20, 0x10]);
    assert_eq!(CPU.class_id(), *blake3::hash(&canonical).as_bytes());
    for other in [
        GPU,
        ArithmeticClass {
            backend_vendor: VendorId::Custom(5),
            ..CPU
        },
        ArithmeticClass {
            dtype: DType::FP32,
            ..CPU
        },
        ArithmeticClass {
            weight_quant: WeightQuant::Mxfp4,
            ..CPU
        },
        ArithmeticClass {
            kernel_abi_version: 2,
            ..CPU
        },
        ArithmeticClass {
            deterministic_flags: 0,
            ..CPU
        },
    ] {
        assert_ne!(CPU.class_id(), other.class_id());
    }
}

#[test]
fn calibration_hash_excludes_derived_fields_and_lookup_requires_both_pins() {
    let e = CalibEntryV1::new(CPU, GPU, 0.01, 0.002, 0.00001, 0.95, 0.003).unwrap();
    let mut bytes = b"pu-calib-entry-v1".to_vec();
    bytes.extend(CPU.class_id().min(GPU.class_id()));
    bytes.extend(CPU.class_id().max(GPU.class_id()));
    for x in [0.01f32, 0.002, 0.00001, 0.95, 0.003] {
        bytes.extend(x.to_le_bytes());
    }
    assert_eq!(e.entry_hash, *blake3::hash(&bytes).as_bytes());
    assert_eq!(e.eps_tol_id, e.entry_hash[..8]);
    let mut table = CalibTableV1::default();
    table.insert(e).unwrap();
    let other = CalibEntryV1::conservative(CPU, GPU).unwrap();
    table.insert(other).unwrap();
    assert_eq!(table.lookup(CPU, GPU, e.eps_tol_id), Ok(&e));
    assert_eq!(table.lookup(GPU, CPU, other.eps_tol_id), Ok(&other));
    assert_eq!(
        table.lookup(CPU, CPU, e.eps_tol_id),
        Err(VerifyError::CalibrationMissing)
    );
    assert_eq!(
        table.lookup(CPU, GPU, [0; 8]),
        Err(VerifyError::CalibrationMissing)
    );
}

#[test]
fn profiles_are_explicit_and_unsupported_pairs_fail_closed() {
    for dtype in [DType::BF16, DType::FP32, DType::Int8B32] {
        let cpu = ArithmeticClass { dtype, ..CPU };
        let gpu = ArithmeticClass { dtype, ..GPU };
        let amd = ArithmeticClass {
            backend_vendor: VendorId::AmdRdna3,
            ..gpu
        };
        let exact = CalibEntryV1::conservative(cpu, cpu).unwrap();
        assert_eq!(
            (
                exact.eps_abs,
                exact.eps_rel_l2,
                exact.eps_cos,
                exact.min_topk_overlap,
                exact.jl_eps_rel_l2
            ),
            (0., 0., 0., 1., 0.)
        );
        for a in [cpu, amd] {
            let e = CalibEntryV1::conservative(a, gpu).unwrap();
            assert_eq!(CalibEntryV1::conservative(gpu, a), Ok(e));
            assert!(e.eps_abs > 0. && e.jl_eps_rel_l2 < 0.005);
        }
    }
    let custom = ArithmeticClass {
        backend_vendor: VendorId::Custom(0),
        ..CPU
    };
    assert_eq!(
        CalibEntryV1::conservative(CPU, custom),
        Err(VerifyError::CalibrationMissing)
    );
}

#[test]
fn invalid_tolerances_cannot_be_sealed() {
    for i in 0..5 {
        for bad in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.001] {
            if bad > 1. && bad.is_finite() && i != 2 && i != 3 {
                continue;
            }
            let mut fields = [0., 0., 0., 1., 0.];
            fields[i] = bad;
            let [a, b, c, d, e] = fields;
            assert_eq!(
                CalibEntryV1::new(CPU, GPU, a, b, c, d, e),
                Err(VerifyError::InvalidCalibration)
            );
        }
    }
    assert_eq!(
        calibrate_from_samples(&[], 1.0),
        Err(VerifyError::InvalidCalibration)
    );
}

#[test]
fn digest_is_shape_dtype_and_length_bound() {
    let mut t = TensorCut {
        dtype: DType::BF16,
        shape: vec![1, 2, 3],
        data: vec![5; 12],
    };
    let mut bytes = b"pu-exact-tensor-v1".to_vec();
    bytes.extend([1, 3]);
    for dim in [1u32, 2, 3] {
        bytes.extend(dim.to_le_bytes());
    }
    bytes.extend([5; 12]);
    let digest = exact_tensor_digest(&t).unwrap();
    assert_eq!(digest, *blake3::hash(&bytes).as_bytes());
    t.shape.swap(0, 1);
    assert_ne!(digest, exact_tensor_digest(&t).unwrap());
    t.shape.swap(0, 1);
    t.dtype = DType::FP16;
    assert_ne!(digest, exact_tensor_digest(&t).unwrap());
    t.data.pop();
    assert_eq!(exact_tensor_digest(&t), Err(VerifyError::InvalidTensor));
}

#[test]
fn keyed_draw_reproduces_only_for_same_key_step_and_stage() {
    for p in [0., -1., 1.01, f64::NAN, f64::INFINITY] {
        assert!(SpotCheckPolicy::new(p).is_err());
    }
    let policy = SpotCheckPolicy::new(0.25).unwrap();
    let draws = |key, stage| {
        (0..4096)
            .map(|step| policy.select_step(&[key; 32], step, stage))
            .collect::<Vec<_>>()
    };
    let sample = draws(3, 4);
    assert_eq!(sample, draws(3, 4));
    assert_ne!(sample, draws(4, 4));
    assert_ne!(sample, draws(3, 5));
    assert!((900..1150).contains(&sample.iter().filter(|&&x| x).count()));
    assert!(SpotCheckPolicy::new(1.)
        .unwrap()
        .select_step(&[0; 32], u64::MAX, u16::MAX));
}

#[test]
fn wave_draw_is_exactly_k_distinct_stages_per_step() {
    for (s, k) in [(0, 0), (3, 0), (3, 4)] {
        assert!(SpotCheckPolicy::wave(s, k).is_err());
    }
    for (s, k) in [(1, 1), (11, 3), (19, 19), (47, 13)] {
        let policy = SpotCheckPolicy::wave(s, k).unwrap();
        for step in 0..100 {
            let selected = |stage| policy.select_step(&[9; 32], step, stage);
            assert!(!selected(s));
            assert_eq!(
                (0..s).filter(|&stage| selected(stage)).count(),
                usize::from(k)
            );
        }
    }
}

#[test]
fn jl_is_context_bound_normalized_and_little_endian() {
    let project = |nonce, step, stage| JlSketch::project(&[nonce; 16], step, stage, &[1.]).unwrap();
    let sketch = project(1, 2, 3);
    assert!(sketch == project(1, 2, 3));
    assert!(sketch != project(2, 2, 3));
    assert!(sketch != project(1, 3, 3));
    assert!(sketch != project(1, 2, 4));
    let mut seed = b"pu-jl-sketch-v1".to_vec();
    seed.extend([1; 16]);
    seed.extend(2u64.to_le_bytes());
    seed.extend(3u16.to_le_bytes());
    let digest = blake3::hash(&seed);
    for (i, x) in sketch.0.iter().enumerate() {
        let bit = digest.as_bytes()[i / 8] >> (i % 8) & 1;
        assert_eq!(*x, if bit == 0 { 0.125 } else { -0.125 });
    }
    let mut bytes = sketch.encode().unwrap();
    assert_eq!(bytes.len(), 256);
    assert_eq!(bytes[..4], sketch.0[0].to_le_bytes());
    assert!(JlSketch::decode(&bytes).unwrap() == sketch);
    bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(
        JlSketch::decode(&bytes),
        Err(VerifyError::NonFinite)
    ));
    assert!(JlSketch::project(&[0; 16], 0, 0, &[f32::INFINITY]).is_err());
    assert!(JlSketch::project(&[0; 16], 0, 0, &[]).is_err());
}

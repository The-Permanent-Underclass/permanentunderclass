use pu_proto::{registry::*, DType, ProtoError};

fn check_width<T: PartialEq, const N: usize>(
    value: T,
    wire: [u8; N],
    decode: fn(&[u8]) -> Result<T, ProtoError>,
) {
    assert!(decode(&wire).unwrap() == value);
    assert_eq!(
        decode(&wire[..N - 1]).err(),
        Some(ProtoError::UnexpectedEof)
    );
    let mut longer = wire.to_vec();
    longer.push(0);
    assert_eq!(decode(&longer).err(), Some(ProtoError::TrailingBytes));
}

fn check_crc<T, const N: usize>(wire: [u8; N], decode: fn(&[u8]) -> Result<T, ProtoError>) {
    let crc = crc32c::crc32c(&wire[..N - 4]);
    assert_eq!(&wire[N - 4..], &crc.to_le_bytes());
    for i in 0..N {
        let mut damaged = wire;
        damaged[i] ^= 1;
        assert_eq!(decode(&damaged).err(), Some(ProtoError::BadCrc));
    }
}

#[test]
fn control_layout_and_credit_namespace() {
    let mut ctrl = PiggybackCtrlV1 {
        accepted_len: 9,
        ctrl_flags: 1,
        tft_epoch: 0x1234,
        tft_credit_delta_st_i32: -2,
        commitment_root_hi64: 0x0102_0304_0506_0708,
    };
    let mut wire: [u8; 16] = ctrl.encode().unwrap();
    assert_eq!(
        wire,
        [9, 1, 0x34, 0x12, 254, 255, 255, 255, 8, 7, 6, 5, 4, 3, 2, 1]
    );
    check_width(ctrl, wire, PiggybackCtrlV1::decode);
    assert_eq!(ERR_CREDIT_NAMESPACE, 0x11);
    for flags in 0..=255 {
        if flags == 1 {
            continue;
        }
        let error = if flags & 2 != 0 {
            ProtoError::CreditNamespaceViolation
        } else {
            ProtoError::InvalidFlags
        };
        wire[1] = flags;
        ctrl.ctrl_flags = flags;
        assert_eq!(ctrl.encode().as_ref().err(), Some(&error));
        assert_eq!(PiggybackCtrlV1::decode(&wire).err(), Some(error));
    }
    ctrl.ctrl_flags = 0;
    ctrl.tft_credit_delta_st_i32 = 0;
    assert!(ctrl.encode().is_ok());
}

#[test]
fn flow_credit_and_chunk_crc() {
    let credit = FlowCreditV1 {
        session_nonce: [8; 16],
        stream_id: u64::MAX,
        credit_seq: 988,
        granted_bytes: 239_024,
        granted_cells: 480,
    };
    let wire: [u8; 48] = credit.encode();
    check_width(credit, wire, FlowCreditV1::decode);
    check_crc(wire, FlowCreditV1::decode);
    let mut chunk = FlowChunkHeaderV1 {
        stream_id: 12,
        chunk_seq: 15,
        chunk_cells: 480,
    };
    let mut wire: [u8; 16] = chunk.encode().unwrap();
    check_width(chunk, wire, FlowChunkHeaderV1::decode);
    check_crc(wire, FlowChunkHeaderV1::decode);
    for cells in [0u16, 481, u16::MAX] {
        chunk.chunk_cells = cells;
        assert_eq!(chunk.encode(), Err(ProtoError::InvalidChunkCells));
        wire[10..12].copy_from_slice(&cells.to_le_bytes());
        let crc = crc32c::crc32c(&wire[..12]);
        wire[12..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(
            FlowChunkHeaderV1::decode(&wire).err(),
            Some(ProtoError::InvalidChunkCells)
        );
    }
}

#[test]
fn r23_tensor_scale_width_and_semantics() {
    let desc = TensorDescV1::new(DType::Int8B32, &[1, 896, 32768]).unwrap();
    let mut wire: [u8; 48] = desc.encode().unwrap();
    assert_eq!(&wire[40..44], &1_835_008u32.to_le_bytes());
    check_width(desc, wire, TensorDescV1::decode);
    check_crc(wire, TensorDescV1::decode);
    // A peer can recompute CRC32C; scale length must also follow from the shape.
    wire[40] ^= 1;
    let crc = crc32c::crc32c(&wire[..44]);
    wire[44..].copy_from_slice(&crc.to_le_bytes());
    assert_eq!(
        TensorDescV1::decode(&wire).err(),
        Some(ProtoError::LengthMismatch)
    );
}

#[test]
fn r23_op_offsets() {
    let params = OpParamsV1 {
        session_nonce: [123; 16],
        attempt_id: 234,
        generation: 3,
        eps_tol_id: *b"tol-id01",
        seq_pos: 324,
        max_tokens: 1024,
        stage_id: 17,
        flags: 0xf0a5,
        req_id: 0x0102_0304_0506_0708,
        deadline_unix_ms: 1_772_326_899_081,
    };
    let wire: [u8; 64] = params.encode();
    check_width(params, wire, OpParamsV1::decode);
    assert_eq!(&wire[28..36], b"tol-id01");
    assert_eq!(&wire[46..48], &[0xa5, 0xf0]);
    assert_eq!(&wire[48..56], &[8, 7, 6, 5, 4, 3, 2, 1]);
    assert_eq!(&wire[56..], &params.deadline_unix_ms.to_le_bytes());
}

#[test]
fn separate_blake3_domains() {
    let digest = domain_hash("pu-proto kv v1", b"anchor");
    assert_eq!(digest, blake3::derive_key("pu-proto kv v1", b"anchor"));
    assert_ne!(digest, domain_hash("pu-proto kv v1a", b"nchor"));
    assert_ne!(digest, domain_hash("pu-proto kv v1", b"Anchor"));
}

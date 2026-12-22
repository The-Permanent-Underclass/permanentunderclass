//! Adversarial red-team regressions for issue #16 (`pu-proto`).
//! Every test is deterministic so failures reproduce byte-for-byte.

use pu_proto::{registry::*, tor_cell::*, *};
use std::io::{self, Read};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const META: SessionMeta = SessionMeta {
    session_nonce: [0x5a; 16],
    attempt_id: 0x0102_0304_0506_0708,
    generation: 9,
    stage_id: 7,
    seq_pos: 33,
    deadline_ms: 1_772_326_899_081,
};

const F_EXPERTS: u8 = 1;
const F_WEIGHTS: u8 = 2;
const F_MASK: u8 = 4;
const F_DENSE: u8 = 8;
const F_TOPK: u8 = 16;

fn desc(dtype: DType, shape: &[u32]) -> TensorDescV1 {
    TensorDescV1::new(dtype, shape).unwrap()
}

fn tensor(dtype: DType, shape: &[u32]) -> TensorCut {
    let bytes = dtype.expected_bytes(shape).unwrap();
    TensorCut {
        dtype,
        shape: shape.to_vec(),
        data: (0..bytes).map(|i| (i.wrapping_mul(97) + 11) as u8).collect(),
    }
}

fn wrap(msg_type: u16, payload: Vec<u8>) -> Vec<u8> {
    let mut wire = vec![0u8; 12];
    wire[..4].copy_from_slice(b"PU01");
    wire[4..6].copy_from_slice(&1u16.to_le_bytes());
    wire[6..8].copy_from_slice(&msg_type.to_le_bytes());
    wire[8..12].copy_from_slice(&(payload.len() as u32).to_le_bytes());
    wire.extend_from_slice(&payload);
    wire
}

fn raw_cut_payload(flags: u8, descriptors: &[TensorDescV1], declared_data: usize) -> Vec<u8> {
    let mut p = Vec::new();
    p.extend_from_slice(&META.encode());
    p.push(flags);
    p.extend_from_slice(&[0x3c; 32]);
    for d in descriptors {
        p.extend_from_slice(&d.encode().unwrap());
    }
    p.resize(p.len() + declared_data, 0xaa);
    p
}

fn reseal(bytes: &mut [u8]) {
    let body = bytes.len() - 4;
    let crc = crc32c::crc32c(&bytes[..body]);
    bytes[body..].copy_from_slice(&crc.to_le_bytes());
}

fn sample_cut_topk() -> Cut {
    Cut {
        hidden_states: tensor(DType::Int4B32, &[2, 3, 33]),
        position_ids: tensor(DType::Int32, &[2, 3]),
        moe_expert_ids: Some(tensor(DType::Int32, &[2, 3, 2])),
        moe_router_weights: Some(tensor(DType::FP32, &[2, 3, 2])),
        draft_mask: Some(tensor(DType::Uint8, &[2, 5])),
        kv_anchor: [0x91; 32],
        logits_out: Some(LogitsOut::TopK {
            indices: tensor(DType::Int32, &[2, 4, 7]),
            values: tensor(DType::BF16, &[2, 4, 7]),
        }),
    }
}

#[test]
fn rt_s2_header_every_single_byte_and_bit_is_closed() {
    let quota = SessionQuota::new(4096);
    let valid = Frame::Hello { nonce: [4; 16] }.encode().unwrap();
    for offset in 0..12 {
        for bit in 0..8 {
            let mut wire = valid.clone();
            wire[offset] ^= 1 << bit;
            let got = Frame::decode(&wire, &quota).err();
            // Magic/version/msg_type/payload_len are all strict. Changing any header
            // bit must either reject at header or (impossible here) not accept silently.
            if offset < 8 {
                assert!(got.is_some(), "header bit {offset}.{bit} accepted");
            }
            assert_eq!(quota.remaining_bytes(), 4096);
        }
    }
    // Little-endian boundary: payload_len 1 must be bytes [1,0,0,0], not [0,0,0,1].
    let mut wire = Frame::Error { code: 1 }.encode().unwrap();
    wire[8..12].copy_from_slice(&0x0100_0000u32.to_le_bytes());
    assert_eq!(
        Frame::decode(&wire, &SessionQuota::new(usize::MAX)).err(),
        Some(ProtoError::FrameTooLarge)
    );
    // Every truncated header (0..11) is UnexpectedEof, not a partial accept.
    let quota_big = SessionQuota::new(usize::MAX);
    for end in 0..12 {
        assert_eq!(
            Frame::decode(&valid[..end], &quota_big).err(),
            Some(ProtoError::UnexpectedEof)
        );
        assert_eq!(
            Frame::read_from(&mut &valid[..end], &quota_big).err(),
            Some(ProtoError::UnexpectedEof)
        );
    }
    // Exact header boundary: 12 bytes is already enough to fail on body, not header.
    assert_eq!(
        Frame::decode(&valid[..12], &quota).err(),
        Some(ProtoError::UnexpectedEof)
    );
}

#[test]
fn rt_s2_stream_reader_never_reads_past_header_or_16k_chunk() {
    struct Probe<'a> {
        bytes: &'a [u8],
        max_buf: usize,
        reads: usize,
        huge_allowed: bool,
    }
    impl Read for Probe<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            self.max_buf = self.max_buf.max(buf.len());
            if !self.huge_allowed && buf.len() > 16 * 1024 {
                return Err(io::Error::other("oversized read request"));
            }
            self.reads += 1;
            self.bytes.read(buf)
        }
    }
    // Hostile 64 MiB ForwardReq declared on a 17-byte stream: header + first 5 body bytes.
    let mut wire = FrameHeader {
        msg_type: MsgType::ForwardReq,
        payload_len: MAX_LOGICAL_FRAME_BYTES as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    wire.extend_from_slice(&[0; 5]);
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let mut probe = Probe {
        bytes: &wire,
        max_buf: 0,
        reads: 0,
        huge_allowed: false,
    };
    assert_eq!(
        Frame::read_from(&mut probe, &quota).err(),
        Some(ProtoError::UnexpectedEof)
    );
    assert!(probe.max_buf <= 16 * 1024, "read request {}", probe.max_buf);
    assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);

    // Rejected header must consume exactly 12 bytes, leaving suffix untouched.
    assert_eq!(
        FrameHeader {
            msg_type: MsgType::ForwardReq,
            payload_len: MAX_LOGICAL_FRAME_BYTES as u32 + 1,
        }
        .encode(),
        Err(ProtoError::FrameTooLarge)
    );
    let mut bad = frames_for_header_tests()[0][..12].to_vec();
    bad[8..12].copy_from_slice(&(MAX_LOGICAL_FRAME_BYTES as u32 + 1).to_le_bytes());
    bad.extend_from_slice(b"NEXT");
    let mut stream = &bad[..];
    let q0 = SessionQuota::new(0);
    assert_eq!(
        Frame::read_from(&mut stream, &q0).err(),
        Some(ProtoError::FrameTooLarge)
    );
    assert_eq!(stream, b"NEXT");
}

fn frames_for_header_tests() -> [Vec<u8>; 1] {
    [Frame::Hello { nonce: [0; 16] }.encode().unwrap()]
}

#[test]
fn rt_s2_exact_cap_boundaries_and_shard_64mib_roundtrip() {
    let caps = [
        (MsgType::Hello, 4096usize),
        (MsgType::ReserveKv, 4096),
        (MsgType::ForwardReq, 67_108_864),
        (MsgType::ForwardResp, 67_108_864),
        (MsgType::VerifyReq, 4_194_304),
        (MsgType::VerifyResp, 4_194_304),
        (MsgType::Cancel, 4096),
        (MsgType::TrainRound, 67_108_864),
        (MsgType::ShardFetch, 67_108_864),
        (MsgType::Error, 4096),
    ];
    for (ty, cap) in caps {
        assert_eq!(ty.max_frame_bytes(), cap);
        let h = FrameHeader {
            msg_type: ty,
            payload_len: cap as u32,
        };
        let wire = h.encode().unwrap();
        assert_eq!(FrameHeader::decode(&wire).unwrap(), h);
        let over = FrameHeader {
            msg_type: ty,
            payload_len: cap as u32 + 1,
        };
        assert_eq!(over.encode(), Err(ProtoError::FrameTooLarge));
    }
    // An advertised max-size body that immediately EOFs reserves/releases quota
    // and reports EOF (not FrameTooLarge).
    let hostile = FrameHeader {
        msg_type: MsgType::ShardFetch,
        payload_len: MAX_LOGICAL_FRAME_BYTES as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    assert_eq!(
        Frame::read_from(&mut &hostile[..], &quota).err(),
        Some(ProtoError::UnexpectedEof)
    );
    assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);

    // ShardFetch contains 32+8+4=44 B framing; exact 64 MiB payload must round-trip.
    let max_data = MAX_LOGICAL_FRAME_BYTES - 44;
    let data: Vec<u8> = (0..max_data).map(|i| (i * 31) as u8).collect();
    let frame = Frame::ShardFetch {
        shard_digest: [0x77; 32],
        offset: u64::MAX,
        data,
    };
    let wire = frame.encode().unwrap();
    assert_eq!(&wire[8..12], &(MAX_LOGICAL_FRAME_BYTES as u32).to_le_bytes());
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let got = Frame::decode(&wire, &quota).unwrap();
    assert!(*got == frame);
    drop(got);
    assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
    let mut too_big = frame;
    if let Frame::ShardFetch { data, .. } = &mut too_big {
        data.push(0);
    }
    assert_eq!(too_big.encode(), Err(ProtoError::FrameTooLarge));
}

#[test]
fn rt_s2_descriptor_quantized_padding_and_overflows() {
    // Cross-check descriptor data/scale split against expected total for edge counts.
    for dtype in [
        DType::Int8B32,
        DType::Int4B32,
        DType::Fp8B32,
        DType::BF16,
        DType::FP32,
        DType::Int32,
        DType::Uint8,
        DType::FP16,
    ] {
        for shape in [
            vec![1u32],
            vec![31],
            vec![32],
            vec![33],
            vec![32, 32],
            vec![2, 3, 17],
            vec![3, 5, 7, 11],
        ] {
            let d = desc(dtype, &shape);
            let total = dtype.expected_bytes(&shape).unwrap();
            assert_eq!((d.data_bytes + d.scale_bytes) as usize, total);
            let mut wire = d.encode().unwrap();
            reseal(&mut wire);
            assert!(TensorDescV1::decode(&wire).unwrap() == d);
        }
    }
    // Exhaustive-ish hostile shapes/dtypes: reject or compute bounded exact size, never panic.
    let dims_edges = [0u32, 1, 2, 31, 32, 33, 1024, 65_536, u32::MAX - 31, u32::MAX];
    for dtype_tag in 0u8..=255 {
        let Ok(dtype) = DType::try_from(dtype_tag) else {
            assert_eq!(DType::try_from(dtype_tag), Err(ProtoError::InvalidDType));
            continue;
        };
        for rank in 0usize..=6 {
            for a in dims_edges {
                for b in [1u32, 0, 32, 65_536] {
                    let mut shape = vec![1u32; rank];
                    if rank >= 1 {
                        shape[0] = a;
                    }
                    if rank >= 2 {
                        shape[1] = b;
                    }
                    let got = dtype.expected_bytes(&shape);
                    match got {
                        Ok(n) => {
                            assert!((1..=4).contains(&rank));
                            assert!(!shape.contains(&0));
                            assert!(n <= MAX_LOGICAL_FRAME_BYTES);
                            let d = TensorDescV1::new(dtype, &shape).unwrap();
                            assert_eq!((d.data_bytes + d.scale_bytes) as usize, n);
                        }
                        Err(e) => assert!(matches!(
                            e,
                            ProtoError::InvalidShape
                                | ProtoError::SizeOverflow
                                | ProtoError::FrameTooLarge
                        )),
                    }
                }
            }
        }
    }
    // Explicit overflow/spec vectors.
    for shape in [
        &[65536u32, 65536, 65536][..],
        &[u32::MAX],
        &[u32::MAX, 2],
    ] {
        let e = DType::BF16.expected_bytes(shape).unwrap_err();
        assert!(matches!(e, ProtoError::SizeOverflow | ProtoError::FrameTooLarge));
    }
    assert_eq!(
        DType::BF16.expected_bytes(&[65536, 65536, 65536]),
        Err(ProtoError::SizeOverflow)
    );
    assert_eq!(
        DType::Int8B32.expected_bytes(&[u32::MAX - 31]),
        Err(ProtoError::SizeOverflow)
    );

    // Build descriptor wire directly with bogus lengths + valid CRC: never accept.
    let mut base = desc(DType::Int8B32, &[1, 1, 32]).encode().unwrap();
    assert_eq!(base[40..44], 2u32.to_le_bytes());
    for (offset, bytes) in [
        (0usize, vec![0u8]),
        (0, vec![9]),
        (1, vec![0]),
        (1, vec![5]),
        (2, vec![1]),
        (3, vec![1]),
        (4, 0u32.to_le_bytes().to_vec()),
        (16, 1u32.to_le_bytes().to_vec()),
        (20, vec![1; 16]),
        (36, 33u32.to_le_bytes().to_vec()),
        (40, 0u32.to_le_bytes().to_vec()),
        (40, 1_835_008u32.to_le_bytes().to_vec()),
        (40, u32::MAX.to_le_bytes().to_vec()),
    ] {
        let mut w = base.clone();
        w[offset..offset + bytes.len()].copy_from_slice(&bytes);
        reseal(&mut w);
        let err = match TensorDescV1::decode(&w) {
            Err(e) => e,
            Ok(_) => panic!("hostile descriptor accepted at offset {offset}"),
        };
        assert!(
            matches!(
                err,
                ProtoError::InvalidDType
                    | ProtoError::InvalidShape
                    | ProtoError::InvalidFlags
                    | ProtoError::LengthMismatch
                    | ProtoError::SizeOverflow
                    | ProtoError::FrameTooLarge
            ),
            "offset {offset}: {err:?}"
        );
    }
    base[40..44].copy_from_slice(&2u32.to_le_bytes());
    reseal(&mut base);
    assert!(TensorDescV1::decode(&base).is_ok());
}

#[test]
fn rt_s2_cut_schema_cross_tensor_matrix() {
    let quota = SessionQuota::new(4 * 1024 * 1024);
    let ok_hidden = desc(DType::BF16, &[2, 3, 17]);
    let ok_pos = desc(DType::Int32, &[2, 3]);
    let ok_draft = desc(DType::Uint8, &[2, 4]);
    let ok_dense = desc(DType::FP32, &[2, 1, 256]);
    let ok_ids = desc(DType::Int32, &[2, 3, 2]);
    let ok_weights = desc(DType::FP32, &[2, 3, 2]);
    let ok_idx = desc(DType::Int32, &[2, 1, 5]);
    let ok_vals = desc(DType::BF16, &[2, 1, 5]);

    // Helper: build a frame whose descriptor sum matches its declared payload bytes.
    let make = |flags: u8, descs: &[TensorDescV1]| {
        let sum: usize = descs
            .iter()
            .map(|d| (d.data_bytes + d.scale_bytes) as usize)
            .sum();
        wrap(3, raw_cut_payload(flags, descs, sum))
    };
    let check = |wire: &[u8], expected: ProtoError| {
        assert_eq!(
            Frame::decode(wire, &quota).err().as_ref(),
            Some(&expected),
            "flags {:?}",
            wire[12 + 42]
        );
    };

    // Baseline accepted.
    assert!(Frame::decode(
        &make(F_DENSE | F_MASK, &[ok_hidden, ok_pos, ok_draft, ok_dense]),
        &quota
    )
    .is_ok());

    // Hidden dtype/rank/shape.
    check(
        &make(F_DENSE, &[desc(DType::FP16, &[2, 3, 17]), ok_pos, ok_dense]),
        ProtoError::InvalidDType,
    );
    check(
        &make(F_DENSE, &[desc(DType::BF16, &[2, 51]), ok_pos, ok_dense]),
        ProtoError::InvalidShape,
    );
    check(
        &make(F_DENSE, &[ok_hidden, desc(DType::FP32, &[2, 3]), ok_dense]),
        ProtoError::InvalidDType,
    );
    check(
        &make(F_DENSE, &[ok_hidden, desc(DType::Int32, &[3, 2]), ok_dense]),
        ProtoError::InvalidShape,
    );
    check(
        &make(F_DENSE, &[ok_hidden, desc(DType::Int32, &[2, 4]), ok_dense]),
        ProtoError::InvalidShape,
    );
    // Weights without experts.
    check(
        &make(F_WEIGHTS, &[ok_hidden, ok_pos, ok_weights]),
        ProtoError::InvalidShape,
    );
    // Expert/weight shape mismatch.
    check(
        &make(
            F_EXPERTS | F_WEIGHTS,
            &[ok_hidden, ok_pos, ok_ids, desc(DType::FP32, &[2, 3, 4])],
        ),
        ProtoError::InvalidShape,
    );
    check(
        &make(
            F_EXPERTS | F_WEIGHTS,
            &[ok_hidden, ok_pos, desc(DType::FP32, &[2, 3, 2]), ok_weights],
        ),
        ProtoError::InvalidDType,
    );
    // Draft mask dtype/first dim/rank.
    check(
        &make(F_MASK, &[ok_hidden, ok_pos, desc(DType::BF16, &[2, 4])]),
        ProtoError::InvalidDType,
    );
    check(
        &make(F_MASK, &[ok_hidden, ok_pos, desc(DType::Uint8, &[3, 4])]),
        ProtoError::InvalidShape,
    );
    check(
        &make(F_MASK, &[ok_hidden, ok_pos, desc(DType::Uint8, &[2, 1, 4])]),
        ProtoError::InvalidShape,
    );
    // Dense logits dtype/first dim/rank.
    check(
        &make(F_DENSE, &[ok_hidden, ok_pos, desc(DType::Int32, &[2, 1, 8])]),
        ProtoError::InvalidDType,
    );
    check(
        &make(F_DENSE, &[ok_hidden, ok_pos, desc(DType::FP32, &[3, 1, 8])]),
        ProtoError::InvalidShape,
    );
    check(
        &make(F_DENSE, &[ok_hidden, ok_pos, desc(DType::FP32, &[2, 8])]),
        ProtoError::InvalidShape,
    );
    // TopK indices must start with hidden batch; values must exactly match indices.
    check(
        &make(
            F_TOPK,
            &[ok_hidden, ok_pos, desc(DType::Int32, &[3, 1, 5]), ok_vals],
        ),
        ProtoError::InvalidShape,
    );
    assert!(Frame::decode(
        &make(F_TOPK, &[ok_hidden, ok_pos, ok_idx, ok_vals]),
        &quota
    )
    .is_ok());
}

#[test]
fn rt_s2_topk_and_flags_matrix() {
    let quota = SessionQuota::new(4 * 1024 * 1024);
    let h = desc(DType::FP32, &[2, 3, 17]);
    let p = desc(DType::Int32, &[2, 3]);
    let idx = desc(DType::Int32, &[2, 1, 5]);
    let val = desc(DType::BF16, &[2, 1, 5]);
    let make = |flags: u8, descs: &[TensorDescV1]| {
        let sum: usize = descs
            .iter()
            .map(|d| (d.data_bytes + d.scale_bytes) as usize)
            .sum();
        wrap(3, raw_cut_payload(flags, descs, sum))
    };
    let check = |wire: &[u8], expected: ProtoError| {
        assert_eq!(Frame::decode(wire, &quota).err(), Some(expected));
    };
    assert!(Frame::decode(&make(F_TOPK, &[h, p, idx, val]), &quota).is_ok());
    check(
        &make(F_TOPK, &[h, p, desc(DType::BF16, &[2, 1, 5]), val]),
        ProtoError::InvalidDType,
    );
    check(
        &make(F_TOPK, &[h, p, idx, desc(DType::FP32, &[2, 1, 6])]),
        ProtoError::InvalidShape,
    );
    check(
        &make(F_TOPK, &[h, p, desc(DType::Int32, &[2, 5, 1]), val]),
        ProtoError::InvalidShape,
    );
    check(&make(F_TOPK | F_DENSE, &[h, p]), ProtoError::InvalidFlags);
    for bit in [0x20u8, 0x40, 0x80, 0xe0] {
        check(&make(bit, &[h, p]), ProtoError::InvalidFlags);
    }
    // Descriptor sum vs declared body length: both short and long must fail closed.
    let sum: usize = (h.data_bytes + h.scale_bytes + p.data_bytes + p.scale_bytes) as usize;
    check(
        &wrap(3, raw_cut_payload(0, &[h, p], sum - 1)),
        ProtoError::LengthMismatch,
    );
    check(
        &wrap(3, raw_cut_payload(0, &[h, p], sum + 1)),
        ProtoError::LengthMismatch,
    );
    assert!(Frame::decode(&wrap(3, raw_cut_payload(0, &[h, p], sum)), &quota).is_ok());
}

#[test]
fn rt_s2_payload_length_mismatch_and_trailing_inside_stream() {
    let quota = SessionQuota::new(4 * 1024 * 1024);
    let hidden = tensor(DType::BF16, &[1, 2, 8]);
    let pos = tensor(DType::Int32, &[1, 2]);
    let frame = Frame::ForwardReq {
        meta: META,
        cut: Cut {
            hidden_states: hidden,
            position_ids: pos,
            moe_expert_ids: None,
            moe_router_weights: None,
            draft_mask: None,
            kv_anchor: [1; 32],
            logits_out: None,
        },
    };
    let wire = frame.encode().unwrap();
    // Increase declared payload by 1 and append a garbage byte: reader must reject
    // trailing byte after the Cut, without corrupting the frame before it.
    let mut extra = wire.clone();
    extra[8..12].copy_from_slice(&((wire.len() - 12 + 1) as u32).to_le_bytes());
    extra.push(0xff);
    assert!(matches!(
        Frame::decode(&extra, &quota).err(),
        Some(ProtoError::TrailingBytes | ProtoError::LengthMismatch)
    ));
    assert_eq!(
        Frame::read_from(&mut &extra[..], &quota).err(),
        Some(ProtoError::LengthMismatch)
    );
    // Append a full valid next frame; read one leaves the next exactly intact.
    let next = Frame::Cancel { meta: META }.encode().unwrap();
    let mut two = wire.clone();
    two.extend_from_slice(&next);
    two.extend_from_slice(b"TAIL");
    let mut stream = &two[..];
    let got = Frame::read_from(&mut stream, &quota).unwrap();
    assert!(*got == frame);
    drop(got);
    let got2 = Frame::read_from(&mut stream, &quota).unwrap();
    assert!(got2.session_meta() == Some(&META));
    assert_eq!(stream, b"TAIL");
    drop(got2);
    assert_eq!(quota.remaining_bytes(), 4 * 1024 * 1024);
}

#[test]
fn rt_meta_exact_width_and_freshness_boundaries() {
    let m = META;
    let wire = m.encode();
    assert_eq!(SessionMeta::SIZE, 42);
    assert!(SessionMeta::decode(&wire).unwrap() == m);
    assert_eq!(
        SessionMeta::decode(&wire[..41]).err(),
        Some(ProtoError::UnexpectedEof)
    );
    let mut long = wire.to_vec();
    long.push(0);
    assert_eq!(
        SessionMeta::decode(&long).err(),
        Some(ProtoError::TrailingBytes)
    );
    assert_eq!(m.validate_freshness(&[0x5a; 16], m.attempt_id, 9, 0), Ok(()));
    assert_eq!(
        m.validate_freshness(&[0x5a; 16], m.attempt_id, 10, 0),
        Err(ProtoError::StaleGeneration)
    );
    assert_eq!(
        m.validate_freshness(&[0x5a; 16], m.attempt_id, 9, m.deadline_ms - 1),
        Ok(())
    );
    assert_eq!(
        m.validate_freshness(&[0x5a; 16], m.attempt_id, 9, m.deadline_ms),
        Err(ProtoError::Expired)
    );
    assert_eq!(
        m.validate_freshness(&[0x5b; 16], m.attempt_id, 9, 0),
        Err(ProtoError::SessionMismatch)
    );
    assert_eq!(
        m.validate_freshness(&[0x5a; 16], m.attempt_id.wrapping_add(1), 0, 0),
        Err(ProtoError::SessionMismatch)
    );
    let max = SessionMeta {
        session_nonce: [0xff; 16],
        attempt_id: u64::MAX,
        generation: u32::MAX,
        stage_id: u16::MAX,
        seq_pos: u32::MAX,
        deadline_ms: u64::MAX,
    };
    assert!(SessionMeta::decode(&max.encode()).unwrap() == max);
    assert_eq!(max.validate_freshness(&[0xff; 16], u64::MAX, u32::MAX, 0), Ok(()));
    assert_eq!(
        max.validate_freshness(&[0xff; 16], u64::MAX, u32::MAX, u64::MAX),
        Err(ProtoError::Expired)
    );
}

#[test]
fn rt_registry_crc_every_bit_and_semantics() {
    fn all_bitflips<T, const N: usize>(
        wire: [u8; N],
        decode: fn(&[u8]) -> Result<T, ProtoError>,
    ) {
        for byte in 0..N {
            for bit in 0..8 {
                let mut damaged = wire;
                damaged[byte] ^= 1 << bit;
                assert_eq!(
                    decode(&damaged).err(),
                    Some(ProtoError::BadCrc),
                    "byte {byte} bit {bit}"
                );
            }
        }
    }
    let credit = FlowCreditV1 {
        session_nonce: [0x12; 16],
        stream_id: 0xdead_beef_cafe_f00d,
        credit_seq: u64::MAX,
        granted_bytes: 239_024,
        granted_cells: 480,
    };
    all_bitflips(credit.encode(), FlowCreditV1::decode);
    let chunk = FlowChunkHeaderV1 {
        stream_id: 9,
        chunk_seq: u16::MAX,
        chunk_cells: 480,
    };
    all_bitflips(chunk.encode().unwrap(), FlowChunkHeaderV1::decode);
    let td = desc(DType::Int8B32, &[1, 896, 32768]);
    assert_eq!(td.scale_bytes, 1_835_008);
    all_bitflips(td.encode().unwrap(), TensorDescV1::decode);

    // Chunk cells closed range.
    for cells in [0u16, 1, 479, 480, 481, u16::MAX] {
        let c = FlowChunkHeaderV1 {
            stream_id: 1,
            chunk_seq: 2,
            chunk_cells: cells,
        };
        match c.encode() {
            Ok(w) => {
                assert!((1..=480).contains(&cells));
                assert!(FlowChunkHeaderV1::decode(&w).unwrap() == c);
            }
            Err(e) => {
                assert_eq!(e, ProtoError::InvalidChunkCells);
                assert!(cells == 0 || cells > 480);
            }
        }
    }

    // Piggyback flags x delta priority and roundtrip.
    let deltas = [0i32, 1, -1, i32::MIN, i32::MAX];
    for flags in 0u8..=255 {
        for delta in deltas {
            let c = PiggybackCtrlV1 {
                accepted_len: 255,
                ctrl_flags: flags,
                tft_epoch: 0xabcd,
                tft_credit_delta_st_i32: delta,
                commitment_root_hi64: u64::MAX,
            };
            let expected_err = if flags & 0x02 != 0 {
                Some(ProtoError::CreditNamespaceViolation)
            } else if flags & 0xfc != 0 || (flags & 1 == 0 && delta != 0) {
                Some(ProtoError::InvalidFlags)
            } else {
                None
            };
            match c.encode() {
                Ok(wire) => {
                    assert_eq!(expected_err, None);
                    assert_eq!(wire.len(), 16);
                    assert!(PiggybackCtrlV1::decode(&wire).unwrap() == c);
                }
                Err(e) => assert_eq!(Some(e), expected_err, "flags {flags:#x} delta {delta}"),
            }
        }
    }
    // Cross-check decode on raw wire built with one resealed flag byte.
    let valid = PiggybackCtrlV1 {
        accepted_len: 7,
        ctrl_flags: 1,
        tft_epoch: 2,
        tft_credit_delta_st_i32: -5,
        commitment_root_hi64: 3,
    };
    let mut raw = valid.encode().unwrap();
    for flags in 0u8..=255 {
        raw[1] = flags;
        let got = PiggybackCtrlV1::decode(&raw);
        if flags == 1 {
            assert!(got.is_ok());
        } else if flags & 2 != 0 {
            assert_eq!(got.err(), Some(ProtoError::CreditNamespaceViolation));
        } else {
            assert_eq!(got.err(), Some(ProtoError::InvalidFlags));
        }
    }
    // And bit0=0 with nonzero delta rejects even with all other flags valid.
    let mut wire = valid.encode().unwrap();
    wire[1] = 0;
    assert_eq!(
        PiggybackCtrlV1::decode(&wire).err(),
        Some(ProtoError::InvalidFlags)
    );
}

#[test]
fn rt_registry_op_params_and_domain_hash_width() {
    let mut state = 0x9e37_79b9u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..512 {
        let mut a = [0u8; 16];
        for b in &mut a {
            *b = next() as u8;
        }
        let params = OpParamsV1 {
            session_nonce: a,
            attempt_id: (next() as u64) << 32 | next() as u64,
            generation: next(),
            eps_tol_id: {
                let mut e = [0; 8];
                for b in &mut e {
                    *b = next() as u8;
                }
                e
            },
            seq_pos: next(),
            max_tokens: next(),
            stage_id: next() as u16,
            flags: next() as u16,
            req_id: (next() as u64) << 32 | next() as u64,
            deadline_unix_ms: (next() as u64) << 32 | next() as u64,
        };
        let wire = params.encode();
        assert_eq!(wire.len(), 64);
        assert!(OpParamsV1::decode(&wire).unwrap() == params);
        assert_eq!(&wire[28..36], &params.eps_tol_id);
        assert_eq!(&wire[46..48], &params.flags.to_le_bytes());
        assert_eq!(&wire[48..56], &params.req_id.to_le_bytes());
        assert_eq!(&wire[56..64], &params.deadline_unix_ms.to_le_bytes());
        assert_eq!(
            OpParamsV1::decode(&wire[..63]).err(),
            Some(ProtoError::UnexpectedEof)
        );
        let mut long = wire.to_vec();
        long.push(0);
        assert_eq!(
            OpParamsV1::decode(&long).err(),
            Some(ProtoError::TrailingBytes)
        );
    }
    // Domain separation: same suffix under different domain prefix must differ;
    // moving bytes across domain/body boundary must differ.
    let a = domain_hash("pu/proto/kv/v1", b"abcdef");
    let b = domain_hash("pu/proto/kv/v2", b"abcdef");
    let c = domain_hash("pu/proto/kv/v1a", b"bcdef");
    let d = domain_hash("pu/proto/kv/v1", b"abcde");
    assert_ne!(a, b);
    assert_ne!(a, c);
    assert_ne!(a, d);
    assert_eq!(a, blake3::derive_key("pu/proto/kv/v1", b"abcdef"));
}

#[test]
fn rt_tor_cell_rounding_invariants_and_r10_vector() {
    assert_eq!(TOR_CELL_BYTES, 514);
    assert_eq!(TOR_APP_BYTES_PER_CELL, 498);
    assert_eq!(TOR_SENDME_STREAM_CELLS, 500);
    assert_eq!(TOR_SENDME_CIRC_CELLS, 1000);
    assert_eq!(TOR_MAX_FLOW_CHUNK_CELLS, 480);
    assert_eq!(TOR_MAX_FLOW_CHUNK_PAYLOAD, 239_024);
    assert_eq!(MAX_KV_SNAPSHOT_BYTES, 67_108_864);
    assert_eq!(tor_cells_for_bytes(243_728), 490);
    assert_eq!(tor_wire_bytes(243_728), 251_860);
    for n in (0usize..10_000).chain([
        TOR_APP_BYTES_PER_CELL,
        TOR_MAX_FLOW_CHUNK_PAYLOAD,
        MAX_LOGICAL_FRAME_BYTES,
        usize::MAX / 2,
        usize::MAX,
    ]) {
        let cells = tor_cells_for_bytes(n);
        if n == 0 {
            assert_eq!(cells, 0);
            assert_eq!(tor_wire_bytes(n), 0);
        } else {
            assert!(cells >= 1);
            let lo = (cells as u128 - 1) * 498;
            let hi = cells as u128 * 498;
            assert!(lo < n as u128 && n as u128 <= hi, "n={n} cells={cells}");
        }
        let wire = tor_wire_bytes(n);
        if (cells as u128) * 514 <= usize::MAX as u128 {
            assert_eq!(wire, cells * 514);
        } else {
            assert_eq!(wire, usize::MAX);
        }
    }
}

#[test]
fn rt_s5_quota_thread_race_never_overcommits() {
    const BUDGET: usize = 1000;
    let quota = Arc::new(SessionQuota::new(BUDGET));
    let active = Arc::new(AtomicUsize::new(0));
    std::thread::scope(|s| {
        for t in 0..12u32 {
            let quota = Arc::clone(&quota);
            let active = Arc::clone(&active);
            s.spawn(move || {
                let mut state = 0x1234_5678u32 ^ t.wrapping_mul(0x9e37_79b9);
                let mut next = || {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    state
                };
                for _ in 0..4000 {
                    let n = (next() as usize) % 250;
                    if let Ok(permit) = quota.try_reserve(n) {
                        let now = active.fetch_add(n, Ordering::SeqCst) + n;
                        assert!(now <= BUDGET, "overcommitted {now}");
                        if next() % 3 == 0 {
                            std::thread::yield_now();
                        }
                        active.fetch_sub(n, Ordering::SeqCst);
                        drop(permit);
                    } else {
                        assert_eq!(quota.remaining_bytes() <= BUDGET, true);
                    }
                }
            });
        }
    });
    assert_eq!(active.load(Ordering::SeqCst), 0);
    assert_eq!(quota.remaining_bytes(), BUDGET);
}

#[test]
fn rt_quota_shared_across_decoders_releases_on_error_and_drop() {
    let wire = Frame::ForwardReq {
        meta: META,
        cut: sample_cut_topk(),
    }
    .encode()
    .unwrap();
    let body_len = wire.len() - 12;
    // Budget allows at most 2 in-flight copies; 8 threads churn decode+drop.
    let quota = Arc::new(SessionQuota::new(body_len * 2));
    std::thread::scope(|s| {
        for _ in 0..8 {
            let quota = Arc::clone(&quota);
            let wire = &wire;
            s.spawn(move || {
                for i in 0..200 {
                    match Frame::decode(wire, &quota) {
                        Ok(f) => {
                            assert_eq!(f.msg_type(), MsgType::ForwardReq);
                            if i % 2 == 0 {
                                std::thread::yield_now();
                            }
                            drop(f);
                        }
                        Err(ProtoError::QuotaExceeded) => {}
                        Err(e) => panic!("unexpected {e:?}"),
                    }
                    // Malformed copies (first descriptor CRC) must release reservation.
                    let mut bad = wire.to_vec();
                    bad[12 + 42 + 1 + 32 + 44] ^= 0xff;
                    assert!(matches!(
                        Frame::decode(&bad, &quota).err(),
                        Some(ProtoError::QuotaExceeded | ProtoError::BadCrc)
                    ));
                }
            });
        }
    });
    assert_eq!(quota.remaining_bytes(), body_len * 2);
    let mut bad = wire.clone();
    bad[12 + 42 + 1 + 32 + 44] ^= 0xff;
    assert_eq!(Frame::decode(&bad, &quota).err(), Some(ProtoError::BadCrc));
    assert_eq!(quota.remaining_bytes(), body_len * 2);
}

#[test]
fn rt_fuzz_structured_headers_descriptors_and_random_bytes_no_panic() {
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let mut state = 0x243f_6a88u32;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    let exercise = |bytes: &[u8]| {
        if let Ok(frame) = Frame::decode(bytes, &quota) {
            assert_eq!(frame.encode().unwrap(), bytes, "noncanonical accept");
        }
        assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
    };

    // 1) Random bytes with valid-enough headers and arbitrary bodies.
    for _ in 0..6000 {
        let len = (next() as usize) % 600;
        let mut bytes: Vec<u8> = (0..len).map(|_| next() as u8).collect();
        if len >= 12 {
            let ty = 1 + (next() % 10) as u16;
            let plen = (next() as usize) % (len - 12 + 32);
            bytes[..4].copy_from_slice(b"PU01");
            bytes[4..6].copy_from_slice(&1u16.to_le_bytes());
            bytes[6..8].copy_from_slice(&ty.to_le_bytes());
            bytes[8..12].copy_from_slice(&(plen as u32).to_le_bytes());
        }
        exercise(&bytes);
    }

    // 2) Structured ForwardReq frames with random CRC-sealed descriptors that
    //    walk the full validate_schema matrix.
    let shape_pool = [
        vec![1u32],
        vec![2, 3],
        vec![2, 3, 17],
        vec![2, 3, 2],
        vec![2, 1, 5],
        vec![0],
        vec![65536, 65536],
        vec![1, 1, 1, 1],
        vec![1, 1, 1, 1, 1],
        vec![33],
        vec![2, 33],
        vec![2, 3, 33],
    ];
    for _ in 0..6000 {
        let flags = next() as u8;
        let mut payload = Vec::new();
        payload.extend_from_slice(&META.encode());
        payload.push(flags);
        payload.extend_from_slice(&[0x11; 32]);
        let ndesc = 2 + (next() as usize % 5);
        let mut data_sum = 0usize;
        for _ in 0..ndesc {
            let mut d = [0u8; 48];
            d[0] = (next() % 12) as u8;
            d[1] = (next() % 7) as u8;
            d[2] = if next() % 8 == 0 { 1 } else { 0 };
            d[3] = if next() % 8 == 0 { 1 } else { 0 };
            let shape = &shape_pool[next() as usize % shape_pool.len()];
            for axis in 0..4 {
                let v = shape.get(axis).copied().unwrap_or(0);
                d[4 + axis * 4..8 + axis * 4].copy_from_slice(&v.to_le_bytes());
            }
            if next() % 10 == 0 {
                let off = 20 + (next() as usize % 16);
                d[off] = 1;
            }
            // Mostly coherent data/scale, occasionally tampered with valid CRC.
            if next() % 4 != 0 {
                if let Ok(dt) = DType::try_from(d[0]) {
                    if let Ok(real) = TensorDescV1::new(dt, shape) {
                        d[36..40].copy_from_slice(&real.data_bytes.to_le_bytes());
                        d[40..44].copy_from_slice(&real.scale_bytes.to_le_bytes());
                        data_sum = data_sum.saturating_add((real.data_bytes + real.scale_bytes) as usize);
                    }
                }
            } else {
                let db = next() % 64;
                let sb = next() % 16;
                d[36..40].copy_from_slice(&db.to_le_bytes());
                d[40..44].copy_from_slice(&sb.to_le_bytes());
                data_sum = data_sum.saturating_add((db + sb) as usize);
            }
            reseal(&mut d);
            payload.extend_from_slice(&d);
        }
        // Cap body data so the fuzz stays fast; either matches descriptors or mismatches.
        let actual = if next() % 2 == 0 {
            data_sum.min(2048)
        } else {
            data_sum
        };
        if actual > 8192 {
            continue;
        }
        payload.resize(payload.len() + actual, 0x5a);
        let wire = wrap(3, payload);
        exercise(&wire);
    }

    // 3) Mutate every reg record with resealed CRC (semantic mutations) and raw bit flips.
    let base_desc = desc(DType::Int4B32, &[2, 3, 33]).encode().unwrap();
    for byte in 0..48 {
        for val in [0u8, 1, 2, 7, 8, 0xff, 0x80] {
            let mut w = base_desc;
            w[byte] = val;
            let raw_err = TensorDescV1::decode(&w).err();
            // Raw (un-resealed) mutations must fail CRC unless no-op.
            reseal(&mut w);
            match TensorDescV1::decode(&w) {
                Ok(d) => assert_eq!(d.encode().unwrap(), w),
                Err(_) => {}
            }
            assert!(raw_err.is_none() || raw_err == Some(ProtoError::BadCrc) || byte >= 44);
        }
    }
}

#[test]
fn rt_deterministic_mutation_all_frames_full_bit_sweep() {
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let mut frames = vec![
        Frame::Hello { nonce: [1; 16] },
        Frame::ReserveKv {
            meta: META,
            max_tokens: u32::MAX,
        },
        Frame::ForwardReq {
            meta: META,
            cut: sample_cut_topk(),
        },
        Frame::Cancel { meta: META },
        Frame::TrainRound {
            meta: META,
            parent_checkpoint_digest: [0xaa; 32],
            data_manifest_digest: [0xbb; 32],
            round_id: u64::MAX,
            hyperparams_digest: [0xcc; 32],
        },
        Frame::Error { code: u16::MAX },
    ];
    let mut minimal = sample_cut_topk();
    minimal.moe_expert_ids = None;
    minimal.moe_router_weights = None;
    minimal.draft_mask = None;
    frames.push(Frame::VerifyReq { meta: META, cut: minimal });
    for frame in &frames {
        let wire = frame.encode().unwrap();
        assert_eq!(Frame::decode(&wire, &quota).unwrap().encode().unwrap(), wire);
        // Flip each of 8 bits in every byte; accepted results must be canonical.
        for i in 0..wire.len() {
            for bit in 0..8 {
                let mut m = wire.clone();
                m[i] ^= 1 << bit;
                if let Ok(ok) = Frame::decode(&m, &quota) {
                    assert_eq!(ok.encode().unwrap(), m);
                }
                assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
            }
        }
    }
}

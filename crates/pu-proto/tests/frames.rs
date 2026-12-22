use pu_proto::{registry::TensorDescV1, DType::*, *};
use std::io::{self, Read};

const META: SessionMeta = SessionMeta {
    session_nonce: [0xab; 16],
    attempt_id: 0x1122_3344_5566_7788,
    generation: 7,
    stage_id: 3,
    seq_pos: 1023,
    deadline_ms: 4_500_000_000,
};

fn tensor(dtype: DType, shape: &[u32]) -> TensorCut {
    let bytes = dtype.expected_bytes(shape).unwrap();
    TensorCut {
        dtype,
        shape: shape.to_vec(),
        data: (0..bytes).map(|i| (i * 53 + 7) as u8).collect(),
    }
}

fn cut(dtype: DType, moe: bool) -> Cut {
    let positions: Vec<u8> = [1023i32, 1024, 1025, 48, 49, 50]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    let anchor = *blake3::hash(&positions).as_bytes();
    Cut {
        hidden_states: tensor(dtype, &[2, 3, 17]),
        position_ids: TensorCut {
            dtype: Int32,
            shape: vec![2, 3],
            data: positions,
        },
        moe_expert_ids: moe.then(|| tensor(Int32, &[2, 3, 2])),
        moe_router_weights: moe.then(|| tensor(FP32, &[2, 3, 2])),
        draft_mask: Some(tensor(if moe { Uint8 } else { Int32 }, &[2, 4])),
        kv_anchor: anchor,
        logits_out: Some(if moe {
            LogitsOut::TopK {
                indices: tensor(Int32, &[2, 1, 5]),
                values: tensor(BF16, &[2, 1, 5]),
            }
        } else {
            LogitsOut::Dense(tensor(FP32, &[2, 1, 257]))
        }),
    }
}

fn frames() -> [Frame; 10] {
    let meta = META;
    [
        Frame::Hello { nonce: [9; 16] },
        Frame::ReserveKv {
            meta,
            max_tokens: 131_072,
        },
        Frame::ForwardReq {
            meta,
            cut: cut(BF16, true),
        },
        Frame::ForwardResp {
            meta,
            cut: cut(Int8B32, false),
        },
        Frame::VerifyReq {
            meta,
            cut: cut(Int4B32, true),
        },
        Frame::VerifyResp {
            meta,
            cut: cut(Fp8B32, false),
        },
        Frame::Cancel { meta },
        Frame::TrainRound {
            meta,
            parent_checkpoint_digest: [1; 32],
            data_manifest_digest: [2; 32],
            round_id: 0xffeeddccbbaa9988,
            hyperparams_digest: [3; 32],
        },
        Frame::ShardFetch {
            shard_digest: [4; 32],
            offset: 1 << 40,
            data: vec![34; 79],
        },
        Frame::Error { code: 0x11 },
    ]
}

fn roundtrip(frame: &Frame) {
    let wire = frame.encode().unwrap();
    let len = wire.len() - 12;
    assert_eq!(&wire[..6], b"PU01\x01\x00");
    assert_eq!(&wire[6..8], &(frame.msg_type() as u16).to_le_bytes());
    assert_eq!(&wire[8..12], &(len as u32).to_le_bytes());
    let quota = SessionQuota::new(len);
    let received = Frame::decode(&wire, &quota).unwrap();
    assert!(&*received == frame);
    assert_eq!(received.encode().unwrap(), wire);
    assert_eq!(quota.remaining_bytes(), 0);
    assert_eq!(
        Frame::decode(&wire, &quota).err(),
        Some(ProtoError::QuotaExceeded)
    );
    drop(received);
    assert_eq!(quota.remaining_bytes(), len);
}

#[test]
fn pu01_all_messages_and_session_bindings() {
    for (index, frame) in frames().iter().enumerate() {
        let tag = (index + 1) as u16;
        assert_eq!(frame.msg_type() as u16, tag);
        if (2..=8).contains(&tag) {
            assert!(frame.session_meta() == Some(&META));
            assert_eq!(&frame.encode().unwrap()[12..54], &META.encode());
        } else {
            assert!(frame.session_meta().is_none());
        }
        roundtrip(frame);
    }
}

#[test]
fn dense_and_moe_forward_both_directions() {
    for dtype in [BF16, FP32, Int8B32, Int4B32, Fp8B32] {
        for moe in [false, true] {
            roundtrip(&Frame::ForwardReq {
                meta: META,
                cut: cut(dtype, moe),
            });
            roundtrip(&Frame::ForwardResp {
                meta: META,
                cut: cut(dtype, moe),
            });
        }
    }
    let mut minimal = cut(BF16, false);
    minimal.draft_mask = None;
    minimal.logits_out = None;
    roundtrip(&Frame::ForwardReq {
        meta: META,
        cut: minimal,
    });
}

struct Fragmented<'a> {
    bytes: &'a [u8],
    max_request: usize,
}

impl Read for Fragmented<'_> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.max_request = self.max_request.max(buf.len());
        let n = buf.len().min(11);
        self.bytes.read(&mut buf[..n])
    }
}

#[test]
fn fragmented_stream_bounds_reads_and_leaves_next_frame_intact() {
    let mut large = cut(FP32, true);
    large.hidden_states = tensor(FP32, &[2, 3, 8192]);
    let first = Frame::ForwardResp {
        meta: META,
        cut: large,
    };
    let second = Frame::ShardFetch {
        shard_digest: [9; 32],
        offset: 0,
        data: vec![4; 65_539],
    };
    let mut wire = first.encode().unwrap();
    wire.extend(second.encode().unwrap());
    let quota = SessionQuota::new(wire.len() - 24);
    let mut reader = Fragmented {
        bytes: &wire,
        max_request: 0,
    };
    let a = Frame::read_from(&mut reader, &quota).unwrap();
    let b = Frame::read_from(&mut reader, &quota).unwrap();
    assert!(*a == first && *b == second);
    assert_eq!(reader.max_request, 16 * 1024);
    assert!(reader.bytes.is_empty());
    assert_eq!(quota.remaining_bytes(), 0);
}

fn header_rejected(wire: &[u8], budget: usize, expected: ProtoError) {
    let quota = SessionQuota::new(budget);
    let mut stream = wire;
    assert_eq!(Frame::read_from(&mut stream, &quota).err(), Some(expected));
    assert_eq!(stream, &wire[12..], "decoder read past the header");
    assert_eq!(quota.remaining_bytes(), budget);
}

#[test]
fn s2_closed_header_and_per_type_limits_before_body() {
    let caps = [
        4096, 4096, 67_108_864, 67_108_864, 4_194_304, 4_194_304, 4096, 67_108_864, 67_108_864,
        4096,
    ];
    for (frame, cap) in frames().iter().zip(caps) {
        let mut wire = frame.encode().unwrap();
        assert_eq!(frame.msg_type().max_frame_bytes(), cap);
        header_rejected(&wire, wire.len() - 13, ProtoError::QuotaExceeded);
        for len in [cap as u32 + 1, u32::MAX] {
            wire[8..12].copy_from_slice(&len.to_le_bytes());
            header_rejected(&wire, usize::MAX, ProtoError::FrameTooLarge);
        }
    }
    for (index, value, expected) in [
        (0, 0, ProtoError::BadMagic),
        (4, 0, ProtoError::BadVersion),
        (5, 1, ProtoError::BadVersion),
        (6, 0, ProtoError::UnknownMsgType),
        (6, 11, ProtoError::UnknownMsgType),
        (7, 1, ProtoError::UnknownMsgType),
    ] {
        let mut wire = Frame::Hello { nonce: [0; 16] }.encode().unwrap();
        wire[index] = value;
        header_rejected(&wire, 0, expected);
    }
}

#[test]
fn s2_every_truncation_and_trailing_bytes_inside_and_outside_frame() {
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    for frame in frames() {
        let mut wire = frame.encode().unwrap();
        for end in 0..wire.len() {
            assert_eq!(
                Frame::decode(&wire[..end], &quota).err(),
                Some(ProtoError::UnexpectedEof)
            );
            assert_eq!(
                Frame::read_from(&mut &wire[..end], &quota).err(),
                Some(ProtoError::UnexpectedEof)
            );
        }
        wire.push(255);
        assert_eq!(
            Frame::decode(&wire, &quota).err(),
            Some(ProtoError::TrailingBytes)
        );
        let len = (wire.len() - 12) as u32;
        wire[8..12].copy_from_slice(&len.to_le_bytes());
        assert!(matches!(
            Frame::decode(&wire, &quota),
            Err(ProtoError::TrailingBytes | ProtoError::LengthMismatch)
        ));
        assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
    }
}

#[test]
fn s2_verify_budget_includes_metadata_and_descriptors() {
    let mut large = cut(FP32, false);
    large.hidden_states = TensorCut {
        dtype: FP32,
        shape: vec![1, 32, 32768],
        data: vec![0; MAX_VERIFY_FRAME_BYTES],
    };
    large.position_ids = tensor(Int32, &[1, 32]);
    large.draft_mask = None;
    large.logits_out = None;
    assert_eq!(
        Frame::VerifyReq {
            meta: META,
            cut: large
        }
        .encode(),
        Err(ProtoError::FrameTooLarge)
    );
}

#[test]
fn s2_reject_inconsistent_local_tensors() {
    let encode = |cut| Frame::ForwardReq { meta: META, cut }.encode();
    let mut invalid = cut(BF16, true);
    invalid.hidden_states.data.pop();
    assert_eq!(encode(invalid), Err(ProtoError::LengthMismatch));
    let mut invalid = cut(BF16, true);
    invalid.moe_expert_ids = None;
    assert_eq!(encode(invalid), Err(ProtoError::InvalidShape));
    let mut invalid = cut(BF16, true);
    invalid.moe_router_weights = Some(tensor(FP32, &[2, 3, 1]));
    assert_eq!(encode(invalid), Err(ProtoError::InvalidShape));
    let mut invalid = cut(BF16, true);
    invalid.logits_out = Some(LogitsOut::TopK {
        indices: tensor(Int32, &[2, 1, 5]),
        values: tensor(FP32, &[2, 5, 1]),
    });
    assert_eq!(encode(invalid), Err(ProtoError::InvalidShape));
    assert_eq!(encode(cut(FP16, false)), Err(ProtoError::InvalidDType));
}

const FLAGS: usize = 12 + 42;
const DESCRIPTORS: usize = FLAGS + 1 + 32;

#[test]
fn s2_invalid_descriptor_rejected_even_with_valid_crc() {
    let quota = SessionQuota::new(4096);
    for (offset, replacement, expected) in [
        (0, vec![0xff], ProtoError::InvalidDType),
        (1, vec![0], ProtoError::InvalidShape),
        (1, vec![5], ProtoError::InvalidShape),
        (4, vec![0; 4], ProtoError::InvalidShape),
        (
            4,
            65536u32.to_le_bytes().repeat(3),
            ProtoError::SizeOverflow,
        ),
        (16, vec![1], ProtoError::InvalidShape),
        (20, vec![1], ProtoError::InvalidFlags),
        (36, vec![0; 4], ProtoError::LengthMismatch),
    ] {
        let mut wire = frames()[2].encode().unwrap();
        let desc = &mut wire[DESCRIPTORS..][..48];
        desc[offset..offset + replacement.len()].copy_from_slice(&replacement);
        let crc = crc32c::crc32c(&desc[..44]);
        desc[44..].copy_from_slice(&crc.to_le_bytes());
        assert_eq!(Frame::decode(&wire, &quota).err(), Some(expected));
    }
}

#[test]
fn s2_check_all_roles_and_cross_tensor_shapes_before_first_data_byte() {
    let good = frames()[2].encode().unwrap();
    let quota = SessionQuota::new(good.len());
    let end = DESCRIPTORS + 7 * TensorDescV1::SIZE;
    for (slot, dtype, shape, expected) in [
        (0, FP16, &[2, 3, 17][..], ProtoError::InvalidDType),
        (0, BF16, &[2, 51], ProtoError::InvalidShape),
        (1, FP32, &[2, 3], ProtoError::InvalidDType),
        (1, Int32, &[3, 2], ProtoError::InvalidShape),
        (2, Int32, &[2, 2, 3], ProtoError::InvalidShape),
        (3, FP32, &[2, 3, 3], ProtoError::InvalidShape),
        (4, Uint8, &[4, 2], ProtoError::InvalidShape),
        (4, BF16, &[2, 4], ProtoError::InvalidDType),
        (5, FP32, &[2, 1, 5], ProtoError::InvalidDType),
        (6, BF16, &[2, 5, 1], ProtoError::InvalidShape),
        (6, Int32, &[2, 1, 5], ProtoError::InvalidDType),
    ] {
        let mut wire = good.clone();
        let desc = TensorDescV1::new(dtype, shape).unwrap().encode().unwrap();
        let start = DESCRIPTORS + slot * TensorDescV1::SIZE;
        wire[start..start + 48].copy_from_slice(&desc);
        let mut stream = &wire[..];
        assert_eq!(
            Frame::read_from(&mut stream, &quota).err().as_ref(),
            Some(&expected)
        );
        assert_eq!(stream, &wire[end..]);
        assert_eq!(Frame::decode(&wire, &quota).err(), Some(expected));
    }
    for bit in [8, 32, 64, 128] {
        let mut wire = good.clone();
        wire[FLAGS] |= bit;
        assert_eq!(
            Frame::decode(&wire, &quota).err(),
            Some(ProtoError::InvalidFlags)
        );
    }
}

#[test]
fn deterministic_mutation_and_random_input_smoke() {
    let quota = SessionQuota::new(MAX_LOGICAL_FRAME_BYTES);
    let exercise = |bytes: &[u8]| {
        if let Ok(received) = Frame::decode(bytes, &quota) {
            assert_eq!(
                received.encode().unwrap(),
                bytes,
                "noncanonical input accepted"
            );
        }
        assert_eq!(quota.remaining_bytes(), MAX_LOGICAL_FRAME_BYTES);
    };
    for frame in frames() {
        let mut bytes = frame.encode().unwrap();
        for i in 0..bytes.len() {
            bytes[i] ^= 1 << (i % 8);
            exercise(&bytes);
            exercise(&bytes[..i]);
            bytes[i] ^= 1 << (i % 8);
        }
    }
    let mut state = 0x56a2_3a13_u32;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        state
    };
    for _ in 0..2048 {
        let len = random() as usize % 1024;
        let mut bytes: Vec<_> = (0..len).map(|_| random() as u8).collect();
        exercise(&bytes);
        if len >= 12 {
            let header = FrameHeader {
                msg_type: MsgType::try_from(1 + (random() % 10) as u16).unwrap(),
                payload_len: (len - 12) as u32,
            };
            bytes[..12].copy_from_slice(&header.encode().unwrap());
            exercise(&bytes);
        }
    }
}

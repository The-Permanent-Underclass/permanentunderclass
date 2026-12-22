//! Red-team allocation probes. Kept in its own test binary because stats_alloc
//! counters are process-wide; only this file's single test measures them.
use pu_proto::{registry::TensorDescV1, *};
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};
use std::alloc::System;

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

const META: SessionMeta = SessionMeta {
    session_nonce: [0x42; 16],
    attempt_id: 7,
    generation: 1,
    stage_id: 0,
    seq_pos: 0,
    deadline_ms: 1000,
};

fn no_alloc_error(mut input: &[u8], budget: usize, expected: ProtoError) {
    let quota = SessionQuota::new(budget);
    let region = Region::new(GLOBAL);
    let got = Frame::read_from(&mut input, &quota).err();
    let stats = region.change();
    assert_eq!(got, Some(expected));
    assert_eq!(quota.remaining_bytes(), budget);
    assert_eq!(stats.allocations, 0, "allocated bytes={}", stats.bytes_allocated);
    assert_eq!(stats.reallocations, 0);
}

#[test]
fn rt_allocation_hostile_frames_zero_heap_before_failure() {
    // Build the deepest valid header+meta+descriptor prefix for a 63 MiB cut.
    let hidden = TensorDescV1::new(DType::BF16, &[1, 1, 63 * 1024 * 512]).unwrap();
    let pos = TensorDescV1::new(DType::Int32, &[1, 1]).unwrap();
    let mut payload_prefix = Vec::new();
    payload_prefix.extend_from_slice(&META.encode());
    payload_prefix.push(0); // no options
    payload_prefix.extend_from_slice(&[0; 32]); // kv_anchor
    payload_prefix.extend_from_slice(&hidden.encode().unwrap());
    payload_prefix.extend_from_slice(&pos.encode().unwrap());
    let total_data = (hidden.data_bytes + hidden.scale_bytes + pos.data_bytes) as usize;
    let payload_len = (payload_prefix.len() + total_data) as u32;
    let mut wire = FrameHeader {
        msg_type: MsgType::ForwardReq,
        payload_len,
    }
    .encode()
    .unwrap()
    .to_vec();
    wire.extend_from_slice(&payload_prefix);

    // 1) descriptors complete, zero data bytes: EOF while first chunk read, zero heap.
    no_alloc_error(&wire, MAX_LOGICAL_FRAME_BYTES, ProtoError::UnexpectedEof);
    // 2) only 10 bytes of the 63 MiB tensor.
    let mut ten = wire.clone();
    ten.extend_from_slice(&[0; 10]);
    no_alloc_error(&ten, MAX_LOGICAL_FRAME_BYTES, ProtoError::UnexpectedEof);
    // 3) quota one byte short: rejected before even descriptors touch output.
    no_alloc_error(&wire, payload_len as usize - 1, ProtoError::QuotaExceeded);
    // 4) body declares 1 byte less than descriptors require.
    let mut short = wire.clone();
    short[8..12].copy_from_slice(&(payload_len - 1).to_le_bytes());
    no_alloc_error(&short, MAX_LOGICAL_FRAME_BYTES, ProtoError::LengthMismatch);

    // 5) VerifyReq 4 MiB cap: over-cap header rejected with zero heap even if quota huge.
    let mut vh = FrameHeader {
        msg_type: MsgType::VerifyReq,
        payload_len: MAX_VERIFY_FRAME_BYTES as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    vh[8..12].copy_from_slice(&(MAX_VERIFY_FRAME_BYTES as u32 + 1).to_le_bytes());
    no_alloc_error(&vh, usize::MAX, ProtoError::FrameTooLarge);

    // 6) ShardFetch claims a body whose u32 len matches limit, but stream ends
    //    inside the first data chunk: read_data must not reserve up front.
    let mut shard = FrameHeader {
        msg_type: MsgType::ShardFetch,
        payload_len: (32 + 8 + 4 + 200_000) as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    shard.extend_from_slice(&[0xaa; 32]); // digest
    shard.extend_from_slice(&0u64.to_le_bytes()); // offset
    shard.extend_from_slice(&200_000u32.to_le_bytes()); // len matches body.limit
    shard.extend_from_slice(&[0xbb; 10]); // only 10 bytes arrive
    no_alloc_error(&shard, MAX_LOGICAL_FRAME_BYTES, ProtoError::UnexpectedEof);

    // 7) ShardFetch declared len disagrees with remaining body -> LengthMismatch
    //    before read_data allocation.
    let mut mismatch = FrameHeader {
        msg_type: MsgType::ShardFetch,
        payload_len: (32 + 8 + 4 + 100) as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    mismatch.extend_from_slice(&[0xaa; 32]);
    mismatch.extend_from_slice(&0u64.to_le_bytes());
    mismatch.extend_from_slice(&200u32.to_le_bytes()); // != remaining 100
    mismatch.extend_from_slice(&[0xbb; 100]);
    no_alloc_error(&mismatch, MAX_LOGICAL_FRAME_BYTES, ProtoError::LengthMismatch);

    // 8) Valid descriptors whose body CRC is corrupted after quota reserve:
    //    decode fails BadCrc with zero heap allocations.
    let small = TensorDescV1::new(DType::Int4B32, &[1, 1, 33]).unwrap();
    let small_pos = TensorDescV1::new(DType::Int32, &[1, 1]).unwrap();
    let mut body = Vec::new();
    body.extend_from_slice(&META.encode());
    body.push(0);
    body.extend_from_slice(&[0; 32]);
    let hstart = body.len();
    body.extend_from_slice(&small.encode().unwrap());
    body.extend_from_slice(&small_pos.encode().unwrap());
    body.resize(
        body.len() + (small.data_bytes + small.scale_bytes + small_pos.data_bytes) as usize,
        0,
    );
    let mut crc_frame = FrameHeader {
        msg_type: MsgType::ForwardReq,
        payload_len: body.len() as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    let hstart = 12 + hstart;
    body[hstart + 44] ^= 0xff;
    crc_frame.extend_from_slice(&body);
    no_alloc_error(&crc_frame, MAX_LOGICAL_FRAME_BYTES, ProtoError::BadCrc);

    // 9) Schema-invalid descriptor (weights without experts) rejects before data read.
    let hidden_ok = TensorDescV1::new(DType::BF16, &[1, 1, 4]).unwrap();
    let pos_ok = TensorDescV1::new(DType::Int32, &[1, 1]).unwrap();
    let weights = TensorDescV1::new(DType::FP32, &[1, 1, 2]).unwrap();
    let mut schema_body = Vec::new();
    schema_body.extend_from_slice(&META.encode());
    schema_body.push(2); // WEIGHTS without EXPERTS
    schema_body.extend_from_slice(&[0; 32]);
    schema_body.extend_from_slice(&hidden_ok.encode().unwrap());
    schema_body.extend_from_slice(&pos_ok.encode().unwrap());
    schema_body.extend_from_slice(&weights.encode().unwrap());
    // No data bytes at all; schema validation runs before the length check.
    let mut schema_wire = FrameHeader {
        msg_type: MsgType::ForwardReq,
        payload_len: schema_body.len() as u32,
    }
    .encode()
    .unwrap()
    .to_vec();
    schema_wire.extend_from_slice(&schema_body);
    no_alloc_error(&schema_wire, MAX_LOGICAL_FRAME_BYTES, ProtoError::InvalidShape);

}

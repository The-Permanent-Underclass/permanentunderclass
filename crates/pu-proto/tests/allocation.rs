//! Keep a single test in this executable: the allocation counters are process-wide.
use pu_proto::{registry::TensorDescV1, *};
use stats_alloc::{Region, StatsAlloc, INSTRUMENTED_SYSTEM};
use std::alloc::System;

#[global_allocator]
static GLOBAL: &StatsAlloc<System> = &INSTRUMENTED_SYSTEM;

fn rejects_without_allocating(mut input: &[u8], budget: usize, error: ProtoError) {
    let quota = SessionQuota::new(budget);
    let region = Region::new(GLOBAL);
    let rejected = Frame::read_from(&mut input, &quota).err();
    let stats = region.change();
    assert_eq!(rejected, Some(error));
    assert_eq!(quota.remaining_bytes(), budget);
    assert_eq!(stats.allocations, 0);
    assert_eq!(stats.reallocations, 0);
}

#[test]
fn s2_no_preallocation_for_untrusted_lengths_or_partial_first_chunk() {
    const MAX: usize = MAX_LOGICAL_FRAME_BYTES;
    let header = FrameHeader {
        msg_type: MsgType::ForwardReq,
        payload_len: MAX as u32,
    };
    let mut input = header.encode().unwrap().to_vec();
    rejects_without_allocating(&input[..10], MAX, ProtoError::UnexpectedEof);
    rejects_without_allocating(&input, MAX - 1, ProtoError::QuotaExceeded);
    input.resize(32, 0);
    rejects_without_allocating(&input, MAX, ProtoError::UnexpectedEof);

    // Get as far as an actual 63 MiB tensor with valid descriptors. The peer
    // supplies just 10 bytes of the first chunk. No tensor Vec should grow.
    input.resize(12 + 42 + 33, 0);
    let hidden = TensorDescV1::new(DType::BF16, &[1, 1, 63 * 1024 * 512]).unwrap();
    let positions = TensorDescV1::new(DType::Int32, &[1, 1]).unwrap();
    input.extend_from_slice(&hidden.encode().unwrap());
    input.extend_from_slice(&positions.encode().unwrap());
    let len = input.len() as u32 - 12 + hidden.data_bytes + positions.data_bytes;
    input[8..12].copy_from_slice(&len.to_le_bytes());
    input.extend_from_slice(&[0; 10]);
    rejects_without_allocating(&input, MAX, ProtoError::UnexpectedEof);

    input[8..12].copy_from_slice(&(len - 1).to_le_bytes());
    rejects_without_allocating(&input, MAX, ProtoError::LengthMismatch);
    for len in [(MAX + 1) as u32, u32::MAX] {
        input[8..12].copy_from_slice(&len.to_le_bytes());
        rejects_without_allocating(&input, usize::MAX, ProtoError::FrameTooLarge);
    }
}

use pu_shards::binary_manifest::{
    MANIFEST_BINARY_VERSION_V1, MODEL_FLAG_HAS_MLA, MODEL_FLAG_IS_MOE, NONE_U16,
};
use pu_shards::{
    compute_merkle_root, hash_chunk_leaf, hash_internal_node, proof_for_chunk, validate_chunk_size,
    verify_chunk_proof, ModelManifestV1, ShardError, ShardKind, ShardManifestV1,
    StreamingChunkHasher, StreamingMerkleRoot, DEFAULT_CHUNK_SIZE, MAX_CHUNK_SIZE,
    MAX_SAFETENSORS_HEADER_BYTES, MODEL_MANIFEST_V1_BYTES, SHARD_MANIFEST_V1_BYTES,
};

#[test]
fn merkle_proofs_pass_and_reject_tampering_across_all_tree_shapes() {
    for n_chunks in [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17] {
        let chunks: Vec<Vec<u8>> = (0..n_chunks)
            .map(|i| vec![(i as u8).wrapping_mul(37).wrapping_add(11); 64 + (i as usize % 13)])
            .collect();
        let leaves: Vec<[u8; 32]> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| hash_chunk_leaf(i as u32, c))
            .collect();

        let root = compute_merkle_root(&leaves).unwrap();

        for i in 0..n_chunks {
            let proof = proof_for_chunk(&leaves, i).unwrap();
            verify_chunk_proof(&chunks[i as usize], &proof, &root).unwrap();

            // 1-bit flip in chunk payload must fail.
            let mut bad_chunk = chunks[i as usize].clone();
            bad_chunk[0] ^= 0x80;
            assert!(verify_chunk_proof(&bad_chunk, &proof, &root).is_err());

            // Wrong chunk_index with same bytes must fail.
            if n_chunks > 1 {
                let mut wrong_idx_proof = proof.clone();
                wrong_idx_proof.chunk_index = (i + 1) % n_chunks;
                assert!(verify_chunk_proof(&chunks[i as usize], &wrong_idx_proof, &root).is_err());
            }

            // Wrong total_chunks changing tree height must fail.
            let mut wrong_depth_proof = proof.clone();
            wrong_depth_proof.total_chunks = n_chunks * 2 + 1;
            assert!(verify_chunk_proof(&chunks[i as usize], &wrong_depth_proof, &root).is_err());

            // For an unpaired rightmost leaf, incrementing total_chunks requires a missing sibling.
            if n_chunks % 2 == 1 && i == n_chunks - 1 {
                let mut wrong_parity_proof = proof.clone();
                wrong_parity_proof.total_chunks = n_chunks + 1;
                assert!(
                    verify_chunk_proof(&chunks[i as usize], &wrong_parity_proof, &root).is_err()
                );
            }

            // Flip 1 bit in any sibling must fail.
            if !proof.siblings.is_empty() {
                let mut bad_sibling_proof = proof.clone();
                bad_sibling_proof.siblings[0][0] ^= 0x01;
                assert!(
                    verify_chunk_proof(&chunks[i as usize], &bad_sibling_proof, &root).is_err()
                );

                // Truncated sibling list must fail.
                let mut truncated = proof.clone();
                truncated.siblings.pop();
                assert!(verify_chunk_proof(&chunks[i as usize], &truncated, &root).is_err());
            }

            // Extra trailing sibling must fail.
            let mut extra = proof.clone();
            extra.siblings.push([0xAA; 32]);
            assert!(verify_chunk_proof(&chunks[i as usize], &extra, &root).is_err());
        }
    }
}

#[test]
fn streaming_chunk_hasher_matches_direct_chunking_on_exact_and_partial_boundaries() {
    let chunk_size = 128u32;
    for total_len in [1usize, 127, 128, 129, 256, 300, 1024] {
        let data: Vec<u8> = (0..total_len)
            .map(|i| (i.wrapping_mul(19) & 0xFF) as u8)
            .collect();
        let mut streamer = StreamingChunkHasher::new(chunk_size).unwrap();
        // Feed in irregular small slices to stress boundary splitting.
        let mut pos = 0;
        let mut step = 7;
        while pos < data.len() {
            let end = (pos + step).min(data.len());
            streamer.update(&data[pos..end]).unwrap();
            pos = end;
            step = (step * 3) % 97 + 1;
        }
        let (streamed_len, streamed_leaves, streamed_root) = streamer.finalize().unwrap();
        assert_eq!(streamed_len, total_len as u64);

        let expected_leaves: Vec<[u8; 32]> = data
            .chunks(chunk_size as usize)
            .enumerate()
            .map(|(i, c)| hash_chunk_leaf(i as u32, c))
            .collect();
        let expected_root = compute_merkle_root(&expected_leaves).unwrap();
        assert_eq!(streamed_leaves, expected_leaves);
        assert_eq!(streamed_root, expected_root);
    }
}

#[test]
fn chunk_size_bounds_enforced() {
    assert!(matches!(
        validate_chunk_size(0),
        Err(ShardError::InvalidChunkSize { chunk_size: 0, .. })
    ));
    assert!(matches!(
        validate_chunk_size(MAX_CHUNK_SIZE + 1),
        Err(ShardError::InvalidChunkSize { .. })
    ));
    assert_eq!(validate_chunk_size(1).unwrap(), 1);
    assert_eq!(
        validate_chunk_size(DEFAULT_CHUNK_SIZE).unwrap(),
        DEFAULT_CHUNK_SIZE
    );
    assert_eq!(validate_chunk_size(MAX_CHUNK_SIZE).unwrap(), MAX_CHUNK_SIZE);
}

#[test]
fn model_manifest_v1_exact_176_byte_roundtrip_and_negative_checks() {
    assert_eq!(MODEL_MANIFEST_V1_BYTES, 176);

    let m = ModelManifestV1 {
        version: MANIFEST_BINARY_VERSION_V1,
        arch_id: 4,
        dtype_id: 2,
        flags: MODEL_FLAG_IS_MOE | MODEL_FLAG_HAS_MLA,
        num_layers: 61,
        hidden_size: 7168,
        vocab_size: 129_280,
        num_kv_heads: 128,
        head_dim: 128,
        num_routed_experts: 256,
        num_experts_per_tok: 8,
        first_k_dense_replace: 3,
        chunk_size: DEFAULT_CHUNK_SIZE,
        shard_count: 16,
        kv_bytes_per_token_per_layer: 1152,
        total_model_bytes: 671_000_000_000,
        model_id_hash: [0x11; 32],
        config_digest: [0x22; 32],
        shards_root: [0x33; 32],
    };

    let packed = m.pack().unwrap();
    assert_eq!(packed.len(), 176);
    assert_eq!(&packed[0..4], b"PUM1");
    assert_eq!(u32::from_le_bytes(packed[12..16].try_into().unwrap()), 61);
    assert_eq!(
        u64::from_le_bytes(packed[56..64].try_into().unwrap()),
        671_000_000_000
    );
    assert_eq!(ModelManifestV1::unpack(&packed).unwrap(), m);

    // Wrong length
    assert!(ModelManifestV1::unpack(&packed[..175]).is_err());
    let mut over = packed.to_vec();
    over.push(0);
    assert!(ModelManifestV1::unpack(&over).is_err());

    // Bad magic
    let mut bad_magic = packed;
    bad_magic[0] = b'X';
    assert!(ModelManifestV1::unpack(&bad_magic).is_err());

    // Unsupported version
    let mut bad_ver = packed;
    bad_ver[4..6].copy_from_slice(&2u16.to_le_bytes());
    assert!(ModelManifestV1::unpack(&bad_ver).is_err());

    // Unknown flag bit
    let mut bad_flags = packed;
    bad_flags[10..12].copy_from_slice(&0x8000u16.to_le_bytes());
    assert!(ModelManifestV1::unpack(&bad_flags).is_err());

    // Non-zero reserved byte
    let mut bad_res = packed;
    bad_res[175] = 1;
    assert!(ModelManifestV1::unpack(&bad_res).is_err());
}

#[test]
fn shard_manifest_v1_exact_160_byte_roundtrip_and_negative_checks() {
    assert_eq!(SHARD_MANIFEST_V1_BYTES, 160);

    let s = ShardManifestV1 {
        version: MANIFEST_BINARY_VERSION_V1,
        kind: ShardKind::LayerRange,
        layer_start: 0,
        layer_end: 8,
        expert_id: NONE_U16,
        flags: 0,
        chunk_size: DEFAULT_CHUNK_SIZE,
        n_chunks: 5,
        total_bytes: 4 * u64::from(DEFAULT_CHUNK_SIZE) + 42,
        model_id_hash: [0xAA; 32],
        shard_id_hash: [0xBB; 32],
        chunk_root: [0xCC; 32],
        tensor_list_digest: [0xDD; 32],
    };

    let packed = s.pack().unwrap();
    assert_eq!(packed.len(), 160);
    assert_eq!(&packed[0..4], b"PUS1");
    assert_eq!(ShardManifestV1::unpack(&packed).unwrap(), s);

    // Wrong length
    assert!(ShardManifestV1::unpack(&packed[..159]).is_err());
    let mut over = packed.to_vec();
    over.push(0);
    assert!(ShardManifestV1::unpack(&over).is_err());

    // Bad magic
    let mut bad_magic = packed;
    bad_magic[3] = b'9';
    assert!(ShardManifestV1::unpack(&bad_magic).is_err());

    // Unknown ShardKind discriminant
    let mut bad_kind = packed;
    bad_kind[6..8].copy_from_slice(&99u16.to_le_bytes());
    assert!(ShardManifestV1::unpack(&bad_kind).is_err());

    // Mismatched n_chunks vs total_bytes
    let mut bad_chunks = packed;
    bad_chunks[20..24].copy_from_slice(&4u32.to_le_bytes());
    assert!(ShardManifestV1::unpack(&bad_chunks).is_err());

    // Invalid layer range (start >= end)
    let mut bad_range = packed;
    bad_range[8..10].copy_from_slice(&8u16.to_le_bytes());
    bad_range[10..12].copy_from_slice(&8u16.to_le_bytes());
    assert!(ShardManifestV1::unpack(&bad_range).is_err());
}

#[test]
fn streaming_merkle_root_matches_level_by_level_tree_for_all_sizes_1_to_100() {
    assert_eq!(MAX_SAFETENSORS_HEADER_BYTES, 100_000_000);

    fn reference_level_root(leaves: &[[u8; 32]]) -> [u8; 32] {
        let mut level = leaves.to_vec();
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            let mut i = 0;
            while i < level.len() {
                if i + 1 < level.len() {
                    next.push(hash_internal_node(&level[i], &level[i + 1]));
                } else {
                    next.push(level[i]);
                }
                i += 2;
            }
            level = next;
        }
        level[0]
    }

    for n in 1..=100u32 {
        let leaves: Vec<[u8; 32]> = (0..n)
            .map(|i| hash_chunk_leaf(i, &i.to_le_bytes()))
            .collect();
        let expected = reference_level_root(&leaves);

        let mut streaming = StreamingMerkleRoot::new();
        for &leaf in &leaves {
            streaming.push_leaf(leaf).unwrap();
        }
        assert_eq!(streaming.leaf_count(), u64::from(n));
        assert_eq!(streaming.finalize().unwrap(), expected);
        assert_eq!(compute_merkle_root(&leaves).unwrap(), expected);
    }
}

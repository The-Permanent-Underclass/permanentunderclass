//! `pu-shards`: BLAKE3 content-addressed `safetensors` shard splitter, verifier, and reassembler.
//!
//! Enforces `INV-2` (content-addressed peer-verifiable shards), `INV-7` (host-safe atomic
//! staging & path hygiene), and `S2` (bounded header validation, 1-bit flip detection,
//! exact tensor completeness, and zero path traversal / symlink escapes).

pub mod binary_manifest;
pub mod classify;
pub mod config;
pub mod error;
pub(crate) mod json_bounds;
pub mod manifest;
pub mod merkle;
pub mod path_safety;
pub mod reassembler;
pub mod safetensors_io;
pub mod splitter;
pub mod verifier;

pub use binary_manifest::{
    ModelManifestV1, ShardKind, ShardManifestV1, MAX_MODEL_LAYERS, MODEL_MANIFEST_V1_BYTES,
    SHARD_MANIFEST_V1_BYTES,
};
pub use classify::{
    classify_tensor, parse_layer_ranges, validate_layer_ranges, LayerRange, LayerTensorRole,
    SharedBoundaryKind, TensorPlacement,
};
pub use config::{
    HfModelConfig, MAX_CONFIG_ARCHITECTURES, MAX_CONFIG_ARCHITECTURES_BYTES,
    MAX_CONFIG_STRING_BYTES,
};
pub use error::{Result, ShardError};
pub use json_bounds::{MAX_JSON_DEPTH, MAX_METADATA_KEY_BYTES, MAX_METADATA_VALUE_BYTES};
pub use manifest::{
    ExpectedTensor, LayerByteBreakdown, ModelManifest, ShardEntry, SharedTensorsSummary,
    MAX_MANIFEST_EXPANDED_BYTES, MAX_MANIFEST_JSON_BYTES, MAX_MANIFEST_STRING_BYTES, MAX_SHARDS,
};
pub use merkle::{
    compute_merkle_root, decode_chunks_index, encode_chunks_index, hash_chunk_leaf,
    hash_internal_node, proof_for_chunk, validate_chunk_size, verify_chunk_proof, ChunkMerkleProof,
    StreamingChunkHasher, StreamingMerkleRoot, StreamingShardOutput, StreamingShardWriter,
    DEFAULT_CHUNK_SIZE, MAX_CHUNK_SIZE,
};
pub use path_safety::{
    check_no_symlinks, validate_safe_rel_path, MAX_PATH_COMPONENT_BYTES, MAX_REL_PATH_BYTES,
    MAX_REL_PATH_DEPTH,
};
pub use reassembler::{reassemble_model, ReassembleReport};
pub use safetensors_io::{
    parse_safetensors_header, write_safetensors_from_slices, SafetensorsHeader, TensorDescriptor,
    TensorDtype, MAX_DISCARDED_METADATA_KEY_BYTES, MAX_METADATA_ENTRIES,
    MAX_METADATA_EXPANDED_BYTES, MAX_SAFETENSORS_HEADER_BYTES, MAX_TENSOR_NAME_BYTES,
    MAX_TENSOR_RANK, MAX_TOTAL_TENSORS, MAX_WEIGHT_MAP_EXPANDED_BYTES,
};
pub use splitter::{
    split_model, SplitOptions, MAX_CONFIG_JSON_BYTES, MAX_CUMULATIVE_DESCRIPTOR_BYTES,
    MAX_INDEX_JSON_BYTES,
};
pub use verifier::{
    load_manifest_file, verify_manifest_dir, verify_manifest_file, verify_shard_entry,
    verify_stage_range, VerificationReport,
};

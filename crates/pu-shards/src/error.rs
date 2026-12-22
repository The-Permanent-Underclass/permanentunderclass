use std::path::PathBuf;
use thiserror::Error;

/// All errors produced by `pu-shards`.
#[derive(Debug, Error)]
pub enum ShardError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse/serialize error ({context}): {source}")]
    Json {
        context: String,
        #[source]
        source: serde_json::Error,
    },

    #[error("invalid safetensors header: {0}")]
    InvalidSafetensorsHeader(String),

    #[error("safetensors header size {size} exceeds maximum allowed {max} bytes")]
    HeaderTooLarge { size: u64, max: u64 },

    #[error("file '{path}' size {size} exceeds maximum allowed {max} bytes")]
    FileTooLarge { path: PathBuf, size: u64, max: u64 },

    #[error("memory allocation of {requested_bytes} bytes failed ({context})")]
    MemoryLimitExceeded {
        requested_bytes: u64,
        // Reporting a failed reservation must never allocate.
        context: &'static str,
    },

    #[error("refusing to clobber existing immutable path '{0}'")]
    AlreadyExists(PathBuf),

    #[error("payload integrity mismatch for shard '{shard_id}' tensor '{tensor}': expected {expected}, got {actual}")]
    PayloadIntegrityMismatch {
        shard_id: String,
        tensor: String,
        expected: String,
        actual: String,
    },

    #[error("invalid tensor bounds for '{tensor}': offsets [{start}, {end}) outside data length {data_len}")]
    InvalidTensorBounds {
        tensor: String,
        start: u64,
        end: u64,
        data_len: u64,
    },

    #[error("overlapping or non-contiguous tensor data between '{tensor_a}' and '{tensor_b}'")]
    OverlappingTensorData { tensor_a: String, tensor_b: String },

    #[error("tensor '{tensor}' byte length mismatch: expected {expected} from dtype*shape, got {actual}")]
    TensorByteLengthMismatch {
        tensor: String,
        expected: u64,
        actual: u64,
    },

    #[error("tensor '{tensor}' rank {rank} exceeds maximum allowed {max}")]
    TensorRankTooLarge {
        tensor: String,
        rank: usize,
        max: usize,
    },

    #[error("unknown safetensors dtype '{0}'")]
    UnknownDtype(String),

    #[error("arithmetic overflow while computing {0}")]
    ArithmeticOverflow(&'static str),

    #[error("invalid layer ranges: {0}")]
    InvalidLayerRanges(String),

    #[error("unclassified tensor '{0}': cannot assign to shared boundary or layer range")]
    UnclassifiedTensor(String),

    #[error("duplicate tensor '{0}' across input or output shards")]
    DuplicateTensor(String),

    #[error("tensor '{tensor}' references layer {layer}, but model has only {num_layers} layers")]
    LayerOutOfRange {
        tensor: String,
        layer: u32,
        num_layers: u32,
    },

    #[error("invalid chunk size {chunk_size}: must be in 1..={max}")]
    InvalidChunkSize { chunk_size: u32, max: u32 },

    #[error("unsafe relative path '{path}': {reason}")]
    UnsafePath { path: String, reason: String },

    #[error("duplicate shard path '{0}' in manifest")]
    DuplicateShardPath(String),

    #[error("symlink not allowed at '{0}'")]
    SymlinkNotAllowed(PathBuf),

    #[error("non-regular file at '{0}'")]
    NotARegularFile(PathBuf),

    #[error("file size mismatch for '{path}': expected {expected} bytes, found {actual} bytes")]
    FileSizeMismatch {
        path: PathBuf,
        expected: u64,
        actual: u64,
    },

    #[error("chunks index size mismatch for '{path}': expected {expected_bytes} bytes, found {actual_bytes} bytes")]
    ChunksIndexMismatch {
        path: PathBuf,
        expected_bytes: u64,
        actual_bytes: u64,
    },

    #[error("chunk hash mismatch for shard '{shard_id}' chunk {chunk_index}: expected {expected}, got {actual}")]
    ChunkHashMismatch {
        shard_id: String,
        chunk_index: u32,
        expected: String,
        actual: String,
    },

    #[error("Merkle root mismatch for shard '{shard_id}': expected {expected}, got {actual}")]
    MerkleRootMismatch {
        shard_id: String,
        expected: String,
        actual: String,
    },

    #[error("invalid Merkle proof for chunk {chunk_index}: {reason}")]
    InvalidMerkleProof { chunk_index: u32, reason: String },

    #[error("tensor completeness mismatch in shard '{shard_id}': {details}")]
    TensorListMismatch { shard_id: String, details: String },

    #[error("manifest validation failed: {0}")]
    ManifestValidation(String),

    #[error("binary manifest codec error: {0}")]
    BinaryCodec(String),

    #[error("stage range [{start}, {end}) not found in manifest")]
    StageRangeNotFound { start: u32, end: u32 },

    #[error("invalid model config: {0}")]
    InvalidConfig(String),

    #[error("unsupported platform for fail-closed operation: {0}")]
    UnsupportedPlatform(String),
}

impl ShardError {
    pub(crate) fn io(path: impl Into<PathBuf>, source: std::io::Error) -> Self {
        Self::Io {
            path: path.into(),
            source,
        }
    }

    pub(crate) fn json(context: impl Into<String>, source: serde_json::Error) -> Self {
        Self::Json {
            context: context.into(),
            source,
        }
    }
}

pub type Result<T> = std::result::Result<T, ShardError>;

use crate::error::{Result, ShardError};
use crate::manifest::MAX_SHARDS;
use crate::merkle::validate_chunk_size;
use crate::safetensors_io::TensorDtype;

/// Exact encoded byte size of `ModelManifestV1` per R07/R23 (`ARCHITECTURE.md §3.1`).
pub const MODEL_MANIFEST_V1_BYTES: usize = 176;

/// Exact encoded byte size of `ShardManifestV1` per R07/R23 (`ARCHITECTURE.md §3.1`).
pub const SHARD_MANIFEST_V1_BYTES: usize = 160;

/// Fixed magic header for `ModelManifestV1`.
pub const MODEL_MANIFEST_V1_MAGIC: [u8; 4] = *b"PUM1";

/// Fixed magic header for `ShardManifestV1`.
pub const SHARD_MANIFEST_V1_MAGIC: [u8; 4] = *b"PUS1";

/// Binary manifest format version 1.
pub const MANIFEST_BINARY_VERSION_V1: u16 = 1;

/// Sentinel value in `ShardManifestV1` indicating "not applicable" for `u16` fields
/// (`layer_start`, `layer_end`, `expert_id`).
pub const NONE_U16: u16 = u16::MAX;

/// Maximum supported transformer layer count representable in `ShardManifestV1`
/// (`layer_end` is `u16` with `0xFFFF` reserved for `NONE_U16`).
pub const MAX_MODEL_LAYERS: u32 = (NONE_U16 - 1) as u32;

/// Maximum number of routed experts selected per token.
pub const MAX_TOP_K: u32 = 32;

/// Bit flags for `ModelManifestV1::flags` (V1 wire contract).
pub const MODEL_FLAG_IS_MOE: u16 = 1 << 0;
pub const MODEL_FLAG_HAS_MLA: u16 = 1 << 1;
pub const MODEL_FLAG_TIED_EMBEDDINGS: u16 = 1 << 2;
const MODEL_FLAGS_KNOWN_MASK: u16 =
    MODEL_FLAG_IS_MOE | MODEL_FLAG_HAS_MLA | MODEL_FLAG_TIED_EMBEDDINGS;

/// Shard role discriminant matching `ShardKind` (V1 wire contract: `0..=7`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize)]
#[repr(u16)]
pub enum ShardKind {
    LayerRange = 0,
    Embed = 1,
    Norm = 2,
    LmHead = 3,
    RoutedExpert = 4,
    SharedExpert = 5,
    Attn = 6,
    DenseMlp = 7,
}

// The JSON schema uses scalar strings, not Serde's externally tagged objects.
impl<'de> serde::Deserialize<'de> for ShardKind {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        let value = crate::safetensors_io::deserialize_bounded_string::<D, 12>(deserializer)?;
        match value.as_str() {
            "LayerRange" => Ok(Self::LayerRange),
            "Embed" => Ok(Self::Embed),
            "Norm" => Ok(Self::Norm),
            "LmHead" => Ok(Self::LmHead),
            "RoutedExpert" => Ok(Self::RoutedExpert),
            "SharedExpert" => Ok(Self::SharedExpert),
            "Attn" => Ok(Self::Attn),
            "DenseMlp" => Ok(Self::DenseMlp),
            _ => Err(serde::de::Error::custom("unknown shard kind")),
        }
    }
}

impl ShardKind {
    pub const fn to_u16(self) -> u16 {
        self as u16
    }

    pub const fn from_u16(v: u16) -> Option<Self> {
        match v {
            0 => Some(Self::LayerRange),
            1 => Some(Self::Embed),
            2 => Some(Self::Norm),
            3 => Some(Self::LmHead),
            4 => Some(Self::RoutedExpert),
            5 => Some(Self::SharedExpert),
            6 => Some(Self::Attn),
            7 => Some(Self::DenseMlp),
            _ => None,
        }
    }
}

/// Fixed-width `176 B` little-endian model manifest header (`R07`/`R23`).
///
/// Layout (176 bytes total):
/// - `[0..4]`    `magic` (`b"PUM1"`)
/// - `[4..6]`    `version` (`u16`, `1`)
/// - `[6..8]`    `arch_id` (`u16`)
/// - `[8..10]`   `dtype_id` (`u16`)
/// - `[10..12]`  `flags` (`u16`: bit0=is_moe, bit1=has_mla, bit2=tied_embeddings)
/// - `[12..16]`  `num_layers` (`u32`)
/// - `[16..20]`  `hidden_size` (`u32`)
/// - `[20..24]`  `vocab_size` (`u32`)
/// - `[24..28]`  `num_kv_heads` (`u32`)
/// - `[28..32]`  `head_dim` (`u32`)
/// - `[32..36]`  `num_routed_experts` (`u32`)
/// - `[36..40]`  `num_experts_per_tok` (`u32`)
/// - `[40..44]`  `first_k_dense_replace` (`u32`)
/// - `[44..48]`  `chunk_size` (`u32`)
/// - `[48..52]`  `shard_count` (`u32`)
/// - `[52..56]`  `kv_bytes_per_token_per_layer` (`u32`)
/// - `[56..64]`  `total_model_bytes` (`u64`)
/// - `[64..96]`  `model_id_hash` (`[u8; 32]`, BLAKE3 of `model_id`)
/// - `[96..128]` `config_digest` (`[u8; 32]`, BLAKE3 of `config.json`)
/// - `[128..160]` `shards_root` (`[u8; 32]`, BLAKE3 Merkle root over shard roots)
/// - `[160..176]` `reserved` (`[u8; 16]`, zeroed in v1)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelManifestV1 {
    pub version: u16,
    pub arch_id: u16,
    pub dtype_id: u16,
    pub flags: u16,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub num_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub first_k_dense_replace: u32,
    pub chunk_size: u32,
    pub shard_count: u32,
    pub kv_bytes_per_token_per_layer: u32,
    pub total_model_bytes: u64,
    pub model_id_hash: [u8; 32],
    pub config_digest: [u8; 32],
    pub shards_root: [u8; 32],
}

impl ModelManifestV1 {
    /// Validate invariants before packing or after unpacking (enforcing the same dtype,
    /// capacity, and structural consistency rules as JSON `ModelManifest::validate`).
    pub fn validate(&self) -> Result<()> {
        if self.version != MANIFEST_BINARY_VERSION_V1 {
            return Err(ShardError::BinaryCodec(format!(
                "unsupported ModelManifestV1 version {}",
                self.version
            )));
        }
        if (self.flags & !MODEL_FLAGS_KNOWN_MASK) != 0 {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 contains unknown flags 0x{:04x}",
                self.flags
            )));
        }
        let parsed_dtype = TensorDtype::from_code(self.dtype_id).ok_or_else(|| {
            ShardError::BinaryCodec(format!(
                "ModelManifestV1 unknown dtype_id {}",
                self.dtype_id
            ))
        })?;
        if self.num_layers == 0 || self.num_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 num_layers {} must be in 1..={MAX_MODEL_LAYERS}",
                self.num_layers
            )));
        }
        if self.hidden_size == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 hidden_size must be > 0".to_string(),
            ));
        }
        if self.vocab_size == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 vocab_size must be > 0".to_string(),
            ));
        }
        if self.first_k_dense_replace > self.num_layers {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 first_k_dense_replace ({}) exceeds num_layers ({})",
                self.first_k_dense_replace, self.num_layers
            )));
        }
        if self.num_routed_experts > 0 && (self.flags & MODEL_FLAG_IS_MOE) == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 declares num_routed_experts > 0 without MODEL_FLAG_IS_MOE"
                    .to_string(),
            ));
        }
        if self.num_experts_per_tok > 0 && (self.flags & MODEL_FLAG_IS_MOE) == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 declares num_experts_per_tok > 0 without MODEL_FLAG_IS_MOE"
                    .to_string(),
            ));
        }
        if self.num_experts_per_tok > MAX_TOP_K {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 num_experts_per_tok exceeds {MAX_TOP_K}"
            )));
        }
        if self.num_routed_experts > 0 && self.num_experts_per_tok > self.num_routed_experts {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 num_experts_per_tok ({}) exceeds num_routed_experts ({})",
                self.num_experts_per_tok, self.num_routed_experts
            )));
        }
        if (self.flags & MODEL_FLAG_IS_MOE) != 0 && self.first_k_dense_replace == self.num_layers {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 marks all {} layers dense via first_k_dense_replace despite MODEL_FLAG_IS_MOE",
                self.num_layers
            )));
        }
        if self.shard_count == 0 || self.shard_count > MAX_SHARDS as u32 {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 shard_count {} must be in 1..={MAX_SHARDS}",
                self.shard_count
            )));
        }
        if self.total_model_bytes == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 total_model_bytes must be > 0".to_string(),
            ));
        }
        if self.kv_bytes_per_token_per_layer == 0 {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 kv_bytes_per_token_per_layer must be > 0".to_string(),
            ));
        }
        if (self.flags & MODEL_FLAG_HAS_MLA) == 0 {
            if self.num_kv_heads == 0 {
                return Err(ShardError::BinaryCodec(
                    "ModelManifestV1 num_kv_heads must be > 0 for non-MLA models".to_string(),
                ));
            }
            if self.head_dim == 0 {
                return Err(ShardError::BinaryCodec(
                    "ModelManifestV1 head_dim must be > 0 for non-MLA models".to_string(),
                ));
            }
            let expected_kv_bits = 2u64
                .checked_mul(u64::from(self.num_kv_heads))
                .and_then(|v| v.checked_mul(u64::from(self.head_dim)))
                .and_then(|v| v.checked_mul(parsed_dtype.bit_size()))
                .ok_or(ShardError::ArithmeticOverflow(
                    "ModelManifestV1 non-MLA kv_bytes_per_token_per_layer",
                ))?;
            if !expected_kv_bits.is_multiple_of(8) {
                return Err(ShardError::BinaryCodec(format!(
                    "ModelManifestV1 non-MLA KV bit width ({expected_kv_bits}) is not byte-aligned"
                )));
            }
            let expected_kv_bytes = expected_kv_bits / 8;
            if u64::from(self.kv_bytes_per_token_per_layer) != expected_kv_bytes {
                return Err(ShardError::BinaryCodec(format!(
                    "ModelManifestV1 kv_bytes_per_token_per_layer ({}) does not match 2 * num_kv_heads ({}) * head_dim ({}) * dtype_bits ({}) / 8 = {expected_kv_bytes}",
                    self.kv_bytes_per_token_per_layer,
                    self.num_kv_heads,
                    self.head_dim,
                    parsed_dtype.bit_size()
                )));
            }
        } else {
            let kv_bits = u64::from(self.kv_bytes_per_token_per_layer)
                .checked_mul(8)
                .ok_or(ShardError::ArithmeticOverflow(
                    "ModelManifestV1 MLA kv_bits",
                ))?;
            if !kv_bits.is_multiple_of(parsed_dtype.bit_size()) {
                return Err(ShardError::BinaryCodec(format!(
                    "ModelManifestV1 MLA kv_bytes_per_token_per_layer ({}) is not a multiple of dtype_bits ({})",
                    self.kv_bytes_per_token_per_layer,
                    parsed_dtype.bit_size()
                )));
            }
        }
        validate_chunk_size(self.chunk_size)?;
        Ok(())
    }

    /// Encode into an exact `176`-byte little-endian array.
    pub fn pack(&self) -> Result<[u8; MODEL_MANIFEST_V1_BYTES]> {
        self.validate()?;
        let mut buf = [0u8; MODEL_MANIFEST_V1_BYTES];
        buf[0..4].copy_from_slice(&MODEL_MANIFEST_V1_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.arch_id.to_le_bytes());
        buf[8..10].copy_from_slice(&self.dtype_id.to_le_bytes());
        buf[10..12].copy_from_slice(&self.flags.to_le_bytes());
        buf[12..16].copy_from_slice(&self.num_layers.to_le_bytes());
        buf[16..20].copy_from_slice(&self.hidden_size.to_le_bytes());
        buf[20..24].copy_from_slice(&self.vocab_size.to_le_bytes());
        buf[24..28].copy_from_slice(&self.num_kv_heads.to_le_bytes());
        buf[28..32].copy_from_slice(&self.head_dim.to_le_bytes());
        buf[32..36].copy_from_slice(&self.num_routed_experts.to_le_bytes());
        buf[36..40].copy_from_slice(&self.num_experts_per_tok.to_le_bytes());
        buf[40..44].copy_from_slice(&self.first_k_dense_replace.to_le_bytes());
        buf[44..48].copy_from_slice(&self.chunk_size.to_le_bytes());
        buf[48..52].copy_from_slice(&self.shard_count.to_le_bytes());
        buf[52..56].copy_from_slice(&self.kv_bytes_per_token_per_layer.to_le_bytes());
        buf[56..64].copy_from_slice(&self.total_model_bytes.to_le_bytes());
        buf[64..96].copy_from_slice(&self.model_id_hash);
        buf[96..128].copy_from_slice(&self.config_digest);
        buf[128..160].copy_from_slice(&self.shards_root);
        // [160..176] reserved zero bytes.
        Ok(buf)
    }

    /// Decode and strictly validate from an exact `176`-byte little-endian slice.
    pub fn unpack(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != MODEL_MANIFEST_V1_BYTES {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 requires exactly {MODEL_MANIFEST_V1_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        if bytes[0..4] != MODEL_MANIFEST_V1_MAGIC {
            return Err(ShardError::BinaryCodec(format!(
                "ModelManifestV1 invalid magic {:?}",
                &bytes[0..4]
            )));
        }
        if bytes[160..176].iter().any(|&b| b != 0) {
            return Err(ShardError::BinaryCodec(
                "ModelManifestV1 reserved trailing bytes must be zero".to_string(),
            ));
        }

        let manifest = Self {
            version: read_u16_le(bytes, 4),
            arch_id: read_u16_le(bytes, 6),
            dtype_id: read_u16_le(bytes, 8),
            flags: read_u16_le(bytes, 10),
            num_layers: read_u32_le(bytes, 12),
            hidden_size: read_u32_le(bytes, 16),
            vocab_size: read_u32_le(bytes, 20),
            num_kv_heads: read_u32_le(bytes, 24),
            head_dim: read_u32_le(bytes, 28),
            num_routed_experts: read_u32_le(bytes, 32),
            num_experts_per_tok: read_u32_le(bytes, 36),
            first_k_dense_replace: read_u32_le(bytes, 40),
            chunk_size: read_u32_le(bytes, 44),
            shard_count: read_u32_le(bytes, 48),
            kv_bytes_per_token_per_layer: read_u32_le(bytes, 52),
            total_model_bytes: read_u64_le(bytes, 56),
            model_id_hash: read_32(bytes, 64),
            config_digest: read_32(bytes, 96),
            shards_root: read_32(bytes, 128),
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

/// Fixed-width `160 B` little-endian per-shard manifest header (`R07`/`R23`).
///
/// Layout (160 bytes total):
/// - `[0..4]`    `magic` (`b"PUS1"`)
/// - `[4..6]`    `version` (`u16`, `1`)
/// - `[6..8]`    `kind` (`u16`, `ShardKind` discriminant)
/// - `[8..10]`   `layer_start` (`u16`, inclusive, or `0xFFFF` if N/A)
/// - `[10..12]`  `layer_end` (`u16`, exclusive, or `0xFFFF` if N/A)
/// - `[12..14]`  `expert_id` (`u16`, or `0xFFFF` if N/A)
/// - `[14..16]`  `flags` (`u16`, must be 0 in v1)
/// - `[16..20]`  `chunk_size` (`u32`)
/// - `[20..24]`  `n_chunks` (`u32`)
/// - `[24..32]`  `total_bytes` (`u64`)
/// - `[32..64]`  `model_id_hash` (`[u8; 32]`)
/// - `[64..96]`  `shard_id_hash` (`[u8; 32]`)
/// - `[96..128]` `chunk_root` (`[u8; 32]`, BLAKE3 Merkle root of chunks)
/// - `[128..160]` `tensor_list_digest` (`[u8; 32]`, BLAKE3 over canonical expected tensor list)
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardManifestV1 {
    pub version: u16,
    pub kind: ShardKind,
    pub layer_start: u16,
    pub layer_end: u16,
    pub expert_id: u16,
    pub flags: u16,
    pub chunk_size: u32,
    pub n_chunks: u32,
    pub total_bytes: u64,
    pub model_id_hash: [u8; 32],
    pub shard_id_hash: [u8; 32],
    pub chunk_root: [u8; 32],
    pub tensor_list_digest: [u8; 32],
}

impl ShardManifestV1 {
    /// Validate invariants before packing or after unpacking (enforcing the same kind/range
    /// binding rules as JSON `ShardEntry::validate_entry`).
    pub fn validate(&self) -> Result<()> {
        if self.version != MANIFEST_BINARY_VERSION_V1 {
            return Err(ShardError::BinaryCodec(format!(
                "unsupported ShardManifestV1 version {}",
                self.version
            )));
        }
        if self.flags != 0 {
            return Err(ShardError::BinaryCodec(format!(
                "ShardManifestV1 contains non-zero reserved flags 0x{:04x}",
                self.flags
            )));
        }
        validate_chunk_size(self.chunk_size)?;
        if self.total_bytes == 0 {
            return Err(ShardError::BinaryCodec(
                "ShardManifestV1 total_bytes must be > 0".to_string(),
            ));
        }
        let expected_chunks = self.total_bytes.div_ceil(u64::from(self.chunk_size));
        if self.n_chunks == 0 || u64::from(self.n_chunks) != expected_chunks {
            return Err(ShardError::BinaryCodec(format!(
                "ShardManifestV1 n_chunks ({}) != ceil({}/{}) ({expected_chunks})",
                self.n_chunks, self.total_bytes, self.chunk_size
            )));
        }
        match self.kind {
            ShardKind::Embed | ShardKind::Norm | ShardKind::LmHead => {
                if self.layer_start != NONE_U16 || self.layer_end != NONE_U16 {
                    return Err(ShardError::BinaryCodec(format!(
                        "ShardManifestV1 shared boundary kind {:?} must not declare layer range [{}, {})",
                        self.kind, self.layer_start, self.layer_end
                    )));
                }
                if self.expert_id != NONE_U16 {
                    return Err(ShardError::BinaryCodec(format!(
                        "ShardManifestV1 shared boundary kind {:?} must not declare expert_id {}",
                        self.kind, self.expert_id
                    )));
                }
            }
            ShardKind::LayerRange
            | ShardKind::RoutedExpert
            | ShardKind::SharedExpert
            | ShardKind::Attn
            | ShardKind::DenseMlp => {
                if self.layer_start == NONE_U16
                    || self.layer_end == NONE_U16
                    || self.layer_start >= self.layer_end
                {
                    return Err(ShardError::BinaryCodec(format!(
                        "ShardManifestV1 layer kind {:?} requires valid layer range with start < end, got [{}, {})",
                        self.kind, self.layer_start, self.layer_end
                    )));
                }
                if self.kind != ShardKind::RoutedExpert && self.expert_id != NONE_U16 {
                    return Err(ShardError::BinaryCodec(format!(
                        "ShardManifestV1 kind {:?} must not declare expert_id {}",
                        self.kind, self.expert_id
                    )));
                }
            }
        }
        Ok(())
    }

    /// Encode into an exact `160`-byte little-endian array.
    pub fn pack(&self) -> Result<[u8; SHARD_MANIFEST_V1_BYTES]> {
        self.validate()?;
        let mut buf = [0u8; SHARD_MANIFEST_V1_BYTES];
        buf[0..4].copy_from_slice(&SHARD_MANIFEST_V1_MAGIC);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.kind.to_u16().to_le_bytes());
        buf[8..10].copy_from_slice(&self.layer_start.to_le_bytes());
        buf[10..12].copy_from_slice(&self.layer_end.to_le_bytes());
        buf[12..14].copy_from_slice(&self.expert_id.to_le_bytes());
        buf[14..16].copy_from_slice(&self.flags.to_le_bytes());
        buf[16..20].copy_from_slice(&self.chunk_size.to_le_bytes());
        buf[20..24].copy_from_slice(&self.n_chunks.to_le_bytes());
        buf[24..32].copy_from_slice(&self.total_bytes.to_le_bytes());
        buf[32..64].copy_from_slice(&self.model_id_hash);
        buf[64..96].copy_from_slice(&self.shard_id_hash);
        buf[96..128].copy_from_slice(&self.chunk_root);
        buf[128..160].copy_from_slice(&self.tensor_list_digest);
        Ok(buf)
    }

    /// Decode and strictly validate from an exact `160`-byte little-endian slice.
    pub fn unpack(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != SHARD_MANIFEST_V1_BYTES {
            return Err(ShardError::BinaryCodec(format!(
                "ShardManifestV1 requires exactly {SHARD_MANIFEST_V1_BYTES} bytes, got {}",
                bytes.len()
            )));
        }
        if bytes[0..4] != SHARD_MANIFEST_V1_MAGIC {
            return Err(ShardError::BinaryCodec(format!(
                "ShardManifestV1 invalid magic {:?}",
                &bytes[0..4]
            )));
        }
        let kind_raw = read_u16_le(bytes, 6);
        let kind = ShardKind::from_u16(kind_raw).ok_or_else(|| {
            ShardError::BinaryCodec(format!("ShardManifestV1 unknown kind {kind_raw}"))
        })?;

        let manifest = Self {
            version: read_u16_le(bytes, 4),
            kind,
            layer_start: read_u16_le(bytes, 8),
            layer_end: read_u16_le(bytes, 10),
            expert_id: read_u16_le(bytes, 12),
            flags: read_u16_le(bytes, 14),
            chunk_size: read_u32_le(bytes, 16),
            n_chunks: read_u32_le(bytes, 20),
            total_bytes: read_u64_le(bytes, 24),
            model_id_hash: read_32(bytes, 32),
            shard_id_hash: read_32(bytes, 64),
            chunk_root: read_32(bytes, 96),
            tensor_list_digest: read_32(bytes, 128),
        };
        manifest.validate()?;
        Ok(manifest)
    }
}

fn read_u16_le(buf: &[u8], offset: usize) -> u16 {
    let mut b = [0u8; 2];
    b.copy_from_slice(&buf[offset..offset + 2]);
    u16::from_le_bytes(b)
}

fn read_u32_le(buf: &[u8], offset: usize) -> u32 {
    let mut b = [0u8; 4];
    b.copy_from_slice(&buf[offset..offset + 4]);
    u32::from_le_bytes(b)
}

fn read_u64_le(buf: &[u8], offset: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[offset..offset + 8]);
    u64::from_le_bytes(b)
}

fn read_32(buf: &[u8], offset: usize) -> [u8; 32] {
    let mut b = [0u8; 32];
    b.copy_from_slice(&buf[offset..offset + 32]);
    b
}

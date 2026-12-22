use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{Result, ShardError};
use crate::path_safety::{
    atomic_write_staged_noclobber, extract_normal_file_name, normalized_parent_dir, CheckedDir,
};

/// Official Hugging Face `safetensors` (0.6.2) maximum JSON header size (`100,000,000` bytes).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

/// Maximum permitted tensor rank (number of shape dimensions) enforced directly during JSON
/// deserialization before allocating or cloning shape vectors (`INV-7`, `S2`).
pub const MAX_TENSOR_RANK: usize = 16;

/// Maximum permitted tensor descriptors in a single safetensors file or model (`INV-7`, `S2`).
pub const MAX_TOTAL_TENSORS: usize = 500_000;

/// Maximum permitted key-value entries in `__metadata__` / `source_metadata` maps (`INV-7`, `S2`).
pub const MAX_METADATA_ENTRIES: usize = 4_096;

/// Maximum expanded in-memory byte budget for `__metadata__` / `source_metadata` maps (`INV-7`, `S2`).
pub const MAX_METADATA_EXPANDED_BYTES: usize = MAX_SAFETENSORS_HEADER_BYTES as usize;

/// Maximum permitted byte length of a single tensor name (`INV-7`, `S2`).
pub const MAX_TENSOR_NAME_BYTES: usize = 4_096;

/// Maximum expanded key-set byte budget when validating discarded `__metadata__` maps (`INV-7`, `S2`).
pub const MAX_DISCARDED_METADATA_KEY_BYTES: usize = 4 * 1024 * 1024;

/// Maximum expanded in-memory byte budget for Hugging Face `weight_map` deserialization (`INV-7`, `S2`).
pub const MAX_WEIGHT_MAP_EXPANDED_BYTES: usize = 32 * 1024 * 1024;

/// Conservative per-entry in-memory overhead estimate for `BTreeMap`/`HashSet` entries (`INV-7`, `S2`).
pub(crate) const MAP_ENTRY_OVERHEAD_BYTES: usize = 128;

/// Copy buffer size for streaming tensor payloads (`256 KiB`).
const STREAM_COPY_BUF_BYTES: usize = 256 * 1024;

/// Standard Hugging Face `safetensors` tensor element data types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum TensorDtype {
    BOOL,
    U8,
    I8,
    F8_E5M2,
    F8_E4M3,
    F8_E8M0,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
}

impl TensorDtype {
    /// Exact element size in bytes.
    pub const fn byte_size(self) -> u64 {
        match self {
            Self::BOOL | Self::U8 | Self::I8 | Self::F8_E5M2 | Self::F8_E4M3 | Self::F8_E8M0 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }

    /// Canonical safetensors wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BOOL => "BOOL",
            Self::U8 => "U8",
            Self::I8 => "I8",
            Self::F8_E5M2 => "F8_E5M2",
            Self::F8_E4M3 => "F8_E4M3",
            Self::F8_E8M0 => "F8_E8M0",
            Self::I16 => "I16",
            Self::U16 => "U16",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::I32 => "I32",
            Self::U32 => "U32",
            Self::F32 => "F32",
            Self::I64 => "I64",
            Self::U64 => "U64",
            Self::F64 => "F64",
        }
    }

    /// Stable numeric code for binary `ModelManifestV1`.
    pub const fn to_code(self) -> u16 {
        match self {
            Self::F32 => 1,
            Self::BF16 => 2,
            Self::F16 => 3,
            Self::F8_E4M3 => 4,
            Self::F8_E5M2 => 5,
            Self::F8_E8M0 => 6,
            Self::F64 => 7,
            Self::I8 => 8,
            Self::U8 => 9,
            Self::I16 => 10,
            Self::U16 => 11,
            Self::I32 => 12,
            Self::U32 => 13,
            Self::I64 => 14,
            Self::U64 => 15,
            Self::BOOL => 16,
        }
    }

    /// Parse numeric code from binary `ModelManifestV1`.
    pub const fn from_code(code: u16) -> Option<Self> {
        match code {
            1 => Some(Self::F32),
            2 => Some(Self::BF16),
            3 => Some(Self::F16),
            4 => Some(Self::F8_E4M3),
            5 => Some(Self::F8_E5M2),
            6 => Some(Self::F8_E8M0),
            7 => Some(Self::F64),
            8 => Some(Self::I8),
            9 => Some(Self::U8),
            10 => Some(Self::I16),
            11 => Some(Self::U16),
            12 => Some(Self::I32),
            13 => Some(Self::U32),
            14 => Some(Self::I64),
            15 => Some(Self::U64),
            16 => Some(Self::BOOL),
            _ => None,
        }
    }

    /// Parse Hugging Face `torch_dtype` strings (e.g. `"bfloat16"`, `"float16"`, `"float32"`).
    pub fn from_torch_dtype(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bfloat16" | "bf16" | "torch.bfloat16" => Some(Self::BF16),
            "float16" | "fp16" | "f16" | "torch.float16" => Some(Self::F16),
            "float32" | "fp32" | "f32" | "torch.float32" => Some(Self::F32),
            "float64" | "fp64" | "f64" | "torch.float64" => Some(Self::F64),
            "float8_e4m3fn" | "f8_e4m3" | "fp8_e4m3" => Some(Self::F8_E4M3),
            "float8_e5m2" | "f8_e5m2" | "fp8_e5m2" => Some(Self::F8_E5M2),
            "float8_e8m0" | "f8_e8m0" => Some(Self::F8_E8M0),
            "int8" | "i8" => Some(Self::I8),
            "uint8" | "u8" => Some(Self::U8),
            "int16" | "i16" => Some(Self::I16),
            "uint16" | "u16" => Some(Self::U16),
            "int32" | "i32" => Some(Self::I32),
            "uint32" | "u32" => Some(Self::U32),
            "int64" | "i64" => Some(Self::I64),
            "uint64" | "u64" => Some(Self::U64),
            "bool" => Some(Self::BOOL),
            _ => None,
        }
    }

    /// Overflow-safe total byte length for `shape` with this dtype.
    pub fn checked_byte_len(self, shape: &[u64]) -> Result<u64> {
        let mut elems: u64 = 1;
        for &dim in shape {
            elems = elems
                .checked_mul(dim)
                .ok_or(ShardError::ArithmeticOverflow("tensor element count"))?;
        }
        elems
            .checked_mul(self.byte_size())
            .ok_or(ShardError::ArithmeticOverflow("tensor byte length"))
    }
}

impl fmt::Display for TensorDtype {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for TensorDtype {
    type Err = ShardError;

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "BOOL" => Ok(Self::BOOL),
            "U8" => Ok(Self::U8),
            "I8" => Ok(Self::I8),
            "F8_E5M2" => Ok(Self::F8_E5M2),
            "F8_E4M3" => Ok(Self::F8_E4M3),
            "F8_E8M0" => Ok(Self::F8_E8M0),
            "I16" => Ok(Self::I16),
            "U16" => Ok(Self::U16),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "I32" => Ok(Self::I32),
            "U32" => Ok(Self::U32),
            "F32" => Ok(Self::F32),
            "I64" => Ok(Self::I64),
            "U64" => Ok(Self::U64),
            "F64" => Ok(Self::F64),
            other => Err(ShardError::UnknownDtype(other.to_string())),
        }
    }
}

/// Validated tensor entry from a `safetensors` file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDescriptor {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<u64>,
    pub data_offsets: (u64, u64),
}

impl TensorDescriptor {
    pub fn byte_len(&self) -> u64 {
        self.data_offsets.1 - self.data_offsets.0
    }
}

/// Validated `safetensors` binary file header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    pub header_len: u64,
    pub data_start: u64,
    pub file_len: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, TensorDescriptor>,
}

/// Exact per-entry expanded memory charge shared by deserialization, source merging,
/// and `ModelManifest::validate` (`INV-2`, `INV-7`, `S2`).
pub(crate) fn metadata_entry_expanded_bytes(key: &str, value: &str) -> Result<u64> {
    (MAP_ENTRY_OVERHEAD_BYTES as u64)
        .checked_add(key.len() as u64)
        .and_then(|n| n.checked_add(value.len() as u64))
        .ok_or(ShardError::ArithmeticOverflow("metadata expanded bytes"))
}

/// Validate that a metadata map satisfies BOTH `MAX_METADATA_ENTRIES` and `max_expanded_bytes`
/// under the exact same expanded-memory accounting rule used during deserialization and merging
/// (`INV-2`, `INV-7`, `S2`).
pub(crate) fn validate_metadata_map_budget(
    metadata: &BTreeMap<String, String>,
    max_expanded_bytes: u64,
) -> Result<u64> {
    if metadata.len() > MAX_METADATA_ENTRIES {
        return Err(ShardError::ManifestValidation(format!(
            "source_metadata entry count ({}) exceeds maximum allowed {MAX_METADATA_ENTRIES}",
            metadata.len()
        )));
    }
    let mut expanded: u64 = 0;
    for (k, v) in metadata {
        let entry_cost = metadata_entry_expanded_bytes(k, v)?;
        expanded = expanded
            .checked_add(entry_cost)
            .ok_or(ShardError::ArithmeticOverflow("metadata expanded bytes"))?;
        if expanded > max_expanded_bytes {
            return Err(ShardError::ManifestValidation(format!(
                "source_metadata expanded memory budget ({expanded} bytes) exceeds maximum allowed {max_expanded_bytes} bytes"
            )));
        }
    }
    Ok(expanded)
}

/// Deserialize a JSON string while enforcing `MAX_BYTES` BEFORE copying into an owned `String`
/// using fallible exact reservation (`INV-7`, `S2`).
pub(crate) fn deserialize_bounded_string<'de, D, const MAX_BYTES: usize>(
    deserializer: D,
) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedStringVisitor<const MAX_BYTES: usize>;

    impl<const MAX_BYTES: usize> Visitor<'_> for BoundedStringVisitor<MAX_BYTES> {
        type Value = String;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "a JSON string of at most {MAX_BYTES} bytes")
        }

        fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            if v.len() > MAX_BYTES {
                return Err(de::Error::custom(format!(
                    "string length ({} bytes) exceeds maximum allowed {MAX_BYTES} bytes",
                    v.len()
                )));
            }
            let mut s = String::new();
            s.try_reserve_exact(v.len()).map_err(|_| {
                de::Error::custom(format!(
                    "memory allocation of {} bytes failed for JSON string",
                    v.len()
                ))
            })?;
            s.push_str(v);
            Ok(s)
        }

        fn visit_string<E>(self, v: String) -> std::result::Result<Self::Value, E>
        where
            E: de::Error,
        {
            if v.len() > MAX_BYTES {
                return Err(de::Error::custom(format!(
                    "string length ({} bytes) exceeds maximum allowed {MAX_BYTES} bytes",
                    v.len()
                )));
            }
            Ok(v)
        }
    }

    deserializer.deserialize_str(BoundedStringVisitor::<MAX_BYTES>)
}

/// Deserialize a metadata JSON object of `String -> String` while strictly rejecting duplicate
/// keys and enforcing BOTH `MAX_METADATA_ENTRIES` and `MAX_METADATA_EXPANDED_BYTES` BEFORE
/// growing the map using the shared accounting rule (`INV-2`, `INV-7`, `S2`).
pub(crate) fn deserialize_bounded_metadata_map<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedMetadataMapVisitor;

    impl<'de> Visitor<'de> for BoundedMetadataMapVisitor {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a JSON object with at most {MAX_METADATA_ENTRIES} unique string keys and string values"
            )
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out = BTreeMap::new();
            let mut expanded_bytes: u64 = 0;
            let max_expanded = MAX_METADATA_EXPANDED_BYTES as u64;
            while let Some((k, v)) = map.next_entry::<String, String>()? {
                if out.len() >= MAX_METADATA_ENTRIES {
                    return Err(de::Error::custom(format!(
                        "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
                    )));
                }
                let entry_cost =
                    metadata_entry_expanded_bytes(&k, &v).map_err(de::Error::custom)?;
                expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                if expanded_bytes > max_expanded {
                    return Err(de::Error::custom(format!(
                        "metadata expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {max_expanded} bytes"
                    )));
                }
                if out.contains_key(&k) {
                    return Err(de::Error::custom(format!("duplicate JSON key '{k}'")));
                }
                out.insert(k, v);
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(BoundedMetadataMapVisitor)
}

/// Deserialize a tensor `shape` JSON array while enforcing `MAX_TENSOR_RANK` directly inside
/// the streaming `SeqAccess` visitor using a fixed stack buffer and exact fallible reservation
/// BEFORE allocating any heap storage (`INV-7`, `S2`).
pub(crate) fn deserialize_bounded_shape<'de, D>(
    deserializer: D,
) -> std::result::Result<Vec<u64>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedShapeVisitor;

    impl<'de> Visitor<'de> for BoundedShapeVisitor {
        type Value = Vec<u64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a tensor shape array of at most {MAX_TENSOR_RANK} u64 dimensions"
            )
        }

        fn visit_seq<A>(self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: SeqAccess<'de>,
        {
            let mut buf = [0u64; MAX_TENSOR_RANK];
            let mut len = 0usize;
            while let Some(dim) = seq.next_element::<u64>()? {
                if len >= MAX_TENSOR_RANK {
                    return Err(de::Error::custom(format!(
                        "tensor rank exceeds maximum allowed {MAX_TENSOR_RANK}"
                    )));
                }
                buf[len] = dim;
                len += 1;
            }
            let mut shape = Vec::new();
            if len > 0 {
                shape.try_reserve_exact(len).map_err(|_| {
                    de::Error::custom(format!(
                        "memory allocation of {} bytes failed for tensor shape",
                        len.saturating_mul(std::mem::size_of::<u64>())
                    ))
                })?;
                shape.extend_from_slice(&buf[..len]);
            }
            Ok(shape)
        }
    }

    deserializer.deserialize_seq(BoundedShapeVisitor)
}

/// Zero-retention string validator for `__metadata__` values when metadata is not retained:
/// validates that the value is a JSON string without copying borrowed strings onto the heap.
struct ValidatedStringDiscard;

impl<'de> Deserialize<'de> for ValidatedStringDiscard {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DiscardStrVisitor;

        impl Visitor<'_> for DiscardStrVisitor {
            type Value = ValidatedStringDiscard;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON string")
            }

            fn visit_str<E>(self, _v: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ValidatedStringDiscard)
            }

            fn visit_string<E>(self, _v: String) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(ValidatedStringDiscard)
            }
        }

        deserializer.deserialize_str(DiscardStrVisitor)
    }
}

/// Validates a `__metadata__` JSON object (unique string keys, string values) without retaining
/// arbitrarily large metadata value strings in memory, while strictly bounding key count and
/// expanded key-set memory BEFORE inserting each key (`INV-7`, `S2`).
struct ValidatedUniqueStringMapDiscard;

impl<'de> Deserialize<'de> for ValidatedUniqueStringMapDiscard {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DiscardMapVisitor;

        impl<'de> Visitor<'de> for DiscardMapVisitor {
            type Value = ValidatedUniqueStringMapDiscard;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a JSON object with at most {MAX_METADATA_ENTRIES} unique string keys and string values"
                )
            }

            fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let mut seen_keys = std::collections::HashSet::new();
                let mut key_budget_bytes: usize = 0;
                while let Some((k, _)) = map.next_entry::<String, ValidatedStringDiscard>()? {
                    if seen_keys.len() >= MAX_METADATA_ENTRIES {
                        return Err(de::Error::custom(format!(
                            "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
                        )));
                    }
                    let key_cost = MAP_ENTRY_OVERHEAD_BYTES.saturating_add(k.len());
                    key_budget_bytes = key_budget_bytes.saturating_add(key_cost);
                    if key_budget_bytes > MAX_DISCARDED_METADATA_KEY_BYTES {
                        return Err(de::Error::custom(format!(
                            "metadata key memory budget ({key_budget_bytes} bytes) exceeds maximum allowed {MAX_DISCARDED_METADATA_KEY_BYTES} bytes"
                        )));
                    }
                    if seen_keys.contains(&k) {
                        return Err(de::Error::custom(format!("duplicate JSON key '{k}'")));
                    }
                    seen_keys.insert(k);
                }
                Ok(ValidatedUniqueStringMapDiscard)
            }
        }

        deserializer.deserialize_map(DiscardMapVisitor)
    }
}

#[derive(Deserialize)]
struct UniqueStringMap(
    #[serde(deserialize_with = "deserialize_bounded_metadata_map")] BTreeMap<String, String>,
);

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    #[serde(deserialize_with = "deserialize_bounded_shape")]
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct ParsedRawHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorInfo>,
}

struct SafetensorsHeaderSeed<'a> {
    retain_metadata: bool,
    duplicate_tensor: &'a mut Option<String>,
    header_error: &'a mut Option<String>,
}

impl<'de> DeserializeSeed<'de> for SafetensorsHeaderSeed<'_> {
    type Value = ParsedRawHeader;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for SafetensorsHeaderSeed<'_> {
    type Value = ParsedRawHeader;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safetensors JSON header object")
    }

    fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut saw_metadata = false;
        let mut metadata: BTreeMap<String, String> = BTreeMap::new();
        let mut tensors: BTreeMap<String, RawTensorInfo> = BTreeMap::new();
        let mut expanded_tensor_bytes: usize = 0;
        let max_expanded_tensors = MAX_SAFETENSORS_HEADER_BYTES as usize;

        while let Some(key) = map.next_key::<String>()? {
            if key == "__metadata__" {
                if saw_metadata {
                    *self.header_error =
                        Some("duplicate '__metadata__' key in safetensors header".to_string());
                    return Err(de::Error::custom("duplicate '__metadata__' key"));
                }
                saw_metadata = true;
                if self.retain_metadata {
                    let parsed = map.next_value::<UniqueStringMap>()?;
                    metadata = parsed.0;
                } else {
                    let _ = map.next_value::<ValidatedUniqueStringMapDiscard>()?;
                }
                continue;
            }

            if key.is_empty() {
                *self.header_error = Some("tensor name must not be empty".to_string());
                return Err(de::Error::custom("empty tensor name"));
            }
            if key.len() > MAX_TENSOR_NAME_BYTES {
                *self.header_error = Some(format!(
                    "tensor name length ({} bytes) exceeds maximum allowed {MAX_TENSOR_NAME_BYTES} bytes",
                    key.len()
                ));
                return Err(de::Error::custom("tensor name exceeds maximum length"));
            }

            if tensors.len() >= MAX_TOTAL_TENSORS {
                *self.header_error = Some(format!(
                    "tensor count exceeds maximum allowed {MAX_TOTAL_TENSORS}"
                ));
                return Err(de::Error::custom("tensor count exceeds limit"));
            }

            if tensors.contains_key(&key) {
                *self.duplicate_tensor = Some(key.clone());
                return Err(de::Error::custom(format!("duplicate tensor key '{key}'")));
            }

            let info = map.next_value::<RawTensorInfo>()?;
            let entry_cost = MAP_ENTRY_OVERHEAD_BYTES
                .saturating_add(key.len())
                .saturating_add(info.dtype.len())
                .saturating_add(info.shape.len().saturating_mul(8));
            expanded_tensor_bytes = expanded_tensor_bytes.saturating_add(entry_cost);
            if expanded_tensor_bytes > max_expanded_tensors {
                *self.header_error = Some(format!(
                    "tensor descriptor memory budget ({expanded_tensor_bytes} bytes) exceeds maximum allowed {max_expanded_tensors} bytes"
                ));
                return Err(de::Error::custom(
                    "tensor descriptor memory budget exceeded",
                ));
            }
            tensors.insert(key, info);
        }

        Ok(ParsedRawHeader { metadata, tensors })
    }
}

/// Parse and strictly validate a `safetensors` binary header from already-read header bytes (`S2`).
///
/// Rejects duplicate JSON keys and excessive tensor ranks during streaming deserialization
/// before allocating unbounded vectors, validates all tensor `dtype`, `shape`, overflow-safe
/// byte sizes, in-bounds `data_offsets`, and exact non-overlapping tight coverage of `[0, data_len)`.
pub fn parse_safetensors_header_bytes(
    header_bytes: &[u8],
    file_len: u64,
    path: &Path,
) -> Result<SafetensorsHeader> {
    parse_safetensors_header_bytes_opts(header_bytes, file_len, path, true)
}

/// Internal variant allowing callers that do not use per-shard `__metadata__` (verification and
/// reassembly) to strictly validate `__metadata__` without retaining large value strings in RAM.
pub(crate) fn parse_safetensors_header_bytes_opts(
    header_bytes: &[u8],
    file_len: u64,
    path: &Path,
    retain_metadata: bool,
) -> Result<SafetensorsHeader> {
    let header_len = header_bytes.len() as u64;
    if header_len == 0 {
        return Err(ShardError::InvalidSafetensorsHeader(
            "header length must be > 0".to_string(),
        ));
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ShardError::HeaderTooLarge {
            size: header_len,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }

    let data_start = 8u64
        .checked_add(header_len)
        .ok_or(ShardError::ArithmeticOverflow("safetensors data_start"))?;
    if data_start > file_len {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "header extends past EOF: 8 + {header_len} > {file_len}"
        )));
    }
    let data_len = file_len - data_start;

    let header_str = std::str::from_utf8(header_bytes).map_err(|e| {
        ShardError::InvalidSafetensorsHeader(format!("header is not valid UTF-8: {e}"))
    })?;

    let mut duplicate_tensor: Option<String> = None;
    let mut header_error: Option<String> = None;
    let mut de = serde_json::Deserializer::from_str(header_str);
    let parsed = match (SafetensorsHeaderSeed {
        retain_metadata,
        duplicate_tensor: &mut duplicate_tensor,
        header_error: &mut header_error,
    })
    .deserialize(&mut de)
    {
        Ok(p) => p,
        Err(e) => {
            if let Some(dup) = duplicate_tensor {
                return Err(ShardError::DuplicateTensor(dup));
            }
            if let Some(msg) = header_error {
                return Err(ShardError::InvalidSafetensorsHeader(msg));
            }
            return Err(ShardError::json(
                format!("safetensors header {}", path.display()),
                e,
            ));
        }
    };
    de.end()
        .map_err(|e| ShardError::json(format!("safetensors header {}", path.display()), e))?;

    let mut tensors = BTreeMap::new();
    for (key, info) in parsed.tensors {
        let dtype = TensorDtype::from_str(&info.dtype)?;
        let [start, end] = info.data_offsets;

        if start > end || end > data_len {
            return Err(ShardError::InvalidTensorBounds {
                tensor: key,
                start,
                end,
                data_len,
            });
        }

        let expected_bytes = dtype.checked_byte_len(&info.shape)?;
        let actual_bytes = end - start;
        if actual_bytes != expected_bytes {
            return Err(ShardError::TensorByteLengthMismatch {
                tensor: key,
                expected: expected_bytes,
                actual: actual_bytes,
            });
        }

        tensors.insert(
            key.clone(),
            TensorDescriptor {
                name: key,
                dtype,
                shape: info.shape,
                data_offsets: (start, end),
            },
        );
    }

    // Validate tight, non-overlapping coverage of [0, data_len).
    let mut intervals: Vec<(&str, u64, u64)> = tensors
        .values()
        .map(|t| (t.name.as_str(), t.data_offsets.0, t.data_offsets.1))
        .collect();
    intervals.sort_by_key(|&(_, start, end)| (start, end));

    let mut cursor: u64 = 0;
    let mut prev_name: Option<&str> = None;
    for (name, start, end) in intervals {
        if start < cursor {
            return Err(ShardError::OverlappingTensorData {
                tensor_a: prev_name.unwrap_or("<start>").to_string(),
                tensor_b: name.to_string(),
            });
        }
        if start > cursor {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "unreferenced gap [{cursor}, {start}) before tensor '{name}'"
            )));
        }
        cursor = end;
        prev_name = Some(name);
    }

    if cursor != data_len {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "trailing unreferenced bytes in data section: tensors cover {cursor} bytes, file has {data_len}"
        )));
    }

    Ok(SafetensorsHeader {
        header_len,
        data_start,
        file_len,
        metadata: parsed.metadata,
        tensors,
    })
}

/// Parse and strictly validate a `safetensors` binary header from an opened file (`S2`).
///
/// Validates header size BEFORE allocating the JSON buffer, rejects duplicate JSON keys,
/// validates all tensor `dtype`, `shape`, overflow-safe byte sizes, in-bounds `data_offsets`,
/// and exact non-overlapping tight coverage of `[0, data_len)`.
pub fn parse_safetensors_header(file: &mut File, path: &Path) -> Result<SafetensorsHeader> {
    let file_len = file.metadata().map_err(|e| ShardError::io(path, e))?.len();
    if file_len < 8 {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "file '{}' is too short ({file_len} bytes, minimum 8)",
            path.display()
        )));
    }

    file.seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(path, e))?;

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| ShardError::io(path, e))?;
    let header_len = u64::from_le_bytes(len_buf);

    if header_len == 0 {
        return Err(ShardError::InvalidSafetensorsHeader(
            "header length must be > 0".to_string(),
        ));
    }
    if header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ShardError::HeaderTooLarge {
            size: header_len,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }

    let data_start = 8u64
        .checked_add(header_len)
        .ok_or(ShardError::ArithmeticOverflow("safetensors data_start"))?;
    if data_start > file_len {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "header extends past EOF: 8 + {header_len} > {file_len}"
        )));
    }

    let header_len_usize = usize::try_from(header_len)
        .map_err(|_| ShardError::ArithmeticOverflow("header_len usize"))?;
    let mut header_bytes = Vec::new();
    header_bytes
        .try_reserve_exact(header_len_usize)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: header_len,
            context: format!("safetensors header {}", path.display()),
        })?;
    header_bytes.resize(header_len_usize, 0);
    file.read_exact(&mut header_bytes)
        .map_err(|e| ShardError::io(path, e))?;

    parse_safetensors_header_bytes(&header_bytes, file_len, path)
}

/// Spec for a tensor to be written into a deterministic `safetensors` file.
#[derive(Debug, Clone)]
pub struct WriteTensorSpec {
    pub name: String,
    pub dtype: TensorDtype,
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

/// Borrowed tensor specification used to stream-build canonical `safetensors` headers
/// without cloning tensor names or shape vectors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct WriteTensorSpecRef<'a> {
    pub(crate) name: &'a str,
    pub(crate) dtype: TensorDtype,
    pub(crate) shape: &'a [u64],
    pub(crate) byte_len: u64,
}

#[derive(Serialize)]
struct HeaderTensorJson<'a> {
    dtype: &'static str,
    shape: &'a [u64],
    data_offsets: [u64; 2],
}

/// Bounded streaming JSON byte sink that aborts immediately if output exceeds `max_bytes`
/// without allocating a `serde_json::Value` DOM or overshooting `max_bytes` (`INV-7`, `S2`).
struct BoundedHeaderWriter {
    buf: Vec<u8>,
    max_bytes: usize,
    attempted_bytes: u64,
    exceeded: bool,
}

impl BoundedHeaderWriter {
    fn new(max_bytes: u64) -> Result<Self> {
        let max_usize = usize::try_from(max_bytes)
            .map_err(|_| ShardError::ArithmeticOverflow("header max_bytes usize"))?;
        Ok(Self {
            buf: Vec::new(),
            max_bytes: max_usize,
            attempted_bytes: 0,
            exceeded: false,
        })
    }
}

impl Write for BoundedHeaderWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let new_len = (self.buf.len() as u64).saturating_add(data.len() as u64);
        if new_len > self.max_bytes as u64 {
            self.exceeded = true;
            self.attempted_bytes = new_len;
            return Err(std::io::Error::other(
                "safetensors header exceeds maximum size",
            ));
        }
        let needed = self.buf.len() + data.len();
        if self.buf.capacity() < needed {
            let target_cap = self
                .buf
                .capacity()
                .saturating_mul(2)
                .max(needed)
                .max(4096)
                .min(self.max_bytes);
            self.buf
                .try_reserve_exact(target_cap - self.buf.len())
                .map_err(|_| std::io::Error::other("memory allocation failed for header writer"))?;
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Zero-allocation byte-counting sink enforcing `max_bytes` for canonical `safetensors`
/// header size preflighting (`INV-2`, `INV-7`, `S2`).
struct CountingHeaderWriter {
    written: u64,
    max_bytes: u64,
    exceeded: bool,
}

impl CountingHeaderWriter {
    const fn new(max_bytes: u64) -> Self {
        Self {
            written: 0,
            max_bytes,
            exceeded: false,
        }
    }
}

impl Write for CountingHeaderWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let new_len = self.written.saturating_add(data.len() as u64);
        if new_len > self.max_bytes {
            self.exceeded = true;
            self.written = new_len;
            return Err(std::io::Error::other(
                "safetensors header exceeds maximum size",
            ));
        }
        self.written = new_len;
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct HeaderEntrySpan {
    index: usize,
    start: u64,
    end: u64,
}

fn prepare_canonical_header_entries(
    sorted_tensors: &[WriteTensorSpecRef<'_>],
) -> Result<(Vec<HeaderEntrySpan>, u64)> {
    let mut offset: u64 = 0;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(sorted_tensors.len())
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (sorted_tensors.len() as u64)
                .saturating_mul(std::mem::size_of::<HeaderEntrySpan>() as u64),
            context: "canonical safetensors header entries".to_string(),
        })?;
    for (idx, spec) in sorted_tensors.iter().enumerate() {
        if spec.name.is_empty() || spec.name == "__metadata__" {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "invalid tensor name '{}'",
                spec.name
            )));
        }
        if spec.name.len() > MAX_TENSOR_NAME_BYTES {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "tensor name length ({} bytes) exceeds maximum allowed {MAX_TENSOR_NAME_BYTES} bytes",
                spec.name.len()
            )));
        }
        if spec.shape.len() > MAX_TENSOR_RANK {
            return Err(ShardError::TensorRankTooLarge {
                tensor: spec.name.to_string(),
                rank: spec.shape.len(),
                max: MAX_TENSOR_RANK,
            });
        }
        let expected_len = spec.dtype.checked_byte_len(spec.shape)?;
        if expected_len != spec.byte_len {
            return Err(ShardError::TensorByteLengthMismatch {
                tensor: spec.name.to_string(),
                expected: expected_len,
                actual: spec.byte_len,
            });
        }
        let end = offset
            .checked_add(spec.byte_len)
            .ok_or(ShardError::ArithmeticOverflow("safetensors write offset"))?;
        entries.push(HeaderEntrySpan {
            index: idx,
            start: offset,
            end,
        });
        offset = end;
    }

    // Sort indices by canonical tensor name so JSON keys emit in deterministic BTreeMap order.
    entries.sort_by(|a, b| {
        sorted_tensors[a.index]
            .name
            .cmp(sorted_tensors[b.index].name)
    });
    for win in entries.windows(2) {
        if sorted_tensors[win[0].index].name == sorted_tensors[win[1].index].name {
            return Err(ShardError::DuplicateTensor(
                sorted_tensors[win[0].index].name.to_string(),
            ));
        }
    }
    Ok((entries, offset))
}

fn serialize_canonical_header_to_writer<W: Write>(
    writer: &mut W,
    sorted_tensors: &[WriteTensorSpecRef<'_>],
    entries: &[HeaderEntrySpan],
    metadata: &BTreeMap<String, String>,
) -> std::result::Result<(), serde_json::Error> {
    let mut ser = serde_json::Serializer::new(writer);
    let map_len = entries.len() + usize::from(!metadata.is_empty());
    let mut map = ser.serialize_map(Some(map_len))?;
    let mut wrote_metadata = metadata.is_empty();
    for &HeaderEntrySpan { index, start, end } in entries {
        let spec = &sorted_tensors[index];
        if !wrote_metadata && spec.name > "__metadata__" {
            map.serialize_entry("__metadata__", metadata)?;
            wrote_metadata = true;
        }
        let entry = HeaderTensorJson {
            dtype: spec.dtype.as_str(),
            shape: spec.shape,
            data_offsets: [start, end],
        };
        map.serialize_entry(spec.name, &entry)?;
    }
    if !wrote_metadata {
        map.serialize_entry("__metadata__", metadata)?;
    }
    map.end()
}

/// Zero-allocation preflight checking that the canonical reassembled `safetensors` header
/// (including merged `source_metadata`) fits within `max_header_bytes` (`INV-2`, `INV-7`, `S2`).
pub(crate) fn check_canonical_safetensors_header_size_refs(
    sorted_tensors: &[WriteTensorSpecRef<'_>],
    metadata: &BTreeMap<String, String>,
    max_header_bytes: u64,
) -> Result<u64> {
    let (entries, _) = prepare_canonical_header_entries(sorted_tensors)?;
    let mut writer = CountingHeaderWriter::new(max_header_bytes);
    if let Err(e) =
        serialize_canonical_header_to_writer(&mut writer, sorted_tensors, &entries, metadata)
    {
        if writer.exceeded {
            return Err(ShardError::HeaderTooLarge {
                size: writer.written,
                max: max_header_bytes,
            });
        }
        return Err(ShardError::json("serialize safetensors header", e));
    }
    Ok(writer.written)
}

/// Stream-build the canonical deterministic `safetensors` JSON header bytes from borrowed tensor
/// descriptors, enforcing `MAX_TENSOR_RANK` and `MAX_SAFETENSORS_HEADER_BYTES` incrementally
/// without allocating intermediate `serde_json::Value` trees (`INV-7`, `S2`).
pub(crate) fn build_canonical_safetensors_header_refs(
    sorted_tensors: &[WriteTensorSpecRef<'_>],
    metadata: &BTreeMap<String, String>,
    max_header_bytes: u64,
) -> Result<(Vec<u8>, u64)> {
    let (entries, offset) = prepare_canonical_header_entries(sorted_tensors)?;
    let mut writer = BoundedHeaderWriter::new(max_header_bytes)?;
    if let Err(e) =
        serialize_canonical_header_to_writer(&mut writer, sorted_tensors, &entries, metadata)
    {
        if writer.exceeded {
            return Err(ShardError::HeaderTooLarge {
                size: writer.attempted_bytes,
                max: max_header_bytes,
            });
        }
        return Err(ShardError::json("serialize safetensors header", e));
    }

    Ok((writer.buf, offset))
}

/// Build the canonical deterministic `safetensors` JSON header bytes for a sorted slice of tensors.
/// Returns `(header_json_bytes, expected_total_data_bytes)`.
pub fn build_canonical_safetensors_header(
    sorted_tensors: &[WriteTensorSpec],
    metadata: &BTreeMap<String, String>,
) -> Result<(Vec<u8>, u64)> {
    let refs: Vec<WriteTensorSpecRef<'_>> = sorted_tensors
        .iter()
        .map(|s| WriteTensorSpecRef {
            name: &s.name,
            dtype: s.dtype,
            shape: &s.shape,
            byte_len: s.byte_len,
        })
        .collect();
    build_canonical_safetensors_header_refs(&refs, metadata, MAX_SAFETENSORS_HEADER_BYTES)
}

/// Stream exactly `len` bytes from `src` starting at absolute byte `offset` into `dst`.
pub fn copy_exact_range<W: Write>(
    src: &mut File,
    src_path: &Path,
    offset: u64,
    len: u64,
    dst: &mut W,
    dst_path: &Path,
) -> Result<()> {
    let _ = copy_exact_range_hashed(src, src_path, offset, len, dst, dst_path)?;
    Ok(())
}

/// Stream exactly `len` bytes from `src` starting at absolute byte `offset` into `dst`,
/// returning the BLAKE3 digest of the exact bytes copied.
pub(crate) fn copy_exact_range_hashed<W: Write>(
    src: &mut File,
    src_path: &Path,
    offset: u64,
    mut len: u64,
    dst: &mut W,
    dst_path: &Path,
) -> Result<[u8; 32]> {
    src.seek(SeekFrom::Start(offset))
        .map_err(|e| ShardError::io(src_path, e))?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; STREAM_COPY_BUF_BYTES];
    while len > 0 {
        let want = (buf.len() as u64).min(len) as usize;
        src.read_exact(&mut buf[..want])
            .map_err(|e| ShardError::io(src_path, e))?;
        hasher.update(&buf[..want]);
        dst.write_all(&buf[..want])
            .map_err(|e| ShardError::io(dst_path, e))?;
        len -= want as u64;
    }
    Ok(*hasher.finalize().as_bytes())
}

/// Write a complete `safetensors` file from raw tensor bytes using fail-closed no-follow,
/// no-clobber, umask-respecting atomic staged publication (`INV-7`, `S2`).
pub fn write_safetensors_from_slices(
    path: &Path,
    tensors: &BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let parent = normalized_parent_dir(path)?;
    let file_name = extract_normal_file_name(path)?;
    CheckedDir::check_existing_ancestors_no_symlink(parent)?;

    let refs: Vec<WriteTensorSpecRef<'_>> = tensors
        .iter()
        .map(|(name, (dtype, shape, bytes))| WriteTensorSpecRef {
            name: name.as_str(),
            dtype: *dtype,
            shape: shape.as_slice(),
            byte_len: bytes.len() as u64,
        })
        .collect();
    let (header_bytes, _) =
        build_canonical_safetensors_header_refs(&refs, metadata, MAX_SAFETENSORS_HEADER_BYTES)?;

    let out_dir = CheckedDir::ensure_dir_tree(parent)?;
    if out_dir.exists_no_follow(file_name)?.is_some() {
        return Err(ShardError::AlreadyExists(out_dir.path().join(file_name)));
    }

    atomic_write_staged_noclobber(
        &out_dir,
        file_name,
        |f, part_path| {
            f.write_all(&(header_bytes.len() as u64).to_le_bytes())
                .map_err(|e| ShardError::io(part_path, e))?;
            f.write_all(&header_bytes)
                .map_err(|e| ShardError::io(part_path, e))?;
            for (_, _, bytes) in tensors.values() {
                f.write_all(bytes)
                    .map_err(|e| ShardError::io(part_path, e))?;
            }
            Ok(())
        },
        |_f, _part_path, _| Ok(()),
        |_| Ok(()),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_header_serializer_enforces_size_limit_and_tensor_rank_bound() {
        // 1. Streaming header serialization rejects oversize headers without allocating past cap.
        let shape = [4u64, 4u64];
        let refs = vec![
            WriteTensorSpecRef {
                name: "model.layers.0.self_attn.q_proj.weight",
                dtype: TensorDtype::F32,
                shape: &shape,
                byte_len: 64,
            },
            WriteTensorSpecRef {
                name: "model.layers.0.self_attn.k_proj.weight",
                dtype: TensorDtype::F32,
                shape: &shape,
                byte_len: 64,
            },
        ];
        let err = build_canonical_safetensors_header_refs(&refs, &BTreeMap::new(), 64).unwrap_err();
        assert!(
            matches!(err, ShardError::HeaderTooLarge { max: 64, .. }),
            "expected HeaderTooLarge, got: {err}"
        );

        // 2. Canonical ordering places `__metadata__` in exact ASCII BTreeMap position.
        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        let a_shape = [1u64];
        let z_shape = [1u64];
        let ordered_refs = vec![
            WriteTensorSpecRef {
                name: "A.weight",
                dtype: TensorDtype::F32,
                shape: &a_shape,
                byte_len: 4,
            },
            WriteTensorSpecRef {
                name: "model.weight",
                dtype: TensorDtype::F32,
                shape: &z_shape,
                byte_len: 4,
            },
        ];
        let (hdr_bytes, total_data) = build_canonical_safetensors_header_refs(
            &ordered_refs,
            &meta,
            MAX_SAFETENSORS_HEADER_BYTES,
        )
        .unwrap();
        assert_eq!(total_data, 8);
        let hdr_str = std::str::from_utf8(&hdr_bytes).unwrap();
        let pos_a = hdr_str.find("\"A.weight\"").unwrap();
        let pos_meta = hdr_str.find("\"__metadata__\"").unwrap();
        let pos_m = hdr_str.find("\"model.weight\"").unwrap();
        assert!(
            pos_a < pos_meta && pos_meta < pos_m,
            "unexpected canonical key order: {hdr_str}"
        );

        // 3. Tensor rank above MAX_TENSOR_RANK is rejected immediately.
        let too_many_dims = vec![1u64; MAX_TENSOR_RANK + 1];
        let bad_refs = vec![WriteTensorSpecRef {
            name: "model.layers.0.bad.weight",
            dtype: TensorDtype::F32,
            shape: &too_many_dims,
            byte_len: 4,
        }];
        let err = build_canonical_safetensors_header_refs(
            &bad_refs,
            &BTreeMap::new(),
            MAX_SAFETENSORS_HEADER_BYTES,
        )
        .unwrap_err();
        assert!(
            matches!(
                err,
                ShardError::TensorRankTooLarge {
                    rank,
                    max: MAX_TENSOR_RANK,
                    ..
                } if rank == MAX_TENSOR_RANK + 1
            ),
            "expected TensorRankTooLarge, got: {err}"
        );
    }
}

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::ser::SerializeMap;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::error::{Result, ShardError};
use crate::json_bounds::{MAX_METADATA_KEY_BYTES, MAX_METADATA_VALUE_BYTES};
use crate::manifest::{ExpectedTensor, MAX_MANIFEST_EXPANDED_BYTES};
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

/// Maximum expanded in-memory byte budget for Hugging Face `weight_map` deserialization (`INV-7`, `S2`).
pub const MAX_WEIGHT_MAP_EXPANDED_BYTES: usize = 32 * 1024 * 1024;

/// Conservative per-entry in-memory overhead estimate for `BTreeMap`/`HashSet` entries (`INV-7`, `S2`).
pub(crate) const MAP_ENTRY_OVERHEAD_BYTES: usize = 128;

/// Fallible headroom probed BEFORE `serde_json` decodes a `source_metadata` value token,
/// covering worst-case `Vec` scratch doubling for a `MAX_METADATA_VALUE_BYTES` (4 MiB) string
/// plus allocator margin so `serde_json` cannot abort under tight `RLIMIT_AS` (`INV-7`, `S2`).
pub(crate) const METADATA_VALUE_DECODE_HEADROOM_BYTES: usize =
    MAX_METADATA_VALUE_BYTES * 2 + 2 * 1024 * 1024;

/// Fallible headroom probed BEFORE small infallible allocations (short key decode, `BTreeMap`
/// node insertion) so tight `RLIMIT_AS` returns `MemoryLimitExceeded` instead of `SIGABRT` (`INV-7`, `S2`).
pub(crate) const METADATA_ENTRY_HEADROOM_BYTES: usize = 256 * 1024;

/// Conservative per-heap-allocation allocator overhead for owned `String` / `Vec` buffers.
const HEAP_ALLOC_OVERHEAD_BYTES: usize = 32;

/// Fixed streaming read buffer for header JSON parsing (`64 KiB`).
const HEADER_STREAM_BUF_BYTES: usize = 64 * 1024;

/// Copy buffer size for streaming tensor payloads (`256 KiB`).
const STREAM_COPY_BUF_BYTES: usize = 256 * 1024;

/// Standard Hugging Face `safetensors` tensor element data types, including OCP
/// microscaling dtypes (`F4`, `F6_E2M3`, `F6_E3M2`, `F8_E4M3`, `F8_E5M2`, `F8_E8M0`)
/// used by MXFP4/MXFP6/MXFP8 checkpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[allow(non_camel_case_types)]
pub enum TensorDtype {
    BOOL,
    F4,
    F6_E2M3,
    F6_E3M2,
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
    /// Exact element width in bits (matches `safetensors::Dtype::bitsize`).
    pub const fn bit_size(self) -> u64 {
        match self {
            Self::F4 => 4,
            Self::F6_E2M3 | Self::F6_E3M2 => 6,
            Self::BOOL | Self::U8 | Self::I8 | Self::F8_E5M2 | Self::F8_E4M3 | Self::F8_E8M0 => 8,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 16,
            Self::I32 | Self::U32 | Self::F32 => 32,
            Self::I64 | Self::U64 | Self::F64 => 64,
        }
    }

    /// Exact element size in whole bytes (`0` for sub-byte dtypes `F4`/`F6_*`; prefer `bit_size()`).
    pub const fn byte_size(self) -> u64 {
        self.bit_size() / 8
    }

    /// Canonical safetensors wire string.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BOOL => "BOOL",
            Self::F4 => "F4",
            Self::F6_E2M3 => "F6_E2M3",
            Self::F6_E3M2 => "F6_E3M2",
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
            Self::F4 => 17,
            Self::F6_E2M3 => 18,
            Self::F6_E3M2 => 19,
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
            17 => Some(Self::F4),
            18 => Some(Self::F6_E2M3),
            19 => Some(Self::F6_E3M2),
            _ => None,
        }
    }

    /// Parse Hugging Face `torch_dtype` strings (including BF16/FP16/FP32/FP8/MXFP8/MXFP4/MXFP6).
    pub fn from_torch_dtype(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bfloat16" | "bf16" | "torch.bfloat16" => Some(Self::BF16),
            "float16" | "fp16" | "f16" | "torch.float16" => Some(Self::F16),
            "float32" | "fp32" | "f32" | "torch.float32" => Some(Self::F32),
            "float64" | "fp64" | "f64" | "torch.float64" => Some(Self::F64),
            "float8_e4m3fn" | "f8_e4m3" | "fp8_e4m3" | "fp8" | "mxfp8" => Some(Self::F8_E4M3),
            "float8_e5m2" | "f8_e5m2" | "fp8_e5m2" => Some(Self::F8_E5M2),
            "float8_e8m0" | "float8_e8m0fnu" | "f8_e8m0" => Some(Self::F8_E8M0),
            "f4" | "fp4" | "mxfp4" | "float4_e2m1fn" | "float4_e2m1" => Some(Self::F4),
            "f6_e2m3" | "mxfp6" | "mxfp6_e2m3" => Some(Self::F6_E2M3),
            "f6_e3m2" | "mxfp6_e3m2" => Some(Self::F6_E3M2),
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

    /// Overflow-safe exact total byte length for `shape` with this dtype.
    ///
    /// Rejects sub-byte dtypes (`F4`, `F6_E2M3`, `F6_E3M2`) whose total bit count is not a
    /// whole multiple of 8, matching Hugging Face `safetensors` misaligned-slice validation.
    pub fn checked_byte_len(self, shape: &[u64]) -> Result<u64> {
        let mut elems: u64 = 1;
        for &dim in shape {
            elems = elems
                .checked_mul(dim)
                .ok_or(ShardError::ArithmeticOverflow("tensor element count"))?;
        }
        let bits = self.bit_size();
        if bits >= 8 {
            elems
                .checked_mul(bits / 8)
                .ok_or(ShardError::ArithmeticOverflow("tensor byte length"))
        } else {
            let nbits = elems
                .checked_mul(bits)
                .ok_or(ShardError::ArithmeticOverflow("tensor bit length"))?;
            if !nbits.is_multiple_of(8) {
                return Err(ShardError::InvalidSafetensorsHeader(format!(
                    "sub-byte dtype {self} with shape {shape:?} has misaligned bit count {nbits} (not divisible by 8)"
                )));
            }
            Ok(nbits / 8)
        }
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
            "F4" => Ok(Self::F4),
            "F6_E2M3" => Ok(Self::F6_E2M3),
            "F6_E3M2" => Ok(Self::F6_E3M2),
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

/// Streaming source-mode header result using a single sorted fallible `Vec<TensorDescriptor>`
/// instead of an infallible `BTreeMap` (`INV-7`, `S2`).
#[derive(Debug)]
pub(crate) struct ParsedSourceHeader {
    pub(crate) header_len: u64,
    pub(crate) data_start: u64,
    pub(crate) file_len: u64,
    pub(crate) metadata: BTreeMap<String, String>,
    pub(crate) tensors: Vec<TensorDescriptor>,
}

/// Streaming verification-mode header result matched 1-to-1 against `expected: &[ExpectedTensor]`
/// without retaining duplicate strings or building a `BTreeMap` (`INV-7`, `S2`).
#[derive(Debug)]
pub(crate) struct VerifiedExpectedHeader {
    pub(crate) header_len: u64,
    pub(crate) data_start: u64,
    pub(crate) file_len: u64,
    pub(crate) metadata: BTreeMap<String, String>,
    /// File-order `(start, end, expected_index)` spans covering `[0, data_len)` tightly.
    pub(crate) ordered_offsets: Vec<(u64, u64, usize)>,
}

impl VerifiedExpectedHeader {
    /// Materialize a `SafetensorsHeader` only when a caller explicitly needs the full map
    /// (e.g., `verify_shard_entry`).
    pub(crate) fn into_safetensors_header(
        self,
        expected: &[ExpectedTensor],
    ) -> Result<SafetensorsHeader> {
        let mut tensors = BTreeMap::new();
        for &(start, end, idx) in &self.ordered_offsets {
            let exp = &expected[idx];
            let mut key = String::new();
            key.try_reserve_exact(exp.name.len())
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: exp.name.len() as u64,
                    context: "SafetensorsHeader tensor key".to_string(),
                })?;
            key.push_str(&exp.name);

            let mut name = String::new();
            name.try_reserve_exact(exp.name.len()).map_err(|_| {
                ShardError::MemoryLimitExceeded {
                    requested_bytes: exp.name.len() as u64,
                    context: "SafetensorsHeader tensor name".to_string(),
                }
            })?;
            name.push_str(&exp.name);

            let mut shape = Vec::new();
            if !exp.shape.is_empty() {
                shape.try_reserve_exact(exp.shape.len()).map_err(|_| {
                    ShardError::MemoryLimitExceeded {
                        requested_bytes: (exp.shape.len() as u64) * 8,
                        context: "SafetensorsHeader tensor shape".to_string(),
                    }
                })?;
                shape.extend_from_slice(&exp.shape);
            }

            tensors.insert(
                key,
                TensorDescriptor {
                    name,
                    dtype: exp.dtype,
                    shape,
                    data_offsets: (start, end),
                },
            );
        }
        Ok(SafetensorsHeader {
            header_len: self.header_len,
            data_start: self.data_start,
            file_len: self.file_len,
            metadata: self.metadata,
            tensors,
        })
    }
}

/// Cumulative descriptor count and peak-memory budget enforced live during streaming
/// `safetensors` header parsing across one or more source files (`INV-7`, `S2`).
#[derive(Debug)]
pub(crate) struct SourceDescriptorBudget {
    pub(crate) total_tensors: usize,
    pub(crate) descriptor_bytes: u64,
    pub(crate) max_descriptor_bytes: u64,
    pub(crate) expanded_bytes: usize,
    pub(crate) max_expanded_bytes: usize,
}

impl SourceDescriptorBudget {
    pub(crate) const fn new(max_descriptor_bytes: u64, max_expanded_bytes: usize) -> Self {
        Self {
            total_tensors: 0,
            descriptor_bytes: 0,
            max_descriptor_bytes,
            expanded_bytes: 0,
            max_expanded_bytes,
        }
    }

    pub(crate) fn charge_tensor(
        &mut self,
        name_len: usize,
        shape_len: usize,
        context_path: &Path,
    ) -> Result<()> {
        let next_count = self
            .total_tensors
            .checked_add(1)
            .ok_or(ShardError::ArithmeticOverflow("total tensor count"))?;
        if next_count > MAX_TOTAL_TENSORS {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "cumulative tensor count {next_count} exceeds maximum allowed {MAX_TOTAL_TENSORS}"
            )));
        }

        let shape_bytes = (shape_len as u64)
            .checked_mul(8)
            .ok_or(ShardError::ArithmeticOverflow("descriptor shape bytes"))?;
        let desc_cost = (name_len as u64)
            .checked_add(shape_bytes)
            .and_then(|n| n.checked_add(64))
            .ok_or(ShardError::ArithmeticOverflow(
                "cumulative descriptor bytes",
            ))?;
        let next_desc =
            self.descriptor_bytes
                .checked_add(desc_cost)
                .ok_or(ShardError::ArithmeticOverflow(
                    "cumulative descriptor bytes",
                ))?;
        if next_desc > self.max_descriptor_bytes {
            return Err(ShardError::FileTooLarge {
                path: context_path.to_path_buf(),
                size: next_desc,
                max: self.max_descriptor_bytes,
            });
        }

        // Charge realistic retained memory for descriptor storage (ExpectedTensor slot +
        // owned name String + owned shape Vec + allocator overhead) BEFORE allocating.
        let name_mem = HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(name_len);
        let shape_mem = if shape_len == 0 {
            0
        } else {
            HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(shape_len.saturating_mul(8))
        };
        let slot_mem = std::mem::size_of::<ExpectedTensor>();
        let next_expanded = self
            .expanded_bytes
            .saturating_add(slot_mem)
            .saturating_add(name_mem)
            .saturating_add(shape_mem);
        if next_expanded > self.max_expanded_bytes {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "tensor descriptor memory budget ({next_expanded} bytes) exceeds maximum allowed {} bytes",
                self.max_expanded_bytes
            )));
        }

        self.total_tensors = next_count;
        self.descriptor_bytes = next_desc;
        self.expanded_bytes = next_expanded;
        Ok(())
    }
}

/// Exact per-entry expanded memory charge shared by deserialization, source merging,
/// and `ModelManifest::validate` (`INV-2`, `INV-7`, `S2`).
pub(crate) fn metadata_entry_expanded_bytes(key: &str, value: &str) -> Result<u64> {
    (MAP_ENTRY_OVERHEAD_BYTES as u64)
        .checked_add(key.len() as u64)
        .and_then(|n| n.checked_add(value.len() as u64))
        .ok_or(ShardError::ArithmeticOverflow("metadata expanded bytes"))
}

/// Validate that a metadata map satisfies `MAX_METADATA_ENTRIES`, per-entry key/value string
/// bounds, and `max_expanded_bytes` under the exact same expanded-memory accounting rule used
/// during deserialization and merging (`INV-2`, `INV-7`, `S2`).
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
        if k.len() > MAX_METADATA_KEY_BYTES {
            return Err(ShardError::ManifestValidation(format!(
                "source_metadata key length ({} bytes) exceeds maximum allowed {MAX_METADATA_KEY_BYTES} bytes",
                k.len()
            )));
        }
        if v.len() > MAX_METADATA_VALUE_BYTES {
            return Err(ShardError::ManifestValidation(format!(
                "source_metadata value length ({} bytes) exceeds maximum allowed {MAX_METADATA_VALUE_BYTES} bytes",
                v.len()
            )));
        }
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

/// Fallibly probe that at least `bytes` of virtual memory headroom is available before calling
/// into an infallible allocator path (such as `serde_json`'s internal scratch `Vec` or `BTreeMap`
/// node insertion), immediately releasing the temporary probe reservation (`INV-7`, `S2`).
pub(crate) fn probe_alloc_headroom(bytes: usize, context: &str) -> Result<()> {
    let mut probe = Vec::<u8>::new();
    probe
        .try_reserve_exact(bytes)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: bytes as u64,
            context: context.to_string(),
        })?;
    drop(probe);
    Ok(())
}

fn record_deferred_err(deferred: &mut Option<&mut Option<ShardError>>, err: ShardError) {
    if let Some(slot) = deferred.as_deref_mut() {
        if slot.is_none() {
            *slot = Some(err);
        }
    }
}

struct FallibleMetadataStringSeed<'a, const MAX_BYTES: usize> {
    deferred_error: Option<&'a mut Option<ShardError>>,
    context: &'static str,
}

impl<'de, const MAX_BYTES: usize> DeserializeSeed<'de> for FallibleMetadataStringSeed<'_, MAX_BYTES> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl<const MAX_BYTES: usize> Visitor<'_> for FallibleMetadataStringSeed<'_, MAX_BYTES> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON string of at most {MAX_BYTES} bytes")
    }

    fn visit_str<E>(mut self, v: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        if v.len() > MAX_BYTES {
            let msg = format!(
                "string length ({} bytes) exceeds maximum allowed {MAX_BYTES} bytes",
                v.len()
            );
            record_deferred_err(
                &mut self.deferred_error,
                ShardError::ManifestValidation(msg.clone()),
            );
            return Err(de::Error::custom(msg));
        }
        let mut s = String::new();
        if s.try_reserve_exact(v.len()).is_err() {
            let err = ShardError::MemoryLimitExceeded {
                requested_bytes: v.len() as u64,
                context: self.context.to_string(),
            };
            let msg = err.to_string();
            record_deferred_err(&mut self.deferred_error, err);
            return Err(de::Error::custom(msg));
        }
        s.push_str(v);
        Ok(s)
    }

    fn visit_string<E>(mut self, v: String) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        if v.len() > MAX_BYTES {
            let msg = format!(
                "string length ({} bytes) exceeds maximum allowed {MAX_BYTES} bytes",
                v.len()
            );
            record_deferred_err(
                &mut self.deferred_error,
                ShardError::ManifestValidation(msg.clone()),
            );
            return Err(de::Error::custom(msg));
        }
        Ok(v)
    }
}

struct DiscardedMetadataKeySeed<'a, 'b> {
    seen_hashes: &'a mut HashSet<[u8; 32]>,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for DiscardedMetadataKeySeed<'_, '_> {
    type Value = usize;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for DiscardedMetadataKeySeed<'_, '_> {
    type Value = usize;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a unique JSON metadata key of at most {MAX_METADATA_KEY_BYTES} bytes"
        )
    }

    fn visit_str<E>(mut self, v: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        if v.len() > MAX_METADATA_KEY_BYTES {
            let msg = format!(
                "source_metadata key length ({} bytes) exceeds maximum allowed {MAX_METADATA_KEY_BYTES} bytes",
                v.len()
            );
            record_deferred_err(
                &mut self.deferred_error,
                ShardError::ManifestValidation(msg.clone()),
            );
            return Err(de::Error::custom(msg));
        }
        if self.seen_hashes.len() >= MAX_METADATA_ENTRIES {
            return Err(de::Error::custom(format!(
                "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
            )));
        }
        let digest = *blake3::hash(v.as_bytes()).as_bytes();
        if self.seen_hashes.contains(&digest) {
            return Err(de::Error::custom(format!("duplicate JSON key '{v}'")));
        }
        if self.seen_hashes.try_reserve(1).is_err() {
            let err = ShardError::MemoryLimitExceeded {
                requested_bytes: (self.seen_hashes.len().saturating_add(1) as u64)
                    .saturating_mul(32),
                context: "manifest source_metadata key index".to_string(),
            };
            let msg = err.to_string();
            record_deferred_err(&mut self.deferred_error, err);
            return Err(de::Error::custom(msg));
        }
        self.seen_hashes.insert(digest);
        Ok(v.len())
    }
}

struct ValidatedDiscardedMetadataValue(usize);

impl<'de> Deserialize<'de> for ValidatedDiscardedMetadataValue {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct DiscardStrVisitor;

        impl Visitor<'_> for DiscardStrVisitor {
            type Value = ValidatedDiscardedMetadataValue;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(
                    f,
                    "a JSON string of at most {MAX_METADATA_VALUE_BYTES} bytes"
                )
            }

            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                if v.len() > MAX_METADATA_VALUE_BYTES {
                    return Err(de::Error::custom(format!(
                        "string length ({} bytes) exceeds maximum allowed {MAX_METADATA_VALUE_BYTES} bytes",
                        v.len()
                    )));
                }
                Ok(ValidatedDiscardedMetadataValue(v.len()))
            }
        }

        deserializer.deserialize_str(DiscardStrVisitor)
    }
}

/// Deserialize (or stream-validate without retaining values when `retain == false`) a metadata
/// JSON object of `String -> String` while strictly rejecting duplicate keys and enforcing
/// `MAX_METADATA_ENTRIES`, per-entry string limits, next-token memory headroom probes,
/// fallible `try_reserve_exact`, and `MAX_METADATA_EXPANDED_BYTES` (`INV-2`, `INV-7`, `S2`).
pub(crate) fn deserialize_bounded_metadata_map_mode<'de, D>(
    deserializer: D,
    retain: bool,
    deferred_error: Option<&mut Option<ShardError>>,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedMetadataMapVisitor<'a> {
        retain: bool,
        deferred_error: Option<&'a mut Option<ShardError>>,
    }

    impl<'de> Visitor<'de> for BoundedMetadataMapVisitor<'_> {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a JSON object with at most {MAX_METADATA_ENTRIES} unique string keys and string values"
            )
        }

        fn visit_map<A>(mut self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out = BTreeMap::new();
            let mut seen_hashes: HashSet<[u8; 32]> = HashSet::new();
            let mut expanded_bytes: u64 = 0;
            let max_expanded = MAX_METADATA_EXPANDED_BYTES as u64;

            loop {
                if let Err(err) = probe_alloc_headroom(
                    METADATA_ENTRY_HEADROOM_BYTES,
                    "manifest source_metadata key",
                ) {
                    let msg = err.to_string();
                    record_deferred_err(&mut self.deferred_error, err);
                    return Err(de::Error::custom(msg));
                }

                if self.retain {
                    let Some(k) = map.next_key_seed(FallibleMetadataStringSeed::<
                        MAX_METADATA_KEY_BYTES,
                    > {
                        deferred_error: self.deferred_error.as_deref_mut(),
                        context: "manifest source_metadata key",
                    })?
                    else {
                        break;
                    };
                    if out.len() >= MAX_METADATA_ENTRIES {
                        return Err(de::Error::custom(format!(
                            "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
                        )));
                    }
                    if out.contains_key(&k) {
                        return Err(de::Error::custom(format!("duplicate JSON key '{k}'")));
                    }
                    if let Err(err) = probe_alloc_headroom(
                        METADATA_VALUE_DECODE_HEADROOM_BYTES,
                        "manifest source_metadata value",
                    ) {
                        let msg = err.to_string();
                        record_deferred_err(&mut self.deferred_error, err);
                        return Err(de::Error::custom(msg));
                    }
                    let v = map.next_value_seed(FallibleMetadataStringSeed::<
                        MAX_METADATA_VALUE_BYTES,
                    > {
                        deferred_error: self.deferred_error.as_deref_mut(),
                        context: "manifest source_metadata value",
                    })?;
                    let entry_cost =
                        metadata_entry_expanded_bytes(&k, &v).map_err(de::Error::custom)?;
                    expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                    if expanded_bytes > max_expanded {
                        return Err(de::Error::custom(format!(
                            "metadata expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {max_expanded} bytes"
                        )));
                    }
                    if let Err(err) = probe_alloc_headroom(
                        METADATA_ENTRY_HEADROOM_BYTES,
                        "manifest source_metadata map",
                    ) {
                        let msg = err.to_string();
                        record_deferred_err(&mut self.deferred_error, err);
                        return Err(de::Error::custom(msg));
                    }
                    out.insert(k, v);
                } else {
                    let Some(key_len) = map.next_key_seed(DiscardedMetadataKeySeed {
                        seen_hashes: &mut seen_hashes,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?
                    else {
                        break;
                    };
                    if let Err(err) = probe_alloc_headroom(
                        METADATA_VALUE_DECODE_HEADROOM_BYTES,
                        "manifest source_metadata value",
                    ) {
                        let msg = err.to_string();
                        record_deferred_err(&mut self.deferred_error, err);
                        return Err(de::Error::custom(msg));
                    }
                    let val_len = map.next_value::<ValidatedDiscardedMetadataValue>()?.0;
                    let entry_cost = (MAP_ENTRY_OVERHEAD_BYTES as u64)
                        .saturating_add(key_len as u64)
                        .saturating_add(val_len as u64);
                    expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                    if expanded_bytes > max_expanded {
                        return Err(de::Error::custom(format!(
                            "metadata expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {max_expanded} bytes"
                        )));
                    }
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(BoundedMetadataMapVisitor {
        retain,
        deferred_error,
    })
}

#[allow(dead_code)]
pub(crate) fn deserialize_bounded_metadata_map<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_metadata_map_mode(deserializer, true, None)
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

fn json_custom_err(context: impl Into<String>, msg: impl fmt::Display) -> ShardError {
    ShardError::json(
        context,
        <serde_json::Error as serde::de::Error>::custom(msg),
    )
}

fn fallible_push<T>(vec: &mut Vec<T>, item: T, max_len: usize, context: &str) -> Result<()> {
    if vec.len() >= max_len {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "{context} exceeds maximum allowed {max_len} entries"
        )));
    }
    if vec.len() == vec.capacity() {
        let old_cap = vec.capacity();
        let grow_by = if old_cap == 0 {
            16
        } else {
            (old_cap / 2).max(16)
        };
        let new_cap = old_cap.saturating_add(grow_by).min(max_len);
        let add_elems = new_cap - old_cap;
        vec.try_reserve_exact(add_elems)
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (new_cap as u64).saturating_mul(std::mem::size_of::<T>() as u64),
                context: context.to_string(),
            })?;
    }
    vec.push(item);
    Ok(())
}

/// Sink receiving decoded UTF-8 bytes from `SafetensorsJsonParser::read_string`.
enum StringSink<'a> {
    /// Validate UTF-8, JSON escapes, and `max_bytes` in O(1) stack memory without allocating.
    Discard {
        decoded_bytes: usize,
        max_bytes: usize,
        context: &'a str,
    },
    /// Stream-hash decoded UTF-8 bytes with BLAKE3-256 and track length in O(1) stack memory
    /// (zero heap allocation, used for key-uniqueness verification without retaining keys).
    HashAndCount {
        hasher: blake3::Hasher,
        decoded_bytes: usize,
        max_bytes: usize,
        preview: [u8; 64],
        preview_len: usize,
        context: &'a str,
    },
    /// Write into a fixed stack buffer (e.g. dtype or tensor object field name).
    Fixed {
        buf: &'a mut [u8],
        len: &'a mut usize,
        too_long_err: fn(usize, usize) -> ShardError,
    },
    /// Write into a fallible heap `String` capped at `max_bytes`.
    FallibleString {
        out: String,
        max_bytes: usize,
        context: &'a str,
    },
}

impl StringSink<'_> {
    fn push_bytes(&mut self, bytes: &[u8]) -> Result<()> {
        match self {
            Self::Discard {
                decoded_bytes,
                max_bytes,
                context,
            } => {
                let next = decoded_bytes.saturating_add(bytes.len());
                if next > *max_bytes {
                    return Err(json_custom_err(
                        *context,
                        format!(
                            "string length ({next} bytes) exceeds maximum allowed {} bytes",
                            *max_bytes
                        ),
                    ));
                }
                *decoded_bytes = next;
                Ok(())
            }
            Self::HashAndCount {
                hasher,
                decoded_bytes,
                max_bytes,
                preview,
                preview_len,
                context,
            } => {
                let next = decoded_bytes.saturating_add(bytes.len());
                if next > *max_bytes {
                    return Err(json_custom_err(
                        *context,
                        format!(
                            "string length ({next} bytes) exceeds maximum allowed {} bytes",
                            *max_bytes
                        ),
                    ));
                }
                if *preview_len < preview.len() {
                    let take = (preview.len() - *preview_len).min(bytes.len());
                    preview[*preview_len..*preview_len + take].copy_from_slice(&bytes[..take]);
                    *preview_len += take;
                }
                hasher.update(bytes);
                *decoded_bytes = next;
                Ok(())
            }
            Self::Fixed {
                buf,
                len,
                too_long_err,
            } => {
                let cur = **len;
                let next = cur.saturating_add(bytes.len());
                if next > buf.len() {
                    return Err(too_long_err(next, buf.len()));
                }
                buf[cur..next].copy_from_slice(bytes);
                **len = next;
                Ok(())
            }
            Self::FallibleString {
                out,
                max_bytes,
                context,
            } => {
                let next = out.len().saturating_add(bytes.len());
                if next > *max_bytes {
                    return Err(json_custom_err(
                        *context,
                        format!(
                            "string length ({next} bytes) exceeds maximum allowed {} bytes",
                            *max_bytes
                        ),
                    ));
                }
                if out.capacity() < next {
                    let old_cap = out.capacity();
                    let target = old_cap
                        .saturating_add((old_cap / 2).max(64))
                        .max(next)
                        .min(*max_bytes);
                    out.try_reserve_exact(target - out.len()).map_err(|_| {
                        ShardError::MemoryLimitExceeded {
                            requested_bytes: target as u64,
                            context: (*context).to_string(),
                        }
                    })?;
                }
                // SAFETY: `SafetensorsJsonParser` only emits validated UTF-8 slices.
                let s = std::str::from_utf8(bytes).map_err(|e| {
                    ShardError::InvalidSafetensorsHeader(format!("header is not valid UTF-8: {e}"))
                })?;
                out.push_str(s);
                Ok(())
            }
        }
    }
}

fn tensor_name_too_long(actual: usize, max: usize) -> ShardError {
    ShardError::InvalidSafetensorsHeader(format!(
        "tensor name length ({actual} bytes) exceeds maximum allowed {max} bytes"
    ))
}

fn dtype_too_long(_actual: usize, _max: usize) -> ShardError {
    ShardError::UnknownDtype("<oversized dtype>".to_string())
}

fn tensor_field_too_long(_actual: usize, _max: usize) -> ShardError {
    ShardError::InvalidSafetensorsHeader("unknown oversized field in tensor descriptor".to_string())
}

struct ParsedTensorFields {
    dtype: TensorDtype,
    shape: [u64; MAX_TENSOR_RANK],
    shape_len: usize,
    data_offsets: [u64; 2],
}

/// Zero-copy, streaming RFC-8259 JSON parser dedicated to `safetensors` binary headers (`INV-7`, `S2`).
///
/// Uses a single fixed 64 KiB `BufReader` without buffering raw header bytes, validates strict
/// UTF-8 and JSON syntax, parses `dtype` and `shape` directly into stack buffers, discards
/// unretained `__metadata__` value strings in O(1) memory, and supports both verification-guided
/// early rejection and fallible source-mode parsing.
struct SafetensorsJsonParser<R: Read> {
    reader: BufReader<R>,
    peeked: Option<u8>,
    context: String,
    path: std::path::PathBuf,
}

impl<R: Read> SafetensorsJsonParser<R> {
    fn new(reader: R, path: &Path) -> Self {
        Self {
            reader: BufReader::with_capacity(HEADER_STREAM_BUF_BYTES, reader),
            peeked: None,
            context: format!("safetensors header {}", path.display()),
            path: path.to_path_buf(),
        }
    }

    fn into_inner(self) -> R {
        self.reader.into_inner()
    }

    fn syntax_err(&self, msg: impl fmt::Display) -> ShardError {
        json_custom_err(&self.context, msg)
    }

    fn next_byte(&mut self) -> Result<Option<u8>> {
        if let Some(b) = self.peeked.take() {
            return Ok(Some(b));
        }
        loop {
            match self.reader.fill_buf() {
                Ok([]) => return Ok(None),
                Ok(buf) => {
                    let b = buf[0];
                    self.reader.consume(1);
                    return Ok(Some(b));
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(ShardError::io(&self.path, e)),
            }
        }
    }

    fn peek_byte(&mut self) -> Result<Option<u8>> {
        if self.peeked.is_none() {
            self.peeked = self.next_byte()?;
        }
        Ok(self.peeked)
    }

    fn skip_ws(&mut self) -> Result<()> {
        while let Some(b) = self.peek_byte()? {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                let _ = self.next_byte()?;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn expect_byte(&mut self, expected: u8) -> Result<()> {
        self.skip_ws()?;
        match self.next_byte()? {
            Some(b) if b == expected => Ok(()),
            Some(other) => Err(self.syntax_err(format!(
                "expected '{}', found byte 0x{other:02x}",
                expected as char
            ))),
            None => Err(self.syntax_err(format!(
                "unexpected EOF while expecting '{}'",
                expected as char
            ))),
        }
    }

    fn read_hex4(&mut self) -> Result<u16> {
        let mut val: u16 = 0;
        for _ in 0..4 {
            let b = self
                .next_byte()?
                .ok_or_else(|| self.syntax_err("unexpected EOF in \\uXXXX escape"))?;
            let digit = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                _ => {
                    return Err(self.syntax_err("invalid hex digit in \\uXXXX escape"));
                }
            };
            val = (val << 4) | u16::from(digit);
        }
        Ok(val)
    }

    fn read_string(&mut self, sink: &mut StringSink<'_>) -> Result<()> {
        self.expect_byte(b'"')?;
        loop {
            // Fast path: scan contiguous safe ASCII runs directly from `BufReader`'s buffer
            // without per-byte function calls or UTF-8 re-checks.
            if self.peeked.is_none() {
                let (run_len, closed_quote) = loop {
                    match self.reader.fill_buf() {
                        Ok([]) => {
                            return Err(self.syntax_err("EOF while parsing a string"));
                        }
                        Ok(buf) => {
                            let mut idx = 0usize;
                            while idx < buf.len() {
                                let b = buf[idx];
                                if !(0x20..0x80).contains(&b) || b == b'"' || b == b'\\' {
                                    break;
                                }
                                idx += 1;
                            }
                            if idx > 0 {
                                sink.push_bytes(&buf[..idx])?;
                            }
                            let closed = idx < buf.len() && buf[idx] == b'"';
                            break (idx, closed);
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                        Err(e) => return Err(ShardError::io(&self.path, e)),
                    }
                };
                if closed_quote {
                    self.reader.consume(run_len + 1);
                    return Ok(());
                }
                if run_len > 0 {
                    self.reader.consume(run_len);
                    continue;
                }
            }

            let b = self
                .next_byte()?
                .ok_or_else(|| self.syntax_err("EOF while parsing a string"))?;
            match b {
                b'"' => return Ok(()),
                b'\\' => {
                    let esc = self
                        .next_byte()?
                        .ok_or_else(|| self.syntax_err("EOF while parsing escape sequence"))?;
                    match esc {
                        b'"' => sink.push_bytes(b"\"")?,
                        b'\\' => sink.push_bytes(b"\\")?,
                        b'/' => sink.push_bytes(b"/")?,
                        b'b' => sink.push_bytes(&[0x08])?,
                        b'f' => sink.push_bytes(&[0x0C])?,
                        b'n' => sink.push_bytes(b"\n")?,
                        b'r' => sink.push_bytes(b"\r")?,
                        b't' => sink.push_bytes(b"\t")?,
                        b'u' => {
                            let code = self.read_hex4()?;
                            let ch = if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate MUST be followed by `\u` + low surrogate.
                                match (self.next_byte()?, self.next_byte()?) {
                                    (Some(b'\\'), Some(b'u')) => {}
                                    _ => {
                                        return Err(self
                                            .syntax_err("lone leading surrogate in JSON string"));
                                    }
                                }
                                let low = self.read_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(self
                                        .syntax_err("invalid trailing surrogate in JSON string"));
                                }
                                let combined = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                char::from_u32(combined).ok_or_else(|| {
                                    self.syntax_err("invalid Unicode scalar from surrogate pair")
                                })?
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(
                                    self.syntax_err("lone trailing surrogate in JSON string")
                                );
                            } else {
                                char::from_u32(u32::from(code)).ok_or_else(|| {
                                    self.syntax_err("invalid Unicode scalar in \\uXXXX escape")
                                })?
                            };
                            let mut utf8 = [0u8; 4];
                            let s = ch.encode_utf8(&mut utf8);
                            sink.push_bytes(s.as_bytes())?;
                        }
                        _ => {
                            return Err(self.syntax_err("invalid JSON string escape sequence"));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(self.syntax_err("unescaped control character in JSON string"));
                }
                0x20..=0x7F => {
                    sink.push_bytes(&[b])?;
                }
                _ => {
                    // Multi-byte UTF-8 sequence validated directly on stack.
                    let seq_len = match b {
                        0xC2..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF4 => 4,
                        _ => {
                            return Err(ShardError::InvalidSafetensorsHeader(
                                "header is not valid UTF-8: invalid leading UTF-8 byte".to_string(),
                            ));
                        }
                    };
                    let mut utf8_buf = [0u8; 4];
                    utf8_buf[0] = b;
                    for slot in &mut utf8_buf[1..seq_len] {
                        *slot = self.next_byte()?.ok_or_else(|| {
                            ShardError::InvalidSafetensorsHeader(
                                "header is not valid UTF-8: truncated multi-byte sequence"
                                    .to_string(),
                            )
                        })?;
                    }
                    if std::str::from_utf8(&utf8_buf[..seq_len]).is_err() {
                        return Err(ShardError::InvalidSafetensorsHeader(
                            "header is not valid UTF-8".to_string(),
                        ));
                    }
                    sink.push_bytes(&utf8_buf[..seq_len])?;
                }
            }
        }
    }

    fn read_u64(&mut self) -> Result<u64> {
        self.skip_ws()?;
        let first = self
            .next_byte()?
            .ok_or_else(|| self.syntax_err("EOF while parsing unsigned integer"))?;
        if !first.is_ascii_digit() {
            return Err(self.syntax_err(format!(
                "expected unsigned integer digit, found byte 0x{first:02x}"
            )));
        }
        let mut val = u64::from(first - b'0');
        if first == b'0' {
            if let Some(next) = self.peek_byte()? {
                if next.is_ascii_digit() {
                    return Err(self.syntax_err("leading zeros are not permitted in JSON numbers"));
                }
            }
            return Ok(0);
        }
        while let Some(b) = self.peek_byte()? {
            if b.is_ascii_digit() {
                let _ = self.next_byte()?;
                val = val
                    .checked_mul(10)
                    .and_then(|v| v.checked_add(u64::from(b - b'0')))
                    .ok_or_else(|| self.syntax_err("u64 overflow in JSON number"))?;
            } else {
                break;
            }
        }
        Ok(val)
    }

    fn parse_metadata_object(
        &mut self,
        retain: bool,
        metadata_out: &mut BTreeMap<String, String>,
    ) -> Result<()> {
        self.expect_byte(b'{')?;
        self.skip_ws()?;
        if self.peek_byte()? == Some(b'}') {
            let _ = self.next_byte()?;
            return Ok(());
        }

        let mut seen_key_hashes: HashSet<[u8; 32]> = HashSet::new();
        let mut expanded_bytes: u64 = 0;
        let max_expanded = MAX_METADATA_EXPANDED_BYTES as u64;

        loop {
            if retain {
                if metadata_out.len() >= MAX_METADATA_ENTRIES {
                    return Err(self.syntax_err(format!(
                        "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
                    )));
                }
                let remaining_key_budget = max_expanded
                    .saturating_sub(expanded_bytes)
                    .saturating_sub(MAP_ENTRY_OVERHEAD_BYTES as u64);
                let key_limit =
                    usize::try_from(remaining_key_budget).unwrap_or(MAX_METADATA_EXPANDED_BYTES);
                let mut key_sink = StringSink::FallibleString {
                    out: String::new(),
                    max_bytes: key_limit,
                    context: "safetensors __metadata__ key",
                };
                self.read_string(&mut key_sink)?;
                let key = match key_sink {
                    StringSink::FallibleString { out, .. } => out,
                    _ => unreachable!(),
                };
                self.expect_byte(b':')?;

                if metadata_out.contains_key(&key) {
                    return Err(self.syntax_err(format!("duplicate JSON key '{key}'")));
                }
                let remaining_val_budget = max_expanded
                    .saturating_sub(expanded_bytes)
                    .saturating_sub(MAP_ENTRY_OVERHEAD_BYTES as u64)
                    .saturating_sub(key.len() as u64);
                let val_limit =
                    usize::try_from(remaining_val_budget).unwrap_or(MAX_METADATA_EXPANDED_BYTES);
                let mut val_sink = StringSink::FallibleString {
                    out: String::new(),
                    max_bytes: val_limit,
                    context: "safetensors __metadata__ value",
                };
                self.read_string(&mut val_sink)?;
                let val = match val_sink {
                    StringSink::FallibleString { out, .. } => out,
                    _ => unreachable!(),
                };
                let entry_cost = metadata_entry_expanded_bytes(&key, &val)?;
                expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                if expanded_bytes > max_expanded {
                    return Err(self.syntax_err(format!(
                        "metadata expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {max_expanded} bytes"
                    )));
                }
                probe_alloc_headroom(METADATA_ENTRY_HEADROOM_BYTES, "safetensors __metadata__ map")?;
                metadata_out.insert(key, val);
            } else {
                // Stream-validate key and value in O(1) per-entry memory using BLAKE3-256 key
                // digests (~192 KiB worst case for MAX_METADATA_ENTRIES) and enforce the EXACT
                // same entry-count and expanded-byte policy as `retain == true` (`INV-2`, `INV-7`).
                if seen_key_hashes.len() >= MAX_METADATA_ENTRIES {
                    return Err(self.syntax_err(format!(
                        "metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
                    )));
                }
                let remaining_key_budget = max_expanded
                    .saturating_sub(expanded_bytes)
                    .saturating_sub(MAP_ENTRY_OVERHEAD_BYTES as u64);
                let key_limit =
                    usize::try_from(remaining_key_budget).unwrap_or(MAX_METADATA_EXPANDED_BYTES);
                let mut key_sink = StringSink::HashAndCount {
                    hasher: blake3::Hasher::new(),
                    decoded_bytes: 0,
                    max_bytes: key_limit,
                    preview: [0u8; 64],
                    preview_len: 0,
                    context: "safetensors __metadata__ key",
                };
                self.read_string(&mut key_sink)?;
                let (key_hash, key_len, preview, preview_len) = match key_sink {
                    StringSink::HashAndCount {
                        hasher,
                        decoded_bytes,
                        preview,
                        preview_len,
                        ..
                    } => (
                        *hasher.finalize().as_bytes(),
                        decoded_bytes,
                        preview,
                        preview_len,
                    ),
                    _ => unreachable!(),
                };
                self.expect_byte(b':')?;

                if seen_key_hashes.contains(&key_hash) {
                    let preview_str = String::from_utf8_lossy(&preview[..preview_len]);
                    return Err(self.syntax_err(format!("duplicate JSON key '{preview_str}'")));
                }
                seen_key_hashes.try_reserve(1).map_err(|_| {
                    ShardError::MemoryLimitExceeded {
                        requested_bytes: (seen_key_hashes.len().saturating_add(1) as u64)
                            .saturating_mul(32),
                        context: "safetensors __metadata__ key index".to_string(),
                    }
                })?;
                seen_key_hashes.insert(key_hash);

                let remaining_val_budget = max_expanded
                    .saturating_sub(expanded_bytes)
                    .saturating_sub(MAP_ENTRY_OVERHEAD_BYTES as u64)
                    .saturating_sub(key_len as u64);
                let val_limit =
                    usize::try_from(remaining_val_budget).unwrap_or(MAX_METADATA_EXPANDED_BYTES);
                let mut val_sink = StringSink::Discard {
                    decoded_bytes: 0,
                    max_bytes: val_limit,
                    context: "safetensors __metadata__ value",
                };
                self.read_string(&mut val_sink)?;
                let val_len = match val_sink {
                    StringSink::Discard { decoded_bytes, .. } => decoded_bytes,
                    _ => unreachable!(),
                };
                let entry_cost = (MAP_ENTRY_OVERHEAD_BYTES as u64)
                    .saturating_add(key_len as u64)
                    .saturating_add(val_len as u64);
                expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                if expanded_bytes > max_expanded {
                    return Err(self.syntax_err(format!(
                        "metadata expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {max_expanded} bytes"
                    )));
                }
            }

            self.skip_ws()?;
            match self.next_byte()? {
                Some(b',') => continue,
                Some(b'}') => return Ok(()),
                Some(other) => {
                    return Err(self.syntax_err(format!(
                        "expected ',' or '}}' in __metadata__, found byte 0x{other:02x}"
                    )));
                }
                None => {
                    return Err(self.syntax_err("unexpected EOF inside __metadata__"));
                }
            }
        }
    }

    fn parse_tensor_fields(&mut self) -> Result<ParsedTensorFields> {
        self.expect_byte(b'{')?;
        self.skip_ws()?;
        if self.peek_byte()? == Some(b'}') {
            return Err(self.syntax_err("missing required field 'dtype' in tensor descriptor"));
        }

        let mut dtype: Option<TensorDtype> = None;
        let mut shape: Option<([u64; MAX_TENSOR_RANK], usize)> = None;
        let mut data_offsets: Option<[u64; 2]> = None;

        let mut field_buf = [0u8; 32];
        let mut dtype_buf = [0u8; 16];

        loop {
            let mut field_len = 0usize;
            {
                let mut sink = StringSink::Fixed {
                    buf: &mut field_buf,
                    len: &mut field_len,
                    too_long_err: tensor_field_too_long,
                };
                self.read_string(&mut sink)?;
            }
            self.expect_byte(b':')?;

            match &field_buf[..field_len] {
                b"dtype" => {
                    if dtype.is_some() {
                        return Err(self.syntax_err("duplicate field 'dtype'"));
                    }
                    let mut dlen = 0usize;
                    {
                        let mut sink = StringSink::Fixed {
                            buf: &mut dtype_buf,
                            len: &mut dlen,
                            too_long_err: dtype_too_long,
                        };
                        self.read_string(&mut sink)?;
                    }
                    let dstr = std::str::from_utf8(&dtype_buf[..dlen])
                        .map_err(|_| ShardError::UnknownDtype("<non-utf8>".to_string()))?;
                    dtype = Some(TensorDtype::from_str(dstr)?);
                }
                b"shape" => {
                    if shape.is_some() {
                        return Err(self.syntax_err("duplicate field 'shape'"));
                    }
                    self.expect_byte(b'[')?;
                    self.skip_ws()?;
                    let mut dims = [0u64; MAX_TENSOR_RANK];
                    let mut n_dims = 0usize;
                    if self.peek_byte()? == Some(b']') {
                        let _ = self.next_byte()?;
                    } else {
                        loop {
                            let dim = self.read_u64()?;
                            if n_dims >= MAX_TENSOR_RANK {
                                return Err(self.syntax_err(format!(
                                    "tensor rank exceeds maximum allowed {MAX_TENSOR_RANK}"
                                )));
                            }
                            dims[n_dims] = dim;
                            n_dims += 1;
                            self.skip_ws()?;
                            match self.next_byte()? {
                                Some(b',') => continue,
                                Some(b']') => break,
                                Some(other) => {
                                    return Err(self.syntax_err(format!(
                                        "expected ',' or ']' in shape, found byte 0x{other:02x}"
                                    )));
                                }
                                None => return Err(self.syntax_err("unexpected EOF inside shape")),
                            }
                        }
                    }
                    shape = Some((dims, n_dims));
                }
                b"data_offsets" => {
                    if data_offsets.is_some() {
                        return Err(self.syntax_err("duplicate field 'data_offsets'"));
                    }
                    self.expect_byte(b'[')?;
                    let start = self.read_u64()?;
                    self.expect_byte(b',')?;
                    let end = self.read_u64()?;
                    self.expect_byte(b']')?;
                    data_offsets = Some([start, end]);
                }
                other => {
                    let unknown = String::from_utf8_lossy(other);
                    return Err(self.syntax_err(format!(
                        "unexpected field '{unknown}' in safetensors tensor descriptor"
                    )));
                }
            }

            self.skip_ws()?;
            match self.next_byte()? {
                Some(b',') => continue,
                Some(b'}') => break,
                Some(other) => {
                    return Err(self.syntax_err(format!(
                        "expected ',' or '}}' in tensor descriptor, found byte 0x{other:02x}"
                    )));
                }
                None => return Err(self.syntax_err("unexpected EOF inside tensor descriptor")),
            }
        }

        let dtype = dtype.ok_or_else(|| self.syntax_err("missing field 'dtype'"))?;
        let (shape, shape_len) = shape.ok_or_else(|| self.syntax_err("missing field 'shape'"))?;
        let data_offsets =
            data_offsets.ok_or_else(|| self.syntax_err("missing field 'data_offsets'"))?;

        Ok(ParsedTensorFields {
            dtype,
            shape,
            shape_len,
            data_offsets,
        })
    }

    fn finish_trailing_ws(&mut self) -> Result<()> {
        self.skip_ws()?;
        if let Some(extra) = self.next_byte()? {
            return Err(self.syntax_err(format!(
                "trailing byte 0x{extra:02x} after safetensors header JSON object"
            )));
        }
        Ok(())
    }
}

fn validate_header_framing(header_len: u64, file_len: u64) -> Result<(u64, u64)> {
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
    Ok((data_start, file_len - data_start))
}

fn validate_tight_intervals<'a, F>(
    intervals: &mut [(u64, u64, usize)],
    data_len: u64,
    name_for: F,
) -> Result<()>
where
    F: Fn(usize) -> &'a str,
{
    intervals.sort_unstable_by_key(|&(start, end, _)| (start, end));
    let mut cursor: u64 = 0;
    let mut prev_idx: Option<usize> = None;
    for &(start, end, idx) in intervals.iter() {
        if start < cursor {
            return Err(ShardError::OverlappingTensorData {
                tensor_a: prev_idx.map_or("<start>", &name_for).to_string(),
                tensor_b: name_for(idx).to_string(),
            });
        }
        if start > cursor {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "unreferenced gap [{cursor}, {start}) before tensor '{}'",
                name_for(idx)
            )));
        }
        cursor = end;
        prev_idx = Some(idx);
    }
    if cursor != data_len {
        return Err(ShardError::InvalidSafetensorsHeader(format!(
            "trailing unreferenced bytes in data section: tensors cover {cursor} bytes, file has {data_len}"
        )));
    }
    Ok(())
}

/// Stream-parse and verify a `safetensors` header directly against a pinned, strictly sorted
/// `expected` tensor list (`INV-2`, `INV-7`, `S2`).
///
/// Rejects on the **very first** unknown, excess, duplicate, or mismatched tensor BEFORE
/// scanning or allocating the remainder of the header, and validates unretained `__metadata__`
/// values in O(1) memory.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_safetensors_header_for_expected<R: Read>(
    reader: R,
    header_len: u64,
    file_len: u64,
    path: &Path,
    shard_id: &str,
    expected: &[ExpectedTensor],
    retain_metadata: bool,
) -> Result<(VerifiedExpectedHeader, R)> {
    let (data_start, data_len) = validate_header_framing(header_len, file_len)?;

    let mut seen: Vec<bool> = Vec::new();
    seen.try_reserve_exact(expected.len())
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: expected.len() as u64,
            context: "verification expected tensor bitset".to_string(),
        })?;
    seen.resize(expected.len(), false);

    let mut ordered_offsets: Vec<(u64, u64, usize)> = Vec::new();
    ordered_offsets
        .try_reserve_exact(expected.len())
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (expected.len() as u64).saturating_mul(std::mem::size_of::<(
                u64,
                u64,
                usize,
            )>() as u64),
            context: "verification tensor interval table".to_string(),
        })?;

    let mut key_buf = Vec::new();
    key_buf
        .try_reserve_exact(MAX_TENSOR_NAME_BYTES)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: MAX_TENSOR_NAME_BYTES as u64,
            context: "safetensors key scratch buffer".to_string(),
        })?;
    key_buf.resize(MAX_TENSOR_NAME_BYTES, 0);

    let mut parser = SafetensorsJsonParser::new(reader, path);
    parser.expect_byte(b'{')?;
    parser.skip_ws()?;

    let mut saw_metadata = false;
    let mut metadata = BTreeMap::new();
    let mut seen_count: usize = 0;

    if parser.peek_byte()? == Some(b'}') {
        let _ = parser.next_byte()?;
    } else {
        loop {
            let mut key_len = 0usize;
            {
                let mut sink = StringSink::Fixed {
                    buf: &mut key_buf,
                    len: &mut key_len,
                    too_long_err: tensor_name_too_long,
                };
                parser.read_string(&mut sink)?;
            }
            let key = std::str::from_utf8(&key_buf[..key_len]).map_err(|e| {
                ShardError::InvalidSafetensorsHeader(format!("header is not valid UTF-8: {e}"))
            })?;
            parser.expect_byte(b':')?;

            if key == "__metadata__" {
                if saw_metadata {
                    return Err(ShardError::InvalidSafetensorsHeader(
                        "duplicate '__metadata__' key in safetensors header".to_string(),
                    ));
                }
                saw_metadata = true;
                parser.parse_metadata_object(retain_metadata, &mut metadata)?;
            } else {
                if key.is_empty() {
                    return Err(ShardError::InvalidSafetensorsHeader(
                        "tensor name must not be empty".to_string(),
                    ));
                }

                // Early rejection on first unknown or excess tensor BEFORE reading value or rest of header.
                let Ok(exp_idx) = expected.binary_search_by(|t| t.name.as_str().cmp(key)) else {
                    return Err(ShardError::TensorListMismatch {
                        shard_id: shard_id.to_string(),
                        details: format!("unexpected extra tensor '{key}'"),
                    });
                };
                if seen[exp_idx] {
                    return Err(ShardError::DuplicateTensor(key.to_string()));
                }
                if seen_count >= expected.len() {
                    return Err(ShardError::TensorListMismatch {
                        shard_id: shard_id.to_string(),
                        details: format!(
                            "unexpected extra tensor '{key}' (header exceeds expected {} tensor(s))",
                            expected.len()
                        ),
                    });
                }

                let fields = parser.parse_tensor_fields()?;
                let shape_slice = &fields.shape[..fields.shape_len];
                let [start, end] = fields.data_offsets;

                if start > end || end > data_len {
                    return Err(ShardError::InvalidTensorBounds {
                        tensor: key.to_string(),
                        start,
                        end,
                        data_len,
                    });
                }
                let expected_bytes = fields.dtype.checked_byte_len(shape_slice)?;
                let actual_bytes = end - start;
                if actual_bytes != expected_bytes {
                    return Err(ShardError::TensorByteLengthMismatch {
                        tensor: key.to_string(),
                        expected: expected_bytes,
                        actual: actual_bytes,
                    });
                }

                let exp = &expected[exp_idx];
                if fields.dtype != exp.dtype {
                    return Err(ShardError::TensorListMismatch {
                        shard_id: shard_id.to_string(),
                        details: format!(
                            "tensor '{}' dtype mismatch: expected {}, found {}",
                            exp.name, exp.dtype, fields.dtype
                        ),
                    });
                }
                if shape_slice != exp.shape.as_slice() {
                    return Err(ShardError::TensorListMismatch {
                        shard_id: shard_id.to_string(),
                        details: format!(
                            "tensor '{}' shape mismatch: expected {:?}, found {:?}",
                            exp.name, exp.shape, shape_slice
                        ),
                    });
                }
                if actual_bytes != exp.byte_len {
                    return Err(ShardError::TensorListMismatch {
                        shard_id: shard_id.to_string(),
                        details: format!(
                            "tensor '{}' byte_len mismatch: expected {}, found {}",
                            exp.name, exp.byte_len, actual_bytes
                        ),
                    });
                }

                seen[exp_idx] = true;
                seen_count += 1;
                ordered_offsets.push((start, end, exp_idx));
            }

            parser.skip_ws()?;
            match parser.next_byte()? {
                Some(b',') => continue,
                Some(b'}') => break,
                Some(other) => {
                    return Err(parser.syntax_err(format!(
                        "expected ',' or '}}' in safetensors header, found byte 0x{other:02x}"
                    )));
                }
                None => {
                    return Err(parser.syntax_err("unexpected EOF inside safetensors header"));
                }
            }
        }
    }

    parser.finish_trailing_ws()?;

    if seen_count != expected.len() {
        for (idx, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                return Err(ShardError::TensorListMismatch {
                    shard_id: shard_id.to_string(),
                    details: format!("missing required tensor '{}'", expected[idx].name),
                });
            }
        }
    }

    validate_tight_intervals(&mut ordered_offsets, data_len, |idx| {
        expected[idx].name.as_str()
    })?;

    let inner = parser.into_inner();
    Ok((
        VerifiedExpectedHeader {
            header_len,
            data_start,
            file_len,
            metadata,
            ordered_offsets,
        },
        inner,
    ))
}

/// Stream-parse a `safetensors` header in source mode into a single sorted, deduplicated,
/// interval-verified fallible `Vec<TensorDescriptor>` under a live `SourceDescriptorBudget` (`INV-7`, `S2`).
fn parse_safetensors_header_reader_source<R: Read>(
    reader: R,
    header_len: u64,
    file_len: u64,
    path: &Path,
    retain_metadata: bool,
    budget: &mut SourceDescriptorBudget,
) -> Result<ParsedSourceHeader> {
    let (data_start, data_len) = validate_header_framing(header_len, file_len)?;

    let mut key_buf = Vec::new();
    key_buf
        .try_reserve_exact(MAX_TENSOR_NAME_BYTES)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: MAX_TENSOR_NAME_BYTES as u64,
            context: "safetensors key scratch buffer".to_string(),
        })?;
    key_buf.resize(MAX_TENSOR_NAME_BYTES, 0);

    let mut parser = SafetensorsJsonParser::new(reader, path);
    parser.expect_byte(b'{')?;
    parser.skip_ws()?;

    let mut saw_metadata = false;
    let mut metadata = BTreeMap::new();
    let mut tensors: Vec<TensorDescriptor> = Vec::new();

    if parser.peek_byte()? == Some(b'}') {
        let _ = parser.next_byte()?;
    } else {
        loop {
            let mut key_len = 0usize;
            {
                let mut sink = StringSink::Fixed {
                    buf: &mut key_buf,
                    len: &mut key_len,
                    too_long_err: tensor_name_too_long,
                };
                parser.read_string(&mut sink)?;
            }
            let key = std::str::from_utf8(&key_buf[..key_len]).map_err(|e| {
                ShardError::InvalidSafetensorsHeader(format!("header is not valid UTF-8: {e}"))
            })?;
            parser.expect_byte(b':')?;

            if key == "__metadata__" {
                if saw_metadata {
                    return Err(ShardError::InvalidSafetensorsHeader(
                        "duplicate '__metadata__' key in safetensors header".to_string(),
                    ));
                }
                saw_metadata = true;
                parser.parse_metadata_object(retain_metadata, &mut metadata)?;
            } else {
                if key.is_empty() {
                    return Err(ShardError::InvalidSafetensorsHeader(
                        "tensor name must not be empty".to_string(),
                    ));
                }

                let fields = parser.parse_tensor_fields()?;
                let shape_slice = &fields.shape[..fields.shape_len];
                let [start, end] = fields.data_offsets;

                if start > end || end > data_len {
                    return Err(ShardError::InvalidTensorBounds {
                        tensor: key.to_string(),
                        start,
                        end,
                        data_len,
                    });
                }
                let expected_bytes = fields.dtype.checked_byte_len(shape_slice)?;
                let actual_bytes = end - start;
                if actual_bytes != expected_bytes {
                    return Err(ShardError::TensorByteLengthMismatch {
                        tensor: key.to_string(),
                        expected: expected_bytes,
                        actual: actual_bytes,
                    });
                }

                // Charge cumulative budget BEFORE allocating owned name/shape or growing `tensors`.
                budget.charge_tensor(key.len(), fields.shape_len, path)?;

                let mut owned_name = String::new();
                owned_name.try_reserve_exact(key.len()).map_err(|_| {
                    ShardError::MemoryLimitExceeded {
                        requested_bytes: key.len() as u64,
                        context: "safetensors tensor name".to_string(),
                    }
                })?;
                owned_name.push_str(key);

                let mut owned_shape = Vec::new();
                if fields.shape_len > 0 {
                    owned_shape
                        .try_reserve_exact(fields.shape_len)
                        .map_err(|_| ShardError::MemoryLimitExceeded {
                            requested_bytes: (fields.shape_len as u64) * 8,
                            context: "safetensors tensor shape".to_string(),
                        })?;
                    owned_shape.extend_from_slice(shape_slice);
                }

                fallible_push(
                    &mut tensors,
                    TensorDescriptor {
                        name: owned_name,
                        dtype: fields.dtype,
                        shape: owned_shape,
                        data_offsets: (start, end),
                    },
                    MAX_TOTAL_TENSORS,
                    "safetensors tensor descriptors",
                )?;
            }

            parser.skip_ws()?;
            match parser.next_byte()? {
                Some(b',') => continue,
                Some(b'}') => break,
                Some(other) => {
                    return Err(parser.syntax_err(format!(
                        "expected ',' or '}}' in safetensors header, found byte 0x{other:02x}"
                    )));
                }
                None => {
                    return Err(parser.syntax_err("unexpected EOF inside safetensors header"));
                }
            }
        }
    }

    parser.finish_trailing_ws()?;

    // Sort in-place by tensor name and reject any duplicate keys (zero extra allocation).
    tensors.sort_unstable_by(|a, b| a.name.cmp(&b.name));
    for win in tensors.windows(2) {
        if win[0].name == win[1].name {
            return Err(ShardError::DuplicateTensor(win[0].name.clone()));
        }
    }

    // Validate tight, non-overlapping coverage of [0, data_len) with fallible allocation.
    let mut intervals: Vec<(u64, u64, usize)> = Vec::new();
    intervals
        .try_reserve_exact(tensors.len())
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: (tensors.len() as u64).saturating_mul(std::mem::size_of::<(
                u64,
                u64,
                usize,
            )>() as u64),
            context: "safetensors interval check".to_string(),
        })?;
    for (idx, t) in tensors.iter().enumerate() {
        intervals.push((t.data_offsets.0, t.data_offsets.1, idx));
    }
    validate_tight_intervals(&mut intervals, data_len, |idx| tensors[idx].name.as_str())?;

    Ok(ParsedSourceHeader {
        header_len,
        data_start,
        file_len,
        metadata,
        tensors,
    })
}

/// Stream-parse a source `safetensors` file header directly from `file` without buffering the
/// full raw header JSON in RAM, charging `budget` live across files (`INV-7`, `S2`).
pub(crate) fn parse_safetensors_header_for_source(
    file: &mut File,
    path: &Path,
    budget: &mut SourceDescriptorBudget,
) -> Result<ParsedSourceHeader> {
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
    let _ = validate_header_framing(header_len, file_len)?;

    let limited = file.take(header_len);
    parse_safetensors_header_reader_source(limited, header_len, file_len, path, true, budget)
}

/// Parse and strictly validate a `safetensors` binary header from already-read header bytes (`S2`).
pub fn parse_safetensors_header_bytes(
    header_bytes: &[u8],
    file_len: u64,
    path: &Path,
) -> Result<SafetensorsHeader> {
    let header_len = header_bytes.len() as u64;
    let mut budget =
        SourceDescriptorBudget::new(MAX_SAFETENSORS_HEADER_BYTES, MAX_MANIFEST_EXPANDED_BYTES);
    let parsed = parse_safetensors_header_reader_source(
        Cursor::new(header_bytes),
        header_len,
        file_len,
        path,
        true,
        &mut budget,
    )?;
    parsed_source_to_header(parsed)
}

/// Parse and strictly validate a `safetensors` binary header directly from an opened file (`S2`).
///
/// Streams the JSON header directly from `file` in fixed 64 KiB reads without buffering the
/// full raw header in memory, rejects duplicate JSON keys and excessive tensor ranks, validates
/// all tensor `dtype`, `shape`, overflow-safe byte sizes, in-bounds `data_offsets`, and exact
/// non-overlapping tight coverage of `[0, data_len)`.
pub fn parse_safetensors_header(file: &mut File, path: &Path) -> Result<SafetensorsHeader> {
    let mut budget =
        SourceDescriptorBudget::new(MAX_SAFETENSORS_HEADER_BYTES, MAX_MANIFEST_EXPANDED_BYTES);
    let parsed = parse_safetensors_header_for_source(file, path, &mut budget)?;
    parsed_source_to_header(parsed)
}

fn parsed_source_to_header(parsed: ParsedSourceHeader) -> Result<SafetensorsHeader> {
    let mut tensors = BTreeMap::new();
    for desc in parsed.tensors {
        let mut key = String::new();
        key.try_reserve_exact(desc.name.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: desc.name.len() as u64,
                context: "SafetensorsHeader map key".to_string(),
            })?;
        key.push_str(&desc.name);
        tensors.insert(key, desc);
    }
    Ok(SafetensorsHeader {
        header_len: parsed.header_len,
        data_start: parsed.data_start,
        file_len: parsed.file_len,
        metadata: parsed.metadata,
        tensors,
    })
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
    alloc_failed_bytes: Option<u64>,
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
            alloc_failed_bytes: None,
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
            let old_cap = self.buf.capacity();
            let target_cap = old_cap
                .saturating_add((old_cap / 2).max(4096))
                .max(needed)
                .min(self.max_bytes);
            if self
                .buf
                .try_reserve_exact(target_cap - self.buf.len())
                .is_err()
            {
                self.alloc_failed_bytes = Some(target_cap as u64);
                return Err(std::io::Error::other(
                    "memory allocation failed for header writer",
                ));
            }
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
        if let Some(requested_bytes) = writer.alloc_failed_bytes {
            return Err(ShardError::MemoryLimitExceeded {
                requested_bytes,
                context: "canonical safetensors header buffer".to_string(),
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

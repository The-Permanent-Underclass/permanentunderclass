use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, MapAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::Value;

use crate::error::{Result, ShardError};

/// Official Hugging Face `safetensors` (0.6.2) maximum JSON header size (`100,000,000` bytes).
pub const MAX_SAFETENSORS_HEADER_BYTES: u64 = 100_000_000;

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

/// Deserialize a JSON object of `String -> String` while strictly rejecting duplicate keys.
pub(crate) fn deserialize_unique_string_map<'de, D>(
    deserializer: D,
) -> std::result::Result<BTreeMap<String, String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct UniqueStringMapVisitor;

    impl<'de> Visitor<'de> for UniqueStringMapVisitor {
        type Value = BTreeMap<String, String>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object with unique string keys and string values")
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut out = BTreeMap::new();
            while let Some((k, v)) = map.next_entry::<String, String>()? {
                if out.insert(k.clone(), v).is_some() {
                    return Err(de::Error::custom(format!("duplicate JSON key '{k}'")));
                }
            }
            Ok(out)
        }
    }

    deserializer.deserialize_map(UniqueStringMapVisitor)
}

#[derive(Deserialize)]
struct UniqueStringMap(
    #[serde(deserialize_with = "deserialize_unique_string_map")] BTreeMap<String, String>,
);

#[derive(Deserialize)]
struct RawTensorInfo {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

struct ParsedRawHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorInfo>,
}

struct SafetensorsHeaderSeed<'a> {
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
        let mut metadata: Option<BTreeMap<String, String>> = None;
        let mut tensors: BTreeMap<String, RawTensorInfo> = BTreeMap::new();

        while let Some(key) = map.next_key::<String>()? {
            if key == "__metadata__" {
                if metadata.is_some() {
                    *self.header_error =
                        Some("duplicate '__metadata__' key in safetensors header".to_string());
                    return Err(de::Error::custom("duplicate '__metadata__' key"));
                }
                let parsed = map.next_value::<UniqueStringMap>()?;
                metadata = Some(parsed.0);
                continue;
            }

            if key.is_empty() {
                *self.header_error = Some("tensor name must not be empty".to_string());
                return Err(de::Error::custom("empty tensor name"));
            }

            if tensors.contains_key(&key) {
                *self.duplicate_tensor = Some(key.clone());
                return Err(de::Error::custom(format!("duplicate tensor key '{key}'")));
            }

            let info = map.next_value::<RawTensorInfo>()?;
            tensors.insert(key, info);
        }

        Ok(ParsedRawHeader {
            metadata: metadata.unwrap_or_default(),
            tensors,
        })
    }
}

/// Parse and strictly validate a `safetensors` binary header from already-read header bytes (`S2`).
///
/// Rejects duplicate JSON keys during streaming deserialization before any map collapsing,
/// validates all tensor `dtype`, `shape`, overflow-safe byte sizes, in-bounds `data_offsets`,
/// and exact non-overlapping tight coverage of `[0, data_len)`.
pub fn parse_safetensors_header_bytes(
    header_bytes: &[u8],
    file_len: u64,
    path: &Path,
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
    let mut header_bytes = vec![0u8; header_len_usize];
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

#[derive(Serialize)]
struct HeaderTensorJson<'a> {
    dtype: &'static str,
    shape: &'a [u64],
    data_offsets: [u64; 2],
}

/// Build the canonical deterministic `safetensors` JSON header bytes for a sorted slice of tensors.
/// Returns `(header_json_bytes, expected_total_data_bytes)`.
pub fn build_canonical_safetensors_header(
    sorted_tensors: &[WriteTensorSpec],
    metadata: &BTreeMap<String, String>,
) -> Result<(Vec<u8>, u64)> {
    let mut map = serde_json::Map::new();

    if !metadata.is_empty() {
        let mut meta_map = serde_json::Map::new();
        for (k, v) in metadata {
            meta_map.insert(k.clone(), Value::String(v.clone()));
        }
        map.insert("__metadata__".to_string(), Value::Object(meta_map));
    }

    let mut offset: u64 = 0;
    for spec in sorted_tensors {
        let expected_len = spec.dtype.checked_byte_len(&spec.shape)?;
        if expected_len != spec.byte_len {
            return Err(ShardError::TensorByteLengthMismatch {
                tensor: spec.name.clone(),
                expected: expected_len,
                actual: spec.byte_len,
            });
        }
        let end = offset
            .checked_add(spec.byte_len)
            .ok_or(ShardError::ArithmeticOverflow("safetensors write offset"))?;
        let entry = HeaderTensorJson {
            dtype: spec.dtype.as_str(),
            shape: &spec.shape,
            data_offsets: [offset, end],
        };
        let val = serde_json::to_value(entry)
            .map_err(|e| ShardError::json("serialize tensor header entry", e))?;
        map.insert(spec.name.clone(), val);
        offset = end;
    }

    let header_bytes = serde_json::to_vec(&Value::Object(map))
        .map_err(|e| ShardError::json("serialize safetensors header", e))?;
    if (header_bytes.len() as u64) > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(ShardError::HeaderTooLarge {
            size: header_bytes.len() as u64,
            max: MAX_SAFETENSORS_HEADER_BYTES,
        });
    }

    Ok((header_bytes, offset))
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

/// Write a complete `safetensors` file in memory-safe tests or small fixtures from raw tensor bytes.
pub fn write_safetensors_from_slices(
    path: &Path,
    tensors: &BTreeMap<String, (TensorDtype, Vec<u64>, Vec<u8>)>,
    metadata: &BTreeMap<String, String>,
) -> Result<()> {
    let mut specs = Vec::with_capacity(tensors.len());
    for (name, (dtype, shape, bytes)) in tensors {
        specs.push(WriteTensorSpec {
            name: name.clone(),
            dtype: *dtype,
            shape: shape.clone(),
            byte_len: bytes.len() as u64,
        });
    }
    let (header_bytes, _) = build_canonical_safetensors_header(&specs, metadata)?;
    let mut f = File::create(path).map_err(|e| ShardError::io(path, e))?;
    f.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| ShardError::io(path, e))?;
    f.write_all(&header_bytes)
        .map_err(|e| ShardError::io(path, e))?;
    for (_, _, bytes) in tensors.values() {
        f.write_all(bytes).map_err(|e| ShardError::io(path, e))?;
    }
    f.sync_all().map_err(|e| ShardError::io(path, e))?;
    Ok(())
}

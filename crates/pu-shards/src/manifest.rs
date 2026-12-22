use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::io::Read;
use std::str::FromStr;

use serde::de::{self, DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};

use crate::binary_manifest::{
    ModelManifestV1, ShardKind, ShardManifestV1, MANIFEST_BINARY_VERSION_V1, MAX_MODEL_LAYERS,
    MODEL_FLAG_HAS_MLA, MODEL_FLAG_IS_MOE, MODEL_FLAG_TIED_EMBEDDINGS, NONE_U16,
};
use crate::classify::{
    classify_tensor, validate_layer_ranges, LayerRange, LayerTensorRole, SharedBoundaryKind,
    TensorPlacement,
};
use crate::config::{validate_layer_types, BoundedLayerTypesVec, KvLayout, LayerState};
use crate::error::{Result, ShardError};
use crate::json_bounds::JsonObject;
use crate::merkle::{compute_merkle_root, validate_chunk_size};
use crate::path_safety::validate_safe_rel_path;
use crate::safetensors_io::{
    deserialize_bounded_metadata_map_mode, deserialize_bounded_shape, deserialize_bounded_string,
    validate_metadata_map_budget, TensorDtype, MAX_METADATA_EXPANDED_BYTES,
    MAX_SAFETENSORS_HEADER_BYTES, MAX_TENSOR_NAME_BYTES, MAX_TENSOR_RANK, MAX_TOTAL_TENSORS,
};

/// Current JSON manifest schema version.
pub const MANIFEST_JSON_VERSION: u32 = 1;

/// Maximum permitted `manifest.json` byte size (`100,000,000` bytes).
pub const MAX_MANIFEST_JSON_BYTES: u64 = 100_000_000;

/// Maximum permitted shard entries in a single manifest.
pub const MAX_SHARDS: usize = 65_536;

/// Maximum cumulative expanded in-memory byte budget for manifest structural arrays
/// (`shards`, `shards[*].expected_tensors`, `shared_tensors.{embed,norm,lm_head}`,
/// per-layer tables, and manifest strings) during deserialization and validation (`INV-7`, `S2`).
pub const MAX_MANIFEST_EXPANDED_BYTES: usize = 24 * 1024 * 1024;

/// Maximum permitted byte length for manifest identifier/metadata string fields (`INV-7`, `S2`).
pub const MAX_MANIFEST_STRING_BYTES: usize = 4_096;

/// Conservative per-heap-allocation allocator overhead (chunk header + alignment) used when
/// charging owned `String` and `Vec<u64>` allocations against `MAX_MANIFEST_EXPANDED_BYTES`.
const HEAP_ALLOC_OVERHEAD_BYTES: usize = 32;

const MAX_MODEL_LAYERS_USIZE: usize = MAX_MODEL_LAYERS as usize;
const MAX_LEGAL_CUT_INDICES: usize = MAX_MODEL_LAYERS_USIZE + 1;

fn deserialize_bounded_tensor_name<'de, D>(deserializer: D) -> std::result::Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    deserialize_bounded_string::<D, MAX_TENSOR_NAME_BYTES>(deserializer)
}

/// Shared cumulative count and expanded-memory budget enforced across ALL arrays and strings
/// during `ModelManifest` deserialization (`INV-7`, `S2`).
#[derive(Debug)]
struct ManifestDecodeBudget {
    descriptor_count: usize,
    expanded_bytes: usize,
    max_descriptors: usize,
    max_expanded_bytes: usize,
}

impl ManifestDecodeBudget {
    const fn new() -> Self {
        Self {
            descriptor_count: 0,
            expanded_bytes: 0,
            max_descriptors: MAX_TOTAL_TENSORS,
            max_expanded_bytes: MAX_MANIFEST_EXPANDED_BYTES,
        }
    }

    fn record_deferred(deferred_error: &mut Option<&mut Option<ShardError>>, err: ShardError) {
        if let Some(slot) = deferred_error.as_deref_mut() {
            if slot.is_none() {
                *slot = Some(err);
            }
        }
    }

    fn decode_error<E: de::Error>(
        deferred_error: &mut Option<&mut Option<ShardError>>,
        err: ShardError,
    ) -> E {
        let error = E::custom(&err);
        Self::record_deferred(deferred_error, err);
        error
    }

    fn charge(&mut self, retained: usize, transient: usize) -> Result<()> {
        let next = self.expanded_bytes.saturating_add(retained);
        let peak = next.saturating_add(transient);
        if peak > self.max_expanded_bytes {
            return Err(ShardError::ManifestValidation(format!(
                "manifest expanded memory budget ({peak} bytes) exceeds maximum allowed {} bytes",
                self.max_expanded_bytes
            )));
        }
        self.expanded_bytes = next;
        Ok(())
    }

    fn charge_buffer(&mut self, bytes: usize) -> Result<()> {
        if bytes != 0 {
            self.charge(HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(bytes), 0)?;
        }
        Ok(())
    }

    fn charge_descriptor(&mut self, name_bytes: usize, shape_slots: usize) -> Result<()> {
        self.descriptor_count += 1;
        if self.descriptor_count > self.max_descriptors {
            return Err(ShardError::ManifestValidation(format!(
                "cumulative manifest tensor descriptor count ({}) exceeds maximum allowed {}",
                self.descriptor_count, self.max_descriptors
            )));
        }
        self.charge_buffer(name_bytes)?;
        self.charge_buffer(shape_slots.saturating_mul(std::mem::size_of::<u64>()))
    }

    // At a moving realloc both buffers are live, but the old buffer is freed
    // before the next element (and its owned name/shape) can be decoded.
    fn charge_growth<T>(&mut self, old: usize, new: usize) -> Result<usize> {
        let slot = std::mem::size_of::<T>();
        self.charge((new - old).saturating_mul(slot), old.saturating_mul(slot))?;
        Ok(new)
    }

    fn charge_layer_types(&mut self, types: &[String]) -> Result<()> {
        let mut capacity = 0;
        for (idx, name) in types.iter().enumerate() {
            self.charge_buffer(name.len())?;
            if idx == capacity {
                capacity = self.charge_growth::<String>(
                    capacity,
                    BoundedLayerTypesVec::next_capacity(capacity),
                )?;
            }
        }
        Ok(())
    }

    // Bound slack to 1/8 for large arrays while retaining geometric growth.
    fn grow<T>(&mut self, old: usize, max_len: usize) -> Result<usize> {
        let new = old.saturating_add((old / 8).max(8)).min(max_len);
        self.charge_growth::<T>(old, new)
    }

    /// Grow `vec` deterministically with capacity and transient realloc peak
    /// accounted against `self.max_expanded_bytes` BEFORE calling fallible `try_reserve_exact`.
    fn grow_vec_for_push<T, E: de::Error>(
        &mut self,
        vec: &mut Vec<T>,
        max_len: usize,
        label: &'static str,
        deferred_error: &mut Option<&mut Option<ShardError>>,
    ) -> std::result::Result<(), E> {
        if vec.len() >= max_len {
            let msg = format!("{label} length exceeds maximum allowed {max_len}");
            Self::record_deferred(deferred_error, ShardError::ManifestValidation(msg.clone()));
            return Err(de::Error::custom(msg));
        }
        if vec.len() < vec.capacity() {
            return Ok(());
        }
        let old_cap = vec.capacity();
        let new_cap = self
            .grow::<T>(old_cap, max_len)
            .map_err(|err| Self::decode_error(deferred_error, err))?;
        vec.try_reserve_exact(new_cap - old_cap).map_err(|_| {
            let requested = new_cap.saturating_mul(std::mem::size_of::<T>()) as u64;
            Self::record_deferred(
                deferred_error,
                ShardError::MemoryLimitExceeded {
                    requested_bytes: requested,
                    context: label,
                },
            );
            de::Error::custom("manifest allocation failed")
        })?;
        Ok(())
    }
}

/// Replay canonical JSON decoding without allocating the output arrays. Both
/// source plans and validated manifests supply borrowed (name length, rank)
/// pairs. The decoder reserves exactly those lengths for the owned buffers.
pub(crate) struct ManifestPreflight {
    budget: ManifestDecodeBudget,
    shards: usize,
    shard_capacity: usize,
}

impl ManifestPreflight {
    pub(crate) fn new(
        model_id: &str,
        architecture: &str,
        dtype: &str,
        layer_types: Option<&[String]>,
        layers: usize,
        cuts: usize,
    ) -> Result<Self> {
        let mut budget = ManifestDecodeBudget::new();
        for (field, value) in [
            ("model_id", model_id),
            ("architecture", architecture),
            ("dtype", dtype),
        ] {
            Self::string(&mut budget, field, value)?;
        }
        budget.charge_buffer(64)?; // config_digest: 32 bytes in hex
        if let Some(types) = layer_types {
            budget.charge_layer_types(types)?;
        }
        Self::table::<u64>(&mut budget, layers, MAX_MODEL_LAYERS_USIZE)?;
        Self::table::<LayerByteBreakdown>(&mut budget, layers, MAX_MODEL_LAYERS_USIZE)?;
        Self::table::<u32>(&mut budget, cuts, MAX_LEGAL_CUT_INDICES)?;
        Ok(Self {
            budget,
            shards: 0,
            shard_capacity: 0,
        })
    }

    fn string(budget: &mut ManifestDecodeBudget, field: &str, value: &str) -> Result<()> {
        if value.len() > MAX_MANIFEST_STRING_BYTES {
            return Err(ShardError::ManifestValidation(format!(
                "{field} length ({} bytes) exceeds maximum allowed {MAX_MANIFEST_STRING_BYTES} bytes",
                value.len()
            )));
        }
        budget.charge_buffer(value.len())
    }

    fn table<T>(budget: &mut ManifestDecodeBudget, len: usize, max: usize) -> Result<()> {
        if len > max {
            return Err(ShardError::ManifestValidation(
                "oversized layer table".into(),
            ));
        }
        let mut capacity = 0;
        while capacity < len {
            capacity = budget.grow::<T>(capacity, max)?;
        }
        Ok(())
    }

    pub(crate) fn descriptors(
        &mut self,
        tensors: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        let mut capacity = 0;
        for (idx, (name_len, rank)) in tensors.enumerate() {
            self.budget.charge_descriptor(name_len, rank)?;
            if idx == capacity {
                capacity = self
                    .budget
                    .grow::<ExpectedTensor>(capacity, MAX_TOTAL_TENSORS)?;
            }
        }
        Ok(())
    }

    pub(crate) fn shard(
        &mut self,
        id: &str,
        path: &str,
        index: &str,
        tensors: impl Iterator<Item = (usize, usize)>,
    ) -> Result<()> {
        Self::string(&mut self.budget, "shard_id", id)?;
        self.budget.charge_buffer(path.len())?;
        self.budget.charge_buffer(index.len())?;
        self.budget.charge_buffer(64)?; // chunk_root: 32 bytes in hex
        self.descriptors(tensors)?;
        // A ShardEntry is pushed only after its nested arrays have been decoded.
        if self.shards == self.shard_capacity {
            self.shard_capacity = self
                .budget
                .grow::<ShardEntry>(self.shard_capacity, MAX_SHARDS)?;
        }
        self.shards += 1;
        Ok(())
    }
}

struct BoundedManifestStringSeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for BoundedManifestStringSeed<'_, '_> {
    type Value = String;

    fn deserialize<D>(mut self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        let s = deserialize_bounded_string::<D, MAX_MANIFEST_STRING_BYTES>(deserializer)?;
        self.budget
            .charge_buffer(s.len())
            .map_err(|err| ManifestDecodeBudget::decode_error(&mut self.deferred_error, err))?;
        Ok(s)
    }
}

struct BoundedRelPathSeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for BoundedRelPathSeed<'_, '_> {
    type Value = String;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_str(self)
    }
}

impl Visitor<'_> for BoundedRelPathSeed<'_, '_> {
    type Value = String;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a safe relative path string")
    }

    fn visit_str<E>(mut self, v: &str) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Err(err) = validate_safe_rel_path(v) {
            let msg = err.to_string();
            ManifestDecodeBudget::record_deferred(&mut self.deferred_error, err);
            return Err(de::Error::custom(msg));
        }
        self.budget
            .charge_buffer(v.len())
            .map_err(|err| ManifestDecodeBudget::decode_error(&mut self.deferred_error, err))?;
        let mut s = String::new();
        s.try_reserve_exact(v.len()).map_err(|_| {
            let requested = v.len() as u64;
            ManifestDecodeBudget::record_deferred(
                &mut self.deferred_error,
                ShardError::MemoryLimitExceeded {
                    requested_bytes: requested,
                    context: "manifest relative path",
                },
            );
            de::Error::custom(format!(
                "memory allocation of {requested} bytes failed for relative path"
            ))
        })?;
        s.push_str(v);
        Ok(s)
    }

    fn visit_string<E>(mut self, v: String) -> std::result::Result<Self::Value, E>
    where
        E: de::Error,
    {
        if let Err(err) = validate_safe_rel_path(&v) {
            let msg = err.to_string();
            ManifestDecodeBudget::record_deferred(&mut self.deferred_error, err);
            return Err(de::Error::custom(msg));
        }
        self.budget
            .charge_buffer(v.len())
            .map_err(|err| ManifestDecodeBudget::decode_error(&mut self.deferred_error, err))?;
        Ok(v)
    }
}

// Decode each wire item directly into the budgeted vector. Scalar tables
// need no conversion; per-layer records require an object, not a tuple.
struct BoundedBudgetVecSeed<'a, 'b, T, const MAX: usize, Wire = T> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
    label: &'static str,
    _marker: std::marker::PhantomData<(T, Wire)>,
}

impl<'a, 'b, T, const MAX: usize, Wire> BoundedBudgetVecSeed<'a, 'b, T, MAX, Wire> {
    fn new(
        budget: &'a mut ManifestDecodeBudget,
        deferred_error: Option<&'b mut Option<ShardError>>,
        label: &'static str,
    ) -> Self {
        Self {
            budget,
            deferred_error,
            label,
            _marker: std::marker::PhantomData,
        }
    }
}

impl<'de, T, const MAX: usize, Wire> DeserializeSeed<'de>
    for BoundedBudgetVecSeed<'_, '_, T, MAX, Wire>
where
    Wire: Deserialize<'de> + Into<T>,
{
    type Value = Vec<T>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de, T, const MAX: usize, Wire> Visitor<'de> for BoundedBudgetVecSeed<'_, '_, T, MAX, Wire>
where
    Wire: Deserialize<'de> + Into<T>,
{
    type Value = Vec<T>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a JSON array of at most {MAX} elements for {}",
            self.label
        )
    }

    fn visit_seq<A>(mut self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out: Vec<T> = Vec::new();
        while let Some(item) = seq.next_element::<Wire>()? {
            self.budget
                .grow_vec_for_push(&mut out, MAX, self.label, &mut self.deferred_error)?;
            out.push(item.into());
        }
        Ok(out)
    }
}

struct BoundedExpectedTensorsSeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
    label: &'static str,
}

impl<'de> DeserializeSeed<'de> for BoundedExpectedTensorsSeed<'_, '_> {
    type Value = Vec<ExpectedTensor>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for BoundedExpectedTensorsSeed<'_, '_> {
    type Value = Vec<ExpectedTensor>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "a strictly sorted JSON array of unique ExpectedTensor entries for {}",
            self.label
        )
    }

    fn visit_seq<A>(mut self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out: Vec<ExpectedTensor> = Vec::new();
        while let Some(JsonObject(item)) = seq.next_element::<JsonObject<ExpectedTensor>>()? {
            if item.name.is_empty() {
                let msg = format!("expected tensor name in {} must not be empty", self.label);
                ManifestDecodeBudget::record_deferred(
                    &mut self.deferred_error,
                    ShardError::ManifestValidation(msg.clone()),
                );
                return Err(de::Error::custom(msg));
            }
            if let Some(prev) = out.last() {
                if item.name.as_str() <= prev.name.as_str() {
                    let msg = format!("{} must be strictly sorted by unique name", self.label);
                    ManifestDecodeBudget::record_deferred(
                        &mut self.deferred_error,
                        ShardError::ManifestValidation(msg.clone()),
                    );
                    return Err(de::Error::custom(msg));
                }
            }
            self.budget
                .charge_descriptor(item.name.capacity(), item.shape.capacity())
                .map_err(|err| ManifestDecodeBudget::decode_error(&mut self.deferred_error, err))?;
            self.budget.grow_vec_for_push(
                &mut out,
                MAX_TOTAL_TENSORS,
                self.label,
                &mut self.deferred_error,
            )?;
            out.push(item);
        }
        Ok(out)
    }
}

struct SharedTensorsSummarySeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for SharedTensorsSummarySeed<'_, '_> {
    type Value = SharedTensorsSummary;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for SharedTensorsSummarySeed<'_, '_> {
    type Value = SharedTensorsSummary;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a SharedTensorsSummary JSON object")
    }

    fn visit_map<A>(mut self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            Embed,
            Norm,
            LmHead,
            Engram,
            #[serde(other)]
            Ignore,
        }

        let mut embed: Option<Vec<ExpectedTensor>> = None;
        let mut norm: Option<Vec<ExpectedTensor>> = None;
        let mut lm_head: Option<Vec<ExpectedTensor>> = None;
        let mut engram: Option<Vec<ExpectedTensor>> = None;

        while let Some(key) = map.next_key::<Field>()? {
            match key {
                Field::Embed => {
                    if embed.is_some() {
                        return Err(de::Error::duplicate_field("embed"));
                    }
                    embed = Some(map.next_value_seed(BoundedExpectedTensorsSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                        label: "shared_tensors.embed",
                    })?);
                }
                Field::Norm => {
                    if norm.is_some() {
                        return Err(de::Error::duplicate_field("norm"));
                    }
                    norm = Some(map.next_value_seed(BoundedExpectedTensorsSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                        label: "shared_tensors.norm",
                    })?);
                }
                Field::LmHead => {
                    if lm_head.is_some() {
                        return Err(de::Error::duplicate_field("lm_head"));
                    }
                    lm_head = Some(map.next_value_seed(BoundedExpectedTensorsSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                        label: "shared_tensors.lm_head",
                    })?);
                }
                Field::Engram => {
                    if engram.is_some() {
                        return Err(de::Error::duplicate_field("engram"));
                    }
                    engram = Some(map.next_value_seed(BoundedExpectedTensorsSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                        label: "shared_tensors.engram",
                    })?);
                }
                Field::Ignore => {
                    let _ = map.next_value::<de::IgnoredAny>()?;
                }
            }
        }

        Ok(SharedTensorsSummary {
            embed: embed.ok_or_else(|| de::Error::missing_field("embed"))?,
            norm: norm.ok_or_else(|| de::Error::missing_field("norm"))?,
            lm_head: lm_head.ok_or_else(|| de::Error::missing_field("lm_head"))?,
            engram: engram.unwrap_or_default(),
        })
    }
}

struct ShardEntrySeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for ShardEntrySeed<'_, '_> {
    type Value = ShardEntry;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for ShardEntrySeed<'_, '_> {
    type Value = ShardEntry;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a ShardEntry JSON object")
    }

    fn visit_map<A>(mut self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            ShardId,
            Kind,
            LayerRange,
            RelativePath,
            ChunksIndexPath,
            TotalBytes,
            NChunks,
            ChunkRoot,
            ExpectedTensors,
            #[serde(other)]
            Ignore,
        }

        let mut shard_id: Option<String> = None;
        let mut kind: Option<ShardKind> = None;
        let mut layer_range: Option<Option<LayerRange>> = None;
        let mut relative_path: Option<String> = None;
        let mut chunks_index_path: Option<String> = None;
        let mut total_bytes: Option<u64> = None;
        let mut n_chunks: Option<u32> = None;
        let mut chunk_root: Option<String> = None;
        let mut expected_tensors: Option<Vec<ExpectedTensor>> = None;

        while let Some(key) = map.next_key::<Field>()? {
            match key {
                Field::ShardId => {
                    if shard_id.is_some() {
                        return Err(de::Error::duplicate_field("shard_id"));
                    }
                    shard_id = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::Kind => {
                    if kind.is_some() {
                        return Err(de::Error::duplicate_field("kind"));
                    }
                    kind = Some(map.next_value()?);
                }
                Field::LayerRange => {
                    if layer_range.is_some() {
                        return Err(de::Error::duplicate_field("layer_range"));
                    }
                    let range = map.next_value::<Option<JsonObject<LayerRange>>>()?;
                    layer_range = Some(range.map(|JsonObject(r)| r));
                }
                Field::RelativePath => {
                    if relative_path.is_some() {
                        return Err(de::Error::duplicate_field("relative_path"));
                    }
                    relative_path = Some(map.next_value_seed(BoundedRelPathSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::ChunksIndexPath => {
                    if chunks_index_path.is_some() {
                        return Err(de::Error::duplicate_field("chunks_index_path"));
                    }
                    chunks_index_path = Some(map.next_value_seed(BoundedRelPathSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::TotalBytes => {
                    if total_bytes.is_some() {
                        return Err(de::Error::duplicate_field("total_bytes"));
                    }
                    total_bytes = Some(map.next_value()?);
                }
                Field::NChunks => {
                    if n_chunks.is_some() {
                        return Err(de::Error::duplicate_field("n_chunks"));
                    }
                    n_chunks = Some(map.next_value()?);
                }
                Field::ChunkRoot => {
                    if chunk_root.is_some() {
                        return Err(de::Error::duplicate_field("chunk_root"));
                    }
                    chunk_root = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::ExpectedTensors => {
                    if expected_tensors.is_some() {
                        return Err(de::Error::duplicate_field("expected_tensors"));
                    }
                    expected_tensors = Some(map.next_value_seed(BoundedExpectedTensorsSeed {
                        budget: &mut *self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                        label: "expected_tensors",
                    })?);
                }
                Field::Ignore => {
                    let _ = map.next_value::<de::IgnoredAny>()?;
                }
            }
        }

        Ok(ShardEntry {
            shard_id: shard_id.ok_or_else(|| de::Error::missing_field("shard_id"))?,
            kind: kind.ok_or_else(|| de::Error::missing_field("kind"))?,
            layer_range: layer_range.unwrap_or(None),
            relative_path: relative_path
                .ok_or_else(|| de::Error::missing_field("relative_path"))?,
            chunks_index_path: chunks_index_path
                .ok_or_else(|| de::Error::missing_field("chunks_index_path"))?,
            total_bytes: total_bytes.ok_or_else(|| de::Error::missing_field("total_bytes"))?,
            n_chunks: n_chunks.ok_or_else(|| de::Error::missing_field("n_chunks"))?,
            chunk_root: chunk_root.ok_or_else(|| de::Error::missing_field("chunk_root"))?,
            expected_tensors: expected_tensors
                .ok_or_else(|| de::Error::missing_field("expected_tensors"))?,
        })
    }
}

struct BoundedShardsSeed<'a, 'b> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for BoundedShardsSeed<'_, '_> {
    type Value = Vec<ShardEntry>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de> Visitor<'de> for BoundedShardsSeed<'_, '_> {
    type Value = Vec<ShardEntry>;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "a JSON array of at most {MAX_SHARDS} ShardEntry objects")
    }

    fn visit_seq<A>(mut self, mut seq: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut out: Vec<ShardEntry> = Vec::new();
        while let Some(shard) = seq.next_element_seed(ShardEntrySeed {
            budget: &mut *self.budget,
            deferred_error: self.deferred_error.as_deref_mut(),
        })? {
            self.budget.grow_vec_for_push(
                &mut out,
                MAX_SHARDS,
                "shards",
                &mut self.deferred_error,
            )?;
            out.push(shard);
        }
        Ok(out)
    }
}

struct BoundedMetadataMapSeed<'a> {
    retain: bool,
    deferred_error: Option<&'a mut Option<ShardError>>,
}

impl<'de> DeserializeSeed<'de> for BoundedMetadataMapSeed<'_> {
    type Value = BTreeMap<String, String>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_metadata_map_mode(deserializer, self.retain, self.deferred_error)
    }
}

struct ManifestDeserializeSeed<'a> {
    budget: ManifestDecodeBudget,
    retain_source_metadata: bool,
    deferred_error: Option<&'a mut Option<ShardError>>,
}

impl<'a> ManifestDeserializeSeed<'a> {
    fn new(
        retain_source_metadata: bool,
        deferred_error: Option<&'a mut Option<ShardError>>,
    ) -> Self {
        Self {
            budget: ManifestDecodeBudget::new(),
            retain_source_metadata,
            deferred_error,
        }
    }
}

impl<'de> DeserializeSeed<'de> for ManifestDeserializeSeed<'_> {
    type Value = ModelManifest;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_map(self)
    }
}

impl<'de> Visitor<'de> for ManifestDeserializeSeed<'_> {
    type Value = ModelManifest;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a ModelManifest JSON object")
    }

    fn visit_map<A>(mut self, mut map: A) -> std::result::Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        #[derive(Deserialize)]
        #[serde(field_identifier, rename_all = "snake_case")]
        enum Field {
            ManifestVersion,
            ModelId,
            Architecture,
            ArchId,
            Dtype,
            NumLayers,
            HiddenSize,
            VocabSize,
            NumKvHeads,
            HeadDim,
            NumRoutedExperts,
            NumExpertsPerTok,
            FirstKDenseReplace,
            IsMoe,
            HasMla,
            KvLoraRank,
            QkRopeHeadDim,
            StateWidthMultiplier,
            AttnResBlocks,
            RecurrentStateBytesPerLayer,
            LayerTypes,
            CsaWindowSize,
            StorageTotalBytes,
            ActiveVramWeightBytes,
            TiedEmbeddings,
            ChunkSize,
            ConfigDigest,
            PerLayerBytes,
            PerLayerStats,
            LegalCutIndices,
            KvBytesPerTokenPerLayer,
            SharedTensors,
            Shards,
            SourceMetadata,
            #[serde(other)]
            Ignore,
        }

        let mut manifest_version: Option<u32> = None;
        let mut model_id: Option<String> = None;
        let mut architecture: Option<String> = None;
        let mut arch_id: Option<u16> = None;
        let mut dtype: Option<String> = None;
        let mut num_layers: Option<u32> = None;
        let mut hidden_size: Option<u32> = None;
        let mut vocab_size: Option<u32> = None;
        let mut num_kv_heads: Option<u32> = None;
        let mut head_dim: Option<u32> = None;
        let mut num_routed_experts: Option<u32> = None;
        let mut num_experts_per_tok: Option<u32> = None;
        let mut first_k_dense_replace: Option<u32> = None;
        let mut is_moe: Option<bool> = None;
        let mut has_mla: Option<bool> = None;
        let mut kv_lora_rank: Option<Option<u32>> = None;
        let mut qk_rope_head_dim: Option<Option<u32>> = None;
        let mut state_width_multiplier: Option<u32> = None;
        let mut attn_res_blocks: Option<Option<u32>> = None;
        let mut recurrent_state_bytes_per_layer: Option<u64> = None;
        let mut layer_types = None;
        let mut csa_window_size: Option<Option<u32>> = None;
        let mut storage_total_bytes: Option<Option<u64>> = None;
        let mut active_vram_weight_bytes: Option<Option<u64>> = None;
        let mut tied_embeddings: Option<bool> = None;
        let mut chunk_size: Option<u32> = None;
        let mut config_digest: Option<String> = None;
        let mut per_layer_bytes: Option<Vec<u64>> = None;
        let mut per_layer_stats: Option<Vec<LayerByteBreakdown>> = None;
        let mut legal_cut_indices: Option<Vec<u32>> = None;
        let mut kv_bytes_per_token_per_layer: Option<u64> = None;
        let mut shared_tensors: Option<SharedTensorsSummary> = None;
        let mut shards: Option<Vec<ShardEntry>> = None;
        let mut source_metadata: Option<BTreeMap<String, String>> = None;

        while let Some(key) = map.next_key::<Field>()? {
            match key {
                Field::ManifestVersion => {
                    if manifest_version.is_some() {
                        return Err(de::Error::duplicate_field("manifest_version"));
                    }
                    manifest_version = Some(map.next_value()?);
                }
                Field::ModelId => {
                    if model_id.is_some() {
                        return Err(de::Error::duplicate_field("model_id"));
                    }
                    model_id = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::Architecture => {
                    if architecture.is_some() {
                        return Err(de::Error::duplicate_field("architecture"));
                    }
                    architecture = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::ArchId => {
                    if arch_id.is_some() {
                        return Err(de::Error::duplicate_field("arch_id"));
                    }
                    arch_id = Some(map.next_value()?);
                }
                Field::Dtype => {
                    if dtype.is_some() {
                        return Err(de::Error::duplicate_field("dtype"));
                    }
                    dtype = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::NumLayers => {
                    if num_layers.is_some() {
                        return Err(de::Error::duplicate_field("num_layers"));
                    }
                    num_layers = Some(map.next_value()?);
                }
                Field::HiddenSize => {
                    if hidden_size.is_some() {
                        return Err(de::Error::duplicate_field("hidden_size"));
                    }
                    hidden_size = Some(map.next_value()?);
                }
                Field::VocabSize => {
                    if vocab_size.is_some() {
                        return Err(de::Error::duplicate_field("vocab_size"));
                    }
                    vocab_size = Some(map.next_value()?);
                }
                Field::NumKvHeads => {
                    if num_kv_heads.is_some() {
                        return Err(de::Error::duplicate_field("num_kv_heads"));
                    }
                    num_kv_heads = Some(map.next_value()?);
                }
                Field::HeadDim => {
                    if head_dim.is_some() {
                        return Err(de::Error::duplicate_field("head_dim"));
                    }
                    head_dim = Some(map.next_value()?);
                }
                Field::NumRoutedExperts => {
                    if num_routed_experts.is_some() {
                        return Err(de::Error::duplicate_field("num_routed_experts"));
                    }
                    num_routed_experts = Some(map.next_value()?);
                }
                Field::NumExpertsPerTok => {
                    if num_experts_per_tok.is_some() {
                        return Err(de::Error::duplicate_field("num_experts_per_tok"));
                    }
                    num_experts_per_tok = Some(map.next_value()?);
                }
                Field::FirstKDenseReplace => {
                    if first_k_dense_replace.is_some() {
                        return Err(de::Error::duplicate_field("first_k_dense_replace"));
                    }
                    first_k_dense_replace = Some(map.next_value()?);
                }
                Field::IsMoe => {
                    if is_moe.is_some() {
                        return Err(de::Error::duplicate_field("is_moe"));
                    }
                    is_moe = Some(map.next_value()?);
                }
                Field::HasMla => {
                    if has_mla.is_some() {
                        return Err(de::Error::duplicate_field("has_mla"));
                    }
                    has_mla = Some(map.next_value()?);
                }
                Field::KvLoraRank => {
                    if kv_lora_rank.is_some() {
                        return Err(de::Error::duplicate_field("kv_lora_rank"));
                    }
                    kv_lora_rank = Some(map.next_value()?);
                }
                Field::QkRopeHeadDim => {
                    if qk_rope_head_dim.is_some() {
                        return Err(de::Error::duplicate_field("qk_rope_head_dim"));
                    }
                    qk_rope_head_dim = Some(map.next_value()?);
                }
                Field::StateWidthMultiplier => {
                    if state_width_multiplier.is_some() {
                        return Err(de::Error::duplicate_field("state_width_multiplier"));
                    }
                    state_width_multiplier = Some(map.next_value()?);
                }
                Field::AttnResBlocks => {
                    if attn_res_blocks.is_some() {
                        return Err(de::Error::duplicate_field("attn_res_blocks"));
                    }
                    attn_res_blocks = Some(map.next_value()?);
                }
                Field::RecurrentStateBytesPerLayer => {
                    if recurrent_state_bytes_per_layer.is_some() {
                        return Err(de::Error::duplicate_field(
                            "recurrent_state_bytes_per_layer",
                        ));
                    }
                    recurrent_state_bytes_per_layer = Some(map.next_value()?);
                }
                Field::LayerTypes => {
                    if layer_types.is_some() {
                        return Err(de::Error::duplicate_field("layer_types"));
                    }
                    let BoundedLayerTypesVec(types) = map.next_value()?;
                    self.budget.charge_layer_types(&types).map_err(|err| {
                        ManifestDecodeBudget::decode_error(&mut self.deferred_error, err)
                    })?;
                    layer_types = Some(types);
                }
                Field::CsaWindowSize => {
                    if csa_window_size.is_some() {
                        return Err(de::Error::duplicate_field("csa_window_size"));
                    }
                    csa_window_size = Some(map.next_value()?);
                }
                Field::StorageTotalBytes => {
                    if storage_total_bytes.is_some() {
                        return Err(de::Error::duplicate_field("storage_total_bytes"));
                    }
                    storage_total_bytes = Some(map.next_value()?);
                }
                Field::ActiveVramWeightBytes => {
                    if active_vram_weight_bytes.is_some() {
                        return Err(de::Error::duplicate_field("active_vram_weight_bytes"));
                    }
                    active_vram_weight_bytes = Some(map.next_value()?);
                }
                Field::TiedEmbeddings => {
                    if tied_embeddings.is_some() {
                        return Err(de::Error::duplicate_field("tied_embeddings"));
                    }
                    tied_embeddings = Some(map.next_value()?);
                }
                Field::ChunkSize => {
                    if chunk_size.is_some() {
                        return Err(de::Error::duplicate_field("chunk_size"));
                    }
                    chunk_size = Some(map.next_value()?);
                }
                Field::ConfigDigest => {
                    if config_digest.is_some() {
                        return Err(de::Error::duplicate_field("config_digest"));
                    }
                    config_digest = Some(map.next_value_seed(BoundedManifestStringSeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::PerLayerBytes => {
                    if per_layer_bytes.is_some() {
                        return Err(de::Error::duplicate_field("per_layer_bytes"));
                    }
                    per_layer_bytes = Some(map.next_value_seed(BoundedBudgetVecSeed::<
                        u64,
                        MAX_MODEL_LAYERS_USIZE,
                    >::new(
                        &mut self.budget,
                        self.deferred_error.as_deref_mut(),
                        "per_layer_bytes",
                    ))?);
                }
                Field::PerLayerStats => {
                    if per_layer_stats.is_some() {
                        return Err(de::Error::duplicate_field("per_layer_stats"));
                    }
                    per_layer_stats = Some(map.next_value_seed(BoundedBudgetVecSeed::<
                        LayerByteBreakdown,
                        MAX_MODEL_LAYERS_USIZE,
                        JsonObject<LayerByteBreakdown>,
                    >::new(
                        &mut self.budget,
                        self.deferred_error.as_deref_mut(),
                        "per_layer_stats",
                    ))?);
                }
                Field::LegalCutIndices => {
                    if legal_cut_indices.is_some() {
                        return Err(de::Error::duplicate_field("legal_cut_indices"));
                    }
                    legal_cut_indices = Some(map.next_value_seed(BoundedBudgetVecSeed::<
                        u32,
                        MAX_LEGAL_CUT_INDICES,
                    >::new(
                        &mut self.budget,
                        self.deferred_error.as_deref_mut(),
                        "legal_cut_indices",
                    ))?);
                }
                Field::KvBytesPerTokenPerLayer => {
                    if kv_bytes_per_token_per_layer.is_some() {
                        return Err(de::Error::duplicate_field("kv_bytes_per_token_per_layer"));
                    }
                    kv_bytes_per_token_per_layer = Some(map.next_value()?);
                }
                Field::SharedTensors => {
                    if shared_tensors.is_some() {
                        return Err(de::Error::duplicate_field("shared_tensors"));
                    }
                    shared_tensors = Some(map.next_value_seed(SharedTensorsSummarySeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::Shards => {
                    if shards.is_some() {
                        return Err(de::Error::duplicate_field("shards"));
                    }
                    shards = Some(map.next_value_seed(BoundedShardsSeed {
                        budget: &mut self.budget,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::SourceMetadata => {
                    if source_metadata.is_some() {
                        return Err(de::Error::duplicate_field("source_metadata"));
                    }
                    source_metadata = Some(map.next_value_seed(BoundedMetadataMapSeed {
                        retain: self.retain_source_metadata,
                        deferred_error: self.deferred_error.as_deref_mut(),
                    })?);
                }
                Field::Ignore => {
                    let _ = map.next_value::<de::IgnoredAny>()?;
                }
            }
        }

        Ok(ModelManifest {
            manifest_version: manifest_version
                .ok_or_else(|| de::Error::missing_field("manifest_version"))?,
            model_id: model_id.ok_or_else(|| de::Error::missing_field("model_id"))?,
            architecture: architecture.ok_or_else(|| de::Error::missing_field("architecture"))?,
            arch_id: arch_id.ok_or_else(|| de::Error::missing_field("arch_id"))?,
            dtype: dtype.ok_or_else(|| de::Error::missing_field("dtype"))?,
            num_layers: num_layers.ok_or_else(|| de::Error::missing_field("num_layers"))?,
            hidden_size: hidden_size.ok_or_else(|| de::Error::missing_field("hidden_size"))?,
            vocab_size: vocab_size.ok_or_else(|| de::Error::missing_field("vocab_size"))?,
            num_kv_heads: num_kv_heads.ok_or_else(|| de::Error::missing_field("num_kv_heads"))?,
            head_dim: head_dim.ok_or_else(|| de::Error::missing_field("head_dim"))?,
            num_routed_experts: num_routed_experts
                .ok_or_else(|| de::Error::missing_field("num_routed_experts"))?,
            num_experts_per_tok: num_experts_per_tok
                .ok_or_else(|| de::Error::missing_field("num_experts_per_tok"))?,
            first_k_dense_replace: first_k_dense_replace
                .ok_or_else(|| de::Error::missing_field("first_k_dense_replace"))?,
            is_moe: is_moe.ok_or_else(|| de::Error::missing_field("is_moe"))?,
            has_mla: has_mla.ok_or_else(|| de::Error::missing_field("has_mla"))?,
            kv_lora_rank: kv_lora_rank.unwrap_or(None),
            qk_rope_head_dim: qk_rope_head_dim.unwrap_or(None),
            state_width_multiplier: state_width_multiplier.unwrap_or(1),
            attn_res_blocks: attn_res_blocks.unwrap_or(None),
            recurrent_state_bytes_per_layer: recurrent_state_bytes_per_layer.unwrap_or(0),
            layer_types,
            csa_window_size: csa_window_size.unwrap_or(None),
            storage_total_bytes: storage_total_bytes.unwrap_or(None),
            active_vram_weight_bytes: active_vram_weight_bytes.unwrap_or(None),
            tied_embeddings: tied_embeddings
                .ok_or_else(|| de::Error::missing_field("tied_embeddings"))?,
            chunk_size: chunk_size.ok_or_else(|| de::Error::missing_field("chunk_size"))?,
            config_digest: config_digest
                .ok_or_else(|| de::Error::missing_field("config_digest"))?,
            per_layer_bytes: per_layer_bytes
                .ok_or_else(|| de::Error::missing_field("per_layer_bytes"))?,
            per_layer_stats: per_layer_stats
                .ok_or_else(|| de::Error::missing_field("per_layer_stats"))?,
            legal_cut_indices: legal_cut_indices
                .ok_or_else(|| de::Error::missing_field("legal_cut_indices"))?,
            kv_bytes_per_token_per_layer: kv_bytes_per_token_per_layer
                .ok_or_else(|| de::Error::missing_field("kv_bytes_per_token_per_layer"))?,
            shared_tensors: shared_tensors
                .ok_or_else(|| de::Error::missing_field("shared_tensors"))?,
            shards: shards.ok_or_else(|| de::Error::missing_field("shards"))?,
            source_metadata: source_metadata.unwrap_or_default(),
        })
    }
}

/// Deserialize a `ModelManifest` from a streaming reader under the cumulative `ManifestDecodeBudget`,
/// recording structured `ShardError` violations (such as `UnsafePath`, `ManifestValidation`, or
/// `MemoryLimitExceeded`) into `deferred_error` when encountered mid-stream (`INV-2`, `INV-7`, `S2`).
///
/// When `retain_source_metadata` is `false` (used by `verify` / `verify --stage-range`),
/// `source_metadata` syntax, key uniqueness, and limits are validated in-stream without
/// retaining value strings in RAM.
pub(crate) fn deserialize_manifest_from_reader<R: Read>(
    reader: R,
    retain_source_metadata: bool,
    deferred_error: &mut Option<ShardError>,
) -> std::result::Result<ModelManifest, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_reader(reader);
    let manifest = ManifestDeserializeSeed::new(retain_source_metadata, Some(deferred_error))
        .deserialize(&mut de)?;
    de.end()?;
    Ok(manifest)
}

/// Expected tensor entry recorded in `manifest.json` for exact stage verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpectedTensor {
    #[serde(deserialize_with = "deserialize_bounded_tensor_name")]
    pub name: String,
    pub dtype: TensorDtype,
    #[serde(deserialize_with = "deserialize_bounded_shape")]
    pub shape: Vec<u64>,
    pub byte_len: u64,
}

impl ExpectedTensor {
    /// Validate that `shape` rank is bounded and `byte_len` matches `dtype * prod(shape)` with overflow protection.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(ShardError::ManifestValidation(
                "expected tensor name must not be empty".to_string(),
            ));
        }
        if self.name.len() > MAX_TENSOR_NAME_BYTES {
            return Err(ShardError::ManifestValidation(format!(
                "expected tensor name length ({} bytes) exceeds maximum allowed {MAX_TENSOR_NAME_BYTES} bytes",
                self.name.len()
            )));
        }
        if self.shape.len() > MAX_TENSOR_RANK {
            return Err(ShardError::TensorRankTooLarge {
                tensor: self.name.clone(),
                rank: self.shape.len(),
                max: MAX_TENSOR_RANK,
            });
        }
        let expected = self.dtype.checked_byte_len(&self.shape)?;
        if expected != self.byte_len {
            return Err(ShardError::TensorByteLengthMismatch {
                tensor: self.name.clone(),
                expected,
                actual: self.byte_len,
            });
        }
        Ok(())
    }
}

/// Exact per-layer byte accounting (distinguishing dense vs MoE and split-storage
/// Engram lookup tables vs active VRAM compute weights).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LayerByteBreakdown {
    pub layer_index: u32,
    pub total_bytes: u64,
    pub attention_bytes: u64,
    pub dense_bytes: u64,
    pub moe_routed_bytes: u64,
    pub moe_shared_bytes: u64,
    pub moe_router_bytes: u64,
    #[serde(default)]
    pub engram_bytes: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_vram_bytes: Option<u64>,
    pub is_moe: bool,
    /// Distinct indexed experts with weights. V1 does not count fused stacks here.
    pub num_routed_experts_present: u32,
}

#[derive(Default)]
struct LayerPresence {
    populated: bool,
    requires_routing: bool,
    opaque_fused_weights: bool,
    fused_axis: Option<u32>,
    router_rows: Option<u64>,
    selectable_experts: u32,
}

impl LayerPresence {
    fn observe_fused(
        &mut self,
        name: &str,
        dtype: TensorDtype,
        shape: &[u64],
        bytes: u64,
    ) -> std::result::Result<(), &'static str> {
        // HF stores ordinary expert stacks as [experts, out, in], either
        // bare parameters or linear weights. A flattened matrix or packed
        // block has no reliable expert axis. Neither can override a known one.
        let projection = name.strip_suffix(".weight").unwrap_or(name);
        let stacked = projection
            .rsplit_once(".experts.")
            .is_some_and(|(_, field)| {
                matches!(
                    field,
                    "gate_up_proj" | "gate_proj" | "up_proj" | "down_proj"
                ) || matches!(field, "w1" | "w2" | "w3" | "w13" | "g" | "u" | "d")
            });
        if !dtype.is_unpacked_float() || !stacked || shape.len() == 2 {
            self.opaque_fused_weights |= is_expert_weight(name, bytes);
            return Ok(());
        }
        let [count, _, _] = shape else {
            return Err("invalid fused expert projection rank");
        };
        let count = u32::try_from(*count).map_err(|_| "fused expert axis exceeds V1 u32")?;
        if bytes == 0 || count == 0 {
            return Err("empty fused expert projection");
        }
        if self.fused_axis.is_some_and(|previous| previous != count) {
            return Err("inconsistent fused expert axes");
        }
        self.fused_axis = Some(count);
        Ok(())
    }
}

// HF experts can store linear modules or bare projection parameters. Scales,
// biases and empty tensors contribute to storage, not routing capacity.
fn is_expert_weight(name: &str, bytes: u64) -> bool {
    let parameter = name.rsplit('.').next().unwrap_or_default();
    bytes != 0
        && (matches!(
            parameter,
            "weight" | "qweight" | "weight_packed" | "w1" | "w2" | "w3" | "w13" | "g" | "u" | "d"
        ) || parameter.ends_with("_proj")
            || parameter.ends_with("_proj_blocks"))
}

/// The splitter and verifier derive the same inventory independently from
/// source headers and manifest descriptors. Never allocate by expert ID or by
/// the declared pool size. Fused stacks need one axis count per layer.
pub(crate) struct LayerInventory {
    invalid: fn(String) -> ShardError,
    stats: Vec<LayerByteBreakdown>,
    presence: Vec<LayerPresence>,
    // Retain all indexed IDs for pool bounds, even auxiliary-only entries.
    experts: HashMap<(u32, u32), bool>,
}

impl LayerInventory {
    pub(crate) fn new(layers: usize, invalid: fn(String) -> ShardError) -> Result<Self> {
        Ok(Self {
            invalid,
            stats: crate::try_default_vec(layers, "layer byte breakdown")?,
            presence: crate::try_default_vec(layers, "layer coverage")?,
            experts: HashMap::new(),
        })
    }

    pub(crate) fn record(
        &mut self,
        layer: u32,
        role: LayerTensorRole,
        name: &str,
        dtype: TensorDtype,
        shape: &[u64],
        bytes: u64,
    ) -> Result<()> {
        // classify_tensor has already checked the layer bound. Even an empty
        // tensor contributes to coverage and dense-prefix checks.
        let presence = &mut self.presence[layer as usize];
        presence.populated = true;
        let stat = &mut self.stats[layer as usize];
        stat.layer_index = layer;
        stat.is_moe |= role.is_moe();
        stat.total_bytes = stat
            .total_bytes
            .checked_add(bytes)
            .ok_or(ShardError::ArithmeticOverflow("per_layer_bytes"))?;
        let category = match role {
            LayerTensorRole::Attention => &mut stat.attention_bytes,
            LayerTensorRole::Dense => &mut stat.dense_bytes,
            LayerTensorRole::MoeRouter => {
                // A shared expert's private gate contributes router bytes but
                // never selects an indexed expert.
                let routed = !name.split('.').any(|part| part == "shared_expert_gate");
                presence.requires_routing |= routed;
                // Classification already restricts these to router modules,
                // including mlp.gate, block_sparse_moe.gate and moe.gate.
                if routed
                    && dtype.is_unpacked_float()
                    && (name.ends_with(".gate.weight") || name.ends_with(".router.weight"))
                {
                    if let [rows, _] = shape {
                        if presence
                            .router_rows
                            .is_some_and(|previous| previous != *rows)
                        {
                            return Err((self.invalid)(format!(
                                "inconsistent router rows at layer {layer}"
                            )));
                        }
                        presence.router_rows = Some(*rows);
                    }
                }
                &mut stat.moe_router_bytes
            }
            LayerTensorRole::SharedExpert => &mut stat.moe_shared_bytes,
            LayerTensorRole::RoutedExpert(id) => {
                presence.requires_routing = true;
                self.experts
                    .try_reserve(1)
                    .map_err(|_| ShardError::MemoryLimitExceeded {
                        requested_bytes: (self.experts.len() as u64 + 1) * 16,
                        context: "distinct routed experts",
                    })?;
                *self.experts.entry((layer, id)).or_default() |= is_expert_weight(name, bytes);
                &mut stat.moe_routed_bytes
            }
            LayerTensorRole::FusedRoutedExperts => {
                presence.requires_routing = true;
                presence
                    .observe_fused(name, dtype, shape, bytes)
                    .map_err(|msg| (self.invalid)(format!("{msg} at layer {layer}")))?;
                &mut stat.moe_routed_bytes
            }
            LayerTensorRole::EngramTable => &mut stat.engram_bytes,
        };
        // Each category is a subset of the checked total above.
        *category += bytes;
        Ok(())
    }

    pub(crate) fn finish(
        mut self,
        pool: u32,
        top_k: u32,
        dense_prefix: u32,
    ) -> Result<Vec<LayerByteBreakdown>> {
        let invalid = self.invalid;
        if pool != 0 {
            if let Some(&(layer, id)) = self.experts.keys().filter(|(_, id)| *id >= pool).min() {
                return Err(invalid(format!(
                    "layer {layer} contains routed expert id {id}, which is out of range for num_routed_experts ({pool})"
                )));
            }
        }
        // Join IDs to the router only after all primary and supplemental
        // shards have contributed. V1 has no row-to-expert remapping.
        for ((layer, id), has_weight) in self.experts {
            if !has_weight {
                continue;
            }
            self.stats[layer as usize].num_routed_experts_present += 1;
            let presence = &mut self.presence[layer as usize];
            if presence.router_rows.is_none_or(|rows| u64::from(id) < rows) {
                presence.selectable_experts += 1;
            }
        }
        for (idx, stat) in self.stats.iter_mut().enumerate() {
            let presence = &self.presence[idx];
            if !presence.populated {
                return Err(invalid(format!("layer {idx} contains zero tensors")));
            }
            if stat.is_moe && stat.layer_index < dense_prefix {
                return Err(invalid(format!(
                    "layer {idx} lies within first_k_dense_replace ({dense_prefix}) dense prefix but contains MoE tensors"
                )));
            }
            // A projection stack is not an additional set of expert IDs.
            // Every known representation must independently support top_k.
            if let Some(count) = presence.fused_axis {
                if top_k > count {
                    return Err(invalid(format!(
                        "num_experts_per_tok ({top_k}) exceeds fused expert count ({count}) at layer {idx}"
                    )));
                }
                if pool != 0 && count > pool {
                    return Err(invalid(format!(
                        "fused expert count ({count}) exceeds num_routed_experts ({pool}) at layer {idx}"
                    )));
                }
            }
            if let Some(rows) = presence.router_rows {
                if u64::from(top_k) > rows {
                    return Err(invalid(format!(
                        "num_experts_per_tok ({top_k}) exceeds router rows ({rows}) at layer {idx}"
                    )));
                }
                if let Some(count) = presence.fused_axis {
                    // A standard fused stack must cover the entire router axis.
                    if rows != u64::from(count) || (pool != 0 && rows != u64::from(pool)) {
                        return Err(invalid(format!(
                            "router rows contradict fused expert pool at layer {idx}"
                        )));
                    }
                }
            }
            let present = stat.num_routed_experts_present;
            let has_fused = presence.fused_axis.is_some() || presence.opaque_fused_weights;
            if presence.requires_routing && (present > 0 || !has_fused) && top_k > present {
                return Err(invalid(format!(
                    "num_experts_per_tok ({top_k}) exceeds observed routed expert count ({present}) at layer {idx}"
                )));
            }
            if present > 0 && top_k > presence.selectable_experts {
                return Err(invalid(format!(
                    "num_experts_per_tok ({top_k}) exceeds selectable routed expert count ({}) at layer {idx}",
                    presence.selectable_experts
                )));
            }
            stat.active_vram_bytes = Some(stat.total_bytes);
        }
        Ok(self.stats)
    }
}

impl From<JsonObject<Self>> for LayerByteBreakdown {
    fn from(JsonObject(stats): JsonObject<Self>) -> Self {
        stats
    }
}

/// Shared boundary tensors (`embed`, `norm`, `lm_head`, and optional `engram` tables)
/// separated for client boundary hosting (`INV-4`) and split storage vs active VRAM planning.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct SharedTensorsSummary {
    pub embed: Vec<ExpectedTensor>,
    pub norm: Vec<ExpectedTensor>,
    pub lm_head: Vec<ExpectedTensor>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub engram: Vec<ExpectedTensor>,
}

impl<'de> Deserialize<'de> for SharedTensorsSummary {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut budget = ManifestDecodeBudget::new();
        SharedTensorsSummarySeed {
            budget: &mut budget,
            deferred_error: None,
        }
        .deserialize(deserializer)
    }
}

/// Metadata for a single immutable content-addressed shard file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ShardEntry {
    pub shard_id: String,
    pub kind: ShardKind,
    pub layer_range: Option<LayerRange>,
    pub relative_path: String,
    pub chunks_index_path: String,
    pub total_bytes: u64,
    pub n_chunks: u32,
    pub chunk_root: String,
    pub expected_tensors: Vec<ExpectedTensor>,
}

impl<'de> Deserialize<'de> for ShardEntry {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut budget = ManifestDecodeBudget::new();
        ShardEntrySeed {
            budget: &mut budget,
            deferred_error: None,
        }
        .deserialize(deserializer)
    }
}

impl ShardEntry {
    /// Parse `chunk_root` hex string into a 32-byte digest.
    pub fn chunk_root_bytes(&self) -> Result<[u8; 32]> {
        decode_hex_32(&self.chunk_root, "chunk_root")
    }

    /// Check a fetched chunk against this pinned entry and the requested index.
    /// Use the validated model's chunk size. The proof alone cannot authenticate
    /// the tree width: different widths can have the same path at a given leaf.
    pub fn verify_chunk(
        &self,
        chunk_size: u32,
        requested: u32,
        bytes: &[u8],
        proof: &crate::ChunkMerkleProof,
    ) -> Result<()> {
        let size = u64::from(validate_chunk_size(chunk_size)?);
        if self.total_bytes.div_ceil(size) != u64::from(self.n_chunks)
            || requested >= self.n_chunks
            || proof.chunk_index != requested
            || proof.total_chunks != self.n_chunks
            || bytes.len() as u64 != (self.total_bytes - u64::from(requested) * size).min(size)
        {
            return Err(ShardError::InvalidMerkleProof {
                chunk_index: requested,
                reason: "chunk index, count or length differs from the requested shard".into(),
            });
        }
        crate::verify_chunk_proof(bytes, proof, &self.chunk_root_bytes()?)
    }

    /// Compute deterministic BLAKE3 digest over the canonical sorted `expected_tensors` list.
    pub fn tensor_list_digest(&self) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(b"pu-shard-tensors-v1");
        hasher.update(&(self.expected_tensors.len() as u32).to_le_bytes());
        for t in &self.expected_tensors {
            hasher.update(&(t.name.len() as u32).to_le_bytes());
            hasher.update(t.name.as_bytes());
            hasher.update(&t.dtype.to_code().to_le_bytes());
            hasher.update(&(t.shape.len() as u32).to_le_bytes());
            for &dim in &t.shape {
                hasher.update(&dim.to_le_bytes());
            }
            hasher.update(&t.byte_len.to_le_bytes());
        }
        *hasher.finalize().as_bytes()
    }

    /// Strictly validate this shard entry's paths, bounds, chunk count, root encoding,
    /// tensor descriptors, and binding of every tensor's classification to `kind` and `layer_range` (`INV-2`, `S2`).
    pub fn validate_entry(&self, num_layers: u32, chunk_size: u32) -> Result<()> {
        if num_layers == 0 || num_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::ManifestValidation(format!(
                "num_layers ({num_layers}) must be in 1..={MAX_MODEL_LAYERS}"
            )));
        }
        validate_chunk_size(chunk_size)?;

        if self.shard_id.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "shard_id must not be empty".to_string(),
            ));
        }

        validate_safe_rel_path(&self.relative_path)?;
        validate_safe_rel_path(&self.chunks_index_path)?;
        if self.relative_path == self.chunks_index_path {
            return Err(ShardError::DuplicateShardPath(self.relative_path.clone()));
        }

        if self.total_bytes == 0 {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' has total_bytes == 0",
                self.shard_id
            )));
        }
        let expected_chunks = self.total_bytes.div_ceil(u64::from(chunk_size));
        if self.n_chunks == 0 || u64::from(self.n_chunks) != expected_chunks {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' n_chunks ({}) != ceil({}/{}) ({expected_chunks})",
                self.shard_id, self.n_chunks, self.total_bytes, chunk_size
            )));
        }
        u64::from(self.n_chunks)
            .checked_mul(32)
            .ok_or(ShardError::ArithmeticOverflow("chunks.idx byte length"))?;

        self.chunk_root_bytes()?;

        if self.expected_tensors.is_empty() {
            return Err(ShardError::ManifestValidation(format!(
                "shard '{}' must declare at least one expected tensor",
                self.shard_id
            )));
        }

        // Validate layer_range presence and bounds according to kind.
        let required_range = match self.kind {
            ShardKind::Embed | ShardKind::Norm | ShardKind::LmHead => {
                if self.layer_range.is_some() {
                    return Err(ShardError::ManifestValidation(format!(
                        "shared boundary shard '{}' ({:?}) must not declare layer_range",
                        self.shard_id, self.kind
                    )));
                }
                None
            }
            ShardKind::LayerRange
            | ShardKind::RoutedExpert
            | ShardKind::SharedExpert
            | ShardKind::Attn
            | ShardKind::DenseMlp => {
                let range = self.layer_range.ok_or_else(|| {
                    ShardError::ManifestValidation(format!(
                        "layer shard '{}' ({:?}) is missing layer_range",
                        self.shard_id, self.kind
                    ))
                })?;
                if range.start >= range.end || range.end > num_layers {
                    return Err(ShardError::ManifestValidation(format!(
                        "shard '{}' has invalid layer_range [{}, {}) for num_layers {num_layers}",
                        self.shard_id, range.start, range.end
                    )));
                }
                Some(range)
            }
        };

        let mut covered_layers = match (self.kind, required_range) {
            (ShardKind::LayerRange, Some(r)) => {
                if self.expected_tensors.len() < r.len() as usize {
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' declares {} layers [{}, {}) but only lists {} expected tensors",
                        self.shard_id,
                        r.len(),
                        r.start,
                        r.end,
                        self.expected_tensors.len()
                    )));
                }
                Some(vec![false; r.len() as usize])
            }
            _ => None,
        };

        let mut payload_bytes = 0u64;
        let mut min_header_bytes = 1u64; // opening brace
        let mut prev_name: Option<&str> = None;
        for t in &self.expected_tensors {
            t.validate()?;
            payload_bytes = payload_bytes
                .checked_add(t.byte_len)
                .ok_or(ShardError::ArithmeticOverflow("shard tensor payload"))?;
            // One separator or closing brace per record. Escaping, nonempty
            // shapes, wider offsets, metadata and padding can only add bytes.
            const RECORD: &str = r#""":{"dtype":"","shape":[],"data_offsets":[0,0]},"#;
            min_header_bytes += (RECORD.len() + t.name.len() + t.dtype.as_str().len()) as u64;
            if let Some(prev) = prev_name {
                if t.name.as_str() <= prev {
                    return Err(ShardError::ManifestValidation(format!(
                        "expected_tensors in shard '{}' must be strictly sorted by name",
                        self.shard_id
                    )));
                }
            }
            prev_name = Some(t.name.as_str());

            let placement = classify_tensor(&t.name, num_layers)?;
            match (self.kind, placement, required_range) {
                (
                    ShardKind::Embed,
                    TensorPlacement::Shared(SharedBoundaryKind::Embed | SharedBoundaryKind::Engram),
                    None,
                )
                | (ShardKind::Norm, TensorPlacement::Shared(SharedBoundaryKind::Norm), None)
                | (ShardKind::LmHead, TensorPlacement::Shared(SharedBoundaryKind::LmHead), None) => {
                }
                (ShardKind::LayerRange, TensorPlacement::Layer { layer_idx, .. }, Some(range))
                    if range.contains(layer_idx) =>
                {
                    if let Some(ref mut cov) = covered_layers {
                        cov[(layer_idx - range.start) as usize] = true;
                    }
                }
                (
                    ShardKind::RoutedExpert,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::RoutedExpert(_) | LayerTensorRole::FusedRoutedExperts,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::SharedExpert,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::SharedExpert,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::Attn,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::Attention,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                (
                    ShardKind::DenseMlp,
                    TensorPlacement::Layer {
                        layer_idx,
                        role: LayerTensorRole::Dense,
                    },
                    Some(range),
                ) if range.contains(layer_idx) => {}
                _ => {
                    return Err(ShardError::ManifestValidation(format!(
                        "tensor '{}' (classified as {:?}) does not belong to shard '{}' (kind {:?}, layer_range {:?})",
                        t.name, placement, self.shard_id, self.kind, self.layer_range
                    )));
                }
            }
        }

        // Tight offsets leave exactly the length prefix and JSON header.
        // Check this even for shards outside a requested stage, before reading
        // any index whose length is derived from the advertised file size.
        let header_bytes = self
            .total_bytes
            .checked_sub(payload_bytes)
            .and_then(|framing| framing.checked_sub(8));
        if !header_bytes
            .is_some_and(|n| (min_header_bytes..=MAX_SAFETENSORS_HEADER_BYTES).contains(&n))
        {
            return Err(ShardError::TensorListMismatch {
                shard_id: self.shard_id.clone(),
                details: "declared file size is incompatible with tensor payload and header bounds"
                    .into(),
            });
        }

        if let (Some(range), Some(cov)) = (required_range, covered_layers) {
            for (offset, present) in cov.into_iter().enumerate() {
                if !present {
                    let missing_layer = range.start + offset as u32;
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' declares [{}, {}) but contains zero tensors for layer {missing_layer}",
                        self.shard_id, range.start, range.end
                    )));
                }
            }
        }

        Ok(())
    }
}

/// Rich JSON model manifest (`manifest.json`) indexing all immutable shards (`INV-2`, `R07`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ModelManifest {
    pub manifest_version: u32,
    pub model_id: String,
    pub architecture: String,
    pub arch_id: u16,
    pub dtype: String,
    pub num_layers: u32,
    pub hidden_size: u32,
    pub vocab_size: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub num_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub first_k_dense_replace: u32,
    pub is_moe: bool,
    pub has_mla: bool,
    pub kv_lora_rank: Option<u32>,
    pub qk_rope_head_dim: Option<u32>,
    /// Wide-state boundary expansion multiplier (`1` for standard residual stream; `>1` for mHC).
    pub state_width_multiplier: u32,
    /// Optional block-AttnRes boundary depth.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attn_res_blocks: Option<u32>,
    /// Fixed per-sequence recurrent state bytes per layer for hybrid KDA/GatedDeltaNet/SSM models.
    pub recurrent_state_bytes_per_layer: u64,
    /// Ordered HF attention schedule. Omitted by uniform and base V1 models.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layer_types: Option<Vec<String>>,
    /// Optional CSA2 / sliding sparse attention window size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub csa_window_size: Option<u32>,
    /// Optional total tensor weight storage bytes across all shards (including offloaded Engram tables).
    /// Derived from verified descriptors when omitted in base V1 manifests; rejected if contradictory.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub storage_total_bytes: Option<u64>,
    /// Baseline VRAM bytes for all weights. V1 carries no local offload plan.
    /// Placement decisions belong to the local planner, not the shard store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_vram_weight_bytes: Option<u64>,
    pub tied_embeddings: bool,
    pub chunk_size: u32,
    pub config_digest: String,
    pub per_layer_bytes: Vec<u64>,
    pub per_layer_stats: Vec<LayerByteBreakdown>,
    /// All architectural layer boundaries (`0..=num_layers`) at which the model may legally be
    /// partitioned. Note: `verify_stage_range` verifies any contiguous union of published
    /// `LayerRange` shards present in this store (plus overlapping supplemental shards), which is
    /// a subset of architectural boundaries when a store merges multiple layers per shard.
    pub legal_cut_indices: Vec<u32>,
    pub kv_bytes_per_token_per_layer: u64,
    pub shared_tensors: SharedTensorsSummary,
    pub shards: Vec<ShardEntry>,
    pub source_metadata: BTreeMap<String, String>,
}

impl<'de> Deserialize<'de> for ModelManifest {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        ManifestDeserializeSeed::new(true, None).deserialize(deserializer)
    }
}

impl ModelManifest {
    /// Undiscounted V1 state bytes: full KV plus the declared fixed state on
    /// every layer. Verifying shard bytes does not authenticate a schedule.
    /// Only a planner with an independently trusted layout can omit buffers
    /// or apply a window. This total is not an admission decision.
    pub fn stage_state_bytes(&self, range: LayerRange, tokens: u64) -> Result<u64> {
        self.validate()?;
        if range.is_empty() || range.end > self.num_layers {
            return Err(ShardError::StageRangeNotFound {
                start: range.start,
                end: range.end,
            });
        }
        if let Some(types) = &self.layer_types {
            for i in range.start..range.end {
                let kind = LayerState::parse(&types[i as usize]).ok_or_else(|| {
                    ShardError::ManifestValidation(format!("unknown state layout at layer {i}"))
                })?;
                if matches!(kind, LayerState::Hybrid | LayerState::Recurrent)
                    && self.recurrent_state_bytes_per_layer == 0
                {
                    return Err(ShardError::ManifestValidation(format!(
                        "missing recurrent state size at layer {i}"
                    )));
                }
            }
        }
        self.kv_bytes_per_token_per_layer
            .checked_mul(tokens)
            .and_then(|kv| kv.checked_add(self.recurrent_state_bytes_per_layer))
            .and_then(|bytes| bytes.checked_mul(u64::from(range.len())))
            .ok_or(ShardError::ArithmeticOverflow("stage state bytes"))
    }

    /// Look up a shared or layer-local Engram table descriptor in the validated
    /// inventory. The descriptor reports storage bytes, not a VRAM discount.
    pub fn engram_tensor(&self, name: &str) -> Result<&ExpectedTensor> {
        self.validate()?;
        if !matches!(
            classify_tensor(name, self.num_layers)?,
            TensorPlacement::Shared(SharedBoundaryKind::Engram)
                | TensorPlacement::Layer {
                    role: LayerTensorRole::EngramTable,
                    ..
                }
        ) {
            return Err(ShardError::ManifestValidation(
                "not an Engram tensor".into(),
            ));
        }
        self.shards
            .iter()
            .find_map(|shard| {
                let tensors = &shard.expected_tensors;
                let i = tensors
                    .binary_search_by(|t| t.name.as_str().cmp(name))
                    .ok()?;
                Some(&tensors[i])
            })
            .ok_or_else(|| ShardError::ManifestValidation("unknown Engram tensor".into()))
    }

    /// Enforce the exact same cumulative descriptor count and expanded-memory budgets as
    /// streaming deserialization so `split` can never publish a manifest rejected on load (`INV-2`, `INV-7`, `S2`).
    fn validate_memory_budgets(&self) -> Result<()> {
        let mut preflight = ManifestPreflight::new(
            &self.model_id,
            &self.architecture,
            &self.dtype,
            self.layer_types.as_deref(),
            self.num_layers as usize,
            self.legal_cut_indices.len(),
        )?;
        let dimensions = |t: &ExpectedTensor| (t.name.len(), t.shape.len());
        for summary in [
            &self.shared_tensors.embed,
            &self.shared_tensors.norm,
            &self.shared_tensors.lm_head,
            &self.shared_tensors.engram,
        ] {
            preflight.descriptors(summary.iter().map(dimensions))?;
        }
        for shard in &self.shards {
            preflight.shard(
                &shard.shard_id,
                &shard.relative_path,
                &shard.chunks_index_path,
                shard.expected_tensors.iter().map(dimensions),
            )?;
        }

        Ok(())
    }

    /// Strictly validate every schema invariant, path rule, range coverage, tensor placement,
    /// KV capacity consistency, and metadata reconciliation (`INV-2`, `S2`).
    pub fn validate(&self) -> Result<()> {
        if self.manifest_version != MANIFEST_JSON_VERSION {
            return Err(ShardError::ManifestValidation(format!(
                "unsupported manifest_version {} (expected {MANIFEST_JSON_VERSION})",
                self.manifest_version
            )));
        }
        if self.model_id.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "model_id must not be empty".to_string(),
            ));
        }
        if self.architecture.trim().is_empty() {
            return Err(ShardError::ManifestValidation(
                "architecture must not be empty".to_string(),
            ));
        }
        // Require a valid canonical safetensors dtype.
        let parsed_dtype = TensorDtype::from_str(&self.dtype).map_err(|_| {
            ShardError::ManifestValidation(format!("invalid model dtype '{}'", self.dtype))
        })?;

        if self.num_layers == 0 || self.num_layers > MAX_MODEL_LAYERS {
            return Err(ShardError::ManifestValidation(format!(
                "num_layers ({}) must be in 1..={MAX_MODEL_LAYERS}",
                self.num_layers
            )));
        }
        if self.hidden_size == 0 {
            return Err(ShardError::ManifestValidation(
                "hidden_size must be > 0".to_string(),
            ));
        }
        if self.vocab_size == 0 {
            return Err(ShardError::ManifestValidation(
                "vocab_size must be > 0".to_string(),
            ));
        }
        if self.first_k_dense_replace > self.num_layers {
            return Err(ShardError::ManifestValidation(format!(
                "first_k_dense_replace ({}) exceeds num_layers ({})",
                self.first_k_dense_replace, self.num_layers
            )));
        }
        if self.state_width_multiplier == 0 {
            return Err(ShardError::ManifestValidation(
                "state_width_multiplier must be >= 1".to_string(),
            ));
        }
        if self.attn_res_blocks == Some(0) {
            return Err(ShardError::ManifestValidation(
                "attn_res_blocks must be >= 1 when specified".to_string(),
            ));
        }
        if let Some(types) = &self.layer_types {
            validate_layer_types(types, self.num_layers).map_err(ShardError::ManifestValidation)?;
        }
        if self.csa_window_size == Some(0) {
            return Err(ShardError::ManifestValidation(
                "csa_window_size must be >= 1 when specified".to_string(),
            ));
        }
        if self.kv_bytes_per_token_per_layer == 0 {
            return Err(ShardError::ManifestValidation(
                "kv_bytes_per_token_per_layer must be > 0".to_string(),
            ));
        }
        if self.has_mla {
            let lora_rank = self.kv_lora_rank.filter(|&r| r > 0).ok_or_else(|| {
                ShardError::ManifestValidation(
                    "MLA manifest (has_mla=true) must declare kv_lora_rank > 0".to_string(),
                )
            })?;
            let rope_dim = self.qk_rope_head_dim.ok_or_else(|| {
                ShardError::ManifestValidation(
                    "MLA manifest (has_mla=true) must declare qk_rope_head_dim".to_string(),
                )
            })?;
            let expected_kv_bits = u64::from(lora_rank)
                .checked_add(u64::from(rope_dim))
                .and_then(|v| v.checked_mul(parsed_dtype.bit_size()))
                .ok_or(ShardError::ArithmeticOverflow(
                    "MLA kv_bytes_per_token_per_layer",
                ))?;
            if !expected_kv_bits.is_multiple_of(8) {
                return Err(ShardError::ManifestValidation(format!(
                    "MLA KV bit width ({expected_kv_bits}) is not byte-aligned"
                )));
            }
            let expected_kv_bytes = expected_kv_bits / 8;
            if self.kv_bytes_per_token_per_layer != expected_kv_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "MLA kv_bytes_per_token_per_layer ({}) does not match (kv_lora_rank ({lora_rank}) + qk_rope_head_dim ({rope_dim})) * dtype_bits ({}) / 8 = {expected_kv_bytes}",
                    self.kv_bytes_per_token_per_layer,
                    parsed_dtype.bit_size()
                )));
            }
        } else {
            if self.kv_lora_rank.is_some() || self.qk_rope_head_dim.is_some() {
                return Err(ShardError::ManifestValidation(
                    "non-MLA manifest (has_mla=false) must not declare kv_lora_rank or qk_rope_head_dim"
                        .to_string(),
                ));
            }
            if self.num_kv_heads == 0 {
                return Err(ShardError::ManifestValidation(
                    "num_kv_heads must be > 0 for non-MLA models".to_string(),
                ));
            }
            if self.head_dim == 0 {
                return Err(ShardError::ManifestValidation(
                    "head_dim must be > 0 for non-MLA models".to_string(),
                ));
            }
            let expected_kv_bits = 2u64
                .checked_mul(u64::from(self.num_kv_heads))
                .and_then(|v| v.checked_mul(u64::from(self.head_dim)))
                .and_then(|v| v.checked_mul(parsed_dtype.bit_size()))
                .ok_or(ShardError::ArithmeticOverflow(
                    "non-MLA kv_bytes_per_token_per_layer",
                ))?;
            if !expected_kv_bits.is_multiple_of(8) {
                return Err(ShardError::ManifestValidation(format!(
                    "non-MLA KV bit width ({expected_kv_bits}) is not byte-aligned"
                )));
            }
            let expected_kv_bytes = expected_kv_bits / 8;
            if self.kv_bytes_per_token_per_layer != expected_kv_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "kv_bytes_per_token_per_layer ({}) does not match 2 * num_kv_heads ({}) * head_dim ({}) * dtype_bits ({}) / 8 = {expected_kv_bytes}",
                    self.kv_bytes_per_token_per_layer,
                    self.num_kv_heads,
                    self.head_dim,
                    parsed_dtype.bit_size()
                )));
            }
        }
        if u32::try_from(self.kv_bytes_per_token_per_layer).is_err() {
            return Err(ShardError::ManifestValidation(format!(
                "kv_bytes_per_token_per_layer ({}) exceeds V1 u32 maximum ({})",
                self.kv_bytes_per_token_per_layer,
                u32::MAX
            )));
        }
        validate_metadata_map_budget(&self.source_metadata, MAX_METADATA_EXPANDED_BYTES as u64)?;
        if self.num_routed_experts > 0 && !self.is_moe {
            return Err(ShardError::ManifestValidation(
                "manifest declares num_routed_experts > 0 with is_moe=false".to_string(),
            ));
        }
        if self.num_experts_per_tok > crate::MAX_TOP_K {
            return Err(ShardError::ManifestValidation(format!(
                "num_experts_per_tok exceeds {}",
                crate::MAX_TOP_K
            )));
        }
        if self.num_experts_per_tok > 0 && !self.is_moe {
            return Err(ShardError::ManifestValidation(
                "manifest declares num_experts_per_tok > 0 with is_moe=false".to_string(),
            ));
        }
        if self.num_routed_experts > 0 && self.num_experts_per_tok > self.num_routed_experts {
            return Err(ShardError::ManifestValidation(format!(
                "num_experts_per_tok ({}) exceeds declared num_routed_experts ({})",
                self.num_experts_per_tok, self.num_routed_experts
            )));
        }
        if self.is_moe && self.first_k_dense_replace == self.num_layers {
            return Err(ShardError::ManifestValidation(format!(
                "first_k_dense_replace ({}) marks all {} layers dense despite is_moe=true",
                self.first_k_dense_replace, self.num_layers
            )));
        }
        validate_chunk_size(self.chunk_size)?;
        decode_hex_32(&self.config_digest, "config_digest")?;

        let n_layers = self.num_layers as usize;
        if self.per_layer_bytes.len() != n_layers {
            return Err(ShardError::ManifestValidation(format!(
                "per_layer_bytes length {} does not match num_layers {}",
                self.per_layer_bytes.len(),
                self.num_layers
            )));
        }
        if self.per_layer_stats.len() != n_layers {
            return Err(ShardError::ManifestValidation(format!(
                "per_layer_stats length {} does not match num_layers {}",
                self.per_layer_stats.len(),
                self.num_layers
            )));
        }

        if self.legal_cut_indices.is_empty() {
            return Err(ShardError::ManifestValidation(
                "legal_cut_indices must not be empty".to_string(),
            ));
        }
        for window in self.legal_cut_indices.windows(2) {
            if window[0] >= window[1] {
                return Err(ShardError::ManifestValidation(
                    "legal_cut_indices must be strictly ascending".to_string(),
                ));
            }
        }
        if self.legal_cut_indices.first() != Some(&0)
            || self.legal_cut_indices.last() != Some(&self.num_layers)
        {
            return Err(ShardError::ManifestValidation(format!(
                "legal_cut_indices must start at 0 and end at num_layers ({})",
                self.num_layers
            )));
        }

        if self.shards.is_empty() || self.shards.len() > MAX_SHARDS {
            return Err(ShardError::ManifestValidation(format!(
                "manifest shard count {} must be in 1..={MAX_SHARDS}",
                self.shards.len()
            )));
        }

        let total_declared_tensors: usize =
            self.shards.iter().map(|s| s.expected_tensors.len()).sum();
        let mut seen_ids: HashSet<&str> = HashSet::new();
        seen_ids
            .try_reserve(self.shards.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (self.shards.len() as u64).saturating_mul(24),
                context: "manifest validation shard_id set",
            })?;
        let mut seen_paths: HashSet<&str> = HashSet::new();
        seen_paths
            .try_reserve(self.shards.len().saturating_mul(2))
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (self.shards.len() as u64).saturating_mul(48),
                context: "manifest validation path set",
            })?;
        let mut seen_tensors: HashSet<&str> = HashSet::new();
        seen_tensors
            .try_reserve(total_declared_tensors)
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (total_declared_tensors as u64).saturating_mul(24),
                context: "manifest validation tensor set",
            })?;
        let mut layer_ranges = Vec::new();
        layer_ranges
            .try_reserve_exact(self.shards.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (self.shards.len() as u64)
                    .saturating_mul(std::mem::size_of::<LayerRange>() as u64),
                context: "manifest validation layer ranges",
            })?;

        let mut inventory = LayerInventory::new(n_layers, ShardError::ManifestValidation)?;
        let mut kv = KvLayout::new(self.hidden_size, self.kv_lora_rank, self.qk_rope_head_dim);

        let mut computed_embed: Vec<&ExpectedTensor> = Vec::new();
        let mut computed_norm: Vec<&ExpectedTensor> = Vec::new();
        let mut computed_lm_head: Vec<&ExpectedTensor> = Vec::new();
        let mut computed_engram: Vec<&ExpectedTensor> = Vec::new();
        let mut computed_storage_bytes: u64 = 0;
        let mut total_model_bytes: u64 = 0;

        for shard in &self.shards {
            shard.validate_entry(self.num_layers, self.chunk_size)?;
            total_model_bytes = total_model_bytes
                .checked_add(shard.total_bytes)
                .ok_or(ShardError::ArithmeticOverflow("total_model_bytes"))?;

            if !seen_ids.insert(shard.shard_id.as_str()) {
                return Err(ShardError::ManifestValidation(format!(
                    "duplicate shard_id '{}'",
                    shard.shard_id
                )));
            }
            if !seen_paths.insert(shard.relative_path.as_str()) {
                return Err(ShardError::DuplicateShardPath(shard.relative_path.clone()));
            }
            if !seen_paths.insert(shard.chunks_index_path.as_str()) {
                return Err(ShardError::DuplicateShardPath(
                    shard.chunks_index_path.clone(),
                ));
            }

            for t in &shard.expected_tensors {
                if !seen_tensors.insert(t.name.as_str()) {
                    return Err(ShardError::DuplicateTensor(t.name.clone()));
                }
                computed_storage_bytes = computed_storage_bytes
                    .checked_add(t.byte_len)
                    .ok_or(ShardError::ArithmeticOverflow("storage_total_bytes"))?;

                match classify_tensor(&t.name, self.num_layers)? {
                    TensorPlacement::Shared(SharedBoundaryKind::Embed) => {
                        computed_embed.push(t);
                    }
                    TensorPlacement::Shared(SharedBoundaryKind::Norm) => {
                        computed_norm.push(t);
                    }
                    TensorPlacement::Shared(SharedBoundaryKind::LmHead) => {
                        computed_lm_head.push(t);
                    }
                    TensorPlacement::Shared(SharedBoundaryKind::Engram) => {
                        computed_engram.push(t);
                    }
                    TensorPlacement::Layer { layer_idx, role } => {
                        if role == LayerTensorRole::Attention {
                            kv.observe(&t.name, t.dtype, &t.shape)
                                .map_err(|msg| ShardError::ManifestValidation(msg.into()))?;
                        }
                        inventory
                            .record(layer_idx, role, &t.name, t.dtype, &t.shape, t.byte_len)?;
                    }
                }
            }

            if shard.kind == ShardKind::LayerRange {
                let range = shard.layer_range.ok_or_else(|| {
                    ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' is missing layer_range",
                        shard.shard_id
                    ))
                })?;
                if self.legal_cut_indices.binary_search(&range.start).is_err()
                    || self.legal_cut_indices.binary_search(&range.end).is_err()
                {
                    return Err(ShardError::ManifestValidation(format!(
                        "LayerRange shard '{}' [{}, {}) boundaries are not in legal_cut_indices",
                        shard.shard_id, range.start, range.end
                    )));
                }
                layer_ranges.push(range);
            }
        }

        layer_ranges.sort();
        validate_layer_ranges(&layer_ranges, self.num_layers)?;
        kv.check_gqa_width(self.num_kv_heads, self.head_dim)
            .map_err(|msg| ShardError::ManifestValidation(msg.into()))?;

        // Reconcile per-layer byte totals, detailed per-layer stats, and MoE routing invariants.
        let stats = inventory.finish(
            self.num_routed_experts,
            self.num_experts_per_tok,
            self.first_k_dense_replace,
        )?;
        let observed_moe = stats.iter().any(|s| s.is_moe);
        for (idx, mut expected_stat) in stats.into_iter().enumerate() {
            if self.per_layer_bytes[idx] != expected_stat.total_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "per_layer_bytes[{idx}] ({}) does not match expected tensors total ({})",
                    self.per_layer_bytes[idx], expected_stat.total_bytes
                )));
            }
            let actual_stat = &self.per_layer_stats[idx];
            // Base V1 manifests may omit the resident weight total, but cannot
            // replace it with a smaller, unauthenticated offload estimate.
            if actual_stat.active_vram_bytes.is_none() {
                expected_stat.active_vram_bytes = None;
            }
            if actual_stat != &expected_stat {
                return Err(ShardError::ManifestValidation(format!(
                    "per_layer_stats[{idx}] does not match expected tensors breakdown"
                )));
            }
        }

        if observed_moe && !self.is_moe {
            return Err(ShardError::ManifestValidation(
                "manifest declares is_moe=false despite MoE layer tensors".to_string(),
            ));
        }
        if self.num_routed_experts == 0 && self.num_experts_per_tok > 0 && !observed_moe {
            return Err(ShardError::ManifestValidation(format!(
                "num_experts_per_tok ({}) declared without any routed experts or MoE layers",
                self.num_experts_per_tok
            )));
        }

        // Reconcile optional split storage vs active VRAM weight accounting (deriving omitted
        // values from verified descriptors for base V1 compatibility while rejecting contradictions).
        if let Some(declared_storage) = self.storage_total_bytes {
            if declared_storage != computed_storage_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "storage_total_bytes ({declared_storage}) does not match expected tensors payload total ({computed_storage_bytes})"
                )));
            }
        }
        if let Some(declared_active) = self.active_vram_weight_bytes {
            if declared_active != computed_storage_bytes {
                return Err(ShardError::ManifestValidation(format!(
                    "active_vram_weight_bytes ({declared_active}) does not match resident model weights ({computed_storage_bytes})"
                )));
            }
        }

        // Reconcile shared boundary tensor summaries.
        computed_embed.sort_by(|a, b| a.name.cmp(&b.name));
        computed_norm.sort_by(|a, b| a.name.cmp(&b.name));
        computed_lm_head.sort_by(|a, b| a.name.cmp(&b.name));
        computed_engram.sort_by(|a, b| a.name.cmp(&b.name));
        let matches_refs = |actual: &[ExpectedTensor], expected: &[&ExpectedTensor]| -> bool {
            actual.len() == expected.len()
                && actual.iter().zip(expected.iter()).all(|(a, b)| a == *b)
        };
        if !matches_refs(&self.shared_tensors.embed, &computed_embed) {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.embed does not match embed shard expected_tensors".to_string(),
            ));
        }
        if !matches_refs(&self.shared_tensors.norm, &computed_norm) {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.norm does not match norm shard expected_tensors".to_string(),
            ));
        }
        if !matches_refs(&self.shared_tensors.lm_head, &computed_lm_head) {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.lm_head does not match lm_head shard expected_tensors".to_string(),
            ));
        }
        if !matches_refs(&self.shared_tensors.engram, &computed_engram) {
            return Err(ShardError::ManifestValidation(
                "shared_tensors.engram does not match engram shard expected_tensors".to_string(),
            ));
        }

        // Enforce the exact same cumulative descriptor count and expanded-memory budgets as
        // streaming deserialization so `split` can never publish an unreadable manifest (`INV-2`, `INV-7`).
        self.validate_memory_budgets()?;

        Ok(())
    }

    /// Derive fixed-width binary `ModelManifestV1` (`176 B`) and `ShardManifestV1` (`160 B`) records.
    pub fn to_binary_v1(&self) -> Result<(ModelManifestV1, Vec<ShardManifestV1>)> {
        self.validate()?;

        let model_id_hash = *blake3::hash(self.model_id.as_bytes()).as_bytes();
        let config_digest = decode_hex_32(&self.config_digest, "config_digest")?;
        let dtype_id = TensorDtype::from_str(&self.dtype)?.to_code();

        let mut flags = 0u16;
        if self.is_moe {
            flags |= MODEL_FLAG_IS_MOE;
        }
        if self.has_mla {
            flags |= MODEL_FLAG_HAS_MLA;
        }
        if self.tied_embeddings {
            flags |= MODEL_FLAG_TIED_EMBEDDINGS;
        }

        let mut total_model_bytes: u64 = 0;
        let mut shard_roots = Vec::with_capacity(self.shards.len());
        let mut shard_binaries = Vec::with_capacity(self.shards.len());

        for shard in &self.shards {
            total_model_bytes = total_model_bytes
                .checked_add(shard.total_bytes)
                .ok_or(ShardError::ArithmeticOverflow("total_model_bytes"))?;
            let chunk_root = shard.chunk_root_bytes()?;
            shard_roots.push(chunk_root);

            let (layer_start, layer_end) = match shard.layer_range {
                Some(r) => (
                    u16::try_from(r.start).map_err(|_| {
                        ShardError::BinaryCodec("layer_start exceeds u16 range".to_string())
                    })?,
                    u16::try_from(r.end).map_err(|_| {
                        ShardError::BinaryCodec("layer_end exceeds u16 range".to_string())
                    })?,
                ),
                None => (NONE_U16, NONE_U16),
            };

            let bin = ShardManifestV1 {
                version: MANIFEST_BINARY_VERSION_V1,
                kind: shard.kind,
                layer_start,
                layer_end,
                expert_id: NONE_U16,
                flags: 0,
                chunk_size: self.chunk_size,
                n_chunks: shard.n_chunks,
                total_bytes: shard.total_bytes,
                model_id_hash,
                shard_id_hash: *blake3::hash(shard.shard_id.as_bytes()).as_bytes(),
                chunk_root,
                tensor_list_digest: shard.tensor_list_digest(),
            };
            bin.validate()?;
            shard_binaries.push(bin);
        }

        let shards_root = compute_merkle_root(&shard_roots)?;
        let shard_count = u32::try_from(self.shards.len())
            .map_err(|_| ShardError::ArithmeticOverflow("shard_count"))?;
        let kv_bytes_u32 = u32::try_from(self.kv_bytes_per_token_per_layer)
            .map_err(|_| ShardError::ArithmeticOverflow("kv_bytes_per_token_per_layer u32"))?;

        let model_bin = ModelManifestV1 {
            version: MANIFEST_BINARY_VERSION_V1,
            arch_id: self.arch_id,
            dtype_id,
            flags,
            num_layers: self.num_layers,
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            num_routed_experts: self.num_routed_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            first_k_dense_replace: self.first_k_dense_replace,
            chunk_size: self.chunk_size,
            shard_count,
            kv_bytes_per_token_per_layer: kv_bytes_u32,
            total_model_bytes,
            model_id_hash,
            config_digest,
            shards_root,
        };
        model_bin.validate()?;

        Ok((model_bin, shard_binaries))
    }
}

pub(crate) fn decode_hex_32(s: &str, field: &str) -> Result<[u8; 32]> {
    if s.len() != 64 {
        return Err(ShardError::ManifestValidation(format!(
            "{field} must be 64 hex chars (32 bytes), got {} chars",
            s.len()
        )));
    }
    let bytes = hex::decode(s)
        .map_err(|e| ShardError::ManifestValidation(format!("{field} is not valid hex: {e}")))?;
    let mut out = [0u8; 32];
    out.copy_from_slice(&bytes);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inventory_counts_empty_tensors_and_checks_total_across_roles() {
        let mut inventory = LayerInventory::new(1, ShardError::InvalidConfig).unwrap();
        inventory
            .record(
                0,
                LayerTensorRole::SharedExpert,
                "shared_expert.weight",
                TensorDtype::U8,
                &[0],
                0,
            )
            .unwrap();
        let stats = inventory.finish(0, 0, 0).unwrap();
        assert!(stats[0].is_moe);
        assert_eq!(stats[0].total_bytes, 0);

        let mut inventory = LayerInventory::new(1, ShardError::InvalidConfig).unwrap();
        inventory
            .record(
                0,
                LayerTensorRole::Attention,
                "attn.weight",
                TensorDtype::U8,
                &[u64::MAX],
                u64::MAX,
            )
            .unwrap();
        assert!(matches!(
            inventory.record(
                0,
                LayerTensorRole::Dense,
                "mlp.weight",
                TensorDtype::U8,
                &[1],
                1
            ),
            Err(ShardError::ArithmeticOverflow("per_layer_bytes"))
        ));
    }

    #[test]
    fn packed_or_indexed_weights_cannot_mask_a_short_unpacked_stack() {
        let check = |count: u64, top_k| {
            let mut inventory = LayerInventory::new(1, ShardError::InvalidConfig)?;
            let fused = LayerTensorRole::FusedRoutedExperts;
            for (role, name, dtype, shape) in [
                (
                    fused,
                    "mlp.experts.up_proj.weight",
                    TensorDtype::BF16,
                    &[count, 4, 8][..],
                ),
                (
                    fused,
                    "mlp.experts.down_proj.weight",
                    TensorDtype::F4,
                    &[1, 8, 4],
                ),
                (
                    fused,
                    "mlp.experts.gate_proj.scales",
                    TensorDtype::F32,
                    &[1, 4, 1],
                ),
                (
                    LayerTensorRole::RoutedExpert(0),
                    "mlp.experts.0.w1",
                    TensorDtype::F16,
                    &[4, 8],
                ),
                (
                    LayerTensorRole::RoutedExpert(1),
                    "mlp.experts.1.w1",
                    TensorDtype::F16,
                    &[4, 8],
                ),
            ] {
                inventory.record(0, role, name, dtype, shape, dtype.checked_byte_len(shape)?)?;
            }
            inventory.finish(0, top_k, 0)
        };
        assert!(check(2, 2).is_ok());
        assert!(check(1, 1).is_ok());
        for count in [0, 1, u64::from(u32::MAX) + 1] {
            assert!(matches!(check(count, 2), Err(ShardError::InvalidConfig(_))));
        }
        assert!(
            matches!(check(3, 3), Err(ShardError::InvalidConfig(msg)) if msg.contains("observed routed expert count (2)"))
        );
    }

    #[test]
    fn native_fp8_router_limits_fanout_even_for_opaque_experts() {
        for dtype in [TensorDtype::F8_E4M3, TensorDtype::F8_E5M2] {
            let check = |rows| {
                let mut inventory = LayerInventory::new(1, ShardError::InvalidConfig)?;
                inventory.record(
                    0,
                    LayerTensorRole::MoeRouter,
                    "model.layers.0.mlp.gate.weight",
                    dtype,
                    &[rows, 4],
                    rows * 4,
                )?;
                inventory.record(
                    0,
                    LayerTensorRole::FusedRoutedExperts,
                    "model.layers.0.mlp.experts.up_proj.weight",
                    TensorDtype::F4,
                    &[8, 4],
                    16,
                )?;
                inventory.finish(0, 2, 0)
            };
            assert!(check(2).is_ok());
            assert!(
                matches!(check(1), Err(ShardError::InvalidConfig(msg)) if msg.contains("router rows (1)"))
            );
        }
    }

    #[test]
    fn router_rows_limit_distinct_weighted_ids_even_with_fused_weights() {
        let check = |rows| {
            let mut inventory = LayerInventory::new(1, ShardError::InvalidConfig)?;
            for (suffix, size) in [
                ("experts.0.up_proj.weight", 4),
                ("experts.0.down_proj.weight", 4),
                ("experts.1.up_proj.scales", 4),
                ("experts.2.down_proj.weight", 4),
                ("experts.gate_up_proj.weight", 8),
                ("shared_expert_gate.weight", 1),
                ("router.weight", rows),
            ] {
                let name = format!("model.layers.0.mlp.{suffix}");
                let TensorPlacement::Layer { role, .. } = classify_tensor(&name, 1)? else {
                    panic!("expected layer tensor");
                };
                inventory.record(0, role, &name, TensorDtype::BF16, &[size, 4], size * 8)?;
            }
            inventory.finish(0, 2, 0)
        };
        assert!(matches!(check(2), Err(ShardError::InvalidConfig(msg))
            if msg.contains("selectable routed expert count (1)")));
        assert_eq!(check(3).unwrap()[0].num_routed_experts_present, 2);
    }

    #[test]
    fn only_nonempty_routed_projections_supply_local_fanout() {
        let check = |tensors: &[(&str, u64)]| {
            let mut inventory = LayerInventory::new(2, ShardError::InvalidConfig)?;
            // A fused projection on a different layer must never satisfy layer 0.
            inventory.record(
                1,
                LayerTensorRole::FusedRoutedExperts,
                "mlp.experts.down_proj",
                TensorDtype::F16,
                &[2, 4, 2],
                32,
            )?;
            for &(suffix, bytes) in tensors {
                let name = format!("model.layers.0.mlp.{suffix}");
                let TensorPlacement::Layer { layer_idx, role } = classify_tensor(&name, 2)? else {
                    panic!("expected layer tensor");
                };
                inventory.record(
                    layer_idx,
                    role,
                    &name,
                    TensorDtype::F16,
                    &[bytes / 8, 4],
                    bytes,
                )?;
            }
            inventory.finish(2, 2, 0)
        };
        let shared = [
            ("shared_expert_gate.weight", 8),
            ("shared_expert.up_proj.weight", 16),
        ];
        assert_eq!(check(&shared).unwrap()[0].moe_routed_bytes, 0);
        assert_eq!(
            check(&[("shared_expert_gate", 8)]).unwrap()[0].moe_router_bytes,
            8
        );
        let router = ("gate.weight", 16);
        for auxiliary in [
            ("experts.gate_up_proj.weight", 0),
            ("experts.gate_up_proj.scales", 32),
            ("experts.down_proj.bias", 8),
            ("shared_expert.experts.down_proj.weight", 32),
            ("shared_expert_gate.experts.gate_up_proj.weight", 32),
        ] {
            assert!(
                matches!(check(&[router, auxiliary]), Err(ShardError::InvalidConfig(msg))
                if msg.contains("count (0) at layer 0"))
            );
        }
        let first = ("experts.0.down_proj.weight", 16);
        let scale = ("experts.1.down_proj.weight_scale_inv", 8);
        assert!(
            matches!(check(&[router, first, scale]), Err(ShardError::InvalidConfig(msg))
            if msg.contains("count (1) at layer 0"))
        );
        for projection in ["experts.gate_up_proj", "experts.down_proj.weight"] {
            assert!(check(&[(projection, 32), router]).is_ok());
        }
        let second = ("experts.1.down_proj.weight", 16);
        assert_eq!(
            check(&[router, first, scale, second]).unwrap()[0].num_routed_experts_present,
            2
        );
    }

    #[test]
    fn preflight_and_decoder_charge_old_slots_only_at_growth() {
        let tensors: Vec<_> = ('a'..='j')
            .map(|c| ExpectedTensor {
                name: c.to_string(),
                dtype: TensorDtype::F32,
                shape: vec![1, 1],
                byte_len: 4,
            })
            .collect();
        let json = serde_json::to_vec(&tensors).unwrap();
        // The ninth element triggers growth from 8 to 16. Its name and
        // shape are live at that point, but the tenth element's are not.
        let owned = 2 * HEAP_ALLOC_OVERHEAD_BYTES + 1 + 2 * std::mem::size_of::<u64>();
        let slot = std::mem::size_of::<ExpectedTensor>();
        let peak = 24 * slot + 9 * owned;
        for limit in [peak - 1, peak] {
            let mut budget = ManifestDecodeBudget::new();
            budget.max_expanded_bytes = limit;
            let mut replay = ManifestPreflight {
                budget,
                shards: 0,
                shard_capacity: 0,
            };
            let result = replay.descriptors(tensors.iter().map(|t| (t.name.len(), t.shape.len())));
            assert_eq!(result.is_ok(), limit == peak);

            let mut budget = ManifestDecodeBudget::new();
            budget.max_expanded_bytes = limit;
            let decoded = BoundedExpectedTensorsSeed {
                budget: &mut budget,
                deferred_error: None,
                label: "expected_tensors",
            }
            .deserialize(&mut serde_json::Deserializer::from_reader(&json[..]));
            assert_eq!(decoded.is_ok(), limit == peak);
            assert_eq!(budget.expanded_bytes, replay.budget.expanded_bytes);
            if limit == peak {
                assert_eq!(decoded.unwrap(), tensors);
                assert_eq!(budget.expanded_bytes, 16 * slot + 10 * owned);
            }
        }
    }
}

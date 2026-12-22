use std::collections::{BTreeMap, BTreeSet, HashSet};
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
use crate::config::{validate_layer_types, BoundedLayerTypesVec, LayerState};
use crate::error::{Result, ShardError};
use crate::merkle::{compute_merkle_root, validate_chunk_size};
use crate::path_safety::validate_safe_rel_path;
use crate::safetensors_io::{
    deserialize_bounded_metadata_map_mode, deserialize_bounded_shape, deserialize_bounded_string,
    validate_metadata_map_budget, TensorDtype, MAX_METADATA_EXPANDED_BYTES, MAX_TENSOR_NAME_BYTES,
    MAX_TENSOR_RANK, MAX_TOTAL_TENSORS,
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

// Cover the 16-element initial allocation, both sides of a 1.5x vector
// reallocation, and all owned strings. Charge the same amount on split and load.
fn layer_types_cost(types: &[String]) -> usize {
    let slots = types.len().saturating_mul(3).max(16);
    types.iter().fold(
        slots.saturating_mul(std::mem::size_of::<String>()),
        |cost, name| {
            cost.saturating_add(HEAP_ALLOC_OVERHEAD_BYTES)
                .saturating_add(name.len())
        },
    )
}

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

    fn charge_bytes<E: de::Error>(
        &mut self,
        bytes: usize,
        deferred_error: &mut Option<&mut Option<ShardError>>,
    ) -> std::result::Result<(), E> {
        let next = self.expanded_bytes.saturating_add(bytes);
        if next > self.max_expanded_bytes {
            let msg = format!(
                "manifest expanded memory budget ({next} bytes) exceeds maximum allowed {} bytes",
                self.max_expanded_bytes
            );
            Self::record_deferred(deferred_error, ShardError::ManifestValidation(msg.clone()));
            return Err(de::Error::custom(msg));
        }
        self.expanded_bytes = next;
        Ok(())
    }

    fn charge_bytes_check_peak<E: de::Error>(
        &mut self,
        add_bytes: usize,
        transient_peak_extra: usize,
        deferred_error: &mut Option<&mut Option<ShardError>>,
    ) -> std::result::Result<(), E> {
        let next = self.expanded_bytes.saturating_add(add_bytes);
        let peak = next.saturating_add(transient_peak_extra);
        if next > self.max_expanded_bytes || peak > self.max_expanded_bytes {
            let msg = format!(
                "manifest expanded memory budget ({peak} bytes) exceeds maximum allowed {} bytes",
                self.max_expanded_bytes
            );
            Self::record_deferred(deferred_error, ShardError::ManifestValidation(msg.clone()));
            return Err(de::Error::custom(msg));
        }
        self.expanded_bytes = next;
        Ok(())
    }

    fn charge_string<E: de::Error>(
        &mut self,
        s: &str,
        deferred_error: &mut Option<&mut Option<ShardError>>,
    ) -> std::result::Result<(), E> {
        if !s.is_empty() {
            let cost = HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(s.len());
            self.charge_bytes(cost, deferred_error)?;
        }
        Ok(())
    }

    fn charge_descriptor<E: de::Error>(
        &mut self,
        tensor: &ExpectedTensor,
        deferred_error: &mut Option<&mut Option<ShardError>>,
    ) -> std::result::Result<(), E> {
        let next_count = self.descriptor_count.saturating_add(1);
        if next_count > self.max_descriptors {
            let msg = format!(
                "cumulative manifest tensor descriptor count ({next_count}) exceeds maximum allowed {}",
                self.max_descriptors
            );
            Self::record_deferred(deferred_error, ShardError::ManifestValidation(msg.clone()));
            return Err(de::Error::custom(msg));
        }
        self.descriptor_count = next_count;

        let name_bytes = if tensor.name.is_empty() {
            0
        } else {
            HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(tensor.name.capacity().max(tensor.name.len()))
        };
        let shape_bytes = if tensor.shape.is_empty() {
            0
        } else {
            HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(
                tensor
                    .shape
                    .capacity()
                    .max(tensor.shape.len())
                    .saturating_mul(std::mem::size_of::<u64>()),
            )
        };
        self.charge_bytes(name_bytes.saturating_add(shape_bytes), deferred_error)
    }

    /// Grow `vec` deterministically (1.5x steps) with capacity and transient realloc peak
    /// accounted against `self.max_expanded_bytes` BEFORE calling fallible `try_reserve_exact`.
    fn grow_vec_for_push<T, E: de::Error>(
        &mut self,
        vec: &mut Vec<T>,
        max_len: usize,
        label: &str,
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
        let grow_by = if old_cap == 0 {
            8
        } else {
            (old_cap / 2).max(8)
        };
        let new_cap = old_cap.saturating_add(grow_by).min(max_len);
        let add_elems = new_cap - old_cap;
        let elem_size = std::mem::size_of::<T>();
        let add_bytes = add_elems.saturating_mul(elem_size);
        let transient_old_bytes = old_cap.saturating_mul(elem_size);
        self.charge_bytes_check_peak(add_bytes, transient_old_bytes, deferred_error)?;
        vec.try_reserve_exact(add_elems).map_err(|_| {
            let requested = new_cap.saturating_mul(elem_size) as u64;
            let msg =
                format!("memory allocation of {requested} bytes failed while growing {label}");
            Self::record_deferred(
                deferred_error,
                ShardError::MemoryLimitExceeded {
                    requested_bytes: requested,
                    context: format!("manifest {label}"),
                },
            );
            de::Error::custom(msg)
        })?;
        Ok(())
    }
}

/// Simulate the exact 1.5x growth sequence used by `ManifestDecodeBudget::grow_vec_for_push`,
/// returning `(final_cap_bytes, last_transient_old_cap_bytes)` so `ModelManifest::validate`
/// enforces the exact same memory budget as deserialization (`INV-2`, `INV-7`).
fn simulated_vec_growth_bytes<T>(len: usize, max_len: usize) -> (usize, usize) {
    let mut cap = 0usize;
    let mut last_old_cap = 0usize;
    while cap < len {
        last_old_cap = cap;
        let grow_by = if cap == 0 { 8 } else { (cap / 2).max(8) };
        cap = cap.saturating_add(grow_by).min(max_len);
        if cap == last_old_cap {
            break;
        }
    }
    let elem_size = std::mem::size_of::<T>();
    (
        cap.saturating_mul(elem_size),
        last_old_cap.saturating_mul(elem_size),
    )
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
        self.budget.charge_string(&s, &mut self.deferred_error)?;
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
        self.budget.charge_string(v, &mut self.deferred_error)?;
        let mut s = String::new();
        s.try_reserve_exact(v.len()).map_err(|_| {
            let requested = v.len() as u64;
            ManifestDecodeBudget::record_deferred(
                &mut self.deferred_error,
                ShardError::MemoryLimitExceeded {
                    requested_bytes: requested,
                    context: "manifest relative path".to_string(),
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
        self.budget.charge_string(&v, &mut self.deferred_error)?;
        Ok(v)
    }
}

struct BoundedBudgetVecSeed<'a, 'b, T, const MAX: usize> {
    budget: &'a mut ManifestDecodeBudget,
    deferred_error: Option<&'b mut Option<ShardError>>,
    label: &'static str,
    _marker: std::marker::PhantomData<T>,
}

impl<'a, 'b, T, const MAX: usize> BoundedBudgetVecSeed<'a, 'b, T, MAX> {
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

impl<'de, T, const MAX: usize> DeserializeSeed<'de> for BoundedBudgetVecSeed<'_, '_, T, MAX>
where
    T: Deserialize<'de>,
{
    type Value = Vec<T>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_seq(self)
    }
}

impl<'de, T, const MAX: usize> Visitor<'de> for BoundedBudgetVecSeed<'_, '_, T, MAX>
where
    T: Deserialize<'de>,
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
        while let Some(item) = seq.next_element::<T>()? {
            self.budget
                .grow_vec_for_push(&mut out, MAX, self.label, &mut self.deferred_error)?;
            out.push(item);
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
        while let Some(item) = seq.next_element::<ExpectedTensor>()? {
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
                    let msg = format!(
                        "{} must be strictly sorted by unique name (found '{}' after '{}')",
                        self.label, item.name, prev.name
                    );
                    ManifestDecodeBudget::record_deferred(
                        &mut self.deferred_error,
                        ShardError::ManifestValidation(msg.clone()),
                    );
                    return Err(de::Error::custom(msg));
                }
            }
            self.budget
                .charge_descriptor(&item, &mut self.deferred_error)?;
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
                    layer_range = Some(map.next_value()?);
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
                    self.budget
                        .charge_bytes(layer_types_cost(&types), &mut self.deferred_error)?;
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
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    pub num_routed_experts_present: u32,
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

        let mut prev_name: Option<&str> = None;
        for t in &self.expected_tensors {
            t.validate()?;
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
    /// Use `weight_residency` to apply an explicit local plan after verification.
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

/// Local placement accounting, not part of the V1 wire format. Shared tensors
/// count towards the model totals but not individual transformer layers.
#[derive(Debug, PartialEq, Eq)]
pub struct WeightResidency {
    pub storage_total_bytes: u64,
    pub active_vram_weight_bytes: u64,
    pub per_layer_active_vram_bytes: Vec<u64>,
}

impl ModelManifest {
    /// Per-sequence cache reservation for a stage at `tokens` positions. The
    /// V1 KV scalar applies to KV-bearing layers, not pure recurrent layers.
    /// Without a schedule, reserve both global components on every layer.
    pub fn stage_state_bytes(&self, range: LayerRange, tokens: u64) -> Result<u64> {
        self.validate()?;
        if range.is_empty() || range.end > self.num_layers {
            return Err(ShardError::StageRangeNotFound {
                start: range.start,
                end: range.end,
            });
        }
        let mut total = 0u64;
        for i in range.start..range.end {
            let kind = match &self.layer_types {
                Some(types) => LayerState::parse(&types[i as usize]).ok_or_else(|| {
                    ShardError::ManifestValidation(format!("unknown state layout at layer {i}"))
                })?,
                None if self.recurrent_state_bytes_per_layer > 0 => LayerState::Hybrid,
                None => LayerState::Kv,
            };
            let positions = match kind {
                LayerState::Recurrent => 0,
                LayerState::WindowedKv => self
                    .csa_window_size
                    .map_or(tokens, |w| tokens.min(u64::from(w))),
                LayerState::Kv | LayerState::Hybrid => tokens,
            };
            let fixed = match kind {
                LayerState::Hybrid | LayerState::Recurrent
                    if self.recurrent_state_bytes_per_layer == 0 =>
                {
                    return Err(ShardError::ManifestValidation(format!(
                        "missing recurrent state size at layer {i}"
                    )));
                }
                LayerState::Hybrid | LayerState::Recurrent => self.recurrent_state_bytes_per_layer,
                _ => 0,
            };
            total = self
                .kv_bytes_per_token_per_layer
                .checked_mul(positions)
                .and_then(|kv| kv.checked_add(fixed))
                .and_then(|layer| total.checked_add(layer))
                .ok_or(ShardError::ArithmeticOverflow("stage state bytes"))?;
        }
        Ok(total)
    }

    /// Apply an explicit local list of host-resident Engram tensors. Neither a
    /// filename nor an untrusted manifest can authorize a VRAM discount.
    pub fn weight_residency(&self, offloaded: &BTreeSet<&str>) -> Result<WeightResidency> {
        self.validate()?;
        let mut plan = WeightResidency {
            storage_total_bytes: 0,
            active_vram_weight_bytes: 0,
            per_layer_active_vram_bytes: crate::try_default_vec(
                self.num_layers as usize,
                "weight residency",
            )?,
        };
        let mut matched = 0;
        // validate() proves uniqueness, layer bounds and that total bytes fit u64.
        for tensor in self.shards.iter().flat_map(|s| &s.expected_tensors) {
            let placement = classify_tensor(&tensor.name, self.num_layers)?;
            plan.storage_total_bytes += tensor.byte_len;
            if offloaded.contains(tensor.name.as_str()) {
                if !matches!(
                    placement,
                    TensorPlacement::Shared(SharedBoundaryKind::Engram)
                        | TensorPlacement::Layer {
                            role: LayerTensorRole::EngramTable,
                            ..
                        }
                ) {
                    return Err(ShardError::ManifestValidation(
                        "offload plan includes a non-Engram tensor".into(),
                    ));
                }
                matched += 1;
                continue;
            }
            plan.active_vram_weight_bytes += tensor.byte_len;
            if let TensorPlacement::Layer { layer_idx, .. } = placement {
                plan.per_layer_active_vram_bytes[layer_idx as usize] += tensor.byte_len;
            }
        }
        if matched != offloaded.len() {
            return Err(ShardError::ManifestValidation(
                "offload plan includes an unknown tensor".into(),
            ));
        }
        Ok(plan)
    }

    /// Enforce the exact same cumulative descriptor count and expanded-memory budgets as
    /// streaming deserialization so `split` can never publish a manifest rejected on load (`INV-2`, `INV-7`, `S2`).
    fn validate_memory_budgets(&self) -> Result<()> {
        let mut descriptor_count: usize = 0;
        let mut expanded_bytes: usize = 0;

        let check_add = |expanded: &mut usize, add: usize, peak_extra: usize| -> Result<()> {
            let next = expanded.saturating_add(add);
            let peak = next.saturating_add(peak_extra);
            if next > MAX_MANIFEST_EXPANDED_BYTES || peak > MAX_MANIFEST_EXPANDED_BYTES {
                return Err(ShardError::ManifestValidation(format!(
                    "manifest expanded memory budget ({peak} bytes) exceeds maximum allowed {MAX_MANIFEST_EXPANDED_BYTES} bytes"
                )));
            }
            *expanded = next;
            Ok(())
        };

        let check_string =
            |expanded: &mut usize, s: &str, max_len: usize, field: &str| -> Result<()> {
                if s.len() > max_len {
                    return Err(ShardError::ManifestValidation(format!(
                        "{field} length ({} bytes) exceeds maximum allowed {max_len} bytes",
                        s.len()
                    )));
                }
                if !s.is_empty() {
                    check_add(
                        expanded,
                        HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(s.len()),
                        0,
                    )?;
                }
                Ok(())
            };

        check_string(
            &mut expanded_bytes,
            &self.model_id,
            MAX_MANIFEST_STRING_BYTES,
            "model_id",
        )?;
        check_string(
            &mut expanded_bytes,
            &self.architecture,
            MAX_MANIFEST_STRING_BYTES,
            "architecture",
        )?;
        check_string(
            &mut expanded_bytes,
            &self.dtype,
            MAX_MANIFEST_STRING_BYTES,
            "dtype",
        )?;
        check_string(
            &mut expanded_bytes,
            &self.config_digest,
            MAX_MANIFEST_STRING_BYTES,
            "config_digest",
        )?;

        if let Some(types) = &self.layer_types {
            check_add(&mut expanded_bytes, layer_types_cost(types), 0)?;
        }
        let (cap_b, peak_b) =
            simulated_vec_growth_bytes::<u64>(self.per_layer_bytes.len(), MAX_MODEL_LAYERS_USIZE);
        check_add(&mut expanded_bytes, cap_b, peak_b)?;
        let (cap_s, peak_s) = simulated_vec_growth_bytes::<LayerByteBreakdown>(
            self.per_layer_stats.len(),
            MAX_MODEL_LAYERS_USIZE,
        );
        check_add(&mut expanded_bytes, cap_s, peak_s)?;
        let (cap_c, peak_c) =
            simulated_vec_growth_bytes::<u32>(self.legal_cut_indices.len(), MAX_LEGAL_CUT_INDICES);
        check_add(&mut expanded_bytes, cap_c, peak_c)?;

        let account_descriptor_slice = |descriptor_count: &mut usize,
                                        expanded_bytes: &mut usize,
                                        tensors: &[ExpectedTensor]|
         -> Result<()> {
            let (vec_cap, vec_peak) =
                simulated_vec_growth_bytes::<ExpectedTensor>(tensors.len(), MAX_TOTAL_TENSORS);
            for t in tensors {
                *descriptor_count = descriptor_count.saturating_add(1);
                if *descriptor_count > MAX_TOTAL_TENSORS {
                    return Err(ShardError::ManifestValidation(format!(
                        "cumulative manifest tensor descriptor count ({}) exceeds maximum allowed {MAX_TOTAL_TENSORS}",
                        *descriptor_count
                    )));
                }
                let name_bytes = if t.name.is_empty() {
                    0
                } else {
                    HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(t.name.len())
                };
                let shape_bytes = if t.shape.is_empty() {
                    0
                } else {
                    HEAP_ALLOC_OVERHEAD_BYTES
                        .saturating_add(t.shape.len().saturating_mul(std::mem::size_of::<u64>()))
                };
                check_add(expanded_bytes, name_bytes.saturating_add(shape_bytes), 0)?;
            }
            check_add(expanded_bytes, vec_cap, vec_peak)?;
            Ok(())
        };

        account_descriptor_slice(
            &mut descriptor_count,
            &mut expanded_bytes,
            &self.shared_tensors.embed,
        )?;
        account_descriptor_slice(
            &mut descriptor_count,
            &mut expanded_bytes,
            &self.shared_tensors.norm,
        )?;
        account_descriptor_slice(
            &mut descriptor_count,
            &mut expanded_bytes,
            &self.shared_tensors.lm_head,
        )?;
        account_descriptor_slice(
            &mut descriptor_count,
            &mut expanded_bytes,
            &self.shared_tensors.engram,
        )?;

        let (shards_cap, shards_peak) =
            simulated_vec_growth_bytes::<ShardEntry>(self.shards.len(), MAX_SHARDS);
        for shard in &self.shards {
            check_string(
                &mut expanded_bytes,
                &shard.shard_id,
                MAX_MANIFEST_STRING_BYTES,
                "shard_id",
            )?;
            if !shard.relative_path.is_empty() {
                check_add(
                    &mut expanded_bytes,
                    HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(shard.relative_path.len()),
                    0,
                )?;
            }
            if !shard.chunks_index_path.is_empty() {
                check_add(
                    &mut expanded_bytes,
                    HEAP_ALLOC_OVERHEAD_BYTES.saturating_add(shard.chunks_index_path.len()),
                    0,
                )?;
            }
            check_string(
                &mut expanded_bytes,
                &shard.chunk_root,
                MAX_MANIFEST_STRING_BYTES,
                "chunk_root",
            )?;
            account_descriptor_slice(
                &mut descriptor_count,
                &mut expanded_bytes,
                &shard.expected_tensors,
            )?;
        }
        check_add(&mut expanded_bytes, shards_cap, shards_peak)?;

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
                context: "manifest validation shard_id set".to_string(),
            })?;
        let mut seen_paths: HashSet<&str> = HashSet::new();
        seen_paths
            .try_reserve(self.shards.len().saturating_mul(2))
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (self.shards.len() as u64).saturating_mul(48),
                context: "manifest validation path set".to_string(),
            })?;
        let mut seen_tensors: HashSet<&str> = HashSet::new();
        seen_tensors
            .try_reserve(total_declared_tensors)
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (total_declared_tensors as u64).saturating_mul(24),
                context: "manifest validation tensor set".to_string(),
            })?;
        let mut layer_ranges = Vec::new();
        layer_ranges
            .try_reserve_exact(self.shards.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (self.shards.len() as u64)
                    .saturating_mul(std::mem::size_of::<LayerRange>() as u64),
                context: "manifest validation layer ranges".to_string(),
            })?;

        let layer_bytes = || crate::try_default_vec::<u64>(n_layers, "manifest layer byte table");
        let mut computed_per_layer_bytes = layer_bytes()?;
        let mut computed_attn_bytes = layer_bytes()?;
        let mut computed_dense_bytes = layer_bytes()?;
        let mut computed_moe_routed_bytes = layer_bytes()?;
        let mut computed_moe_shared_bytes = layer_bytes()?;
        let mut computed_moe_router_bytes = layer_bytes()?;
        let mut computed_engram_bytes = layer_bytes()?;
        let mut computed_expert_ids: Vec<BTreeSet<u32>> =
            crate::try_default_vec(n_layers, "manifest layer experts")?;
        let mut computed_layer_tensor_counts =
            crate::try_default_vec::<usize>(n_layers, "manifest tensor counts")?;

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
                        let idx = layer_idx as usize;
                        computed_layer_tensor_counts[idx] += 1;
                        computed_per_layer_bytes[idx] = computed_per_layer_bytes[idx]
                            .checked_add(t.byte_len)
                            .ok_or(ShardError::ArithmeticOverflow("per_layer_bytes"))?;
                        match role {
                            LayerTensorRole::Attention => {
                                computed_attn_bytes[idx] = computed_attn_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("attention_bytes"))?;
                            }
                            LayerTensorRole::Dense => {
                                computed_dense_bytes[idx] = computed_dense_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("dense_bytes"))?;
                            }
                            LayerTensorRole::MoeRouter => {
                                computed_moe_router_bytes[idx] = computed_moe_router_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_router_bytes"))?;
                            }
                            LayerTensorRole::SharedExpert => {
                                computed_moe_shared_bytes[idx] = computed_moe_shared_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_shared_bytes"))?;
                            }
                            LayerTensorRole::RoutedExpert(eid) => {
                                computed_moe_routed_bytes[idx] = computed_moe_routed_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_routed_bytes"))?;
                                computed_expert_ids[idx].insert(eid);
                            }
                            LayerTensorRole::FusedRoutedExperts => {
                                computed_moe_routed_bytes[idx] = computed_moe_routed_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("moe_routed_bytes"))?;
                            }
                            LayerTensorRole::EngramTable => {
                                computed_engram_bytes[idx] = computed_engram_bytes[idx]
                                    .checked_add(t.byte_len)
                                    .ok_or(ShardError::ArithmeticOverflow("engram_bytes"))?;
                            }
                        }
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

        // Reconcile per-layer byte totals, detailed per-layer stats, and MoE routing invariants.
        let mut observed_moe = false;
        let mut max_observed_routed_experts: u32 = 0;
        for idx in 0..n_layers {
            if computed_layer_tensor_counts[idx] == 0 {
                return Err(ShardError::ManifestValidation(format!(
                    "layer {idx} has zero tensors across manifest shards"
                )));
            }
            if self.per_layer_bytes[idx] != computed_per_layer_bytes[idx] {
                return Err(ShardError::ManifestValidation(format!(
                    "per_layer_bytes[{idx}] ({}) does not match expected tensors total ({})",
                    self.per_layer_bytes[idx], computed_per_layer_bytes[idx]
                )));
            }

            if self.num_routed_experts > 0 {
                if let Some(&max_eid) = computed_expert_ids[idx].iter().next_back() {
                    if max_eid >= self.num_routed_experts {
                        return Err(ShardError::ManifestValidation(format!(
                            "layer {idx} contains routed expert id {max_eid}, which is out of range for num_routed_experts ({})",
                            self.num_routed_experts
                        )));
                    }
                }
            }

            let num_experts = u32::try_from(computed_expert_ids[idx].len())
                .map_err(|_| ShardError::ArithmeticOverflow("num_routed_experts_present"))?;
            if num_experts > max_observed_routed_experts {
                max_observed_routed_experts = num_experts;
            }
            let layer_is_moe = num_experts > 0
                || computed_moe_routed_bytes[idx] > 0
                || computed_moe_router_bytes[idx] > 0;
            if layer_is_moe {
                observed_moe = true;
                if (idx as u32) < self.first_k_dense_replace {
                    return Err(ShardError::ManifestValidation(format!(
                        "layer {idx} lies within first_k_dense_replace ({}) dense prefix but contains MoE routed/router tensors",
                        self.first_k_dense_replace
                    )));
                }
            }
            let expected_layer_active_vram = computed_per_layer_bytes[idx];
            let actual_stat = &self.per_layer_stats[idx];
            if let Some(declared_active) = actual_stat.active_vram_bytes {
                if declared_active != expected_layer_active_vram {
                    return Err(ShardError::ManifestValidation(format!(
                        "per_layer_stats[{idx}].active_vram_bytes ({declared_active}) does not match resident layer weights ({expected_layer_active_vram})"
                    )));
                }
            }
            let expected_stat = LayerByteBreakdown {
                layer_index: idx as u32,
                total_bytes: computed_per_layer_bytes[idx],
                attention_bytes: computed_attn_bytes[idx],
                dense_bytes: computed_dense_bytes[idx],
                moe_routed_bytes: computed_moe_routed_bytes[idx],
                moe_shared_bytes: computed_moe_shared_bytes[idx],
                moe_router_bytes: computed_moe_router_bytes[idx],
                engram_bytes: computed_engram_bytes[idx],
                active_vram_bytes: actual_stat.active_vram_bytes,
                is_moe: layer_is_moe,
                num_routed_experts_present: num_experts,
            };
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
        if self.num_routed_experts == 0 && self.num_experts_per_tok > 0 {
            if !observed_moe {
                return Err(ShardError::ManifestValidation(format!(
                    "num_experts_per_tok ({}) declared without any routed experts or MoE layers",
                    self.num_experts_per_tok
                )));
            }
            if max_observed_routed_experts > 0
                && self.num_experts_per_tok > max_observed_routed_experts
            {
                return Err(ShardError::ManifestValidation(format!(
                    "num_experts_per_tok ({}) exceeds observed routed expert count ({max_observed_routed_experts})",
                    self.num_experts_per_tok
                )));
            }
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

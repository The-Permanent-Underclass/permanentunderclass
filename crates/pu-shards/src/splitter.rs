use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use serde::de::{self, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};

use crate::binary_manifest::{ShardKind, NONE_U16};
use crate::classify::{
    classify_tensor, validate_layer_ranges, LayerRange, LayerTensorRole, SharedBoundaryKind,
    TensorPlacement,
};
use crate::config::{HfModelConfig, KvLayout};
use crate::error::{Result, ShardError};
use crate::json_bounds::{BoundedJsonReader, JsonObject, JsonPolicy};
use crate::manifest::{
    ExpectedTensor, LayerByteBreakdown, LayerInventory, ManifestPreflight, ModelManifest,
    ShardEntry, SharedTensorsSummary, MANIFEST_JSON_VERSION, MAX_MANIFEST_EXPANDED_BYTES,
    MAX_MANIFEST_JSON_BYTES, MAX_SHARDS,
};
use crate::merkle::{validate_chunk_size, StreamingShardWriter, DEFAULT_CHUNK_SIZE};
use crate::path_safety::{
    validate_safe_rel_path, BoundedReader, CheckedDir, EntryKind, PrivateStagingDir, StagedFile,
    MAX_REL_PATH_BYTES,
};
use crate::safetensors_io::{
    build_canonical_safetensors_header_refs, check_canonical_safetensors_header_size_refs,
    copy_exact_range, deserialize_bounded_string, metadata_entry_expanded_bytes,
    parse_safetensors_header_for_source, probe_alloc_headroom, validate_metadata_map_budget,
    SourceDescriptorBudget, TensorDescriptor, TensorDtype, WriteTensorSpecRef,
    MAP_ENTRY_OVERHEAD_BYTES, MAX_METADATA_ENTRIES, MAX_METADATA_EXPANDED_BYTES,
    MAX_SAFETENSORS_HEADER_BYTES, MAX_TENSOR_NAME_BYTES, MAX_TOTAL_TENSORS,
    MAX_WEIGHT_MAP_EXPANDED_BYTES, METADATA_ENTRY_HEADROOM_BYTES,
};
use crate::verifier::verify_open_shard_files;

/// Maximum permitted `config.json` byte size (`16 MiB`).
pub const MAX_CONFIG_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum permitted `model.safetensors.index.json` byte size (`100,000,000` bytes).
pub const MAX_INDEX_JSON_BYTES: u64 = 100_000_000;

/// Maximum cumulative tensor descriptor memory budget across all input `safetensors` files (`INV-7`, `S2`).
pub const MAX_CUMULATIVE_DESCRIPTOR_BYTES: u64 = MAX_MANIFEST_EXPANDED_BYTES as u64;

/// Fixed streaming buffer for staged shard and index writes (`64 KiB`).
const STAGE_IO_BUF_BYTES: usize = 64 * 1024;

/// Options controlling `split_model`.
#[derive(Debug, Clone)]
pub struct SplitOptions {
    pub input_dir: PathBuf,
    pub output_dir: PathBuf,
    pub ranges: Vec<LayerRange>,
    pub chunk_size: u32,
    pub model_id: Option<String>,
}

impl SplitOptions {
    pub fn new(
        input_dir: impl Into<PathBuf>,
        output_dir: impl Into<PathBuf>,
        ranges: Vec<LayerRange>,
    ) -> Self {
        Self {
            input_dir: input_dir.into(),
            output_dir: output_dir.into(),
            ranges,
            chunk_size: DEFAULT_CHUNK_SIZE,
            model_id: None,
        }
    }
}

/// Bounded, filename-interned `weight_map` parsed directly from `model.safetensors.index.json`
/// while enforcing `MAX_TOTAL_TENSORS`, per-string bounds, and `MAX_WEIGHT_MAP_EXPANDED_BYTES`
/// using fallible vector growth BEFORE allocating (`INV-7`, `S2`).
#[derive(Debug)]
struct InternedWeightMap {
    /// Interned filenames. Encounter order must not affect the output.
    files: Vec<String>,
    /// Sorted mapping `(tensor_name, file_idx)` for O(log N) lookup with zero `BTreeMap` overhead.
    tensor_to_file: Vec<(String, usize)>,
}

impl InternedWeightMap {
    fn file_for(&self, tensor_name: &str) -> Option<&str> {
        self.tensor_to_file
            .binary_search_by(|(name, _)| name.as_str().cmp(tensor_name))
            .ok()
            .map(|pos| self.files[self.tensor_to_file[pos].1].as_str())
    }
}

struct BoundedWeightMapKey(String);

impl<'de> Deserialize<'de> for BoundedWeightMapKey {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_string::<D, MAX_TENSOR_NAME_BYTES>(deserializer).map(Self)
    }
}

struct BoundedWeightMapVal(String);

impl<'de> Deserialize<'de> for BoundedWeightMapVal {
    fn deserialize<D>(deserializer: D) -> std::result::Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserialize_bounded_string::<D, MAX_REL_PATH_BYTES>(deserializer).map(Self)
    }
}

fn deserialize_bounded_weight_map<'de, D>(
    deserializer: D,
) -> std::result::Result<InternedWeightMap, D::Error>
where
    D: Deserializer<'de>,
{
    struct BoundedWeightMapVisitor;

    impl<'de> Visitor<'de> for BoundedWeightMapVisitor {
        type Value = InternedWeightMap;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(
                f,
                "a JSON weight_map object with at most {MAX_TOTAL_TENSORS} unique entries"
            )
        }

        fn visit_map<A>(self, mut map: A) -> std::result::Result<Self::Value, A::Error>
        where
            A: MapAccess<'de>,
        {
            let mut files: Vec<String> = Vec::new();
            let mut file_ids: HashMap<String, usize> = HashMap::new();
            let mut tensor_to_file: Vec<(String, usize)> = Vec::new();
            let mut expanded_bytes: usize = 0;

            while let Some((k_wrap, v_wrap)) =
                map.next_entry::<BoundedWeightMapKey, BoundedWeightMapVal>()?
            {
                let k = k_wrap.0;
                let v = v_wrap.0;

                if tensor_to_file.len() >= MAX_TOTAL_TENSORS {
                    return Err(de::Error::custom(format!(
                        "weight_map tensor count exceeds maximum allowed {MAX_TOTAL_TENSORS}"
                    )));
                }

                let file_idx = if let Some(&idx) = file_ids.get(&v) {
                    idx
                } else {
                    let file_cost =
                        MAP_ENTRY_OVERHEAD_BYTES.saturating_add(v.len().saturating_mul(2));
                    expanded_bytes = expanded_bytes.saturating_add(file_cost);
                    if expanded_bytes > MAX_WEIGHT_MAP_EXPANDED_BYTES {
                        return Err(de::Error::custom(format!(
                            "weight_map expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {MAX_WEIGHT_MAP_EXPANDED_BYTES} bytes"
                        )));
                    }
                    let idx = files.len();
                    if files.len() == files.capacity() {
                        let add = (files.capacity() / 2).max(8);
                        files.try_reserve_exact(add).map_err(|_| {
                            de::Error::custom("memory allocation failed for weight_map files")
                        })?;
                    }
                    let mut v_copy = String::new();
                    v_copy.try_reserve_exact(v.len()).map_err(|_| {
                        de::Error::custom("memory allocation failed for weight_map filename")
                    })?;
                    v_copy.push_str(&v);
                    files.push(v_copy);
                    file_ids.try_reserve(1).map_err(|_| {
                        de::Error::custom("memory allocation failed for weight_map file index")
                    })?;
                    file_ids.insert(v, idx);
                    idx
                };

                let entry_cost = MAP_ENTRY_OVERHEAD_BYTES.saturating_add(k.len());
                expanded_bytes = expanded_bytes.saturating_add(entry_cost);
                if expanded_bytes > MAX_WEIGHT_MAP_EXPANDED_BYTES {
                    return Err(de::Error::custom(format!(
                        "weight_map expanded memory budget ({expanded_bytes} bytes) exceeds maximum allowed {MAX_WEIGHT_MAP_EXPANDED_BYTES} bytes"
                    )));
                }

                if tensor_to_file.len() == tensor_to_file.capacity() {
                    let old_cap = tensor_to_file.capacity();
                    let grow_by = if old_cap == 0 {
                        16
                    } else {
                        (old_cap / 2).max(16)
                    };
                    let new_cap = old_cap.saturating_add(grow_by).min(MAX_TOTAL_TENSORS);
                    tensor_to_file
                        .try_reserve_exact(new_cap - old_cap)
                        .map_err(|_| {
                            de::Error::custom("memory allocation failed for weight_map entries")
                        })?;
                }
                tensor_to_file.push((k, file_idx));
            }

            tensor_to_file.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            for win in tensor_to_file.windows(2) {
                if win[0].0 == win[1].0 {
                    return Err(de::Error::custom("duplicate JSON key in weight_map"));
                }
            }

            Ok(InternedWeightMap {
                files,
                tensor_to_file,
            })
        }
    }

    deserializer.deserialize_map(BoundedWeightMapVisitor)
}

#[derive(Debug, Deserialize)]
struct HfSafetensorsIndex {
    #[serde(deserialize_with = "deserialize_bounded_weight_map")]
    weight_map: InternedWeightMap,
}

struct SourceFileEntry {
    rel_name: String,
    path: PathBuf,
    file: File,
    data_start: u64,
}

struct SourceTensorRef {
    file_idx: usize,
    descriptor: TensorDescriptor,
}

struct LoadedHfModel {
    config: HfModelConfig,
    config_digest: [u8; 32],
    files: Vec<SourceFileEntry>,
    /// Sorted by `descriptor.name`, deduplicated, stored in a fallible Vec (zero `BTreeMap`).
    tensors: Vec<SourceTensorRef>,
    descriptor_bytes: usize,
    metadata: BTreeMap<String, String>,
}

struct HashingReader<R> {
    inner: R,
    hasher: blake3::Hasher,
}

impl<R: Read> Read for HashingReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.hasher.update(&buf[..n]);
        }
        Ok(n)
    }
}

fn merge_metadata_budgeted(
    dst: &mut BTreeMap<String, String>,
    src: BTreeMap<String, String>,
    budget_bytes: &mut u64,
    max_manifest_bytes: u64,
    manifest_path: &Path,
) -> Result<()> {
    // Share the exact same expanded-memory accounting rule (`MAP_ENTRY_OVERHEAD_BYTES + k.len() + v.len()`)
    // used by `deserialize_bounded_metadata_map_mode` and `ModelManifest::validate` (`INV-2`, `INV-7`, `S2`).
    let max_expanded = max_manifest_bytes.min(MAX_METADATA_EXPANDED_BYTES as u64);
    for (k, v) in src {
        // One canonical map is emitted. Equal entries count once; conflicting
        // values have no lossless representation, regardless of index order.
        if let Some(previous) = dst.get(&k) {
            if previous != &v {
                return Err(ShardError::InvalidSafetensorsHeader(
                    "conflicting source metadata values".into(),
                ));
            }
            continue;
        }
        if dst.len() >= MAX_METADATA_ENTRIES {
            return Err(ShardError::InvalidSafetensorsHeader(format!(
                "merged source_metadata entry count exceeds maximum allowed {MAX_METADATA_ENTRIES}"
            )));
        }
        let entry_cost = metadata_entry_expanded_bytes(&k, &v)?;
        *budget_bytes = budget_bytes
            .checked_add(entry_cost)
            .ok_or(ShardError::ArithmeticOverflow("source_metadata size"))?;
        if *budget_bytes > max_expanded {
            return Err(ShardError::FileTooLarge {
                path: manifest_path.to_path_buf(),
                size: *budget_bytes,
                max: max_expanded,
            });
        }
        probe_alloc_headroom(METADATA_ENTRY_HEADROOM_BYTES, "merged source_metadata map")?;
        dst.insert(k, v);
    }
    Ok(())
}

fn load_hf_model_sources(
    input_dir_path: &Path,
    max_manifest_bytes: u64,
    max_descriptor_bytes: u64,
    manifest_path: &Path,
) -> Result<LoadedHfModel> {
    // Walk ALL ancestors of input_dir without following any symlink (`INV-7`, `S2`).
    let input_dir = CheckedDir::open_existing(input_dir_path)?;

    // 1. Stream-read, bound tokens BEFORE serde allocation, and BLAKE3-hash config.json.
    let (config_path, config_file, config_len) = input_dir.open_regular_name("config.json")?;
    if config_len > MAX_CONFIG_JSON_BYTES {
        return Err(ShardError::FileTooLarge {
            path: config_path,
            size: config_len,
            max: MAX_CONFIG_JSON_BYTES,
        });
    }
    let mut config_reader = BufReader::with_capacity(
        STAGE_IO_BUF_BYTES,
        BoundedJsonReader::new(
            HashingReader {
                inner: BoundedReader::new(config_file, MAX_CONFIG_JSON_BYTES),
                hasher: blake3::Hasher::new(),
            },
            JsonPolicy::HfConfig,
        ),
    );
    let parsed_cfg = serde_json::from_reader::<_, JsonObject<HfModelConfig>>(&mut config_reader);
    let mut cfg_json_guard = config_reader.into_inner();
    let cfg_json_err = cfg_json_guard.take_error();
    let hashing_cfg = cfg_json_guard.into_inner();
    if hashing_cfg.inner.exceeded() {
        return Err(ShardError::FileTooLarge {
            path: config_path,
            size: hashing_cfg.inner.read_bytes(),
            max: MAX_CONFIG_JSON_BYTES,
        });
    }
    if let Some(err) = cfg_json_err {
        return Err(err);
    }
    // from_reader consumes through EOF, including trailing whitespace. Never
    // hash additional bytes outside the JSON guard after that snapshot.
    let JsonObject(config) = parsed_cfg.map_err(|e| ShardError::json("config.json", e))?;
    let config_digest = *hashing_cfg.hasher.finalize().as_bytes();
    config.validate()?;

    // 2. Detect sharded index vs single model.safetensors without following symlinks.
    let mut files: Vec<SourceFileEntry> = Vec::new();
    let mut tensors: Vec<SourceTensorRef> = Vec::new();
    let mut metadata = BTreeMap::new();
    let mut metadata_budget_bytes: u64 = 0;
    let mut desc_budget =
        SourceDescriptorBudget::new(max_descriptor_bytes, MAX_MANIFEST_EXPANDED_BYTES);

    match input_dir.exists_no_follow("model.safetensors.index.json")? {
        Some(EntryKind::File) => {
            let (index_path, index_file, index_len) =
                input_dir.open_regular_name("model.safetensors.index.json")?;
            if index_len > MAX_INDEX_JSON_BYTES {
                return Err(ShardError::FileTooLarge {
                    path: index_path,
                    size: index_len,
                    max: MAX_INDEX_JSON_BYTES,
                });
            }
            let mut reader = BufReader::with_capacity(
                STAGE_IO_BUF_BYTES,
                BoundedJsonReader::new(
                    BoundedReader::new(index_file, MAX_INDEX_JSON_BYTES),
                    JsonPolicy::HfIndex,
                ),
            );
            let parsed_res =
                serde_json::from_reader::<_, JsonObject<HfSafetensorsIndex>>(&mut reader);
            let mut idx_json_guard = reader.into_inner();
            let idx_json_err = idx_json_guard.take_error();
            let bounded = idx_json_guard.into_inner();
            if bounded.exceeded() {
                return Err(ShardError::FileTooLarge {
                    path: index_path,
                    size: bounded.read_bytes(),
                    max: MAX_INDEX_JSON_BYTES,
                });
            }
            if let Some(err) = idx_json_err {
                return Err(err);
            }
            let JsonObject(index) =
                parsed_res.map_err(|e| ShardError::json("model.safetensors.index.json", e))?;
            if index.weight_map.tensor_to_file.is_empty() {
                return Err(ShardError::InvalidConfig(
                    "model.safetensors.index.json weight_map is empty".to_string(),
                ));
            }

            // Reject the complete set of index paths before opening any source.
            for path in &index.weight_map.files {
                validate_safe_rel_path(path)?;
                if Path::new(path)
                    .extension()
                    .is_none_or(|ext| ext != "safetensors")
                {
                    return Err(ShardError::InvalidConfig(
                        "weight_map must reference .safetensors files".into(),
                    ));
                }
            }

            tensors
                .try_reserve_exact(index.weight_map.tensor_to_file.len())
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: (index.weight_map.tensor_to_file.len() as u64)
                        .saturating_mul(std::mem::size_of::<SourceTensorRef>() as u64),
                    context: "sharded source tensor descriptors",
                })?;

            // Validate and open each unique shard file deterministically, stream-parsing headers
            // under a single cumulative `SourceDescriptorBudget` without buffering raw headers (`INV-7`, `S2`).
            files
                .try_reserve_exact(index.weight_map.files.len())
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: index
                        .weight_map
                        .files
                        .len()
                        .saturating_mul(std::mem::size_of::<SourceFileEntry>())
                        as u64,
                    context: "input shard table",
                })?;
            for rel_file in &index.weight_map.files {
                probe_alloc_headroom(METADATA_ENTRY_HEADROOM_BYTES, "source header reader")?;
                let (full_path, mut file, _) = input_dir.open_regular_rel(rel_file)?;
                let header =
                    parse_safetensors_header_for_source(&mut file, &full_path, &mut desc_budget)?;
                merge_metadata_budgeted(
                    &mut metadata,
                    header.metadata,
                    &mut metadata_budget_bytes,
                    max_manifest_bytes,
                    manifest_path,
                )?;
                let data_start = header.data_start;
                let idx = files.len();

                for descriptor in header.tensors {
                    match index.weight_map.file_for(&descriptor.name) {
                        None => {
                            return Err(ShardError::InvalidSafetensorsHeader(format!(
                                "tensor '{}' in '{rel_file}' is missing from model.safetensors.index.json weight_map",
                                descriptor.name
                            )));
                        }
                        Some(mapped_file) if mapped_file != rel_file => {
                            return Err(ShardError::DuplicateTensor(format!(
                                "{} (in '{rel_file}' but weight_map points to '{mapped_file}')",
                                descriptor.name
                            )));
                        }
                        Some(_) => {}
                    }
                    tensors.push(SourceTensorRef {
                        file_idx: idx,
                        descriptor,
                    });
                }

                files.push(SourceFileEntry {
                    rel_name: rel_file.clone(),
                    path: full_path,
                    file,
                    data_start,
                });
            }

            tensors.sort_unstable_by(|a, b| a.descriptor.name.cmp(&b.descriptor.name));
            for win in tensors.windows(2) {
                if win[0].descriptor.name == win[1].descriptor.name {
                    return Err(ShardError::DuplicateTensor(format!(
                        "{} (present in both '{}' and '{}')",
                        win[0].descriptor.name,
                        files[win[0].file_idx].rel_name,
                        files[win[1].file_idx].rel_name
                    )));
                }
            }

            // Enforce exact 1-to-1 match: every entry in weight_map must exist in its mapped file.
            if tensors.len() != index.weight_map.tensor_to_file.len() {
                for (tensor_name, file_idx) in &index.weight_map.tensor_to_file {
                    if tensors
                        .binary_search_by(|t| t.descriptor.name.as_str().cmp(tensor_name.as_str()))
                        .is_err()
                    {
                        let rel_file = &index.weight_map.files[*file_idx];
                        return Err(ShardError::InvalidSafetensorsHeader(format!(
                            "weight_map tensor '{tensor_name}' not found in '{rel_file}'"
                        )));
                    }
                }
            }
        }
        Some(EntryKind::Dir | EntryKind::Other) => {
            return Err(ShardError::NotARegularFile(
                input_dir.path().join("model.safetensors.index.json"),
            ));
        }
        None => {
            let (full_path, mut file, _) = input_dir.open_regular_name("model.safetensors")?;
            let header =
                parse_safetensors_header_for_source(&mut file, &full_path, &mut desc_budget)?;
            merge_metadata_budgeted(
                &mut metadata,
                header.metadata,
                &mut metadata_budget_bytes,
                max_manifest_bytes,
                manifest_path,
            )?;
            let data_start = header.data_start;
            tensors
                .try_reserve_exact(header.tensors.len())
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: (header.tensors.len() as u64)
                        .saturating_mul(std::mem::size_of::<SourceTensorRef>() as u64),
                    context: "single-file source tensor descriptors",
                })?;
            // Both vectors and all metadata are still live until the move finishes.
            probe_alloc_headroom(
                METADATA_ENTRY_HEADROOM_BYTES,
                "source descriptor conversion",
            )?;
            for descriptor in header.tensors {
                tensors.push(SourceTensorRef {
                    file_idx: 0,
                    descriptor,
                });
            }
            files.push(SourceFileEntry {
                rel_name: "model.safetensors".to_string(),
                path: full_path,
                file,
                data_start,
            });
        }
    }

    if tensors.is_empty() {
        return Err(ShardError::InvalidSafetensorsHeader(
            "source model contains zero tensors".to_string(),
        ));
    }

    Ok(LoadedHfModel {
        config,
        config_digest,
        files,
        tensors,
        descriptor_bytes: desc_budget.expanded_bytes,
        metadata,
    })
}

// Probe *additional* space while metadata, descriptors and open input files are
// still live. The allocator thus accounts for actual String/Vec capacities, the
// process image and the caller's allocations under the same address-space limit.
// Reserve 4 MiB for fixed I/O buffers, allocator slack and error handling.
const SPLIT_HEADROOM: usize = 4 * 1024 * 1024;

impl LoadedHfModel {
    fn check_planning_space(&self, ranges: usize) -> Result<()> {
        // Layer statistics, bucket growth, distinct expert pairs and plans.
        let bytes = SPLIT_HEADROOM
            .saturating_add((self.config.num_hidden_layers as usize).saturating_mul(192))
            .saturating_add(self.tensors.len().saturating_mul(128))
            .saturating_add(ranges.saturating_mul(512));
        probe_alloc_headroom(bytes, "split planning memory budget")
    }

    fn check_staging_space(
        &self,
        shards: usize,
        output: &Path,
        largest_header: usize,
    ) -> Result<()> {
        // Names and shapes move into expected_tensors. Only shared summaries
        // duplicate them (bounded by one full expanded descriptor set). Include
        // simultaneous spec/interval scratch, validation sets and expert nodes.
        let tensors = self
            .tensors
            .len()
            .saturating_mul(256)
            .saturating_add(self.descriptor_bytes);
        let layers = (self.config.num_hidden_layers as usize)
            .saturating_mul(std::mem::size_of::<LayerByteBreakdown>() + 128);
        // Each shard pins two paths and descriptors plus rollback names, JSON
        // and binary entries. Allow path growth and the header writer's 1.5x capacity.
        let per_shard = output
            .as_os_str()
            .len()
            .saturating_mul(4)
            .saturating_add(4096);
        let bytes = SPLIT_HEADROOM
            .saturating_add(tensors)
            .saturating_add(layers)
            .saturating_add(shards.saturating_mul(per_shard))
            .saturating_add(largest_header.saturating_mul(2));
        probe_alloc_headroom(bytes, "split staging memory budget")
    }
}

struct PlannedShard {
    shard_id: String,
    kind: ShardKind,
    layer_range: Option<LayerRange>,
    /// Sorted indices into `loaded.tensors` (zero tensor-name cloning during planning).
    tensor_indices: Vec<usize>,
    expected_total_bytes: u64,
    expected_n_chunks: u32,
}

impl PlannedShard {
    fn relative_paths(&self) -> (String, String) {
        (
            format!("shards/{}.safetensors", self.shard_id),
            format!("shards/{}.chunks.idx", self.shard_id),
        )
    }
}

struct StagedArtifact {
    staged: StagedFile,
    final_name: String,
}

/// Private staging cleanup. Each public link has a separate inode-bound guard.
struct StageCleanup<'a> {
    output_dir: &'a CheckedDir,
    stage: &'a PrivateStagingDir,
    parts: Vec<String>,
}

impl Drop for StageCleanup<'_> {
    fn drop(&mut self) {
        for part_name in &self.parts {
            let _ = self.stage.dir.unlink_name(part_name);
        }
        let _ = self.output_dir.remove_empty_subdir(&self.stage.dir_name);
    }
}

/// Streaming JSON writer that hashes bytes with BLAKE3 and strictly aborts if output exceeds
/// `max_bytes` BEFORE writing or buffering past the limit (`INV-2`, `INV-7`).
struct BoundedManifestWriter<'a> {
    inner: BufWriter<&'a mut File>,
    hasher: blake3::Hasher,
    written: u64,
    max_bytes: u64,
    exceeded: bool,
}

impl<'a> BoundedManifestWriter<'a> {
    fn new(file: &'a mut File, max_bytes: u64) -> Self {
        Self {
            inner: BufWriter::with_capacity(STAGE_IO_BUF_BYTES, file),
            hasher: blake3::Hasher::new(),
            written: 0,
            max_bytes,
            exceeded: false,
        }
    }
}

impl Write for BoundedManifestWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let len = buf.len() as u64;
        if len > self.max_bytes.saturating_sub(self.written) {
            self.exceeded = true;
            self.written = self.written.saturating_add(len);
            return Err(std::io::Error::other(
                "serialized manifest exceeds maximum allowed size",
            ));
        }
        self.inner.write_all(buf)?;
        self.hasher.update(buf);
        self.written += len;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Split a Hugging Face `safetensors` model directory into immutable layer-range and
/// shared-boundary shards indexed by a deterministic chunked BLAKE3 Merkle manifest (`INV-2`, `S2`).
pub fn split_model(options: &SplitOptions) -> Result<ModelManifest> {
    split_model_internal(options, MAX_MANIFEST_JSON_BYTES, |_, _| Ok(()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitPhase {
    BeforeFreeze,
    VerificationRead,
    BeforePublish,
    BeforeCommit,
}

fn split_model_internal(
    options: &SplitOptions,
    max_manifest_bytes: u64,
    hook: impl FnMut(SplitPhase, &Path) -> Result<()>,
) -> Result<ModelManifest> {
    split_model_with_limits(
        options,
        max_manifest_bytes,
        MAX_CUMULATIVE_DESCRIPTOR_BYTES,
        hook,
    )
}

fn split_model_with_limits(
    options: &SplitOptions,
    max_manifest_bytes: u64,
    max_descriptor_bytes: u64,
    mut hook: impl FnMut(SplitPhase, &Path) -> Result<()>,
) -> Result<ModelManifest> {
    validate_chunk_size(options.chunk_size)?;
    // Check existing ancestors of output_dir for symlinks BEFORE doing any work or creating dirs.
    CheckedDir::check_existing_ancestors_no_symlink(&options.output_dir)?;

    let manifest_final_path = options.output_dir.join("manifest.json");
    let mut loaded = load_hf_model_sources(
        &options.input_dir,
        max_manifest_bytes,
        max_descriptor_bytes,
        &manifest_final_path,
    )?;
    let num_layers = loaded.config.num_hidden_layers;
    validate_layer_ranges(&options.ranges, num_layers)?;
    loaded.check_planning_space(options.ranges.len())?;

    let model_id = options
        .model_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            options
                .input_dir
                .file_name()
                .and_then(|n| n.to_str())
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("unnamed-model")
                .to_string()
        });

    // Classify every source tensor and accumulate exact per-layer byte accounting.
    let n_layers = num_layers as usize;
    let mut embed_tensors: Vec<usize> = Vec::new();
    let mut norm_tensors: Vec<usize> = Vec::new();
    let mut lm_head_tensors: Vec<usize> = Vec::new();
    let mut engram_tensors: Vec<usize> = Vec::new();
    let mut range_buckets: Vec<Vec<usize>> =
        crate::try_default_vec(options.ranges.len(), "range buckets")?;

    let mut inventory = LayerInventory::new(n_layers, ShardError::InvalidConfig)?;
    let mut kv = KvLayout::new(
        loaded.config.hidden_size,
        loaded.config.kv_lora_rank,
        loaded.config.qk_rope_head_dim,
    );
    let mut storage_total_bytes: u64 = 0;

    let mut first_dtype: Option<TensorDtype> = None;

    for (tidx, tref) in loaded.tensors.iter().enumerate() {
        let name = tref.descriptor.name.as_str();
        if first_dtype.is_none() {
            first_dtype = Some(tref.descriptor.dtype);
        }
        let byte_len = tref.descriptor.byte_len();
        storage_total_bytes = storage_total_bytes
            .checked_add(byte_len)
            .ok_or(ShardError::ArithmeticOverflow("storage_total_bytes"))?;
        match classify_tensor(name, num_layers)? {
            TensorPlacement::Shared(SharedBoundaryKind::Embed) => {
                embed_tensors.push(tidx);
            }
            TensorPlacement::Shared(SharedBoundaryKind::Norm) => {
                norm_tensors.push(tidx);
            }
            TensorPlacement::Shared(SharedBoundaryKind::LmHead) => {
                lm_head_tensors.push(tidx);
            }
            TensorPlacement::Shared(SharedBoundaryKind::Engram) => {
                engram_tensors.push(tidx);
            }
            TensorPlacement::Layer { layer_idx, role } => {
                if role == LayerTensorRole::Attention {
                    kv.observe(name, tref.descriptor.dtype, &tref.descriptor.shape)
                        .map_err(|msg| ShardError::InvalidConfig(msg.into()))?;
                }
                inventory.record(
                    layer_idx,
                    role,
                    name,
                    tref.descriptor.dtype,
                    &tref.descriptor.shape,
                    byte_len,
                )?;

                // Ranges are validated, contiguous and sorted, and layer_idx < num_layers.
                let range_pos = options.ranges.partition_point(|r| r.end <= layer_idx);
                range_buckets[range_pos].push(tidx);
            }
        }
    }

    // Use the same resolved axes for the cache reservation and manifest.
    kv.resolve_config(&mut loaded.config)?;

    // Reject incomplete models and MoE routing contradictions BEFORE creating `output_dir` (`INV-2`, `S2`).
    let declared_routed_experts = loaded.config.routed_experts().unwrap_or(0);
    let declared_top_k = loaded.config.num_experts_per_tok.unwrap_or(0);
    let declared_first_k_dense = loaded.config.first_k_dense_replace.unwrap_or(0);
    let per_layer_stats = inventory.finish(
        declared_routed_experts,
        declared_top_k,
        declared_first_k_dense,
    )?;
    let mut per_layer_bytes = crate::try_default_vec(n_layers, "split layer byte table")?;
    for (bytes, stat) in per_layer_bytes.iter_mut().zip(&per_layer_stats) {
        *bytes = stat.total_bytes;
    }
    let preflight_is_moe = loaded.config.is_moe() || per_layer_stats.iter().any(|s| s.is_moe);
    if declared_top_k > 0 && !preflight_is_moe {
        return Err(ShardError::InvalidConfig(format!(
            "num_experts_per_tok ({declared_top_k}) declared on a non-MoE model"
        )));
    }
    if preflight_is_moe && declared_first_k_dense == num_layers {
        return Err(ShardError::InvalidConfig(format!(
            "first_k_dense_replace ({declared_first_k_dense}) marks all {num_layers} layers dense on an MoE model"
        )));
    }

    // Preflight per-entry metadata key/value limits matching `ModelManifest::validate` BEFORE
    // creating `output_dir` so `split` can never publish a manifest rejected on load.
    validate_metadata_map_budget(
        &loaded.metadata,
        max_manifest_bytes.min(MAX_METADATA_EXPANDED_BYTES as u64),
    )?;

    // Build deterministic shard plan (shared boundaries + layer ranges).
    // Indices are already strictly ascending (since `loaded.tensors` is sorted by name).
    let mut planned = Vec::new();
    if !embed_tensors.is_empty() {
        planned.push(PlannedShard {
            shard_id: "embed".to_string(),
            kind: ShardKind::Embed,
            layer_range: None,
            tensor_indices: embed_tensors,
            expected_total_bytes: 0,
            expected_n_chunks: 0,
        });
    }
    if !norm_tensors.is_empty() {
        planned.push(PlannedShard {
            shard_id: "norm".to_string(),
            kind: ShardKind::Norm,
            layer_range: None,
            tensor_indices: norm_tensors,
            expected_total_bytes: 0,
            expected_n_chunks: 0,
        });
    }
    if !lm_head_tensors.is_empty() {
        planned.push(PlannedShard {
            shard_id: "lm_head".to_string(),
            kind: ShardKind::LmHead,
            layer_range: None,
            tensor_indices: lm_head_tensors,
            expected_total_bytes: 0,
            expected_n_chunks: 0,
        });
    }
    if !engram_tensors.is_empty() {
        planned.push(PlannedShard {
            shard_id: "engram".to_string(),
            kind: ShardKind::Embed,
            layer_range: None,
            tensor_indices: engram_tensors,
            expected_total_bytes: 0,
            expected_n_chunks: 0,
        });
    }

    for (range, indices) in options.ranges.iter().copied().zip(range_buckets) {
        if indices.is_empty() {
            return Err(ShardError::InvalidLayerRanges(format!(
                "layer range [{}, {}) contains zero source tensors",
                range.start, range.end
            )));
        }
        planned.push(PlannedShard {
            shard_id: format!("layers_{:04}_{:04}", range.start, range.end),
            kind: ShardKind::LayerRange,
            layer_range: Some(range),
            tensor_indices: indices,
            expected_total_bytes: 0,
            expected_n_chunks: 0,
        });
    }

    if planned.is_empty() || planned.len() > MAX_SHARDS {
        return Err(ShardError::ManifestValidation(format!(
            "planned shard count {} must be in 1..={MAX_SHARDS}",
            planned.len()
        )));
    }

    // Guarantee exact 1-to-1 assignment of every source tensor (no drops, no duplicates).
    let mut assigned = vec![false; loaded.tensors.len()];
    let mut assigned_count: usize = 0;
    for p in &planned {
        for &tidx in &p.tensor_indices {
            if assigned[tidx] {
                return Err(ShardError::DuplicateTensor(
                    loaded.tensors[tidx].descriptor.name.clone(),
                ));
            }
            assigned[tidx] = true;
            assigned_count += 1;
        }
    }
    if assigned_count != loaded.tensors.len() {
        return Err(ShardError::ManifestValidation(format!(
            "internal assignment mismatch: assigned {assigned_count} tensors vs {} source tensors",
            loaded.tensors.len()
        )));
    }

    // Preflight exact shard sizes, representable chunk counts (`<= u32::MAX`), chunks.idx byte
    // lengths, total model bytes, and binary V1 representability BEFORE touching output_dir (`INV-2`, `INV-7`).
    let mut planned_total_model_bytes: u64 = 0;
    let mut largest_header = 0;
    for plan in &mut planned {
        let mut write_refs: Vec<WriteTensorSpecRef<'_>> = Vec::new();
        write_refs
            .try_reserve_exact(plan.tensor_indices.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (plan.tensor_indices.len() as u64)
                    .saturating_mul(std::mem::size_of::<WriteTensorSpecRef<'_>>() as u64),
                context: "planned shard header spec refs",
            })?;
        for &tidx in &plan.tensor_indices {
            let desc = &loaded.tensors[tidx].descriptor;
            write_refs.push(WriteTensorSpecRef {
                name: desc.name.as_str(),
                dtype: desc.dtype,
                shape: desc.shape.as_slice(),
                byte_len: desc.byte_len(),
            });
        }
        let header_len = check_canonical_safetensors_header_size_refs(
            &write_refs,
            &BTreeMap::new(),
            MAX_SAFETENSORS_HEADER_BYTES,
        )?;
        largest_header = largest_header.max(header_len as usize);
        let mut data_bytes: u64 = 0;
        for r in &write_refs {
            data_bytes = data_bytes
                .checked_add(r.byte_len)
                .ok_or(ShardError::ArithmeticOverflow("planned shard data_bytes"))?;
        }
        let total_bytes = 8u64
            .checked_add(header_len)
            .and_then(|v| v.checked_add(data_bytes))
            .ok_or(ShardError::ArithmeticOverflow("planned shard total_bytes"))?;
        let n_chunks_u64 = total_bytes.div_ceil(u64::from(options.chunk_size));
        let n_chunks = u32::try_from(n_chunks_u64)
            .map_err(|_| ShardError::ArithmeticOverflow("planned shard n_chunks"))?;
        let _idx_bytes =
            u64::from(n_chunks)
                .checked_mul(32)
                .ok_or(ShardError::ArithmeticOverflow(
                    "planned chunks.idx byte length",
                ))?;
        planned_total_model_bytes = planned_total_model_bytes
            .checked_add(total_bytes)
            .ok_or(ShardError::ArithmeticOverflow("total_model_bytes"))?;
        plan.expected_total_bytes = total_bytes;
        plan.expected_n_chunks = n_chunks;
    }

    let resolved_dtype = loaded
        .config
        .resolved_dtype(first_dtype.unwrap_or(TensorDtype::BF16));
    let kv_bytes_per_token_per_layer =
        loaded.config.kv_bytes_per_token_per_layer(resolved_dtype)?;
    if kv_bytes_per_token_per_layer == 0 {
        return Err(ShardError::InvalidConfig(
            "kv_bytes_per_token_per_layer must be > 0".to_string(),
        ));
    }
    u32::try_from(kv_bytes_per_token_per_layer)
        .map_err(|_| ShardError::ArithmeticOverflow("kv_bytes_per_token_per_layer u32"))?;
    u32::try_from(planned.len()).map_err(|_| ShardError::ArithmeticOverflow("shard_count"))?;
    for p in &planned {
        if let Some(r) = p.layer_range {
            if r.end >= u32::from(NONE_U16) {
                return Err(ShardError::BinaryCodec(format!(
                    "layer_range [{}, {}) exceeds u16 binary manifest range",
                    r.start, r.end
                )));
            }
        }
    }

    // Preflight that the merged reassembled `safetensors` header (all tensors + merged
    // `source_metadata`) fits within `MAX_SAFETENSORS_HEADER_BYTES` using zero-allocation
    // counting BEFORE creating `output_dir` or staging any files (`INV-2`, `INV-7`).
    {
        let mut all_refs: Vec<WriteTensorSpecRef<'_>> = Vec::new();
        all_refs
            .try_reserve_exact(loaded.tensors.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (loaded.tensors.len() as u64)
                    .saturating_mul(std::mem::size_of::<WriteTensorSpecRef<'_>>() as u64),
                context: "merged reassembled header preflight refs",
            })?;
        for tref in &loaded.tensors {
            all_refs.push(WriteTensorSpecRef {
                name: tref.descriptor.name.as_str(),
                dtype: tref.descriptor.dtype,
                shape: tref.descriptor.shape.as_slice(),
                byte_len: tref.descriptor.byte_len(),
            });
        }
        check_canonical_safetensors_header_size_refs(
            &all_refs,
            &loaded.metadata,
            MAX_SAFETENSORS_HEADER_BYTES,
        )?;
    }

    // Match the canonical manifest field order before creating the store or
    // copying any payload. Boundary descriptors occur in both summary and shard.
    let architecture = loaded.config.architecture_name();
    let mut preflight = ManifestPreflight::new(
        &model_id,
        &architecture,
        resolved_dtype.as_str(),
        loaded.config.layer_types.as_deref(),
        n_layers,
        n_layers + 1,
    )?;
    let dimensions = |&idx: &usize| {
        let desc = &loaded.tensors[idx].descriptor;
        (desc.name.len(), desc.shape.len())
    };
    for plan in planned.iter().filter(|p| p.layer_range.is_none()) {
        preflight.descriptors(plan.tensor_indices.iter().map(dimensions))?;
    }
    for plan in &planned {
        let (path, index) = plan.relative_paths();
        preflight.shard(
            &plan.shard_id,
            &path,
            &index,
            plan.tensor_indices.iter().map(dimensions),
        )?;
    }
    loaded.check_staging_space(planned.len(), &options.output_dir, largest_header)?;

    // Open/create output directory tree safely without following ANY symlink along any component.
    let output_dir = CheckedDir::ensure_dir_tree(&options.output_dir)?;
    // Refuse to clobber an already published immutable store (`INV-2`).
    if output_dir.exists_no_follow("manifest.json")?.is_some() {
        return Err(ShardError::AlreadyExists(
            output_dir.path().join("manifest.json"),
        ));
    }

    let shards_dir = output_dir.ensure_subdir("shards")?;
    // Pre-check that no target shard or index file already exists (no-clobber).
    for plan in &planned {
        let shard_file_name = format!("{}.safetensors", plan.shard_id);
        let idx_file_name = format!("{}.chunks.idx", plan.shard_id);
        if shards_dir.exists_no_follow(&shard_file_name)?.is_some() {
            return Err(ShardError::AlreadyExists(
                shards_dir.path().join(shard_file_name),
            ));
        }
        if shards_dir.exists_no_follow(&idx_file_name)?.is_some() {
            return Err(ShardError::AlreadyExists(
                shards_dir.path().join(idx_file_name),
            ));
        }
    }

    // Isolate all staged shards, indices, and manifest inside a private `0o700` staging directory.
    let stage = output_dir.create_private_staging_dir("pu-stage")?;
    let mut cleanup = StageCleanup {
        output_dir: &output_dir,
        stage: &stage,
        parts: Vec::new(),
    };
    let mut staged_to_publish = Vec::with_capacity(planned.len() * 2);
    let mut shard_entries = Vec::with_capacity(planned.len());
    let mut shared_summary = SharedTensorsSummary::default();

    // Phase 1: Stream every shard + `chunks.idx` directly into private staged `O_RDWR` files
    // with O(log N) memory, pin the inodes and verify directly on the open descriptors.
    for plan in planned {
        let shard_file_name = format!("{}.safetensors", plan.shard_id);
        let idx_file_name = format!("{}.chunks.idx", plan.shard_id);
        let (rel_path, chunks_idx_rel) = plan.relative_paths();
        validate_safe_rel_path(&rel_path)?;
        validate_safe_rel_path(&chunks_idx_rel)?;

        let mut expected_tensors: Vec<ExpectedTensor> = Vec::new();
        expected_tensors
            .try_reserve_exact(plan.tensor_indices.len())
            .map_err(|_| ShardError::MemoryLimitExceeded {
                requested_bytes: (plan.tensor_indices.len() as u64)
                    .saturating_mul(std::mem::size_of::<ExpectedTensor>() as u64),
                context: "shard expected_tensors",
            })?;
        for &tidx in &plan.tensor_indices {
            // Assignment is one-to-one. Payload streaming only needs the offsets.
            let desc = &mut loaded.tensors[tidx].descriptor;
            let byte_len = desc.byte_len();
            expected_tensors.push(ExpectedTensor {
                name: std::mem::take(&mut desc.name),
                dtype: desc.dtype,
                shape: std::mem::take(&mut desc.shape),
                byte_len,
            });
        }

        match (plan.kind, plan.shard_id.as_str()) {
            (ShardKind::Embed, "engram") => shared_summary.engram = expected_tensors.clone(),
            (ShardKind::Embed, _) => shared_summary.embed = expected_tensors.clone(),
            (ShardKind::Norm, _) => shared_summary.norm = expected_tensors.clone(),
            (ShardKind::LmHead, _) => shared_summary.lm_head = expected_tensors.clone(),
            _ => {}
        }

        let (header_bytes, _) = {
            let mut write_refs: Vec<WriteTensorSpecRef<'_>> = Vec::new();
            write_refs
                .try_reserve_exact(expected_tensors.len())
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: (expected_tensors.len() as u64)
                        .saturating_mul(std::mem::size_of::<WriteTensorSpecRef<'_>>() as u64),
                    context: "shard write spec refs",
                })?;
            for t in &expected_tensors {
                write_refs.push(WriteTensorSpecRef {
                    name: t.name.as_str(),
                    dtype: t.dtype,
                    shape: t.shape.as_slice(),
                    byte_len: t.byte_len,
                });
            }
            build_canonical_safetensors_header_refs(
                &write_refs,
                &BTreeMap::new(),
                MAX_SAFETENSORS_HEADER_BYTES,
            )?
        };
        let chunk_size = options.chunk_size;

        let mut shard_staged = stage.dir.create_exclusive_staged(&shard_file_name, true)?;
        cleanup.parts.push(shard_staged.part_name.clone());

        let mut idx_staged = stage.dir.create_exclusive_staged(&idx_file_name, true)?;
        cleanup.parts.push(idx_staged.part_name.clone());

        let (total_bytes, n_chunks, chunk_root) = {
            let shard_buf = BufWriter::with_capacity(STAGE_IO_BUF_BYTES, &mut shard_staged.file);
            let idx_buf = BufWriter::with_capacity(STAGE_IO_BUF_BYTES, &mut idx_staged.file);
            let mut stream = StreamingShardWriter::new(shard_buf, idx_buf, chunk_size)?;

            if let Err(e) = stream.write_all(&(header_bytes.len() as u64).to_le_bytes()) {
                return Err(stream
                    .take_error()
                    .unwrap_or_else(|| ShardError::io(&shard_staged.path, e)));
            }
            if let Err(e) = stream.write_all(&header_bytes) {
                return Err(stream
                    .take_error()
                    .unwrap_or_else(|| ShardError::io(&shard_staged.path, e)));
            }

            for &tidx in &plan.tensor_indices {
                let tref = &loaded.tensors[tidx];
                let src_entry = &mut loaded.files[tref.file_idx];
                let abs_offset = src_entry
                    .data_start
                    .checked_add(tref.descriptor.data_offsets.0)
                    .ok_or(ShardError::ArithmeticOverflow("source tensor offset"))?;
                if let Err(e) = copy_exact_range(
                    &mut src_entry.file,
                    &src_entry.path,
                    abs_offset,
                    tref.descriptor.byte_len(),
                    &mut stream,
                    &shard_staged.path,
                ) {
                    return Err(stream.take_error().unwrap_or(e));
                }
            }

            let out = stream.into_inner_and_finalize()?;
            (out.total_bytes, out.n_chunks, out.root)
        };

        if total_bytes != plan.expected_total_bytes {
            return Err(ShardError::FileSizeMismatch {
                path: shard_staged.path.clone(),
                expected: plan.expected_total_bytes,
                actual: total_bytes,
            });
        }
        if n_chunks != plan.expected_n_chunks {
            return Err(ShardError::ManifestValidation(format!(
                "staged shard '{}' produced {n_chunks} chunks, preflight expected {}",
                plan.shard_id, plan.expected_n_chunks
            )));
        }

        hook(SplitPhase::BeforeFreeze, &shard_staged.path)?;
        hook(SplitPhase::BeforeFreeze, &idx_staged.path)?;
        shard_staged.freeze(&stage.dir)?;
        idx_staged.freeze(&stage.dir)?;

        let shard_entry = ShardEntry {
            shard_id: plan.shard_id,
            kind: plan.kind,
            layer_range: plan.layer_range,
            relative_path: rel_path,
            chunks_index_path: chunks_idx_rel,
            total_bytes,
            n_chunks,
            chunk_root: hex::encode(chunk_root),
            expected_tensors,
        };

        // Both snapshots must survive the entire paired verification, including
        // reads of chunks that will not be revisited by the header pass.
        verify_open_shard_files(
            &mut shard_staged.file,
            &shard_staged.path,
            &mut idx_staged.file,
            &idx_staged.path,
            &shard_entry,
            chunk_size,
            || {
                hook(SplitPhase::VerificationRead, &shard_staged.path)?;
                hook(SplitPhase::VerificationRead, &idx_staged.path)
            },
        )?;
        shard_staged.check_frozen()?;
        idx_staged.check_frozen()?;

        staged_to_publish.push(StagedArtifact {
            staged: shard_staged,
            final_name: shard_file_name,
        });
        staged_to_publish.push(StagedArtifact {
            staged: idx_staged,
            final_name: idx_file_name,
        });
        shard_entries.push(shard_entry);
    }

    // Phase 2: Assemble, validate, stream-serialize (strictly enforcing `max_manifest_bytes`),
    // pin and verify `manifest.json` before publishing any file.
    drop(loaded.tensors);
    drop(loaded.files);
    let legal_cut_indices: Vec<u32> = (0..=num_layers).collect();

    let manifest = ModelManifest {
        manifest_version: MANIFEST_JSON_VERSION,
        model_id,
        architecture,
        arch_id: loaded.config.architecture_id(),
        dtype: resolved_dtype.as_str().to_string(),
        num_layers,
        hidden_size: loaded.config.hidden_size,
        vocab_size: loaded.config.vocab_size,
        num_kv_heads: loaded.config.effective_kv_heads(),
        head_dim: loaded.config.effective_head_dim(),
        num_routed_experts: loaded.config.routed_experts().unwrap_or(0),
        num_experts_per_tok: loaded.config.num_experts_per_tok.unwrap_or(0),
        first_k_dense_replace: loaded.config.first_k_dense_replace.unwrap_or(0),
        is_moe: preflight_is_moe,
        has_mla: loaded.config.has_mla(),
        kv_lora_rank: loaded.config.kv_lora_rank.filter(|&r| r > 0),
        qk_rope_head_dim: loaded.config.qk_rope_head_dim,
        state_width_multiplier: loaded.config.state_width_multiplier(),
        attn_res_blocks: loaded.config.attn_res_blocks,
        recurrent_state_bytes_per_layer: loaded.config.recurrent_state_bytes_per_layer.unwrap_or(0),
        layer_types: loaded.config.layer_types,
        csa_window_size: loaded.config.csa_window_size,
        storage_total_bytes: Some(storage_total_bytes),
        active_vram_weight_bytes: Some(storage_total_bytes),
        tied_embeddings: loaded.config.tie_word_embeddings.unwrap_or(false),
        chunk_size: options.chunk_size,
        config_digest: hex::encode(loaded.config_digest),
        per_layer_bytes,
        per_layer_stats,
        legal_cut_indices,
        kv_bytes_per_token_per_layer,
        shared_tensors: shared_summary,
        shards: shard_entries,
        source_metadata: loaded.metadata,
    };

    // Conversion first validates the complete JSON manifest, then the V1 records.
    let _ = manifest.to_binary_v1()?;

    let mut manifest_staged = stage.dir.create_exclusive_staged("manifest.json", true)?;
    cleanup.parts.push(manifest_staged.part_name.clone());

    let (manifest_len, manifest_digest) = {
        let mut writer = BoundedManifestWriter::new(&mut manifest_staged.file, max_manifest_bytes);
        if let Err(e) = serde_json::to_writer_pretty(&mut writer, &manifest) {
            if writer.exceeded {
                return Err(ShardError::FileTooLarge {
                    path: output_dir.path().join("manifest.json"),
                    size: writer.written,
                    max: max_manifest_bytes,
                });
            }
            return Err(ShardError::json("serialize manifest.json", e));
        }
        writer
            .flush()
            .map_err(|e| ShardError::io(&manifest_staged.path, e))?;
        (writer.written, *writer.hasher.finalize().as_bytes())
    };
    hook(SplitPhase::BeforeFreeze, &manifest_staged.path)?;
    manifest_staged.freeze(&stage.dir)?;

    verify_open_exact_digest(
        &mut manifest_staged.file,
        &manifest_staged.path,
        manifest_len,
        &manifest_digest,
        "manifest.json",
    )?;
    hook(SplitPhase::VerificationRead, &manifest_staged.path)?;
    manifest_staged.check_frozen()?;

    // A pinned fd alone can refer to a detached directory. Resolve the public
    // names without following links before publishing and at manifest commit.
    let check_dirs = || {
        output_dir.require_same_dir(&CheckedDir::open_existing(&options.output_dir)?)?;
        shards_dir.require_same_dir(&output_dir.open_subdir("shards")?)
    };
    hook(SplitPhase::BeforePublish, stage.dir.path())?;
    check_dirs()?;
    let mut published = Vec::with_capacity(staged_to_publish.len());
    for item in &staged_to_publish {
        published.push(shards_dir.publish_staged_noclobber(
            &stage.dir,
            &item.staged,
            &item.final_name,
        )?);
    }

    hook(SplitPhase::BeforeCommit, stage.dir.path())?;
    let check_store = || {
        for link in &published {
            link.check()?;
        }
        check_dirs()
    };
    check_store()?;
    let manifest_link =
        output_dir.publish_staged_noclobber(&stage.dir, &manifest_staged, "manifest.json")?;
    check_store()?;
    manifest_link.check()?;
    manifest_link.commit();
    for link in published {
        link.commit();
    }
    cleanup.parts.clear();

    Ok(manifest)
}

/// Verify an open staged file's exact byte length and full BLAKE3 digest in bounded 64 KiB reads.
fn verify_open_exact_digest(
    file: &mut File,
    path: &Path,
    expected_len: u64,
    expected_digest: &[u8; 32],
    label: &str,
) -> Result<()> {
    let actual_len = file.metadata().map_err(|e| ShardError::io(path, e))?.len();
    if actual_len != expected_len {
        return Err(ShardError::FileSizeMismatch {
            path: path.to_path_buf(),
            expected: expected_len,
            actual: actual_len,
        });
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| ShardError::io(path, e))?;
    let mut buf = vec![0u8; STAGE_IO_BUF_BYTES];
    let mut hasher = blake3::Hasher::new();
    let mut remaining = expected_len;
    while remaining > 0 {
        let want = (buf.len() as u64).min(remaining) as usize;
        let n = read_up_to(file, &mut buf[..want], path)?;
        if n < want {
            return Err(ShardError::FileSizeMismatch {
                path: path.to_path_buf(),
                expected: expected_len,
                actual: expected_len - remaining + (n as u64),
            });
        }
        hasher.update(&buf[..n]);
        remaining -= n as u64;
    }
    let mut extra = [0u8; 1];
    if read_up_to(file, &mut extra, path)? != 0 {
        return Err(ShardError::FileSizeMismatch {
            path: path.to_path_buf(),
            expected: expected_len,
            actual: expected_len.saturating_add(1),
        });
    }
    let actual_digest = *hasher.finalize().as_bytes();
    if &actual_digest != expected_digest {
        return Err(ShardError::PayloadIntegrityMismatch {
            shard_id: label.to_string(),
            tensor: "<staged-file>".to_string(),
            expected: hex::encode(expected_digest),
            actual: hex::encode(actual_digest),
        });
    }
    Ok(())
}

pub(crate) fn read_up_to(file: &mut File, buf: &mut [u8], path: &Path) -> Result<usize> {
    let mut total = 0;
    while total < buf.len() {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(ShardError::io(path, e)),
        }
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use std::fs;

    use tempfile::tempdir;

    use super::*;
    use crate::safetensors_io::write_safetensors_from_slices;

    fn make_two_layer_fixture(dir: &Path) {
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut tensors = BTreeMap::new();
        tensors.insert(
            "model.embed_tokens.weight".to_string(),
            (TensorDtype::F32, vec![16, 8], vec![0x11u8; 512]),
        );
        tensors.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x22u8; 256]),
        );
        tensors.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x33u8; 256]),
        );
        write_safetensors_from_slices(&dir.join("model.safetensors"), &tensors, &BTreeMap::new())
            .unwrap();
    }

    fn assert_store_has_zero_published_or_staged_artifacts(store_dir: &Path) {
        assert!(
            !store_dir.join("manifest.json").exists(),
            "manifest.json must not be committed after rollback"
        );
        if store_dir.exists() {
            for entry in fs::read_dir(store_dir).unwrap() {
                let name = entry.unwrap().file_name().to_string_lossy().to_string();
                assert!(
                    !name.starts_with(".pu-stage") && !name.ends_with(".part"),
                    "leftover staging entry in store_dir: {name}"
                );
            }
        }
        let shards_dir = store_dir.join("shards");
        if shards_dir.exists() {
            let entries: Vec<_> = fs::read_dir(&shards_dir)
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
                .collect();
            assert!(
                entries.is_empty(),
                "shards/ must be empty after rollback, found: {entries:?}"
            );
        }
    }

    #[test]
    fn post_staging_manifest_size_overflow_rolls_back_all_staged_files_cleanly() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf");
        let store_dir = tmp.path().join("store");
        fs::create_dir_all(&hf_dir).unwrap();
        make_two_layer_fixture(&hf_dir);

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );

        // Set manifest limit small enough that loading & staging succeed, while full
        // serialized `manifest.json` exceeds the limit during Phase 2 serialization.
        let err = split_model_internal(&opts, 512, |_, _| Ok(())).unwrap_err();
        assert!(
            matches!(err, ShardError::FileTooLarge { max: 512, .. }),
            "expected FileTooLarge on manifest serialization overflow, got: {err}"
        );
        assert_store_has_zero_published_or_staged_artifacts(&store_dir);
    }

    #[cfg(unix)]
    fn publication_fixture(root: &Path) -> SplitOptions {
        let hf_dir = root.join("hf");
        fs::create_dir(&hf_dir).unwrap();
        make_two_layer_fixture(&hf_dir);
        let mut opts = SplitOptions::new(
            hf_dir,
            root.join("store"),
            vec![LayerRange::new(0, 2).unwrap()],
        );
        opts.chunk_size = 128;
        opts
    }

    #[cfg(unix)]
    #[test]
    fn same_inode_write_to_already_read_staged_bytes_aborts_split() {
        use std::os::unix::fs::{FileExt, MetadataExt};

        for suffix in [".safetensors.", ".chunks.idx.", ".manifest.json."] {
            let tmp = tempdir().unwrap();
            let opts = publication_fixture(tmp.path());
            let mut writer = None;
            let mut mutated = false;
            let err = split_model_internal(&opts, MAX_MANIFEST_JSON_BYTES, |phase, path| {
                if !path.file_name().unwrap().to_string_lossy().contains(suffix) {
                    return Ok(());
                }
                match phase {
                    SplitPhase::BeforeFreeze => {
                        writer = Some(
                            fs::OpenOptions::new()
                                .read(true)
                                .write(true)
                                .open(path)
                                .unwrap(),
                        );
                    }
                    SplitPhase::VerificationRead => {
                        let f = writer.take().unwrap();
                        let before = f.metadata().unwrap();
                        assert_eq!(before.mode() & 0o777, 0o400);
                        let offset = before.len() - 1;
                        let mut byte = [0];
                        f.read_exact_at(&mut byte, offset).unwrap();
                        f.write_all_at(&[byte[0] ^ 1], offset).unwrap();
                        // Avoid dependence on the filesystem's timestamp resolution.
                        f.set_modified(std::time::UNIX_EPOCH).unwrap();
                        let after = fs::metadata(path).unwrap();
                        assert_eq!((after.ino(), after.len()), (before.ino(), before.len()));
                        mutated = true;
                    }
                    _ => unreachable!(),
                }
                Ok(())
            })
            .unwrap_err();
            assert!(mutated, "write hook not reached for {suffix}");
            assert!(
                matches!(err, ShardError::PayloadIntegrityMismatch { .. }),
                "{err}"
            );
            assert_store_has_zero_published_or_staged_artifacts(&opts.output_dir);
        }
    }

    #[cfg(unix)]
    #[test]
    fn detached_shards_directory_aborts_before_publication_and_at_commit() {
        for when in [SplitPhase::BeforePublish, SplitPhase::BeforeCommit] {
            let tmp = tempdir().unwrap();
            let opts = publication_fixture(tmp.path());
            let shards = opts.output_dir.join("shards");
            let detached = opts.output_dir.join("old-shards");
            let err = split_model_internal(&opts, MAX_MANIFEST_JSON_BYTES, |phase, _| {
                if phase == when {
                    assert_eq!(
                        fs::read_dir(&shards).unwrap().next().is_some(),
                        when == SplitPhase::BeforeCommit
                    );
                    fs::rename(&shards, &detached).unwrap();
                    fs::create_dir(&shards).unwrap();
                }
                Ok(())
            })
            .unwrap_err();
            assert!(
                matches!(err, ShardError::PayloadIntegrityMismatch { .. }),
                "{err}"
            );
            assert_store_has_zero_published_or_staged_artifacts(&opts.output_dir);
            assert_eq!(fs::read_dir(&detached).unwrap().count(), 0);
            split_model(&opts).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn replaced_public_link_aborts_commit_without_unlinking_replacement() {
        let tmp = tempdir().unwrap();
        let opts = publication_fixture(tmp.path());
        let shards = opts.output_dir.join("shards");
        let mut replacement = None;
        let err = split_model_internal(&opts, MAX_MANIFEST_JSON_BYTES, |phase, _| {
            if phase == SplitPhase::BeforeCommit {
                let path = fs::read_dir(&shards)
                    .unwrap()
                    .next()
                    .unwrap()
                    .unwrap()
                    .path();
                fs::remove_file(&path).unwrap();
                fs::write(&path, b"other writer").unwrap();
                replacement = Some(path);
            }
            Ok(())
        })
        .unwrap_err();
        assert!(
            matches!(err, ShardError::PayloadIntegrityMismatch { .. }),
            "{err}"
        );
        let path = replacement.unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"other writer");
        fs::remove_file(path).unwrap();
        assert_store_has_zero_published_or_staged_artifacts(&opts.output_dir);
    }

    #[cfg(unix)]
    #[test]
    fn staged_shard_index_and_manifest_substitution_between_verify_and_publish_rejected() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        for target_kind in [
            "shard_replace_regular",
            "index_replace_symlink",
            "manifest_replace_regular",
            "manifest_replace_symlink",
        ] {
            let tmp = tempdir().unwrap();
            let hf_dir = tmp.path().join("hf");
            let store_dir = tmp.path().join("store");
            fs::create_dir_all(&hf_dir).unwrap();
            make_two_layer_fixture(&hf_dir);

            let opts = SplitOptions::new(
                &hf_dir,
                &store_dir,
                vec![
                    LayerRange::new(0, 1).unwrap(),
                    LayerRange::new(1, 2).unwrap(),
                ],
            );

            let decoy_path = tmp.path().join("decoy.bin");
            fs::write(&decoy_path, b"substituted-evil-payload").unwrap();

            let err = split_model_internal(&opts, MAX_MANIFEST_JSON_BYTES, |phase, stage_dir| {
                if phase != SplitPhase::BeforePublish {
                    return Ok(());
                }
                // Verify private staging directory is owner-only `0o700`.
                let mode = fs::metadata(stage_dir).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o700, "private staging dir must be 0700");

                let entries: Vec<PathBuf> = fs::read_dir(stage_dir)
                    .unwrap()
                    .map(|e| e.unwrap().path())
                    .collect();

                let match_entry = |needle: &str| -> PathBuf {
                    entries
                        .iter()
                        .find(|p| p.file_name().unwrap().to_string_lossy().contains(needle))
                        .unwrap()
                        .clone()
                };

                match target_kind {
                    "shard_replace_regular" => {
                        let p = match_entry(".safetensors.");
                        let evil = stage_dir.join("evil.tmp");
                        fs::write(&evil, b"attacker-shard-bytes").unwrap();
                        fs::rename(&evil, &p).unwrap();
                    }
                    "index_replace_symlink" => {
                        let p = match_entry(".chunks.idx.");
                        fs::remove_file(&p).unwrap();
                        symlink(&decoy_path, &p).unwrap();
                    }
                    "manifest_replace_regular" => {
                        let p = match_entry("manifest.json.");
                        let evil = stage_dir.join("evil_manifest.tmp");
                        fs::write(&evil, b"{\"evil\":true}").unwrap();
                        fs::rename(&evil, &p).unwrap();
                    }
                    "manifest_replace_symlink" => {
                        let p = match_entry("manifest.json.");
                        fs::remove_file(&p).unwrap();
                        symlink(&decoy_path, &p).unwrap();
                    }
                    _ => unreachable!(),
                }
                Ok(())
            })
            .unwrap_err();

            assert!(
                matches!(
                    err,
                    ShardError::PayloadIntegrityMismatch { .. } | ShardError::SymlinkNotAllowed(_)
                ),
                "case {target_kind}: expected integrity or symlink error, got: {err}"
            );
            assert_store_has_zero_published_or_staged_artifacts(&store_dir);
        }
    }

    #[test]
    fn cumulative_descriptor_budget_across_sharded_input_files_enforced_before_output() {
        let tmp = tempdir().unwrap();
        let hf_dir = tmp.path().join("hf_sharded");
        let store_dir = tmp.path().join("store");
        fs::create_dir_all(&hf_dir).unwrap();

        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "num_hidden_layers": 2,
            "hidden_size": 8,
            "vocab_size": 16,
            "num_attention_heads": 2,
            "torch_dtype": "float32"
        });
        fs::write(
            hf_dir.join("config.json"),
            serde_json::to_vec_pretty(&config).unwrap(),
        )
        .unwrap();

        let mut f1 = BTreeMap::new();
        f1.insert(
            "model.layers.0.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x11u8; 256]),
        );
        let mut f2 = BTreeMap::new();
        f2.insert(
            "model.layers.1.self_attn.q_proj.weight".to_string(),
            (TensorDtype::F32, vec![8, 8], vec![0x22u8; 256]),
        );
        write_safetensors_from_slices(&hf_dir.join("part1.safetensors"), &f1, &BTreeMap::new())
            .unwrap();
        write_safetensors_from_slices(&hf_dir.join("part2.safetensors"), &f2, &BTreeMap::new())
            .unwrap();

        let index = serde_json::json!({
            "metadata": {},
            "weight_map": {
                "model.layers.0.self_attn.q_proj.weight": "part1.safetensors",
                "model.layers.1.self_attn.q_proj.weight": "part2.safetensors"
            }
        });
        fs::write(
            hf_dir.join("model.safetensors.index.json"),
            serde_json::to_vec_pretty(&index).unwrap(),
        )
        .unwrap();

        let opts = SplitOptions::new(
            &hf_dir,
            &store_dir,
            vec![
                LayerRange::new(0, 1).unwrap(),
                LayerRange::new(1, 2).unwrap(),
            ],
        );

        // Allow 1 descriptor (~120 bytes) but reject 2 cumulative descriptors across both files.
        let err = split_model_with_limits(&opts, MAX_MANIFEST_JSON_BYTES, 180, |_, _| Ok(()))
            .unwrap_err();
        assert!(
            matches!(err, ShardError::FileTooLarge { max: 180, .. }),
            "expected FileTooLarge on cumulative descriptor budget, got: {err}"
        );
        assert!(
            !store_dir.exists(),
            "output directory must not be created when cumulative descriptor budget is exceeded"
        );
    }
}

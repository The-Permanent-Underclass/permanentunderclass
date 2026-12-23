use crate::{worker, Common, Fallible};
use pu_proto::{Cut, DType, TensorCut, MAX_VERIFY_FRAME_BYTES};
use pu_shards::{
    load_manifest_file, path_safety::CheckedDir, LayerRange, ModelManifest, TensorDtype,
};
use pu_verify::{ArithmeticClass, VendorId, WeightQuant};
use serde_json::json;
use std::{
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
};

pub fn bounded(path: &Path, limit: u64) -> Fallible<Vec<u8>> {
    let path = std::path::absolute(path)?;
    let parent = CheckedDir::open_existing(path.parent().ok_or("path")?)?;
    let name = path.file_name().and_then(|s| s.to_str()).ok_or("path")?;
    let (_, file, size) = parent.open_regular_name(name)?;
    if size > limit {
        return Err("limit".into());
    }
    let mut result = Vec::new();
    file.take(size + 1).read_to_end(&mut result)?;
    if result.len() as u64 != size {
        return Err("limit".into());
    }
    Ok(result)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CpuProfile(pub [u8; 16]);

impl CpuProfile {
    pub fn class_id(self, class: ArithmeticClass) -> String {
        // pu-verify has a 32-bit flags field. Pin the entire worker fingerprint
        // at admission, not just the selector used by the in-process verifier.
        // Distinct decoder implementations can pass the same ATen probes.
        let mut h = blake3::Hasher::new_derive_key("pu-node CPU arithmetic class v2");
        h.update(&class.class_id())
            .update(&self.0)
            .update(worker::source_id().as_bytes());
        h.finalize().to_hex().to_string()
    }
}

pub struct Model {
    pub store: PathBuf,
    pub config: PathBuf,
    pub manifest: ModelManifest,
    pub width: u32,
    pub digest: [u8; 32],
}

impl Model {
    pub fn frame_limit(&self) -> usize {
        4 * self.width as usize + 1024
    }
    pub fn load(args: &Common) -> Fallible<Self> {
        let path = std::path::absolute(&args.manifest)?;
        let m = load_manifest_file(&path)?;
        let store = path.parent().ok_or("manifest")?.to_owned();
        let config = args
            .config
            .clone()
            .unwrap_or_else(|| store.join("config.json"));
        let width = m
            .hidden_size
            .checked_mul(m.state_width_multiplier)
            .ok_or("width")?;
        if u64::from(width) * 4 + 1024 > MAX_VERIFY_FRAME_BYTES as u64
            || m.vocab_size > 1 << 26
            || m.num_layers > u32::from(u16::MAX)
        {
            return Err("capacity".into());
        }
        let digest = *blake3::hash(&serde_json::to_vec(&m)?).as_bytes();
        Ok(Self {
            store,
            config: std::path::absolute(config)?,
            manifest: m,
            width,
            digest,
        })
    }
    pub fn check_range(&self, range: LayerRange) -> Fallible<()> {
        let m = &self.manifest;
        if range.is_empty()
            || range.end > m.num_layers
            || [range.start, range.end].iter().any(|x| {
                m.legal_cut_indices.binary_search(x).is_err()
                    || m.shards
                        .iter()
                        .filter_map(|s| s.layer_range)
                        .any(|r| r.start < *x && *x < r.end)
            })
        {
            return Err("cut".into());
        }
        Ok(())
    }
    pub fn kv_layout(&self) -> Fallible<(Vec<u32>, u64)> {
        let m = &self.manifest;
        let shape = match m.kv_lora_rank {
            Some(rank) => vec![rank
                .checked_add(m.qk_rope_head_dim.ok_or("rope")?)
                .ok_or("mla")?],
            None => vec![2, m.num_kv_heads, m.head_dim],
        };
        let bytes = shape
            .iter()
            .try_fold(4u64, |n, &x| n.checked_mul(x.into()))
            .ok_or("kv")?;
        Ok((shape, bytes.max(m.kv_bytes_per_token_per_layer)))
    }
    pub fn journal_id(
        &self,
        cpu: CpuProfile,
        boundary: &Boundary,
        mode: crate::Mode,
        spot_prob: f64,
        max_tokens: u32,
    ) -> [u8; 32] {
        // Transport pins keep using self.digest. Local resume binds every
        // deterministic input to the continuation, never replaceable peers.
        let range = LayerRange {
            start: 0,
            end: self.manifest.num_layers,
        };
        journal_id_hash(
            &self.digest,
            &cpu.class_id(self.class(range, cpu)),
            boundary.fingerprint(),
            matches!(mode, crate::Mode::Spot),
            spot_prob,
            max_tokens,
        )
    }
    pub fn top_k(&self, id: u32) -> u32 {
        if self.manifest.per_layer_stats[id as usize].is_moe {
            self.manifest.num_experts_per_tok
        } else {
            0
        }
    }
    pub fn class(&self, range: LayerRange, cpu: CpuProfile) -> ArithmeticClass {
        let mut quant = WeightQuant::None;
        for shard in &self.manifest.shards {
            if shard.layer_range.is_some_and(|r| range.contains(r.start)) {
                for t in &shard.expected_tensors {
                    if t.name.ends_with(".weight") {
                        match t.dtype {
                            TensorDtype::F4 | TensorDtype::U8 => quant = WeightQuant::Mxfp4,
                            TensorDtype::F8_E4M3 if quant == WeightQuant::None => {
                                quant = WeightQuant::Mxfp8
                            }
                            _ => (),
                        }
                    }
                }
            }
        }
        ArithmeticClass {
            backend_vendor: VendorId::CpuRef,
            dtype: DType::FP32,
            weight_quant: quant,
            kernel_abi_version: 1,
            deterministic_flags: u32::from_le_bytes(cpu.0.first_chunk::<4>().copied().unwrap()),
        }
    }
}

fn journal_id_hash(
    model: &[u8; 32],
    arithmetic: &str,
    boundary: blake3::Hash,
    spot: bool,
    spot_prob: f64,
    max_tokens: u32,
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new_derive_key("pu-node journal compatibility v1");
    hash.update(model);
    hash.update(arithmetic.as_bytes());
    hash.update(boundary.as_bytes());
    hash.update(&[u8::from(spot)]);
    hash.update(&spot_prob.to_bits().to_le_bytes());
    hash.update(&max_tokens.to_le_bytes());
    *hash.finalize().as_bytes()
}

pub fn row(bytes: &[u8], position: u32, width: u32) -> Cut {
    activation(
        TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, width],
            data: bytes.to_vec(),
        },
        position,
    )
}

pub fn activation(hidden_states: TensorCut, position: u32) -> Cut {
    Cut {
        hidden_states,
        position_ids: TensorCut {
            dtype: DType::Int32,
            shape: vec![1, 1],
            data: position.to_le_bytes().to_vec(),
        },
        kv_anchor: [0; 32],
        moe_expert_ids: None,
        moe_router_weights: None,
        logits_out: None,
        draft_mask: None,
    }
}

const BOUNDARY: &str = include_str!("../python/boundary.py");

pub struct Boundary {
    child: Child,
    _dir: tempfile::TempDir,
    width: u32,
    vocab: u32,
    tokenizer_digest: Option<blake3::Hash>,
    pub context: u32,
    eps: f64,
}
impl Drop for Boundary {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Boundary {
    pub fn start(args: &crate::Client, model: &Model) -> Fallible<(Self, CpuProfile)> {
        let (context, eps) = worker::settings(model)?;
        if !eps.is_finite() || eps <= 0.0 {
            return Err("boundary".into());
        }
        let dir = tempfile::Builder::new()
            .permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700))
            .tempdir()?;
        // The manifest controls shard and chunk-index names. Never put a
        // directory containing either on the interpreter's module search path.
        let weights = dir.path().join("weights");
        std::fs::create_dir(&weights)?;
        let paths = worker::snapshot(model, &weights, None)?;
        let runtime = dir.path().join("runtime");
        std::fs::create_dir(&runtime)?;
        worker::package(&runtime)?;
        let tokenizer = dir.path().join("tokenizer.json");
        let text = args.prompt_file.is_some()
            && CheckedDir::open_existing(&model.store)?
                .exists_no_follow("tokenizer.json")?
                .is_some();
        // Bind the exact bytes loaded by the interpreter, never a second
        // read of the source path. CSV files and inline IDs use no tokenizer.
        let tokenizer_digest = if text {
            let data = bounded(&model.store.join("tokenizer.json"), 128 << 20)?;
            File::create_new(&tokenizer)?.write_all(&data)?;
            Some(blake3::hash(&data))
        } else {
            None
        };
        let vocab = model.manifest.vocab_size;
        let width = model.width;
        let cfg = json!({
            "vocab": vocab, "width": width, "paths": paths, "eps": eps,
            "tied": model.manifest.tied_embeddings, "max_tokens": context,
            "tokenizer": text.then_some(tokenizer),
        });
        let child = Command::new(&args.common.worker_python)
            .args(["-IB", "-c", BOUNDARY])
            .arg(runtime)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut this = Self {
            child,
            _dir: dir,
            width,
            vocab,
            tokenizer_digest,
            context,
            eps,
        };
        let input = this.child.stdin.as_mut().ok_or("pipe")?;
        writeln!(input, "{cfg}")?;
        if this.read(1)? != b"R" {
            return Err("boundary".into());
        }
        let cpu = CpuProfile(this.read(16)?.try_into().map_err(|_| "profile")?);
        Ok((this, cpu))
    }
    pub fn fingerprint(&self) -> blake3::Hash {
        let mut hash = blake3::Hasher::new_derive_key("pu-node client boundary v1");
        hash.update(blake3::hash(BOUNDARY.as_bytes()).as_bytes())
            .update(&self.context.to_le_bytes())
            .update(&self.eps.to_le_bytes());
        match self.tokenizer_digest {
            Some(digest) => hash.update(b"tokenizer").update(digest.as_bytes()),
            None => hash.update(b"ids"),
        };
        hash.finalize()
    }
    pub fn tokenize(&mut self, prompt: &str) -> Fallible<Vec<u32>> {
        if prompt.len() > 1 << 20 {
            return Err("prompt".into());
        }
        let ids: Vec<u32> = if self.tokenizer_digest.is_some() {
            self.send(b'T', &(prompt.len() as u32).to_le_bytes())?;
            self.child
                .stdin
                .as_mut()
                .ok_or("pipe")?
                .write_all(prompt.as_bytes())?;
            let len = u32::from_le_bytes(self.read(4)?.as_slice().try_into()?);
            if len > self.context.min(1 << 24) {
                return Err("prompt".into());
            }
            self.read(4 * len as usize)?
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(u32::from_le_bytes)
                .collect()
        } else {
            prompt
                .split(',')
                .map(|s| s.trim().parse())
                .collect::<std::result::Result<_, _>>()?
        };
        if ids.is_empty() || ids.iter().any(|&id| id >= self.vocab) {
            return Err("prompt".into());
        }
        Ok(ids)
    }
    fn read(&mut self, n: usize) -> Fallible<Vec<u8>> {
        let mut result = vec![0; n];
        self.child
            .stdout
            .as_mut()
            .ok_or("pipe")?
            .read_exact(&mut result)?;
        Ok(result)
    }
    fn send(&mut self, op: u8, bytes: &[u8]) -> Fallible<()> {
        let input = self.child.stdin.as_mut().ok_or("pipe")?;
        input.write_all(&[op])?;
        input.write_all(bytes)?;
        Ok(())
    }
    pub fn embed(&mut self, token: u32) -> Fallible<TensorCut> {
        self.send(b'E', &token.to_le_bytes())?;
        Ok(TensorCut {
            dtype: DType::FP32,
            shape: vec![1, 1, self.width],
            data: self.read(self.width as usize * 4)?,
        })
    }
    pub fn nearest(&mut self, bytes: &[u8]) -> Fallible<u32> {
        self.send(b'N', bytes)?;
        Ok(u32::from_le_bytes(self.read(4)?.try_into().unwrap()))
    }
    pub fn logits(&mut self, hidden: &TensorCut) -> Fallible<Vec<f32>> {
        self.send(b'H', &hidden.data)?;
        Ok(self
            .read(self.vocab as usize * 4)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect())
    }
}

#[cfg(test)]
mod compatibility_tests {
    use super::journal_id_hash;

    #[test]
    fn journal_compatibility_binds_versioned_runtime_profile() {
        let boundary = blake3::hash(b"boundary");
        let base = journal_id_hash(&[1; 32], "arithmetic-a", boundary, false, 0.1, 11);
        assert_eq!(
            base,
            journal_id_hash(&[1; 32], "arithmetic-a", boundary, false, 0.1, 11)
        );
        assert_ne!(base, [1; 32]);
        for changed in [
            journal_id_hash(&[2; 32], "arithmetic-a", boundary, false, 0.1, 11),
            journal_id_hash(&[1; 32], "arithmetic-b", boundary, false, 0.1, 11),
            journal_id_hash(
                &[1; 32],
                "arithmetic-a",
                blake3::hash(b"other-boundary"),
                false,
                0.1,
                11,
            ),
            journal_id_hash(&[1; 32], "arithmetic-a", boundary, true, 0.1, 11),
            journal_id_hash(&[1; 32], "arithmetic-a", boundary, false, 0.2, 11),
            journal_id_hash(&[1; 32], "arithmetic-a", boundary, false, 0.1, 12),
        ] {
            assert_ne!(base, changed);
        }
    }
}

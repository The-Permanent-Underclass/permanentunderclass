use crate::{random, ClientError, Result};
use pu_net::{OnionV3Addr, PeerId};
use pu_proto::{
    registry::TensorDescV1, Cut, DType, SessionMeta, TensorCut, MAX_VERIFY_FRAME_BYTES,
};
use pu_verify::ArithmeticClass;
use std::{collections::HashSet, ops::Range};

/// Trusted client implementation bound to the locally verified manifest.
/// Neither token IDs nor the final norm/head output enter the transport API.
pub trait LocalModel {
    fn manifest(&self) -> &Manifest;
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>>;
    fn embed(&self, token: u32, position: u32) -> Result<TensorCut>;
    fn norm_and_head(&self, hidden: &TensorCut) -> Result<Vec<f32>>;
}

pub struct Manifest {
    /// Digest of the pinned model, tokenizer, boundary and execution parameters.
    pub model_id_hash: [u8; 32],
    pub vocab_size: u32,
    pub max_tokens: u32,
    pub embedding: Boundary,
    pub layers: Vec<Layer>,
}

pub struct Layer {
    pub output: Boundary,
    pub legal_cut_after: bool,
    pub storage_bytes: u64,
    pub active_weight_bytes: u64,
    pub kv_bytes_per_token: u64,
    pub kv_window: Option<u32>,
    pub recurrent_bytes: u64,
}

#[derive(Clone, Copy)]
pub struct Router {
    pub experts: u32,
    pub top_k: u32,
}

#[derive(Clone, Copy)]
pub struct Boundary {
    /// Flattened residual streams, not necessarily the embedding dimension.
    pub width: u32,
    pub dtype: DType,
    pub router: Option<Router>,
}

impl Boundary {
    fn valid(self) -> bool {
        let routing_bytes = match self.router {
            None => 0,
            Some(Router { experts, top_k })
                if (1..=32).contains(&top_k) && top_k <= experts && experts <= i32::MAX as u32 =>
            {
                2 * (TensorDescV1::SIZE + top_k as usize * 4)
            }
            _ => return false,
        };
        matches!(
            self.dtype,
            DType::BF16 | DType::FP32 | DType::Int4B32 | DType::Int8B32 | DType::Fp8B32
        ) && self
            .dtype
            .expected_bytes(&[1, 1, self.width])
            .is_ok_and(|bytes| {
                bytes + SessionMeta::SIZE + 33 + 2 * TensorDescV1::SIZE + 4 + routing_bytes
                    <= MAX_VERIFY_FRAME_BYTES
            })
    }

    pub(crate) fn accepts(self, cut: &Cut, pos: u32) -> bool {
        let h = &cut.hidden_states;
        if h.dtype != self.dtype
            || h.shape != [1, 1, self.width]
            || h.descriptor().is_err()
            || cut.logits_out.is_some()
            || cut.draft_mask.is_some()
            || cut.position_ids.data != pos.to_le_bytes()
        {
            return false;
        }
        match (self.router, &cut.moe_expert_ids, &cut.moe_router_weights) {
            (None, None, None) => true,
            (Some(r), Some(ids), Some(_)) => {
                ids.shape == [1, 1, r.top_k]
                    && ids
                        .data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|id| u32::from_le_bytes(*id) < r.experts)
            }
            _ => false,
        }
    }
}

/// All capacities and kernel pins come from the local admission plan.
pub struct Donor {
    pub address: OnionV3Addr,
    pub class: ArithmeticClass,
    pub storage_bytes: u64,
    pub available_memory: u64,
}

impl Donor {
    /// Same identity namespace as pu_net::NodeIdentity::peer_id, without the seed.
    pub fn peer_id(&self) -> PeerId {
        *blake3::Hasher::new()
            .update(b"pu-peer-id-v1")
            .update(&self.address.ed25519_pubkey())
            .finalize()
            .as_bytes()
    }
}

/// Primary and independent exact replay assignments are already drawn by the
/// planner. Replacements are sampled without replacement, ignoring speed.
pub struct StagePool {
    pub layers: Range<u16>,
    pub primary: Donor,
    pub verifier: Donor,
    pub standbys: Vec<Donor>,
}

impl StagePool {
    pub(crate) fn standby_index(&self) -> Result<usize> {
        let n = self.standbys.len() as u64;
        if n == 0 {
            return Err(ClientError::StandbysExhausted);
        }
        loop {
            let draw = u64::from_le_bytes(random()?);
            if draw >= n.wrapping_neg() % n {
                return Ok((draw % n) as usize);
            }
        }
    }

    pub(crate) fn replace_banned(&mut self, bans: &[PeerId]) -> Result<()> {
        self.standbys.retain(|d| !bans.contains(&d.peer_id()));
        if bans.contains(&self.primary.peer_id()) {
            self.primary = self.standbys.swap_remove(self.standby_index()?);
        }
        if bans.contains(&self.verifier.peer_id()) {
            self.verifier = self.standbys.swap_remove(self.standby_index()?);
        }
        Ok(())
    }
}

impl Manifest {
    pub(crate) fn validate(&self, pools: &[StagePool]) -> Result<()> {
        let invalid = ClientError::InvalidPlan;
        if self.vocab_size == 0
            || !(1..=i32::MAX as u32).contains(&self.max_tokens)
            || self.layers.is_empty()
            || self.layers.len() > u16::MAX as usize
            || !self.embedding.valid()
            || self.embedding.router.is_some()
        {
            return Err(invalid);
        }
        let mut peers = HashSet::new();
        let mut start = 0;
        for pool in pools {
            let end = pool.layers.end as usize;
            if pool.layers.start as usize != start
                || end <= start
                || end > self.layers.len()
                || !self.layers[end - 1].legal_cut_after
            {
                return Err(invalid);
            }
            let mut disk = 0u128;
            let mut resident = 0u128;
            for layer in &self.layers[start..end] {
                if !layer.output.valid()
                    || layer.active_weight_bytes > layer.storage_bytes
                    || layer.kv_window == Some(0)
                {
                    return Err(invalid);
                }
                let rows = self
                    .max_tokens
                    .min(layer.kv_window.unwrap_or(self.max_tokens));
                disk += layer.storage_bytes as u128;
                resident += layer.active_weight_bytes as u128
                    + layer.recurrent_bytes as u128
                    + rows as u128 * layer.kv_bytes_per_token as u128;
            }
            for donor in [&pool.primary, &pool.verifier]
                .into_iter()
                .chain(&pool.standbys)
            {
                if donor.class != pool.primary.class
                    || u128::from(donor.storage_bytes) < disk
                    || u128::from(donor.available_memory) < resident
                    || !peers.insert(donor.peer_id())
                {
                    return Err(invalid);
                }
            }
            start = end;
        }
        if start != self.layers.len() {
            return Err(invalid);
        }
        Ok(())
    }
}

/// Counter-mode sampling. A failed attempt consumes no randomness. Draws are
/// indexed by durable token count, not by the number of forward executions.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SamplerState {
    pub seed: [u8; 32],
    pub draws: u64,
}

impl SamplerState {
    pub(crate) fn sample(self, logits: &[f32], vocab: u32) -> Result<u32> {
        if logits.is_empty()
            || logits.len() != vocab as usize
            || !logits.iter().all(|v| v.is_finite())
        {
            return Err(ClientError::LocalModel);
        }
        let hash = blake3::keyed_hash(&self.seed, &self.draws.to_le_bytes());
        let bits = u64::from_le_bytes(*hash.as_bytes().first_chunk().unwrap()) >> 11;
        let uniform = bits as f64 / (1u64 << 53) as f64;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let weights = logits.iter().map(|&v| (v as f64 - max).exp());
        let threshold = uniform * weights.clone().sum::<f64>();
        let mut total = 0.0;
        let mut last = 0;
        for (i, w) in weights.enumerate() {
            total += w;
            if w > 0.0 {
                last = i;
            }
            if total > threshold {
                break;
            }
        }
        Ok(last as u32)
    }
}

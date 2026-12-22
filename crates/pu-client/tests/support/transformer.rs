//! Deterministically initialized FP32 decoder. Each process materializes
//! only its own layer weights and retains K/V rows across forward calls.
use pu_client::{Boundary, Layer, LocalModel, Manifest, Result};
use pu_proto::{Cut, DType, TensorCut};
use std::ops::Range;

pub const SPANS: [Range<u16>; 3] = [0..1, 1..3, 3..4];
const WIDTH: usize = 16;
const FF: usize = 48;
const VOCAB: usize = 1 << u8::BITS;
const BOUNDARY: Boundary = Boundary {
    width: WIDTH as u32,
    dtype: DType::FP32,
    router: None,
};

type Vector = Vec<f32>;
struct Matrix(Vec<Vector>);
impl Matrix {
    fn new(rng: &mut blake3::OutputReader, rows: usize, cols: usize) -> Self {
        let scale = (3.0 / cols as f32).sqrt();
        Self(
            (0..rows)
                .map(|_| {
                    (0..cols)
                        .map(|_| {
                            let mut bytes = [0; 4];
                            rng.fill(&mut bytes);
                            scale * i32::from_le_bytes(bytes) as f32 / i32::MAX as f32
                        })
                        .collect()
                })
                .collect(),
        )
    }
    fn mul(&self, x: &[f32]) -> Vector {
        self.0.iter().map(|row| dot(row, x)).collect()
    }
}
fn dot(x: &[f32], y: &[f32]) -> f32 {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn rms(x: &[f32]) -> Vector {
    let r = (dot(x, x) / x.len() as f32 + 1e-5).sqrt();
    x.iter().map(|v| v / r).collect()
}
fn rope(mut x: Vector, pos: u32) -> Vector {
    for (i, [a, b]) in x.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let angle = pos as f32 * 10000f32.powf(-2.0 * i as f32 / WIDTH as f32);
        let (s, c) = angle.sin_cos();
        (*a, *b) = (*a * c - *b * s, *a * s + *b * c);
    }
    x
}
fn tensor(x: &[f32]) -> TensorCut {
    TensorCut {
        dtype: DType::FP32,
        shape: vec![1, 1, x.len() as u32],
        data: x.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}
fn values(t: &TensorCut) -> Vector {
    assert_eq!(t.dtype, DType::FP32);
    assert_eq!(t.shape, [1, 1, WIDTH as u32]);
    t.data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

pub struct ClientModel {
    manifest: Manifest,
    table: Matrix,
}
impl ClientModel {
    pub fn new() -> Self {
        let mut rng = blake3::Hasher::new_derive_key("pu-client-test-embedding").finalize_xof();
        let weight_bytes = ((4 * WIDTH * WIDTH + 3 * FF * WIDTH) * 4) as u64;
        Self {
            manifest: Manifest {
                model_id_hash: *blake3::hash(b"pu-client-test-f32-decoder-v1").as_bytes(),
                vocab_size: VOCAB as u32,
                max_tokens: 64,
                embedding: BOUNDARY,
                layers: (0..SPANS.last().unwrap().end)
                    .map(|_| Layer {
                        output: BOUNDARY,
                        legal_cut_after: true,
                        storage_bytes: weight_bytes,
                        active_weight_bytes: weight_bytes,
                        kv_bytes_per_token: (WIDTH * 2 * 4) as u64,
                        kv_window: None,
                        recurrent_bytes: 0,
                    })
                    .collect(),
            },
            table: Matrix::new(&mut rng, VOCAB, WIDTH),
        }
    }
}
impl LocalModel for ClientModel {
    fn manifest(&self) -> &Manifest {
        &self.manifest
    }
    fn tokenize(&self, prompt: &str) -> Result<Vec<u32>> {
        Ok(prompt.bytes().map(u32::from).collect())
    }
    fn embed(&self, token: u32, _: u32) -> Result<TensorCut> {
        Ok(tensor(&self.table.0[token as usize]))
    }
    fn norm_and_head(&self, hidden: &TensorCut) -> Result<Vector> {
        Ok(self.table.mul(&rms(&values(hidden))))
    }
}

struct Block {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    cache: Vec<(Vector, Vector)>,
    digest: blake3::Hasher,
}
impl Block {
    fn new(index: u16) -> Self {
        let mut digest = blake3::Hasher::new_derive_key("pu-client-test-kv");
        digest.update(&index.to_le_bytes());
        let mut rng = blake3::Hasher::new_derive_key("pu-client-test-layer")
            .update(&index.to_le_bytes())
            .finalize_xof();
        Self {
            q: Matrix::new(&mut rng, WIDTH, WIDTH),
            k: Matrix::new(&mut rng, WIDTH, WIDTH),
            v: Matrix::new(&mut rng, WIDTH, WIDTH),
            o: Matrix::new(&mut rng, WIDTH, WIDTH),
            gate: Matrix::new(&mut rng, FF, WIDTH),
            up: Matrix::new(&mut rng, FF, WIDTH),
            down: Matrix::new(&mut rng, WIDTH, FF),
            cache: vec![],
            digest,
        }
    }
    fn forward(&mut self, mut x: Vector, pos: u32) -> Vector {
        assert_eq!(self.cache.len(), pos as usize);
        let norm = rms(&x);
        let q = rope(self.q.mul(&norm), pos);
        let k = rope(self.k.mul(&norm), pos);
        let v = self.v.mul(&norm);
        for val in k.iter().chain(&v) {
            self.digest.update(&val.to_le_bytes());
        }
        self.cache.push((k, v));
        let mut scores: Vector = self
            .cache
            .iter()
            .map(|(key, _)| dot(&q, key) / (WIDTH as f32).sqrt())
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for score in &mut scores {
            *score = (*score - max).exp();
        }
        let sum: f32 = scores.iter().sum();
        let mut context = vec![0.0; WIDTH];
        for (w, (_, value)) in scores.iter().zip(&self.cache) {
            for (out, v) in context.iter_mut().zip(value) {
                *out += w / sum * v;
            }
        }
        for (residual, delta) in x.iter_mut().zip(self.o.mul(&context)) {
            *residual += delta;
        }
        let norm = rms(&x);
        let mut gate = self.gate.mul(&norm);
        for (g, u) in gate.iter_mut().zip(self.up.mul(&norm)) {
            *g = *g / (1.0 + (-*g).exp()) * u;
        }
        for (residual, delta) in x.iter_mut().zip(self.down.mul(&gate)) {
            *residual += delta;
        }
        x
    }
}

pub struct Stage {
    layers: Vec<Block>,
    anchor: [u8; 32],
}
impl Stage {
    pub fn new(span: Range<u16>) -> Self {
        Self {
            layers: span.map(Block::new).collect(),
            anchor: [0; 32],
        }
    }
    pub fn forward(&mut self, input: &Cut, pos: u32) -> Vec<Cut> {
        assert!(
            input.logits_out.is_none()
                && input.draft_mask.is_none()
                && input.moe_expert_ids.is_none()
        );
        assert!(self.anchor == input.kv_anchor);
        assert!(input.position_ids.data == pos.to_le_bytes());
        let mut hidden = values(&input.hidden_states);
        let mut outputs = Vec::new();
        for layer in &mut self.layers {
            hidden = layer.forward(hidden, pos);
            self.anchor = *layer.digest.finalize().as_bytes();
            outputs.push(Cut {
                hidden_states: tensor(&hidden),
                position_ids: TensorCut {
                    dtype: DType::Int32,
                    shape: vec![1, 1],
                    data: pos.to_le_bytes().to_vec(),
                },
                moe_expert_ids: None,
                moe_router_weights: None,
                draft_mask: None,
                kv_anchor: self.anchor,
                logits_out: None,
            });
        }
        outputs
    }
}

use pu_proto::{
    registry::{domain_hash, OpParamsV1},
    Cut, DType, LogitsOut, TensorCut,
};
use pu_verify::*;
use safetensors::SafeTensors;

pub const NONCE: [u8; 16] = [43; 16];
pub const SECRET: [u8; 32] = [117; 32];
pub const CPU: ArithmeticClass = ArithmeticClass {
    backend_vendor: VendorId::CpuRef,
    dtype: DType::FP32,
    weight_quant: WeightQuant::Mxfp4,
    kernel_abi_version: 1,
    deterministic_flags: 1,
};
pub const GPU: ArithmeticClass = ArithmeticClass {
    backend_vendor: VendorId::Custom(2026),
    ..CPU
};

pub fn plan(pos: u32, primary: ArithmeticClass, replay: ArithmeticClass, id: [u8; 8]) -> StepPlan {
    StepPlan {
        op: OpParamsV1 {
            session_nonce: NONCE,
            attempt_id: 3,
            generation: 1,
            eps_tol_id: id,
            seq_pos: pos,
            max_tokens: 1024,
            stage_id: 2,
            flags: 0,
            req_id: pos.into(),
            deadline_unix_ms: 1000,
        },
        primary_class: primary,
        replay_class: replay,
    }
}

pub fn table(entry: CalibEntryV1) -> CalibTableV1 {
    let mut table = CalibTableV1::default();
    table.insert(entry).unwrap();
    table
}

pub fn floats(t: &TensorCut) -> Vec<f32> {
    assert_eq!(t.dtype, DType::FP32);
    t.data
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect()
}

fn round_bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

fn encode(x: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::FP32 => x.iter().flat_map(|x| x.to_le_bytes()).collect(),
        DType::BF16 => x
            .iter()
            .flat_map(|&x| ((round_bf16(x).to_bits() >> 16) as u16).to_le_bytes())
            .collect(),
        DType::Int8B32 => {
            let mut bytes = vec![0; x.len().div_ceil(32) * 32];
            for (block, values) in x.chunks(32).enumerate() {
                let peak = values.iter().map(|x| x.abs()).fold(0f32, f32::max);
                let scale = round_bf16(peak / 127.);
                for (i, &v) in values.iter().enumerate() {
                    bytes[block * 32 + i] = (v / scale).round() as i8 as u8;
                }
                bytes.extend_from_slice(&scale.to_le_bytes()[2..]);
            }
            bytes
        }
        _ => unreachable!(),
    }
}

pub struct Output {
    pub cut: Cut,
    pub sketch: JlSketch,
    pub token: u32,
}

impl Output {
    pub fn evidence(&self, plan: &StepPlan, primary: bool) -> StepEvidence<'_> {
        StepEvidence {
            peer: if primary { [1; 32] } else { [2; 32] },
            meta: plan.meta(),
            arith_class: if primary {
                plan.primary_class
            } else {
                plan.replay_class
            },
            eps_tol_id: plan.op.eps_tol_id,
            cut: &self.cut,
            token_id: Some(self.token),
            sketch: Some(&self.sketch),
        }
    }
}

// Real cached-attention outputs. The simulated second backend rounds its
// boundary through BF16 *before* projecting and applying the PU01 wire codec.
pub fn output(pos: u32, moe: bool, dtype: DType, drift: bool) -> Output {
    let tensors = SafeTensors::deserialize(include_bytes!("../fixtures/cuts.fixture")).unwrap();
    let rows = if pos == 0 { 4 } else { 1 };
    let prefix = if moe { "moe" } else { "dense" };
    let slice = |field: &str, dtype| {
        let t = tensors.tensor(&format!("{prefix}.{field}")).unwrap();
        let width = t.shape()[1];
        let data = t.data()[pos as usize * width * 4..(pos + rows) as usize * width * 4].to_vec();
        TensorCut {
            dtype,
            shape: vec![1, rows, width as u32],
            data,
        }
    };
    let mut hidden = slice("hidden", DType::FP32);
    let mut pre_quant = floats(&hidden);
    if drift {
        pre_quant.iter_mut().for_each(|x| *x = round_bf16(*x));
    }
    let sketch = JlSketch::project(&NONCE, pos.into(), 2, &pre_quant).unwrap();
    hidden.dtype = dtype;
    hidden.data = encode(&pre_quant, dtype);
    let mut logits = slice("logits", DType::FP32);
    let last = floats(&logits);
    if dtype == DType::BF16 {
        logits.dtype = dtype;
        logits.data = encode(&last, dtype);
    }
    let index = last
        .rchunks(logits.shape[2] as usize)
        .next()
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    let (token, logits) = if moe {
        let indices = slice("indices", DType::Int32);
        let i = (rows as usize - 1) * indices.shape[2] as usize + index;
        (
            u32::from_le_bytes(indices.data.as_chunks::<4>().0[i]),
            LogitsOut::TopK {
                indices,
                values: logits,
            },
        )
    } else {
        (index as u32, LogitsOut::Dense(logits))
    };
    Output {
        cut: Cut {
            hidden_states: hidden,
            position_ids: TensorCut {
                dtype: DType::Int32,
                shape: vec![1, rows],
                data: (pos..pos + rows).flat_map(u32::to_le_bytes).collect(),
            },
            moe_expert_ids: moe.then(|| slice("ids", DType::Int32)),
            moe_router_weights: moe.then(|| slice("weights", DType::FP32)),
            draft_mask: None,
            kv_anchor: domain_hash("test-cache-state", &(pos + rows).to_le_bytes()),
            logits_out: Some(logits),
        },
        sketch,
        token,
    }
}

//! Offline test bridge from paired local PU01 outputs to the real verifier.
//! Fit on a separate corpus; verification never derives limits from its input.
#![forbid(unsafe_code)]

use pu_proto::{DType, Frame, LogitsOut, ReceivedFrame, SessionQuota};
use pu_verify::{
    calibrate_from_samples, ArithmeticClass, CalibEntryV1, CalibTableV1, JlSketch, StepEvidence,
    ToleranceVerifier, VendorId, VerifyVerdict, WeightQuant,
};
use serde::{Deserialize, Serialize};
use std::io::{self, Read};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn class(label: &str, reference: bool) -> Result<ArithmeticClass> {
    let (backend, dtype) = label.rsplit_once('-').ok_or("class")?;
    let backend_vendor = if backend == "cpu" {
        VendorId::CpuRef
    } else {
        let cc: u16 = backend.strip_prefix("cuda-sm").ok_or("backend")?.parse()?;
        if !(10..=999).contains(&cc) || backend != format!("cuda-sm{cc}") {
            return Err("capability".into());
        }
        VendorId::Custom(0x8000 | cc)
    };
    Ok(ArithmeticClass {
        backend_vendor,
        dtype: match dtype {
            "fp32" => DType::FP32,
            "bf16" if !reference => DType::BF16,
            "fp16" if !reference => DType::FP16,
            _ => return Err("dtype".into()),
        },
        weight_quant: WeightQuant::None,
        // Distinguish the split cached kernel from HF full-prefix FP32 even
        // when both run on CPU. Flag 1 denotes strict CUDA deterministic mode.
        kernel_abi_version: if reference { 2 } else { 1 },
        deterministic_flags: u32::from(!reference && backend != "cpu"),
    })
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Pin {
    limits: [f32; 5],
    entry_hash: String,
}

struct Output<'a> {
    frame: ReceivedFrame<'a>,
    sketch: JlSketch,
    token: u32,
}

impl<'a> Output<'a> {
    fn read(input: &mut impl Read, quota: &'a SessionQuota) -> Result<Self> {
        let frame = Frame::read_from(input, quota)?;
        let Frame::ForwardResp { meta, cut } = &*frame else {
            return Err("response".into());
        };
        let Some(LogitsOut::Dense(scores)) = &cut.logits_out else {
            return Err("logits".into());
        };
        if scores.dtype != DType::FP32 || cut.hidden_states.dtype != DType::FP32 {
            return Err("boundary".into());
        }
        let hidden: Vec<_> = cut
            .hidden_states
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        let sketch = JlSketch::project(
            &meta.session_nonce,
            meta.seq_pos.into(),
            meta.stage_id,
            &hidden,
        )?;
        let width = scores.shape[2] as usize;
        let values = scores.data.as_chunks::<4>().0;
        let token = values[values.len() - width..]
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .enumerate()
            .reduce(|best, x| if x.1 > best.1 { x } else { best })
            .ok_or("empty")?
            .0 as u32;
        Ok(Self {
            frame,
            sketch,
            token,
        })
    }

    fn evidence(&self, class: ArithmeticClass, peer: u8, id: [u8; 8]) -> Result<StepEvidence<'_>> {
        Ok(StepEvidence::from_response(
            &self.frame,
            [peer; 32],
            class,
            id,
            Some(self.token),
            Some(&self.sketch),
        )?)
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or("mode")?;
    let primary = class(&args.next().ok_or("primary")?, false)?;
    let reference = class(&args.next().ok_or("reference")?, true)?;
    let count: usize = args.next().ok_or("count")?.parse()?;
    if !(1..=128).contains(&count) {
        return Err("count".into());
    }
    let mut table = CalibTableV1::default();
    let id = match mode.as_str() {
        "fit" => [0; 8],
        "verify" => {
            let pin: Pin = serde_json::from_str(&args.next().ok_or("missing calibration")?)?;
            let [abs, rel, cos, ranks, jl] = pin.limits;
            let entry = CalibEntryV1::new(primary, reference, abs, rel, cos, ranks, jl)?;
            if blake3::Hash::from(entry.entry_hash).to_string() != pin.entry_hash {
                return Err("calibration mismatch".into());
            }
            table.insert(entry)?;
            entry.eps_tol_id
        }
        _ => return Err("mode".into()),
    };
    let quota = SessionQuota::new(4 << 20);
    let mut input = io::stdin().lock();
    let mut outputs = Vec::new();
    for _ in 0..count {
        outputs.push((
            Output::read(&mut input, &quota)?,
            Output::read(&mut input, &quota)?,
        ));
    }
    if input.read(&mut [0])? != 0 {
        return Err("trailing data".into());
    }
    let mut samples = Vec::new();
    for (a, b) in &outputs {
        samples.push((a.evidence(primary, 1, id)?, b.evidence(reference, 2, id)?));
    }
    if mode == "fit" {
        let entry = calibrate_from_samples(&samples, 1.5)?;
        let pin = Pin {
            limits: [
                entry.eps_abs,
                entry.eps_rel_l2,
                entry.eps_cos,
                entry.min_topk_overlap,
                entry.jl_eps_rel_l2,
            ],
            entry_hash: blake3::Hash::from(entry.entry_hash).to_string(),
        };
        println!("{}", serde_json::to_string(&pin)?);
    } else {
        for (a, b) in &samples {
            if let VerifyVerdict::Mismatch(kind) = ToleranceVerifier::verify(a, b, &table)? {
                return Err(format!("{kind:?}").into());
            }
        }
    }
    Ok(())
}

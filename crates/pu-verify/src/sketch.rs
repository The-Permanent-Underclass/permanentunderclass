use crate::VerifyError;

/// One 256-byte sidecar per pre-quantization boundary. Do not compute from
/// dequantized wire data: sub-bin changes would be invisible to the audit.
#[derive(Clone, Copy, PartialEq)]
pub struct JlSketch(pub [f32; 64]);

impl JlSketch {
    pub const SIZE: usize = 256;

    /// BLAKE3 XOF, one little-endian 64-bit sign column per input, LSB first.
    pub fn project(
        session_nonce: &[u8; 16],
        step_idx: u64,
        stage_id: u16,
        pre_quant: &[f32],
    ) -> Result<Self, VerifyError> {
        if pre_quant.is_empty() {
            return Err(VerifyError::InvalidTensor);
        }
        let mut seed = blake3::Hasher::new();
        seed.update(b"pu-jl-sketch-v1")
            .update(session_nonce)
            .update(&step_idx.to_le_bytes())
            .update(&stage_id.to_le_bytes());
        let mut xof = seed.finalize_xof();
        let mut sums = [0f64; 64];
        // Amortize XOF block generation over many columns.
        let mut signs = [[0u8; 8]; 128];
        for chunk in pre_quant.chunks(signs.len()) {
            xof.fill(signs.as_flattened_mut());
            for (&x, &column) in chunk.iter().zip(&signs) {
                if !x.is_finite() {
                    return Err(VerifyError::NonFinite);
                }
                let bits = u64::from_le_bytes(column);
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum += if bits >> i & 1 == 0 {
                        x as f64
                    } else {
                        -(x as f64)
                    };
                }
            }
        }
        let sketch = Self(sums.map(|x| (x / 8.) as f32));
        sketch.validate()?;
        Ok(sketch)
    }

    pub(crate) fn validate(&self) -> Result<(), VerifyError> {
        if self.0.iter().all(|x| x.is_finite()) {
            Ok(())
        } else {
            Err(VerifyError::NonFinite)
        }
    }

    pub fn encode(&self) -> Result<[u8; Self::SIZE], VerifyError> {
        self.validate()?;
        let mut bytes = [0; Self::SIZE];
        for (slot, x) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(self.0) {
            *slot = x.to_le_bytes();
        }
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8; Self::SIZE]) -> Result<Self, VerifyError> {
        let sketch = Self(std::array::from_fn(|i| {
            f32::from_le_bytes(bytes.as_chunks::<4>().0[i])
        }));
        sketch.validate()?;
        Ok(sketch)
    }
}

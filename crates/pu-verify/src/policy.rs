use crate::VerifyError;
use pu_proto::registry::domain_hash;

#[derive(Clone, Copy)]
enum Draw {
    Independent(f64),
    Wave { stages: u16, shadows: u16 },
}

/// Draw only after the primary has committed. Use a fresh client-only random
/// secret per session, never the public nonce. For a wave, all stage callers
/// supply the same step index and use zero-based stage IDs.
#[derive(Clone, Copy)]
pub struct SpotCheckPolicy(Draw);

impl SpotCheckPolicy {
    pub fn new(p: f64) -> Result<Self, VerifyError> {
        if !(0.0 < p && p <= 1.0) {
            return Err(VerifyError::InvalidPolicy);
        }
        Ok(Self(Draw::Independent(p)))
    }

    pub fn wave(stages: u16, shadows: u16) -> Result<Self, VerifyError> {
        if shadows == 0 || shadows > stages {
            return Err(VerifyError::InvalidPolicy);
        }
        Ok(Self(Draw::Wave { stages, shadows }))
    }

    pub(crate) fn admits(&self, stage_id: u16) -> bool {
        match self.0 {
            Draw::Independent(_) => true,
            Draw::Wave { stages, .. } => stage_id < stages,
        }
    }

    pub fn select_step(&self, session_secret: &[u8; 32], step_idx: u64, stage_id: u16) -> bool {
        let key = domain_hash("pu-spot-selection-v1", session_secret);
        let mut h = blake3::Hasher::new_keyed(&key);
        h.update(&step_idx.to_le_bytes());
        match self.0 {
            Draw::Independent(mut p) => {
                h.update(&[0]).update(&stage_id.to_le_bytes());
                let mut rng = h.finalize_xof();
                // Compare successive base-2^32 digits, preserving even tiny p.
                loop {
                    let x = f64::from(draw(&mut rng));
                    p *= 4294967296.0;
                    if x != p.floor() {
                        return x < p;
                    }
                    p = p.fract();
                    if p == 0.0 {
                        return false;
                    }
                }
            }
            Draw::Wave { stages, shadows } => {
                if stage_id >= stages {
                    return false;
                }
                h.update(&[1]).update(&stages.to_le_bytes());
                let mut rng = h.finalize_xof();
                // Partial Fisher-Yates without replacement. Track only the
                // requested stage's slot, not a permutation of all S stages.
                let mut slot = u32::from(stage_id);
                for i in 0..u32::from(shadows) {
                    let remaining = u32::from(stages) - i;
                    let cutoff = remaining.wrapping_neg() % remaining;
                    let mut x = draw(&mut rng);
                    while x < cutoff {
                        x = draw(&mut rng);
                    }
                    let picked = i + x % remaining;
                    if slot == picked {
                        return true;
                    }
                    if slot == i {
                        slot = picked;
                    }
                }
                false
            }
        }
    }
}

fn draw(rng: &mut blake3::OutputReader) -> u32 {
    let mut bytes = [0; 4];
    rng.fill(&mut bytes);
    u32::from_le_bytes(bytes)
}

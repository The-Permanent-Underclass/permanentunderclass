//! Local pins, never populated from donor-supplied thresholds. The short ID is a
//! selector within a pinned pair, not authentication of a downloaded table.
use crate::{measure, StepEvidence, VerifyError};
use pu_proto::DType;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VendorId {
    NvidiaAmpere,
    NvidiaAda,
    AmdRdna3,
    AppleMetal,
    CpuRef,
    Custom(u16),
}

/// Weight storage is independent of the activation codec and resident working set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum WeightQuant {
    None = 0,
    Int4 = 1,
    Int8 = 2,
    Fp8 = 3,
    Mxfp4 = 4,
    Mxfp8 = 5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArithmeticClass {
    pub backend_vendor: VendorId,
    pub dtype: DType,
    pub weight_quant: WeightQuant,
    pub kernel_abi_version: u32,
    pub deterministic_flags: u32,
}

impl ArithmeticClass {
    /// Vendor tag + LE extension (zero for built-ins), dtype, quant, two LE u32s.
    pub fn class_id(&self) -> [u8; 32] {
        use VendorId::*;
        let (tag, ext) = match self.backend_vendor {
            NvidiaAmpere => (1, 0),
            NvidiaAda => (2, 0),
            AmdRdna3 => (3, 0),
            AppleMetal => (4, 0),
            CpuRef => (5, 0),
            Custom(id) => (255, id),
        };
        let mut h = blake3::Hasher::new();
        h.update(b"pu-arith-class-v1")
            .update(&[tag])
            .update(&ext.to_le_bytes());
        h.update(&[self.dtype as u8, self.weight_quant as u8]);
        h.update(&self.kernel_abi_version.to_le_bytes());
        h.update(&self.deterministic_flags.to_le_bytes());
        *h.finalize().as_bytes()
    }
}

type ClassId = [u8; 32];
fn pair(a: ArithmeticClass, b: ArithmeticClass) -> (ClassId, ClassId) {
    let (a, b) = (a.class_id(), b.class_id());
    (a.min(b), a.max(b))
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibEntryV1 {
    pub class_a: ClassId,
    pub class_b: ClassId,
    pub eps_abs: f32,
    pub eps_rel_l2: f32,
    pub eps_cos: f32,
    pub min_topk_overlap: f32,
    pub jl_eps_rel_l2: f32,
    pub entry_hash: [u8; 32],
    pub eps_tol_id: [u8; 8],
}

impl CalibEntryV1 {
    pub fn new(
        a: ArithmeticClass,
        b: ArithmeticClass,
        eps_abs: f32,
        eps_rel_l2: f32,
        eps_cos: f32,
        min_topk_overlap: f32,
        jl_eps_rel_l2: f32,
    ) -> Result<Self, VerifyError> {
        let (class_a, class_b) = pair(a, b);
        let mut entry = Self {
            class_a,
            class_b,
            eps_abs,
            eps_rel_l2,
            eps_cos,
            min_topk_overlap,
            jl_eps_rel_l2,
            entry_hash: [0; 32],
            eps_tol_id: [0; 8],
        };
        entry.entry_hash = entry.digest()?;
        entry.eps_tol_id.copy_from_slice(&entry.entry_hash[..8]);
        Ok(entry)
    }

    // Hash only the ordered class IDs and the five LE IEEE-754 fields. Neither
    // derived identifier participates in the hash, including during validation.
    fn digest(&self) -> Result<[u8; 32], VerifyError> {
        let mut h = blake3::Hasher::new();
        h.update(b"pu-calib-entry-v1")
            .update(&self.class_a)
            .update(&self.class_b);
        if self.class_a > self.class_b || self.eps_cos > 1.0 || self.min_topk_overlap > 1.0 {
            return Err(VerifyError::InvalidCalibration);
        }
        for v in [
            self.eps_abs,
            self.eps_rel_l2,
            self.eps_cos,
            self.min_topk_overlap,
            self.jl_eps_rel_l2,
        ] {
            if !v.is_finite() || v < 0.0 {
                return Err(VerifyError::InvalidCalibration);
            }
            h.update(&v.to_le_bytes());
        }
        Ok(*h.finalize().as_bytes())
    }

    pub fn validate(&self) -> Result<(), VerifyError> {
        if self.digest()? != self.entry_hash || self.eps_tol_id != self.entry_hash[..8] {
            return Err(VerifyError::InvalidCalibration);
        }
        Ok(())
    }

    /// Explicit opt-in profiles for matching V1 kernels. Never used as a lookup
    /// fallback. Int8 wire rounding does not relax the pre-quantization JL bound.
    pub fn conservative(a: ArithmeticClass, b: ArithmeticClass) -> Result<Self, VerifyError> {
        if a == b {
            return Self::new(a, b, 0., 0., 0., 1., 0.);
        }
        if matches!(a.backend_vendor, VendorId::Custom(_))
            || matches!(b.backend_vendor, VendorId::Custom(_))
            || a.kernel_abi_version != 1
            || b.kernel_abi_version != 1
            || a.dtype != b.dtype
            || a.weight_quant != b.weight_quant
            || a.deterministic_flags != b.deterministic_flags
        {
            return Err(VerifyError::CalibrationMissing);
        }
        match a.dtype {
            DType::FP32 => Self::new(a, b, 1e-4, 1e-5, 1e-8, 1., 2e-5),
            DType::BF16 => Self::new(a, b, 0.015625, 0.003, 5e-6, 0.95, 0.004),
            DType::Int8B32 => Self::new(a, b, 0.03125, 0.01, 5e-5, 0.95, 0.004),
            _ => Err(VerifyError::CalibrationMissing),
        }
    }
}

#[derive(Default)]
pub struct CalibTableV1 {
    entries: HashMap<(ClassId, ClassId, [u8; 8]), CalibEntryV1>,
}

impl CalibTableV1 {
    pub fn insert(&mut self, entry: CalibEntryV1) -> Result<(), VerifyError> {
        entry.validate()?;
        let key = (entry.class_a, entry.class_b, entry.eps_tol_id);
        if self
            .entries
            .get(&key)
            .is_some_and(|e| e.entry_hash != entry.entry_hash)
        {
            return Err(VerifyError::InvalidCalibration);
        }
        self.entries.insert(key, entry);
        Ok(())
    }

    pub fn lookup(
        &self,
        a: ArithmeticClass,
        b: ArithmeticClass,
        id: [u8; 8],
    ) -> Result<&CalibEntryV1, VerifyError> {
        let (a, b) = pair(a, b);
        self.entries
            .get(&(a, b, id))
            .ok_or(VerifyError::CalibrationMissing)
    }
}

/// Fit the worst honest residuals, multiplying errors (including rank loss) by
/// `safety_margin >= 1`. Round outwards so conversion to f32 never tightens a pin.
pub fn calibrate_from_samples(
    samples: &[(StepEvidence<'_>, StepEvidence<'_>)],
    safety_margin: f64,
) -> Result<CalibEntryV1, VerifyError> {
    let Some((a, b)) = samples.first() else {
        return Err(VerifyError::InvalidCalibration);
    };
    if !safety_margin.is_finite() || safety_margin < 1.0 {
        return Err(VerifyError::InvalidCalibration);
    }
    let mut worst = crate::Residuals::default();
    for (primary, replay) in samples {
        if primary.arith_class != a.arith_class || replay.arith_class != b.arith_class {
            return Err(VerifyError::ArithmeticClassMismatch);
        }
        worst.include(measure(primary, replay)?);
    }
    let upper = |x: f64| {
        let v = x * safety_margin;
        let f = v as f32;
        if f64::from(f) < v {
            f.next_up()
        } else {
            f
        }
    };
    let overlap = (1.0 - worst.rank_loss * safety_margin).max(0.0);
    let mut lower = overlap as f32;
    if f64::from(lower) > overlap {
        lower = lower.next_down();
    }
    CalibEntryV1::new(
        a.arith_class,
        b.arith_class,
        upper(worst.abs),
        upper(worst.rel_l2),
        upper(worst.cos_loss),
        lower,
        upper(worst.jl_rel_l2),
    )
}

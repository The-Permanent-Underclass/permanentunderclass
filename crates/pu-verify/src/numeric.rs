//! Decode directly from a quota-backed cut. No expanded FP tensor allocation.
use crate::{MismatchKind, VerifyError};
use pu_proto::{DType, LogitsOut, TensorCut};

#[derive(Default)]
pub(crate) struct Residuals {
    pub abs: f64,
    pub rel_l2: f64,
    pub cos_loss: f64,
    pub rank_loss: f64,
    pub jl_rel_l2: f64,
}

impl Residuals {
    pub fn include(&mut self, other: Self) {
        self.abs = self.abs.max(other.abs);
        self.rel_l2 = self.rel_l2.max(other.rel_l2);
        self.cos_loss = self.cos_loss.max(other.cos_loss);
        self.rank_loss = self.rank_loss.max(other.rank_loss);
        self.jl_rel_l2 = self.jl_rel_l2.max(other.jl_rel_l2);
    }
}

#[derive(Default)]
struct Norms {
    max_diff: f64,
    diff_sq: f64,
    a_sq: f64,
    b_sq: f64,
    dot: f64,
}

impl Norms {
    fn add(&mut self, a: f64, b: f64) {
        let d = a - b;
        self.max_diff = self.max_diff.max(d.abs());
        self.diff_sq += d * d;
        self.a_sq += a * a;
        self.b_sq += b * b;
        self.dot += a * b;
    }

    fn finish(self) -> Residuals {
        let denominator = self.a_sq.sqrt() * self.b_sq.sqrt();
        let cos_loss = if self.diff_sq == 0.0 {
            0.0 // also defines the all-zero pair and avoids roundoff at eps=0
        } else if denominator == 0.0 {
            1.0
        } else {
            (1.0 - self.dot / denominator).clamp(0., 2.)
        };
        Residuals {
            abs: self.max_diff,
            rel_l2: self.diff_sq.sqrt() / self.b_sq.sqrt().max(1e-12),
            cos_loss,
            ..Residuals::default()
        }
    }
}

fn finite(x: f64) -> Result<f64, VerifyError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(VerifyError::NonFinite)
    }
}

fn bf16(data: &[u8], i: usize) -> f64 {
    f32::from_le_bytes([0, 0, data[2 * i], data[2 * i + 1]]) as f64
}

// IEEE binary16 and E4M3FN (bias 7, max finite 448, NaN = ±0x7f).
fn mini_float(bits: u16, sign: u16, mantissa_bits: u32, bias: i32) -> f64 {
    let magnitude = bits & (sign - 1);
    let exp = i32::from(magnitude >> mantissa_bits);
    let unit = 1 << mantissa_bits;
    let mantissa = (magnitude & (unit - 1)) + if exp == 0 { 0 } else { unit };
    let abs = f64::from(mantissa) * 2f64.powi(exp.max(1) - bias - mantissa_bits as i32);
    if bits & sign != 0 {
        -abs
    } else {
        abs
    }
}

/// PU01 padded B32 blocks use a trailing LE BF16 scale array. Int4 is
/// low-nibble first, signed two's complement. Padding is not a logical element.
fn values(
    t: &TensorCut,
) -> Result<impl Iterator<Item = Result<f64, VerifyError>> + '_, VerifyError> {
    let desc = t.descriptor().map_err(|_| VerifyError::InvalidTensor)?;
    let (data, scales) = t.data.split_at(desc.data_bytes as usize);
    let n = t.shape.iter().product::<u32>() as usize;
    Ok((0..n).map(move |i| {
        use DType::*;
        let value = match t.dtype {
            FP32 => f32::from_le_bytes(data.as_chunks::<4>().0[i]) as f64,
            BF16 => bf16(data, i),
            FP16 => {
                let bits = u16::from_le_bytes([data[i * 2], data[i * 2 + 1]]);
                if bits & 0x7c00 == 0x7c00 {
                    return Err(VerifyError::NonFinite);
                }
                mini_float(bits, 0x8000, 10, 15)
            }
            Int8B32 | Int4B32 | Fp8B32 => {
                let scale = finite(bf16(scales, i / 32))?;
                if scale < 0.0 {
                    return Err(VerifyError::InvalidTensor);
                }
                let code = match t.dtype {
                    Int8B32 => (data[i] as i8) as f64,
                    Int4B32 => {
                        let byte = data[i / 2];
                        let high = if i % 2 == 0 { byte << 4 } else { byte };
                        ((high as i8) >> 4) as f64
                    }
                    _ => {
                        if data[i] & 0x7f == 0x7f {
                            return Err(VerifyError::NonFinite);
                        }
                        mini_float(data[i].into(), 0x80, 3, 7)
                    }
                };
                code * scale
            }
            _ => return Err(VerifyError::InvalidTensor),
        };
        finite(value)
    }))
}

pub(crate) fn check_finite(t: &TensorCut) -> Result<(), VerifyError> {
    values(t)?.try_for_each(|v| v.map(drop))
}

pub(crate) fn compare(a: &TensorCut, b: &TensorCut) -> Result<Residuals, VerifyError> {
    let mut norms = Norms::default();
    for (x, y) in values(a)?.zip(values(b)?) {
        norms.add(x?, y?);
    }
    Ok(norms.finish())
}

pub(crate) fn sketch_distance(a: &[f32; 64], b: &[f32; 64]) -> Result<f64, VerifyError> {
    let mut norms = Norms::default();
    for (&x, &y) in a.iter().zip(b) {
        norms.add(finite(x.into())?, finite(y.into())?);
    }
    Ok(norms.finish().rel_l2)
}

// Dense logits use the first 32 ranks (or the entire vocabulary if smaller).
// Sparse logits already carry K. Count a match only at the same rank, a lower
// bound on set overlap. Ties always favor the smaller token ID.
const DENSE_RANKS: usize = 32;

#[derive(Default)]
struct Ranking(Vec<(f64, u32)>);

impl Ranking {
    fn push(&mut self, score: f64, token: u32) {
        if self.0.len() == DENSE_RANKS && score <= self.0[DENSE_RANKS - 1].0 {
            return;
        }
        let pos = self.0.partition_point(|&(s, _)| s >= score);
        self.0.insert(pos, (score, token));
        self.0.truncate(DENSE_RANKS);
    }
}

fn dense(a: &TensorCut, b: &TensorCut) -> Result<Residuals, VerifyError> {
    let width = a.shape[2] as usize;
    let mut norms = Norms::default();
    let mut rank_loss = 0.0f64;
    let (mut left, mut right) = (Ranking::default(), Ranking::default());
    for (i, (x, y)) in values(a)?.zip(values(b)?).enumerate() {
        let (x, y) = (x?, y?);
        norms.add(x, y);
        let id = i % width;
        left.push(x, id as u32);
        right.push(y, id as u32);
        if id + 1 == width {
            let wrong = left
                .0
                .iter()
                .zip(&right.0)
                .filter(|(x, y)| x.1 != y.1)
                .count();
            rank_loss = rank_loss.max(wrong as f64 / left.0.len() as f64);
            left.0.clear();
            right.0.clear();
        }
    }
    Ok(Residuals {
        rank_loss,
        ..norms.finish()
    })
}

/// Sparse rows can arrive in any order. Sort offsets, not expanded logits.
/// Each scratch offset costs one int32 index. Scores are finite here.
struct SparseRow<'a> {
    ids: &'a [[u8; 4]],
    scores: &'a TensorCut,
    start: usize,
}

impl SparseRow<'_> {
    fn id(&self, i: u32) -> u32 {
        u32::from_le_bytes(self.ids[i as usize])
    }

    fn score(&self, i: u32) -> f64 {
        let pos = self.start + i as usize;
        match self.scores.dtype {
            DType::BF16 => bf16(&self.scores.data, pos),
            _ => f32::from_le_bytes(self.scores.data.as_chunks::<4>().0[pos]) as f64,
        }
    }

    fn rank(&self, order: &mut [u32]) {
        order.sort_unstable_by(|&i, &j| {
            let (a, b) = (self.score(i), self.score(j));
            if a == b {
                self.id(i).cmp(&self.id(j))
            } else {
                b.total_cmp(&a)
            }
        });
    }

    fn by_id(&self, order: &mut [u32]) -> Result<(), VerifyError> {
        order.sort_unstable_by_key(|&i| self.id(i));
        if order.windows(2).any(|w| self.id(w[0]) == self.id(w[1])) {
            return Err(VerifyError::InvalidTensor);
        }
        Ok(())
    }
}

// Compare shared tokens by identity, not just by sorted value: swapping two
// high logits must not evade L_inf even if the rank budget permits two misses.
// Reuse the consumed portion of each offset array for the unmatched tails.
fn sparse_row(a: SparseRow, b: SparseRow, norms: &mut Norms) -> Result<f64, VerifyError> {
    let k = a.ids.len();
    let mut left: Vec<_> = (0..k as u32).collect();
    let mut right = left.clone();
    a.rank(&mut left);
    b.rank(&mut right);
    let wrong = left
        .iter()
        .zip(&right)
        .filter(|&(&i, &j)| a.id(i) != b.id(j))
        .count();
    a.by_id(&mut left)?;
    b.by_id(&mut right)?;
    let (mut i, mut j, mut shared) = (0, 0, 0);
    while i < k && j < k {
        let (x, y) = (left[i], right[j]);
        match a.id(x).cmp(&b.id(y)) {
            std::cmp::Ordering::Equal => {
                norms.add(a.score(x), b.score(y));
                shared += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => {
                left[i - shared] = x;
                i += 1;
            }
            std::cmp::Ordering::Greater => {
                right[j - shared] = y;
                j += 1;
            }
        }
    }
    left.copy_within(i.., i - shared);
    right.copy_within(j.., j - shared);
    let (left, right) = (&mut left[..k - shared], &mut right[..k - shared]);
    a.rank(left);
    b.rank(right);
    for (&x, &y) in left.iter().zip(right.iter()) {
        norms.add(a.score(x), b.score(y));
    }
    Ok(wrong as f64 / k as f64)
}

pub(crate) fn logits(a: &LogitsOut, b: &LogitsOut) -> Result<Residuals, VerifyError> {
    use LogitsOut::*;
    match (a, b) {
        (Dense(a), Dense(b)) => dense(a, b),
        (
            TopK {
                indices: ai,
                values: a,
            },
            TopK {
                indices: bi,
                values: b,
            },
        ) => {
            check_finite(a)?;
            check_finite(b)?;
            let k = a.shape[2] as usize;
            let mut norms = Norms::default();
            let mut rank_loss = 0.0f64;
            let left = ai.data.as_chunks::<4>().0.chunks_exact(k);
            let right = bi.data.as_chunks::<4>().0.chunks_exact(k);
            for (row, (x, y)) in left.zip(right).enumerate() {
                let start = row * k;
                let loss = sparse_row(
                    SparseRow {
                        ids: x,
                        scores: a,
                        start,
                    },
                    SparseRow {
                        ids: y,
                        scores: b,
                        start,
                    },
                    &mut norms,
                )?;
                rank_loss = rank_loss.max(loss);
            }
            Ok(Residuals {
                rank_loss,
                ..norms.finish()
            })
        }
        _ => Err(VerifyError::Mismatch(MismatchKind::TensorLayoutMismatch)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DType::*;

    fn decode(dtype: DType, n: u32, data: Vec<u8>) -> Result<Vec<f64>, VerifyError> {
        let t = TensorCut {
            dtype,
            shape: vec![n],
            data,
        };
        let mut iter = values(&t)?;
        iter.by_ref().collect()
    }

    #[test]
    fn binary16_and_bfloat16_subnormals_signs_and_poison() {
        let data = [0x3c00u16, 0xc000, 0x0001, 0x7bff]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        assert_eq!(
            decode(FP16, 4, data).unwrap(),
            [1., -2., 2f64.powi(-24), 65504.]
        );
        assert_eq!(
            decode(BF16, 2, vec![0x80, 0x3f, 0x80, 0xbf]).unwrap(),
            [1., -1.]
        );
        for (dtype, high) in [(FP16, 0x7c), (BF16, 0xff)] {
            for low in [0, 1] {
                assert_eq!(
                    decode(
                        dtype,
                        1,
                        vec![low | if dtype == BF16 { 128 } else { 0 }, high]
                    ),
                    Err(VerifyError::NonFinite)
                );
            }
        }
    }

    #[test]
    fn signed_blocks_use_trailing_scales_and_ignore_padding() {
        let mut bytes = vec![0xff; 64];
        bytes[32] = 128;
        bytes.extend([0, 0x3f, 0, 0x40]); // 0.5, 2.0
        let v = decode(Int8B32, 33, bytes.clone()).unwrap();
        assert_eq!(&v[..32], &[-0.5; 32]);
        assert_eq!(v[32], -256.);
        bytes[65] = 0xff;
        bytes[64] = 0x80;
        assert_eq!(decode(Int8B32, 33, bytes), Err(VerifyError::NonFinite));
        let mut packed = vec![0; 16];
        packed[..2].copy_from_slice(&[0x87, 0x5f]);
        packed.extend([0, 0x3f]);
        assert_eq!(decode(Int4B32, 3, packed).unwrap(), [3.5, -4., -0.5]);
    }

    #[test]
    fn e4m3fn_extremes_and_scale_validation() {
        let mut bytes = vec![0; 32];
        bytes[..4].copy_from_slice(&[1, 0xb8, 0x7e, 0xff]);
        bytes.extend([0, 0x40]);
        assert_eq!(
            decode(Fp8B32, 3, bytes.clone()).unwrap(),
            [2f64.powi(-8), -2., 896.]
        );
        assert_eq!(
            decode(Fp8B32, 4, bytes.clone()),
            Err(VerifyError::NonFinite)
        );
        bytes[33] = 0xc0;
        assert_eq!(
            decode(Fp8B32, 3, bytes.clone()),
            Err(VerifyError::InvalidTensor)
        );
        bytes.pop();
        assert_eq!(decode(Fp8B32, 3, bytes), Err(VerifyError::InvalidTensor));
    }

    #[test]
    fn residuals_use_reference_norm_and_zero_floor() {
        let mut n = Norms::default();
        assert_eq!(Norms::default().finish().cos_loss, 0.);
        n.add(0., 3.);
        n.add(0., 4.);
        let r = n.finish();
        assert_eq!((r.abs, r.rel_l2, r.cos_loss), (4., 1., 1.));
        let mut n = Norms::default();
        n.add(1., 0.);
        assert_eq!(n.finish().rel_l2, 1e12);
        let mut n = Norms::default();
        n.add(-1., 1.);
        assert_eq!(n.finish().cos_loss, 2.);
    }

    fn sparse(ids: &[u32], scores: &[f32]) -> LogitsOut {
        let shape = vec![1, 1, ids.len() as u32];
        LogitsOut::TopK {
            indices: TensorCut {
                dtype: Int32,
                shape: shape.clone(),
                data: ids.iter().flat_map(|x| x.to_le_bytes()).collect(),
            },
            values: TensorCut {
                dtype: FP32,
                shape,
                data: scores.iter().flat_map(|x| x.to_le_bytes()).collect(),
            },
        }
    }

    #[test]
    fn sparse_overlap_matches_tokens_not_storage_positions() {
        let a = sparse(&[5, 3, 7, 2], &[9., 4., 2., 1.]);
        let permuted = sparse(&[7, 2, 3, 5], &[2., 1., 4., 9.]);
        let r = logits(&a, &permuted).unwrap();
        assert_eq!((r.abs, r.rank_loss), (0., 0.));
        let swapped = sparse(&[5, 3, 7, 2], &[4., 9., 2., 1.]);
        let r = logits(&a, &swapped).unwrap();
        assert_eq!((r.abs, r.rank_loss), (5., 0.5));
        let partial = sparse(&[5, 1, 9, 2], &[9., 4., 2., 1.]);
        let r = logits(&a, &partial).unwrap();
        assert_eq!((r.abs, r.rank_loss), (0., 0.5));
        let duplicate = sparse(&[5, 5, 7, 2], &[9., 4., 2., 1.]);
        assert!(matches!(
            logits(&a, &duplicate),
            Err(VerifyError::InvalidTensor)
        ));
    }
}

//! A cut starts with a presence byte and a 32-byte KV anchor. Bits 0 through 4
//! select expert IDs, router weights, draft mask, dense logits and TopK logits,
//! respectively. The logits bits are mutually exclusive. Bits 5 through 7 are zero.
//! All 48-byte descriptors precede all data, both in field order (TopK indices first).
//! Tensor data is contiguous, row-major, little-endian. Block codecs use
//! padded 32-element blocks and a trailing array of LE BF16 scales.

use crate::{read_array, read_data, registry::TensorDescV1, ProtoError, MAX_LOGICAL_FRAME_BYTES};
use std::io::{Read, Take};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DType {
    BF16 = 1,
    FP32 = 2,
    Int32 = 3,
    Uint8 = 4,
    FP16 = 5,
    Int8B32 = 6,
    Int4B32 = 7,
    Fp8B32 = 8,
}

impl TryFrom<u8> for DType {
    type Error = ProtoError;

    fn try_from(tag: u8) -> Result<Self, ProtoError> {
        Ok(match tag {
            1 => Self::BF16,
            2 => Self::FP32,
            3 => Self::Int32,
            4 => Self::Uint8,
            5 => Self::FP16,
            6 => Self::Int8B32,
            7 => Self::Int4B32,
            8 => Self::Fp8B32,
            _ => return Err(ProtoError::InvalidDType),
        })
    }
}

impl DType {
    pub(crate) fn byte_counts(self, shape: &[u32]) -> Result<(u32, u32), ProtoError> {
        if !(1..=4).contains(&shape.len()) || shape.contains(&0) {
            return Err(ProtoError::InvalidShape);
        }
        let elements = shape
            .iter()
            .copied()
            .try_fold(1u32, u32::checked_mul)
            .ok_or(ProtoError::SizeOverflow)?;
        let (units, width, scale_width) = match self {
            Self::Uint8 => (elements, 1, 0),
            Self::BF16 | Self::FP16 => (elements, 2, 0),
            Self::FP32 | Self::Int32 => (elements, 4, 0),
            Self::Int8B32 | Self::Fp8B32 => (elements.div_ceil(32), 32, 2),
            Self::Int4B32 => (elements.div_ceil(32), 16, 2),
        };
        let data = units.checked_mul(width).ok_or(ProtoError::SizeOverflow)?;
        let scales = units
            .checked_mul(scale_width)
            .ok_or(ProtoError::SizeOverflow)?;
        let total = data.checked_add(scales).ok_or(ProtoError::SizeOverflow)?;
        if total as usize > MAX_LOGICAL_FRAME_BYTES {
            return Err(ProtoError::FrameTooLarge);
        }
        Ok((data, scales))
    }

    pub fn expected_bytes(self, shape: &[u32]) -> Result<usize, ProtoError> {
        let (data, scales) = self.byte_counts(shape)?;
        Ok((data + scales) as usize)
    }
}

#[derive(PartialEq, Eq)]
pub struct TensorCut {
    pub dtype: DType,
    pub shape: Vec<u32>,
    pub data: Vec<u8>,
}

impl TensorCut {
    pub fn descriptor(&self) -> Result<TensorDescV1, ProtoError> {
        let desc = TensorDescV1::new(self.dtype, &self.shape)?;
        if self.data.len() != (desc.data_bytes + desc.scale_bytes) as usize {
            return Err(ProtoError::LengthMismatch);
        }
        Ok(desc)
    }
}

#[derive(PartialEq, Eq)]
pub enum LogitsOut<T = TensorCut> {
    Dense(T),
    TopK { indices: T, values: T },
}

/// The same layout is used for stack-only descriptors and materialized tensors.
#[derive(PartialEq, Eq)]
pub struct Cut<T = TensorCut> {
    pub hidden_states: T,
    pub position_ids: T,
    pub moe_expert_ids: Option<T>,
    pub moe_router_weights: Option<T>,
    pub draft_mask: Option<T>,
    pub kv_anchor: [u8; 32],
    pub logits_out: Option<LogitsOut<T>>,
}

const EXPERTS: u8 = 1;
const WEIGHTS: u8 = 2;
const MASK: u8 = 4;
const DENSE: u8 = 8;
const TOP_K: u8 = 16;

impl<T> Cut<T> {
    // A single traversal fixes the order for both descriptors and data.
    fn try_map<U>(
        &self,
        mut f: impl FnMut(&T) -> Result<U, ProtoError>,
    ) -> Result<Cut<U>, ProtoError> {
        Ok(Cut {
            hidden_states: f(&self.hidden_states)?,
            position_ids: f(&self.position_ids)?,
            moe_expert_ids: self.moe_expert_ids.as_ref().map(&mut f).transpose()?,
            moe_router_weights: self.moe_router_weights.as_ref().map(&mut f).transpose()?,
            draft_mask: self.draft_mask.as_ref().map(&mut f).transpose()?,
            kv_anchor: self.kv_anchor,
            logits_out: match &self.logits_out {
                None => None,
                Some(LogitsOut::Dense(t)) => Some(LogitsOut::Dense(f(t)?)),
                Some(LogitsOut::TopK { indices, values }) => Some(LogitsOut::TopK {
                    indices: f(indices)?,
                    values: f(values)?,
                }),
            },
        })
    }
}

impl Cut<TensorDescV1> {
    fn read(reader: &mut impl Read) -> Result<Self, ProtoError> {
        let [flags] = read_array(reader)?;
        if flags & !(EXPERTS | WEIGHTS | MASK | DENSE | TOP_K) != 0 {
            return Err(ProtoError::InvalidFlags);
        }
        let kv_anchor = read_array(reader)?;
        let mut next = || TensorDescV1::decode(&read_array::<{ TensorDescV1::SIZE }>(reader)?);
        Ok(Self {
            hidden_states: next()?,
            position_ids: next()?,
            moe_expert_ids: (flags & EXPERTS != 0).then(&mut next).transpose()?,
            moe_router_weights: (flags & WEIGHTS != 0).then(&mut next).transpose()?,
            draft_mask: (flags & MASK != 0).then(&mut next).transpose()?,
            kv_anchor,
            logits_out: match flags & (DENSE | TOP_K) {
                0 => None,
                DENSE => Some(LogitsOut::Dense(next()?)),
                TOP_K => Some(LogitsOut::TopK {
                    indices: next()?,
                    values: next()?,
                }),
                _ => return Err(ProtoError::InvalidFlags),
            },
        })
    }

    fn flags(&self) -> u8 {
        let mut flags = match self.logits_out {
            None => 0,
            Some(LogitsOut::Dense(_)) => DENSE,
            Some(LogitsOut::TopK { .. }) => TOP_K,
        };
        if self.moe_expert_ids.is_some() {
            flags |= EXPERTS;
        }
        if self.moe_router_weights.is_some() {
            flags |= WEIGHTS;
        }
        if self.draft_mask.is_some() {
            flags |= MASK;
        }
        flags
    }

    // Only called on descriptors checked by TensorDescV1::new or ::decode.
    fn validate_schema(&self) -> Result<(), ProtoError> {
        use DType::*;
        let hidden = &self.hidden_states;
        let batch = &hidden.dims[..1];
        let tokens = &hidden.dims[..2];
        let check = |t: &TensorDescV1, types: &[DType], rank: u8, prefix: &[u32]| {
            if !types.contains(&t.dtype) {
                return Err(ProtoError::InvalidDType);
            }
            if t.rank != rank || !t.dims.starts_with(prefix) {
                return Err(ProtoError::InvalidShape);
            }
            Ok(())
        };
        check(hidden, &[BF16, FP32, Int8B32, Int4B32, Fp8B32], 3, &[])?;
        check(&self.position_ids, &[Int32], 2, tokens)?;
        if let Some(ids) = &self.moe_expert_ids {
            check(ids, &[Int32], 3, tokens)?;
        }
        if let Some(weights) = &self.moe_router_weights {
            let ids = self
                .moe_expert_ids
                .as_ref()
                .ok_or(ProtoError::InvalidShape)?;
            check(weights, &[FP32], 3, &ids.dims)?;
        }
        if let Some(mask) = &self.draft_mask {
            check(mask, &[Uint8, Int32], 2, batch)?;
        }
        match &self.logits_out {
            None => Ok(()),
            Some(LogitsOut::Dense(t)) => check(t, &[FP32, BF16], 3, batch),
            Some(LogitsOut::TopK { indices, values }) => {
                check(indices, &[Int32], 3, batch)?;
                check(values, &[FP32, BF16], 3, &indices.dims)
            }
        }
    }
}

impl Cut {
    pub(crate) fn append_to(&self, out: &mut Vec<u8>, max_len: usize) -> Result<(), ProtoError> {
        let layout = self.try_map(TensorCut::descriptor)?;
        layout.validate_schema()?;
        out.push(layout.flags());
        out.extend_from_slice(&layout.kv_anchor);
        let mut data_len = 0;
        layout.try_map(|desc| {
            out.extend_from_slice(&desc.encode()?);
            data_len += (desc.data_bytes + desc.scale_bytes) as usize;
            Ok(())
        })?;
        if out.len() + data_len > max_len {
            return Err(ProtoError::FrameTooLarge);
        }
        out.try_reserve_exact(data_len)
            .map_err(|_| ProtoError::AllocationFailed)?;
        self.try_map(|tensor| {
            out.extend_from_slice(&tensor.data);
            Ok(())
        })?;
        Ok(())
    }

    pub(crate) fn read_from(reader: &mut Take<impl Read>) -> Result<Self, ProtoError> {
        let layout = Cut::<TensorDescV1>::read(reader)?;
        layout.validate_schema()?;
        let mut data_len = 0u64;
        layout.try_map(|desc| {
            data_len += u64::from(desc.data_bytes + desc.scale_bytes);
            Ok(())
        })?;
        if reader.limit() != data_len {
            return Err(ProtoError::LengthMismatch);
        }
        layout.try_map(|desc| {
            let size = (desc.data_bytes + desc.scale_bytes) as usize;
            Ok(TensorCut {
                dtype: desc.dtype,
                data: read_data(reader, size)?,
                shape: desc.dims[..usize::from(desc.rank)].to_vec(),
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use DType::*;

    #[test]
    fn sizes_include_padded_blocks_and_scales() {
        for (dtype, bytes) in [(BF16, 2), (FP32, 4), (Int32, 4), (Uint8, 1), (FP16, 2)] {
            assert_eq!(dtype.expected_bytes(&[2, 3, 4, 5]), Ok(120 * bytes));
        }
        for (dtype, bytes) in [(Int8B32, 34), (Fp8B32, 34), (Int4B32, 18)] {
            assert_eq!(dtype.expected_bytes(&[1]), Ok(bytes));
            assert_eq!(dtype.expected_bytes(&[2, 16]), Ok(bytes));
            assert_eq!(dtype.expected_bytes(&[33]), Ok(2 * bytes));
        }
    }

    #[test]
    fn reject_bad_ranks_and_overflow_before_calculating_lengths() {
        for dims in [&[][..], &[1, 0], &[1; 5]] {
            assert_eq!(BF16.expected_bytes(dims), Err(ProtoError::InvalidShape));
        }
        assert_eq!(
            Uint8.expected_bytes(&[65536; 3]),
            Err(ProtoError::SizeOverflow)
        );
        assert_eq!(
            FP32.expected_bytes(&[u32::MAX]),
            Err(ProtoError::SizeOverflow)
        );
        assert_eq!(
            Int8B32.expected_bytes(&[u32::MAX - 31]),
            Err(ProtoError::SizeOverflow)
        );
    }
}

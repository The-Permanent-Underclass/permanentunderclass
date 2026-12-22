//! Fixed-width V1 records. Fields appear in wire order, with no ABI padding.
//! CRC-protected records end with LE CRC32C of all preceding bytes. CRC is
//! an integrity check for framing, not a replacement for TLS authentication.

use crate::{exact, read_array, tor_cell::TOR_MAX_FLOW_CHUNK_CELLS, DType, ProtoError};
use crc32c::crc32c;

pub const MAX_KV_SNAPSHOT_BYTES: usize = 67_108_864;
pub const ERR_CREDIT_NAMESPACE: u16 = 0x11;

/// Use the domain as the BLAKE3 derive-key context, not a variable-length prefix.
pub fn domain_hash(domain: &str, canonical_bytes: &[u8]) -> [u8; 32] {
    blake3::derive_key(domain, canonical_bytes)
}

fn seal(bytes: &mut [u8]) {
    let (body, tag) = bytes.split_at_mut(bytes.len() - 4);
    tag.copy_from_slice(&crc32c(body).to_le_bytes());
}

fn verified<const N: usize>(bytes: &[u8]) -> Result<&[u8], ProtoError> {
    let (body, tag) = exact::<N>(bytes)?.split_at(N - 4);
    if tag != crc32c(body).to_le_bytes() {
        return Err(ProtoError::BadCrc);
    }
    Ok(body)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct PiggybackCtrlV1 {
    pub accepted_len: u8,
    pub ctrl_flags: u8,
    pub tft_epoch: u16,
    pub tft_credit_delta_st_i32: i32,
    pub commitment_root_hi64: u64,
}

impl PiggybackCtrlV1 {
    pub const SIZE: usize = 16;

    fn validate(&self) -> Result<(), ProtoError> {
        if self.ctrl_flags & 0x02 != 0 {
            return Err(ProtoError::CreditNamespaceViolation);
        }
        if self.ctrl_flags & 0xfc != 0
            || (self.ctrl_flags & 1 == 0 && self.tft_credit_delta_st_i32 != 0)
        {
            return Err(ProtoError::InvalidFlags);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; Self::SIZE], ProtoError> {
        self.validate()?;
        let mut b = [0; Self::SIZE];
        b[0] = self.accepted_len;
        b[1] = self.ctrl_flags;
        b[2..4].copy_from_slice(&self.tft_epoch.to_le_bytes());
        b[4..8].copy_from_slice(&self.tft_credit_delta_st_i32.to_le_bytes());
        b[8..].copy_from_slice(&self.commitment_root_hi64.to_le_bytes());
        Ok(b)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = exact::<{ Self::SIZE }>(bytes)?.as_slice();
        let [accepted_len, ctrl_flags] = read_array(&mut src)?;
        let ctrl = Self {
            accepted_len,
            ctrl_flags,
            tft_epoch: u16::from_le_bytes(read_array(&mut src)?),
            tft_credit_delta_st_i32: i32::from_le_bytes(read_array(&mut src)?),
            commitment_root_hi64: u64::from_le_bytes(read_array(&mut src)?),
        };
        ctrl.validate()?;
        Ok(ctrl)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FlowCreditV1 {
    pub session_nonce: [u8; 16],
    pub stream_id: u64,
    pub credit_seq: u64,
    pub granted_bytes: u64,
    pub granted_cells: u32,
}

impl FlowCreditV1 {
    pub const SIZE: usize = 48;

    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut b = [0; Self::SIZE];
        b[..16].copy_from_slice(&self.session_nonce);
        b[16..24].copy_from_slice(&self.stream_id.to_le_bytes());
        b[24..32].copy_from_slice(&self.credit_seq.to_le_bytes());
        b[32..40].copy_from_slice(&self.granted_bytes.to_le_bytes());
        b[40..44].copy_from_slice(&self.granted_cells.to_le_bytes());
        seal(&mut b);
        b
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = verified::<{ Self::SIZE }>(bytes)?;
        Ok(Self {
            session_nonce: read_array(&mut src)?,
            stream_id: u64::from_le_bytes(read_array(&mut src)?),
            credit_seq: u64::from_le_bytes(read_array(&mut src)?),
            granted_bytes: u64::from_le_bytes(read_array(&mut src)?),
            granted_cells: u32::from_le_bytes(read_array(&mut src)?),
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct FlowChunkHeaderV1 {
    pub stream_id: u64,
    pub chunk_seq: u16,
    pub chunk_cells: u16,
}

impl FlowChunkHeaderV1 {
    pub const SIZE: usize = 16;

    fn validate(&self) -> Result<(), ProtoError> {
        if !(1..=TOR_MAX_FLOW_CHUNK_CELLS).contains(&usize::from(self.chunk_cells)) {
            return Err(ProtoError::InvalidChunkCells);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; Self::SIZE], ProtoError> {
        self.validate()?;
        let mut b = [0; Self::SIZE];
        b[..8].copy_from_slice(&self.stream_id.to_le_bytes());
        b[8..10].copy_from_slice(&self.chunk_seq.to_le_bytes());
        b[10..12].copy_from_slice(&self.chunk_cells.to_le_bytes());
        seal(&mut b);
        Ok(b)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = verified::<{ Self::SIZE }>(bytes)?;
        let header = Self {
            stream_id: u64::from_le_bytes(read_array(&mut src)?),
            chunk_seq: u16::from_le_bytes(read_array(&mut src)?),
            chunk_cells: u16::from_le_bytes(read_array(&mut src)?),
        };
        header.validate()?;
        Ok(header)
    }
}

/// Dtype and rank, two zero bytes, four LE dimensions (unused axes zero),
/// 16 reserved zero bytes, data and scale lengths, then CRC32C. Data length
/// includes block padding but excludes scales.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TensorDescV1 {
    pub dtype: DType,
    pub rank: u8,
    pub dims: [u32; 4],
    pub data_bytes: u32,
    pub scale_bytes: u32,
}

impl TensorDescV1 {
    pub const SIZE: usize = 48;

    pub fn new(dtype: DType, shape: &[u32]) -> Result<Self, ProtoError> {
        let (data_bytes, scale_bytes) = dtype.byte_counts(shape)?;
        let mut dims = [0; 4];
        dims[..shape.len()].copy_from_slice(shape);
        Ok(Self {
            dtype,
            rank: shape.len() as u8,
            dims,
            data_bytes,
            scale_bytes,
        })
    }

    fn validate(&self) -> Result<(), ProtoError> {
        let shape = self
            .dims
            .get(..usize::from(self.rank))
            .ok_or(ProtoError::InvalidShape)?;
        let expected = Self::new(self.dtype, shape)?;
        if self.dims != expected.dims {
            return Err(ProtoError::InvalidShape);
        }
        if *self != expected {
            return Err(ProtoError::LengthMismatch);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; Self::SIZE], ProtoError> {
        self.validate()?;
        let mut b = [0; Self::SIZE];
        b[0] = self.dtype as u8;
        b[1] = self.rank;
        for (slot, dim) in b[4..20].as_chunks_mut::<4>().0.iter_mut().zip(self.dims) {
            slot.copy_from_slice(&dim.to_le_bytes());
        }
        b[36..40].copy_from_slice(&self.data_bytes.to_le_bytes());
        b[40..44].copy_from_slice(&self.scale_bytes.to_le_bytes());
        seal(&mut b);
        Ok(b)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = verified::<{ Self::SIZE }>(bytes)?;
        let [dtype, rank, r0, r1] = read_array(&mut src)?;
        let mut dims = [0; 4];
        for d in &mut dims {
            *d = u32::from_le_bytes(read_array(&mut src)?);
        }
        if read_array::<16>(&mut src)? != [0; 16] || r0 != 0 || r1 != 0 {
            return Err(ProtoError::InvalidFlags);
        }
        let desc = Self {
            dtype: dtype.try_into()?,
            rank,
            dims,
            data_bytes: u32::from_le_bytes(read_array(&mut src)?),
            scale_bytes: u32::from_le_bytes(read_array(&mut src)?),
        };
        desc.validate()?;
        Ok(desc)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct OpParamsV1 {
    pub session_nonce: [u8; 16],
    pub attempt_id: u64,
    pub generation: u32,
    pub eps_tol_id: [u8; 8],
    pub seq_pos: u32,
    pub max_tokens: u32,
    pub stage_id: u16,
    pub flags: u16,
    pub req_id: u64,
    pub deadline_unix_ms: u64,
}

impl OpParamsV1 {
    pub const SIZE: usize = 64;

    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut b = [0; Self::SIZE];
        b[..16].copy_from_slice(&self.session_nonce);
        b[16..24].copy_from_slice(&self.attempt_id.to_le_bytes());
        b[24..28].copy_from_slice(&self.generation.to_le_bytes());
        b[28..36].copy_from_slice(&self.eps_tol_id);
        b[36..40].copy_from_slice(&self.seq_pos.to_le_bytes());
        b[40..44].copy_from_slice(&self.max_tokens.to_le_bytes());
        b[44..46].copy_from_slice(&self.stage_id.to_le_bytes());
        b[46..48].copy_from_slice(&self.flags.to_le_bytes());
        b[48..56].copy_from_slice(&self.req_id.to_le_bytes());
        b[56..].copy_from_slice(&self.deadline_unix_ms.to_le_bytes());
        b
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = exact::<{ Self::SIZE }>(bytes)?.as_slice();
        Ok(Self {
            session_nonce: read_array(&mut src)?,
            attempt_id: u64::from_le_bytes(read_array(&mut src)?),
            generation: u32::from_le_bytes(read_array(&mut src)?),
            eps_tol_id: read_array(&mut src)?,
            seq_pos: u32::from_le_bytes(read_array(&mut src)?),
            max_tokens: u32::from_le_bytes(read_array(&mut src)?),
            stage_id: u16::from_le_bytes(read_array(&mut src)?),
            flags: u16::from_le_bytes(read_array(&mut src)?),
            req_id: u64::from_le_bytes(read_array(&mut src)?),
            deadline_unix_ms: u64::from_le_bytes(read_array(&mut src)?),
        })
    }
}

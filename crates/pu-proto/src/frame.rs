use crate::{
    exact, read_array, read_data, Cut, ProtoError, QuotaPermit, SessionMeta, SessionQuota,
};
use std::{io::Read, ops::Deref};

pub const MAGIC: [u8; 4] = *b"PU01";
pub const VERSION: u16 = 1;
pub const MAX_LOGICAL_FRAME_BYTES: usize = 67_108_864;
pub const MAX_CONTROL_FRAME_BYTES: usize = 4 * 1024;
pub const MAX_VERIFY_FRAME_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum MsgType {
    Hello = 1,
    ReserveKv = 2,
    ForwardReq = 3,
    ForwardResp = 4,
    VerifyReq = 5,
    VerifyResp = 6,
    Cancel = 7,
    TrainRound = 8,
    ShardFetch = 9,
    Error = 10,
}

impl TryFrom<u16> for MsgType {
    type Error = ProtoError;

    fn try_from(value: u16) -> Result<Self, ProtoError> {
        Ok(match value {
            1 => Self::Hello,
            2 => Self::ReserveKv,
            3 => Self::ForwardReq,
            4 => Self::ForwardResp,
            5 => Self::VerifyReq,
            6 => Self::VerifyResp,
            7 => Self::Cancel,
            8 => Self::TrainRound,
            9 => Self::ShardFetch,
            10 => Self::Error,
            _ => return Err(ProtoError::UnknownMsgType),
        })
    }
}

impl MsgType {
    /// Payload cap, including session metadata and descriptors, excluding PU01 header.
    pub const fn max_frame_bytes(self) -> usize {
        match self {
            Self::Hello | Self::ReserveKv | Self::Cancel | Self::Error => MAX_CONTROL_FRAME_BYTES,
            Self::VerifyReq | Self::VerifyResp => MAX_VERIFY_FRAME_BYTES,
            Self::ForwardReq | Self::ForwardResp | Self::TrainRound | Self::ShardFetch => {
                MAX_LOGICAL_FRAME_BYTES
            }
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub struct FrameHeader {
    pub msg_type: MsgType,
    pub payload_len: u32,
}

impl FrameHeader {
    pub const SIZE: usize = 12;

    fn validate(&self) -> Result<(), ProtoError> {
        if self.payload_len as usize > self.msg_type.max_frame_bytes() {
            return Err(ProtoError::FrameTooLarge);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; Self::SIZE], ProtoError> {
        self.validate()?;
        let mut bytes = [0; Self::SIZE];
        bytes[..4].copy_from_slice(&MAGIC);
        bytes[4..6].copy_from_slice(&VERSION.to_le_bytes());
        bytes[6..8].copy_from_slice(&(self.msg_type as u16).to_le_bytes());
        bytes[8..].copy_from_slice(&self.payload_len.to_le_bytes());
        Ok(bytes)
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = exact::<{ Self::SIZE }>(bytes)?.as_slice();
        if read_array::<4>(&mut src)? != MAGIC {
            return Err(ProtoError::BadMagic);
        }
        if u16::from_le_bytes(read_array(&mut src)?) != VERSION {
            return Err(ProtoError::BadVersion);
        }
        let header = Self {
            msg_type: u16::from_le_bytes(read_array(&mut src)?).try_into()?,
            payload_len: u32::from_le_bytes(read_array(&mut src)?),
        };
        header.validate()?;
        Ok(header)
    }
}

/// Payload fields are encoded in declaration order. Session-scoped variants
/// always start with exactly one SessionMeta; there is no optional metadata tag.
#[derive(PartialEq, Eq)]
pub enum Frame {
    Hello {
        nonce: [u8; 16],
    },
    ReserveKv {
        meta: SessionMeta,
        max_tokens: u32,
    },
    ForwardReq {
        meta: SessionMeta,
        cut: Cut,
    },
    ForwardResp {
        meta: SessionMeta,
        cut: Cut,
    },
    VerifyReq {
        meta: SessionMeta,
        cut: Cut,
    },
    VerifyResp {
        meta: SessionMeta,
        cut: Cut,
    },
    Cancel {
        meta: SessionMeta,
    },
    TrainRound {
        meta: SessionMeta,
        parent_checkpoint_digest: [u8; 32],
        data_manifest_digest: [u8; 32],
        round_id: u64,
        hyperparams_digest: [u8; 32],
    },
    /// Empty data requests a chunk; a response carries a u32 length followed by
    /// shard bytes. The shard store verifies the digest before admitting data.
    ShardFetch {
        shard_digest: [u8; 32],
        offset: u64,
        data: Vec<u8>,
    },
    Error {
        code: u16,
    },
}

/// Keeps the full reservation until the decoded frame and its buffers are dropped.
#[must_use]
pub struct ReceivedFrame<'a> {
    frame: Frame,
    _permit: QuotaPermit<'a>,
}

impl Deref for ReceivedFrame<'_> {
    type Target = Frame;

    fn deref(&self) -> &Frame {
        &self.frame
    }
}

impl Frame {
    pub fn msg_type(&self) -> MsgType {
        match self {
            Self::Hello { .. } => MsgType::Hello,
            Self::ReserveKv { .. } => MsgType::ReserveKv,
            Self::ForwardReq { .. } => MsgType::ForwardReq,
            Self::ForwardResp { .. } => MsgType::ForwardResp,
            Self::VerifyReq { .. } => MsgType::VerifyReq,
            Self::VerifyResp { .. } => MsgType::VerifyResp,
            Self::Cancel { .. } => MsgType::Cancel,
            Self::TrainRound { .. } => MsgType::TrainRound,
            Self::ShardFetch { .. } => MsgType::ShardFetch,
            Self::Error { .. } => MsgType::Error,
        }
    }

    pub fn session_meta(&self) -> Option<&SessionMeta> {
        match self {
            Self::ReserveKv { meta, .. }
            | Self::ForwardReq { meta, .. }
            | Self::ForwardResp { meta, .. }
            | Self::VerifyReq { meta, .. }
            | Self::VerifyResp { meta, .. }
            | Self::Cancel { meta }
            | Self::TrainRound { meta, .. } => Some(meta),
            Self::Hello { .. } | Self::ShardFetch { .. } | Self::Error { .. } => None,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>, ProtoError> {
        let msg_type = self.msg_type();
        let max_len = FrameHeader::SIZE + msg_type.max_frame_bytes();
        let mut out = vec![0; FrameHeader::SIZE];
        if let Some(meta) = self.session_meta() {
            out.extend_from_slice(&meta.encode());
        }
        match self {
            Self::Hello { nonce } => out.extend_from_slice(nonce),
            Self::ReserveKv { max_tokens, .. } => out.extend_from_slice(&max_tokens.to_le_bytes()),
            Self::ForwardReq { cut, .. }
            | Self::ForwardResp { cut, .. }
            | Self::VerifyReq { cut, .. }
            | Self::VerifyResp { cut, .. } => cut.append_to(&mut out, max_len)?,
            Self::Cancel { .. } => (),
            Self::TrainRound {
                parent_checkpoint_digest,
                data_manifest_digest,
                round_id,
                hyperparams_digest,
                ..
            } => {
                out.extend_from_slice(parent_checkpoint_digest);
                out.extend_from_slice(data_manifest_digest);
                out.extend_from_slice(&round_id.to_le_bytes());
                out.extend_from_slice(hyperparams_digest);
            }
            Self::ShardFetch {
                shard_digest,
                offset,
                data,
            } => {
                out.extend_from_slice(shard_digest);
                out.extend_from_slice(&offset.to_le_bytes());
                if data.len() > max_len - out.len() - 4 {
                    return Err(ProtoError::FrameTooLarge);
                }
                out.extend_from_slice(&(data.len() as u32).to_le_bytes());
                out.try_reserve_exact(data.len())
                    .map_err(|_| ProtoError::AllocationFailed)?;
                out.extend_from_slice(data);
            }
            Self::Error { code } => out.extend_from_slice(&code.to_le_bytes()),
        }
        let header = FrameHeader {
            msg_type,
            payload_len: (out.len() - FrameHeader::SIZE) as u32,
        };
        out[..FrameHeader::SIZE].copy_from_slice(&header.encode()?);
        Ok(out)
    }

    /// Decode exactly one frame, rejecting any suffix outside its declared length.
    pub fn decode<'a>(
        bytes: &[u8],
        quota: &'a SessionQuota,
    ) -> Result<ReceivedFrame<'a>, ProtoError> {
        let (prefix, payload) = bytes
            .split_at_checked(FrameHeader::SIZE)
            .ok_or(ProtoError::UnexpectedEof)?;
        let header = FrameHeader::decode(prefix)?;
        match payload.len().cmp(&(header.payload_len as usize)) {
            std::cmp::Ordering::Less => Err(ProtoError::UnexpectedEof),
            std::cmp::Ordering::Greater => Err(ProtoError::TrailingBytes),
            std::cmp::Ordering::Equal => Self::read_body(header, payload, quota),
        }
    }

    /// Read one frame without consuming any part of the next header. The reader
    /// must be discarded on failure; rejected bodies are not drained.
    pub fn read_from<'a>(
        reader: &mut impl Read,
        quota: &'a SessionQuota,
    ) -> Result<ReceivedFrame<'a>, ProtoError> {
        let header = FrameHeader::decode(&read_array::<{ FrameHeader::SIZE }>(reader)?)?;
        Self::read_body(header, reader, quota)
    }

    fn read_body<'a>(
        header: FrameHeader,
        reader: impl Read,
        quota: &'a SessionQuota,
    ) -> Result<ReceivedFrame<'a>, ProtoError> {
        let permit = quota.try_reserve(header.payload_len as usize)?;
        let mut body = reader.take(u64::from(header.payload_len));
        let mut meta = || SessionMeta::decode(&read_array::<{ SessionMeta::SIZE }>(&mut body)?);
        let frame = match header.msg_type {
            MsgType::Hello => Self::Hello {
                nonce: read_array(&mut body)?,
            },
            MsgType::ReserveKv => Self::ReserveKv {
                meta: meta()?,
                max_tokens: u32::from_le_bytes(read_array(&mut body)?),
            },
            MsgType::ForwardReq => Self::ForwardReq {
                meta: meta()?,
                cut: Cut::read_from(&mut body)?,
            },
            MsgType::ForwardResp => Self::ForwardResp {
                meta: meta()?,
                cut: Cut::read_from(&mut body)?,
            },
            MsgType::VerifyReq => Self::VerifyReq {
                meta: meta()?,
                cut: Cut::read_from(&mut body)?,
            },
            MsgType::VerifyResp => Self::VerifyResp {
                meta: meta()?,
                cut: Cut::read_from(&mut body)?,
            },
            MsgType::Cancel => Self::Cancel { meta: meta()? },
            MsgType::TrainRound => Self::TrainRound {
                meta: meta()?,
                parent_checkpoint_digest: read_array(&mut body)?,
                data_manifest_digest: read_array(&mut body)?,
                round_id: u64::from_le_bytes(read_array(&mut body)?),
                hyperparams_digest: read_array(&mut body)?,
            },
            MsgType::ShardFetch => {
                let shard_digest = read_array(&mut body)?;
                let offset = u64::from_le_bytes(read_array(&mut body)?);
                let len = u32::from_le_bytes(read_array(&mut body)?);
                if u64::from(len) != body.limit() {
                    return Err(ProtoError::LengthMismatch);
                }
                Self::ShardFetch {
                    shard_digest,
                    offset,
                    data: read_data(&mut body, len as usize)?,
                }
            }
            MsgType::Error => Self::Error {
                code: u16::from_le_bytes(read_array(&mut body)?),
            },
        };
        if body.limit() != 0 {
            return Err(ProtoError::TrailingBytes);
        }
        Ok(ReceivedFrame {
            frame,
            _permit: permit,
        })
    }
}

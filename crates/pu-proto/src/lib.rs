//! PU01 wire codecs. Integers are little-endian; sizes are wire sizes, not Rust ABI sizes.
//! Use [`Frame::decode`] for one exact buffer or [`Frame::read_from`] for a stream.
//! Discard the stream on error. Before dispatch, check [`SessionMeta::validate_freshness`]
//! and match the stage and sequence position against the outstanding RPC.
//!
//! ```
//! use pu_proto::{Frame, SessionQuota};
//!
//! let quota = SessionQuota::new(4096);
//! let wire = Frame::Error { code: 1 }.encode()?;
//! let received = Frame::decode(&wire, &quota)?;
//! assert!(matches!(*received, Frame::Error { code: 1 }));
//! assert_eq!(quota.remaining_bytes(), 4094);
//! drop(received);
//! assert_eq!(quota.remaining_bytes(), 4096);
//! # Ok::<(), pu_proto::ProtoError>(())
//! ```
#![forbid(unsafe_code)]

mod frame;
pub mod registry;
mod session;
pub mod tensor;
pub mod tor_cell;

pub use frame::*;
pub use session::*;
pub use tensor::{Cut, DType, LogitsOut, TensorCut};

use std::io::{self, Read};
use thiserror::Error;

/// No peer-provided text, session identifiers or payload bytes in diagnostics.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProtoError {
    #[error("unexpected end of frame")]
    UnexpectedEof,
    #[error("stream error: {0}")]
    Io(io::ErrorKind),
    #[error("trailing bytes")]
    TrailingBytes,
    #[error("bad PU01 magic")]
    BadMagic,
    #[error("unsupported protocol version")]
    BadVersion,
    #[error("unknown message type")]
    UnknownMsgType,
    #[error("frame exceeds message limit")]
    FrameTooLarge,
    #[error("session quota exceeded")]
    QuotaExceeded,
    #[error("payload allocation failed")]
    AllocationFailed,
    #[error("session or attempt mismatch")]
    SessionMismatch,
    #[error("stale generation")]
    StaleGeneration,
    #[error("deadline expired")]
    Expired,
    #[error("invalid tensor dtype")]
    InvalidDType,
    #[error("invalid tensor shape")]
    InvalidShape,
    #[error("tensor size overflow")]
    SizeOverflow,
    #[error("inconsistent byte count")]
    LengthMismatch,
    #[error("invalid flags or reserved bits")]
    InvalidFlags,
    #[error("credit namespace violation (0x11)")]
    CreditNamespaceViolation,
    #[error("invalid flow chunk cell count")]
    InvalidChunkCells,
    #[error("CRC32C mismatch")]
    BadCrc,
}

impl From<io::Error> for ProtoError {
    fn from(err: io::Error) -> Self {
        match err.kind() {
            io::ErrorKind::UnexpectedEof => Self::UnexpectedEof,
            kind => Self::Io(kind),
        }
    }
}

fn read_array<const N: usize>(reader: &mut impl Read) -> Result<[u8; N], ProtoError> {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

fn exact<const N: usize>(bytes: &[u8]) -> Result<&[u8; N], ProtoError> {
    bytes.try_into().map_err(|_| {
        if bytes.len() < N {
            ProtoError::UnexpectedEof
        } else {
            ProtoError::TrailingBytes
        }
    })
}

/// Never allocate for bytes that have not started arriving. Grow geometrically
/// but cap capacity at the validated and quota-backed field length.
fn read_data(reader: &mut impl Read, len: usize) -> Result<Vec<u8>, ProtoError> {
    let mut chunk = [0; 16 * 1024];
    let mut data = Vec::new();
    while data.len() < len {
        let n = chunk.len().min(len - data.len());
        reader.read_exact(&mut chunk[..n])?;
        if data.capacity() - data.len() < n {
            let target = len.min((data.len() * 2).max(data.len() + n));
            data.try_reserve_exact(target - data.len())
                .map_err(|_| ProtoError::AllocationFailed)?;
        }
        data.extend_from_slice(&chunk[..n]);
    }
    Ok(data)
}

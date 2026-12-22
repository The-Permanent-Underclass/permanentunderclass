use crate::{exact, read_array, ProtoError};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Shared budget for in-flight payloads on all streams of one session.
#[derive(Debug)]
pub struct SessionQuota {
    remaining: AtomicUsize,
}

impl SessionQuota {
    pub const fn new(bytes: usize) -> Self {
        Self {
            remaining: AtomicUsize::new(bytes),
        }
    }

    pub fn remaining_bytes(&self) -> usize {
        self.remaining.load(Ordering::Relaxed)
    }

    pub fn try_reserve(&self, len: usize) -> Result<QuotaPermit<'_>, ProtoError> {
        // Only the count is shared. A permit never publishes the payload.
        self.remaining
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_sub(len))
            .map_err(|_| ProtoError::QuotaExceeded)?;
        Ok(QuotaPermit { quota: self, len })
    }
}

#[derive(Debug)]
#[must_use = "dropping the permit releases the reservation"]
pub struct QuotaPermit<'a> {
    quota: &'a SessionQuota,
    len: usize,
}

impl Drop for QuotaPermit<'_> {
    fn drop(&mut self) {
        self.quota.remaining.fetch_add(self.len, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SessionMeta {
    pub session_nonce: [u8; 16],
    pub attempt_id: u64,
    pub generation: u32,
    pub stage_id: u16,
    pub seq_pos: u32,
    pub deadline_ms: u64,
}

impl SessionMeta {
    pub const SIZE: usize = 42;

    pub fn encode(&self) -> [u8; Self::SIZE] {
        let mut bytes = [0; Self::SIZE];
        bytes[..16].copy_from_slice(&self.session_nonce);
        bytes[16..24].copy_from_slice(&self.attempt_id.to_le_bytes());
        bytes[24..28].copy_from_slice(&self.generation.to_le_bytes());
        bytes[28..30].copy_from_slice(&self.stage_id.to_le_bytes());
        bytes[30..34].copy_from_slice(&self.seq_pos.to_le_bytes());
        bytes[34..].copy_from_slice(&self.deadline_ms.to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, ProtoError> {
        let mut src = exact::<{ Self::SIZE }>(bytes)?.as_slice();
        Ok(Self {
            session_nonce: read_array(&mut src)?,
            attempt_id: u64::from_le_bytes(read_array(&mut src)?),
            generation: u32::from_le_bytes(read_array(&mut src)?),
            stage_id: u16::from_le_bytes(read_array(&mut src)?),
            seq_pos: u32::from_le_bytes(read_array(&mut src)?),
            deadline_ms: u64::from_le_bytes(read_array(&mut src)?),
        })
    }

    pub fn validate_freshness(
        &self,
        expected_nonce: &[u8; 16],
        expected_attempt: u64,
        min_generation: u32,
        now_ms: u64,
    ) -> Result<(), ProtoError> {
        if &self.session_nonce != expected_nonce || self.attempt_id != expected_attempt {
            return Err(ProtoError::SessionMismatch);
        }
        if self.generation < min_generation {
            return Err(ProtoError::StaleGeneration);
        }
        if now_ms >= self.deadline_ms {
            return Err(ProtoError::Expired);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reservations_are_atomic_and_reversible() {
        let quota = SessionQuota::new(100);
        let a = quota.try_reserve(75).unwrap();
        assert!(matches!(
            quota.try_reserve(26),
            Err(ProtoError::QuotaExceeded)
        ));
        let b = quota.try_reserve(25).unwrap();
        assert_eq!(quota.remaining_bytes(), 0);
        drop(a);
        assert_eq!(quota.remaining_bytes(), 75);
        drop(b);
        assert_eq!(quota.remaining_bytes(), 100);
    }

    #[test]
    fn s5_spliced_stale_and_expired() {
        let m = SessionMeta {
            session_nonce: [3; 16],
            attempt_id: 12,
            generation: 6,
            stage_id: 0x1234,
            seq_pos: 2,
            deadline_ms: 99,
        };
        assert_eq!(&m.encode()[28..34], &[0x34, 0x12, 2, 0, 0, 0]);
        assert_eq!(m.validate_freshness(&[3; 16], 12, 6, 98), Ok(()));
        assert_eq!(
            m.validate_freshness(&[4; 16], 12, 6, 98),
            Err(ProtoError::SessionMismatch)
        );
        assert_eq!(
            m.validate_freshness(&[3; 16], 11, 6, 98),
            Err(ProtoError::SessionMismatch)
        );
        assert_eq!(
            m.validate_freshness(&[3; 16], 12, 7, 98),
            Err(ProtoError::StaleGeneration)
        );
        assert_eq!(
            m.validate_freshness(&[3; 16], 12, 6, 99),
            Err(ProtoError::Expired)
        );
    }
}

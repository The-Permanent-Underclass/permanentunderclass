// pu-client cancels an entire route at one prefix length. On a partial
// row, the only reliable cursor is the next request on each ordered stream.
// Keep it here so it covers pu-client's internal replay and witness too.
use ::pu_net::{self as net, OnionV3Addr};
pub(super) use net::{FrameLimits, IsolationCred, NetError, PeerId, StreamRole};
use pu_proto::{Frame, ProtoError, ReceivedFrame, SessionMeta};
use std::sync::{
    atomic::{AtomicU8, Ordering::SeqCst},
    Arc,
};

// A paired RPC shares a watchdog. If one read stalls, interrupt that socket,
// not its idle partner: the latter can still receive a well-formed Cancel.
// After expiry no new operation may start under that watchdog.
const IDLE: u8 = 0;
const BUSY: u8 = 1;
const EXPIRED: u8 = 2;

pub(super) struct CancelHandle {
    socket: net::CancelHandle,
    state: Arc<AtomicU8>,
}

impl CancelHandle {
    pub(super) fn cancel(&self) {
        if self.state.swap(EXPIRED, SeqCst) == BUSY {
            self.socket.cancel();
        }
    }
}

fn io<T>(state: &AtomicU8, op: impl FnOnce() -> Result<T, NetError>) -> Result<T, NetError> {
    state
        .compare_exchange(IDLE, BUSY, SeqCst, SeqCst)
        .map_err(|_| NetError::Closed)?;
    let result = op();
    state
        .compare_exchange(BUSY, IDLE, SeqCst, SeqCst)
        .map_err(|_| NetError::Closed)?;
    result
}

#[cfg(test)]
#[test]
fn expired_rpc_cannot_start_more_io_or_accept_late_completion() {
    let state = AtomicU8::new(EXPIRED);
    assert_eq!(
        io::<()>(&state, || panic!("late I/O")),
        Err(NetError::Closed)
    );
    state.store(IDLE, SeqCst);
    let result = io(&state, || {
        assert_eq!(state.swap(EXPIRED, SeqCst), BUSY);
        Ok(())
    });
    assert_eq!(result, Err(NetError::Closed));
    assert_eq!(state.load(SeqCst), EXPIRED);
}

pub(crate) struct TorDialer(pub(super) net::TorDialer);

impl TorDialer {
    pub(super) fn dial_peer(
        &self,
        peer: &OnionV3Addr,
        pin: &[u8; 32],
        isolation: &IsolationCred,
        limits: FrameLimits,
    ) -> Result<FramedPeerStream, NetError> {
        Ok(FramedPeerStream {
            stream: self.0.dial_peer(peer, pin, isolation, limits)?,
            next: 0,
            state: Arc::new(AtomicU8::new(IDLE)),
        })
    }
}

pub(super) struct FramedPeerStream {
    stream: net::FramedPeerStream,
    next: u32,
    state: Arc<AtomicU8>,
}

impl FramedPeerStream {
    pub(super) fn cancel_handle(&self) -> Result<CancelHandle, NetError> {
        // bounded() joins its timer before the next RPC acquires a handle.
        let socket = self.stream.cancel_handle()?;
        self.state.store(IDLE, SeqCst);
        Ok(CancelHandle {
            socket,
            state: self.state.clone(),
        })
    }

    pub(super) fn read_frame(&mut self) -> Result<ReceivedFrame<'_>, NetError> {
        io(&self.state, || self.stream.read_frame())
    }

    pub(super) fn write_frame(&mut self, frame: &Frame) -> Result<(), NetError> {
        let cancel;
        let mut next = self.next;
        let frame = match frame {
            Frame::Cancel { meta } => {
                cancel = Frame::Cancel {
                    meta: SessionMeta {
                        seq_pos: self.next,
                        ..*meta
                    },
                };
                &cancel
            }
            Frame::ForwardReq { meta, .. } | Frame::VerifyReq { meta, .. } => {
                if meta.seq_pos != self.next {
                    return Err(ProtoError::SessionMismatch.into());
                }
                next = self.next.checked_add(1).ok_or(ProtoError::SizeOverflow)?;
                // One row per request, not per layer reply. Cancel is ordered
                // behind the entire row even if verification stops early.
                frame
            }
            _ => frame,
        };
        io(&self.state, || self.stream.write_frame(frame))?;
        self.next = next;
        Ok(())
    }
}

// pu-client cancels an entire route at one prefix length. On a partial
// row, the only reliable cursor is the next request on each ordered stream.
// Keep it here so it covers pu-client's internal replay and witness too.
use crate::replay::{Endpoint, Replay};
use ::pu_net as net;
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

enum Interrupt {
    Socket(net::CancelHandle),
    Worker(pu_sandbox::Cancellation),
}

pub(super) struct CancelHandle {
    interrupt: Interrupt,
    state: Arc<AtomicU8>,
}

impl CancelHandle {
    pub(super) fn cancel(&self) {
        if self.state.swap(EXPIRED, SeqCst) == BUSY {
            match &self.interrupt {
                Interrupt::Socket(socket) => socket.cancel(),
                Interrupt::Worker(worker) => worker.cancel(),
            }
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
        peer: &Endpoint,
        pin: &[u8; 32],
        isolation: &IsolationCred,
        limits: FrameLimits,
    ) -> Result<FramedPeerStream, NetError> {
        Ok(FramedPeerStream {
            stream: match peer {
                Endpoint::Tor(addr) => {
                    Stream::Tor(Box::new(self.0.dial_peer(addr, pin, isolation, limits)?))
                }
                Endpoint::Local(checker) => Stream::Local(Box::new(
                    checker.open().map_err(|_| NetError::InvalidConfig)?,
                )),
            },
            next: 0,
            span: 0,
            pending: 0,
            state: Arc::new(AtomicU8::new(IDLE)),
        })
    }
}

enum Stream {
    Tor(Box<net::FramedPeerStream>),
    Local(Box<Replay>),
}

// Keep the network quota permit live through comparison. Local replies have
// already passed the supervisor's bounded decoder and exact shape checks.
pub(super) enum Reply<'a> {
    Tor(ReceivedFrame<'a>),
    Local(Frame),
}

impl std::ops::Deref for Reply<'_> {
    type Target = Frame;
    fn deref(&self) -> &Frame {
        match self {
            Self::Tor(reply) => reply,
            Self::Local(reply) => reply,
        }
    }
}

pub(super) struct FramedPeerStream {
    stream: Stream,
    next: u32,
    pub(super) span: usize,
    pending: usize,
    state: Arc<AtomicU8>,
}

impl FramedPeerStream {
    pub(super) fn cancel_handle(&self) -> Result<CancelHandle, NetError> {
        // bounded() joins its timer before the next RPC acquires a handle.
        let interrupt = match &self.stream {
            Stream::Tor(stream) => Interrupt::Socket(stream.cancel_handle()?),
            Stream::Local(replay) => Interrupt::Worker(replay.worker.cancellation()),
        };
        self.state.store(IDLE, SeqCst);
        Ok(CancelHandle {
            interrupt,
            state: self.state.clone(),
        })
    }

    // Dropping a SOCKS socket with unread replies can reset the circuit
    // before Tor forwards Cancel. Discard at most the outstanding layer
    // count, under the cancellation watchdog, never waiting for an ACK.
    pub(super) fn discard_pending(&mut self) {
        if matches!(self.stream, Stream::Tor(_)) {
            while self.pending != 0 {
                if self.read_frame().is_err() {
                    break;
                }
            }
        }
    }

    pub(super) fn read_frame(&mut self) -> Result<Reply<'_>, NetError> {
        let reply = io(&self.state, || match &mut self.stream {
            Stream::Tor(stream) => stream.read_frame().map(Reply::Tor),
            Stream::Local(replay) => replay
                .receive()
                .map(Reply::Local)
                .map_err(|_| NetError::Closed),
        })?;
        self.pending = self.pending.saturating_sub(1);
        Ok(reply)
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
        io(&self.state, || match &mut self.stream {
            Stream::Tor(stream) => stream.write_frame(frame),
            Stream::Local(replay) => replay.send(frame).map_err(|_| NetError::Closed),
        })?;
        if self.next != next {
            self.pending = self.span;
        }
        self.next = next;
        Ok(())
    }
}

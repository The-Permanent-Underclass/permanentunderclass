use crate::{
    control::{Control, Supervisor},
    tls, IsolationCred, LoopbackProxyAddr, NetError, NodeIdentity, OnionV3Addr, StreamRole,
    Striping, TorBackend,
};
use pu_proto::{
    registry::TensorDescV1, tor_cell::TOR_MAX_FLOW_CHUNK_PAYLOAD, Frame, FrameHeader, LogitsOut,
    ProtoError, QuotaPermit, ReceivedFrame, SessionMeta, SessionQuota, TensorCut,
    MAX_LOGICAL_FRAME_BYTES,
};
use std::{
    io::{self, Read, Write},
    net::{Shutdown, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Weak,
    },
    time::{Duration, Instant},
};

/// Absolute per-operation deadlines: progress by one byte does not reset a timer.
pub(crate) struct TimedSocket {
    tcp: Arc<TcpStream>,
    cancelled: Arc<AtomicBool>,
    deadline: Instant,
}

impl TimedSocket {
    pub(crate) fn connect(proxy: LoopbackProxyAddr) -> Result<Self, NetError> {
        let tcp = TcpStream::connect_timeout(&proxy.socket(), Duration::from_secs(3))
            .map_err(|_| NetError::TorUnavailable)?;
        Ok(Self::new(tcp))
    }

    fn new(tcp: TcpStream) -> Self {
        Self {
            tcp: Arc::new(tcp),
            cancelled: Arc::new(AtomicBool::new(false)),
            deadline: Instant::now(),
        }
    }
    pub(crate) fn begin(&mut self, timeout: Duration) {
        self.deadline = Instant::now() + timeout;
    }
    fn check_cancelled(&self) -> Result<(), NetError> {
        if self.cancelled.load(Ordering::Relaxed) {
            return Err(NetError::Closed);
        }
        Ok(())
    }
    fn remaining(&self) -> io::Result<Duration> {
        self.deadline
            .checked_duration_since(Instant::now())
            .filter(|d| !d.is_zero())
            .ok_or(io::ErrorKind::TimedOut.into())
    }
}

impl Read for TimedSocket {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        self.tcp.set_read_timeout(Some(self.remaining()?))?;
        (&*self.tcp).read(buf)
    }
}
impl Write for TimedSocket {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.tcp.set_write_timeout(Some(self.remaining()?))?;
        (&*self.tcp).write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// An unframed onion circuit. No public raw I/O, socket access or constructor.
pub struct TorStream {
    pub(crate) io: TimedSocket,
    pub(crate) _owner: Option<Arc<Supervisor>>,
}

pub struct TorDialer {
    backend: Arc<dyn TorBackend>,
    identity: NodeIdentity,
}
impl TorDialer {
    pub fn new(backend: Arc<dyn TorBackend>, identity: NodeIdentity) -> Self {
        Self { backend, identity }
    }

    pub fn dial_peer(
        &self,
        peer: &OnionV3Addr,
        expected_key: &[u8; 32],
        iso: &IsolationCred,
        limits: FrameLimits,
    ) -> Result<FramedPeerStream, NetError> {
        if &peer.ed25519_pubkey() != expected_key {
            return Err(NetError::PinnedKeyMismatch);
        }
        let conn = tls::client(&self.identity, expected_key)?;
        let circuit = self.backend.open_stream(peer, iso)?;
        FramedPeerStream::establish(circuit, conn, Some(iso.nonce), limits)
    }

    /// Return q*s independent streams in slot order, sharing one session quota.
    pub fn dial_striped(
        &self,
        peer: &OnionV3Addr,
        nonce: [u8; 16],
        role: StreamRole,
        stripes: Striping,
        limits: FrameLimits,
    ) -> Result<Vec<FramedPeerStream>, NetError> {
        stripes
            .circuit_slots()
            .map(|slot| {
                let iso = IsolationCred::new(nonce, role, slot)?;
                self.dial_peer(peer, &peer.ed25519_pubkey(), &iso, limits.clone())
            })
            .collect()
    }
}

/// The loopback target is private and exists only for the lifetime of its
/// ControlPort registration. Only mutually authenticated clients are returned.
pub struct TorListener {
    pub(crate) listener: TcpListener,
    pub(crate) identity: NodeIdentity,
    pub(crate) addr: OnionV3Addr,
    pub(crate) control: Option<Control>,
    pub(crate) owner: Option<Arc<Supervisor>>,
}
impl TorListener {
    pub fn address(&self) -> &OnionV3Addr {
        &self.addr
    }

    pub fn accept(
        &self,
        expected_client: &[u8; 32],
        limits: FrameLimits,
    ) -> Result<FramedPeerStream, NetError> {
        let conn = tls::server(&self.identity, expected_client)?;
        let (tcp, _) = self
            .listener
            .accept()
            .map_err(|_| NetError::TorUnavailable)?;
        let circuit = TorStream {
            io: TimedSocket::new(tcp),
            _owner: self.owner.clone(),
        };
        FramedPeerStream::establish(circuit, conn, None, limits)
    }

    pub fn shutdown(mut self) -> Result<(), NetError> {
        self.unregister()
    }
    fn unregister(&mut self) -> Result<(), NetError> {
        if let Some(control) = self.control.take() {
            control.remove(&self.addr)?;
        }
        Ok(())
    }
}
impl Drop for TorListener {
    fn drop(&mut self) {
        let _ = self.unregister();
    }
}

/// Payload bytes exclude the 12-byte PU01 header. Clone across all streams of
/// the same session to account for their outstanding payloads together.
#[derive(Clone)]
pub struct FrameLimits {
    max_payload: usize,
    quota: Arc<SessionQuota>,
    chunk_bytes: usize,
}
impl FrameLimits {
    pub fn new(max_payload: usize, quota: Arc<SessionQuota>) -> Result<Self, NetError> {
        if !(1..=MAX_LOGICAL_FRAME_BYTES).contains(&max_payload) {
            return Err(NetError::InvalidConfig);
        }
        Ok(Self {
            max_payload,
            quota,
            chunk_bytes: TOR_MAX_FLOW_CHUNK_PAYLOAD,
        })
    }
    pub fn with_chunk_bytes(mut self, bytes: usize) -> Result<Self, NetError> {
        if !(1..=TOR_MAX_FLOW_CHUNK_PAYLOAD).contains(&bytes) {
            return Err(NetError::InvalidConfig);
        }
        self.chunk_bytes = bytes;
        Ok(self)
    }
    fn encode(&self, frame: &Frame) -> Result<(Vec<u8>, QuotaPermit<'_>), ProtoError> {
        // pu-proto has no public encoded_len. Reserve variable-sized payloads
        // before copying them; leave all schema validation to Frame::encode.
        let size = match frame {
            Frame::ForwardReq { cut, .. }
            | Frame::ForwardResp { cut, .. }
            | Frame::VerifyReq { cut, .. }
            | Frame::VerifyResp { cut, .. } => {
                let mut len = SessionMeta::SIZE + 1 + cut.kv_anchor.len();
                let mut add = |t: &TensorCut| {
                    len = len
                        .saturating_add(TensorDescV1::SIZE)
                        .saturating_add(t.data.len());
                };
                add(&cut.hidden_states);
                add(&cut.position_ids);
                for t in [
                    &cut.moe_expert_ids,
                    &cut.moe_router_weights,
                    &cut.draft_mask,
                ]
                .into_iter()
                .flatten()
                {
                    add(t);
                }
                match &cut.logits_out {
                    Some(LogitsOut::Dense(t)) => add(t),
                    Some(LogitsOut::TopK { indices, values }) => {
                        add(indices);
                        add(values);
                    }
                    None => (),
                }
                len
            }
            Frame::ShardFetch {
                shard_digest,
                offset,
                data,
            } => shard_digest.len() + size_of_val(offset) + size_of::<u32>() + data.len(),
            _ => {
                let wire = frame.encode()?;
                let size = wire.len() - FrameHeader::SIZE;
                self.check(size)?;
                return Ok((wire, self.quota.try_reserve(size)?));
            }
        };
        self.check(size)?;
        let permit = self.quota.try_reserve(size)?;
        let wire = frame.encode()?;
        if wire.len() != size + FrameHeader::SIZE {
            return Err(ProtoError::LengthMismatch);
        }
        Ok((wire, permit))
    }

    fn check(&self, len: usize) -> Result<(), ProtoError> {
        if len > self.max_payload {
            return Err(ProtoError::FrameTooLarge);
        }
        Ok(())
    }
}
impl Default for FrameLimits {
    fn default() -> Self {
        Self {
            max_payload: MAX_LOGICAL_FRAME_BYTES,
            quota: Arc::new(SessionQuota::new(MAX_LOGICAL_FRAME_BYTES)),
            chunk_bytes: TOR_MAX_FLOW_CHUNK_PAYLOAD,
        }
    }
}

/// Cancels blocked I/O without keeping the socket alive or exposing raw writes.
pub struct CancelHandle {
    tcp: Weak<TcpStream>,
    cancelled: Arc<AtomicBool>,
}
impl CancelHandle {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(tcp) = self.tcp.upgrade() {
            let _ = tcp.shutdown(Shutdown::Both);
        }
    }
}

pub struct FramedPeerStream {
    channel: Option<tls::Channel>,
    limits: FrameLimits,
    nonce: Option<[u8; 16]>,
    _owner: Option<Arc<Supervisor>>,
}

fn session(frame: &Frame) -> Option<[u8; 16]> {
    match frame {
        Frame::Hello { nonce } => Some(*nonce),
        _ => frame.session_meta().map(|m| m.session_nonce),
    }
}

impl FramedPeerStream {
    fn establish(
        mut circuit: TorStream,
        conn: rustls::Connection,
        nonce: Option<[u8; 16]>,
        limits: FrameLimits,
    ) -> Result<Self, NetError> {
        circuit.io.begin(Duration::from_secs(15));
        let channel = tls::Channel::establish(conn, circuit.io)?;
        Ok(Self {
            channel: Some(channel),
            nonce,
            limits,
            _owner: circuit._owner,
        })
    }

    pub fn cancel_handle(&self) -> Result<CancelHandle, NetError> {
        let channel = self.channel.as_ref().ok_or(NetError::Closed)?;
        Ok(CancelHandle {
            tcp: Arc::downgrade(&channel.socket.tcp),
            cancelled: channel.socket.cancelled.clone(),
        })
    }

    pub fn write_frame(&mut self, frame: &Frame) -> Result<(), NetError> {
        self.channel
            .as_ref()
            .ok_or(NetError::Closed)?
            .socket
            .check_cancelled()?;
        if let (Some(bound), Some(nonce)) = (self.nonce, session(frame)) {
            if bound != nonce {
                return Err(NetError::IsolationReuse);
            }
        }
        let (wire, _permit) = self.limits.encode(frame)?;
        // Do not restore a stream after a partial write or a protocol error.
        let mut channel = self.channel.take().ok_or(NetError::Closed)?;
        channel.socket.begin(Duration::from_secs(120));
        for chunk in wire.chunks(self.limits.chunk_bytes) {
            channel
                .write_all(chunk)
                .and_then(|_| channel.flush())
                .map_err(ProtoError::from)?;
        }
        self.nonce = self.nonce.or_else(|| session(frame));
        self.channel = Some(channel);
        Ok(())
    }

    pub fn read_frame(&mut self) -> Result<ReceivedFrame<'_>, NetError> {
        let mut channel = self.channel.take().ok_or(NetError::Closed)?;
        channel.socket.begin(Duration::from_secs(120));
        channel.socket.check_cancelled()?;
        let mut header = [0; FrameHeader::SIZE];
        channel.read_exact(&mut header).map_err(ProtoError::from)?;
        let size = FrameHeader::decode(&header)?.payload_len as usize;
        self.limits.check(size)?;
        // Replay only the fixed header into the canonical quota-backed decoder.
        let frame = Frame::read_from(
            &mut header.as_slice().chain(&mut channel),
            &self.limits.quota,
        )?;
        // A shutdown socket can still have plaintext buffered inside rustls.
        channel.socket.check_cancelled()?;
        if let Some(nonce) = session(&frame) {
            if *self.nonce.get_or_insert(nonce) != nonce {
                return Err(NetError::IsolationReuse);
            }
        }
        self.channel = Some(channel);
        Ok(frame)
    }

    pub fn shutdown(mut self) -> Result<(), NetError> {
        let mut channel = self.channel.take().ok_or(NetError::Closed)?;
        channel.socket.begin(Duration::from_secs(3));
        channel.close().map_err(ProtoError::from)?;
        Ok(())
    }
}

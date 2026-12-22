//! Independent client-side replay for spans without a remote checker.
//! No address, transport credentials or primary responses enter the worker.
use crate::{
    model::{CpuProfile, Model},
    worker, Fallible,
};
use pu_net::{NodeIdentity, OnionV3Addr};
use pu_proto::{Frame, SessionMeta};
use pu_sandbox::SandboxedWorker;
use pu_shards::LayerRange;
use std::{path::Path, rc::Rc, sync::atomic::AtomicBool};

pub(crate) const RSS_BYTES: u64 = 4 << 30;

pub enum Endpoint {
    Tor(OnionV3Addr),
    Local(Box<Checker>),
}

impl Endpoint {
    pub fn ed25519_pubkey(&self) -> [u8; 32] {
        match self {
            Self::Tor(addr) => addr.ed25519_pubkey(),
            Self::Local(checker) => checker.key,
        }
    }
}

pub struct Checker {
    key: [u8; 32],
    model: Rc<Model>,
    cpu: CpuProfile,
    assignment: worker::Assignment,
}

impl Checker {
    pub fn prepare(
        model: &Rc<Model>,
        cpu: CpuProfile,
        range: LayerRange,
        python: &Path,
        limit: u32,
    ) -> Fallible<Self> {
        let assignment = worker::Assignment::prepare_span(
            model,
            range,
            python,
            &std::env::temp_dir(),
            RSS_BYTES,
            120_000,
        )?;
        if !assignment.fits(limit) {
            return Err("capacity".into());
        }
        Ok(Self {
            // Distinct provenance for pu-client admission and pu-verify. This
            // identity is never published, dialed or eligible for exclusion.
            key: NodeIdentity::generate()?.public_key(),
            model: model.clone(),
            cpu,
            assignment,
        })
    }

    pub fn open(&self) -> Fallible<Replay> {
        let (worker, cpu) = self
            .assignment
            .launch_unless_stopped(&AtomicBool::new(false))?
            .ok_or("worker")?;
        if cpu != self.cpu {
            return Err("ARITH_CLASS_MISMATCH".into());
        }
        let range = self.assignment.stage.layers;
        Ok(Replay {
            worker,
            model: self.model.clone(),
            range,
            anchors: vec![[0; 32]; range.len() as usize],
            pending: None,
        })
    }
}

enum Pending {
    Reserve(SessionMeta, u32),
    Layer(worker::Row, usize),
}

// The same ordered interface serves normal verification and upstream
// dispute replay. Each attempt owns a fresh sandbox and private KV state.
pub struct Replay {
    pub worker: SandboxedWorker,
    model: Rc<Model>,
    range: LayerRange,
    anchors: Vec<[u8; 32]>,
    pending: Option<Pending>,
}

impl Replay {
    pub fn send(&mut self, frame: &Frame) -> Fallible<()> {
        match frame {
            Frame::Cancel { .. } => self.worker.cancellation().cancel(),
            Frame::ReserveKv { meta, max_tokens } if self.pending.is_none() => {
                worker::reserve(&mut self.worker, self.range, *meta, *max_tokens)?;
                self.pending = Some(Pending::Reserve(*meta, *max_tokens));
            }
            Frame::VerifyReq { meta, cut }
                if self.pending.is_none()
                    && u32::from(meta.stage_id) == self.range.start
                    && self.anchors.last() == Some(&cut.kv_anchor) =>
            {
                self.pending = Some(Pending::Layer(worker::Row::new(*meta, cut), 0));
            }
            _ => return Err("session".into()),
        }
        Ok(())
    }

    pub fn receive(&mut self) -> Fallible<Frame> {
        match self.pending.take().ok_or("session")? {
            Pending::Reserve(meta, max_tokens) => Ok(Frame::ReserveKv { meta, max_tokens }),
            Pending::Layer(mut row, index) => {
                let (meta, cut) =
                    row.step(&mut self.worker, &self.model, &mut self.anchors[index])?;
                if index + 1 < self.anchors.len() {
                    self.pending = Some(Pending::Layer(row, index + 1));
                }
                Ok(Frame::VerifyResp { meta, cut })
            }
        }
    }
}

use super::{exchange, Plan};
use pu_proto::{registry::TensorDescV1, Cut, DType, Frame, SessionMeta, SessionQuota, TensorCut};
use pu_sandbox::{Opcode, SandboxedWorker};
use pu_shards::LayerRange;
use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

pub const ERR_UNSUPPORTED_OP: u16 = 1;
const ERR_INVALID: u16 = 2;
const ERR_STALE: u16 = 3;
const ERR_CAP: u16 = 4;
pub const ERR_ATTEMPT: u16 = 5;

type Workers = [SandboxedWorker; 2];
type Anchor = [u8; 32];

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(u64::MAX, |t| t.as_millis() as u64)
}

fn advance(previous: Anchor, pos: u32, range: LayerRange) -> Anchor {
    let mut h = blake3::Hasher::new();
    h.update(&previous);
    for n in [pos, range.start, range.end] {
        h.update(&n.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

fn valid_cut(cut: &Cut, batch: u32, width: u32, pos: u32, length: u32) -> bool {
    let h = &cut.hidden_states;
    cut.logits_out.is_none()
        && cut.moe_expert_ids.is_none()
        && cut.moe_router_weights.is_none()
        && cut.draft_mask.is_none()
        && h.dtype == DType::FP32
        && h.shape == [batch, length, width]
        && h.data
            .as_chunks::<4>()
            .0
            .iter()
            .all(|&x| f32::from_le_bytes(x).is_finite())
        && cut
            .position_ids
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .all(|(i, &x)| u32::from_le_bytes(x) == pos + (i as u32 % length))
}

fn relay(cut: &Cut, kv_anchor: Anchor) -> Cut {
    let tensor = |t: &TensorCut| TensorCut {
        dtype: t.dtype,
        shape: t.shape.clone(),
        data: t.data.clone(),
    };
    Cut {
        hidden_states: tensor(&cut.hidden_states),
        position_ids: tensor(&cut.position_ids),
        kv_anchor,
        moe_expert_ids: None,
        moe_router_weights: None,
        draft_mask: None,
        logits_out: None,
    }
}

struct Reservation {
    // Last acknowledged cursor per stage. They can differ during abort.
    cursors: [SessionMeta; 2],
    batch: u32,
    history: Vec<[Anchor; 2]>,
}

impl Reservation {
    fn validate(&self, m: &SessionMeta) -> Result<(), u16> {
        let id = self.cursors[0];
        m.validate_freshness(&id.session_nonce, id.attempt_id, id.generation, now())
            .map_err(|_| ERR_STALE)?;
        if m.generation != id.generation || m.seq_pos != id.seq_pos {
            return Err(ERR_STALE);
        }
        Ok(())
    }

    fn forward(
        &mut self,
        plan: &Plan,
        workers: &mut Workers,
        meta: SessionMeta,
        input: &Cut,
    ) -> Result<Frame, u16> {
        let length = input.hidden_states.shape[1]; // pu-proto checked rank and nonzero dimensions
        let pos = meta.seq_pos;
        let end = pos.checked_add(length).ok_or(ERR_CAP)?;
        if end as usize >= self.history.len() {
            return Err(ERR_CAP);
        }
        // Bound the unfused CPU attention workspace independently of KV and
        // the linear-size wire cut. Oversized prefills can be split into chunks.
        let scores = [self.batch, plan.heads, length, end]
            .into_iter()
            .fold(1u64, |n, d| n.saturating_mul(u64::from(d)));
        if scores > 1 << 25 {
            return Err(ERR_CAP);
        }
        let start = self.history[pos as usize];
        if input.kv_anchor != start[1] {
            return Err(ERR_STALE);
        }
        if !valid_cut(input, self.batch, plan.width, pos, length) {
            return Err(ERR_INVALID);
        }
        // The client sees only B's chain. Each stage receives its own prior anchor.
        // No optional tensors are allowed. A reply cannot be larger than
        // its request, even when the global frame cap would permit it.
        let response_bytes = SessionMeta::SIZE
            + 1
            + start[0].len()
            + 2 * TensorDescV1::SIZE
            + input.hidden_states.data.len()
            + input.position_ids.data.len();
        let mut cut = relay(input, start[0]);
        for (i, worker) in workers.iter_mut().enumerate() {
            let mut anchor = start[i];
            for p in pos..end {
                anchor = advance(anchor, p, plan.stages[i].layers);
                self.history[p as usize + 1][i] = anchor;
            }
            cut.kv_anchor = start[i];
            let request = Frame::ForwardReq {
                meta: SessionMeta {
                    stage_id: i as u16,
                    ..meta
                },
                cut,
            };
            let quota = SessionQuota::new(response_bytes);
            let reply = exchange(worker, Opcode::StageFwd, &request, &quota)?;
            let Frame::ForwardResp { cut: out, .. } = &*reply else {
                return Err(ERR_ATTEMPT);
            };
            if out.kv_anchor != anchor || !valid_cut(out, self.batch, plan.width, pos, length) {
                return Err(ERR_ATTEMPT);
            }
            self.cursors[i].seq_pos = end;
            cut = relay(out, anchor);
        }
        if now() >= meta.deadline_ms {
            return Err(ERR_ATTEMPT);
        }
        Ok(Frame::ForwardResp { meta, cut })
    }
}

// Never evict a replay fence while its IPC channel is live.
const MAX_NONCES: usize = 4096;

#[derive(Default)]
pub struct Attempt {
    session: Option<Reservation>,
    retired: HashMap<[u8; 16], (u32, u64)>,
    pub free_acks: u8,
}

fn control(
    worker: &mut SandboxedWorker,
    op: Opcode,
    meta: SessionMeta,
    value: u32,
) -> Result<(), u16> {
    let frame = if op == Opcode::FreeSession {
        Frame::Cancel { meta }
    } else {
        Frame::ReserveKv {
            meta,
            max_tokens: value,
        }
    };
    let quota = SessionQuota::new(64);
    if *exchange(worker, op, &frame, &quota)? != frame {
        return Err(ERR_ATTEMPT);
    }
    Ok(())
}

impl Attempt {
    pub fn active(&self) -> u8 {
        u8::from(self.session.is_some())
    }

    pub fn dispatch(
        &mut self,
        plan: &Plan,
        workers: &mut Workers,
        op: Opcode,
        req: &Frame,
    ) -> Result<Frame, u16> {
        let meta = *req.session_meta().ok_or(ERR_INVALID)?;
        if meta.stage_id != 0 || now() >= meta.deadline_ms {
            return Err(ERR_STALE);
        }
        if let (Opcode::ReserveKv, Frame::ReserveKv { max_tokens, .. }) = (op, req) {
            let previous = self.retired.get(&meta.session_nonce);
            if self.session.is_some()
                || previous.is_some_and(|&old| (meta.generation, meta.attempt_id) <= old)
            {
                return Err(ERR_STALE);
            }
            if previous.is_none() && self.retired.len() >= MAX_NONCES {
                return Err(ERR_CAP);
            }
            let batch = meta.seq_pos;
            let n = *max_tokens;
            if n > plan.context
                || n > i32::MAX as u32
                || !plan.stages.iter().all(|stage| stage.fits(batch, n))
            {
                return Err(ERR_CAP);
            }
            let mut history = Vec::new();
            history
                .try_reserve_exact(n as usize + 1)
                .map_err(|_| ERR_CAP)?;
            history.resize(n as usize + 1, [[0; 32]; 2]);
            self.free_acks = 0;
            self.session = Some(Reservation {
                cursors: [0, 1].map(|stage_id| SessionMeta {
                    stage_id,
                    seq_pos: 0,
                    ..meta
                }),
                batch,
                history,
            });
            for (i, worker) in workers.iter_mut().enumerate() {
                control(
                    worker,
                    op,
                    SessionMeta {
                        stage_id: i as u16,
                        ..meta
                    },
                    n,
                )?;
            }
            return Ok(Frame::ReserveKv {
                meta,
                max_tokens: n,
            });
        }
        let s = self.session.as_mut().ok_or(ERR_STALE)?;
        s.validate(&meta)?;
        match (op, req) {
            (Opcode::StageFwd, Frame::ForwardReq { cut, .. }) => {
                s.forward(plan, workers, meta, cut)
            }
            (Opcode::RewindKv, Frame::ReserveKv { max_tokens, .. }) => {
                if *max_tokens > meta.seq_pos {
                    return Err(ERR_INVALID);
                }
                // A rewind can revisit an identical position and anchor. Fence
                // the discarded branch before accepting any more requests.
                let next = meta.generation.checked_add(1).ok_or(ERR_CAP)?;
                for (i, worker) in workers.iter_mut().enumerate() {
                    control(
                        worker,
                        op,
                        SessionMeta {
                            stage_id: i as u16,
                            ..meta
                        },
                        *max_tokens,
                    )?;
                    s.cursors[i].seq_pos = *max_tokens;
                    s.cursors[i].generation = next;
                }
                Ok(Frame::ReserveKv {
                    meta,
                    max_tokens: *max_tokens,
                })
            }
            (Opcode::FreeSession, Frame::Cancel { .. }) => {
                for (i, worker) in workers.iter_mut().enumerate() {
                    control(
                        worker,
                        op,
                        SessionMeta {
                            stage_id: i as u16,
                            ..meta
                        },
                        0,
                    )?;
                    self.free_acks |= 1 << i;
                }
                self.retired
                    .insert(meta.session_nonce, (meta.generation, meta.attempt_id));
                self.session = None;
                Ok(Frame::Cancel { meta })
            }
            _ => Err(ERR_UNSUPPORTED_OP),
        }
    }

    pub fn abort(&mut self, workers: &mut Workers) {
        if let Some(s) = self.session.take() {
            for (i, worker) in workers.iter_mut().enumerate() {
                let m = SessionMeta {
                    deadline_ms: now().saturating_add(500),
                    ..s.cursors[i]
                };
                if control(worker, Opcode::FreeSession, m, 0).is_ok() {
                    self.free_acks |= 1 << i;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn freshness_requires_the_exact_attempt_and_cursor() {
        let id = SessionMeta {
            session_nonce: [3; 16],
            attempt_id: 99,
            generation: 7,
            stage_id: 0,
            seq_pos: 4,
            deadline_ms: now() + 10_000,
        };
        let s = Reservation {
            cursors: [id; 2],
            batch: 1,
            history: vec![],
        };
        assert_eq!(s.validate(&id), Ok(()));
        for bad in [
            SessionMeta {
                generation: 6,
                ..id
            },
            SessionMeta {
                generation: 8,
                ..id
            },
            SessionMeta {
                attempt_id: 100,
                ..id
            },
            SessionMeta {
                session_nonce: [4; 16],
                ..id
            },
            SessionMeta { seq_pos: 3, ..id },
            SessionMeta {
                deadline_ms: now(),
                ..id
            },
        ] {
            assert_eq!(s.validate(&bad), Err(ERR_STALE));
        }
    }

    #[test]
    fn anchors_bind_position_previous_digest_and_both_endpoints() {
        let digest = |prev, pos, start, end| advance(prev, pos, LayerRange { start, end });
        let h = digest([0; 32], 3, 2, 9);
        for other in [
            digest(h, 3, 2, 9),
            digest([0; 32], 4, 2, 9),
            digest([0; 32], 3, 1, 9),
            digest([0; 32], 3, 2, 10),
        ] {
            assert_ne!(h, other);
        }
    }
}

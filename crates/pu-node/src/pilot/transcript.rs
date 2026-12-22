//! Compare actual layer outputs across attempts. Position anchors alone would
//! be identical even if a replacement returned entirely different activations.
use crate::{ClientError, Result};
use pu_proto::{Cut, SessionMeta};
use pu_verify::exact_tensor_digest;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
pub(super) struct Replay {
    pub generation: u32,
    pub rows: usize,
    pub layer_outputs: usize,
}

#[derive(Default)]
pub(crate) struct Transcript {
    running: blake3::Hasher,
    committed: Option<blake3::Hash>,
    count: usize,
    pub(super) replay: Option<Replay>,
}

impl Transcript {
    pub fn begin(&mut self) {
        self.running.reset();
        self.count = 0;
        self.replay = None;
    }

    pub fn verified(&mut self, meta: SessionMeta, cut: &Cut) -> Result<()> {
        // Do not bind the attempt, donor or deadline: those must change.
        self.running
            .update(&meta.seq_pos.to_le_bytes())
            .update(&meta.stage_id.to_le_bytes());
        for tensor in std::iter::once(&cut.hidden_states)
            .chain(&cut.moe_expert_ids)
            .chain(&cut.moe_router_weights)
        {
            self.running
                .update(&exact_tensor_digest(tensor).map_err(|_| ClientError::InvalidPlan)?);
        }
        self.count += 1;
        Ok(())
    }

    pub fn commit(&mut self) {
        self.committed = Some(self.running.finalize());
    }

    pub fn compare(&mut self, generation: u32, rows: usize, layers: usize) -> Result<()> {
        if rows.checked_mul(layers) != Some(self.count)
            || Some(self.running.finalize()) != self.committed
        {
            return Err(ClientError::Runtime);
        }
        self.replay = Some(Replay {
            generation,
            rows,
            layer_outputs: self.count,
        });
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{model, tests::meta, worker};

    #[test]
    fn same_position_chain_does_not_establish_replay_parity() {
        let mut log = Transcript::default();
        let mut cut = model::row(&1f32.to_le_bytes(), 0, 1);
        cut.kv_anchor = worker::anchor([0; 32], meta());
        log.verified(meta(), &cut).unwrap();
        log.commit();
        // Provisional output after the last sync must not enter the baseline.
        log.verified(
            SessionMeta {
                seq_pos: 1,
                ..meta()
            },
            &cut,
        )
        .unwrap();
        let next = SessionMeta {
            attempt_id: 100,
            generation: 2,
            ..meta()
        };
        assert_eq!(cut.kv_anchor, worker::anchor([0; 32], next));
        log.begin();
        assert!(log.compare(2, 1, 1).is_err());
        cut.hidden_states.data[0] ^= 1;
        log.verified(next, &cut).unwrap();
        assert!(log.compare(2, 1, 1).is_err());
        assert!(log.replay.is_none());
        log.begin();
        cut.hidden_states.data[0] ^= 1;
        log.verified(next, &cut).unwrap();
        log.compare(2, 1, 1).unwrap();
        assert_eq!(log.replay.unwrap().layer_outputs, 1);
    }
}

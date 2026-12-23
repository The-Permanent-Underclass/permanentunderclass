// Reuse pu-client's isolated replay and outlier decision. Only admission
// differs: the witness and upstream pairs all start fresh sandboxes.
use super::{
    assignment, Dispute, LocalModel, PeerId, Route, Rpc, Snapshot, StagePool, StreamRole, SCOPE,
    UNRESOLVED,
};

impl Route {
    pub(crate) fn adjudicate(
        &mut self,
        pools: &[StagePool],
        state: &Snapshot,
        model: &impl LocalModel,
        dispute: &Dispute,
    ) -> Rpc<PeerId> {
        let index = pools
            .iter()
            .position(|p| p.layers.contains(&dispute.layer))
            .ok_or(UNRESOLVED)?;
        let upstream = &pools[..index];
        let pool = &pools[index];
        let standby = &pool.standbys[pool.standby_index()?];
        let mut witness = self.connect(
            standby,
            StreamRole::Audit,
            assignment(state, pool.layers.start, SCOPE),
        )?;
        witness.stream.span = pool.layers.len();
        let limit = model.manifest().max_tokens;
        let result = (|| {
            witness.reserve(limit, self.admission_timeout())?;
            self.reserve_pairs(upstream, state, limit, SCOPE)?;
            // self.timeout is still the original per-row decode budget.
            dispute.replay(self, &mut witness, upstream, pool, state, model)
        })();
        self.links.push(witness);
        self.cancel_all();
        result
    }
}

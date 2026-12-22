//! Tor v3 fixed cells. The flow payload budget excludes its 16-byte header.

pub const TOR_CELL_BYTES: usize = 514;
pub const TOR_APP_BYTES_PER_CELL: usize = 498;
pub const TOR_SENDME_STREAM_CELLS: usize = 500;
pub const TOR_SENDME_CIRC_CELLS: usize = 1000;
pub const TOR_MAX_FLOW_CHUNK_CELLS: usize = 480;
pub const TOR_MAX_FLOW_CHUNK_PAYLOAD: usize =
    TOR_MAX_FLOW_CHUNK_CELLS * TOR_APP_BYTES_PER_CELL - crate::registry::FlowChunkHeaderV1::SIZE;

pub const fn tor_cells_for_bytes(n: usize) -> usize {
    n.div_ceil(TOR_APP_BYTES_PER_CELL)
}

/// Saturates if the wire size cannot be represented on this platform.
pub const fn tor_wire_bytes(n: usize) -> usize {
    tor_cells_for_bytes(n).saturating_mul(TOR_CELL_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cell_boundaries_and_r10_vector() {
        assert_eq!(TOR_MAX_FLOW_CHUNK_PAYLOAD, 239_024);
        assert_eq!(tor_wire_bytes(0), 0);
        assert_eq!(tor_wire_bytes(498), 514);
        assert_eq!(tor_cells_for_bytes(499), 2);
        assert_eq!(tor_cells_for_bytes(243_728), 490);
        assert_eq!(tor_wire_bytes(243_728), 251_860);
        assert_eq!(tor_wire_bytes(usize::MAX), usize::MAX);
    }
}

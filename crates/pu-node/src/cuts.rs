use pu_proto::Cut;
use pu_shards::LayerRange;

pub(crate) fn next(anchor: [u8; 32], pos: u32, range: LayerRange) -> [u8; 32] {
    super::advance(anchor, pos, range)
}

pub(crate) fn valid(cut: &Cut, width: u32, pos: u32) -> bool {
    super::valid_cut(cut, 1, width, pos, 1)
}

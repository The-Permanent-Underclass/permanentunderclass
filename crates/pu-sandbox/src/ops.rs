use crate::SandboxError;
use pu_proto::MsgType;

pub const OPSET_VERSION: u16 = 1;

/// Local IPC is `version:le16, opcode:le16, request:PU01` and one PU01 reply.
/// No opaque script, path, serialized object or shard-upload request exists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Opcode {
    Hello = 1,
    LoadStage,
    ReserveKv,
    StageFwd,
    JlSketchM64,
    QuantizeAct,
    RewindKv,
    FreeSession,
    Verify,
    TrainStep,
    StageBwd,
    ExpertFwd,
    DraftFwd,
    VerifyDraft,
    CommitCheckpoint,
    Cancel,
}

impl Opcode {
    pub const ALL: [Self; 16] = [
        Self::Hello,
        Self::LoadStage,
        Self::ReserveKv,
        Self::StageFwd,
        Self::JlSketchM64,
        Self::QuantizeAct,
        Self::RewindKv,
        Self::FreeSession,
        Self::Verify,
        Self::TrainStep,
        Self::StageBwd,
        Self::ExpertFwd,
        Self::DraftFwd,
        Self::VerifyDraft,
        Self::CommitCheckpoint,
        Self::Cancel,
    ];

    pub fn request_type(self) -> MsgType {
        match self {
            Self::Hello | Self::LoadStage => MsgType::Hello,
            Self::ReserveKv | Self::RewindKv => MsgType::ReserveKv,
            Self::FreeSession | Self::Cancel => MsgType::Cancel,
            Self::TrainStep | Self::CommitCheckpoint => MsgType::TrainRound,
            Self::Verify | Self::VerifyDraft | Self::JlSketchM64 => MsgType::VerifyReq,
            Self::StageFwd
            | Self::QuantizeAct
            | Self::StageBwd
            | Self::ExpertFwd
            | Self::DraftFwd => MsgType::ForwardReq,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ClosedOpSet(u16);

impl ClosedOpSet {
    pub const NONE: Self = Self(0);
    pub const ALL: Self = Self(u16::MAX);

    pub const fn with(self, opcode: Opcode) -> Self {
        Self(self.0 | 1 << (opcode as u16 - 1))
    }

    pub fn check(self, version: u16, code: u16, kind: MsgType) -> Result<Opcode, SandboxError> {
        Opcode::ALL
            .get(code.wrapping_sub(1) as usize)
            .copied()
            .filter(|op| {
                version == OPSET_VERSION && self.with(*op) == self && op.request_type() == kind
            })
            .ok_or(SandboxError::UnsupportedOperation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closed_even_for_wrong_version_and_opaque_uploads() {
        let all = ClosedOpSet::ALL;
        for (i, op) in Opcode::ALL.iter().enumerate() {
            let n = i as u16 + 1;
            assert_eq!(all.check(1, n, op.request_type()), Ok(*op));
            assert!(all.check(0, n, op.request_type()).is_err());
            assert!(all.check(1, n, MsgType::ShardFetch).is_err());
            assert!(ClosedOpSet::NONE.check(1, n, op.request_type()).is_err());
        }
        for n in [0, 17, 0x0580, u16::MAX] {
            assert!(all.check(1, n, MsgType::Hello).is_err());
        }
    }
}

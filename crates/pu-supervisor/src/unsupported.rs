use std::process::ExitCode;

pub(super) fn start() -> ExitCode {
    eprintln!("ERR_UNSUPPORTED_PLATFORM: no worker sandbox for this target");
    ExitCode::FAILURE
}

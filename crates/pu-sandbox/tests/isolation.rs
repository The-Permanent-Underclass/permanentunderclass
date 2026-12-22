// The integration test is also the real worker executable. The harness runs
// only in the donor; the sandbox gets no test runner, shell or helper flags.
#[cfg(not(target_os = "linux"))]
fn main() {}

#[cfg(target_os = "linux")]
fn main() {
    if std::env::var_os("PU_WORKER_FD").is_some() {
        linux::worker();
    } else {
        linux::suite();
    }
}

#[cfg(target_os = "linux")]
mod linux;

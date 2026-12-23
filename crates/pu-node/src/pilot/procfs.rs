//! The sandbox watcher, not necessarily the thread-group leader, owns the worker.
use rustix::process::Pid;
use std::{fs, io, process::Child};

pub(super) fn children(host: &Child) -> io::Result<Vec<Pid>> {
    let mut children = vec![];
    for task in fs::read_dir(format!("/proc/{}/task", host.id()))? {
        let task = task?.path();
        let path = task.join("children");
        let list = match fs::read_to_string(&path) {
            Ok(list) => list,
            // IPC timers can exit between enumeration and open. Do not treat an
            // unreadable live task (or a missing procfs interface) as empty.
            Err(e) if e.kind() == io::ErrorKind::NotFound && !task.try_exists()? => continue,
            Err(e) => return Err(io::Error::new(e.kind(), format!("{}: {e}", path.display()))),
        };
        for id in list.split_whitespace() {
            children.push(
                id.parse()
                    .ok()
                    .and_then(Pid::from_raw)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "child PID"))?,
            );
        }
    }
    Ok(children)
}

pub(super) fn worker(host: &Child) -> io::Result<Pid> {
    let children = children(host)?;
    let [pid] = children.as_slice() else {
        return Err(io::Error::other(format!(
            "expected one sandbox, found {children:?}"
        )));
    };
    let status = fs::read_to_string(format!("/proc/{}/status", pid.as_raw_nonzero()))?;
    if !status.contains("Seccomp:\t2")
        || !status.contains("NoNewPrivs:\t1")
        || !status.contains(&format!("PPid:\t{}\n", host.id()))
        || status.contains("State:\tZ")
    {
        return Err(io::Error::other(format!("{pid:?} not a live sandbox")));
    }
    Ok(*pid)
}

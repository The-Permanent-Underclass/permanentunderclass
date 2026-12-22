//! Classic BPF, default EPERM. In particular there is no socket creation,
//! connect, sendto, bind, ptrace, mount, memfd, io_uring, setpgid or setsid.
use libc::*;
use std::{
    io, mem,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
        unix::net::UnixStream,
    },
    sync::mpsc::SyncSender,
};

// One flat, initially empty directory. Every possible create consumes a ticket
// (even failed attempts and unlinked open files). RLIMIT_FSIZE bounds each.
const CREATE_TICKETS: u32 = 64;
pub const FILE_BYTES: u64 = 1 << 20;

#[cfg(target_arch = "x86_64")]
const AUDIT_ARCH: u32 = 0xc000003e;
#[cfg(target_arch = "aarch64")]
const AUDIT_ARCH: u32 = 0xc00000b7;
#[cfg(target_arch = "riscv64")]
const AUDIT_ARCH: u32 = 0xc00000f3;

fn ins(code: u32, k: u32, jt: u8, jf: u8) -> sock_filter {
    sock_filter {
        code: code as u16,
        jt,
        jf,
        k,
    }
}
fn load(offset: u32) -> sock_filter {
    ins(BPF_LD | BPF_W | BPF_ABS, offset, 0, 0)
}
fn ret(action: u32) -> sock_filter {
    ins(BPF_RET | BPF_K, action, 0, 0)
}
fn eq(n: u32, yes: u8, no: u8) -> sock_filter {
    ins(BPF_JMP | BPF_JEQ | BPF_K, n, yes, no)
}
fn has(bits: i32, yes: u8, no: u8) -> sock_filter {
    ins(BPF_JMP | BPF_JSET | BPF_K, bits as u32, yes, no)
}
fn arg(n: u32) -> sock_filter {
    load(16 + n * 8)
}

/// Build the same default-deny program used by the launcher, without
/// installing it. GPU ioctl dispatch additionally requires Landlock ABI 5.
pub fn build_seccomp_policy(
    status_fd: RawFd,
    executable: RawFd,
    abi: i64,
    python: bool,
    gpu: crate::GpuPolicy,
) -> Vec<sock_filter> {
    let deny = ret(SECCOMP_RET_ERRNO | EPERM as u32);
    let allow = ret(SECCOMP_RET_ALLOW);
    let notify = ret(SECCOMP_RET_USER_NOTIF);
    let mut bpf = vec![
        load(4),
        eq(AUDIT_ARCH, 1, 0),
        ret(SECCOMP_RET_KILL_PROCESS),
        load(0),
    ];
    let mut rule = |nr: i64, body: &[sock_filter]| {
        bpf.push(eq(nr as u32, 0, body.len() as u8));
        bpf.extend_from_slice(body);
    };
    // Exact syscall numbers also reject the x32 ABI on x86-64.
    for nr in [
        SYS_read,
        SYS_readv,
        SYS_pread64,
        SYS_write,
        SYS_writev,
        SYS_pwrite64,
        SYS_close,
        SYS_lseek,
        SYS_fstat,
        SYS_newfstatat,
        SYS_statx,
        SYS_getdents64,
        SYS_getcwd,
        SYS_readlinkat,
        SYS_faccessat,
        SYS_unlinkat,
        SYS_ftruncate,
        SYS_fsync,
        SYS_fdatasync,
        SYS_ppoll,
        SYS_pselect6,
        SYS_recvfrom,
        SYS_brk,
        SYS_munmap,
        SYS_madvise,
        SYS_mremap,
        SYS_mincore,
        SYS_rt_sigaction,
        SYS_rt_sigprocmask,
        SYS_rt_sigreturn,
        SYS_sigaltstack,
        SYS_futex,
        SYS_set_tid_address,
        SYS_set_robust_list,
        SYS_rseq,
        SYS_exit,
        SYS_exit_group,
        SYS_wait4,
        SYS_waitid,
        SYS_restart_syscall,
        SYS_getpid,
        SYS_getppid,
        SYS_gettid,
        SYS_getpgid,
        SYS_getsid,
        SYS_getuid,
        SYS_geteuid,
        SYS_getgid,
        SYS_getegid,
        SYS_getrandom,
        SYS_clock_gettime,
        SYS_clock_nanosleep,
        SYS_gettimeofday,
        SYS_nanosleep,
        SYS_sched_yield,
        SYS_sched_getaffinity,
        SYS_getcpu,
        SYS_getrusage,
        SYS_uname,
        SYS_sysinfo,
        SYS_times,
        #[cfg(target_arch = "x86_64")]
        SYS_arch_prctl,
        #[cfg(target_arch = "x86_64")]
        SYS_poll,
        #[cfg(target_arch = "x86_64")]
        SYS_access,
        #[cfg(target_arch = "x86_64")]
        SYS_readlink,
        #[cfg(target_arch = "x86_64")]
        SYS_getpgrp,
        #[cfg(target_arch = "x86_64")]
        SYS_unlink,
    ] {
        rule(nr, &[allow]);
    }
    // Only the launcher has this connected control fd. It is CLOEXEC and
    // dup/SCM_RIGHTS reception are not permitted in the worker.
    rule(
        SYS_sendmsg,
        &[arg(0), eq(status_fd as u32, 0, 1), allow, deny],
    );
    // Matching just the fd number would allow exec after descriptor reuse.
    rule(
        SYS_execveat,
        &[arg(0), eq(executable as u32, 0, 1), notify, deny],
    );
    // CPython marks files close-on-exec. Never allow FIONCLEX, TIOCSTI
    // or generic device ioctls, even when a GPU was requested.
    let mut ioctl = Vec::new();
    if python {
        ioctl.extend([arg(1), eq(FIOCLEX as u32, 0, 1), allow]);
    }
    if abi >= 5 && gpu != crate::GpuPolicy::Disabled && gpu.validate().is_ok() {
        // CUDA event notification and driver worker threads. These do not
        // create sockets or transfer descriptors across the sandbox boundary.
        for nr in [
            SYS_eventfd2,
            SYS_epoll_create1,
            SYS_epoll_ctl,
            SYS_epoll_pwait,
            #[cfg(target_arch = "x86_64")]
            SYS_epoll_wait,
        ] {
            rule(nr, &[allow]);
        }
        // Exclude inherited IPC/stdout/stderr. NVIDIA RM uses _IOWR('F',...);
        // Linux UVM uses raw 8-bit command IDs plus initialize/deinitialize.
        // Landlock restricts IOCTL_DEV to the validated character devices.
        ioctl.extend([
            arg(0),
            ins(BPF_JMP | BPF_JGE | BPF_K, 3, 1, 0),
            deny,
            arg(1),
            eq(0x30000001, 0, 1),
            allow,
            eq(0x30000002, 0, 1),
            allow,
            eq(0, 0, 1),
            deny,
            ins(BPF_JMP | BPF_JGT | BPF_K, 255, 1, 0),
            allow,
            ins(BPF_ALU | BPF_AND | BPF_K, 0xc000ff00, 0, 0),
            eq(0xc0004600, 0, 1),
            allow,
        ]);
    }
    ioctl.push(deny);
    rule(SYS_ioctl, &ioctl);
    rule(
        SYS_fcntl,
        &[
            arg(1),
            eq(F_GETFD as u32, 2, 0),
            eq(F_GETFL as u32, 1, 0),
            deny,
            allow,
        ],
    );
    // Query self only. NOFILE is installed after the listener is created,
    // then can only be lowered (no CAP_SYS_RESOURCE).
    rule(
        SYS_prlimit64,
        &[
            arg(0),
            eq(0, 0, 6),
            arg(1),
            eq(RLIMIT_NOFILE, 5, 0),
            arg(2),
            eq(0, 0, 2),
            load(36),
            eq(0, 1, 0),
            deny,
            allow,
        ],
    );
    rule(
        SYS_prctl,
        &[
            arg(0),
            eq(PR_GET_PDEATHSIG as u32, 3, 0),
            eq(PR_GET_NO_NEW_PRIVS as u32, 2, 0),
            eq(PR_GET_SECCOMP as u32, 1, 0),
            deny,
            allow,
        ],
    );
    for nr in [SYS_mmap, SYS_mprotect] {
        rule(
            nr,
            &[
                arg(2),
                has(PROT_WRITE, 0, 2),
                has(PROT_EXEC, 0, 1),
                deny,
                allow,
            ],
        );
    }
    // glibc falls back to clone on ENOSYS. Never let descendants leave
    // the session, change parent, enter namespaces or acquire new privileges.
    rule(SYS_clone3, &[ret(SECCOMP_RET_ERRNO | ENOSYS as u32)]);
    let flags = CLONE_VM
        | CLONE_FS
        | CLONE_FILES
        | CLONE_SIGHAND
        | CLONE_THREAD
        | CLONE_SYSVSEM
        | CLONE_SETTLS
        | CLONE_PARENT_SETTID
        | CLONE_CHILD_CLEARTID
        | CLONE_CHILD_SETTID
        | SIGCHLD;
    rule(SYS_clone, &[arg(0), has(!flags, 0, 1), deny, notify]);
    #[cfg(target_arch = "x86_64")]
    rule(SYS_fork, &[notify]);
    // Landlock before ABI 3 did not mediate O_TRUNC. Reject truncation
    // without write intent there. truncate(path) is never allowed.
    let mut open = vec![arg(2)];
    if abi < 3 {
        open.extend([has(O_TRUNC, 0, 2), has(O_WRONLY | O_RDWR, 1, 0), deny]);
    }
    open.extend([
        has(O_CREAT | (O_TMPFILE & !O_DIRECTORY), 0, 1),
        notify,
        allow,
    ]);
    rule(SYS_openat, &open);
    bpf.push(deny);
    bpf
}

/// Called between fork and exec. The filter and both msghdr buffers are
/// prepared without allocating in the child.
pub fn install(code: &[sock_filter], status_fd: RawFd, layers: u8) -> io::Result<()> {
    let program = sock_fprog {
        len: code.len() as u16,
        filter: code.as_ptr().cast_mut(),
    };
    // SAFETY: kernel copies the supplied BPF array. The resulting listener
    // has CLOEXEC and is sent once to the supervisor, never to the worker.
    unsafe {
        let fd = syscall(
            SYS_seccomp,
            SECCOMP_SET_MODE_FILTER,
            SECCOMP_FILTER_FLAG_NEW_LISTENER,
            &program,
        ) as RawFd;
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut byte = layers;
        let mut iov = iovec {
            iov_base: (&mut byte as *mut u8).cast(),
            iov_len: 1,
        };
        let mut control = [0usize; 3];
        let mut msg: msghdr = mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = mem::size_of_val(&control) as _;
        let c = CMSG_FIRSTHDR(&msg);
        (*c).cmsg_level = SOL_SOCKET;
        (*c).cmsg_type = SCM_RIGHTS;
        (*c).cmsg_len = CMSG_LEN(4) as _;
        CMSG_DATA(c).cast::<RawFd>().write(fd);
        if sendmsg(status_fd, &msg, MSG_NOSIGNAL) != 1 {
            return Err(io::Error::last_os_error());
        }
        close(fd);
    }
    Ok(())
}

struct Budget {
    exec: u64,
    creates: u64,
    tasks: u64,
}

impl Budget {
    // Tickets never replenish. This bounds the whole process tree even
    // for uid 0, which Linux exempts from RLIMIT_NPROC.
    fn charge(&mut self, nr: i64) -> i32 {
        let (tickets, errno) = match nr {
            libc::SYS_execveat => (&mut self.exec, EPERM),
            libc::SYS_openat => (&mut self.creates, EDQUOT),
            libc::SYS_clone => (&mut self.tasks, EAGAIN),
            #[cfg(target_arch = "x86_64")]
            libc::SYS_fork => (&mut self.tasks, EAGAIN),
            _ => return -EPERM,
        };
        if *tickets == 0 {
            return -errno;
        }
        *tickets -= 1;
        0
    }
}

fn receive(socket: RawFd) -> io::Result<(OwnedFd, u8)> {
    // SAFETY: fixed aligned ancillary buffer for a single descriptor;
    // the only sender is the pre-exec launcher. Validate before adoption.
    unsafe {
        let mut layers = 0u8;
        let mut iov = iovec {
            iov_base: (&mut layers as *mut u8).cast(),
            iov_len: 1,
        };
        let mut control = [0usize; 3];
        let mut msg: msghdr = mem::zeroed();
        msg.msg_iov = &mut iov;
        msg.msg_iovlen = 1;
        msg.msg_control = control.as_mut_ptr().cast();
        msg.msg_controllen = mem::size_of_val(&control) as _;
        if recvmsg(socket, &mut msg, MSG_CMSG_CLOEXEC) != 1 {
            return Err(io::Error::last_os_error());
        }
        let c = CMSG_FIRSTHDR(&msg);
        if c.is_null()
            || (*c).cmsg_type != SCM_RIGHTS
            || (*c).cmsg_level != SOL_SOCKET
            || (*c).cmsg_len != CMSG_LEN(4) as _
        {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let listener = OwnedFd::from_raw_fd(CMSG_DATA(c).cast::<RawFd>().read());
        Ok((listener, layers))
    }
}

// A task can withdraw a notification between poll and NOTIF_RECV. Keep
// this on its own thread, never behind the wall-clock killer.
pub fn broker(control: UnixStream, ready: SyncSender<u8>, max_tasks: u64) -> io::Result<()> {
    let (listener, layers) = receive(control.as_raw_fd())?;
    drop(control);
    ready.send(layers).map_err(|_| io::ErrorKind::BrokenPipe)?;
    drop(ready);
    let mut budget = Budget {
        exec: 1,
        creates: CREATE_TICKETS.into(),
        tasks: max_tasks - 1,
    };
    let mut pfd = pollfd {
        fd: listener.as_raw_fd(),
        events: POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: listener stays open through each poll/ioctl. The last
        // filtered task exiting delivers POLLHUP, including on SIGKILL.
        if unsafe { poll(&mut pfd, 1, -1) } < 0 {
            transient()?;
            continue;
        }
        if pfd.revents & POLLIN == 0 {
            return Ok(());
        }
        // Never inspect mutable child pointers or authorize a path here.
        // Landlock enforces access *after* CONTINUE, including on races.
        unsafe {
            let mut req: seccomp_notif = mem::zeroed();
            if ioctl(pfd.fd, SECCOMP_IOCTL_NOTIF_RECV, &mut req) < 0 {
                transient()?;
                continue;
            }
            let error = budget.charge(req.data.nr.into());
            let flags = if error == 0 {
                SECCOMP_USER_NOTIF_FLAG_CONTINUE as u32
            } else {
                0
            };
            let resp = seccomp_notif_resp {
                id: req.id,
                val: 0,
                error,
                flags,
            };
            if ioctl(pfd.fd, SECCOMP_IOCTL_NOTIF_SEND, &resp) < 0 {
                transient()?;
            }
        }
    }
}

fn transient() -> io::Result<()> {
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(ENOENT | EINTR | EAGAIN) => Ok(()),
        _ => Err(err),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifetime_tickets_are_independent_and_default_deny() {
        let mut limits = Budget {
            exec: 1,
            creates: 1,
            tasks: 1,
        };
        assert_eq!(limits.charge(SYS_execveat), 0);
        assert_eq!(limits.charge(SYS_clone), 0);
        assert_eq!(limits.charge(SYS_openat), 0);
        assert_eq!(limits.charge(SYS_execveat), -EPERM);
        assert_eq!(limits.charge(SYS_openat), -EDQUOT);
        assert_eq!(limits.charge(SYS_clone), -EAGAIN);
        assert_eq!(limits.charge(SYS_socket), -EPERM);
    }
}

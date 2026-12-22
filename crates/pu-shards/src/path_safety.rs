use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicU64;

use crate::error::{Result, ShardError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Maximum allowed manifest-supplied relative path byte length (`PATH_MAX` cap; `INV-7`, `S2`).
pub const MAX_REL_PATH_BYTES: usize = 4_096;

/// Maximum allowed single path component byte length (`NAME_MAX` cap; `INV-7`, `S2`).
pub const MAX_PATH_COMPONENT_BYTES: usize = 255;

/// Maximum allowed directory nesting depth for relative paths (`INV-7`, `S2`).
pub const MAX_REL_PATH_DEPTH: usize = 64;

/// Windows reserved device names (case-insensitive stem check).
const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

fn truncate_path_for_error(path: &str) -> String {
    const MAX_DISPLAY: usize = 256;
    if path.len() <= MAX_DISPLAY {
        return path.to_string();
    }
    let mut end = MAX_DISPLAY;
    while end > 0 && !path.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}... ({} bytes)", &path[..end], path.len())
}

/// File type reported by symlink-free metadata inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    File,
    Dir,
    Other,
}

/// Normalize the parent directory of a file path so a bare filename like `"manifest.json"`
/// resolves to `"."` rather than an empty path `""`.
pub(crate) fn normalized_parent_dir(path: &Path) -> Result<&Path> {
    match path.parent() {
        Some(p) if p.as_os_str().is_empty() => Ok(Path::new(".")),
        Some(p) => Ok(p),
        None => Err(ShardError::UnsafePath {
            path: path.display().to_string(),
            reason: "path has no parent directory".to_string(),
        }),
    }
}

/// Extract a validated single normal UTF-8 filename from a path.
pub(crate) fn extract_normal_file_name(path: &Path) -> Result<&str> {
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| ShardError::UnsafePath {
            path: path.display().to_string(),
            reason: "path has missing or non-UTF-8 filename".to_string(),
        })?;
    validate_single_component_name(name, path)?;
    Ok(name)
}

fn validate_single_component_name(name: &str, full_context: &Path) -> Result<()> {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.contains('/')
        || name.contains('\\')
        || name.bytes().any(|b| b == 0)
    {
        return Err(ShardError::UnsafePath {
            path: full_context.display().to_string(),
            reason: format!("invalid single path component '{name}'"),
        });
    }
    Ok(())
}

/// Streaming byte-bounded reader that stops immediately if the underlying stream yields more
/// than `max_bytes`, protecting against concurrent file growth without buffering the full file (`INV-7`, `S2`).
pub(crate) struct BoundedReader<R> {
    inner: R,
    max_bytes: u64,
    read_bytes: u64,
    exceeded: bool,
}

impl<R> BoundedReader<R> {
    pub(crate) fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            max_bytes,
            read_bytes: 0,
            exceeded: false,
        }
    }

    pub(crate) const fn exceeded(&self) -> bool {
        self.exceeded
    }

    pub(crate) const fn read_bytes(&self) -> u64 {
        self.read_bytes
    }
}

impl<R: Read> Read for BoundedReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.exceeded {
            return Err(std::io::Error::other("file exceeded maximum allowed size"));
        }
        let remaining_allowed = self.max_bytes.saturating_sub(self.read_bytes);
        let probe_limit = remaining_allowed.saturating_add(1);
        let max_read = (buf.len() as u64).min(probe_limit) as usize;
        if max_read == 0 {
            return Ok(0);
        }
        let n = self.inner.read(&mut buf[..max_read])?;
        self.read_bytes = self.read_bytes.saturating_add(n as u64);
        if self.read_bytes > self.max_bytes {
            self.exceeded = true;
            return Err(std::io::Error::other("file exceeded maximum allowed size"));
        }
        Ok(n)
    }
}

/// Read an opened file up to `max_bytes` fail-closed with fallible allocation (`INV-7`, `S2`).
///
/// Checks `opened_len > max_bytes` BEFORE reading or allocating, uses `try_reserve_exact` so
/// tight memory limits return a controlled error instead of aborting, and caps reads at
/// `max_bytes + 1` so concurrent file growth cannot cause unbounded memory use.
pub(crate) fn read_file_bounded(
    file: &mut File,
    opened_len: u64,
    max_bytes: u64,
    path: &Path,
) -> Result<Vec<u8>> {
    if opened_len > max_bytes {
        return Err(ShardError::FileTooLarge {
            path: path.to_path_buf(),
            size: opened_len,
            max: max_bytes,
        });
    }
    let opened_usize = usize::try_from(opened_len)
        .map_err(|_| ShardError::ArithmeticOverflow("bounded read opened_len usize"))?;
    let mut buf = Vec::new();
    buf.try_reserve_exact(opened_usize)
        .map_err(|_| ShardError::MemoryLimitExceeded {
            requested_bytes: opened_len,
            context: format!("reading {}", path.display()),
        })?;

    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = match file.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(ShardError::io(path, e)),
        };
        let new_len = (buf.len() as u64)
            .checked_add(n as u64)
            .ok_or(ShardError::ArithmeticOverflow("bounded read total"))?;
        if new_len > max_bytes {
            return Err(ShardError::FileTooLarge {
                path: path.to_path_buf(),
                size: new_len,
                max: max_bytes,
            });
        }
        if buf.capacity() < buf.len() + n {
            buf.try_reserve_exact(n)
                .map_err(|_| ShardError::MemoryLimitExceeded {
                    requested_bytes: new_len,
                    context: format!("growing buffer for {}", path.display()),
                })?;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

/// Validate a manifest-supplied relative path against traversal, absolute paths,
/// backslashes, control characters, NUL bytes, Windows reserved device names, and
/// path byte-length / component-length / nesting-depth bounds BEFORE allocating (`INV-7`, `S2`).
pub fn validate_safe_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() {
        return Err(ShardError::UnsafePath {
            path: String::new(),
            reason: "path must not be empty".to_string(),
        });
    }

    if rel.len() > MAX_REL_PATH_BYTES {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: format!(
                "path length {} exceeds maximum allowed {MAX_REL_PATH_BYTES} bytes",
                rel.len()
            ),
        });
    }

    if rel.chars().any(char::is_control) {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: "path contains NUL or control characters".to_string(),
        });
    }

    if rel.contains('\\') {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: "backslashes are forbidden".to_string(),
        });
    }

    if rel.starts_with('/') || rel.ends_with('/') {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: "leading or trailing slash is forbidden".to_string(),
        });
    }

    if rel.contains(':') {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: "colons are forbidden".to_string(),
        });
    }

    // Validate depth, component lengths, traversal, and reserved names in one zero-allocation
    // pass BEFORE constructing `PathBuf`.
    let mut depth: usize = 0;
    for segment in rel.split('/') {
        depth += 1;
        if depth > MAX_REL_PATH_DEPTH {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: format!("path depth exceeds maximum allowed {MAX_REL_PATH_DEPTH}"),
            });
        }
        if segment.is_empty() {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: "empty path component (double slash)".to_string(),
            });
        }
        if segment.len() > MAX_PATH_COMPONENT_BYTES {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: format!(
                    "component length {} exceeds maximum allowed {MAX_PATH_COMPONENT_BYTES} bytes",
                    segment.len()
                ),
            });
        }
        if segment == "." || segment == ".." {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: format!("dot traversal component '{segment}' is forbidden"),
            });
        }
        if segment.ends_with('.') || segment.ends_with(' ') {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: format!("component '{segment}' ends with dot or space"),
            });
        }

        let stem = segment.split('.').next().unwrap_or(segment);
        let upper = stem.to_ascii_uppercase();
        if WINDOWS_RESERVED.contains(&upper.as_str()) {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(rel),
                reason: format!("component '{segment}' uses reserved device name '{upper}'"),
            });
        }
    }

    let mut normalized = PathBuf::with_capacity(rel.len());
    for segment in rel.split('/') {
        normalized.push(segment);
    }

    // Double-check via std::path::Path components.
    if normalized.is_absolute()
        || normalized
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(rel),
            reason: "path contains non-normal component".to_string(),
        });
    }

    Ok(normalized)
}

/// Cryptographic/OS identity snapshot pinning an open verified staged file descriptor
/// between verification and atomic publication (`INV-2`, `INV-7`, `R14`).
#[cfg(unix)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VerifiedInode {
    pub(crate) dev: u64,
    pub(crate) ino: u64,
    pub(crate) size: u64,
    pub(crate) mtime_sec: i64,
    pub(crate) mtime_nsec: i64,
    pub(crate) ctime_sec: i64,
    pub(crate) ctime_nsec: i64,
}

/// Exclusive staged file kept open across write -> sync -> verify -> pin -> publish (`INV-2`, `R14`).
#[derive(Debug)]
pub(crate) struct StagedFile {
    pub(crate) part_name: String,
    pub(crate) path: PathBuf,
    pub(crate) file: File,
    #[cfg(unix)]
    pub(crate) published_mode: libc::mode_t,
    #[cfg(unix)]
    pub(crate) pinned: Option<VerifiedInode>,
}

/// Owner-isolated (`0o700` on Unix) per-run staging directory anchored inside a `CheckedDir`.
#[derive(Debug)]
pub(crate) struct PrivateStagingDir {
    pub(crate) dir_name: String,
    pub(crate) dir: CheckedDir,
}

/// Directory handle anchored after walking EVERY path component without following symlinks (`INV-7`, `S2`).
///
/// On Unix, holds an `OwnedFd` opened with `O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC` and performs
/// all child opens, directory creations, stats, renames, links, and unlinks via `*at()` syscalls
/// anchored directly to this directory descriptor.
#[derive(Debug)]
pub struct CheckedDir {
    path: PathBuf,
    #[cfg(unix)]
    fd: std::os::fd::OwnedFd,
}

impl CheckedDir {
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(unix)]
mod imp {
    use std::ffi::{CString, OsStr};
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Component, Path, PathBuf};

    use super::{
        validate_safe_rel_path, validate_single_component_name, CheckedDir, EntryKind,
        PrivateStagingDir, StagedFile, VerifiedInode, TEMP_COUNTER,
    };
    use crate::error::{Result, ShardError};
    use std::sync::atomic::Ordering;

    fn fstat_fd(fd: &File, path: &Path) -> Result<libc::stat> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `fd` is a valid open descriptor and `st` is valid writable memory.
        let rc = unsafe { libc::fstat(fd.as_raw_fd(), &mut st) };
        if rc < 0 {
            return Err(ShardError::io(path, std::io::Error::last_os_error()));
        }
        Ok(st)
    }

    #[allow(clippy::unnecessary_cast)]
    fn stat_to_verified_inode(st: &libc::stat) -> VerifiedInode {
        VerifiedInode {
            dev: st.st_dev as u64,
            ino: st.st_ino as u64,
            size: st.st_size as u64,
            mtime_sec: st.st_mtime as i64,
            mtime_nsec: st.st_mtime_nsec as i64,
            ctime_sec: st.st_ctime as i64,
            ctime_nsec: st.st_ctime_nsec as i64,
        }
    }

    impl StagedFile {
        /// Lock permissions on the verified open file descriptor (`0o400`), verify that the
        /// staging directory entry still points to this exact regular inode, and pin its
        /// kernel identity before publication (`INV-2`, `INV-7`, `R14`).
        pub(crate) fn pin_verified(&mut self, stage_dir: &CheckedDir) -> Result<()> {
            // SAFETY: `self.file` is a valid open descriptor owned exclusively by us.
            let rc = unsafe { libc::fchmod(self.file.as_raw_fd(), 0o400) };
            if rc < 0 {
                return Err(ShardError::io(&self.path, std::io::Error::last_os_error()));
            }
            let fd_stat = fstat_fd(&self.file, &self.path)?;
            if (fd_stat.st_mode & libc::S_IFMT) != libc::S_IFREG {
                return Err(ShardError::NotARegularFile(self.path.clone()));
            }
            if fd_stat.st_nlink != 1 {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: self.part_name.clone(),
                    tensor: "<staged-file>".to_string(),
                    expected: "nlink=1".to_string(),
                    actual: format!("nlink={}", fd_stat.st_nlink),
                });
            }
            let pinned = stat_to_verified_inode(&fd_stat);

            let c_part = os_str_to_cstring(OsStr::new(&self.part_name), &self.path)?;
            let Some(path_stat) = fstatat_nofollow(&stage_dir.fd, &c_part, &self.path)? else {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: self.part_name.clone(),
                    tensor: "<staged-file>".to_string(),
                    expected: "present staged entry".to_string(),
                    actual: "missing staged entry".to_string(),
                });
            };
            if is_symlink_stat(&path_stat) {
                return Err(ShardError::SymlinkNotAllowed(self.path.clone()));
            }
            if (path_stat.st_mode & libc::S_IFMT) != libc::S_IFREG
                || stat_to_verified_inode(&path_stat) != pinned
            {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: self.part_name.clone(),
                    tensor: "<staged-file>".to_string(),
                    expected: format!("dev={} ino={}", pinned.dev, pinned.ino),
                    actual: format!("dev={} ino={}", path_stat.st_dev, path_stat.st_ino),
                });
            }

            self.pinned = Some(pinned);
            Ok(())
        }
    }

    fn os_str_to_cstring(s: &OsStr, ctx: &Path) -> Result<CString> {
        CString::new(s.as_bytes()).map_err(|_| ShardError::UnsafePath {
            path: ctx.display().to_string(),
            reason: "path component contains NUL byte".to_string(),
        })
    }

    fn open_anchor_dir(is_absolute: bool) -> Result<(OwnedFd, PathBuf)> {
        let (anchor_cstr, path) = if is_absolute {
            (CString::new("/").unwrap(), PathBuf::from("/"))
        } else {
            (CString::new(".").unwrap(), PathBuf::new())
        };
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC;
        // SAFETY: `anchor_cstr` is a valid NUL-terminated path and flags do not take a mode.
        let raw = unsafe { libc::open(anchor_cstr.as_ptr(), flags) };
        if raw < 0 {
            return Err(ShardError::io(
                if is_absolute {
                    Path::new("/")
                } else {
                    Path::new(".")
                },
                std::io::Error::last_os_error(),
            ));
        }
        // SAFETY: `raw` is a newly opened valid file descriptor owned exclusively by us.
        let fd = unsafe { OwnedFd::from_raw_fd(raw) };
        Ok((fd, path))
    }

    fn fstatat_nofollow(
        dir_fd: &OwnedFd,
        name_cstr: &CString,
        full_path: &Path,
    ) -> Result<Option<libc::stat>> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `dir_fd` is valid, `name_cstr` is NUL-terminated, `st` is valid writable memory.
        let rc = unsafe {
            libc::fstatat(
                dir_fd.as_raw_fd(),
                name_cstr.as_ptr(),
                &mut st,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        };
        if rc == 0 {
            return Ok(Some(st));
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ENOENT) {
            return Ok(None);
        }
        Err(ShardError::io(full_path, err))
    }

    fn is_symlink_stat(st: &libc::stat) -> bool {
        (st.st_mode & libc::S_IFMT) == libc::S_IFLNK
    }

    fn openat_dir_nofollow(
        dir_fd: &OwnedFd,
        name_cstr: &CString,
        full_path: &Path,
    ) -> Result<OwnedFd> {
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        // SAFETY: `dir_fd` is valid, `name_cstr` is NUL-terminated.
        let raw = unsafe { libc::openat(dir_fd.as_raw_fd(), name_cstr.as_ptr(), flags) };
        if raw >= 0 {
            // SAFETY: `raw` is a newly opened valid file descriptor owned exclusively by us.
            return Ok(unsafe { OwnedFd::from_raw_fd(raw) });
        }

        let err = std::io::Error::last_os_error();
        let errno = err.raw_os_error();
        if errno == Some(libc::ELOOP) {
            return Err(ShardError::SymlinkNotAllowed(full_path.to_path_buf()));
        }
        // On some platforms (e.g., macOS/BSD), O_DIRECTORY | O_NOFOLLOW on a symlink returns ENOTDIR.
        if errno == Some(libc::ENOTDIR) {
            if let Ok(Some(st)) = fstatat_nofollow(dir_fd, name_cstr, full_path) {
                if is_symlink_stat(&st) {
                    return Err(ShardError::SymlinkNotAllowed(full_path.to_path_buf()));
                }
            }
        }
        Err(ShardError::io(full_path, err))
    }

    impl CheckedDir {
        /// Open an existing directory after checking EVERY component along `path` without
        /// following any symlink (`INV-7`, `S2`).
        pub fn open_existing(path: &Path) -> Result<Self> {
            if path.as_os_str().is_empty() {
                return Err(ShardError::UnsafePath {
                    path: String::new(),
                    reason: "directory path must not be empty".to_string(),
                });
            }

            let is_abs = path.is_absolute();
            let (mut cur_fd, mut cur_path) = open_anchor_dir(is_abs)?;

            for comp in path.components() {
                match comp {
                    Component::RootDir => {
                        cur_path = PathBuf::from("/");
                    }
                    Component::CurDir => {
                        if cur_path.as_os_str().is_empty() {
                            cur_path.push(".");
                        }
                    }
                    Component::ParentDir => {
                        cur_path.push("..");
                        let c = CString::new("..").unwrap();
                        cur_fd = openat_dir_nofollow(&cur_fd, &c, &cur_path)?;
                    }
                    Component::Normal(part) => {
                        cur_path.push(part);
                        let c = os_str_to_cstring(part, &cur_path)?;
                        cur_fd = openat_dir_nofollow(&cur_fd, &c, &cur_path)?;
                    }
                    Component::Prefix(_) => {
                        return Err(ShardError::UnsafePath {
                            path: path.display().to_string(),
                            reason: "unsupported path prefix".to_string(),
                        });
                    }
                }
            }

            if cur_path.as_os_str().is_empty() {
                cur_path = PathBuf::from(".");
            }

            Ok(Self {
                path: cur_path,
                fd: cur_fd,
            })
        }

        /// Walk all existing prefix components of `path` without creating anything and reject
        /// any symlink encountered (`S2`). Stops cleanly at the first non-existent component.
        pub fn check_existing_ancestors_no_symlink(path: &Path) -> Result<()> {
            if path.as_os_str().is_empty() {
                return Err(ShardError::UnsafePath {
                    path: String::new(),
                    reason: "path must not be empty".to_string(),
                });
            }

            let is_abs = path.is_absolute();
            let (mut cur_fd, mut cur_path) = open_anchor_dir(is_abs)?;

            for comp in path.components() {
                match comp {
                    Component::RootDir => {
                        cur_path = PathBuf::from("/");
                    }
                    Component::CurDir => {
                        if cur_path.as_os_str().is_empty() {
                            cur_path.push(".");
                        }
                    }
                    Component::ParentDir => {
                        cur_path.push("..");
                        let c = CString::new("..").unwrap();
                        cur_fd = openat_dir_nofollow(&cur_fd, &c, &cur_path)?;
                    }
                    Component::Normal(part) => {
                        cur_path.push(part);
                        let c = os_str_to_cstring(part, &cur_path)?;
                        match openat_dir_nofollow(&cur_fd, &c, &cur_path) {
                            Ok(next) => cur_fd = next,
                            Err(ShardError::Io { ref source, .. })
                                if source.kind() == std::io::ErrorKind::NotFound =>
                            {
                                // Remaining components do not exist yet; ancestors are clean.
                                return Ok(());
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    Component::Prefix(_) => {
                        return Err(ShardError::UnsafePath {
                            path: path.display().to_string(),
                            reason: "unsupported path prefix".to_string(),
                        });
                    }
                }
            }

            Ok(())
        }

        /// Ensure directory `path` and any missing components exist, walking EVERY component
        /// without following symlinks BEFORE creating any missing child (`INV-7`, `S2`).
        pub fn ensure_dir_tree(path: &Path) -> Result<Self> {
            if path.as_os_str().is_empty() {
                return Err(ShardError::UnsafePath {
                    path: String::new(),
                    reason: "directory path must not be empty".to_string(),
                });
            }

            let is_abs = path.is_absolute();
            let (mut cur_fd, mut cur_path) = open_anchor_dir(is_abs)?;

            for comp in path.components() {
                match comp {
                    Component::RootDir => {
                        cur_path = PathBuf::from("/");
                    }
                    Component::CurDir => {
                        if cur_path.as_os_str().is_empty() {
                            cur_path.push(".");
                        }
                    }
                    Component::ParentDir => {
                        cur_path.push("..");
                        let c = CString::new("..").unwrap();
                        cur_fd = openat_dir_nofollow(&cur_fd, &c, &cur_path)?;
                    }
                    Component::Normal(part) => {
                        cur_path.push(part);
                        let c = os_str_to_cstring(part, &cur_path)?;
                        match openat_dir_nofollow(&cur_fd, &c, &cur_path) {
                            Ok(next) => cur_fd = next,
                            Err(ShardError::Io { ref source, .. })
                                if source.kind() == std::io::ErrorKind::NotFound =>
                            {
                                // SAFETY: `cur_fd` is valid and `c` is NUL-terminated.
                                let rc =
                                    unsafe { libc::mkdirat(cur_fd.as_raw_fd(), c.as_ptr(), 0o755) };
                                if rc < 0 {
                                    let mk_err = std::io::Error::last_os_error();
                                    if mk_err.raw_os_error() != Some(libc::EEXIST) {
                                        return Err(ShardError::io(&cur_path, mk_err));
                                    }
                                }
                                cur_fd = openat_dir_nofollow(&cur_fd, &c, &cur_path)?;
                            }
                            Err(e) => return Err(e),
                        }
                    }
                    Component::Prefix(_) => {
                        return Err(ShardError::UnsafePath {
                            path: path.display().to_string(),
                            reason: "unsupported path prefix".to_string(),
                        });
                    }
                }
            }

            if cur_path.as_os_str().is_empty() {
                cur_path = PathBuf::from(".");
            }

            Ok(Self {
                path: cur_path,
                fd: cur_fd,
            })
        }

        /// Open an existing immediate child subdirectory without following symlinks.
        pub fn open_subdir(&self, name: &str) -> Result<Self> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            let fd = openat_dir_nofollow(&self.fd, &c, &full)?;
            Ok(Self { path: full, fd })
        }

        /// Ensure an immediate child subdirectory exists without following symlinks.
        pub fn ensure_subdir(&self, name: &str) -> Result<Self> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            match openat_dir_nofollow(&self.fd, &c, &full) {
                Ok(fd) => Ok(Self { path: full, fd }),
                Err(ShardError::Io { ref source, .. })
                    if source.kind() == std::io::ErrorKind::NotFound =>
                {
                    // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
                    let rc = unsafe { libc::mkdirat(self.fd.as_raw_fd(), c.as_ptr(), 0o755) };
                    if rc < 0 {
                        let mk_err = std::io::Error::last_os_error();
                        if mk_err.raw_os_error() != Some(libc::EEXIST) {
                            return Err(ShardError::io(&full, mk_err));
                        }
                    }
                    let fd = openat_dir_nofollow(&self.fd, &c, &full)?;
                    Ok(Self { path: full, fd })
                }
                Err(e) => Err(e),
            }
        }

        /// Check an immediate child entry without following symlinks.
        /// Returns `Err(SymlinkNotAllowed)` if the entry is a symlink (even if broken!).
        pub fn exists_no_follow(&self, name: &str) -> Result<Option<EntryKind>> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            let Some(st) = fstatat_nofollow(&self.fd, &c, &full)? else {
                return Ok(None);
            };
            match st.st_mode & libc::S_IFMT {
                libc::S_IFLNK => Err(ShardError::SymlinkNotAllowed(full)),
                libc::S_IFREG => Ok(Some(EntryKind::File)),
                libc::S_IFDIR => Ok(Some(EntryKind::Dir)),
                _ => Ok(Some(EntryKind::Other)),
            }
        }

        /// Open an immediate child regular file anchored to this directory with `O_NOFOLLOW`
        /// and non-blocking guards so FIFOs/devices cannot block (`INV-7`, `S2`).
        pub fn open_regular_name(&self, name: &str) -> Result<(PathBuf, File, u64)> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;

            // 1. Reject non-regular entries and symlinks BEFORE opening so FIFOs/devices
            //    cannot block or trigger open side effects.
            let Some(st) = fstatat_nofollow(&self.fd, &c, &full)? else {
                return Err(ShardError::io(
                    &full,
                    std::io::Error::from_raw_os_error(libc::ENOENT),
                ));
            };
            match st.st_mode & libc::S_IFMT {
                libc::S_IFLNK => return Err(ShardError::SymlinkNotAllowed(full)),
                libc::S_IFREG => {}
                _ => return Err(ShardError::NotARegularFile(full)),
            }

            // 2. Open with O_NOFOLLOW | O_NONBLOCK to prevent blocking on TOCTOU replacement.
            let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK;
            // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
            let raw = unsafe { libc::openat(self.fd.as_raw_fd(), c.as_ptr(), flags) };
            if raw < 0 {
                let err = std::io::Error::last_os_error();
                let errno = err.raw_os_error();
                if errno == Some(libc::ELOOP) {
                    return Err(ShardError::SymlinkNotAllowed(full));
                }
                if matches!(errno, Some(libc::ENXIO | libc::EOPNOTSUPP)) {
                    if let Ok(Some(st2)) = fstatat_nofollow(&self.fd, &c, &full) {
                        if (st2.st_mode & libc::S_IFMT) != libc::S_IFREG {
                            return Err(ShardError::NotARegularFile(full));
                        }
                    }
                }
                return Err(ShardError::io(&full, err));
            }
            // SAFETY: `raw` is a newly opened valid descriptor owned exclusively by us.
            let file = unsafe { File::from_raw_fd(raw) };

            // 3. Recheck the opened descriptor via fstat to defend against TOCTOU swaps.
            let meta = file.metadata().map_err(|e| ShardError::io(&full, e))?;
            if !meta.is_file() {
                return Err(ShardError::NotARegularFile(full));
            }

            // 4. Clear O_NONBLOCK now that the descriptor is confirmed to be a regular file.
            // SAFETY: `file` owns a valid open file descriptor.
            let cur_flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
            if cur_flags >= 0 && (cur_flags & libc::O_NONBLOCK) != 0 {
                let _ = unsafe {
                    libc::fcntl(
                        file.as_raw_fd(),
                        libc::F_SETFL,
                        cur_flags & !libc::O_NONBLOCK,
                    )
                };
            }

            Ok((full, file, meta.len()))
        }

        /// Open a regular file at validated relative path `rel` under this anchored directory,
        /// walking components lazily without collecting the full path into a vector (`INV-7`, `S2`).
        pub fn open_regular_rel(&self, rel: &str) -> Result<(PathBuf, File, u64)> {
            let _ = validate_safe_rel_path(rel)?;
            let mut segments = rel.split('/').peekable();
            let mut cur: Option<CheckedDir> = None;
            while let Some(seg) = segments.next() {
                if segments.peek().is_none() {
                    return match cur {
                        Some(dir) => dir.open_regular_name(seg),
                        None => self.open_regular_name(seg),
                    };
                }
                cur = Some(match cur {
                    Some(dir) => dir.open_subdir(seg)?,
                    None => self.open_subdir(seg)?,
                });
            }
            Err(ShardError::UnsafePath {
                path: String::new(),
                reason: "relative path is empty".to_string(),
            })
        }

        /// Create an owner-only (`0o700`) per-run private staging directory anchored inside `self`
        /// so concurrent writers from other users cannot inspect or tamper with staged files (`INV-7`, `R14`).
        pub(crate) fn create_private_staging_dir(&self, prefix: &str) -> Result<PrivateStagingDir> {
            let pid = std::process::id();
            for _ in 0..64 {
                let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
                let dir_name = format!(".{prefix}.{pid}.{seq}");
                let full = self.path.join(&dir_name);
                validate_single_component_name(&dir_name, &full)?;
                let c = os_str_to_cstring(OsStr::new(&dir_name), &full)?;
                // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
                let rc = unsafe { libc::mkdirat(self.fd.as_raw_fd(), c.as_ptr(), 0o700) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EEXIST) {
                        continue;
                    }
                    return Err(ShardError::io(&full, err));
                }
                let fd = openat_dir_nofollow(&self.fd, &c, &full)?;
                // Enforce exact 0o700 permissions regardless of process umask.
                // SAFETY: `fd` is a valid open directory descriptor.
                let mut st: libc::stat = unsafe { std::mem::zeroed() };
                let st_rc = unsafe { libc::fstat(fd.as_raw_fd(), &mut st) };
                if st_rc < 0 {
                    let err = std::io::Error::last_os_error();
                    let _ = unsafe {
                        libc::unlinkat(self.fd.as_raw_fd(), c.as_ptr(), libc::AT_REMOVEDIR)
                    };
                    return Err(ShardError::io(&full, err));
                }
                let euid = unsafe { libc::geteuid() };
                if st.st_uid != euid || (st.st_mode & 0o777) != 0o700 {
                    let _ = unsafe {
                        libc::unlinkat(self.fd.as_raw_fd(), c.as_ptr(), libc::AT_REMOVEDIR)
                    };
                    return Err(ShardError::UnsafePath {
                        path: full.display().to_string(),
                        reason: "private staging directory failed owner/mode verification"
                            .to_string(),
                    });
                }
                return Ok(PrivateStagingDir {
                    dir_name,
                    dir: CheckedDir { path: full, fd },
                });
            }
            Err(ShardError::AlreadyExists(self.path.join(prefix)))
        }

        /// Remove an empty immediate child directory anchored to `self`.
        pub(crate) fn remove_empty_subdir(&self, name: &str) -> Result<()> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
            let rc = unsafe { libc::unlinkat(self.fd.as_raw_fd(), c.as_ptr(), libc::AT_REMOVEDIR) };
            if rc < 0 {
                return Err(ShardError::io(&full, std::io::Error::last_os_error()));
            }
            Ok(())
        }

        /// Create an exclusive `O_RDWR` staged file anchored inside this private `0o700` staging
        /// directory, capturing the process umask-masked target mode (`0o644 & !umask`) atomically
        /// from the kernel and locking the staged file to `0o600` while writing (`INV-7`, `R14`).
        pub(crate) fn create_exclusive_staged(&self, base_name: &str) -> Result<StagedFile> {
            let ctx = self.path.join(base_name);
            validate_single_component_name(base_name, &ctx)?;
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let part_name = format!(".{base_name}.{pid}.{seq}.part");
            let full = self.path.join(&part_name);
            let c = os_str_to_cstring(OsStr::new(&part_name), &full)?;
            let flags =
                libc::O_RDWR | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // Create inside the `0o700` private staging directory with mode `0o644` so the kernel
            // atomically computes `0o644 & !umask` without racing on global `umask()`.
            // SAFETY: `self.fd` is valid, `c` is NUL-terminated, mode `0o644` passed for O_CREAT.
            let raw = unsafe {
                libc::openat(
                    self.fd.as_raw_fd(),
                    c.as_ptr(),
                    flags,
                    0o644 as libc::c_uint,
                )
            };
            if raw < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(ShardError::SymlinkNotAllowed(full));
                }
                return Err(ShardError::io(&full, err));
            }
            // SAFETY: `raw` is a newly opened valid descriptor owned exclusively by us.
            let file = unsafe { File::from_raw_fd(raw) };
            let st = match fstat_fd(&file, &full) {
                Ok(st) => st,
                Err(e) => {
                    let _ = self.unlink_name(&part_name);
                    return Err(e);
                }
            };
            #[allow(clippy::unnecessary_cast)]
            let published_mode = (st.st_mode & 0o644) as libc::mode_t;
            // Restrict the staged file to owner-only `0o600` while writing.
            // SAFETY: `file` is a valid open descriptor owned exclusively by us.
            let chmod_rc = unsafe { libc::fchmod(file.as_raw_fd(), 0o600) };
            if chmod_rc < 0 {
                let err = std::io::Error::last_os_error();
                let _ = self.unlink_name(&part_name);
                return Err(ShardError::io(&full, err));
            }
            Ok(StagedFile {
                part_name,
                path: full,
                file,
                published_mode,
                pinned: None,
            })
        }

        /// Unlink an immediate child file anchored to this directory.
        pub fn unlink_name(&self, name: &str) -> Result<()> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
            let rc = unsafe { libc::unlinkat(self.fd.as_raw_fd(), c.as_ptr(), 0) };
            if rc < 0 {
                return Err(ShardError::io(&full, std::io::Error::last_os_error()));
            }
            Ok(())
        }

        /// Atomically publish a verified, pinned `StagedFile` from `stage_dir` into `self/final_name`
        /// with strict NO-CLOBBER semantics, bound directly to the verified open file descriptor (`INV-2`, `INV-7`, `R14`).
        pub(crate) fn publish_staged_noclobber(
            &self,
            stage_dir: &CheckedDir,
            staged: &StagedFile,
            final_name: &str,
        ) -> Result<()> {
            let target = self.path.join(final_name);
            validate_single_component_name(&staged.part_name, &staged.path)?;
            validate_single_component_name(final_name, &target)?;

            let pinned = staged
                .pinned
                .ok_or_else(|| ShardError::PayloadIntegrityMismatch {
                    shard_id: staged.part_name.clone(),
                    tensor: "<staged-file>".to_string(),
                    expected: "pinned verified staged file".to_string(),
                    actual: "unpinned staged file".to_string(),
                })?;

            // 1. Verify destination does not already exist (no-clobber, symlink-rejecting).
            if self.exists_no_follow(final_name)?.is_some() {
                return Err(ShardError::AlreadyExists(target));
            }

            // 2. Verify BOTH the open descriptor and the staging directory entry still match
            //    the exact verified inode, mode (0o400), link count, size, and timestamps.
            let fd_stat = fstat_fd(&staged.file, &staged.path)?;
            if (fd_stat.st_mode & libc::S_IFMT) != libc::S_IFREG
                || (fd_stat.st_mode & 0o777) != 0o400
                || fd_stat.st_nlink != 1
                || stat_to_verified_inode(&fd_stat) != pinned
            {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: final_name.to_string(),
                    tensor: "<staged-file>".to_string(),
                    expected: format!(
                        "dev={} ino={} size={} mode=0400 nlink=1",
                        pinned.dev, pinned.ino, pinned.size
                    ),
                    actual: format!(
                        "dev={} ino={} size={} mode={:04o} nlink={}",
                        fd_stat.st_dev,
                        fd_stat.st_ino,
                        fd_stat.st_size,
                        fd_stat.st_mode & 0o777,
                        fd_stat.st_nlink
                    ),
                });
            }

            let c_part = os_str_to_cstring(OsStr::new(&staged.part_name), &staged.path)?;
            let Some(path_stat) = fstatat_nofollow(&stage_dir.fd, &c_part, &staged.path)? else {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: final_name.to_string(),
                    tensor: "<staged-file>".to_string(),
                    expected: "intact staged entry".to_string(),
                    actual: "staged entry removed before publication".to_string(),
                });
            };
            if is_symlink_stat(&path_stat) {
                return Err(ShardError::SymlinkNotAllowed(staged.path.clone()));
            }
            if (path_stat.st_mode & libc::S_IFMT) != libc::S_IFREG
                || (path_stat.st_mode & 0o777) != 0o400
                || path_stat.st_nlink != 1
                || stat_to_verified_inode(&path_stat) != pinned
            {
                return Err(ShardError::PayloadIntegrityMismatch {
                    shard_id: final_name.to_string(),
                    tensor: "<staged-file>".to_string(),
                    expected: format!("dev={} ino={} size={}", pinned.dev, pinned.ino, pinned.size),
                    actual: format!(
                        "dev={} ino={} size={} mode={:04o} nlink={}",
                        path_stat.st_dev,
                        path_stat.st_ino,
                        path_stat.st_size,
                        path_stat.st_mode & 0o777,
                        path_stat.st_nlink
                    ),
                });
            }

            let c_final = os_str_to_cstring(OsStr::new(final_name), &target)?;

            // 3. Link directly from the verified open descriptor on Linux via `/proc/self/fd/<fd>`
            //    so even a concurrent swap of `part_name` cannot publish a substituted inode.
            #[cfg(target_os = "linux")]
            let linked_via_fd = {
                let proc_fd = format!("/proc/self/fd/{}", staged.file.as_raw_fd());
                let c_proc_fd = CString::new(proc_fd).unwrap();
                // SAFETY: `self.fd` is valid and both C strings are NUL-terminated.
                let rc = unsafe {
                    libc::linkat(
                        libc::AT_FDCWD,
                        c_proc_fd.as_ptr(),
                        self.fd.as_raw_fd(),
                        c_final.as_ptr(),
                        libc::AT_SYMLINK_FOLLOW,
                    )
                };
                if rc == 0 {
                    true
                } else {
                    let err = std::io::Error::last_os_error();
                    let errno = err.raw_os_error();
                    if errno == Some(libc::EEXIST) {
                        if self.exists_no_follow(final_name)?.is_some() {
                            return Err(ShardError::AlreadyExists(target));
                        }
                        return Err(ShardError::AlreadyExists(target));
                    }
                    if errno == Some(libc::ENOENT) && Path::new("/proc/self/fd").is_dir() {
                        // `/proc/self/fd` exists, so ENOENT means the staged inode lost its link
                        // (e.g., concurrently unlinked/replaced before linkat).
                        return Err(ShardError::PayloadIntegrityMismatch {
                            shard_id: final_name.to_string(),
                            tensor: "<staged-file>".to_string(),
                            expected: "linked verified inode".to_string(),
                            actual: "staged entry unlinked concurrently".to_string(),
                        });
                    }
                    // Only fall back when `/proc/self/fd` is unavailable or restricted by container policy.
                    if matches!(
                        errno,
                        Some(libc::ENOENT | libc::EPERM | libc::EACCES | libc::ENOSYS)
                    ) {
                        false
                    } else {
                        return Err(ShardError::io(&target, err));
                    }
                }
            };

            #[cfg(not(target_os = "linux"))]
            let linked_via_fd = false;

            if !linked_via_fd {
                // SAFETY: `stage_dir.fd` and `self.fd` are valid and C strings are NUL-terminated.
                let rc = unsafe {
                    libc::linkat(
                        stage_dir.fd.as_raw_fd(),
                        c_part.as_ptr(),
                        self.fd.as_raw_fd(),
                        c_final.as_ptr(),
                        0,
                    )
                };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EEXIST) {
                        if self.exists_no_follow(final_name)?.is_some() {
                            return Err(ShardError::AlreadyExists(target));
                        }
                        return Err(ShardError::AlreadyExists(target));
                    }
                    return Err(ShardError::io(&target, err));
                }

                // Post-link identity check: confirm published entry matches the exact verified inode.
                let Some(pub_stat) = fstatat_nofollow(&self.fd, &c_final, &target)? else {
                    return Err(ShardError::PayloadIntegrityMismatch {
                        shard_id: final_name.to_string(),
                        tensor: "<published-file>".to_string(),
                        expected: "published entry".to_string(),
                        actual: "missing".to_string(),
                    });
                };
                let pub_id = stat_to_verified_inode(&pub_stat);
                if is_symlink_stat(&pub_stat)
                    || (pub_stat.st_mode & libc::S_IFMT) != libc::S_IFREG
                    || pub_id.dev != pinned.dev
                    || pub_id.ino != pinned.ino
                {
                    let _ = self.unlink_name(final_name);
                    return Err(ShardError::PayloadIntegrityMismatch {
                        shard_id: final_name.to_string(),
                        tensor: "<published-file>".to_string(),
                        expected: format!("dev={} ino={}", pinned.dev, pinned.ino),
                        actual: format!("dev={} ino={}", pub_stat.st_dev, pub_stat.st_ino),
                    });
                }
            }

            // 4. Restore the process umask-respecting mode (`0o644 & !umask`) on the published
            //    inode and unlink the staging name. Never widen permissions past the process umask.
            // SAFETY: `staged.file` is a valid open descriptor to the exact published inode.
            let chmod_rc = unsafe { libc::fchmod(staged.file.as_raw_fd(), staged.published_mode) };
            if chmod_rc < 0 {
                let err = std::io::Error::last_os_error();
                let _ = self.unlink_name(final_name);
                return Err(ShardError::io(&target, err));
            }

            let _ = stage_dir.unlink_name(&staged.part_name);
            self.sync_dir();
            Ok(())
        }

        /// Best-effort fsync of this directory descriptor for crash durability.
        pub fn sync_dir(&self) {
            // SAFETY: `self.fd` is a valid open directory descriptor.
            let _ = unsafe { libc::fsync(self.fd.as_raw_fd()) };
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use std::fs::{self, File, OpenOptions};
    use std::path::{Component, Path, PathBuf};
    use std::sync::atomic::Ordering;

    use super::{
        validate_safe_rel_path, validate_single_component_name, CheckedDir, EntryKind,
        PrivateStagingDir, StagedFile, TEMP_COUNTER,
    };
    use crate::error::{Result, ShardError};

    fn reject_symlink(path: &Path) -> Result<fs::Metadata> {
        let meta = fs::symlink_metadata(path).map_err(|e| ShardError::io(path, e))?;
        if meta.file_type().is_symlink() {
            return Err(ShardError::SymlinkNotAllowed(path.to_path_buf()));
        }
        Ok(meta)
    }

    impl StagedFile {
        pub(crate) fn pin_verified(&mut self, _stage_dir: &CheckedDir) -> Result<()> {
            Err(ShardError::UnsupportedPlatform(
                "handle-bound atomic staged publication requires Unix fd-anchored inode verification"
                    .to_string(),
            ))
        }
    }

    impl CheckedDir {
        pub fn open_existing(path: &Path) -> Result<Self> {
            if path.as_os_str().is_empty() {
                return Err(ShardError::UnsafePath {
                    path: String::new(),
                    reason: "directory path must not be empty".to_string(),
                });
            }
            let mut cur = PathBuf::new();
            for comp in path.components() {
                cur.push(comp.as_os_str());
                if matches!(comp, Component::Normal(_)) {
                    let meta = reject_symlink(&cur)?;
                    if !meta.is_dir() {
                        return Err(ShardError::Io {
                            path: cur,
                            source: std::io::Error::new(
                                std::io::ErrorKind::NotADirectory,
                                "not a directory",
                            ),
                        });
                    }
                }
            }
            let final_meta = reject_symlink(path)?;
            if !final_meta.is_dir() {
                return Err(ShardError::Io {
                    path: path.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotADirectory,
                        "not a directory",
                    ),
                });
            }
            Ok(Self {
                path: path.to_path_buf(),
            })
        }

        pub fn check_existing_ancestors_no_symlink(path: &Path) -> Result<()> {
            let mut cur = PathBuf::new();
            for comp in path.components() {
                cur.push(comp.as_os_str());
                if matches!(comp, Component::Normal(_)) {
                    match fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(ShardError::SymlinkNotAllowed(cur));
                            }
                            if !meta.is_dir() {
                                return Err(ShardError::Io {
                                    path: cur,
                                    source: std::io::Error::new(
                                        std::io::ErrorKind::NotADirectory,
                                        "not a directory",
                                    ),
                                });
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
                        Err(e) => return Err(ShardError::io(&cur, e)),
                    }
                }
            }
            Ok(())
        }

        pub fn ensure_dir_tree(path: &Path) -> Result<Self> {
            let mut cur = PathBuf::new();
            for comp in path.components() {
                cur.push(comp.as_os_str());
                if matches!(comp, Component::Normal(_)) {
                    match fs::symlink_metadata(&cur) {
                        Ok(meta) => {
                            if meta.file_type().is_symlink() {
                                return Err(ShardError::SymlinkNotAllowed(cur));
                            }
                            if !meta.is_dir() {
                                return Err(ShardError::Io {
                                    path: cur,
                                    source: std::io::Error::new(
                                        std::io::ErrorKind::AlreadyExists,
                                        "expected directory",
                                    ),
                                });
                            }
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                            fs::create_dir(&cur).map_err(|err| ShardError::io(&cur, err))?;
                        }
                        Err(e) => return Err(ShardError::io(&cur, e)),
                    }
                }
            }
            Self::open_existing(path)
        }

        pub fn open_subdir(&self, name: &str) -> Result<Self> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            Self::open_existing(&full)
        }

        pub fn ensure_subdir(&self, name: &str) -> Result<Self> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            Self::ensure_dir_tree(&full)
        }

        pub fn exists_no_follow(&self, name: &str) -> Result<Option<EntryKind>> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            match fs::symlink_metadata(&full) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() {
                        Err(ShardError::SymlinkNotAllowed(full))
                    } else if meta.is_file() {
                        Ok(Some(EntryKind::File))
                    } else if meta.is_dir() {
                        Ok(Some(EntryKind::Dir))
                    } else {
                        Ok(Some(EntryKind::Other))
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
                Err(e) => Err(ShardError::io(&full, e)),
            }
        }

        pub fn open_regular_name(&self, name: &str) -> Result<(PathBuf, File, u64)> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let meta = reject_symlink(&full)?;
            if !meta.is_file() {
                return Err(ShardError::NotARegularFile(full));
            }
            let file = OpenOptions::new()
                .read(true)
                .open(&full)
                .map_err(|e| ShardError::io(&full, e))?;
            let opened_meta = file.metadata().map_err(|e| ShardError::io(&full, e))?;
            if !opened_meta.is_file() {
                return Err(ShardError::NotARegularFile(full));
            }
            Ok((full, file, opened_meta.len()))
        }

        pub fn open_regular_rel(&self, rel: &str) -> Result<(PathBuf, File, u64)> {
            let _ = validate_safe_rel_path(rel)?;
            let mut cur = Self::open_existing(&self.path)?;
            let mut segments = rel.split('/').peekable();
            while let Some(seg) = segments.next() {
                if segments.peek().is_none() {
                    return cur.open_regular_name(seg);
                }
                cur = cur.open_subdir(seg)?;
            }
            Err(ShardError::UnsafePath {
                path: String::new(),
                reason: "empty relative path".to_string(),
            })
        }

        pub(crate) fn create_private_staging_dir(&self, prefix: &str) -> Result<PrivateStagingDir> {
            let pid = std::process::id();
            for _ in 0..64 {
                let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
                let dir_name = format!(".{prefix}.{pid}.{seq}");
                let full = self.path.join(&dir_name);
                validate_single_component_name(&dir_name, &full)?;
                match fs::create_dir(&full) {
                    Ok(()) => {
                        let dir = Self::open_existing(&full)?;
                        return Ok(PrivateStagingDir { dir_name, dir });
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(ShardError::io(&full, e)),
                }
            }
            Err(ShardError::AlreadyExists(self.path.join(prefix)))
        }

        pub(crate) fn remove_empty_subdir(&self, name: &str) -> Result<()> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            fs::remove_dir(&full).map_err(|e| ShardError::io(&full, e))
        }

        pub(crate) fn create_exclusive_staged(&self, base_name: &str) -> Result<StagedFile> {
            let ctx = self.path.join(base_name);
            validate_single_component_name(base_name, &ctx)?;
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let part_name = format!(".{base_name}.{pid}.{seq}.part");
            let full = self.path.join(&part_name);
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create_new(true)
                .open(&full)
                .map_err(|e| ShardError::io(&full, e))?;
            Ok(StagedFile {
                part_name,
                path: full,
                file,
            })
        }

        pub fn unlink_name(&self, name: &str) -> Result<()> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            fs::remove_file(&full).map_err(|e| ShardError::io(&full, e))
        }

        pub(crate) fn publish_staged_noclobber(
            &self,
            _stage_dir: &CheckedDir,
            _staged: &StagedFile,
            _final_name: &str,
        ) -> Result<()> {
            Err(ShardError::UnsupportedPlatform(
                "handle-bound atomic staged publication requires Unix fd-anchored inode verification"
                    .to_string(),
            ))
        }

        pub fn sync_dir(&self) {}
    }
}

/// Verify ALL ancestors of `root` and every path component of `rel` under `root` are not symlinks,
/// enforcing relative path bounds and walking lazily without collecting into a vector (`INV-7`, `S2`).
/// Returns the joined full path on success.
pub fn check_no_symlinks(root: &Path, rel: &Path) -> Result<PathBuf> {
    if rel.as_os_str().len() > MAX_REL_PATH_BYTES {
        return Err(ShardError::UnsafePath {
            path: truncate_path_for_error(&rel.to_string_lossy()),
            reason: format!(
                "relative path length {} exceeds maximum allowed {MAX_REL_PATH_BYTES} bytes",
                rel.as_os_str().len()
            ),
        });
    }

    let mut cur_dir = CheckedDir::open_existing(root)?;
    let mut comps = rel.components().peekable();
    if comps.peek().is_none() {
        return Ok(cur_dir.path().to_path_buf());
    }

    let mut depth: usize = 0;
    while let Some(comp) = comps.next() {
        depth += 1;
        if depth > MAX_REL_PATH_DEPTH {
            return Err(ShardError::UnsafePath {
                path: truncate_path_for_error(&rel.to_string_lossy()),
                reason: format!("path depth exceeds maximum allowed {MAX_REL_PATH_DEPTH}"),
            });
        }
        let name = match comp {
            Component::Normal(s) => {
                if s.len() > MAX_PATH_COMPONENT_BYTES {
                    return Err(ShardError::UnsafePath {
                        path: truncate_path_for_error(&rel.to_string_lossy()),
                        reason: format!(
                            "component length {} exceeds maximum allowed {MAX_PATH_COMPONENT_BYTES} bytes",
                            s.len()
                        ),
                    });
                }
                s.to_str().ok_or_else(|| ShardError::UnsafePath {
                    path: truncate_path_for_error(&rel.to_string_lossy()),
                    reason: "non-UTF-8 component during symlink check".to_string(),
                })?
            }
            _ => {
                return Err(ShardError::UnsafePath {
                    path: truncate_path_for_error(&rel.to_string_lossy()),
                    reason: "non-normal component during symlink check".to_string(),
                });
            }
        };

        if comps.peek().is_none() {
            return match cur_dir.exists_no_follow(name)? {
                Some(_) => Ok(cur_dir.path().join(name)),
                None => Err(ShardError::Io {
                    path: cur_dir.path().join(name),
                    source: std::io::Error::new(std::io::ErrorKind::NotFound, "path not found"),
                }),
            };
        }

        cur_dir = cur_dir.open_subdir(name)?;
    }

    Ok(cur_dir.path().to_path_buf())
}

/// Open a regular file at `root/rel` without allowing symlinks on any ancestor of `root`,
/// any component of `rel`, or the target file.
pub fn open_regular_file_no_symlink(root: &Path, rel: &str) -> Result<(PathBuf, File, u64)> {
    let dir = CheckedDir::open_existing(root)?;
    dir.open_regular_rel(rel)
}

/// Open a standalone file path directly, walking ALL parent directory components without
/// following symlinks and opening the target file anchored to its checked parent directory.
pub(crate) fn open_standalone_regular_file_anchored(
    path: &Path,
) -> Result<(CheckedDir, PathBuf, File, u64)> {
    let parent = normalized_parent_dir(path)?;
    let file_name = extract_normal_file_name(path)?;
    let parent_dir = CheckedDir::open_existing(parent)?;
    let (full_path, file, len) = parent_dir.open_regular_name(file_name)?;
    Ok((parent_dir, full_path, file, len))
}

/// Atomically write a file inside an anchored `CheckedDir` using an owner-isolated private
/// staging directory, an exclusive `O_RDWR` staged file descriptor kept open across write,
/// `sync_all()`, verification, inode pinning, and atomic NO-CLOBBER descriptor-bound publication.
/// Always cleans up the staged file and private staging directory on both success and failure (`INV-2`, `INV-7`, `R14`).
pub(crate) fn atomic_write_staged_noclobber<T, W, V, H>(
    dir: &CheckedDir,
    file_name: &str,
    writer: W,
    post_write_verify: V,
    before_publish_hook: H,
) -> Result<T>
where
    W: FnOnce(&mut File, &Path) -> Result<T>,
    V: FnOnce(&mut File, &Path, &T) -> Result<()>,
    H: FnOnce(&Path) -> Result<()>,
{
    let target = dir.path().join(file_name);
    if dir.exists_no_follow(file_name)?.is_some() {
        return Err(ShardError::AlreadyExists(target));
    }

    let stage = dir.create_private_staging_dir("pu-stage")?;
    let mut staged = match stage.dir.create_exclusive_staged(file_name) {
        Ok(s) => s,
        Err(e) => {
            let _ = dir.remove_empty_subdir(&stage.dir_name);
            return Err(e);
        }
    };

    let res = (|| -> Result<T> {
        let out = writer(&mut staged.file, &staged.path)?;
        staged
            .file
            .sync_all()
            .map_err(|e| ShardError::io(&staged.path, e))?;
        post_write_verify(&mut staged.file, &staged.path, &out)?;
        staged.pin_verified(&stage.dir)?;
        before_publish_hook(&staged.path)?;
        dir.publish_staged_noclobber(&stage.dir, &staged, file_name)?;
        Ok(out)
    })();

    if res.is_err() {
        let _ = stage.dir.unlink_name(&staged.part_name);
    }
    drop(staged);
    let _ = dir.remove_empty_subdir(&stage.dir_name);

    res
}

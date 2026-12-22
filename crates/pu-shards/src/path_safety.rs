use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::AtomicU64;

use crate::error::{Result, ShardError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Windows reserved device names (case-insensitive stem check).
const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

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

/// Read an opened file up to `max_bytes` fail-closed (`INV-7`, `S2`).
///
/// Checks `opened_len > max_bytes` BEFORE reading or allocating, and bounds the read
/// with `take(max_bytes + 1)` so concurrent file growth cannot cause unbounded memory use.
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
    let limit = max_bytes
        .checked_add(1)
        .ok_or(ShardError::ArithmeticOverflow("bounded read limit"))?;
    let initial_cap = opened_len.min(1024 * 1024) as usize;
    let mut buf = Vec::with_capacity(initial_cap);
    file.take(limit)
        .read_to_end(&mut buf)
        .map_err(|e| ShardError::io(path, e))?;
    if (buf.len() as u64) > max_bytes {
        return Err(ShardError::FileTooLarge {
            path: path.to_path_buf(),
            size: buf.len() as u64,
            max: max_bytes,
        });
    }
    Ok(buf)
}

/// Validate a manifest-supplied relative path against traversal, absolute paths,
/// backslashes, control characters, NUL bytes, and Windows reserved device names (`S2`).
pub fn validate_safe_rel_path(rel: &str) -> Result<PathBuf> {
    if rel.is_empty() {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "path must not be empty".to_string(),
        });
    }

    if rel.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f) {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "path contains NUL or control characters".to_string(),
        });
    }

    if rel.contains('\\') {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "backslashes are forbidden".to_string(),
        });
    }

    if rel.starts_with('/') || rel.ends_with('/') {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "leading or trailing slash is forbidden".to_string(),
        });
    }

    if rel.contains(':') {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "colons are forbidden".to_string(),
        });
    }

    let mut normalized = PathBuf::new();
    for segment in rel.split('/') {
        if segment.is_empty() {
            return Err(ShardError::UnsafePath {
                path: rel.to_string(),
                reason: "empty path component (double slash)".to_string(),
            });
        }
        if segment == "." || segment == ".." {
            return Err(ShardError::UnsafePath {
                path: rel.to_string(),
                reason: format!("dot traversal component '{segment}' is forbidden"),
            });
        }
        if segment.ends_with('.') || segment.ends_with(' ') {
            return Err(ShardError::UnsafePath {
                path: rel.to_string(),
                reason: format!("component '{segment}' ends with dot or space"),
            });
        }

        let stem = segment.split('.').next().unwrap_or(segment);
        let upper = stem.to_ascii_uppercase();
        if WINDOWS_RESERVED.contains(&upper.as_str()) {
            return Err(ShardError::UnsafePath {
                path: rel.to_string(),
                reason: format!("component '{segment}' uses reserved device name '{upper}'"),
            });
        }

        normalized.push(segment);
    }

    // Double-check via std::path::Path components.
    if normalized.is_absolute()
        || normalized
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(ShardError::UnsafePath {
            path: rel.to_string(),
            reason: "path contains non-normal component".to_string(),
        });
    }

    Ok(normalized)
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
        validate_safe_rel_path, validate_single_component_name, CheckedDir, EntryKind, TEMP_COUNTER,
    };
    use crate::error::{Result, ShardError};
    use std::sync::atomic::Ordering;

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

        /// Open an immediate child regular file anchored to this directory with `O_NOFOLLOW`.
        pub fn open_regular_name(&self, name: &str) -> Result<(PathBuf, File, u64)> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            let c = os_str_to_cstring(OsStr::new(name), &full)?;
            let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
            // SAFETY: `self.fd` is valid and `c` is NUL-terminated.
            let raw = unsafe { libc::openat(self.fd.as_raw_fd(), c.as_ptr(), flags) };
            if raw < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::ELOOP) {
                    return Err(ShardError::SymlinkNotAllowed(full));
                }
                return Err(ShardError::io(&full, err));
            }
            // SAFETY: `raw` is a newly opened valid descriptor owned exclusively by us.
            let file = unsafe { File::from_raw_fd(raw) };
            let meta = file.metadata().map_err(|e| ShardError::io(&full, e))?;
            if !meta.is_file() {
                return Err(ShardError::NotARegularFile(full));
            }
            Ok((full, file, meta.len()))
        }

        /// Open a regular file at validated relative path `rel` under this anchored directory.
        pub fn open_regular_rel(&self, rel: &str) -> Result<(PathBuf, File, u64)> {
            let rel_path = validate_safe_rel_path(rel)?;
            let comps: Vec<&str> = rel_path
                .components()
                .map(|c| match c {
                    Component::Normal(s) => s.to_str().ok_or_else(|| ShardError::UnsafePath {
                        path: rel.to_string(),
                        reason: "non-UTF-8 relative component".to_string(),
                    }),
                    _ => Err(ShardError::UnsafePath {
                        path: rel.to_string(),
                        reason: "non-normal relative component".to_string(),
                    }),
                })
                .collect::<Result<Vec<_>>>()?;

            let Some((&file_name, parent_dirs)) = comps.split_last() else {
                return Err(ShardError::UnsafePath {
                    path: rel.to_string(),
                    reason: "relative path is empty".to_string(),
                });
            };

            if parent_dirs.is_empty() {
                return self.open_regular_name(file_name);
            }

            let mut cur = self.open_subdir(parent_dirs[0])?;
            for &sub in &parent_dirs[1..] {
                cur = cur.open_subdir(sub)?;
            }
            cur.open_regular_name(file_name)
        }

        /// Create an exclusive `.part` staging file anchored inside this directory.
        pub fn create_exclusive_part(&self, base_name: &str) -> Result<(String, PathBuf, File)> {
            let ctx = self.path.join(base_name);
            validate_single_component_name(base_name, &ctx)?;
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let part_name = format!(".{base_name}.{pid}.{seq}.part");
            let full = self.path.join(&part_name);
            let c = os_str_to_cstring(OsStr::new(&part_name), &full)?;
            let flags =
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC;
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
            Ok((part_name, full, file))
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

        /// Atomically publish `part_name` -> `final_name` with strict NO-CLOBBER semantics (`INV-2`, `INV-7`).
        ///
        /// Refuses to overwrite any existing regular file, directory, or symlink.
        /// Uses POSIX `linkat` + `unlinkat` anchored to `self.fd`.
        pub fn publish_part_noclobber(&self, part_name: &str, final_name: &str) -> Result<()> {
            let target = self.path.join(final_name);
            validate_single_component_name(part_name, &self.path.join(part_name))?;
            validate_single_component_name(final_name, &target)?;

            if self.exists_no_follow(final_name)?.is_some() {
                return Err(ShardError::AlreadyExists(target));
            }

            let c_part = os_str_to_cstring(OsStr::new(part_name), &self.path.join(part_name))?;
            let c_final = os_str_to_cstring(OsStr::new(final_name), &target)?;

            // SAFETY: `self.fd` is valid and both C strings are NUL-terminated.
            let rc = unsafe {
                libc::linkat(
                    self.fd.as_raw_fd(),
                    c_part.as_ptr(),
                    self.fd.as_raw_fd(),
                    c_final.as_ptr(),
                    0,
                )
            };
            if rc < 0 {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() == Some(libc::EEXIST) {
                    // Distinguish symlink vs existing file/dir cleanly.
                    if self.exists_no_follow(final_name)?.is_some() {
                        return Err(ShardError::AlreadyExists(target));
                    }
                    return Err(ShardError::AlreadyExists(target));
                }
                return Err(ShardError::io(&target, err));
            }

            self.unlink_name(part_name)?;
            self.sync_dir();
            Ok(())
        }

        /// Atomically publish `part_name` -> `final_name`, allowing replacement of an existing
        /// regular file while strictly refusing symlinks or non-regular files.
        pub fn publish_part_replace(&self, part_name: &str, final_name: &str) -> Result<()> {
            let target = self.path.join(final_name);
            validate_single_component_name(part_name, &self.path.join(part_name))?;
            validate_single_component_name(final_name, &target)?;

            match self.exists_no_follow(final_name)? {
                None | Some(EntryKind::File) => {}
                Some(EntryKind::Dir | EntryKind::Other) => {
                    return Err(ShardError::NotARegularFile(target));
                }
            }

            let c_part = os_str_to_cstring(OsStr::new(part_name), &self.path.join(part_name))?;
            let c_final = os_str_to_cstring(OsStr::new(final_name), &target)?;

            // SAFETY: `self.fd` is valid and both C strings are NUL-terminated.
            let rc = unsafe {
                libc::renameat(
                    self.fd.as_raw_fd(),
                    c_part.as_ptr(),
                    self.fd.as_raw_fd(),
                    c_final.as_ptr(),
                )
            };
            if rc < 0 {
                return Err(ShardError::io(&target, std::io::Error::last_os_error()));
            }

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
        validate_safe_rel_path, validate_single_component_name, CheckedDir, EntryKind, TEMP_COUNTER,
    };
    use crate::error::{Result, ShardError};

    fn reject_symlink(path: &Path) -> Result<fs::Metadata> {
        let meta = fs::symlink_metadata(path).map_err(|e| ShardError::io(path, e))?;
        if meta.file_type().is_symlink() {
            return Err(ShardError::SymlinkNotAllowed(path.to_path_buf()));
        }
        Ok(meta)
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
            let rel_path = validate_safe_rel_path(rel)?;
            let mut cur = Self::open_existing(&self.path)?;
            let comps: Vec<&str> = rel_path
                .components()
                .map(|c| match c {
                    Component::Normal(s) => s.to_str().ok_or_else(|| ShardError::UnsafePath {
                        path: rel.to_string(),
                        reason: "non-UTF-8 relative component".to_string(),
                    }),
                    _ => Err(ShardError::UnsafePath {
                        path: rel.to_string(),
                        reason: "non-normal relative component".to_string(),
                    }),
                })
                .collect::<Result<Vec<_>>>()?;
            let (&file_name, parent_dirs) =
                comps.split_last().ok_or_else(|| ShardError::UnsafePath {
                    path: rel.to_string(),
                    reason: "empty relative path".to_string(),
                })?;
            for &sub in parent_dirs {
                cur = cur.open_subdir(sub)?;
            }
            cur.open_regular_name(file_name)
        }

        pub fn create_exclusive_part(&self, base_name: &str) -> Result<(String, PathBuf, File)> {
            let ctx = self.path.join(base_name);
            validate_single_component_name(base_name, &ctx)?;
            let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let part_name = format!(".{base_name}.{pid}.{seq}.part");
            let full = self.path.join(&part_name);
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&full)
                .map_err(|e| ShardError::io(&full, e))?;
            Ok((part_name, full, file))
        }

        pub fn unlink_name(&self, name: &str) -> Result<()> {
            let full = self.path.join(name);
            validate_single_component_name(name, &full)?;
            fs::remove_file(&full).map_err(|e| ShardError::io(&full, e))
        }

        pub fn publish_part_noclobber(&self, part_name: &str, final_name: &str) -> Result<()> {
            let target = self.path.join(final_name);
            if self.exists_no_follow(final_name)?.is_some() {
                return Err(ShardError::AlreadyExists(target));
            }
            fs::hard_link(self.path.join(part_name), &target).map_err(|e| {
                if e.kind() == std::io::ErrorKind::AlreadyExists {
                    ShardError::AlreadyExists(target.clone())
                } else {
                    ShardError::io(&target, e)
                }
            })?;
            self.unlink_name(part_name)?;
            Ok(())
        }

        pub fn publish_part_replace(&self, part_name: &str, final_name: &str) -> Result<()> {
            let target = self.path.join(final_name);
            match self.exists_no_follow(final_name)? {
                None | Some(EntryKind::File) => {}
                Some(EntryKind::Dir | EntryKind::Other) => {
                    return Err(ShardError::NotARegularFile(target));
                }
            }
            fs::rename(self.path.join(part_name), &target).map_err(|e| ShardError::io(&target, e))
        }

        pub fn sync_dir(&self) {}
    }
}

/// Verify ALL ancestors of `root` and every path component of `rel` under `root` are not symlinks.
/// Returns the joined full path on success.
pub fn check_no_symlinks(root: &Path, rel: &Path) -> Result<PathBuf> {
    let mut cur_dir = CheckedDir::open_existing(root)?;
    let comps: Vec<&str> = rel
        .components()
        .map(|c| match c {
            Component::Normal(s) => s.to_str().ok_or_else(|| ShardError::UnsafePath {
                path: rel.display().to_string(),
                reason: "non-UTF-8 component during symlink check".to_string(),
            }),
            _ => Err(ShardError::UnsafePath {
                path: rel.display().to_string(),
                reason: "non-normal component during symlink check".to_string(),
            }),
        })
        .collect::<Result<Vec<_>>>()?;

    if comps.is_empty() {
        return Ok(cur_dir.path().to_path_buf());
    }

    let (&last, parents) = comps.split_last().unwrap();
    for &p in parents {
        cur_dir = cur_dir.open_subdir(p)?;
    }

    match cur_dir.exists_no_follow(last)? {
        Some(_) => Ok(cur_dir.path().join(last)),
        None => Err(ShardError::Io {
            path: cur_dir.path().join(last),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "path not found"),
        }),
    }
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

/// Atomically write a file inside an anchored `CheckedDir` via an exclusive `.part` staging file,
/// `sync_all()`, verification callback anchored to the same `CheckedDir`, then atomic publication.
/// Always removes the `.part` file on error (`INV-7`, `R14`).
pub(crate) fn atomic_write_file_in_dir<T, W, V>(
    dir: &CheckedDir,
    file_name: &str,
    noclobber: bool,
    writer: W,
    post_write_verify: V,
) -> Result<T>
where
    W: FnOnce(&mut File, &Path) -> Result<T>,
    V: FnOnce(&CheckedDir, &str, &T) -> Result<()>,
{
    let target = dir.path().join(file_name);
    match dir.exists_no_follow(file_name)? {
        None => {}
        Some(_) if noclobber => return Err(ShardError::AlreadyExists(target)),
        Some(EntryKind::File) => {}
        Some(EntryKind::Dir | EntryKind::Other) => return Err(ShardError::NotARegularFile(target)),
    }

    let (part_name, part_path, mut part_file) = dir.create_exclusive_part(file_name)?;

    let write_res = (|| -> Result<T> {
        let out = writer(&mut part_file, &part_path)?;
        part_file
            .sync_all()
            .map_err(|e| ShardError::io(&part_path, e))?;
        drop(part_file);
        post_write_verify(dir, &part_name, &out)?;
        if noclobber {
            dir.publish_part_noclobber(&part_name, file_name)?;
        } else {
            dir.publish_part_replace(&part_name, file_name)?;
        }
        Ok(out)
    })();

    if write_res.is_err() {
        let _ = dir.unlink_name(&part_name);
    }

    write_res
}

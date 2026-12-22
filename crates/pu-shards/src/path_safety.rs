use std::fs::{self, File, OpenOptions};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::error::{Result, ShardError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Windows reserved device names (case-insensitive stem check).
const WINDOWS_RESERVED: &[&str] = &[
    "CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8",
    "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
];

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

/// Reject a path immediately if `symlink_metadata` reports it is a symlink.
pub fn reject_if_symlink(path: &Path) -> Result<fs::Metadata> {
    let meta = fs::symlink_metadata(path).map_err(|e| ShardError::io(path, e))?;
    if meta.file_type().is_symlink() {
        return Err(ShardError::SymlinkNotAllowed(path.to_path_buf()));
    }
    Ok(meta)
}

/// Verify `root` and every path component of `rel` under `root` are not symlinks.
/// Returns the joined full path on success.
pub fn check_no_symlinks(root: &Path, rel: &Path) -> Result<PathBuf> {
    let root_meta = reject_if_symlink(root)?;
    if !root_meta.is_dir() {
        return Err(ShardError::Io {
            path: root.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::NotADirectory, "root is not a directory"),
        });
    }

    let mut cur = root.to_path_buf();
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                cur.push(part);
                reject_if_symlink(&cur)?;
            }
            _ => {
                return Err(ShardError::UnsafePath {
                    path: rel.display().to_string(),
                    reason: "non-normal component during symlink check".to_string(),
                });
            }
        }
    }

    Ok(cur)
}

/// Ensure a directory (and any missing subdirectories under `root`) exists without traversing symlinks.
pub fn ensure_dir_no_symlink(root: &Path, rel_dir: &Path) -> Result<PathBuf> {
    if !root.exists() {
        fs::create_dir_all(root).map_err(|e| ShardError::io(root, e))?;
    }
    let root_meta = reject_if_symlink(root)?;
    if !root_meta.is_dir() {
        return Err(ShardError::Io {
            path: root.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::NotADirectory, "root is not a directory"),
        });
    }

    let mut cur = root.to_path_buf();
    for comp in rel_dir.components() {
        match comp {
            Component::Normal(part) => {
                cur.push(part);
                match fs::symlink_metadata(&cur) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() {
                            return Err(ShardError::SymlinkNotAllowed(cur));
                        }
                        if !meta.is_dir() {
                            return Err(ShardError::Io {
                                path: cur.clone(),
                                source: std::io::Error::new(
                                    std::io::ErrorKind::AlreadyExists,
                                    "expected directory, found non-directory",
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
            _ => {
                return Err(ShardError::UnsafePath {
                    path: rel_dir.display().to_string(),
                    reason: "non-normal component during directory creation".to_string(),
                });
            }
        }
    }

    Ok(cur)
}

/// Open a regular file at `root/rel` without allowing symlinks on any component or the target file.
pub fn open_regular_file_no_symlink(root: &Path, rel: &str) -> Result<(PathBuf, File, u64)> {
    let rel_path = validate_safe_rel_path(rel)?;
    let full_path = check_no_symlinks(root, &rel_path)?;

    let meta = fs::symlink_metadata(&full_path).map_err(|e| ShardError::io(&full_path, e))?;
    if meta.file_type().is_symlink() {
        return Err(ShardError::SymlinkNotAllowed(full_path));
    }
    if !meta.is_file() {
        return Err(ShardError::NotARegularFile(full_path));
    }

    let file = open_file_nofollow(&full_path)?;
    let opened_meta = file.metadata().map_err(|e| ShardError::io(&full_path, e))?;
    if !opened_meta.is_file() {
        return Err(ShardError::NotARegularFile(full_path));
    }

    Ok((full_path, file, opened_meta.len()))
}

/// Open a standalone file path directly, rejecting symlinks on the target file itself
/// and its immediate parent directory.
pub fn open_standalone_regular_file_no_symlink(path: &Path) -> Result<(File, u64)> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            let parent_meta = reject_if_symlink(parent)?;
            if !parent_meta.is_dir() {
                return Err(ShardError::Io {
                    path: parent.to_path_buf(),
                    source: std::io::Error::new(
                        std::io::ErrorKind::NotADirectory,
                        "parent is not a directory",
                    ),
                });
            }
        }
    }

    let meta = reject_if_symlink(path)?;
    if !meta.is_file() {
        return Err(ShardError::NotARegularFile(path.to_path_buf()));
    }

    let file = open_file_nofollow(path)?;
    let opened_meta = file.metadata().map_err(|e| ShardError::io(path, e))?;
    if !opened_meta.is_file() {
        return Err(ShardError::NotARegularFile(path.to_path_buf()));
    }

    Ok((file, opened_meta.len()))
}

fn open_file_nofollow(path: &Path) -> Result<File> {
    let opts = OpenOptions::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // O_NOFOLLOW is platform-specific on Unix; check symlink_metadata first and
        // pass the standard flag on Linux/macOS to close the TOCTOU window.
        #[cfg(target_os = "linux")]
        const O_NOFOLLOW: i32 = 0o400_000;
        #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd", target_os = "netbsd"))]
        const O_NOFOLLOW: i32 = 0x0100;

        let mut opts = opts;
        opts.read(true);
        #[cfg(any(
            target_os = "linux",
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        opts.custom_flags(O_NOFOLLOW);

        opts.open(path).map_err(|e| {
            // ELOOP indicates symlink was encountered atomically at open().
            if e.raw_os_error() == Some(40) || e.raw_os_error() == Some(62) {
                ShardError::SymlinkNotAllowed(path.to_path_buf())
            } else {
                ShardError::io(path, e)
            }
        })
    }

    #[cfg(not(unix))]
    {
        let mut opts = opts;
        opts.read(true)
            .open(path)
            .map_err(|e| ShardError::io(path, e))
    }
}

/// Atomically write a file via an exclusive `.part` staging file (`create_new(true)`),
/// `sync_all()`, optional verification callback on the staged `.part` path, then atomic `rename()`.
/// Always removes the `.part` file on error (`INV-7`, `R14`).
pub fn atomic_write_file<T, W, V>(
    target: &Path,
    writer: W,
    post_write_verify: V,
) -> Result<T>
where
    W: FnOnce(&mut File) -> Result<T>,
    V: FnOnce(&Path, &T) -> Result<()>,
{
    let parent = target.parent().ok_or_else(|| ShardError::UnsafePath {
        path: target.display().to_string(),
        reason: "target path has no parent directory".to_string(),
    })?;

    if !parent.as_os_str().is_empty() {
        let parent_meta = reject_if_symlink(parent)?;
        if !parent_meta.is_dir() {
            return Err(ShardError::Io {
                path: parent.to_path_buf(),
                source: std::io::Error::new(
                    std::io::ErrorKind::NotADirectory,
                    "target parent is not a directory",
                ),
            });
        }
    }

    if let Ok(meta) = fs::symlink_metadata(target) {
        if meta.file_type().is_symlink() {
            return Err(ShardError::SymlinkNotAllowed(target.to_path_buf()));
        }
    }

    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| ShardError::UnsafePath {
            path: target.display().to_string(),
            reason: "target has invalid UTF-8 filename".to_string(),
        })?;

    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let part_path = parent.join(format!(".{file_name}.{pid}.{seq}.part"));

    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&part_path)
        .map_err(|e| ShardError::io(&part_path, e))?;

    let write_res = (|| -> Result<T> {
        let out = writer(&mut file)?;
        file.sync_all().map_err(|e| ShardError::io(&part_path, e))?;
        drop(file);
        post_write_verify(&part_path, &out)?;
        fs::rename(&part_path, target).map_err(|e| ShardError::io(target, e))?;
        // Best-effort parent directory fsync for crash durability.
        if !parent.as_os_str().is_empty() {
            if let Ok(dir) = File::open(parent) {
                let _ = dir.sync_all();
            }
        }
        Ok(out)
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&part_path);
    }

    write_res
}

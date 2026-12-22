use super::*;
use std::{
    fs,
    os::unix::fs::{symlink, MetadataExt, PermissionsExt},
};

fn create(path: &Path) -> CommitJournal {
    CommitJournal::create(path, [2; 32], [3; 32], 2, &[1, 3, 5]).unwrap()
}

#[test]
fn private_exclusive_regular_file_only() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let journal = create(&path);
    assert_eq!(fs::metadata(&path).unwrap().mode() & 0o7777, 0o600);
    assert!(matches!(
        CommitJournal::recover(&path),
        Err(ClientError::JournalIo)
    ));
    assert!(CommitJournal::create(&path, [0; 32], [0; 32], 1, &[1]).is_err());
    drop(journal);
    let link = dir.path().join("link");
    symlink(&path, &link).unwrap();
    assert!(CommitJournal::recover(&link).is_err());
    let alias = dir.path().join("alias");
    symlink(dir.path(), &alias).unwrap();
    assert!(CommitJournal::recover(alias.join("journal")).is_err());
    assert!(CommitJournal::create(&alias.join("another"), [0; 32], [0; 32], 1, &[1]).is_err());
    assert!(!dir.path().join("another").exists());
    let hard = dir.path().join("hard");
    fs::hard_link(&path, &hard).unwrap();
    assert!(CommitJournal::recover(&path).is_err());
    fs::remove_file(hard).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o640)).unwrap();
    assert!(CommitJournal::recover(&path).is_err());
    assert!(CommitJournal::recover(dir.path()).is_err());
}

#[test]
fn writer_releases_lock_even_with_pending_exec() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let journal = create(&path);
    // A concurrent spawn holds another reference to the open file description
    // between fork and exec, even with O_CLOEXEC. Hold that window open.
    let inherited = journal.file.try_clone().unwrap();
    assert!(matches!(CommitJournal::recover(&path), Err(IO)));
    drop(journal);
    let resumed = CommitJournal::recover(&path).unwrap();
    drop(inherited);
    assert!(matches!(CommitJournal::recover(&path), Err(IO)));
    drop(resumed);
    CommitJournal::recover(&path).unwrap();
}

#[test]
fn immediate_recovery_during_parallel_spawn() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    drop(create(&path));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            for _ in 0..64 {
                assert!(std::process::Command::new("true")
                    .status()
                    .unwrap()
                    .success());
            }
        });
        for _ in 0..512 {
            CommitJournal::recover(&path).unwrap();
        }
    });
}

#[test]
fn active_writer_rejects_external_append_truncation_link_or_mode_change() {
    for fault in ["append", "truncate", "link", "chmod"] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("journal");
        let mut journal = create(&path);
        match fault {
            "append" => fs::OpenOptions::new()
                .append(true)
                .open(&path)
                .unwrap()
                .write_all(b"PUJ")
                .unwrap(),
            "truncate" => drop(File::create(&path).unwrap()),
            "link" => fs::hard_link(&path, dir.path().join("alias")).unwrap(),
            _ => fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap(),
        }
        let before = fs::read(&path).unwrap();
        assert_eq!(journal.commit(7, &[[1; 32]; 2]), Err(IO));
        assert!(journal.snapshot().generated_tokens().is_empty());
        assert!(fs::read(&path).unwrap() == before);
    }
}

#[test]
fn active_writer_rechecks_parent_components_before_appending() {
    let dir = tempfile::tempdir().unwrap();
    let parent = dir.path().join("session");
    let moved = dir.path().join("moved");
    fs::create_dir(&parent).unwrap();
    let path = parent.join("journal");
    let mut journal = create(&path);
    let before = fs::read(&path).unwrap();
    fs::rename(&parent, &moved).unwrap();
    // The path still resolves to the *same* inode, but recovery would refuse
    // the new symlink. A successful fsync here must not authorize a reveal.
    symlink(&moved, &parent).unwrap();
    assert_eq!(journal.commit(7, &[[1; 32]; 2]), Err(IO));
    assert!(journal.snapshot().generated_tokens().is_empty());
    assert!(fs::read(&path).unwrap() == before);
}

#[test]
fn active_writer_rejects_same_length_external_rewrite() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let mut journal = create(&path);
    let mut bytes = fs::read(&path).unwrap();
    bytes[HEADER] ^= 1;
    fs::write(&path, &bytes).unwrap();
    // Force a distinct timestamp even on coarse-grained filesystems.
    File::options()
        .write(true)
        .open(&path)
        .unwrap()
        .set_modified(std::time::UNIX_EPOCH)
        .unwrap();
    assert_eq!(journal.commit(7, &[[1; 32]; 2]), Err(IO));
    assert!(journal.snapshot().generated_tokens().is_empty());
    assert!(fs::read(&path).unwrap() == bytes);
}

#[test]
fn recovered_writer_rejects_a_different_valid_chain_before_rotation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let other = dir.path().join("other");
    for file in [&path, &other] {
        let mut journal = create(file);
        journal.commit(7, &[[4; 32]; 2]).unwrap();
    }
    let mut journal = CommitJournal::recover(&path).unwrap();
    let replacement = fs::read(&other).unwrap();
    let file = File::options().write(true).open(&path).unwrap();
    let original = file.metadata().unwrap();
    assert_eq!(replacement.len() as u64, original.len());
    (&file).write_all(&replacement).unwrap();
    file.set_modified(original.modified().unwrap()).unwrap();
    file.sync_all().unwrap();
    assert_eq!(journal.rotate(Some([6; 32])), Err(IO));
    assert_eq!(journal.snapshot().generation, 0);
    assert!(journal.snapshot().banned_peers.is_empty());
    assert!(fs::read(&path).unwrap() == replacement);
    drop(journal);
    // Both chains are well-formed. Only one was sealed by this writer.
    CommitJournal::recover(&path).unwrap();
}

#[test]
fn every_torn_ban_offset_preserves_the_prior_generation() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let mut journal = create(&path);
    journal.commit(7, &[[4; 32]; 2]).unwrap();
    let old_attempt = journal.snapshot().attempt_id;
    let prior = fs::read(&path).unwrap();
    journal.rotate(Some([3; 32])).unwrap();
    drop(journal);
    let full = fs::read(&path).unwrap();
    for end in prior.len()..full.len() {
        fs::write(&path, &full[..end]).unwrap();
        let journal = CommitJournal::recover(&path).unwrap();
        let s = journal.snapshot();
        assert!(s.generation == 0 && s.attempt_id == old_attempt);
        assert!(s.banned_peers.is_empty() && s.generated_tokens() == [7]);
        assert!(fs::read(&path).unwrap() == prior);
    }
}

#[test]
fn every_torn_commit_offset_recovers_then_appends() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let mut journal = create(&path);
    journal.commit(7, &[[4; 32], [5; 32]]).unwrap();
    journal.rotate(Some([6; 32])).unwrap();
    let nonce = journal.snapshot().session_nonce;
    let id = journal.snapshot().attempt_id;
    let prefix = fs::read(&path).unwrap();
    journal.commit(9, &[[7; 32], [8; 32]]).unwrap();
    drop(journal);
    let full = fs::read(&path).unwrap();
    for end in prefix.len()..full.len() {
        fs::write(&path, &full[..end]).unwrap();
        let mut recovered = CommitJournal::recover(&path).unwrap();
        let s = recovered.snapshot();
        assert!(fs::read(&path).unwrap() == prefix);
        assert!(
            s.session_nonce == nonce
                && s.model_id_hash == [2; 32]
                && s.generation == 1
                && s.attempt_id == id
        );
        assert!(
            s.committed_prefix == [1, 3, 5, 7]
                && s.sampler_state
                    == SamplerState {
                        seed: [3; 32],
                        draws: 1
                    }
        );
        assert!(s.kv_anchors == [[4; 32], [5; 32]] && s.banned_peers == [[6; 32]]);
        recovered.commit(9, &[[7; 32], [8; 32]]).unwrap();
        assert!(fs::read(&path).unwrap() == full);
    }
}

#[test]
fn bad_crc_bad_chain_corrupt_length_and_splice_are_not_torn_tails() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("journal");
    let mut journal = create(&path);
    let genesis = fs::read(&path).unwrap().len();
    journal.commit(7, &[[1; 32]; 2]).unwrap();
    let first = fs::read(&path).unwrap().len();
    journal.commit(9, &[[2; 32]; 2]).unwrap();
    drop(journal);
    let bytes = fs::read(&path).unwrap();
    let reject = |bad: &[u8]| {
        fs::write(&path, bad).unwrap();
        assert!(matches!(
            CommitJournal::recover(&path),
            Err(ClientError::CorruptJournal)
        ));
        assert!(fs::read(&path).unwrap() == bad);
    };
    reject(&bytes[..genesis - 1]);
    for pos in [
        0,
        HEADER,
        genesis + HEADER + 1,
        first + 4,
        first + 8,
        bytes.len() - 1,
    ] {
        let mut bad = bytes.clone();
        bad[pos] ^= 1;
        reject(&bad);
    }
    // Neither a consistent but impossible size nor a rotation relabeled as
    // a torn commit may cause truncation of an intact record.
    let mut bad = bytes.clone();
    let len = MAX_BODY as u32;
    bad[genesis + 4..genesis + 8].copy_from_slice(&len.to_le_bytes());
    bad[genesis + 8..genesis + HEADER].copy_from_slice(&(!len).to_le_bytes());
    reject(&bad);
    let mut bad = bytes[..first + HEADER + 1].to_vec();
    bad[first + HEADER] = 2;
    reject(&bad);
    // A valid chain with an invalid CRC still fails, and vice versa.
    let chain_start = bytes.len() - 32;
    let crc_start = chain_start - 4;
    let mut bad = bytes.clone();
    bad[crc_start] ^= 1;
    let updated = digest(
        bytes[first - 32..first].try_into().unwrap(),
        &bad[first..chain_start],
    );
    bad[chain_start..].copy_from_slice(&updated);
    reject(&bad);
    let mut bad = bytes.clone();
    bad[first + HEADER + 1] ^= 1;
    let crc = crc32c::crc32c(&bad[first..crc_start]);
    bad[crc_start..chain_start].copy_from_slice(&crc.to_le_bytes());
    reject(&bad);
    // Splice identical-layout records from a second, valid session.
    let other = dir.path().join("other");
    let mut second = create(&other);
    second.commit(7, &[[1; 32]; 2]).unwrap();
    reject(&[&bytes[..genesis], &fs::read(other).unwrap()[genesis..]].concat());
}

#[test]
fn successful_write_failed_sync_never_advances_snapshot_or_retries() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("private-prompt-canary");
    let mut journal = create(&path);
    // A pipe accepts write_all but not fsync. This exercises the actual I/O
    // error after the record left userspace, without a mock durability flag.
    let (mut reader, writer) = std::io::pipe().unwrap();
    journal.file = File::from(std::os::fd::OwnedFd::from(writer));
    let error = journal.commit(7, &[[1; 32]; 2]).unwrap_err();
    assert_eq!(error, ClientError::JournalIo);
    assert_eq!(
        format!("{error:?} {error}"),
        "JournalIo journal unavailable"
    );
    assert!(journal.snapshot().committed_prefix == [1, 3, 5]);
    assert_eq!(journal.snapshot().sampler_state.draws, 0);
    assert!(journal.poisoned);
    assert_eq!(journal.rotate(None), Err(ClientError::JournalIo));
    drop(journal);
    let mut record = vec![];
    reader.read_to_end(&mut record).unwrap();
    assert_eq!(record.len(), HEADER + 1 + 4 + 8 + 64 + TRAILER);
}

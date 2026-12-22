#![forbid(unsafe_code)]
mod support;
use pu_client::*;
use std::{
    env, fs,
    io::Write,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};
use support::*;

const PROMPT: &str = "PU!";
const STEPS: usize = 12;
const SEED: [u8; 32] = [29; 32];
#[derive(PartialEq, Eq)]
struct Run {
    ids: Vec<u32>,
    anchors: Vec<Vec<[u8; 32]>>,
}

fn run(mut farm: Farm, fault: &str) -> Run {
    let plan = farm.plan();
    let auditor_failed = matches!(fault, "replace_audit" | "dispute_audit");
    let failed = if auditor_failed {
        plan.stages[1].verifier.peer_id()
    } else {
        plan.stages[1].primary.peer_id()
    };
    let path = farm.journal();
    let mut session = plan.start(&path, PROMPT, SEED).unwrap();
    let initial = session.snapshot().attempt_id;
    assert_eq!(session.state(), SessionState::Planned);
    let mut run = Run {
        ids: vec![],
        anchors: vec![],
    };
    let mut offsets = vec![fs::metadata(&path).unwrap().len()];
    for i in 0..STEPS {
        let pos = PROMPT.len() + i;
        if pos == FAULT_POSITION as usize {
            match fault {
                "post" => {
                    assert!(session.snapshot().committed_prefix.last() == run.ids.last());
                    farm.workers[MIDDLE].0.kill().unwrap();
                    farm.workers[MIDDLE].0.wait().unwrap();
                }
                "late" => farm.workers[SPARE]
                    .0
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&initial.to_le_bytes())
                    .unwrap(),
                "restart" => {
                    drop(session);
                    let before = fs::read(&path).unwrap();
                    let mut f = fs::OpenOptions::new().append(true).open(&path).unwrap();
                    // Tear a token delta after its header, tag and token,
                    // not a second genesis record (which is never valid).
                    let last = offsets[i - 1] as usize;
                    f.write_all(&before[last..last + 17]).unwrap();
                    f.sync_all().unwrap();
                    drop(f);
                    let journal = CommitJournal::recover(&path).unwrap();
                    assert!(fs::read(&path).unwrap() == before);
                    assert!(journal.snapshot().committed_prefix[PROMPT.len()..] == run.ids);
                    assert!(journal.snapshot().kv_anchors == *run.anchors.last().unwrap());
                    assert_eq!(journal.snapshot().sampler_state.draws, i as u64);
                    session = farm.plan().resume(journal).unwrap();
                }
                _ => (),
            }
        }
        let start = Instant::now();
        let token = session.reveal_token().unwrap();
        if fault == "silent" && pos == FAULT_POSITION as usize {
            assert!(
                start.elapsed() >= Duration::from_millis(800)
                    && start.elapsed() < Duration::from_secs(6)
            );
        }
        assert_eq!(session.state(), SessionState::Reconciled);
        let s = session.snapshot();
        run.ids.push(token);
        run.anchors.push(s.kv_anchors.clone());
        assert!(s.kv_anchors.iter().all(|a| *a != [0; 32]));
        assert!(s.generated_tokens() == run.ids);
        assert_eq!(s.sampler_state.draws, i as u64 + 1);
        let rotated = !fault.is_empty() && pos >= FAULT_POSITION as usize;
        assert_eq!(s.generation, u32::from(rotated));
        assert_eq!(s.attempt_id != initial, rotated);
        if rotated && fault != "restart" {
            assert!(s.banned_peers == [failed]);
        } else {
            assert!(s.banned_peers.is_empty());
        }
        let end = fs::metadata(&path).unwrap().len();
        assert!(end > *offsets.last().unwrap());
        offsets.push(end);
    }
    drop(session);
    let journal = CommitJournal::recover(&path).unwrap();
    let saved = journal.snapshot();
    assert!(
        saved.committed_prefix[PROMPT.len()..] == run.ids
            && saved.kv_anchors == *run.anchors.last().unwrap()
    );
    assert_eq!(saved.sampler_state.draws, STEPS as u64);
    if fault.is_empty() {
        assert!(saved.banned_peers.is_empty());
        // Independently recover every durable commit boundary, not just EOF.
        let bytes = fs::read(&path).unwrap();
        for (i, offset) in offsets.into_iter().enumerate().skip(1) {
            let copy = farm.dir.path().join("prefix");
            fs::copy(&path, &copy).unwrap();
            fs::write(&copy, &bytes[..offset as usize]).unwrap();
            let checkpoint = CommitJournal::recover(&copy).unwrap();
            assert!(checkpoint.snapshot().committed_prefix[PROMPT.len()..] == run.ids[..i]);
            assert!(checkpoint.snapshot().kv_anchors == run.anchors[i - 1]);
        }
    } else if fault != "restart" {
        assert!(saved.banned_peers == [failed]);
        assert!(farm.trace(FINAL).lines().any(|l| l == "cancel 0"));
        let spare = farm.trace(SPARE);
        if matches!(fault, "tamper" | "dispute_audit") {
            let mut challenge = String::from("reserve 0\n");
            for pos in 0..=FAULT_POSITION {
                challenge.push_str(&format!("row 0 {pos}\n"));
            }
            challenge.push_str("cancel 0\nreserve 1\n");
            assert!(spare.starts_with(&challenge));
        } else {
            assert!(spare.starts_with("reserve 1\n"));
        }
        if auditor_failed {
            assert!(farm.trace(MIDDLE).contains("reserve 1\nrow 1 0\n"));
            assert!(!farm.trace(MIDDLE + 1).contains("reserve 1"));
        }
        let rows: Vec<_> = spare
            .lines()
            .filter_map(|l| l.strip_prefix("row 1 "))
            .map(|v| v.parse::<usize>().unwrap())
            .collect();
        assert_eq!(rows, (0..PROMPT.len() + STEPS).collect::<Vec<_>>());
        if fault == "late" {
            assert!(spare.contains("late"));
        }
        if fault == "kill" || fault == "late" {
            assert_eq!(farm.workers[MIDDLE].0.wait().unwrap().code(), Some(17));
        }
    }
    run
}

fn control() -> &'static Run {
    static BASELINE: OnceLock<Run> = OnceLock::new();
    BASELINE.get_or_init(|| run(Farm::new("", "", false), ""))
}

/// Same opt-in live network variables as pu-net's two_process_exchange.
#[test]
fn multi_process_transformer_over_tor() {
    if env::var_os("PU_CLIENT_WORKER").is_some() {
        worker();
        return;
    }
    real_control();
    let baseline = control();
    assert_eq!(baseline.ids.len(), STEPS);
    assert!(baseline.ids.windows(2).any(|w| w[0] != w[1]));
    if env::var_os("PU_NET_TEST_COOKIE").is_some() {
        assert!(run(Farm::new("", "", true), "") == *baseline);
        assert!(run(Farm::new("kill", "", true), "kill") == *baseline);
        let farm = Farm::with_faults("", "tamper", "replace_audit", true);
        assert!(run(farm, "dispute_audit") == *baseline);
        retry_dispute("first_refuses", true);
    }
}

#[test]
fn pre_commit_kill() {
    assert!(run(Farm::new("kill", "", false), "kill") == *control());
}
#[test]
fn post_commit_kill() {
    assert!(run(Farm::new("", "", false), "post") == *control());
}
#[test]
fn silent_deadline() {
    assert!(run(Farm::new("silent", "", false), "silent") == *control());
}
#[test]
fn one_bit_activation_fault() {
    assert!(run(Farm::new("tamper", "", false), "tamper") == *control());
}
#[test]
fn persistent_finite_audit_fault_bans_only_the_auditor() {
    assert!(run(Farm::faulty_auditor("tamper"), "dispute_audit") == *control());
}

#[test]
fn witness_disconnect_on_reserve_retries_with_second_standby() {
    retry_dispute("first_refuses", false);
}

#[test]
fn witness_disconnect_during_replay_cancels_scratch_and_retries() {
    retry_dispute("first_drops_replay", false);
}

fn retry_dispute(fault: &str, live: bool) {
    let baseline = control();
    let farm = Farm::with_standbys("tamper", "", &[fault; 2], live);
    let plan = farm.plan();
    let middle = &plan.stages[1];
    let outlier = middle.primary.peer_id();
    let witnesses: Vec<_> = middle.standbys.iter().map(Donor::peer_id).collect();
    let mut session = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    let initial = session.snapshot().attempt_id;
    for i in 0..STEPS {
        assert!(session.reveal_token().unwrap() == baseline.ids[i]);
        let saved = session.snapshot();
        assert!(saved.kv_anchors == baseline.anchors[i]);
        assert_eq!(saved.sampler_state.draws, i as u64 + 1);
        let retried = PROMPT.len() + i >= FAULT_POSITION as usize;
        assert_eq!(saved.generation, if retried { 2 } else { 0 });
        assert_eq!(saved.attempt_id != initial, retried);
    }
    drop(session);

    let first = usize::from(farm.trace(SPARE + 1).starts_with("reserve 0\n"));
    let disconnected = farm.trace(SPARE + first);
    if fault == "first_refuses" {
        assert_eq!(disconnected, "reserve 0\n");
    } else {
        assert_eq!(disconnected, "reserve 0\nrow 0 0\nrow 0 1\nrow 0 2\n");
        for upstream in 0..MIDDLE {
            assert!(farm
                .trace(upstream)
                .contains("row 0 2\ncancel 0\nreserve 1\n"));
        }
    }
    let mut expected = String::from("reserve 1\n");
    for pos in 0..=FAULT_POSITION {
        expected.push_str(&format!("row 1 {pos}\n"));
    }
    expected.push_str("cancel 1\nreserve 2\n");
    for pos in 0..PROMPT.len() + STEPS {
        expected.push_str(&format!("row 2 {pos}\n"));
    }
    assert!(farm.trace(SPARE + (1 - first)).starts_with(&expected));
    assert!(!farm.trace(MIDDLE).contains("reserve 1"));
    assert!(!farm
        .trace(FINAL)
        .contains(&format!("row 0 {FAULT_POSITION}\n")));
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    let saved = journal.snapshot();
    assert!(saved.banned_peers == [witnesses[first], outlier]);
    assert_eq!(saved.generation, 2);
    assert!(saved.generated_tokens() == baseline.ids);
    assert!(saved.kv_anchors == baseline.anchors[STEPS - 1]);
}

#[test]
fn exhausted_witness_pool_never_blames_disputants() {
    aborted_dispute(&[], ClientError::StandbysExhausted);
    aborted_dispute(&["refuse"], ClientError::StandbysExhausted);
}

#[test]
fn three_way_disagreement_never_assigns_blame_or_seeks_another_vote() {
    aborted_dispute(&["conflict"; 2], ClientError::UnresolvedDispute);
}

fn aborted_dispute(spares: &[&str], expected: ClientError) {
    let farm = Farm::with_standbys("tamper", "", spares, false);
    let plan = farm.plan();
    let bans: Vec<_> = plan.stages[1]
        .standbys
        .iter()
        .zip(spares)
        .filter(|(_, fault)| **fault == "refuse")
        .map(|(peer, _)| peer.peer_id())
        .collect();
    let mut session = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    let count = FAULT_POSITION as usize - PROMPT.len();
    for i in 0..count {
        assert!(session.reveal_token().unwrap() == control().ids[i]);
    }
    let before = fs::read(farm.journal()).unwrap();
    assert_eq!(session.reveal_token(), Err(expected));
    assert_eq!(session.state(), SessionState::Aborted);
    assert_eq!(
        session.reveal_token(),
        Err(ClientError::InvalidStateTransition)
    );
    drop(session);
    if bans.is_empty() {
        assert!(fs::read(farm.journal()).unwrap() == before);
    }
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    let saved = journal.snapshot();
    assert!(saved.banned_peers == bans);
    assert_eq!(saved.generation, bans.len() as u32);
    assert_eq!(saved.sampler_state.draws, count as u64);
    assert!(saved.generated_tokens() == &control().ids[..count]);
    assert!(saved.kv_anchors == control().anchors[count - 1]);
    assert!(!farm
        .trace(FINAL)
        .contains(&format!("row 0 {FAULT_POSITION}\n")));
    let consulted = (SPARE..farm.workers.len())
        .filter(|&i| !farm.trace(i).is_empty())
        .count();
    assert_eq!(consulted, spares.len().min(1));
}

#[test]
fn malformed_audit_replaces_the_verifier_not_the_primary() {
    assert!(run(Farm::faulty_auditor("wrong_position"), "replace_audit") == *control());
}
#[test]
fn repeated_nonfinite_audit_cannot_evict_healthy_primaries() {
    assert!(run(Farm::faulty_auditor("nan"), "replace_audit") == *control());
}

#[test]
fn replay_anchor_identifies_audit_fork_on_restart() {
    restart_with_faulty_auditor("fork");
}

#[test]
fn finite_dispute_in_second_layer_during_prefix_replay() {
    restart_with_faulty_auditor("replay_bit");
}

fn restart_with_faulty_auditor(fault: &str) {
    let baseline = control();
    let farm = Farm::faulty_auditor(fault);
    let plan = farm.plan();
    let auditor = plan.stages[1].verifier.peer_id();
    let mut session = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    for i in 0..STEPS {
        if PROMPT.len() + i == FAULT_POSITION as usize {
            drop(session);
            let journal = CommitJournal::recover(farm.journal()).unwrap();
            session = farm.plan().resume(journal).unwrap();
        }
        assert!(session.reveal_token().unwrap() == baseline.ids[i]);
        assert!(session.snapshot().kv_anchors == baseline.anchors[i]);
    }
    drop(session);
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    let saved = journal.snapshot();
    assert_eq!(saved.generation, 2);
    assert!(saved.banned_peers == [auditor]);
    assert!(saved.generated_tokens() == baseline.ids);
    assert!(saved.kv_anchors == *baseline.anchors.last().unwrap());
    assert!(farm.trace(MIDDLE).contains("reserve 2\nrow 2 0\n"));
    if fault == "replay_bit" {
        assert!(farm
            .trace(SPARE)
            .starts_with("reserve 1\nrow 1 0\nrow 1 1\nrow 1 2\ncancel 1\nreserve 2\nrow 2 0\n"));
    } else {
        assert!(farm.trace(SPARE).starts_with("reserve 2\nrow 2 0\n"));
    }
    assert!(!farm.trace(MIDDLE + 1).contains("reserve 2"));
}
#[test]
fn stale_after_eviction() {
    assert!(run(Farm::new("kill", "late", false), "late") == *control());
}
#[test]
fn torn_restart() {
    assert!(run(Farm::new("", "", false), "restart") == *control());
}

#[test]
fn client_killed_with_provisional_row_in_flight() {
    crash_and_resume("client_killed_with_provisional_row_in_flight", false);
}

#[test]
fn client_killed_while_standby_rebuilds_cache() {
    crash_and_resume("client_killed_while_standby_rebuilds_cache", true);
}

fn crash_and_resume(test: &str, during_replay: bool) {
    if let Some(dir) = env::var_os("PU_CLIENT_CHILD") {
        let dir = std::path::Path::new(&dir);
        let mut session = child_plan(dir)
            .start(dir.join("journal"), PROMPT, SEED)
            .unwrap();
        for _ in PROMPT.len()..=FAULT_POSITION as usize {
            session.reveal_token().unwrap();
        }
        panic!("held response unexpectedly committed");
    }
    let (farm, held_by) = if during_replay {
        (Farm::new("kill", "hold_replay", false), SPARE)
    } else {
        (Farm::new("crash_client", "", false), MIDDLE)
    };
    let mut child = farm.spawn_client(test);
    let start = Instant::now();
    while !farm.trace(held_by).contains("held\n") {
        assert!(child.0.try_wait().unwrap().is_none() && start.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(matches!(
        CommitJournal::recover(farm.journal()),
        Err(ClientError::JournalIo)
    ));
    child.0.kill().unwrap();
    assert!(!child.0.wait().unwrap().success());
    farm.check_client_output(PROMPT, &SEED);
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    let count = FAULT_POSITION as usize - PROMPT.len();
    let baseline = control();
    let snapshot = journal.snapshot();
    assert!(snapshot.generated_tokens() == &baseline.ids[..count]);
    assert!(snapshot.kv_anchors == baseline.anchors[count - 1]);
    assert_eq!(snapshot.sampler_state.draws, count as u64);
    assert_eq!(snapshot.generation, u32::from(during_replay));
    let plan = farm.plan();
    if during_replay {
        assert!(snapshot.banned_peers == [plan.stages[1].primary.peer_id()]);
        assert!(farm.trace(FINAL).contains("cancel 0"));
        assert!(farm.trace(SPARE).ends_with("row 1 2\nheld\n"));
    } else {
        assert!(snapshot.banned_peers.is_empty());
    }
    let mut session = plan.resume(journal).unwrap();
    for i in count..STEPS {
        assert!(session.reveal_token().unwrap() == baseline.ids[i]);
        assert!(session.snapshot().kv_anchors == baseline.anchors[i]);
    }
    assert_eq!(session.snapshot().generation, 1 + u32::from(during_replay));
    assert!(session.snapshot().generated_tokens() == baseline.ids);
    if during_replay {
        assert!(farm.trace(SPARE).contains("held\nreserve 2\nrow 2 0\n"));
        assert!(!farm.trace(FINAL).contains("cancel 1"));
    } else {
        assert!(!farm.trace(FINAL).contains("cancel 0"));
    }
}

#[test]
fn client_logs_exclude_canaries_on_success_and_cancellation() {
    const CANARY: &str = "s6-private-prompt-do-not-log";
    if let Some(dir) = env::var_os("PU_CLIENT_CHILD") {
        let dir = std::path::Path::new(&dir);
        let mut session = child_plan(dir)
            .start(dir.join("journal"), CANARY, SEED)
            .unwrap();
        session.reveal_token().unwrap();
        return;
    }
    for fault in ["", "kill"] {
        let farm = Farm::new(fault, "", false);
        let mut child =
            farm.spawn_client("client_logs_exclude_canaries_on_success_and_cancellation");
        assert!(child.0.wait().unwrap().success());
        farm.check_client_output(CANARY, &SEED);
        let journal = CommitJournal::recover(farm.journal()).unwrap();
        assert_eq!(journal.snapshot().sampler_state.draws, 1);
        assert_eq!(journal.snapshot().generation, u32::from(!fault.is_empty()));
    }
}

#[test]
fn exhaustion_seals_bans_and_never_reveals_candidate() {
    let farm = Farm::new("kill", "refuse", false);
    let plan = farm.plan();
    let bans = [
        plan.stages[1].primary.peer_id(),
        plan.stages[1].standbys[0].peer_id(),
    ];
    let mut c = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    for _ in PROMPT.len()..FAULT_POSITION as usize {
        c.reveal_token().unwrap();
    }
    let prefix = c.snapshot().committed_prefix.clone();
    assert!(matches!(
        c.reveal_token(),
        Err(ClientError::StandbysExhausted)
    ));
    assert_eq!(c.state(), SessionState::Aborted);
    assert!(matches!(
        c.reveal_token(),
        Err(ClientError::InvalidStateTransition)
    ));
    assert!(c.snapshot().committed_prefix == prefix);
    drop(c);
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    assert!(journal.snapshot().banned_peers == bans);
    let mut c = farm.plan().resume(journal).unwrap();
    assert!(matches!(
        c.reveal_token(),
        Err(ClientError::StandbysExhausted)
    ));
    assert!(c.snapshot().committed_prefix == prefix);
    assert_eq!(farm.trace(SPARE).lines().count(), 1);
}

#[test]
fn replay_must_match_journal_even_if_both_peers_agree() {
    let farm = Farm::new("kill", "fork", false);
    let mut c = farm.plan().start(farm.journal(), PROMPT, SEED).unwrap();
    for _ in PROMPT.len()..FAULT_POSITION as usize {
        c.reveal_token().unwrap();
    }
    let anchors = c.snapshot().kv_anchors.clone();
    let sampler = c.snapshot().sampler_state;
    assert!(matches!(
        c.reveal_token(),
        Err(ClientError::StandbysExhausted)
    ));
    assert_eq!(c.state(), SessionState::Aborted);
    assert!(c.snapshot().kv_anchors == anchors && c.snapshot().sampler_state == sampler);
    assert_eq!(c.snapshot().banned_peers.len(), 2);
    let spare = farm.trace(SPARE);
    assert_eq!(
        spare
            .lines()
            .filter(|line| line.starts_with("row "))
            .count(),
        FAULT_POSITION as usize
    );
}

#[test]
fn restart_after_eviction_catches_up_an_unacknowledged_commit() {
    let baseline = control();
    let farm = Farm::new("kill", "", false);
    let mut c = farm.plan().start(farm.journal(), PROMPT, SEED).unwrap();
    let mut delivered = Vec::new();
    for _ in PROMPT.len()..FAULT_POSITION as usize {
        delivered.push(c.reveal_token().unwrap());
    }
    // The replacement commits, but the consumer disappears before delivery.
    c.reveal_token().unwrap();
    drop(c);
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    let saved = journal.snapshot();
    assert_eq!(saved.banned_peers.len(), 1);
    let pending = &saved.generated_tokens()[delivered.len()..];
    assert_eq!(pending.len(), 1);
    delivered.extend_from_slice(pending);
    let mut c = farm.plan().resume(journal).unwrap();
    while delivered.len() < STEPS {
        delivered.push(c.reveal_token().unwrap());
    }
    assert_eq!(c.snapshot().generation, 2);
    assert!(delivered == baseline.ids);
    assert!(c.snapshot().kv_anchors == *baseline.anchors.last().unwrap());
    assert!(farm.trace(SPARE).contains("reserve 2\nrow 2 0"));
}

#[test]
fn rotated_journal_aborts_before_reveal_and_resumes_at_last_commit() {
    let farm = Farm::new("", "", false);
    let path = farm.journal();
    let saved = path.with_extension("saved");
    let mut session = farm.plan().start(&path, PROMPT, SEED).unwrap();
    let mut ids = vec![session.reveal_token().unwrap()];
    let anchors = session.snapshot().kv_anchors.clone();
    let sampler = session.snapshot().sampler_state;
    // Both inodes are 0600, same owner, same size and contents; fsync on
    // either would succeed. Only one is reachable at the recovery path.
    fs::rename(&path, &saved).unwrap();
    fs::copy(&saved, &path).unwrap();
    assert_eq!(session.reveal_token(), Err(ClientError::JournalIo));
    assert_eq!(session.state(), SessionState::Aborted);
    assert!(session.snapshot().generated_tokens() == ids);
    assert!(
        session.snapshot().kv_anchors == anchors && session.snapshot().sampler_state == sampler
    );
    drop(session);
    assert!(fs::read(&saved).unwrap() == fs::read(&path).unwrap());
    let journal = CommitJournal::recover(&path).unwrap();
    let mut session = farm.plan().resume(journal).unwrap();
    while ids.len() < STEPS {
        ids.push(session.reveal_token().unwrap());
    }
    assert!(ids == control().ids);
    assert!(farm.trace(FINAL).contains("cancel 0"));
}

#[test]
fn preserved_mtime_rewrite_blocks_append_and_reveal() {
    use std::os::unix::fs::FileExt;

    let farm = Farm::new("", "", false);
    let path = farm.journal();
    let mut session = farm.plan().start(&path, PROMPT, SEED).unwrap();
    session.reveal_token().unwrap();
    let prefix = session.snapshot().committed_prefix.clone();
    let anchors = session.snapshot().kv_anchors.clone();
    let sampler = session.snapshot().sampler_state;
    let mut damaged = fs::read(&path).unwrap();
    let file = fs::File::options().write(true).open(&path).unwrap();
    let mtime = file.metadata().unwrap().modified().unwrap();
    damaged[12] ^= 1;
    file.write_all_at(&damaged[12..13], 12).unwrap();
    file.set_modified(mtime).unwrap();
    file.sync_all().unwrap();
    assert_eq!(file.metadata().unwrap().modified().unwrap(), mtime);
    assert!(matches!(
        session.reveal_token(),
        Err(ClientError::JournalIo)
    ));
    assert_eq!(session.state(), SessionState::Aborted);
    assert!(session.snapshot().committed_prefix == prefix);
    assert!(
        session.snapshot().kv_anchors == anchors && session.snapshot().sampler_state == sampler
    );
    drop(session);
    assert!(fs::read(&path).unwrap() == damaged);
    assert!(matches!(
        CommitJournal::recover(&path),
        Err(ClientError::CorruptJournal)
    ));
    assert!(fs::read(&path).unwrap() == damaged);
}

#[test]
fn dead_local_proxy_stops_without_banning_donors() {
    local_proxy_failure(false);
}

#[test]
fn missing_isolation_stops_after_one_greeting_without_banning_donors() {
    local_proxy_failure(true);
}

fn local_proxy_failure(refuse: bool) {
    use pu_net::{CTorBackend, GuardPolicy, NodeIdentity, TorConfig, TorDialer};
    let farm = Farm::new("", "", false);
    let listener = proxy::local();
    let cfg = TorConfig::new(
        proxy::endpoint(&listener),
        proxy::endpoint(&proxy::local()),
        GuardPolicy::PolicyA,
    )
    .unwrap();
    let first_span_standby = || {
        let mut plan = farm.plan();
        let standby = plan.stages[1].standbys.pop().unwrap();
        plan.stages[0].standbys.push(standby);
        plan
    };
    let mut plan = first_span_standby();
    plan.dialer = TorDialer::new(
        Arc::new(CTorBackend::new(cfg, &[0; 32])),
        NodeIdentity::generate().unwrap(),
    );
    let mut session = plan.start(farm.journal(), PROMPT, SEED).unwrap();
    let before = fs::read(farm.journal()).unwrap();
    if refuse {
        let stopped = AtomicBool::new(false);
        std::thread::scope(|scope| {
            let proxy = scope.spawn(|| proxy::refuse_isolation(listener, &stopped));
            let result = session.reveal_token();
            stopped.store(true, Ordering::Release);
            assert_eq!(proxy.join().unwrap(), 1);
            assert_eq!(result, Err(ClientError::MissingStreamIsolation));
        });
    } else {
        drop(listener);
        assert_eq!(session.reveal_token(), Err(ClientError::TorUnavailable));
    }
    assert_eq!(session.state(), SessionState::Aborted);
    drop(session);
    assert!(fs::read(farm.journal()).unwrap() == before);
    let journal = CommitJournal::recover(farm.journal()).unwrap();
    assert_eq!(journal.snapshot().generation, 0);
    assert!(journal.snapshot().banned_peers.is_empty());
    assert_eq!(journal.snapshot().sampler_state.draws, 0);
    assert!(journal.snapshot().generated_tokens().is_empty());
    for index in 0..=SPARE {
        assert!(farm.trace(index).is_empty());
    }
    let mut session = first_span_standby().resume(journal).unwrap();
    for i in 0..STEPS {
        assert!(session.reveal_token().unwrap() == control().ids[i]);
        assert!(session.snapshot().kv_anchors == control().anchors[i]);
    }
    assert!(session.snapshot().banned_peers.is_empty());
    assert_eq!(session.snapshot().generation, 1);
    assert!(session.snapshot().generated_tokens() == control().ids);
}

#[test]
fn tier_one_and_invalid_plans_refuse_before_traffic() {
    let farm = Farm::new("", "", false);
    let mut plan = farm.plan();
    plan.tier = Tier::Confidential;
    assert!(matches!(
        plan.start(farm.journal(), PROMPT, SEED),
        Err(ClientError::ConfidentialRouteUnavailable)
    ));
    let mut plan = farm.plan();
    plan.stages[1].layers.start = 2;
    assert!(matches!(
        plan.start(farm.journal(), PROMPT, SEED),
        Err(ClientError::InvalidPlan)
    ));
    assert!(!farm.journal().exists());
    for i in 0..=SPARE {
        assert!(farm.trace(i).is_empty());
    }
}

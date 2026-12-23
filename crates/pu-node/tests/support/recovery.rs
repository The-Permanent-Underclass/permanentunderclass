use super::*;

// An unacknowledged token makes even a catch-up-only leak observable. The
// inherited syscall tripwire also catches dials that fail before SOCKS auth.
fn refuse(root: &Path, text: bool, policy: &str) {
    let trap = proxy::local();
    trap.set_nonblocking(true).unwrap();
    let journal = root.join("commit");
    let before = fs::read(&journal).unwrap();
    let mut cmd = request(root, trap.local_addr().unwrap().port(), text);
    cmd.args(["--resume-from", "0", "--verify-mode", policy]);
    let reply = guarded(cmd);
    clean(&reply.stderr);
    assert!(reply.stdout.is_empty(), "revealed an incompatible prefix");
    assert_eq!(fs::read(&journal).unwrap(), before, "advanced the journal");
    assert_eq!(reply.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&reply.stderr).contains("ERR_JOURNAL"));
    assert_eq!(
        trap.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

fn request(root: &Path, port: u16, text: bool) -> Command {
    let mut cmd = if text {
        let mut cmd = base(root, port);
        cmd.args(["--prompt-file", "input.txt"]);
        cmd
    } else {
        client(root, port)
    };
    cmd.env("TMPDIR", root).arg("--acknowledge-tier0-warning");
    cmd
}

#[test]
fn interrupted_exact_turn_binds_execution_but_allows_replacement() {
    set_child_subreaper(Pid::from_raw(1)).unwrap();
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    let expected: Vec<u32> = serde_json::from_value(fixture(root)["tokens"].take()).unwrap();
    let client = NodeIdentity::from_seed(&seed(KEY));
    client.save(&root.join(KEY)).unwrap();
    NodeIdentity::from_seed(&seed("cookie"))
        .save(&root.join("cookie"))
        .unwrap();
    let mut proxy = proxy::Proxy::new();
    let port = proxy.socks_port();
    let mut hosts = Children(vec![]);
    let mut plans = vec![];
    for name in &DONORS[..2] {
        let id = NodeIdentity::from_seed(&seed(name));
        id.save(&root.join(name)).unwrap();
        let path = root.join(format!("{name}.json"));
        hosts.0.push(
            Command::new(NODE)
                .current_dir(root)
                .args([
                    "donor",
                    "--manifest",
                    "store/manifest.json",
                    "--stage-range",
                    "0-4",
                    "--identity-key",
                    name,
                    "--client-pubkey",
                    &hex::encode(client.public_key()),
                    "--tor-socks",
                    &format!("127.0.0.1:{port}"),
                    "--tor-control",
                    &format!("127.0.0.1:{}", proxy.control_port()),
                    "--tor-cookie",
                    "cookie",
                    "--scratch-root",
                    ".",
                    "--peer-descriptor-out",
                ])
                .arg(&path)
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        proxy.register(id.onion_addr(443).unwrap());
        let start = Instant::now();
        while !path.exists() {
            assert!(start.elapsed() < Duration::from_secs(10));
            sleep(Duration::from_millis(5));
        }
        let peer: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        plans.push(json!({"stages":[{"primary":peer,"standbys":[]}]}));
    }
    proxy.run();
    let route = root.join("route.json");
    fs::write(&route, plans[0].to_string()).unwrap();
    let mut first = request(root, port, true)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let line = BufReader::new(first.stdout.as_mut().unwrap())
        .lines()
        .next()
        .unwrap()
        .unwrap();
    let local = children(&first, "post-commit");
    first.kill().unwrap();
    let killed = first.wait_with_output().unwrap();
    assert_eq!(killed.status.signal(), Some(libc::SIGKILL));
    clean(&killed.stderr);
    for pid in local {
        reaped(pid);
    }
    assert_eq!(line.parse::<u32>().unwrap(), expected[0]);
    let path = root.join("commit");
    let j = pu_client::CommitJournal::recover(&path).unwrap();
    let s = j.snapshot();
    let count = s.generated_tokens().len();
    assert!((1..expected.len()).contains(&count));
    assert_eq!(s.generated_tokens(), &expected[..count]);
    let binding = s.model_id_hash;
    drop(j);

    fs::write(&route, plans[1].to_string()).unwrap();
    refuse(root, true, "spot");
    refuse(root, false, "exact");
    let tokenizer = root.join("store/tokenizer.json");
    let original = fs::read(&tokenizer).unwrap();
    let mut changed: Value = serde_json::from_slice(&original).unwrap();
    // Only an unused token changes. All three prompt IDs are identical.
    changed["model"]["vocab"]["unused"] = json!(99);
    fs::write(&tokenizer, changed.to_string()).unwrap();
    refuse(root, true, "exact");
    fs::write(tokenizer, original).unwrap();
    assert_ne!(
        hex::encode(binding),
        plans[0]["stages"][0]["primary"]["model_digest"]
    );
    // A save keyed by the raw transport manifest ID cannot resume.
    let transport: [u8; 32] = hex::decode(
        plans[0]["stages"][0]["primary"]["model_digest"]
            .as_str()
            .unwrap(),
    )
    .unwrap()
    .try_into()
    .unwrap();
    let saved = root.join("commit.saved");
    fs::rename(&path, &saved).unwrap();
    let source = fs::read(&saved).unwrap();
    let len = u32::from_le_bytes(source[4..8].try_into().unwrap()) as usize;
    let end = 12 + len;
    let mut legacy = source[..end + 36].to_vec();
    legacy[12 + 16..12 + 16 + 32].copy_from_slice(&transport);
    let crc = crc32c::crc32c(&legacy[..end]).to_le_bytes();
    legacy[end..end + 4].copy_from_slice(&crc);
    let mut hasher = blake3::Hasher::new_derive_key("pu-client-journal-v1");
    let chain = *hasher
        .update(&[0; 32])
        .update(&legacy[..end + 4])
        .finalize()
        .as_bytes();
    legacy[end + 4..end + 36].copy_from_slice(&chain);
    fs::write(&path, &legacy).unwrap();
    fs::set_permissions(&path, std::os::unix::fs::PermissionsExt::from_mode(0o600)).unwrap();
    refuse(root, true, "exact");
    fs::remove_file(&path).unwrap();
    fs::rename(saved, &path).unwrap();

    let resumed = request(root, port, true)
        .args(["--resume-from", "1"])
        .output()
        .unwrap();
    clean(&resumed.stderr);
    assert!(resumed.status.success());
    let suffix: Vec<u32> = std::str::from_utf8(&resumed.stdout)
        .unwrap()
        .lines()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(suffix, expected[1..]);
    let j = pu_client::CommitJournal::recover(&path).unwrap();
    let state = j.snapshot();
    assert_eq!(state.model_id_hash, binding);
    assert_eq!(state.generation, 1);
    assert!(state.banned_peers.is_empty());
    assert_eq!(state.generated_tokens(), expected);
}

use crate::{
    socks,
    stream::{TimedSocket, TorStream},
    IsolationCred, LoopbackProxyAddr, NetError, NodeIdentity, OnionV3Addr, TorListener,
};
use data_encoding::{BASE64, HEXLOWER};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, TcpListener},
    process::Child,
    sync::{Arc, Mutex},
    time::Duration,
};
use zeroize::Zeroizing;

#[derive(Clone, Copy)]
pub enum GuardPolicy {
    PolicyA,
    PolicyB,
}

#[derive(Clone, Copy)]
pub struct TorConfig {
    socks: LoopbackProxyAddr,
    control: LoopbackProxyAddr,
    policy: GuardPolicy,
}

impl TorConfig {
    pub fn new(
        socks: LoopbackProxyAddr,
        control: LoopbackProxyAddr,
        policy: GuardPolicy,
    ) -> Result<Self, NetError> {
        if socks == control {
            return Err(NetError::InvalidConfig);
        }
        Ok(Self {
            socks,
            control,
            policy,
        })
    }

    pub fn torrc(&self) -> String {
        let guards = match self.policy {
            GuardPolicy::PolicyA => 1,
            GuardPolicy::PolicyB => 2,
        };
        format!(
            "SafeLogging 1\nExitRelay 0\nExitPolicy reject *:*\nClientOnly 1\nDNSPort 0\n\
                 AutomapHostsOnResolve 0\nSocksPort {} IsolateSOCKSAuth OnionTrafficOnly\n\
                 ControlPort {}\nCookieAuthentication 1\nNumEntryGuards {guards}\n",
            self.socks.socket(),
            self.control.socket()
        )
    }
}

/// Backends establish isolated onion circuits. Only pu-net can construct the
/// opaque transport handles; callers cannot supply an arbitrary TCP stream.
pub trait TorBackend: Send + Sync {
    fn open_stream(&self, peer: &OnionV3Addr, iso: &IsolationCred) -> Result<TorStream, NetError>;
    fn listen(&self, identity: NodeIdentity, virtual_port: u16) -> Result<TorListener, NetError>;
    fn circuit_established(&self) -> Result<bool, NetError>;
}

pub(crate) struct Supervisor {
    child: Mutex<Child>,
    cookie_path: std::path::PathBuf,
}
impl Supervisor {
    fn check(&self) -> Result<(), NetError> {
        let mut child = self.child.lock().map_err(|_| NetError::TorUnavailable)?;
        match child.try_wait() {
            Ok(None) => Ok(()),
            _ => Err(NetError::TorUnavailable),
        }
    }
}
impl Drop for Supervisor {
    fn drop(&mut self) {
        let child = self.child.get_mut().unwrap_or_else(|e| e.into_inner());
        let _ = child.kill();
        let _ = child.wait();
        let _ = std::fs::remove_file(&self.cookie_path);
    }
}

/// A dedicated local Tor instance. For externally managed Tor, configure it
/// with `TorConfig::torrc` and supply the private 32-byte control cookie.
pub struct CTorBackend {
    config: TorConfig,
    cookie: Zeroizing<[u8; 32]>,
    supervisor: Option<Arc<Supervisor>>,
}

impl CTorBackend {
    pub fn new(config: TorConfig, cookie: &[u8; 32]) -> Self {
        Self {
            config,
            cookie: Zeroizing::new(*cookie),
            supervisor: None,
        }
    }

    #[cfg(unix)]
    pub fn from_cookie_file(config: TorConfig, path: &std::path::Path) -> Result<Self, NetError> {
        let cookie = crate::identity::read_secret(path).map_err(|_| NetError::TorUnavailable)?;
        Ok(Self {
            config,
            cookie,
            supervisor: None,
        })
    }

    /// Start Tor with a persistent, owner-only data directory, retaining its
    /// guards across restarts. The last dependent handle reaps the child.
    #[cfg(unix)]
    pub fn spawn(config: TorConfig, data_dir: &std::path::Path) -> Result<Self, NetError> {
        Self::launch(config, data_dir, false)
    }

    #[cfg(unix)]
    pub(crate) fn launch(
        config: TorConfig,
        data_dir: &std::path::Path,
        disable_network: bool,
    ) -> Result<Self, NetError> {
        use std::{
            os::unix::fs::MetadataExt,
            process::{Command, Stdio},
            time::Instant,
        };
        let m = data_dir
            .symlink_metadata()
            .map_err(|_| NetError::InvalidConfig)?;
        if !m.is_dir() || m.mode() & 0o077 != 0 || m.uid() != rustix::process::geteuid().as_raw() {
            return Err(NetError::InvalidConfig);
        }
        let data_dir = data_dir
            .canonicalize()
            .map_err(|_| NetError::InvalidConfig)?;
        // A stale cookie must never associate a new supervisor with an older Tor.
        let mut suffix = [0; 16];
        getrandom::fill(&mut suffix).map_err(|_| NetError::TorUnavailable)?;
        let cookie_path = data_dir.join(format!("control-{}", HEXLOWER.encode(&suffix)));
        let child = Command::new("tor")
            .args(["-f", "-", "--DataDirectory"])
            .arg(&data_dir)
            .arg("--CookieAuthFile")
            .arg(&cookie_path)
            .arg("--__OwningControllerProcess")
            .arg(std::process::id().to_string())
            .args(["--DisableNetwork", if disable_network { "1" } else { "0" }])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| NetError::TorUnavailable)?;
        let mut guard = Supervisor {
            child: Mutex::new(child),
            cookie_path,
        };
        guard
            .child
            .get_mut()
            .map_err(|_| NetError::TorUnavailable)?
            .stdin
            .take()
            .ok_or(NetError::TorUnavailable)?
            .write_all(config.torrc().as_bytes())
            .map_err(|_| NetError::TorUnavailable)?;
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(10) {
            guard.check()?;
            if let Ok(mut backend) = Self::from_cookie_file(config, &guard.cookie_path) {
                match backend.circuit_established() {
                    Ok(_) => {
                        guard.check()?;
                        backend.supervisor = Some(Arc::new(guard));
                        return Ok(backend);
                    }
                    Err(NetError::TorUnavailable) => (),
                    Err(e) => return Err(e),
                }
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        Err(NetError::TorUnavailable)
    }

    fn connect(&self, addr: LoopbackProxyAddr) -> Result<TimedSocket, NetError> {
        let io = TimedSocket::connect(addr)?;
        // A different process can bind the same port after our child exits.
        if let Some(owner) = &self.supervisor {
            owner.check()?;
        }
        Ok(io)
    }

    fn authenticate(&self) -> Result<Control, NetError> {
        let io = self.connect(self.config.control)?;
        let mut control = Control(BufReader::new(io));
        let mut auth = Zeroizing::new([0u8; 79]);
        auth[..13].copy_from_slice(b"AUTHENTICATE ");
        HEXLOWER.encode_mut(&*self.cookie, &mut auth[13..77]);
        auth[77..].copy_from_slice(b"\r\n");
        control.send(&*auth)?;
        control.ok()?;
        Ok(control)
    }
}

impl TorBackend for CTorBackend {
    fn open_stream(&self, peer: &OnionV3Addr, iso: &IsolationCred) -> Result<TorStream, NetError> {
        let mut io = self.connect(self.config.socks)?;
        io.begin(Duration::from_secs(60));
        socks::connect(&mut io, peer, iso)?;
        Ok(TorStream {
            io,
            _owner: self.supervisor.clone(),
        })
    }

    fn circuit_established(&self) -> Result<bool, NetError> {
        let mut control = self.authenticate()?;
        control.send(b"GETINFO status/circuit-established\r\n")?;
        let ready = match control.line()?.as_slice() {
            b"250-status/circuit-established=0\r\n" => false,
            b"250-status/circuit-established=1\r\n" => true,
            _ => return Err(NetError::ControlProtocol),
        };
        control.ok()?;
        Ok(ready)
    }

    fn listen(&self, identity: NodeIdentity, virtual_port: u16) -> Result<TorListener, NetError> {
        let addr = identity.onion_addr(virtual_port)?;
        let mut control = self.authenticate()?;
        let listener =
            TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).map_err(|_| NetError::TorUnavailable)?;
        let target = listener
            .local_addr()
            .map_err(|_| NetError::TorUnavailable)?;
        let mut add = Zeroizing::new(Vec::with_capacity(192));
        add.extend_from_slice(b"ADD_ONION ED25519-V3:");
        let secret = identity.tor_secret();
        let prefix = add.len();
        add.resize(prefix + BASE64.encode_len(secret.len()), 0);
        BASE64.encode_mut(&*secret, &mut add[prefix..]);
        add.extend_from_slice(format!(" Port={virtual_port},{target}\r\n").as_bytes());
        control.send(&add)?;
        if control.line()? != format!("250-ServiceID={}\r\n", addr.service_id()).as_bytes() {
            return Err(NetError::ControlProtocol);
        }
        control.ok()?;
        Ok(TorListener {
            listener,
            identity,
            addr,
            control: Some(control),
            owner: self.supervisor.clone(),
        })
    }
}

// ADD_ONION deliberately omits Detach: closing this authenticated connection
// revokes the service even if DEL_ONION fails or the daemon crashes.
pub(crate) struct Control(BufReader<TimedSocket>);
impl Control {
    fn send(&mut self, command: &[u8]) -> Result<(), NetError> {
        self.0.get_mut().begin(Duration::from_secs(3));
        self.0
            .get_mut()
            .write_all(command)
            .map_err(|_| NetError::TorUnavailable)
    }

    fn line(&mut self) -> Result<Vec<u8>, NetError> {
        let mut line = Vec::new();
        self.0
            .by_ref()
            .take(128)
            .read_until(b'\n', &mut line)
            .map_err(|_| NetError::TorUnavailable)?;
        if !line.ends_with(b"\r\n") {
            return Err(NetError::ControlProtocol);
        }
        Ok(line)
    }

    fn ok(&mut self) -> Result<(), NetError> {
        if self.line()? != b"250 OK\r\n" || !self.0.buffer().is_empty() {
            return Err(NetError::ControlProtocol);
        }
        Ok(())
    }

    pub(crate) fn remove(mut self, addr: &OnionV3Addr) -> Result<(), NetError> {
        self.send(format!("DEL_ONION {}\r\n", addr.service_id()).as_bytes())?;
        self.ok()
    }
}

//! Loopback-only SOCKS/ControlPort relay for the fast tests. It connects only
//! to targets registered by the child TorListeners, never to a supplied host.
use pu_net::{LoopbackProxyAddr, OnionV3Addr};
use std::{
    collections::HashSet,
    io::{self, BufRead, BufReader, Read, Write},
    net::{Ipv4Addr, Shutdown, SocketAddr, TcpListener, TcpStream},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

pub fn local() -> TcpListener {
    TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap()
}
pub fn endpoint(l: &TcpListener) -> LoopbackProxyAddr {
    l.local_addr().unwrap().try_into().unwrap()
}

/// Count every greeting so a retry against a standby cannot go unnoticed.
pub fn refuse_isolation(listener: TcpListener, stopped: &AtomicBool) -> usize {
    listener.set_nonblocking(true).unwrap();
    let mut count = 0;
    while !stopped.load(Ordering::Acquire) {
        if let Ok((mut stream, _)) = listener.accept() {
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            assert_eq!(read::<3>(&mut stream), [5, 1, 2]);
            count += 1;
            stream.write_all(&[5, 0]).unwrap();
            assert_eq!(stream.read(&mut [0]).unwrap(), 0);
        } else {
            thread::sleep(Duration::from_millis(2));
        }
    }
    count
}

pub struct Proxy {
    control: TcpListener,
    socks: TcpListener,
    targets: Vec<(OnionV3Addr, SocketAddr)>,
    controllers: Vec<BufReader<TcpStream>>,
    stopped: Arc<AtomicBool>,
    task: Option<JoinHandle<()>>,
}
impl Proxy {
    pub fn new() -> Self {
        let control = local();
        control.set_nonblocking(true).unwrap();
        Self {
            control,
            socks: local(),
            targets: vec![],
            controllers: vec![],
            stopped: Arc::new(AtomicBool::new(false)),
            task: None,
        }
    }
    pub fn endpoints(&self) -> (LoopbackProxyAddr, LoopbackProxyAddr) {
        (endpoint(&self.socks), endpoint(&self.control))
    }
    pub fn socks_port(&self) -> u16 {
        self.socks.local_addr().unwrap().port()
    }
    pub fn control_port(&self) -> u16 {
        self.control.local_addr().unwrap().port()
    }
    pub fn register(&mut self, address: OnionV3Addr) {
        let start = Instant::now();
        let mut ctrl = loop {
            if let Ok((s, _)) = self.control.accept() {
                break BufReader::new(s);
            }
            assert!(start.elapsed() < Duration::from_secs(10));
            thread::sleep(Duration::from_millis(2));
        };
        ctrl.get_ref()
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let mut line = String::new();
        ctrl.read_line(&mut line).unwrap();
        assert!(line.starts_with("AUTHENTICATE "));
        ctrl.get_mut().write_all(b"250 OK\r\n").unwrap();
        line.clear();
        ctrl.read_line(&mut line).unwrap();
        assert!(line.starts_with("ADD_ONION ED25519-V3:"));
        let target: SocketAddr = line.trim_end().rsplit_once(',').unwrap().1.parse().unwrap();
        assert_eq!(target.ip(), Ipv4Addr::LOCALHOST);
        let hostname = address.hostname();
        write!(
            ctrl.get_mut(),
            "250-ServiceID={}\r\n250 OK\r\n",
            hostname.strip_suffix(".onion").unwrap()
        )
        .unwrap();
        self.controllers.push(ctrl);
        self.targets.push((address, target));
    }
    pub fn run(&mut self) {
        let targets = std::mem::take(&mut self.targets);
        let socks = self.socks.try_clone().unwrap();
        socks.set_nonblocking(true).unwrap();
        let stopped = self.stopped.clone();
        self.task = Some(thread::spawn(move || {
            let mut scopes = HashSet::new();
            let mut tasks = vec![];
            while !stopped.load(Ordering::Acquire) {
                let Ok((mut s, _)) = socks.accept() else {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                };
                s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
                s.set_nodelay(true).unwrap();
                assert_eq!(read::<3>(&mut s), [5, 1, 2]);
                s.write_all(&[5, 2]).unwrap();
                let auth = read::<67>(&mut s);
                assert!(
                    auth[..2] == [1, 32] && auth[34] == 32 && scopes.insert(auth),
                    "missing or reused isolation"
                );
                s.write_all(&[1, 0]).unwrap();
                assert_eq!(read::<5>(&mut s), [5, 1, 0, 3, 62]);
                let name = read::<62>(&mut s);
                let port = u16::from_be_bytes(read(&mut s));
                let (_, target) = targets
                    .iter()
                    .find(|(a, _)| a.hostname().as_bytes() == name && a.port() == port)
                    .unwrap();
                let Ok(out) = TcpStream::connect(target) else {
                    continue;
                };
                out.set_nodelay(true).unwrap();
                s.write_all(&[5, 0, 0, 1, 0, 0, 0, 0, 0, 0]).unwrap();
                let (back, client) = (out.try_clone().unwrap(), s.try_clone().unwrap());
                tasks.push(thread::spawn(move || relay(back, client)));
                tasks.push(thread::spawn(move || relay(s, out)));
            }
            for task in tasks {
                task.join().unwrap();
            }
        }));
    }
}
impl Drop for Proxy {
    fn drop(&mut self) {
        self.stopped.store(true, Ordering::Release);
        if let Some(task) = self.task.take() {
            task.join().unwrap();
        }
    }
}
fn relay(mut from: TcpStream, mut to: TcpStream) {
    let _ = io::copy(&mut from, &mut to);
    let _ = to.shutdown(Shutdown::Write);
}
pub fn read<const N: usize>(input: &mut impl Read) -> [u8; N] {
    let mut buf = [0; N];
    input.read_exact(&mut buf).unwrap();
    buf
}

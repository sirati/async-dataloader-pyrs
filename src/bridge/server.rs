//! The bridge server: serves a [`Loader`] over a `SOCK_SEQPACKET` connection
//! with sealed read-only `memfd` shared-memory segments.
//!
//! - [`run`]: entry point for a standalone loader binary started by
//!   [`Client::spawn_local`](crate::bridge::client::Client::spawn_local) or a
//!   `loader-bridge` broker.
//! - [`serve_session`]: serves one session on an already-connected socket and
//!   returns cleanly on close or EOF (suitable for both subprocesses and
//!   in-process tests).

use std::collections::{BTreeMap, HashMap};
use std::ffi::CString;
use std::io;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

use crate::bridge::proto::{
    ArrayDesc, BatchDesc, ClientMsg, FileRef, HostMsg, MAX_REGISTRATIONS, MAX_SOURCE_METADATA,
    ParamSpec, RefuseCode, Value,
};
use crate::bridge::{CONN_FD, SEALS, SessionConfig, wire};
use crate::core::{GetError, PreloadPool, RegistrationId};
use crate::fs::{PathError, Root};
use crate::loader::{ALIGN, BatchMut, InputFile, Layout, Loader, Params, Stream, align_up};

/// Concurrent `Get` requests waiting at once; more ends the session.
pub const MAX_PENDING_GETS: usize = 64;

const PAGE: u64 = 4096;
/// Target size for new shared segments when the session cap allows.
pub const SEGMENT_HINT: u64 = 64 << 20;

// ---------------------------------------------------------------------------
// Sealed memfd shared-memory segment arena.

pub struct Segment {
    pub id: u32,
    pub size: u64,
    ptr: *mut u8,
    readonly: OwnedFd,
    pub sent: AtomicBool,
}

// Each region inside the mapping is handed out exclusively to one owner.
unsafe impl Send for Segment {}
unsafe impl Sync for Segment {}

impl Segment {
    pub fn create(id: u32, size: u64) -> io::Result<Segment> {
        let name = CString::new("async-data-loader-shm").unwrap();
        let fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let memfd = unsafe { OwnedFd::from_raw_fd(fd) };
        let len =
            libc::off_t::try_from(size).map_err(|_| io::Error::from_raw_os_error(libc::EFBIG))?;
        cvt(unsafe { libc::ftruncate(memfd.as_raw_fd(), len) })?;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                size as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                memfd.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        let finish = || -> io::Result<OwnedFd> {
            cvt(unsafe { libc::fchmod(memfd.as_raw_fd(), 0o400) })?;
            cvt(unsafe { libc::fcntl(memfd.as_raw_fd(), libc::F_ADD_SEALS, SEALS) })?;
            let path = CString::new(format!("/proc/self/fd/{}", memfd.as_raw_fd())).unwrap();
            let ro = unsafe { libc::open(path.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
            if ro < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(unsafe { OwnedFd::from_raw_fd(ro) })
        };
        match finish() {
            Ok(readonly) => Ok(Segment {
                id,
                size,
                ptr: ptr as *mut u8,
                readonly,
                sent: AtomicBool::new(false),
            }),
            Err(e) => {
                unsafe { libc::munmap(ptr, size as usize) };
                Err(e)
            }
        }
    }

    pub fn readonly_fd(&self) -> BorrowedFd<'_> {
        self.readonly.as_fd()
    }
}

impl Drop for Segment {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.ptr as *mut _, self.size as usize) };
    }
}

fn cvt(r: libc::c_int) -> io::Result<()> {
    if r < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Region {
    pub segment: u32,
    pub offset: u64,
    pub len: u64,
}

#[derive(Debug)]
pub enum AllocError {
    OverCap { need: u64, used: u64, cap: u64 },
    Os(io::Error),
}

impl std::fmt::Display for AllocError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AllocError::OverCap { need, used, cap } => write!(
                f,
                "over the shared memory cap: {need} more bytes wanted, {used} of {cap} in use"
            ),
            AllocError::Os(e) => write!(f, "cannot create a shared segment: {e}"),
        }
    }
}

struct ArenaInner {
    segments: Vec<Arc<Segment>>,
    free: Vec<BTreeMap<u64, u64>>,
    total: u64,
}

/// Shared-memory arena for one session.
pub struct Arena {
    cap: u64,
    inner: Mutex<ArenaInner>,
}

impl Arena {
    pub fn new(cap: u64) -> Arena {
        Arena {
            cap,
            inner: Mutex::new(ArenaInner {
                segments: Vec::new(),
                free: Vec::new(),
                total: 0,
            }),
        }
    }

    pub fn cap(&self) -> u64 {
        self.cap
    }

    pub fn total(&self) -> u64 {
        self.inner.lock().unwrap().total
    }

    pub fn alloc(&self, len: u64) -> Result<(Region, Arc<Segment>), AllocError> {
        let len = align_up(len.max(1), ALIGN).ok_or(AllocError::OverCap {
            need: len,
            used: 0,
            cap: self.cap,
        })?;
        let mut inner = self.inner.lock().unwrap();
        for (i, free) in inner.free.iter_mut().enumerate() {
            let fit = free.iter().find(|(_, l)| **l >= len).map(|(o, l)| (*o, *l));
            if let Some((off, flen)) = fit {
                free.remove(&off);
                if flen > len {
                    free.insert(off + len, flen - len);
                }
                let seg = inner.segments[i].clone();
                return Ok((
                    Region {
                        segment: i as u32,
                        offset: off,
                        len,
                    },
                    seg,
                ));
            }
        }
        let room = self.cap.saturating_sub(inner.total);
        let over = AllocError::OverCap {
            need: len,
            used: inner.total,
            cap: self.cap,
        };
        let mut per = (SEGMENT_HINT.min(room) / len).max(1);
        let size = loop {
            match len.checked_mul(per).and_then(|s| align_up(s, PAGE)) {
                Some(s) if s <= room => break s,
                _ if per > 1 => per -= 1,
                _ => return Err(over),
            }
        };
        let id = u32::try_from(inner.segments.len()).map_err(|_| AllocError::OverCap {
            need: len,
            used: inner.total,
            cap: self.cap,
        })?;
        let seg = Arc::new(Segment::create(id, size).map_err(AllocError::Os)?);
        let mut free = BTreeMap::new();
        if size > len {
            free.insert(len, size - len);
        }
        inner.segments.push(seg.clone());
        inner.free.push(free);
        inner.total += size;
        Ok((
            Region {
                segment: id,
                offset: 0,
                len,
            },
            seg,
        ))
    }

    pub fn free(&self, r: Region) {
        let mut inner = self.inner.lock().unwrap();
        let free = &mut inner.free[r.segment as usize];
        let (mut off, mut len) = (r.offset, r.len);
        if let Some((&poff, &plen)) = free.range(..off).next_back() {
            debug_assert!(poff + plen <= off, "double free");
            if poff + plen == off {
                free.remove(&poff);
                off = poff;
                len += plen;
            }
        }
        if let Some(&nlen) = free.get(&(off + len)) {
            free.remove(&(off + len));
            len += nlen;
        }
        free.insert(off, len);
    }

    pub fn alloc_batch(self: &Arc<Self>, layout: &Layout) -> Result<ShmBatch, AllocError> {
        let (region, segment) = self.alloc(layout.bytes)?;
        Ok(ShmBatch {
            lease: Lease {
                arena: Arc::clone(self),
                region,
            },
            segment,
            arrays: layout.arrays.clone(),
        })
    }
}

pub struct ShmBatch {
    lease: Lease,
    segment: Arc<Segment>,
    arrays: Vec<ArrayDesc>,
}

impl ShmBatch {
    pub fn region(&self) -> Region {
        self.lease.region
    }
    pub fn segment(&self) -> &Arc<Segment> {
        &self.segment
    }
    pub fn arrays(&self) -> &[ArrayDesc] {
        &self.arrays
    }
    pub fn batch_mut(&mut self) -> BatchMut<'_> {
        let r = self.lease.region;
        debug_assert!(r.offset + r.len <= self.segment.size);
        let buf = unsafe {
            std::slice::from_raw_parts_mut(self.segment.ptr.add(r.offset as usize), r.len as usize)
        };
        BatchMut::new(buf, &self.arrays).expect("a layout's arrays lie in its region")
    }
    pub fn into_lease(self) -> Lease {
        self.lease
    }
}

pub struct Lease {
    arena: Arc<Arena>,
    region: Region,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.arena.free(self.region);
    }
}

// ---------------------------------------------------------------------------
// Session server.

struct Registration {
    keep_ready: u32,
    stream: Arc<Stream>,
}

type Producer = Box<dyn Fn(RegistrationId, u64) -> Result<ShmBatch, String> + Send + Sync>;

struct WaiterTracker {
    count: Mutex<usize>,
    zero: Condvar,
}

impl WaiterTracker {
    fn new() -> Self {
        WaiterTracker {
            count: Mutex::new(0),
            zero: Condvar::new(),
        }
    }

    fn enter(self: &Arc<Self>) -> WaiterGuard {
        let mut n = self.count.lock().unwrap();
        *n += 1;
        WaiterGuard(Arc::clone(self))
    }

    fn wait_zero(&self) {
        let mut n = self.count.lock().unwrap();
        while *n > 0 {
            n = self.zero.wait(n).unwrap();
        }
    }
}

struct WaiterGuard(Arc<WaiterTracker>);

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        let mut n = self.0.count.lock().unwrap();
        *n -= 1;
        if *n == 0 {
            self.0.zero.notify_all();
        }
    }
}

struct Session<L: Loader> {
    loader: L,
    config: SessionConfig,
    roots: Vec<Root>,
    params: Vec<ParamSpec>,
    files: (u16, u16),
    conn: OwnedFd,
    send_lock: Mutex<()>,
    arena: Arc<Arena>,
    registrations: Vec<Registration>,
    pool: Mutex<Option<PreloadPool<ShmBatch, Producer>>>,
    leases: Mutex<HashMap<u64, Lease>>,
    next_batch: AtomicU64,
    pending_gets: AtomicUsize,
    shutting_down: AtomicBool,
    waiters: Arc<WaiterTracker>,
}

enum StepOutcome {
    Continue,
    Close,
    Fatal(String),
}

/// Standalone loader binary entry point: parses [`SessionConfig`] from argv,
/// verifies `CONN_FD` is a `SOCK_SEQPACKET` socket, and serves the session.
pub fn run<L: Loader>(loader: L) -> ! {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(config) = SessionConfig::from_args(&args) else {
        eprintln!("loader binary expects --loader-bridge-session arguments");
        std::process::exit(2);
    };
    let conn = unsafe { BorrowedFd::borrow_raw(CONN_FD) };
    if !wire::is_seqpacket(conn) {
        eprintln!("loader-bridge session: fd {CONN_FD} is not a SOCK_SEQPACKET socket");
        std::process::exit(2);
    }
    let conn = unsafe { OwnedFd::from_raw_fd(CONN_FD) };
    match serve_session(loader, config, conn) {
        Ok(()) => std::process::exit(0),
        Err(why) => {
            eprintln!("loader-bridge session ends: {why}");
            std::process::exit(3);
        }
    }
}

/// Serve one client on `conn` until it closes, disconnects, or violates the
/// protocol. Cleans up worker threads before returning.
pub fn serve_session<L: Loader>(
    loader: L,
    config: SessionConfig,
    conn: OwnedFd,
) -> Result<(), String> {
    let mut roots = Vec::new();
    for (name, path) in &config.roots {
        match Root::open(name, path) {
            Ok(r) => roots.push(r),
            Err(e) => {
                let why = format!("data root {name} ({}) cannot be opened: {e}", path.display());
                send_fatal(conn.as_fd(), &why);
                return Err(why);
            }
        }
    }
    let params = loader.params();
    let files = loader.files();
    let session = Arc::new(RwLock::new(Session {
        params,
        files,
        roots,
        arena: Arc::new(Arena::new(config.max_shared_bytes)),
        loader,
        config,
        conn,
        send_lock: Mutex::new(()),
        registrations: Vec::new(),
        pool: Mutex::new(None),
        leases: Mutex::new(HashMap::new()),
        next_batch: AtomicU64::new(0),
        pending_gets: AtomicUsize::new(0),
        shutting_down: AtomicBool::new(false),
        waiters: Arc::new(WaiterTracker::new()),
    }));

    {
        let s = session.read().unwrap();
        let welcome = HostMsg::Welcome {
            loader: s.config.loader.clone(),
            roots: s.roots.iter().map(|r| r.name.clone()).collect(),
            params: s.params.clone(),
            min_files: s.files.0,
            max_files: s.files.1,
            max_shared_bytes: s.config.max_shared_bytes,
            max_workers: s.config.max_workers,
        };
        if let Err(why) = s.reply(s.config.request, &welcome) {
            return shutdown_session(&session, Err(why));
        }
    }

    let result = loop {
        let raw_fd = session.read().unwrap().conn.as_raw_fd();
        let packet = match wire::recv(unsafe { BorrowedFd::borrow_raw(raw_fd) }) {
            Ok(Some(p)) => p,
            Ok(None) => break Ok(()),
            Err(e) => break Err(format!("receive: {e}")),
        };
        if !packet.is_clean() {
            break Err("message with fds, ancillary data or over the size limit".into());
        }
        let (request, msg) = match ClientMsg::decode(&packet.data) {
            Ok(m) => m,
            Err(e) => break Err(format!("malformed message: {e}")),
        };
        match handle(&session, request, msg) {
            StepOutcome::Continue => {}
            StepOutcome::Close => break Ok(()),
            StepOutcome::Fatal(why) => break Err(why),
        }
    };

    shutdown_session(&session, result)
}

fn send_fatal(conn: BorrowedFd<'_>, why: &str) {
    if let Ok(p) = (HostMsg::Fatal {
        message: why.to_owned(),
    })
    .encode(0)
    {
        let _ = wire::send(conn, &p, &[]);
    }
}

fn shutdown_session<L: Loader>(
    session: &Arc<RwLock<Session<L>>>,
    result: Result<(), String>,
) -> Result<(), String> {
    let waiters = {
        let s = session.read().unwrap();
        s.shutting_down.store(true, Ordering::SeqCst);
        if let Err(why) = &result {
            let _g = s.send_lock.lock().unwrap();
            send_fatal(s.conn.as_fd(), why);
        }
        if let Some(pool) = s.pool.lock().unwrap().as_mut() {
            pool.close();
        }
        Arc::clone(&s.waiters)
    };
    waiters.wait_zero();
    result
}

fn handle<L: Loader>(
    session: &Arc<RwLock<Session<L>>>,
    request: u64,
    msg: ClientMsg,
) -> StepOutcome {
    match msg {
        ClientMsg::Hello { .. } => StepOutcome::Fatal("Hello after the handshake".into()),
        ClientMsg::ListDir { root, path, offset } => {
            let s = session.read().unwrap();
            let root = match s.root(&root) {
                Ok(r) => r,
                Err(why) => return StepOutcome::Fatal(why),
            };
            let reply = match root.list(&path, offset) {
                Ok((entries, more)) => HostMsg::Listing { entries, more },
                Err(PathError::Hostile(why)) => return StepOutcome::Fatal(why),
                Err(PathError::NotFound(why)) => HostMsg::Refused {
                    code: RefuseCode::NotFound,
                    message: why,
                },
            };
            match s.reply(request, &reply) {
                Ok(()) => StepOutcome::Continue,
                Err(why) => StepOutcome::Fatal(why),
            }
        }
        ClientMsg::Register {
            keep_ready,
            params,
            files,
            resume,
            on_request,
        } => {
            let mut s = session.write().unwrap();
            match s.register(keep_ready, params, files, resume, on_request) {
                Ok(reply) => match s.reply(request, &reply) {
                    Ok(()) => StepOutcome::Continue,
                    Err(why) => StepOutcome::Fatal(why),
                },
                Err(why) => StepOutcome::Fatal(why),
            }
        }
        ClientMsg::Request {
            registration,
            params,
        } => {
            let s = session.read().unwrap();
            let pool_guard = s.pool.lock().unwrap();
            let Some(pool) = pool_guard.as_ref() else {
                return StepOutcome::Fatal("request before start".into());
            };
            let Some(r) = s.registrations.get(registration as usize) else {
                return StepOutcome::Fatal("request for an unknown registration".into());
            };
            if let Err(why) = r.stream.push_request(params) {
                return StepOutcome::Fatal(format!("request for registration {registration}: {why}"));
            }
            if let Err(why) = pool.request(registration, 1) {
                return StepOutcome::Fatal(why.to_owned());
            }
            StepOutcome::Continue
        }
        ClientMsg::Start { workers } => {
            let mut s = session.write().unwrap();
            if let Err(why) = s.start(workers) {
                return StepOutcome::Fatal(why);
            }
            match s.reply(request, &HostMsg::Started) {
                Ok(()) => StepOutcome::Continue,
                Err(why) => StepOutcome::Fatal(why),
            }
        }
        ClientMsg::Get { registration } => {
            let (consumer, guard) = {
                let s = session.read().unwrap();
                let pool_guard = s.pool.lock().unwrap();
                let Some(pool) = pool_guard.as_ref() else {
                    return StepOutcome::Fatal("get before start".into());
                };
                if registration >= s.registrations.len() as u64 {
                    return StepOutcome::Fatal("get for an unknown registration".into());
                }
                if s.pending_gets.fetch_add(1, Ordering::SeqCst) >= MAX_PENDING_GETS {
                    s.pending_gets.fetch_sub(1, Ordering::SeqCst);
                    return StepOutcome::Fatal("too many gets waiting at once".into());
                }
                let consumer = match pool.consumer() {
                    Ok(c) => c,
                    Err(_) => {
                        s.pending_gets.fetch_sub(1, Ordering::SeqCst);
                        return StepOutcome::Fatal("get before start".into());
                    }
                };
                (consumer, s.waiters.enter())
            };
            let session = Arc::clone(session);
            std::thread::spawn(move || {
                let _guard = guard;
                let got = consumer.get(registration);
                let s = session.read().unwrap();
                s.pending_gets.fetch_sub(1, Ordering::SeqCst);
                if s.shutting_down.load(Ordering::SeqCst) {
                    return;
                }
                match got {
                    Ok(batch) => {
                        let _ = s.send_batch(request, registration, batch);
                    }
                    Err(GetError::Failed(m)) => {
                        let _ = s.reply(
                            request,
                            &HostMsg::GetFailed {
                                closing: false,
                                message: m,
                            },
                        );
                    }
                    Err(GetError::Closing | GetError::Exhausted | GetError::Cancelled) => {
                        let _ = s.reply(
                            request,
                            &HostMsg::GetFailed {
                                closing: true,
                                message: "pool closing".into(),
                            },
                        );
                    }
                    Err(GetError::UnknownBucket(_)) => {
                        let _g = s.send_lock.lock().unwrap();
                        send_fatal(s.conn.as_fd(), "get for an unknown registration");
                    }
                }
            });
            StepOutcome::Continue
        }
        ClientMsg::Release { batch } => {
            let s = session.read().unwrap();
            if s.leases.lock().unwrap().remove(&batch).is_none() {
                return StepOutcome::Fatal("release of a batch the client does not hold".into());
            }
            StepOutcome::Continue
        }
        ClientMsg::ReadyCounts => {
            let s = session.read().unwrap();
            let counts = match s.pool.lock().unwrap().as_ref() {
                Some(p) => p
                    .ready_counts()
                    .into_iter()
                    .map(|(id, n)| (id, n as u64))
                    .collect(),
                None => (0..s.registrations.len() as u64)
                    .map(|id| (id, 0))
                    .collect(),
            };
            match s.reply(request, &HostMsg::ReadyCounts(counts)) {
                Ok(()) => StepOutcome::Continue,
                Err(why) => StepOutcome::Fatal(why),
            }
        }
        ClientMsg::Close => {
            let s = session.read().unwrap();
            let _ = s.reply(request, &HostMsg::Closed);
            StepOutcome::Close
        }
    }
}

impl<L: Loader> Session<L> {
    fn conn(&self) -> BorrowedFd<'_> {
        self.conn.as_fd()
    }

    fn send(&self, packet: &[u8], fds: &[BorrowedFd<'_>]) -> Result<(), String> {
        wire::send(self.conn(), packet, fds).map_err(|e| format!("send: {e}"))
    }

    fn reply(&self, request: u64, msg: &HostMsg) -> Result<(), String> {
        let packet = msg
            .encode(request)
            .map_err(|e| format!("reply does not encode: {e}"))?;
        let _g = self.send_lock.lock().unwrap();
        self.send(&packet, &[])
    }

    fn root(&self, name: &str) -> Result<&Root, String> {
        self.roots
            .iter()
            .find(|r| r.name == name)
            .ok_or_else(|| format!("unknown data root {name:?}"))
    }

    fn register(
        &mut self,
        keep_ready: u32,
        values: Vec<(String, Value)>,
        files: Vec<FileRef>,
        resume: Option<Vec<u8>>,
        on_request: bool,
    ) -> Result<HostMsg, String> {
        if self.pool.lock().unwrap().is_some() {
            return Err("register after start".into());
        }
        if keep_ready == 0 {
            return Err("keep_ready must be greater than zero".into());
        }
        if self.registrations.len() >= MAX_REGISTRATIONS {
            return Err("too many registrations".into());
        }
        let params = Params::resolve(&self.params, values)?;
        let (min, max) = self.files;
        if files.len() < min as usize || files.len() > max as usize {
            return Err(format!(
                "{} files given, the loader takes {min} to {max}",
                files.len()
            ));
        }
        let mut opened = Vec::with_capacity(files.len());
        let takes_dirs = self.loader.takes_dirs();
        for f in files {
            let root = self.root(&f.root)?;
            let got = match root.open_file(&f.path) {
                Ok(file) => Ok((file, None)),
                Err(PathError::NotFound(_)) if takes_dirs => {
                    root.open_dir(&f.path).and_then(|d| match d.as_file() {
                        Ok(file) => Ok((file, Some(d))),
                        Err(e) => Err(PathError::NotFound(format!("{}/{}: {e}", f.root, f.path))),
                    })
                }
                Err(e) => Err(e),
            };
            match got {
                Ok((file, dir)) => opened.push(InputFile {
                    root: f.root,
                    path: f.path,
                    file,
                    dir,
                }),
                Err(PathError::Hostile(why)) => return Err(why),
                Err(PathError::NotFound(why)) => {
                    return Ok(HostMsg::Refused {
                        code: RefuseCode::NotFound,
                        message: why,
                    });
                }
            }
        }
        let refused = |message| {
            Ok(HostMsg::Refused {
                code: RefuseCode::Loader,
                message,
            })
        };
        let source = match self.loader.open(&params, opened, resume.as_deref()) {
            Ok(s) => s,
            Err(why) => return refused(why),
        };
        let stream = match Stream::new(source, on_request) {
            Ok(s) => s,
            Err(why) => return refused(why),
        };
        let metadata = stream.source_metadata().map(|m| m.to_vec());
        if let Some(m) = &metadata {
            if m.len() > MAX_SOURCE_METADATA {
                return refused(format!(
                    "source metadata is {} bytes, over bridge limit {MAX_SOURCE_METADATA}",
                    m.len()
                ));
            }
        }
        let request_params = stream.request_params().to_vec();
        self.registrations.push(Registration {
            keep_ready,
            stream: Arc::new(stream),
        });
        self.check_cap(1)?;
        Ok(HostMsg::Registered {
            registration: self.registrations.len() as u64 - 1,
            request_params,
            metadata,
        })
    }

    fn check_cap(&self, workers: u32) -> Result<(), String> {
        let need = self.registrations.iter().try_fold(0u64, |acc, r| {
            let items = (r.keep_ready as u64)
                .checked_add(workers as u64)?
                .checked_add(1)?;
            acc.checked_add(items.checked_mul(r.stream.max_layout().bytes)?)
        });
        let cap = self.arena.cap();
        match need {
            Some(n) if n <= cap => Ok(()),
            Some(n) => Err(format!(
                "over the shared memory cap: the registrations need {n} bytes, the cap is {cap}"
            )),
            None => Err("over the shared memory cap: size overflows".into()),
        }
    }

    fn start(&mut self, workers: u32) -> Result<(), String> {
        if self.pool.lock().unwrap().is_some() {
            return Err("start twice".into());
        }
        if self.registrations.is_empty() {
            return Err("start without registrations".into());
        }
        if workers == 0 || workers > self.config.max_workers {
            return Err(format!(
                "{workers} workers asked for, at most {} allowed",
                self.config.max_workers
            ));
        }
        self.check_cap(workers)?;
        let jobs: Vec<Arc<Stream>> = self
            .registrations
            .iter()
            .map(|r| Arc::clone(&r.stream))
            .collect();
        let arena = Arc::clone(&self.arena);
        let producer: Producer = Box::new(move |id, ticket| {
            let prepared = jobs[id as usize].next(ticket)?;
            let mut batch = arena
                .alloc_batch(prepared.layout())
                .map_err(|e| e.to_string())?;
            prepared.fill(&mut batch.batch_mut())?;
            Ok(batch)
        });
        let mut pool = PreloadPool::new(producer, workers as usize).map_err(str::to_owned)?;
        for (i, r) in self.registrations.iter().enumerate() {
            let keep_ready = r.keep_ready as usize;
            let id = match r.stream.on_request() {
                true => pool.register_on_request(keep_ready),
                false => pool.register(keep_ready),
            }
            .map_err(str::to_owned)?;
            assert_eq!(id, i as u64);
        }
        pool.start().map_err(str::to_owned)?;
        *self.pool.lock().unwrap() = Some(pool);
        Ok(())
    }

    fn send_batch(&self, request: u64, registration: u64, batch: ShmBatch) -> Result<(), String> {
        let id = self.next_batch.fetch_add(1, Ordering::SeqCst);
        let region = batch.region();
        let segment = Arc::clone(batch.segment());
        let arrays = batch.arrays().to_vec();
        self.leases.lock().unwrap().insert(id, batch.into_lease());
        let _g = self.send_lock.lock().unwrap();
        let first = !segment.sent.load(Ordering::SeqCst);
        let desc = BatchDesc {
            batch: id,
            registration,
            segment: region.segment,
            offset: region.offset,
            len: region.len,
            new_segment: first.then_some(segment.size),
            arrays,
        };
        let packet = HostMsg::Batch(desc)
            .encode(request)
            .map_err(|e| format!("batch: {e}"))?;
        if first {
            self.send(&packet, &[segment.readonly_fd()])?;
            segment.sent.store(true, Ordering::SeqCst);
        } else {
            self.send(&packet, &[])?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bridge::proto::DType;

    #[test]
    fn arena_alloc_reuses_and_coalesces() {
        let arena = Arc::new(Arena::new(1 << 20));
        let (a, _) = arena.alloc(100).unwrap();
        let (b, _) = arena.alloc(100).unwrap();
        assert_eq!(a.segment, b.segment);
        assert_eq!(b.offset, 128);
        arena.free(a);
        arena.free(b);
        let (c, _) = arena.alloc(256).unwrap();
        assert_eq!(c.offset, 0);
        assert_eq!(arena.total(), 1 << 20);
    }

    #[test]
    fn arena_over_cap_is_refused() {
        let arena = Arc::new(Arena::new(8192));
        assert!(matches!(
            arena.alloc(8193),
            Err(AllocError::OverCap { .. })
        ));
        let (_a, _) = arena.alloc(8192).unwrap();
        assert!(matches!(arena.alloc(1), Err(AllocError::OverCap { .. })));
    }

    #[test]
    fn layout_aligns_arrays() {
        let l = Layout::new(&[
            ("a".into(), DType::U8, vec![3]),
            ("b".into(), DType::U64, vec![2]),
        ])
        .unwrap();
        assert_eq!(l.arrays[1].offset, 64);
        assert_eq!(l.bytes, 128);
        assert!(Layout::new(&[("a".into(), DType::U64, vec![u64::MAX, 2])]).is_none());
    }
}

//! PyO3 adapter for the bounded preparation pool, Rust loaders, and native CPU
//! task-group executor.
//!
//! `RustPreloader` supports:
//! - a Python callable (`RustPreloader(produce, n_threads, persistent=False)`),
//!   with optional finite `count`, `on_request`, `cancel`, and `rearm`;
//! - a Rust loader (`RustPreloader(None, n_threads, loader=...)`), running
//!   either as a local child process (`backend="local"`) or behind the
//!   loader-bridge socket (`backend="bridge"`), with typed parameters,
//!   zero-copy read-only shared-memory NumPy arrays, `RESUME_STATE`,
//!   per-item `METADATA`, and registration-level `source_metadata`.
//!
//! `cpu_executor(workers=8)` returns a PyCapsule (`"async_ready_pool.cpu.v1"`)
//! implementing `include/cpu_executor.h`.

use std::os::raw::c_int;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyInt, PyList};
use pyo3::{create_exception, ffi};

use crate::bridge::client::{ArrayView, Client, DEFAULT_SOCKET, Error, LoaderInfo};
use crate::bridge::proto::{EntryKind, FileRef, ParamSpec, RefuseCode};
use crate::core::{PreloadCore, PreloadPool, RegistrationId};
use crate::loader::{METADATA, RESUME_STATE};
use crate::py_local::{OwnedArrayView, describe_params, get_error_to_py, params_from_py};

type Batch = Py<PyAny>;
type PythonProducer = Box<dyn Fn(RegistrationId, u64) -> Result<Batch, String> + Send + Sync>;

const CPU_CAPSULE: &std::ffi::CStr = c"async_ready_pool.cpu.v1";

create_exception!(
    _native,
    SessionEnded,
    PyRuntimeError,
    "The loader's session ended: the server ended it, or the connection broke."
);

/// Shared memory a local loader may use when the caller sets none.
const DEFAULT_LOCAL_SHARED: u64 = 4 << 30;

/// Native callers retain this capsule while synchronously borrowing task data.
#[pyfunction]
#[pyo3(signature = (workers = 8))]
fn cpu_executor(py: Python<'_>, workers: usize) -> PyResult<Py<PyAny>> {
    let api = crate::cpu::Api::new(workers).map_err(PyValueError::new_err)?;
    let pointer = Box::into_raw(api);
    let capsule = unsafe {
        ffi::PyCapsule_New(
            pointer.cast(),
            CPU_CAPSULE.as_ptr(),
            Some(drop_cpu_executor),
        )
    };
    if capsule.is_null() {
        unsafe {
            drop(Box::from_raw(pointer));
        }
        return Err(PyErr::fetch(py));
    }
    Ok(unsafe { Bound::from_owned_ptr(py, capsule) }.unbind())
}

unsafe extern "C" fn drop_cpu_executor(capsule: *mut ffi::PyObject) {
    let pointer = unsafe { ffi::PyCapsule_GetPointer(capsule, CPU_CAPSULE.as_ptr()) };
    if !pointer.is_null() {
        unsafe {
            drop(Box::from_raw(pointer.cast::<crate::cpu::Api>()));
        }
    }
}

/// One shared-memory array, exported read-only through the buffer protocol.
#[pyclass(frozen, module = "async_ready_pool._native")]
struct SharedArray {
    view: ArrayView,
}

#[pymethods]
impl SharedArray {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.get();
        // readonly = 1: a request for a writable buffer fails with BufferError.
        let r = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                this.view.as_ptr() as *mut _,
                this.view.len_bytes() as ffi::Py_ssize_t,
                1,
                flags,
            )
        };
        if r != 0 {
            return Err(PyErr::fetch(slf.py()));
        }
        Ok(())
    }

    unsafe fn __releasebuffer__(&self, _view: *mut ffi::Py_buffer) {}

    fn __len__(&self) -> usize {
        self.view.len_bytes()
    }
}

fn to_py(e: Error, registration: Option<u64>) -> PyErr {
    match e {
        Error::UnknownLoader(m) => PyValueError::new_err(m),
        Error::Refused(RefuseCode::NotFound, m) => PyFileNotFoundError::new_err(m),
        Error::Refused(_, m) => PyValueError::new_err(m),
        Error::ProducerFailed(m) => PyRuntimeError::new_err(match registration {
            Some(r) => format!("producer failed for registration {r}: {m}"),
            None => m,
        }),
        Error::Closing => PyRuntimeError::new_err("preloader is closed or not started"),
        Error::Disconnected(m) => SessionEnded::new_err(format!("loader session ended: {m}")),
        Error::Io(m) => SessionEnded::new_err(m),
    }
}

fn split_file(info: &LoaderInfo, s: &str) -> PyResult<FileRef> {
    let (root, path) = s.split_once('/').unwrap_or((s, ""));
    if !info.roots.iter().any(|r| r == root) {
        return Err(PyValueError::new_err(format!(
            "{s:?}: the first component must be a data root ({})",
            info.roots.join(", ")
        )));
    }
    Ok(FileRef {
        root: root.to_owned(),
        path: path.to_owned(),
    })
}

struct LoaderState {
    client: Arc<Client>,
    workers: u32,
    /// Per registration: on_request flag and request parameter specs.
    registrations: Vec<(bool, Vec<ParamSpec>)>,
    started: bool,
    closed: bool,
}

enum Inner {
    Callback(Mutex<PreloadPool<Batch, PythonProducer>>),
    Loader(Mutex<LoaderState>),
}

impl Inner {
    fn close_blocking(&mut self) {
        match self {
            Inner::Callback(pool) => pool.get_mut().unwrap().close(),
            Inner::Loader(state) => {
                let st = state.get_mut().unwrap();
                if !st.closed {
                    st.closed = true;
                    let _ = st.client.close();
                }
            }
        }
    }
}

#[pyclass]
pub struct RustPreloader {
    inner: Inner,
}

impl RustPreloader {
    fn callback_consumer(&self, py: Python<'_>) -> PyResult<Arc<PreloadCore<Batch>>> {
        match &self.inner {
            Inner::Callback(pool) => py
                .detach(|| pool.lock().unwrap().consumer())
                .map_err(|_| PyRuntimeError::new_err("preloader is closed or not started")),
            Inner::Loader(_) => Err(PyValueError::new_err(
                "cancel is only supported for Python callback producers, not loaders",
            )),
        }
    }
}

#[pymethods]
impl RustPreloader {
    /// `RustPreloader(produce, n_threads, persistent=False)` runs `produce(id)`;
    /// `RustPreloader(None, n_threads, loader="name", ...)` runs a Rust loader.
    #[new]
    #[pyo3(signature = (produce = None, n_threads = 1, persistent = false, *, loader = None, backend = None, socket = None, program = None, roots = None, max_shared_bytes = None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        produce: Option<Py<PyAny>>,
        n_threads: usize,
        persistent: bool,
        loader: Option<String>,
        backend: Option<String>,
        socket: Option<PathBuf>,
        program: Option<PathBuf>,
        roots: Option<Vec<(String, PathBuf)>>,
        max_shared_bytes: Option<u64>,
    ) -> PyResult<Self> {
        match (produce, loader) {
            (Some(produce), None) => {
                if backend.is_some()
                    || socket.is_some()
                    || program.is_some()
                    || roots.is_some()
                    || max_shared_bytes.is_some()
                {
                    return Err(PyValueError::new_err(
                        "backend, socket, program and roots are for loaders",
                    ));
                }
                let callback = Arc::new(produce);
                let producer: PythonProducer = Box::new(move |registration, _ticket| {
                    Python::attach(|py| {
                        callback
                            .bind(py)
                            .call1((registration,))
                            .map(|value| value.unbind())
                            .map_err(|error| format!("producer raised: {error}"))
                    })
                });
                let pool = PreloadPool::with_persistence(producer, n_threads, persistent)
                    .map_err(PyValueError::new_err)?;
                Ok(Self {
                    inner: Inner::Callback(Mutex::new(pool)),
                })
            }
            (None, Some(loader)) => {
                if persistent {
                    return Err(PyValueError::new_err(
                        "persistent workers are for Python callback producers, not loaders",
                    ));
                }
                if n_threads == 0 {
                    return Err(PyValueError::new_err("workers must be >= 1"));
                }
                let workers = u32::try_from(n_threads)
                    .map_err(|_| PyValueError::new_err("too many workers"))?;
                let backend = backend
                    .or_else(|| std::env::var("ASYNC_READY_POOL_BACKEND").ok())
                    .unwrap_or_else(|| "local".into());
                let client = match backend.as_str() {
                    "bridge" => {
                        if program.is_some() || roots.is_some() {
                            return Err(PyValueError::new_err(
                                "the bridge backend's loaders and data roots are the server's; \
                                 program and roots are for backend=\"local\"",
                            ));
                        }
                        let socket = socket
                            .or_else(|| std::env::var_os("LOADER_BRIDGE_SOCKET").map(PathBuf::from))
                            .unwrap_or_else(|| PathBuf::from(DEFAULT_SOCKET));
                        py.detach(|| Client::connect(&socket, &loader))
                            .map_err(|e| to_py(e, None))?
                    }
                    "local" => {
                        let Some(program) = program else {
                            return Err(PyValueError::new_err(
                                "backend \"local\" needs program= (the loader binary)",
                            ));
                        };
                        let roots = roots.unwrap_or_default();
                        let shared = max_shared_bytes.unwrap_or(DEFAULT_LOCAL_SHARED);
                        py.detach(|| {
                            Client::spawn_local(&program, &loader, &roots, shared, workers)
                        })
                        .map_err(|e| to_py(e, None))?
                    }
                    other => {
                        return Err(PyValueError::new_err(format!(
                            "unknown backend {other:?} (local, bridge)"
                        )));
                    }
                };
                if workers > client.info().max_workers {
                    return Err(PyValueError::new_err(format!(
                        "n_threads {workers} is over the loader's max of {}",
                        client.info().max_workers
                    )));
                }
                Ok(Self {
                    inner: Inner::Loader(Mutex::new(LoaderState {
                        client: Arc::new(client),
                        workers,
                        registrations: Vec::new(),
                        started: false,
                        closed: false,
                    })),
                })
            }
            (Some(_), Some(_)) => Err(PyValueError::new_err(
                "give either a producer or a loader, not both",
            )),
            (None, None) => Err(PyValueError::new_err("give a producer or a loader")),
        }
    }

    /// Register one producer slot and return its registration ID.
    ///
    /// Supports both legacy calling forms:
    /// - callback pool: `register(keep_ready, count=None)` (or `register(keep_ready, count)`
    ///   with a positional integer count, or `on_request=True`);
    /// - Rust loader: `register(keep_ready, params=None, files=None, *, resume=None, on_request=False)`.
    #[pyo3(signature = (keep_ready, params = None, files = None, *, count = None, resume = None, on_request = false))]
    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        py: Python<'_>,
        keep_ready: usize,
        params: Option<Bound<'_, PyAny>>,
        files: Option<Vec<String>>,
        mut count: Option<usize>,
        resume: Option<Vec<u8>>,
        on_request: bool,
    ) -> PyResult<RegistrationId> {
        // Disambiguate positional second argument: `dict` is loader params,
        // `int` (non-bool) is finite callback plan `count`.
        let params_dict: Option<Bound<'_, PyDict>> = match params {
            None => None,
            Some(obj) => {
                if let Ok(d) = obj.cast::<PyDict>() {
                    Some(d.clone())
                } else if obj.is_instance_of::<PyInt>() && !obj.is_instance_of::<PyBool>() {
                    if count.is_some() {
                        return Err(PyValueError::new_err("count specified twice"));
                    }
                    count = Some(obj.extract::<usize>()?);
                    None
                } else {
                    return Err(PyTypeError::new_err(
                        "second argument to register must be a params dict or an int count",
                    ));
                }
            }
        };

        let loader_mutex = match &self.inner {
            Inner::Callback(pool) => {
                if params_dict.is_some() || files.is_some() || resume.is_some() {
                    return Err(PyValueError::new_err(
                        "params, files and resume are for loaders",
                    ));
                }
                if on_request && count.is_some() {
                    return Err(PyValueError::new_err(
                        "cannot combine count with on_request",
                    ));
                }
                return py
                    .detach(|| {
                        let mut guard = pool.lock().unwrap();
                        if on_request {
                            guard.register_on_request(keep_ready)
                        } else {
                            guard.register_limit(keep_ready, count)
                        }
                    })
                    .map_err(PyValueError::new_err);
            }
            Inner::Loader(state) => state,
        };

        if count.is_some() {
            return Err(PyValueError::new_err(
                "count is for Python callback producers, not loaders",
            ));
        }

        let (client, info) = {
            let state = loader_mutex.lock().unwrap();
            if state.closed {
                return Err(PyValueError::new_err("pool has been closed"));
            }
            if state.started {
                return Err(PyValueError::new_err("register must happen before start"));
            }
            (Arc::clone(&state.client), state.client.info().clone())
        };

        let keep_ready = u32::try_from(keep_ready)
            .ok()
            .filter(|k| *k > 0)
            .ok_or_else(|| PyValueError::new_err("keep_ready must be greater than zero"))?;
        let values = params_from_py(&info.params, params_dict.as_ref())?;
        if resume
            .as_ref()
            .is_some_and(|r| r.len() > crate::bridge::proto::MAX_RESUME)
        {
            return Err(PyValueError::new_err("resume state over its size limit"));
        }
        let files = files
            .unwrap_or_default()
            .iter()
            .map(|f| split_file(&info, f))
            .collect::<PyResult<Vec<_>>>()?;
        if files.len() < info.min_files as usize || files.len() > info.max_files as usize {
            return Err(PyValueError::new_err(format!(
                "{} files given, the loader takes {} to {}",
                files.len(),
                info.min_files,
                info.max_files
            )));
        }
        let (id, request_params) = py
            .detach(|| client.register(keep_ready, values, files, resume, on_request))
            .map_err(|e| to_py(e, None))?;
        let mut state = loader_mutex.lock().unwrap();
        if id != state.registrations.len() as u64 {
            return Err(SessionEnded::new_err(
                "the host numbered a registration out of order",
            ));
        }
        state.registrations.push((on_request, request_params));
        Ok(id)
    }

    /// Ask a registration on request for its next item.
    #[pyo3(signature = (registration, params = None))]
    fn request(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
        params: Option<Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let loader_mutex = match &self.inner {
            Inner::Callback(pool) => {
                if params.is_some() {
                    return Err(PyValueError::new_err("request parameters are for loaders"));
                }
                return py
                    .detach(|| pool.lock().unwrap().request(registration, 1))
                    .map_err(PyValueError::new_err);
            }
            Inner::Loader(state) => state,
        };
        let (client, specs) = {
            let state = loader_mutex.lock().unwrap();
            if !state.started || state.closed {
                return Err(PyRuntimeError::new_err(
                    "preloader is closed or not started",
                ));
            }
            let Some((on_request, specs)) = state.registrations.get(registration as usize) else {
                return Err(PyValueError::new_err(format!(
                    "unknown registration {registration}"
                )));
            };
            if !on_request {
                return Err(PyValueError::new_err(format!(
                    "registration {registration} is kept ready, not on request"
                )));
            }
            (Arc::clone(&state.client), specs.clone())
        };
        let values = params_from_py(&specs, params.as_ref())?;
        py.detach(|| client.request(registration, values))
            .map_err(|e| to_py(e, Some(registration)))
    }

    /// Parameters each request of a loader registration takes, by name.
    fn request_params(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<Py<PyDict>> {
        let Inner::Loader(state_mutex) = &self.inner else {
            return Err(PyValueError::new_err(
                "this preloader runs a Python producer, not a loader",
            ));
        };
        let specs = {
            let state = state_mutex.lock().unwrap();
            match state.registrations.get(registration as usize) {
                Some((_, specs)) => specs.clone(),
                None => {
                    return Err(PyValueError::new_err(format!(
                        "unknown registration {registration}"
                    )));
                }
            }
        };
        describe_params(py, &specs)
    }

    /// Registration-level metadata returned by `Source::metadata()` for `registration`.
    fn source_metadata(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
    ) -> PyResult<Option<Py<PyBytes>>> {
        match &self.inner {
            Inner::Callback(pool) => {
                let exists = pool.lock().unwrap().has_registration(registration);
                if !exists {
                    return Err(PyValueError::new_err(format!(
                        "unknown registration {registration}"
                    )));
                }
                Ok(None)
            }
            Inner::Loader(state_mutex) => {
                let meta = {
                    let state = state_mutex.lock().unwrap();
                    if registration >= state.registrations.len() as u64 {
                        return Err(PyValueError::new_err(format!(
                            "unknown registration {registration}"
                        )));
                    }
                    state.client.source_metadata(registration)
                };
                Ok(meta.map(|b| PyBytes::new(py, &b).unbind()))
            }
        }
    }

    fn start(&self, py: Python<'_>) -> PyResult<()> {
        let loader_mutex = match &self.inner {
            Inner::Callback(pool) => {
                return py
                    .detach(|| pool.lock().unwrap().start())
                    .map_err(PyRuntimeError::new_err);
            }
            Inner::Loader(state) => state,
        };
        let (client, workers) = {
            let state = loader_mutex.lock().unwrap();
            if state.closed {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            }
            if state.started {
                return Err(PyRuntimeError::new_err("pool has already been started"));
            }
            if state.registrations.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "register at least one producer before start",
                ));
            }
            (Arc::clone(&state.client), state.workers)
        };
        py.detach(|| client.start(workers))
            .map_err(|e| to_py(e, None))?;
        loader_mutex.lock().unwrap().started = true;
        Ok(())
    }

    /// Pop the next ready item for `registration`.
    fn get(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<Py<PyAny>> {
        match &self.inner {
            Inner::Callback(pool) => {
                let consumer = py
                    .detach(|| pool.lock().unwrap().consumer())
                    .map_err(|_| PyRuntimeError::new_err("preloader is closed or not started"))?;
                py.detach(|| consumer.get(registration))
                    .map_err(|error| get_error_to_py(error, registration))
            }
            Inner::Loader(state_mutex) => {
                let client = {
                    let state = state_mutex.lock().unwrap();
                    if !state.started || state.closed {
                        return Err(PyRuntimeError::new_err(
                            "preloader is closed or not started",
                        ));
                    }
                    if registration >= state.registrations.len() as u64 {
                        return Err(PyValueError::new_err(format!(
                            "unknown registration {registration}"
                        )));
                    }
                    Arc::clone(&state.client)
                };
                let batch = py
                    .detach(|| client.get(registration))
                    .map_err(|e| to_py(e, Some(registration)))?;
                let numpy = py.import("numpy")?;
                let dtype_ctor = numpy.getattr("dtype")?;
                let out = PyDict::new(py);
                for view in batch.arrays() {
                    let dtype = view.dtype.numpy();
                    let shape: Vec<u64> = view.shape.clone();
                    let name = view.name.clone();
                    let buf = Bound::new(py, SharedArray { view })?;
                    let flat = numpy.call_method1("frombuffer", (buf, dtype_ctor.call1((dtype,))?))?;
                    out.set_item(name, flat.call_method1("reshape", (shape,))?)?;
                }
                Ok(out.into_any().unbind())
            }
        }
    }

    /// Discard pending items for `registration` after waiting for in-flight
    /// callbacks to complete.
    fn cancel(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<()> {
        let consumer = self.callback_consumer(py)?;
        py.detach(|| consumer.cancel(registration))
            .map_err(|error| get_error_to_py(error, registration))
    }

    /// Rearm a cancelled registration on a persistent callback pool.
    #[pyo3(signature = (registration, keep_ready, count = None))]
    fn rearm(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
        keep_ready: usize,
        count: Option<usize>,
    ) -> PyResult<()> {
        let Inner::Callback(pool) = &self.inner else {
            return Err(PyValueError::new_err(
                "rearm is only supported for Python callback producers, not loaders",
            ));
        };
        py.detach(|| {
            pool.lock()
                .unwrap()
                .rearm_limit(registration, keep_ready, count)
        })
        .map_err(PyValueError::new_err)
    }

    fn ready_counts(&self, py: Python<'_>) -> PyResult<Vec<(u64, usize)>> {
        match &self.inner {
            Inner::Callback(pool) => Ok(py.detach(|| pool.lock().unwrap().ready_counts())),
            Inner::Loader(state_mutex) => {
                let client = {
                    let state = state_mutex.lock().unwrap();
                    if state.closed {
                        return Ok(Vec::new());
                    }
                    Arc::clone(&state.client)
                };
                let counts = py
                    .detach(|| client.ready_counts())
                    .map_err(|e| to_py(e, None))?;
                Ok(counts.into_iter().map(|(id, n)| (id, n as usize)).collect())
            }
        }
    }

    fn close(&self, py: Python<'_>) {
        match &self.inner {
            Inner::Callback(pool) => py.detach(|| pool.lock().unwrap().close()),
            Inner::Loader(state_mutex) => {
                let client = {
                    let mut state = state_mutex.lock().unwrap();
                    if state.closed {
                        return;
                    }
                    state.closed = true;
                    Arc::clone(&state.client)
                };
                let _ = py.detach(|| client.close());
            }
        }
    }

    /// List entries of a directory under a loader's data roots.
    #[pyo3(signature = (path = ""))]
    fn list_files<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyList>> {
        let Inner::Loader(state_mutex) = &self.inner else {
            return Err(PyValueError::new_err(
                "this preloader runs a Python producer, not a loader",
            ));
        };
        let (client, info) = {
            let state = state_mutex.lock().unwrap();
            (Arc::clone(&state.client), state.client.info().clone())
        };
        let out = PyList::empty(py);
        if path.is_empty() {
            for r in &info.roots {
                out.append((r.as_str(), "dir", 0u64))?;
            }
            return Ok(out);
        }
        let f = split_file(&info, path.trim_end_matches('/'))?;
        let mut offset = 0u32;
        loop {
            let (entries, more) = py
                .detach(|| client.list_dir(&f.root, &f.path, offset))
                .map_err(|e| to_py(e, None))?;
            offset += entries.len() as u32;
            for e in entries {
                let kind = match e.kind {
                    EntryKind::File => "file",
                    EntryKind::Dir => "dir",
                    EntryKind::Symlink => "symlink",
                    EntryKind::Other => "other",
                };
                out.append((e.name, kind, e.size))?;
            }
            if !more {
                return Ok(out);
            }
        }
    }

    /// A loader's name, data roots, parameters, and limits.
    #[getter]
    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let Inner::Loader(state_mutex) = &self.inner else {
            return Err(PyValueError::new_err(
                "this preloader runs a Python producer, not a loader",
            ));
        };
        let i = state_mutex.lock().unwrap().client.info().clone();
        let d = PyDict::new(py);
        d.set_item("loader", &i.loader)?;
        d.set_item("roots", i.roots)?;
        d.set_item("params", describe_params(py, &i.params)?)?;
        d.set_item("files", (i.min_files, i.max_files))?;
        d.set_item("max_shared_bytes", i.max_shared_bytes)?;
        d.set_item("max_workers", i.max_workers)?;
        Ok(d)
    }
}

impl Drop for RustPreloader {
    fn drop(&mut self) {
        // Release the GIL before joining worker threads so callback workers
        // waiting on `Python::attach` cannot deadlock during GC/drop.
        let mut slot = Some(&mut self.inner);
        if Python::try_attach(|py| {
            if let Some(inner) = slot.take() {
                py.detach(|| inner.close_blocking());
            }
        })
        .is_none()
        {
            if let Some(inner) = slot.take() {
                inner.close_blocking();
            }
        }
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustPreloader>()?;
    m.add_class::<OwnedArrayView>()?;
    m.add_function(wrap_pyfunction!(cpu_executor, m)?)?;
    m.add("SessionEnded", m.py().get_type::<SessionEnded>())?;
    m.add("DEFAULT_SOCKET", DEFAULT_SOCKET)?;
    m.add("RESUME_STATE", RESUME_STATE)?;
    m.add("METADATA", METADATA)?;
    Ok(())
}

//! Reusable PyO3 adapter for exposing any in-process [`LocalPool<L>`] to Python
//! with zero-copy read-only NumPy buffer views and GIL-free background preparation.
//!
//! A downstream Rust loader crate only needs a thin `#[pyclass]` delegating its
//! methods to [`LocalPoolHandle<MyLoader>`]:
//!
//! ```ignore
//! #[pyclass]
//! pub struct MyPyPool(LocalPoolHandle<MyLoader>);
//! ```

use std::os::raw::c_int;
#[cfg(target_os = "linux")]
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(target_os = "linux")]
use std::sync::Mutex;

use pyo3::exceptions::{PyRuntimeError, PyStopIteration, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyByteArray, PyBytes, PyDict, PyString};

use crate::bridge::proto::{EntryKind, ParamKind, ParamSpec, Value};
use crate::core::{GetError, RegistrationId};
#[cfg(target_os = "linux")]
use crate::loader::{Loader, LocalPool};
use crate::loader::OwnedBatch;

/// One array slice inside a Rust [`OwnedBatch`], exported read-only through the
/// Python buffer protocol. Holds an `Arc<OwnedBatch>` alive until NumPy drops
/// the array view.
#[pyclass(frozen, module = "async_ready_pool._native")]
pub struct OwnedArrayView {
    batch: Arc<OwnedBatch>,
    array_index: usize,
}

impl OwnedArrayView {
    pub fn new(batch: Arc<OwnedBatch>, array_index: usize) -> Self {
        Self { batch, array_index }
    }
}

#[pymethods]
impl OwnedArrayView {
    unsafe fn __getbuffer__(
        slf: Bound<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let this = slf.get();
        let bytes = this.batch.bytes(this.array_index);
        // readonly = 1: any request for a writable buffer raises BufferError.
        let r = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                bytes.as_ptr() as *mut _,
                bytes.len() as ffi::Py_ssize_t,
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
        self.batch.bytes(self.array_index).len()
    }
}

/// Convert one Python parameter value against `specs` and validate its bounds.
pub fn value_from_py(specs: &[ParamSpec], name: &str, v: &Bound<'_, PyAny>) -> PyResult<Value> {
    let Some(spec) = specs.iter().find(|p| p.name == name) else {
        let known: Vec<_> = specs.iter().map(|p| p.name.as_str()).collect();
        return Err(PyValueError::new_err(format!(
            "unknown parameter {name:?} (known: {})",
            known.join(", ")
        )));
    };
    let value = match &spec.kind {
        ParamKind::Bool => Value::Bool(v.extract()?),
        ParamKind::Int { .. } => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "parameter {name:?} takes an int"
                )));
            }
            Value::Int(v.extract()?)
        }
        ParamKind::Float { .. } => {
            if v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "parameter {name:?} takes a float"
                )));
            }
            Value::Float(v.extract()?)
        }
        ParamKind::Choice(_) => Value::Choice(v.extract()?),
        ParamKind::Ints { .. } => {
            let mut out = Vec::new();
            for x in v.try_iter()? {
                let x = x?;
                if x.is_instance_of::<PyBool>() {
                    return Err(PyValueError::new_err(format!(
                        "parameter {name:?} takes ints"
                    )));
                }
                out.push(x.extract::<i64>()?);
            }
            Value::Ints(out)
        }
        ParamKind::Str { .. } => {
            if !v.is_instance_of::<PyString>() {
                return Err(PyValueError::new_err(format!(
                    "parameter {name:?} takes a str"
                )));
            }
            Value::Str(v.extract()?)
        }
        ParamKind::Bytes { .. } => {
            if let Ok(b) = v.cast::<PyBytes>() {
                Value::Bytes(b.as_bytes().to_vec())
            } else if let Ok(b) = v.cast::<PyByteArray>() {
                Value::Bytes(b.to_vec())
            } else {
                return Err(PyValueError::new_err(format!(
                    "parameter {name:?} takes bytes"
                )));
            }
        }
    };
    if !spec.accepts(&value) {
        return Err(PyValueError::new_err(format!(
            "parameter {name:?}: {value:?} is not allowed ({:?})",
            spec.kind
        )));
    }
    Ok(value)
}

/// Convert an optional Python parameter dict against `specs`, validating types,
/// bounds, and presence of all required parameters.
pub fn params_from_py(
    specs: &[ParamSpec],
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(String, Value)>> {
    let mut values = Vec::new();
    if let Some(params) = params {
        values.reserve(params.len());
        for (k, v) in params.iter() {
            let name: String = k.extract()?;
            values.push((name.clone(), value_from_py(specs, &name, &v)?));
        }
    }
    for spec in specs {
        if spec.default.is_none() && !values.iter().any(|(n, _)| n == &spec.name) {
            return Err(PyValueError::new_err(format!(
                "parameter {:?} is required",
                spec.name
            )));
        }
    }
    Ok(values)
}

/// Build a `{name: debug_kind}` dict describing `specs`.
pub fn describe_params(py: Python<'_>, specs: &[ParamSpec]) -> PyResult<Py<PyDict>> {
    let d = PyDict::new(py);
    for p in specs {
        d.set_item(&p.name, format!("{:?}", p.kind))?;
    }
    Ok(d.unbind())
}

/// Export an [`OwnedBatch`] as a Python `dict[str, np.ndarray]` of zero-copy
/// read-only NumPy views backed by [`OwnedArrayView`].
pub fn batch_to_py_dict(py: Python<'_>, batch: OwnedBatch) -> PyResult<Py<PyDict>> {
    let owned = Arc::new(batch);
    let numpy = py.import("numpy")?;
    let dtype_ctor = numpy.getattr("dtype")?;
    let out = PyDict::new(py);
    for (idx, desc) in owned.arrays.iter().enumerate() {
        let dtype = dtype_ctor.call1((desc.dtype.numpy(),))?;
        let shape: Vec<u64> = desc.shape.clone();
        let buf = Bound::new(py, OwnedArrayView::new(Arc::clone(&owned), idx))?;
        let flat = numpy.call_method1("frombuffer", (buf, dtype))?;
        out.set_item(&desc.name, flat.call_method1("reshape", (shape,))?)?;
    }
    Ok(out.unbind())
}

/// Map a [`GetError`] from a pool or [`LocalPool`] into a Python exception.
pub fn get_error_to_py(error: GetError, registration: RegistrationId) -> PyErr {
    match error {
        GetError::UnknownBucket(id) => PyValueError::new_err(format!("unknown registration {id}")),
        GetError::Failed(message) => PyRuntimeError::new_err(format!(
            "producer failed for registration {registration}: {message}"
        )),
        GetError::Closing => PyRuntimeError::new_err("preloader is closed or not started"),
        GetError::Exhausted => PyStopIteration::new_err("preparation plan exhausted"),
        GetError::Cancelled => PyStopIteration::new_err("preparation registration cancelled"),
    }
}

/// Generic GIL-safe PyO3 wrapper around [`LocalPool<L>`].
///
/// Uses interior mutability and releases its internal lock before blocking in
/// `get`, so concurrent `close()` wakes a waiting `get()` without deadlocking
/// or triggering PyO3 borrow conflicts.
#[cfg(target_os = "linux")]
pub struct LocalPoolHandle<L: Loader> {
    pool: Mutex<Option<LocalPool<L>>>,
    workers: usize,
}

#[cfg(target_os = "linux")]
impl<L: Loader> LocalPoolHandle<L> {
    pub fn new(loader: L, roots: Vec<(String, PathBuf)>, workers: usize) -> PyResult<Self> {
        if workers == 0 {
            return Err(PyValueError::new_err("workers must be >= 1"));
        }
        let refs: Vec<(String, &std::path::Path)> = roots
            .iter()
            .map(|(n, p)| (n.clone(), p.as_path()))
            .collect();
        let pool = LocalPool::new(loader, &refs).map_err(PyValueError::new_err)?;
        Ok(Self {
            pool: Mutex::new(Some(pool)),
            workers,
        })
    }

    pub fn params(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let specs = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            };
            pool.params().to_vec()
        };
        describe_params(py, &specs)
    }

    pub fn register(
        &self,
        py: Python<'_>,
        keep_ready: usize,
        params: Option<&Bound<'_, PyDict>>,
        files: Vec<(String, String)>,
        resume: Option<&[u8]>,
        on_request: bool,
    ) -> PyResult<RegistrationId> {
        let resume_owned: Option<Vec<u8>> = resume.map(|b| b.to_vec());
        let specs = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            };
            pool.params().to_vec()
        };
        let values = params_from_py(&specs, params)?;
        py.detach(|| {
            let mut guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_mut() else {
                return Err("pool has been closed".to_owned());
            };
            let file_refs: Vec<(&str, &str)> = files
                .iter()
                .map(|(r, p)| (r.as_str(), p.as_str()))
                .collect();
            pool.register_with(
                keep_ready,
                values,
                &file_refs,
                resume_owned.as_deref(),
                on_request,
            )
        })
        .map_err(PyValueError::new_err)
    }

    pub fn start(&self, py: Python<'_>) -> PyResult<()> {
        let workers = self.workers;
        py.detach(|| {
            let mut guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_mut() else {
                return Err("pool has been closed".to_owned());
            };
            pool.start(workers)
        })
        .map_err(PyRuntimeError::new_err)
    }

    pub fn request(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let specs = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            };
            pool.request_params(registration)
                .ok_or_else(|| PyValueError::new_err(format!("unknown registration {registration}")))?
                .to_vec()
        };
        let values = params_from_py(&specs, params)?;
        py.detach(|| {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err("pool has been closed".to_owned());
            };
            pool.request(registration, values)
        })
        .map_err(PyValueError::new_err)
    }

    pub fn request_params(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
    ) -> PyResult<Py<PyDict>> {
        let specs = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            };
            pool.request_params(registration)
                .ok_or_else(|| PyValueError::new_err(format!("unknown registration {registration}")))?
                .to_vec()
        };
        describe_params(py, &specs)
    }

    pub fn source_metadata(
        &self,
        py: Python<'_>,
        registration: RegistrationId,
    ) -> PyResult<Option<Py<PyBytes>>> {
        let meta = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err("pool has been closed"));
            };
            if !pool.has_registration(registration) {
                return Err(PyValueError::new_err(format!(
                    "unknown registration {registration}"
                )));
            }
            pool.source_metadata(registration).map(|b| b.to_vec())
        };
        Ok(meta.map(|b| PyBytes::new(py, &b).unbind()))
    }

    pub fn get(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<Py<PyDict>> {
        let consumer = {
            let guard = self.pool.lock().unwrap();
            let Some(pool) = guard.as_ref() else {
                return Err(PyRuntimeError::new_err(
                    "preloader is closed or not started",
                ));
            };
            pool.consumer()
                .map_err(|e| get_error_to_py(e, registration))?
        };
        let batch = py
            .detach(|| consumer.get(registration))
            .map_err(|e| get_error_to_py(e, registration))?;
        batch_to_py_dict(py, batch)
    }

    pub fn list(
        &self,
        py: Python<'_>,
        root: &str,
        path: &str,
        offset: u32,
    ) -> PyResult<(Vec<(String, &'static str, u64)>, bool)> {
        let root = root.to_owned();
        let path = path.to_owned();
        let (entries, more) = py
            .detach(|| {
                let guard = self.pool.lock().unwrap();
                let Some(pool) = guard.as_ref() else {
                    return Err("pool has been closed".to_owned());
                };
                pool.list(&root, &path, offset)
            })
            .map_err(PyValueError::new_err)?;
        let out = entries
            .into_iter()
            .map(|e| {
                let kind = match e.kind {
                    EntryKind::File => "file",
                    EntryKind::Dir => "dir",
                    EntryKind::Symlink => "symlink",
                    EntryKind::Other => "other",
                };
                (e.name, kind, e.size)
            })
            .collect();
        Ok((out, more))
    }

    pub fn ready_counts(&self, py: Python<'_>) -> PyResult<Vec<(RegistrationId, usize)>> {
        Ok(py.detach(|| {
            let guard = self.pool.lock().unwrap();
            guard
                .as_ref()
                .map(|p| p.ready_counts())
                .unwrap_or_default()
        }))
    }

    pub fn close(&self, py: Python<'_>) {
        let taken = self.pool.lock().unwrap().take();
        if let Some(mut pool) = taken {
            py.detach(|| pool.close());
        }
    }
}

#[cfg(target_os = "linux")]
impl<L: Loader> Drop for LocalPoolHandle<L> {
    fn drop(&mut self) {
        if let Some(mut pool) = self.pool.get_mut().unwrap().take() {
            let mut slot = Some(&mut pool);
            if Python::try_attach(|py| {
                if let Some(p) = slot.take() {
                    py.detach(|| p.close());
                }
            })
            .is_none()
            {
                if let Some(p) = slot.take() {
                    p.close();
                }
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::bridge::proto::DType;
    use crate::loader::{ArraySpec, BatchMut, InputFile, Item, METADATA, Params, RESUME_STATE, Source};

    struct PyTestLoader;
    struct PyTestSource {
        tag: String,
        blob: Vec<u8>,
        next: u64,
    }
    struct PyTestItem {
        idx: u64,
        note: String,
    }

    impl Loader for PyTestLoader {
        fn params(&self) -> Vec<ParamSpec> {
            vec![
                ParamSpec {
                    name: "tag".into(),
                    kind: ParamKind::Str { max_len: 64 },
                    default: Some(Value::Str("init".into())),
                },
                ParamSpec {
                    name: "blob".into(),
                    kind: ParamKind::Bytes { max_len: 64 },
                    default: Some(Value::Bytes(vec![])),
                },
            ]
        }
        fn files(&self) -> (u16, u16) {
            (0, 0)
        }
        fn open(
            &self,
            params: &Params,
            _files: Vec<InputFile>,
            resume: Option<&[u8]>,
        ) -> Result<Box<dyn Source>, String> {
            let next = match resume {
                None => 0,
                Some(b) => u64::from_le_bytes(b.try_into().map_err(|_| "bad resume")?),
            };
            Ok(Box::new(PyTestSource {
                tag: params.str("tag").to_owned(),
                blob: params.bytes("blob").to_vec(),
                next,
            }))
        }
    }

    impl Source for PyTestSource {
        fn request_params(&self) -> Vec<ParamSpec> {
            vec![ParamSpec {
                name: "note".into(),
                kind: ParamKind::Str { max_len: 32 },
                default: Some(Value::Str("def".into())),
            }]
        }
        fn metadata(&self) -> Option<Vec<u8>> {
            let mut m = self.tag.as_bytes().to_vec();
            m.push(b':');
            m.extend_from_slice(&self.blob);
            Some(m)
        }
        fn max_layout(&self) -> Vec<ArraySpec> {
            vec![
                ArraySpec::new("idx", DType::U64, &[1]),
                ArraySpec::new("bf", DType::BF16, &[2]),
            ]
        }
        fn next(&mut self, req: &Params) -> Result<Box<dyn Item>, String> {
            let idx = self.next;
            self.next += 1;
            Ok(Box::new(PyTestItem {
                idx,
                note: req.str("note").to_owned(),
            }))
        }
        fn state(&self) -> Option<Vec<u8>> {
            Some(self.next.to_le_bytes().to_vec())
        }
        fn max_metadata_len(&self) -> usize {
            64
        }
    }

    impl Item for PyTestItem {
        fn layout(&self) -> Vec<ArraySpec> {
            vec![
                ArraySpec::new("idx", DType::U64, &[1]),
                ArraySpec::new("bf", DType::BF16, &[2]),
            ]
        }
        fn metadata(&self) -> Option<Vec<u8>> {
            Some(format!("idx={};note={}", self.idx, self.note).into_bytes())
        }
        fn fill(self: Box<Self>, batch: &mut BatchMut<'_>) -> Result<(), String> {
            batch.array_mut::<u64>(0).unwrap()[0] = self.idx;
            batch.array_mut::<u16>(1).unwrap().copy_from_slice(&[0x3f80, 0x4000]);
            Ok(())
        }
    }

    #[test]
    fn py_local_handle_exports_zero_copy_numpy_views_and_metadata() {
        Python::initialize();
        Python::attach(|py| {
            let handle = LocalPoolHandle::new(PyTestLoader, vec![], 2).unwrap();
            let params = PyDict::new(py);
            params.set_item("tag", "hello").unwrap();
            params.set_item("blob", PyBytes::new(py, b"\x00\xff")).unwrap();

            let reg = handle
                .register(py, 2, Some(&params), vec![], None, true)
                .unwrap();
            let meta = handle.source_metadata(py, reg).unwrap().unwrap();
            assert_eq!(meta.bind(py).as_bytes(), b"hello:\x00\xff");

            handle.start(py).unwrap();
            let req = PyDict::new(py);
            req.set_item("note", "r0").unwrap();
            handle.request(py, reg, Some(&req)).unwrap();

            let batch = handle.get(py, reg).unwrap();
            let d = batch.bind(py);

            let idx_arr = d.get_item("idx").unwrap().unwrap();
            let idx_val: u64 = idx_arr.get_item(0).unwrap().extract().unwrap();
            assert_eq!(idx_val, 0);
            let writeable: bool = idx_arr
                .getattr("flags")
                .unwrap()
                .getattr("writeable")
                .unwrap()
                .extract()
                .unwrap();
            assert!(!writeable);

            let bf_arr = d.get_item("bf").unwrap().unwrap();
            let bf_vals: Vec<u16> = bf_arr.call_method0("tolist").unwrap().extract().unwrap();
            assert_eq!(bf_vals, vec![0x3f80, 0x4000]);

            let meta_bytes: Vec<u8> = d
                .get_item(METADATA)
                .unwrap()
                .unwrap()
                .call_method0("tobytes")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(meta_bytes, b"idx=0;note=r0");

            let resume_bytes: Vec<u8> = d
                .get_item(RESUME_STATE)
                .unwrap()
                .unwrap()
                .call_method0("tobytes")
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(resume_bytes, 1u64.to_le_bytes());

            // Type validation errors on Str/Bytes params.
            let bad = PyDict::new(py);
            bad.set_item("blob", pyo3::types::PyList::new(py, [1u8, 2u8]).unwrap())
                .unwrap();
            assert!(params_from_py(&PyTestLoader.params(), Some(&bad)).is_err());

            let bad_str = PyDict::new(py);
            bad_str.set_item("tag", PyBytes::new(py, b"bytes")).unwrap();
            assert!(params_from_py(&PyTestLoader.params(), Some(&bad_str)).is_err());

            let bad_bytes = PyDict::new(py);
            bad_bytes.set_item("blob", "not-bytes").unwrap();
            assert!(params_from_py(&PyTestLoader.params(), Some(&bad_bytes)).is_err());

            handle.close(py);
        });
    }
}

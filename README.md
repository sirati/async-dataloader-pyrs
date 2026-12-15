# async-data-loader

Bounded asynchronous preparation pool, Rust data-loader interface, bridge IPC protocol, synchronous native CPU task executor, and PyO3 bindings (`async_ready_pool`).

## Architecture

- `PreloadCore<T>` and `PreloadPool<T, F>` (`src/core.rs`) own bounded per-registration ready buffers, worker scheduling, claim-ticket ordering, on-request grants, finite plan counts (`count`), persistent worker reuse (`cancel`, `rearm_limit`), and failure/close wakeups without Python linkage.
- `cpu` (`src/cpu.rs`, `include/cpu_executor.h`) runs synchronous native CPU task groups over persistent pool workers and exports the `"async_ready_pool.cpu.v1"` PyCapsule via `cpu_executor(workers=8)`.
- `fs` (`src/fs.rs`) opens files and directories beneath configured data roots using Linux `openat2` with `RESOLVE_BENEATH | RESOLVE_NO_MAGICLINKS`.
- `loader` (`src/loader.rs`) defines `Loader`, `Source`, `Item`, `BatchMut`, `OwnedBatch`, `Stream`, and `LocalPool`. Supports typed parameters (`Int`, `Float`, `Bool`, `Choice`, `Ints`, `Str`, `Bytes`), `DType::BF16`, up to 64 arrays per batch, automatic `RESUME_STATE` (`"resume_state"`), registration-level `Source::metadata()`, and per-item `Item::metadata()` carried in the reserved `METADATA` (`"metadata"`) `u8` array.
- `bridge` (`src/bridge/`) implements protocol v3 over `SOCK_SEQPACKET` with `SCM_RIGHTS` sealed read-only `memfd` segments (`proto`, `wire`, `client`, `server`).
- `py_local` (`src/py_local.rs`, behind feature `python`) provides `OwnedArrayView`, `value_from_py`, `params_from_py`, `batch_to_py_dict`, and `LocalPoolHandle<L>` so downstream Rust loader crates can expose an in-process `LocalPool<L>` to Python in ~15 lines of PyO3 glue.
- `python/async_ready_pool/` provides the Python package (`import async_ready_pool`): `AsyncReadyPool`, `PoolConfig`, `RustLoader`, `RustPreloader`, `SessionEnded`, `cpu_executor`, `DEFAULT_SOCKET`, `RESUME_STATE`, and `METADATA`.

## Rust dependency usage

Pure Rust callers (zero Python linkage):

```toml
[dependencies]
async-data-loader = { git = "https://github.com/sirati/async-dataloader-pyrs", default-features = false }
```

To keep the existing `async_ready_pool` crate identifier in Rust code:

```toml
[dependencies]
async-ready-pool = { package = "async-data-loader", git = "https://github.com/sirati/async-dataloader-pyrs", default-features = false }
```

Downstream Rust loader crates exposing a PyO3 module with `py_local`:

```toml
[dependencies]
async-data-loader = { git = "https://github.com/sirati/async-dataloader-pyrs", default-features = false, features = ["python"] }
```

```rust
use std::path::PathBuf;
use async_data_loader::RegistrationId;
use async_data_loader::py_local::LocalPoolHandle;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

#[pyclass]
pub struct MyPool(LocalPoolHandle<MyLoader>);

#[pymethods]
impl MyPool {
    #[new]
    #[pyo3(signature = (roots, workers = 2))]
    fn new(roots: Vec<(String, PathBuf)>, workers: usize) -> PyResult<Self> {
        Ok(Self(LocalPoolHandle::new(MyLoader, roots, workers)?))
    }
    #[pyo3(signature = (keep_ready, params = None, files = vec![], *, resume = None, on_request = false))]
    fn register(&self, py: Python<'_>, keep_ready: usize, params: Option<Bound<'_, PyDict>>, files: Vec<(String, String)>, resume: Option<&Bound<'_, PyBytes>>, on_request: bool) -> PyResult<RegistrationId> {
        self.0.register(py, keep_ready, params.as_ref(), files, resume.map(|b| b.as_bytes()), on_request)
    }
    fn start(&self, py: Python<'_>) -> PyResult<()> { self.0.start(py) }
    #[pyo3(signature = (registration, params = None))]
    fn request(&self, py: Python<'_>, registration: RegistrationId, params: Option<Bound<'_, PyDict>>) -> PyResult<()> {
        self.0.request(py, registration, params.as_ref())
    }
    fn get(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<Py<PyDict>> { self.0.get(py, registration) }
    fn source_metadata(&self, py: Python<'_>, registration: RegistrationId) -> PyResult<Option<Py<PyBytes>>> { self.0.source_metadata(py, registration) }
    fn ready_counts(&self, py: Python<'_>) -> PyResult<Vec<(u64, usize)>> { self.0.ready_counts(py) }
    fn close(&self, py: Python<'_>) { self.0.close(py) }
}
```

## Python usage

```python
from async_ready_pool import AsyncReadyPool, PoolConfig, RustLoader, cpu_executor

# Python callback pool with finite plans and persistent workers
with AsyncReadyPool(
    [PoolConfig("plan", produce_batch, ready_depth=2, count=10)],
    workers=2,
    persistent=True,
) as pool:
    item = pool.get("plan")
    pool.reset(PoolConfig("plan", next_producer, ready_depth=2, count=5))

# Rust loader subprocess (backend="local") or host daemon (backend="bridge")
with AsyncReadyPool(
    [PoolConfig("train", RustLoader("echo", {"n": 8, "tag": "v1"}, ("corpus/hello.txt",)), 2)],
    workers=2,
    backend="local",
    programs={"echo": "/path/to/echo_loader"},
    roots={"corpus": "/path/to/data"},
) as pool:
    meta = pool.metadata("train")
    batch = pool.get("train")  # dict of read-only numpy views, including resume_state & metadata
```

## Testing

```bash
cargo check --no-default-features
cargo test
CUDA_VISIBLE_DEVICES="" pytest python/async_ready_pool/tests/test_pool.py
```

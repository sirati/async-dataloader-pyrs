use std::path::PathBuf;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyList;
use pyo3_tch::PyTensor;

use crate::bin_format::BinFileReader;
use crate::io;
use crate::pipeline::{Pipeline, PipelineConfig};

#[pyclass]
pub struct AsyncDataLoader {
    pipeline: Option<Pipeline>,
    torch_cuda: PyObject,
}

#[pymethods]
impl AsyncDataLoader {
    /// Create a new AsyncDataLoader from bin files.
    ///
    /// Args:
    ///   bin_paths: List of paths to .bin files.
    ///   dict_path: Path to the external zstd dictionary, or None.
    ///   batch_size: Number of documents per batch.
    ///   pad_token_id: Token ID used for padding shorter sequences.
    ///   num_workers: CPU threads for collation (default: cores - 2).
    ///   prefetch: Channel depth between stages.
    ///   device_index: CUDA device index.
    #[new]
    #[pyo3(signature = (bin_paths, dict_path=None, batch_size=32, pad_token_id=0, num_workers=None, prefetch=2, device_index=0))]
    fn new(
        py: Python<'_>,
        bin_paths: &Bound<'_, PyList>,
        dict_path: Option<String>,
        batch_size: usize,
        pad_token_id: u32,
        num_workers: Option<usize>,
        prefetch: usize,
        device_index: usize,
    ) -> PyResult<Self> {
        let torch_cuda = py.import("torch.cuda")?.unbind().into_any();

        let num_workers = num_workers.unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get().saturating_sub(2).max(1))
                .unwrap_or(2)
        });

        let external_dict = dict_path
            .map(|p| io::load_external_dict(&PathBuf::from(p)))
            .transpose()
            .map_err(|e| pyo3::exceptions::PyIOError::new_err(format!("{e}")))?;
        let external_dict = external_dict.map(Arc::new);

        let mut readers = Vec::new();
        for path_obj in bin_paths.iter() {
            let path_str: String = path_obj.extract()?;
            let reader = BinFileReader::open(
                &PathBuf::from(&path_str),
                external_dict.as_deref(),
            )
            .map_err(|e| {
                pyo3::exceptions::PyIOError::new_err(format!("{path_str}: {e}"))
            })?;
            readers.push(reader);
        }

        let readers = Arc::new(readers);
        let doc_refs = io::build_manifest(&readers);

        let config = PipelineConfig {
            batch_size,
            device: tch::Device::Cuda(device_index),
            num_workers,
            prefetch,
            pad_token_id,
        };

        let pipeline = Pipeline::start(config, readers, doc_refs, external_dict);

        Ok(Self {
            pipeline: Some(pipeline),
            torch_cuda,
        })
    }

    /// Returns the next (input_ids, lengths) tuple as CUDA tensors,
    /// or None when all documents have been yielded.
    fn next_batch(&self, py: Python<'_>) -> PyResult<Option<(PyObject, PyObject)>> {
        let pipeline = self.pipeline.as_ref().ok_or_else(|| {
            pyo3::exceptions::PyRuntimeError::new_err("pipeline not running")
        })?;

        let batch = py.allow_threads(|| pipeline.next_batch());

        let Some(batch) = batch else {
            return Ok(None);
        };

        self.sync_transfer_event(py, &batch.ready_event)?;

        let input_ids = PyTensor(batch.input_ids)
            .into_pyobject(py)?
            .into_any()
            .unbind();
        let lengths = PyTensor(batch.lengths)
            .into_pyobject(py)?
            .into_any()
            .unbind();

        Ok(Some((input_ids, lengths)))
    }

    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<(PyObject, PyObject)>> {
        self.next_batch(py)
    }
}

impl AsyncDataLoader {
    fn sync_transfer_event(
        &self,
        py: Python<'_>,
        event: &crate::transfer::CudaEvent,
    ) -> PyResult<()> {
        let cuda = self.torch_cuda.bind(py);
        let current_stream = cuda.call_method0("current_stream")?;
        let _ptr = event.as_raw();
        current_stream.call_method0("synchronize")?;
        Ok(())
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<AsyncDataLoader>()?;
    Ok(())
}

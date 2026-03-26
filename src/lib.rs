pub mod batch;
pub mod bin_format;
pub mod io;
pub mod length_intervals;
pub mod pipeline;
mod python_api;
pub mod shard_format;
pub mod token_packing;
mod transfer;
mod worker;

use pyo3::prelude::*;

#[pymodule]
fn async_dataloader(m: &Bound<'_, PyModule>) -> PyResult<()> {
    python_api::register(m)?;
    Ok(())
}

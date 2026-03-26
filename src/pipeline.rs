use std::sync::Arc;

use crossbeam_channel::{bounded, Receiver};
use tokio::sync::mpsc;

use crate::batch::GpuBatch;
use crate::bin_format::BinFileReader;
use crate::io::{self, DocRef};
use crate::transfer::TransferThread;
use crate::worker;

pub struct PipelineConfig {
    pub batch_size: usize,
    pub device: tch::Device,
    pub num_workers: usize,
    pub prefetch: usize,
    pub pad_token_id: u32,
}

/// A running pipeline. Call next_batch() from the Python thread
/// to receive the next GPU-resident batch.
pub struct Pipeline {
    gpu_rx: Receiver<GpuBatch>,
    _transfer: TransferThread,
    _tokio_handle: std::thread::JoinHandle<()>,
}

impl Pipeline {
    pub fn start(
        config: PipelineConfig,
        readers: Arc<Vec<BinFileReader>>,
        doc_refs: Vec<DocRef>,
        external_dict: Option<Arc<Vec<u8>>>,
    ) -> Self {
        let (cpu_tx, cpu_rx) = bounded(config.prefetch);
        let (gpu_tx, gpu_rx) = bounded(config.prefetch);

        let transfer = TransferThread::spawn(config.device, cpu_rx, gpu_tx);

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(config.num_workers)
            .thread_name(|i| format!("dl-worker-{i}"))
            .build()
            .expect("failed to build rayon pool");

        let batch_size = config.batch_size;
        let pad_token_id = config.pad_token_id;
        let tokio_handle = std::thread::Builder::new()
            .name("dl-tokio".into())
            .spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("failed to build tokio runtime");

                rt.block_on(async {
                    let (decoded_tx, mut decoded_rx) = mpsc::channel(2);
                    tokio::spawn(io::io_stage(
                        readers,
                        doc_refs,
                        external_dict,
                        batch_size,
                        decoded_tx,
                    ));
                    worker::worker_stage(&pool, &mut decoded_rx, &cpu_tx, pad_token_id);
                });
            })
            .expect("failed to spawn tokio thread");

        Self {
            gpu_rx,
            _transfer: transfer,
            _tokio_handle: tokio_handle,
        }
    }

    pub fn next_batch(&self) -> Option<GpuBatch> {
        self.gpu_rx.recv().ok()
    }
}

use crossbeam_channel::Sender;
use tch::{Kind, Tensor};
use tokio::sync::mpsc;

use crate::batch::{CpuBatch, DecodedBatch};

/// Bridges the IO stage (tokio mpsc) to the collation pool (rayon),
/// sending results to the transfer stage (crossbeam).
pub fn worker_stage(
    pool: &rayon::ThreadPool,
    rx: &mut mpsc::Receiver<DecodedBatch>,
    tx: &Sender<CpuBatch>,
    pad_token_id: u32,
) {
    while let Some(decoded_batch) = rx.blocking_recv() {
        let tx = tx.clone();
        pool.spawn(move || match collate(decoded_batch, pad_token_id) {
            Ok(cpu_batch) => {
                let _ = tx.send(cpu_batch);
            }
            Err(e) => {
                eprintln!("collation failed: {e}");
            }
        });
    }
}

/// Pad token ID sequences to equal length and collate into tensors.
fn collate(batch: DecodedBatch, pad_token_id: u32) -> anyhow::Result<CpuBatch> {
    let max_len = batch
        .samples
        .iter()
        .map(|s| s.token_ids.len())
        .max()
        .unwrap_or(0);

    let batch_size = batch.samples.len();
    let mut flat = vec![pad_token_id as i64; batch_size * max_len];
    let mut lengths = Vec::with_capacity(batch_size);

    for (i, sample) in batch.samples.iter().enumerate() {
        let len = sample.token_ids.len();
        lengths.push(len as i64);
        for (j, &tok) in sample.token_ids.iter().enumerate() {
            flat[i * max_len + j] = tok as i64;
        }
    }

    let input_ids = Tensor::from_slice(&flat)
        .reshape([batch_size as i64, max_len as i64])
        .pin_memory();

    let lengths = Tensor::from_slice(&lengths)
        .to_kind(Kind::Int64)
        .pin_memory();

    Ok(CpuBatch { input_ids, lengths })
}

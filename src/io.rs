use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use tokio::sync::mpsc;

use crate::batch::{DecodedBatch, DecodedSample};
use crate::bin_format::BinFileReader;

/// A document reference within a bin file: file index + document index.
#[derive(Clone)]
pub struct DocRef {
    pub file_idx: usize,
    pub doc_idx: usize,
}

/// Async IO stage: reads documents from bin files, decompresses them,
/// batches the token IDs, and sends DecodedBatches downstream.
///
/// Runs on a single-threaded tokio runtime. Decompression is done in
/// spawn_blocking to avoid stalling the executor.
pub async fn io_stage(
    readers: Arc<Vec<BinFileReader>>,
    doc_refs: Vec<DocRef>,
    external_dict: Option<Arc<Vec<u8>>>,
    batch_size: usize,
    tx: mpsc::Sender<DecodedBatch>,
) {
    let mut batch_buf: Vec<DecodedSample> = Vec::with_capacity(batch_size);

    for doc_ref in doc_refs {
        let readers = Arc::clone(&readers);
        let dict = external_dict.clone();

        let sample = tokio::task::spawn_blocking(move || -> Result<DecodedSample> {
            let reader = &readers[doc_ref.file_idx];
            let token_ids = reader.read_document(
                doc_ref.doc_idx,
                dict.as_deref(),
            )?;
            Ok(DecodedSample { token_ids })
        });

        match sample.await {
            Ok(Ok(s)) => batch_buf.push(s),
            Ok(Err(e)) => eprintln!("skipping document: {e}"),
            Err(e) => eprintln!("task failed: {e}"),
        }

        if batch_buf.len() == batch_size {
            let batch = DecodedBatch {
                samples: std::mem::replace(
                    &mut batch_buf,
                    Vec::with_capacity(batch_size),
                ),
            };
            if tx.send(batch).await.is_err() {
                return;
            }
        }
    }

    if !batch_buf.is_empty() {
        let _ = tx
            .send(DecodedBatch {
                samples: batch_buf,
            })
            .await;
    }
}

/// Build a manifest of all documents across multiple bin files.
pub fn build_manifest(readers: &[BinFileReader]) -> Vec<DocRef> {
    let mut refs = Vec::new();
    for (file_idx, reader) in readers.iter().enumerate() {
        for doc_idx in 0..reader.num_documents() {
            refs.push(DocRef { file_idx, doc_idx });
        }
    }
    refs
}

/// Load the external zstd dictionary from disk.
pub fn load_external_dict(path: &Path) -> Result<Vec<u8>> {
    Ok(std::fs::read(path)?)
}

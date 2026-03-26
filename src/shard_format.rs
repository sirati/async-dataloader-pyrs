use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use anyhow::{Context, Result};

/// Reader for Format B shard files (`.data` + `.index` + `.llama3len`).
///
/// Documents are zstd-compressed UTF-8 text. Requires a tokenizer at
/// read time to produce token IDs.
pub struct ShardReader {
    data_path: std::path::PathBuf,
    offsets: Vec<u64>,
    token_lengths: Vec<u16>,
}

impl ShardReader {
    /// Open a shard from its `.data` file path. The `.index` and
    /// `.llama3len` files must exist alongside it with the same stem.
    pub fn open(data_path: &Path, external_dict: Option<&[u8]>) -> Result<Self> {
        let stem = data_path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_suffix(".data"))
            .context("expected .data file")?;
        let dir = data_path.parent().unwrap_or(Path::new("."));
        let index_path = dir.join(format!("{stem}.index"));
        let len_path = dir.join(format!("{stem}.llama3len"));

        let index_bytes = std::fs::read(&index_path)
            .with_context(|| format!("read {}", index_path.display()))?;
        let num_offsets = index_bytes.len() / 8;
        let mut offsets = Vec::with_capacity(num_offsets);
        for i in 0..num_offsets {
            let start = i * 8;
            offsets.push(u64::from_le_bytes(
                index_bytes[start..start + 8].try_into().unwrap(),
            ));
        }

        let len_bytes = std::fs::read(&len_path)
            .with_context(|| format!("read {}", len_path.display()))?;
        let num_docs = len_bytes.len() / 2;
        let mut token_lengths = Vec::with_capacity(num_docs);
        for i in 0..num_docs {
            let start = i * 2;
            token_lengths.push(u16::from_le_bytes(
                len_bytes[start..start + 2].try_into().unwrap(),
            ));
        }

        Ok(Self {
            data_path: data_path.to_path_buf(),
            offsets,
            token_lengths,
        })
    }

    pub fn num_documents(&self) -> usize {
        self.token_lengths.len()
    }

    pub fn token_length(&self, index: usize) -> u16 {
        self.token_lengths[index]
    }

    /// Read and decompress a single document, returning UTF-8 text.
    pub fn read_text(
        &self,
        index: usize,
        external_dict: Option<&[u8]>,
    ) -> Result<String> {
        let start = self.offsets[index];
        let end = self.offsets[index + 1];
        let clen = (end - start) as usize;

        let mut f = File::open(&self.data_path)?;
        f.seek(SeekFrom::Start(start))?;
        let mut compressed = vec![0u8; clen];
        f.read_exact(&mut compressed)?;

        let decompressed = if let Some(dict_bytes) = external_dict {
            let dict = zstd::dict::DecoderDictionary::new(dict_bytes);
            let mut decoder = zstd::stream::Decoder::with_prepared_dictionary(
                std::io::Cursor::new(&compressed),
                &dict,
            )?;
            let mut buf = Vec::new();
            decoder.read_to_end(&mut buf)?;
            buf
        } else {
            zstd::stream::decode_all(std::io::Cursor::new(&compressed))?
        };

        Ok(String::from_utf8(decompressed)?)
    }
}

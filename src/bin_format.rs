use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use anyhow::{Context, Result};

use crate::token_packing;

const HEADER_SIZE: usize = 12;
const RLE_ENTRY_SIZE: usize = 8;
const OFFSET_ENTRY_SIZE: usize = 16;

#[derive(Debug, Clone)]
pub struct RleEntry {
    pub tokens_len: u32,
    pub count: u32,
}

#[derive(Debug, Clone)]
struct OffsetEntry {
    start: u64,
    clen: u64,
}

/// Reader for the `.bin` format (Format A).
///
/// Reads the header and metadata on construction. Documents are read
/// on demand via random access. Decompression uses an external zstd
/// dictionary (or a legacy embedded one if present).
pub struct BinFileReader {
    path: std::path::PathBuf,
    pub rle: Vec<RleEntry>,
    offsets: Vec<OffsetEntry>,
    data_offset: u64,
    embedded_dict: Option<Vec<u8>>,
    index_to_len: Vec<u32>,
}

impl BinFileReader {
    pub fn open(path: &Path, external_dict: Option<&[u8]>) -> Result<Self> {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;

        let mut hdr = [0u8; HEADER_SIZE];
        f.read_exact(&mut hdr)?;
        let num_runs = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let num_entries = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let dict_len = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;

        let mut rle = Vec::with_capacity(num_runs);
        for _ in 0..num_runs {
            let mut buf = [0u8; RLE_ENTRY_SIZE];
            f.read_exact(&mut buf)?;
            rle.push(RleEntry {
                tokens_len: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
                count: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            });
        }

        let mut offsets = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            let mut buf = [0u8; OFFSET_ENTRY_SIZE];
            f.read_exact(&mut buf)?;
            offsets.push(OffsetEntry {
                start: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
                clen: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            });
        }

        let embedded_dict = if dict_len > 0 && external_dict.is_none() {
            let mut dict_bytes = vec![0u8; dict_len];
            f.read_exact(&mut dict_bytes)?;
            Some(dict_bytes)
        } else if dict_len > 0 {
            // Skip over the embedded dict when we have an external one.
            f.seek(SeekFrom::Current(dict_len as i64))?;
            None
        } else {
            None
        };

        let data_offset = f.stream_position()?;

        // Expand RLE to get per-document token lengths.
        let mut index_to_len = Vec::with_capacity(num_entries);
        for entry in &rle {
            for _ in 0..entry.count {
                index_to_len.push(entry.tokens_len);
            }
        }

        Ok(Self {
            path: path.to_path_buf(),
            rle,
            offsets,
            data_offset,
            embedded_dict,
            index_to_len,
        })
    }

    pub fn num_documents(&self) -> usize {
        self.offsets.len()
    }

    pub fn token_length(&self, index: usize) -> u32 {
        self.index_to_len[index]
    }

    /// Read and decompress a single document, returning token IDs.
    pub fn read_document(
        &self,
        index: usize,
        external_dict: Option<&[u8]>,
    ) -> Result<Vec<u32>> {
        let entry = &self.offsets[index];
        let num_tokens = self.index_to_len[index] as usize;

        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_offset + entry.start))?;
        let mut compressed = vec![0u8; entry.clen as usize];
        f.read_exact(&mut compressed)?;

        let raw = decompress(
            &compressed,
            external_dict,
            self.embedded_dict.as_deref(),
        )?;

        Ok(token_packing::decode_tokens(&raw, num_tokens))
    }

    /// Read the raw compressed bytes for a document (no decompression).
    pub fn read_compressed(&self, index: usize) -> Result<Vec<u8>> {
        let entry = &self.offsets[index];
        let mut f = File::open(&self.path)?;
        f.seek(SeekFrom::Start(self.data_offset + entry.start))?;
        let mut buf = vec![0u8; entry.clen as usize];
        f.read_exact(&mut buf)?;
        Ok(buf)
    }
}

/// Writer for `.bin` files. Always writes `dict_len = 0` (external dict).
pub struct BinFileWriter {
    writer: BufWriter<File>,
    rle: Vec<RleEntry>,
    offsets: Vec<OffsetEntry>,
    data_offset: u64,
    current_data_pos: u64,
}

impl BinFileWriter {
    /// Create a new bin file. Documents must be added in token-length order.
    pub fn create(path: &Path) -> Result<Self> {
        let f = File::create(path)?;
        let writer = BufWriter::new(f);
        Ok(Self {
            writer,
            rle: Vec::new(),
            offsets: Vec::new(),
            data_offset: 0,
            current_data_pos: 0,
        })
    }

    /// Finalize: writes header, tables, then data. Call after all documents
    /// have been added.
    pub fn finish(
        mut self,
        documents: &[(u32, Vec<u8>)], // (tokens_len, compressed_bytes)
    ) -> Result<()> {
        // Build RLE from sorted documents.
        let mut rle: Vec<RleEntry> = Vec::new();
        for &(tokens_len, _) in documents {
            match rle.last_mut() {
                Some(last) if last.tokens_len == tokens_len => last.count += 1,
                _ => rle.push(RleEntry {
                    tokens_len,
                    count: 1,
                }),
            }
        }

        // Build offsets.
        let mut offset = 0u64;
        let mut offsets = Vec::with_capacity(documents.len());
        for (_, compressed) in documents {
            let clen = compressed.len() as u64;
            offsets.push(OffsetEntry { start: offset, clen });
            offset += clen;
        }

        // Header: dict_len = 0 (always external).
        let num_runs = rle.len() as u32;
        let num_entries = documents.len() as u32;
        self.writer.write_all(&num_runs.to_le_bytes())?;
        self.writer.write_all(&num_entries.to_le_bytes())?;
        self.writer.write_all(&0u32.to_le_bytes())?; // dict_len = 0

        for entry in &rle {
            self.writer.write_all(&entry.tokens_len.to_le_bytes())?;
            self.writer.write_all(&entry.count.to_le_bytes())?;
        }

        for entry in &offsets {
            self.writer.write_all(&entry.start.to_le_bytes())?;
            self.writer.write_all(&entry.clen.to_le_bytes())?;
        }

        for (_, compressed) in documents {
            self.writer.write_all(compressed)?;
        }

        self.writer.flush()?;
        Ok(())
    }
}

fn decompress(
    compressed: &[u8],
    external_dict: Option<&[u8]>,
    embedded_dict: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let dict_bytes = external_dict.or(embedded_dict);
    let decompressed = if let Some(dict) = dict_bytes {
        let dict = zstd::dict::DecoderDictionary::new(dict);
        let mut decoder = zstd::stream::Decoder::with_prepared_dictionary(
            io::Cursor::new(compressed),
            &dict,
        )?;
        let mut buf = Vec::new();
        decoder.read_to_end(&mut buf)?;
        buf
    } else {
        zstd::stream::decode_all(io::Cursor::new(compressed))?
    };
    Ok(decompressed)
}

pub fn compress(data: &[u8], dict: Option<&[u8]>, level: i32) -> Result<Vec<u8>> {
    if let Some(dict_bytes) = dict {
        let dict = zstd::dict::EncoderDictionary::new(dict_bytes, level);
        let mut encoder = zstd::stream::Encoder::with_prepared_dictionary(
            Vec::new(),
            &dict,
        )?;
        encoder.write_all(data)?;
        Ok(encoder.finish()?)
    } else {
        let compressed = zstd::stream::encode_all(io::Cursor::new(data), level)?;
        Ok(compressed)
    }
}

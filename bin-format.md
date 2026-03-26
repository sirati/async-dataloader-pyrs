# Binary Format Specification

Two on-disk formats for storing tokenized documents with random access.
Both use an external zstd dictionary (`token_dict.zstd-dict`).

## Format A: Bin File (`.bin`)

Single self-contained file with header, metadata tables, and compressed
token-packed documents.

### Layout

```
┌─────────────────────────────────────────┐
│ Header              (12 bytes)          │
├─────────────────────────────────────────┤
│ RLE Table           (8 × num_runs)      │
├─────────────────────────────────────────┤
│ Offset Table        (16 × num_entries)  │
├─────────────────────────────────────────┤
│ Data Section        (compressed docs)   │
└─────────────────────────────────────────┘
```

### Header

12 bytes, little-endian:

| Field        | Type | Description                                        |
|--------------|------|----------------------------------------------------|
| num_runs     | u32  | Number of entries in the RLE table                 |
| num_entries  | u32  | Total number of documents                          |
| dict_len     | u32  | Legacy embedded dict size (0 = use external dict)  |

Legacy files may have `dict_len > 0` with an embedded dictionary
between the offset table and data section. New files always set
`dict_len = 0` and use the external dictionary.

### RLE Table

`num_runs` entries, each 8 bytes, little-endian:

| Field      | Type | Description                          |
|------------|------|--------------------------------------|
| tokens_len | u32  | Token count for this run             |
| count      | u32  | Number of documents with this length |

Documents are sorted by token length. The RLE table is sorted ascending
by `tokens_len`. Expanding the RLE gives the token length for each
document index: document 0 has the length from the first run, etc.

### Offset Table

`num_entries` entries, each 16 bytes, little-endian:

| Field | Type | Description                        |
|-------|------|------------------------------------|
| start | u64  | Byte offset into the data section  |
| clen  | u64  | Compressed size in bytes           |

### Data Section

Concatenated zstd-compressed blobs. Each document is independently
compressed. The raw (decompressed) content is 17-bit packed token IDs.

## Format B: Shard Files (`.data` + `.index` + `.llama3len`)

Three separate files per (shard, interval) pair. Stores zstd-compressed
UTF-8 text (not token-packed data). Requires a tokenizer at read time.

### `.data` file

Concatenated zstd-compressed UTF-8 text blobs. Each document is
independently compressed using the external dictionary.

### `.index` file

Array of little-endian u64 byte offsets into the `.data` file.
Contains `n + 1` entries for `n` documents. The last entry is
the total data size (sentinel). Document `i` spans bytes
`[offset[i], offset[i+1])`.

### `.llama3len` file

Array of little-endian u16 token lengths, one per document.
Capped at 65535.

## External Zstd Dictionary

Path: `<out_dir>/token_dict.zstd-dict`

A pre-trained zstd compression dictionary shared across all files in
the dataset. 64 KB. Trained on 17-bit packed single-token sequences
and sample documents.

## Token Packing (17-bit)

Token IDs (vocab up to 2^17 = 131072) are packed as 17-bit unsigned
integers using MSB-first bit packing:

1. Each token ID is expanded to 17 individual bits (MSB first).
2. All bits are concatenated into a flat bit stream.
3. The bit stream is packed into bytes (MSB of the first byte is
   the first bit, matching numpy.packbits semantics).

Byte size for `n` tokens: `ceil(n * 17 / 8)`.

## Length Intervals

Documents are grouped into bins by token length. The interval scheme
is used for file naming (not stored in the bin format):

- `(0, 96]` — short documents
- `(97, 128]`
- 128-wide bins: `(129, 256]`, `(257, 384]`, ... up to `max_seq_len`
- `(max_seq_len, 99999]` — overflow catch-all

Directory names: `0000-0096`, `0097-0128`, `0129-0256`, etc.

## Disk Layout

```
out_dir/
  token_dict.zstd-dict           # external zstd dictionary
  dataset-name/
    train/sub/00/                 # one shard directory
      bin0000-0096.data           # format B files
      bin0000-0096.index
      bin0000-0096.llama3len
      ...
      .done                       # shard completion marker
```

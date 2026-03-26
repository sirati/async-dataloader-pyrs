# async-dataloader

A Rust-powered PyTorch dataloader that performs async IO, CPU preprocessing,
and GPU transfer on background threads — delivering ready-to-train CUDA
tensors to the Python training loop with zero-copy handoff via DLPack.

## Problem

Python's GIL makes it impossible to truly parallelize data loading.
PyTorch's built-in `DataLoader` uses multiprocessing, which incurs IPC
serialization overhead, duplicated memory, and complex lifecycle management.
We want:

- Async disk IO (memmap) that doesn't block preprocessing
- Parallel CPU-bound decode/decompress/transform (controlled thread count)
- Overlapped H2D transfer on a dedicated CUDA stream (runs during compute)
- Zero-copy handoff of GPU tensors to Python via DLPack
- Compile-time guarantee that Python/GIL code only runs on the main thread

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  Rust                                                            │
│                                                                  │
│  ┌──────────────┐   tokio    ┌────────────────┐   crossbeam     │
│  │  IO stage    │   mpsc     │  Rayon pool     │   channel       │
│  │              │ ─────────▶ │  (cores − 2)    │ ──────────────▶ │
│  │  single-     │  RawBatch  │                 │   CpuBatch      │
│  │  threaded    │            │  decode /       │   (pinned)      │
│  │  tokio rt    │            │  decompress /   │                 │
│  │              │            │  transform      │                 │
│  │  memmap via  │            └────────────────┘                  │
│  │  spawn_      │                                                │
│  │  blocking    │            ┌────────────────┐   crossbeam     │
│  └──────────────┘            │  Transfer      │   channel       │
│                              │  thread        │ ──────────────▶ │
│                              │                │   GpuBatch       │
│                              │  owns a        │   (CUDA tensor   │
│                              │  cudaStream_t  │    + CudaEvent)  │
│                              │                │                  │
│                              │  .to_device()  │                  │
│                              │  + event rec.  │                  │
│                              └────────────────┘                  │
│                                                                  │
└──────────────────────────────────┬───────────────────────────────┘
                                   │ crossbeam recv (GIL released)
                                   ▼
┌──────────────────────────────────────────────────────────────────┐
│  Python main thread (GIL held)                                   │
│                                                                  │
│  1. Receive GpuBatch                                             │
│  2. stream.wait_event(transfer_event)                            │
│  3. tch::Tensor → DLPack PyCapsule → torch.from_dlpack()        │
│  4. Yield (inputs, labels) to training loop                      │
│                                                                  │
└──────────────────────────────────────────────────────────────────┘
```

## Threading model

| Thread(s)              | Runtime           | Purpose                          | Blocking OK? |
|------------------------|-------------------|----------------------------------|--------------|
| `dl-tokio`             | tokio (1 thread)  | Async IO coordination, memmap    | No — use `spawn_blocking` |
| `dl-worker-0..N`       | rayon (cores − 2) | Decode, decompress, transform    | Yes          |
| `transfer`             | bare OS thread    | H2D copy on dedicated CUDA stream| Yes (GPU)    |
| Python main            | —                 | GIL, DLPack bridge, training     | Yes          |

### Why single-threaded tokio?

We only need one executor thread to drive memmap IO. Memmap itself is a
syscall (page fault on read), so we call it inside `spawn_blocking` to
avoid stalling the executor. A multi-threaded tokio runtime would be
wasted here and would complicate reasoning about thread identity.

### Why rayon and not tokio workers?

Decode/decompress (image decoding, decompression, tokenization) is
CPU-bound and may not yield for milliseconds. Putting this on tokio
workers would starve the IO stage. Rayon gives us:

- A fixed thread pool sized to `cores − 2` (leaving headroom for the
  tokio thread and the transfer thread)
- Work-stealing for uneven sample decode times
- No risk of blocking the async executor

### Why a dedicated transfer thread?

The H2D transfer must happen on a specific CUDA stream that we own.
By giving it a dedicated OS thread, that thread's "current stream"
is always our transfer stream. No stream-switching, no risk of
accidentally using the default stream.

## Python thread safety — the ZST pattern

PyO3's `Python<'py>` token already serves as a zero-sized proof that
we hold the GIL. Every method in `python_api.rs` takes `Python<'py>`,
so the compiler enforces that:

- DLPack capsule construction only happens on the Python thread
- `torch.from_dlpack()` only happens on the Python thread
- CUDA event synchronization (calling into PyTorch) only happens there

No Rust worker thread can accidentally call Python — they never have
a `Python<'py>` token.

## CUDA stream synchronization

```
Transfer thread                    Python main thread
───────────────                    ──────────────────
tensor.to_device(Cuda(0))
  ↓ (on transfer_stream)
cudaEventRecord(event,
                transfer_stream)
  ↓
  ── channel ──▶                   current_stream.wait_event(event)
                                     ↓
                                   Training ops enqueue on
                                   default stream, which now
                                   waits for the event to fire.
```

`wait_event` does NOT block the CPU. It inserts a GPU-side dependency
so the compute stream won't start reading the tensor until the transfer
stream's copy is done. This gives us full overlap: the transfer stream
can start the *next* batch's H2D while the compute stream trains on
the current batch.

## DLPack bridge

DLPack is the standard zero-copy tensor exchange protocol. We construct
a `DLManagedTensor` struct in Rust describing the tensor's memory
(pointer, shape, strides, dtype, device) and wrap it in a Python
`PyCapsule`. PyTorch's `torch.from_dlpack()` reads the capsule and
wraps it as a `torch.Tensor` without copying.

This works for CUDA tensors — the `DLDevice` field is set to
`kDLCUDA` with the correct device id. The data pointer is a CUDA
device pointer. PyTorch handles stream ordering on the consuming side.

### Why DLPack instead of raw pointer sharing?

- Stable public API — won't break across PyTorch versions
- Framework-agnostic — works with JAX, CuPy, etc. if ever needed
- The overhead is negligible: populating a small struct + one PyCapsule

## Libtorch linkage

Both `tch-rs` and PyTorch must link the **same** `libtorch`. Otherwise
we'd have two CUDA contexts, two allocators, and DLPack would silently
produce garbage or segfault.

Set `LIBTORCH_USE_PYTORCH=1` so `tch-rs` discovers libtorch from the
Python PyTorch installation. The `flake.nix` sets this automatically.

## File structure

```
src/
  lib.rs           Module entry point, wiring only
  batch.rs         Type definitions for data flowing through the pipeline
  io.rs            Async memmap IO stage (tokio)
  worker.rs        CPU-bound decode/preprocess (rayon, cores − 2)
  transfer.rs      H2D transfer thread, CUDA stream/event FFI
  dlpack.rs        DLPack capsule construction from tch::Tensor
  pipeline.rs      Orchestrator: starts all stages, connects channels
  python_api.rs    PyO3-exposed classes (requires Python<'py>)
```

All files are single-concern and under 300 lines.

## Status / TODOs

- [x] Project scaffold and module structure
- [x] Pipeline orchestration with channel-connected stages
- [x] DLPack capsule construction (CPU + CUDA)
- [x] CUDA stream/event FFI wrappers
- [x] Rayon pool for CPU workers (cores − 2)
- [x] Single-threaded tokio for async IO
- [x] Flake.nix dev shell with LIBTORCH_USE_PYTORCH
- [ ] Proper CUDA event → PyTorch stream sync (current impl is a hack)
- [ ] `tch-rs` stream guard for the transfer thread (set current stream)
- [ ] Real decode/transform logic in `worker.rs`
- [ ] Epoch shuffling / restarting
- [ ] Graceful shutdown (drop-based cleanup)
- [ ] Error propagation from worker threads to Python
- [ ] Benchmarks vs PyTorch DataLoader
- [ ] Multi-GPU support (device selection per batch)
- [ ] Variable-length sequences / padding / collation

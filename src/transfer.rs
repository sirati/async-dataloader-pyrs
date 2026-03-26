use crossbeam_channel::{Receiver, Sender};
use std::ffi::c_void;

use crate::batch::{CpuBatch, GpuBatch};

#[allow(non_camel_case_types)]
type cudaStream_t = *mut c_void;
#[allow(non_camel_case_types)]
type cudaEvent_t = *mut c_void;

extern "C" {
    fn cudaStreamCreate(stream: *mut cudaStream_t) -> i32;
    fn cudaStreamDestroy(stream: cudaStream_t) -> i32;
    fn cudaEventCreateWithFlags(event: *mut cudaEvent_t, flags: u32) -> i32;
    fn cudaEventRecord(event: cudaEvent_t, stream: cudaStream_t) -> i32;
    fn cudaEventDestroy(event: cudaEvent_t) -> i32;
}

const CUDA_EVENT_DISABLE_TIMING: u32 = 0x02;

pub struct CudaEvent {
    raw: cudaEvent_t,
}

impl CudaEvent {
    fn new() -> Self {
        let mut raw: cudaEvent_t = std::ptr::null_mut();
        let err = unsafe { cudaEventCreateWithFlags(&mut raw, CUDA_EVENT_DISABLE_TIMING) };
        assert_eq!(err, 0, "cudaEventCreateWithFlags failed: {err}");
        Self { raw }
    }

    fn record(&self, stream: cudaStream_t) {
        let err = unsafe { cudaEventRecord(self.raw, stream) };
        assert_eq!(err, 0, "cudaEventRecord failed: {err}");
    }

    pub fn as_raw(&self) -> cudaEvent_t {
        self.raw
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        unsafe {
            cudaEventDestroy(self.raw);
        }
    }
}

unsafe impl Send for CudaEvent {}
unsafe impl Sync for CudaEvent {}

pub struct TransferThread {
    handle: Option<std::thread::JoinHandle<()>>,
}

impl TransferThread {
    pub fn spawn(device: tch::Device, rx: Receiver<CpuBatch>, tx: Sender<GpuBatch>) -> Self {
        let handle = std::thread::Builder::new()
            .name("transfer".into())
            .spawn(move || run_transfer_loop(device, rx, tx))
            .expect("failed to spawn transfer thread");

        Self {
            handle: Some(handle),
        }
    }

    pub fn join(mut self) {
        if let Some(h) = self.handle.take() {
            h.join().expect("transfer thread panicked");
        }
    }
}

fn run_transfer_loop(device: tch::Device, rx: Receiver<CpuBatch>, tx: Sender<GpuBatch>) {
    let mut stream: cudaStream_t = std::ptr::null_mut();
    let err = unsafe { cudaStreamCreate(&mut stream) };
    assert_eq!(err, 0, "cudaStreamCreate failed: {err}");

    for cpu_batch in rx {
        let input_ids = cpu_batch.input_ids.to_device(device);
        let lengths = cpu_batch.lengths.to_device(device);

        let event = CudaEvent::new();
        event.record(stream);

        let gpu_batch = GpuBatch {
            input_ids,
            lengths,
            ready_event: event,
        };

        if tx.send(gpu_batch).is_err() {
            break;
        }
    }

    unsafe {
        cudaStreamDestroy(stream);
    }
}

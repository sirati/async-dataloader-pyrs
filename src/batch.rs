use tch::Tensor;

use crate::transfer::CudaEvent;

/// A single decoded document: token IDs ready for collation.
pub struct DecodedSample {
    pub token_ids: Vec<u32>,
}

/// A batch of decoded samples awaiting collation into tensors.
pub struct DecodedBatch {
    pub samples: Vec<DecodedSample>,
}

/// Collated batch on pinned CPU memory, ready for H2D transfer.
pub struct CpuBatch {
    pub input_ids: Tensor,
    pub lengths: Tensor,
}

/// Batch on GPU with a CUDA event marking transfer completion.
pub struct GpuBatch {
    pub input_ids: Tensor,
    pub lengths: Tensor,
    pub ready_event: CudaEvent,
}

// Safety: tch::Tensor is backed by a refcounted at::Tensor and CudaEvent
// is a refcounted CUDA object. Both are safe to send across threads.
unsafe impl Send for GpuBatch {}

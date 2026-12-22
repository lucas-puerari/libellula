//! CPU execution over sequential little-endian weight streams.

mod fused;
mod kernel;
mod matvec;
mod pool;
mod q8;
mod quant;
mod scheduler;
mod stream;

pub use fused::{add_scaled, dot, weighted_sum};
pub use kernel::{Kernel, decode_row, f16_to_f32};
pub use matvec::{
    matvec, matvec_affine4, matvec_affine4_with_kernel, matvec_profiled, matvec_with_kernel,
};
pub use pool::{CpuPool, MAX_BATCH, WeightSource};
pub use scheduler::{IoPolicy, IoScheduler};
pub use stream::Timings;

use libellula_core::WeightFormat;

#[derive(Debug, thiserror::Error)]
pub enum ComputeError {
    #[error("expected 1 to 64 compute threads, got {0}")]
    ThreadCount(usize),
    #[error("invalid projection batch size")]
    BatchSize,
    #[error("expected finite activations for Q8_K encoding")]
    NonFinite,
    #[error("weight streams do not match {0:?} layout")]
    Layout(WeightFormat),
    #[error("expected an input vector of length {expected}, got {actual}")]
    InputLength { expected: usize, actual: usize },
    #[error("could not read matrix weights: {0}")]
    Read(#[from] std::io::Error),
    #[error("could not start compute worker: {0}")]
    Worker(std::io::Error),
    #[error("could not reserve matrix workspace: {0}")]
    Allocation(#[from] std::collections::TryReserveError),
}

fn zeros<T: Default + Clone>(len: usize) -> Result<Vec<T>, ComputeError> {
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(len)?;
    buffer.resize(len, T::default());
    Ok(buffer)
}

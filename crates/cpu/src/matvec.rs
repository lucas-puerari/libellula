//! Matrix-vector products over a weight stream: validation, row blocks and
//! their split across threads.

use super::kernel::{Kernel, RowKernel, row_kernel};
use super::stream::{self, Timings};
use super::{ComputeError, quant};
use libellula_core::{MatVecPlan, WeightFormat};
use std::io::Read;

/// Read one F32, GGML Q4_0, Q5_0, Q8_0, Q4_K, Q5_K or Q6_K matrix at the
/// current stream position.
pub fn matvec(
    plan: MatVecPlan,
    weights: impl Read,
    input: &[f32],
) -> Result<Vec<f32>, ComputeError> {
    matvec_with_kernel(plan, weights, input, Kernel::Auto)
}

/// Run the same streaming plan with an explicit accumulation policy.
/// Different reduction orders can change the last bits of an F32 result.
pub fn matvec_with_kernel(
    plan: MatVecPlan,
    mut weights: impl Read,
    input: &[f32],
    kernel: Kernel,
) -> Result<Vec<f32>, ComputeError> {
    let mut streams: [&mut dyn Read; 1] = [&mut weights];
    Ok(run(plan, &mut streams, input, kernel, false, 1)?.0)
}

/// Read MLX-style packed weights, BF16 scales and BF16 biases in lockstep.
/// All three streams start at the first row and share the storage of each block.
pub fn matvec_affine4(
    plan: MatVecPlan,
    weights: &mut dyn Read,
    scales: &mut dyn Read,
    biases: &mut dyn Read,
    input: &[f32],
) -> Result<Vec<f32>, ComputeError> {
    matvec_affine4_with_kernel(plan, weights, scales, biases, input, Kernel::Auto)
}

/// Read all three affine streams using the selected accumulation order.
pub fn matvec_affine4_with_kernel(
    plan: MatVecPlan,
    weights: &mut dyn Read,
    scales: &mut dyn Read,
    biases: &mut dyn Read,
    input: &[f32],
    kernel: Kernel,
) -> Result<Vec<f32>, ComputeError> {
    let mut streams: [&mut dyn Read; 3] = [&mut *weights, &mut *scales, &mut *biases];
    Ok(run(plan, &mut streams, input, kernel, false, 1)?.0)
}

/// Time block reads and computation independently. Supply one packed stream
/// or three affine streams (codes, scales, biases), at their tensor offsets.
pub fn matvec_profiled(
    plan: MatVecPlan,
    streams: &mut [&mut dyn Read],
    input: &[f32],
    kernel: Kernel,
) -> Result<(Vec<f32>, Timings), ComputeError> {
    run(plan, streams, input, kernel, true, 1)
}

pub(crate) fn validate(
    plan: MatVecPlan,
    input: &[f32],
    threads: usize,
) -> Result<(), ComputeError> {
    if !(1..=64).contains(&threads) {
        return Err(ComputeError::ThreadCount(threads));
    }
    let expected = plan.matrix().cols();
    if input.len() != expected {
        return Err(ComputeError::InputLength {
            expected,
            actual: input.len(),
        });
    }
    Ok(())
}

// Parallelize only whole rows to preserve each kernel's reduction order.
// Below this amount of work per worker, scoped startup dominates small blocks.
fn parallel_rows(
    output: &mut [f32],
    cols: usize,
    threads: usize,
    compute: &(dyn Fn(usize, &mut [f32]) + Sync),
) -> std::io::Result<()> {
    const MIN_WEIGHTS_PER_WORKER: usize = 256 * 1024;
    let workers = threads
        .min(output.len())
        .min(output.len() * cols / MIN_WEIGHTS_PER_WORKER);
    if workers < 2 {
        compute(0, output);
        return Ok(());
    }
    std::thread::scope(|scope| {
        let chunk = output.len().div_ceil(workers);
        let (local, rest) = output.split_at_mut(chunk);
        for (i, rows) in rest.chunks_mut(chunk).enumerate() {
            let first = (i + 1) * chunk;
            std::thread::Builder::new().spawn_scoped(scope, move || compute(first, rows))?;
        }
        compute(0, local);
        Ok(())
    })
}

pub(crate) fn packed_rows(
    plan: MatVecPlan,
    dot: RowKernel,
    input: &[f32],
    threads: usize,
    block: &[u8],
    results: &mut [f32],
) -> std::io::Result<()> {
    let stride = plan.row_bytes();
    parallel_rows(results, input.len(), threads, &|first, rows| {
        for (result, row) in rows
            .iter_mut()
            .zip(block[first * stride..].chunks_exact(stride))
        {
            *result = dot(row, input);
        }
    })
}

pub(crate) fn run(
    plan: MatVecPlan,
    streams: &mut [&mut dyn Read],
    input: &[f32],
    kernel: Kernel,
    timed: bool,
    threads: usize,
) -> Result<(Vec<f32>, Timings), ComputeError> {
    validate(plan, input, threads)?;
    match (plan.format(), streams) {
        (format, [weights]) => {
            let dot = row_kernel(format, kernel)?;
            stream::execute(
                plan,
                1,
                timed,
                &mut |block, _| weights.read_exact(block),
                &mut |block, results| packed_rows(plan, dot, input, threads, block, results),
            )
        }
        (WeightFormat::Affine4Bf16 { group_size }, [weights, scales, biases]) => {
            let dot = match kernel {
                Kernel::Auto | Kernel::DotProduct => quant::affine4_lanes,
                Kernel::Scalar => quant::affine4_scalar,
            };
            let packed_stride = input.len() / 2;
            let factor_stride = input.len() / group_size * 2;
            stream::execute(
                plan,
                1,
                timed,
                &mut |block, n| {
                    let (packed, factors) = block.split_at_mut(n * packed_stride);
                    let (s, b) = factors.split_at_mut(n * factor_stride);
                    weights.read_exact(packed)?;
                    scales.read_exact(s)?;
                    biases.read_exact(b)
                },
                &mut |block, results| {
                    let n = results.len();
                    let (packed, factors) = block.split_at(n * packed_stride);
                    let (s, b) = factors.split_at(n * factor_stride);
                    parallel_rows(results, input.len(), threads, &|first, rows| {
                        for (i, result) in rows.iter_mut().enumerate() {
                            let p = (first + i) * packed_stride;
                            let f = (first + i) * factor_stride;
                            *result = dot(
                                &packed[p..p + packed_stride],
                                &s[f..f + factor_stride],
                                &b[f..f + factor_stride],
                                input,
                                group_size,
                            );
                        }
                    })
                },
            )
        }
        _ => Err(ComputeError::Layout(plan.format())),
    }
}

//! Row kernels: the function that computes one row of a matrix times a
//! vector for each weight format, and the matching row decoders.

use super::{ComputeError, quant};
use libellula_core::{Factor, Offsets, WeightFormat};

fn f32_dot(row: &[u8], input: &[f32]) -> f32 {
    row.as_chunks::<4>()
        .0
        .iter()
        .zip(input)
        .map(|(&w, x)| f32::from_le_bytes(w) * x)
        .sum()
}

/// CPU kernel selection for packed matrices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Kernel {
    /// Use a vectorizable reduction where available, and for Q8_K
    /// activations the best instructions this CPU has.
    #[default]
    Auto,
    /// Preserve the reference accumulation order for comparisons.
    Scalar,
    /// Like `Auto`, but without Arm matrix instructions in Q8_K prompt
    /// batches. Results match `Auto` exactly; use it to compare speed.
    DotProduct,
}

pub(crate) type RowKernel = fn(&[u8], &[f32]) -> f32;

pub(crate) fn row_kernel(format: WeightFormat, kernel: Kernel) -> Result<RowKernel, ComputeError> {
    match format {
        WeightFormat::F32 => Ok(f32_dot),
        WeightFormat::F16 => Ok(quant::float_row::<quant::F16>),
        WeightFormat::Bf16 => Ok(quant::float_row::<quant::Bf16>),
        WeightFormat::Q4_0 => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q4_0_lanes,
            Kernel::Scalar => quant::q4_0_scalar,
        }),
        WeightFormat::Q5_0 => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q5_0_lanes,
            Kernel::Scalar => quant::q5_0_scalar,
        }),
        WeightFormat::Q5_1 => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q5_1_lanes,
            Kernel::Scalar => quant::q5_1_scalar,
        }),
        WeightFormat::Q8_0 => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q8_0_lanes,
            Kernel::Scalar => quant::q8_0_scalar,
        }),
        WeightFormat::Q2K => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q2_k_lanes,
            Kernel::Scalar => quant::q2_k_scalar,
        }),
        WeightFormat::Q3K => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q3_k_lanes,
            Kernel::Scalar => quant::q3_k_scalar,
        }),
        WeightFormat::Q5K => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q5_k_lanes,
            Kernel::Scalar => quant::q5_k_scalar,
        }),
        WeightFormat::Q4K => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q4_k_lanes,
            Kernel::Scalar => quant::q4_k_scalar,
        }),
        WeightFormat::Q6K => Ok(match kernel {
            Kernel::Auto | Kernel::DotProduct => quant::q6_k_lanes,
            Kernel::Scalar => quant::q6_k_scalar,
        }),
        WeightFormat::Affine {
            bits,
            group,
            factors,
            offsets,
        } => Ok(affine_kernel(bits, group, factors, offsets)),
        WeightFormat::Affine4Bf16 { .. } => Err(ComputeError::Layout(format)),
    }
}

/// The row kernel of a validated affine layout: 4 or 8 bits, groups of
/// 32, 64 or 128, BF16, F16 or F32 factors, biases or zero points.
fn affine_kernel(bits: usize, group: usize, factors: Factor, offsets: Offsets) -> RowKernel {
    use quant::{Bf16, Biases, Codes, Eight, F16, F32, Factors, Four, Midpoint, ZeroPoints};
    fn by_group<C: Codes, S: Factors, O: quant::Offsets<C, S>>(group: usize) -> RowKernel {
        match group {
            32 => quant::affine_row::<C, S, O, 32>,
            64 => quant::affine_row::<C, S, O, 64>,
            _ => quant::affine_row::<C, S, O, 128>,
        }
    }
    fn by_offsets<C: Codes, S: Factors>(group: usize, offsets: Offsets) -> RowKernel {
        match offsets {
            Offsets::Biases => by_group::<C, S, Biases>(group),
            Offsets::ZeroPoints => by_group::<C, S, ZeroPoints>(group),
            Offsets::Midpoint => by_group::<C, S, Midpoint>(group),
        }
    }
    fn by_factors<C: Codes>(group: usize, factors: Factor, offsets: Offsets) -> RowKernel {
        match factors {
            Factor::Bf16 => by_offsets::<C, Bf16>(group, offsets),
            Factor::F16 => by_offsets::<C, F16>(group, offsets),
            Factor::F32 => by_offsets::<C, F32>(group, offsets),
        }
    }
    if bits == 8 {
        by_factors::<Eight>(group, factors, offsets)
    } else {
        by_factors::<Four>(group, factors, offsets)
    }
}

type AffineDecoder = fn(&[u8], usize, &mut [f32]);

/// The row decoder of a validated affine layout.
fn affine_decoder(bits: usize, factors: Factor, offsets: Offsets) -> AffineDecoder {
    use quant::decode_affine;
    use quant::{Bf16, Biases, Codes, Eight, F16, F32, Factors, Four, Midpoint, ZeroPoints};
    fn by_offsets<C: Codes, S: Factors>(offsets: Offsets) -> AffineDecoder {
        match offsets {
            Offsets::Biases => decode_affine::<C, S, Biases>,
            Offsets::ZeroPoints => decode_affine::<C, S, ZeroPoints>,
            Offsets::Midpoint => decode_affine::<C, S, Midpoint>,
        }
    }
    fn by_factors<C: Codes>(factors: Factor, offsets: Offsets) -> AffineDecoder {
        match factors {
            Factor::Bf16 => by_offsets::<C, Bf16>(offsets),
            Factor::F16 => by_offsets::<C, F16>(offsets),
            Factor::F32 => by_offsets::<C, F32>(offsets),
        }
    }
    if bits == 8 {
        by_factors::<Eight>(factors, offsets)
    } else {
        by_factors::<Four>(factors, offsets)
    }
}

/// Convert one little-endian binary16 value, including subnormals.
pub fn f16_to_f32(bytes: [u8; 2]) -> f32 {
    quant::half(&bytes)
}

/// Decode exactly one single-stream GGUF row into caller-owned storage.
/// Validate the entire layout before modifying the destination.
pub fn decode_row(
    format: WeightFormat,
    bytes: &[u8],
    output: &mut [f32],
) -> Result<(), ComputeError> {
    if format.row_bytes(output.len()) != Ok(bytes.len()) {
        return Err(ComputeError::Layout(format));
    }
    match format {
        WeightFormat::F32 => {
            for (dst, &word) in output.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *dst = f32::from_le_bytes(word);
            }
        }
        WeightFormat::F16 => quant::decode_float::<quant::F16>(bytes, output),
        WeightFormat::Bf16 => quant::decode_float::<quant::Bf16>(bytes, output),
        WeightFormat::Q4_0 => quant::decode_q4_0(bytes, output),
        WeightFormat::Q5_0 => quant::decode_q5_0(bytes, output),
        WeightFormat::Q5_1 => quant::decode_q5_1(bytes, output),
        WeightFormat::Q8_0 => quant::decode_q8_0(bytes, output),
        WeightFormat::Q2K => quant::decode_q2_k(bytes, output),
        WeightFormat::Q3K => quant::decode_q3_k(bytes, output),
        WeightFormat::Q4K => quant::decode_q4_k(bytes, output),
        WeightFormat::Q5K => quant::decode_q5_k(bytes, output),
        WeightFormat::Q6K => quant::decode_q6_k(bytes, output),
        WeightFormat::Affine {
            bits,
            group,
            factors,
            offsets,
        } => affine_decoder(bits, factors, offsets)(bytes, group, output),
        WeightFormat::Affine4Bf16 { .. } => return Err(ComputeError::Layout(format)),
    }
    Ok(())
}

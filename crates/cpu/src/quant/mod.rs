//! Streaming dot products. The packed layouts differ in nibble order
//! and scale representation. No kernel allocates an expanded weight row.

mod affine;
mod float;
mod kquant;
mod legacy;

pub(crate) use affine::*;
pub(crate) use float::*;
pub(crate) use kquant::*;
pub(crate) use legacy::*;

/// Dot product over whole blocks. Lanes keep 16 independent partial sums;
/// scalar accumulates in column order.
#[inline(always)]
fn blocks_dot<const B: usize, const N: usize>(
    row: &[u8],
    input: &[f32],
    lanes: bool,
    values: fn(&[u8; B]) -> [f32; N],
) -> f32 {
    let mut sums = [0.0; 16];
    let mut total = 0.0;
    for (block, xs) in row.as_chunks::<B>().0.iter().zip(input.as_chunks::<N>().0) {
        let w = values(block);
        if lanes {
            for (ws, xs) in w.as_chunks::<16>().0.iter().zip(xs.as_chunks::<16>().0) {
                for i in 0..16 {
                    sums[i] += ws[i] * xs[i];
                }
            }
        } else {
            for (w, x) in w.iter().zip(xs) {
                total += w * x;
            }
        }
    }
    total + sums.into_iter().sum::<f32>()
}

fn blocks_decode<const B: usize, const N: usize>(
    row: &[u8],
    output: &mut [f32],
    values: fn(&[u8; B]) -> [f32; N],
) {
    for (block, dst) in row
        .as_chunks::<B>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<N>().0)
    {
        *dst = values(block);
    }
}

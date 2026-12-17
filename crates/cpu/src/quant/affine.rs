//! Affine group quantization (MLX and ONNX MatMulNBits): 4- or 8-bit codes
//! with one scale and one bias, zero point or midpoint per group.

use super::float::{Factors, bf16};

/// Code width of an interleaved affine row.
pub(crate) trait Codes {
    const BITS: usize;
    /// Accumulate (code - zero) * x and x for one group, in sixteen lanes.
    /// Subtracting the zero point before multiplying is exact and avoids
    /// cancelling two large sums.
    fn group(codes: &[u8], xs: &[f32], zero: f32, products: &mut [f32; 16], sums: &mut [f32; 16]);
    fn code(codes: &[u8], i: usize) -> u8;
}

/// Two codes per byte, the first in the low nibble.
pub(crate) struct Four;

pub(crate) struct Eight;

impl Codes for Four {
    const BITS: usize = 4;
    fn group(codes: &[u8], xs: &[f32], zero: f32, products: &mut [f32; 16], sums: &mut [f32; 16]) {
        for (bytes, values) in codes.as_chunks::<16>().0.iter().zip(xs.as_chunks::<32>().0) {
            for j in 0..16 {
                let (even, odd) = (values[2 * j], values[2 * j + 1]);
                products[j] += (f32::from(bytes[j] & 15) - zero) * even
                    + (f32::from(bytes[j] >> 4) - zero) * odd;
                sums[j] += even + odd;
            }
        }
    }
    fn code(codes: &[u8], i: usize) -> u8 {
        (codes[i / 2] >> (4 * (i % 2))) & 15
    }
}

impl Codes for Eight {
    const BITS: usize = 8;
    fn group(codes: &[u8], xs: &[f32], zero: f32, products: &mut [f32; 16], sums: &mut [f32; 16]) {
        for (bytes, values) in codes.as_chunks::<16>().0.iter().zip(xs.as_chunks::<16>().0) {
            for j in 0..16 {
                products[j] += (f32::from(bytes[j]) - zero) * values[j];
                sums[j] += values[j];
            }
        }
    }
    fn code(codes: &[u8], i: usize) -> u8 {
        codes[i]
    }
}

/// What follows the scales of an interleaved affine row.
pub(crate) trait Offsets<C: Codes, S: Factors> {
    /// The zero point subtracted from every code of group `i`.
    fn zero(offsets: &[u8], i: usize) -> f32;
    /// Group `i` given sum((code - zero) * x) and sum(x).
    fn apply(scales: &[u8], offsets: &[u8], i: usize, product: f32, sum: f32) -> f32;
    /// The weight of `code` in group `i`.
    fn value(scales: &[u8], offsets: &[u8], i: usize, code: u8) -> f32;
}

/// One bias per group, stored like the scales: scale * code + bias.
pub(crate) struct Biases;

/// One zero point per group, packed like the codes: scale * (code - zero point).
pub(crate) struct ZeroPoints;

impl<C: Codes, S: Factors> Offsets<C, S> for Biases {
    fn zero(_: &[u8], _: usize) -> f32 {
        0.0
    }
    fn apply(scales: &[u8], offsets: &[u8], i: usize, product: f32, sum: f32) -> f32 {
        S::get(scales, i) * product + S::get(offsets, i) * sum
    }
    fn value(scales: &[u8], offsets: &[u8], i: usize, code: u8) -> f32 {
        S::get(scales, i) * f32::from(code) + S::get(offsets, i)
    }
}

impl<C: Codes, S: Factors> Offsets<C, S> for ZeroPoints {
    fn zero(offsets: &[u8], i: usize) -> f32 {
        f32::from(C::code(offsets, i))
    }
    fn apply(scales: &[u8], _: &[u8], i: usize, product: f32, _: f32) -> f32 {
        S::get(scales, i) * product
    }
    fn value(scales: &[u8], offsets: &[u8], i: usize, code: u8) -> f32 {
        S::get(scales, i) * (f32::from(code) - f32::from(C::code(offsets, i)))
    }
}

/// No stored offsets: the zero point is the middle code.
pub(crate) struct Midpoint;

impl<C: Codes, S: Factors> Offsets<C, S> for Midpoint {
    fn zero(_: &[u8], _: usize) -> f32 {
        (1 << (C::BITS - 1)) as f32
    }
    fn apply(scales: &[u8], _: &[u8], i: usize, product: f32, _: f32) -> f32 {
        S::get(scales, i) * product
    }
    fn value(scales: &[u8], _: &[u8], i: usize, code: u8) -> f32 {
        S::get(scales, i) * (f32::from(code) - (1 << (C::BITS - 1)) as f32)
    }
}

/// Split an interleaved affine row into codes, scales and offsets.
fn affine_parts<C: Codes, S: Factors>(
    row: &[u8],
    cols: usize,
    group: usize,
) -> (&[u8], &[u8], &[u8]) {
    let (codes, factors) = row.split_at(cols * C::BITS / 8);
    let (scales, offsets) = factors.split_at(cols / group * S::BYTES);
    (codes, scales, offsets)
}

/// One interleaved affine row (`WeightFormat::Affine`) against `input`,
/// from sum(code * x) and sum(x) per group.
pub(crate) fn affine_row<C: Codes, S: Factors, O: Offsets<C, S>, const GROUP: usize>(
    row: &[u8],
    input: &[f32],
) -> f32 {
    let (codes, scales, offsets) = affine_parts::<C, S>(row, input.len(), GROUP);
    let mut total = 0.0;
    // Stable Rust cannot name GROUP * BITS / 8 as an array length.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    let groups = codes.chunks_exact(GROUP * C::BITS / 8);
    for (i, (codes, xs)) in groups.zip(input.as_chunks::<GROUP>().0).enumerate() {
        let mut products = [0.0_f32; 16];
        let mut sums = [0.0_f32; 16];
        C::group(codes, xs, O::zero(offsets, i), &mut products, &mut sums);
        let product: f32 = products.into_iter().sum();
        let sum: f32 = sums.into_iter().sum();
        total += O::apply(scales, offsets, i, product, sum);
    }
    total
}

/// Expand one interleaved affine row.
pub(crate) fn decode_affine<C: Codes, S: Factors, O: Offsets<C, S>>(
    row: &[u8],
    group: usize,
    output: &mut [f32],
) {
    let (codes, scales, offsets) = affine_parts::<C, S>(row, output.len(), group);
    for (i, value) in output.iter_mut().enumerate() {
        *value = O::value(scales, offsets, i / group, C::code(codes, i));
    }
}

pub(crate) fn affine4_lanes(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    input: &[f32],
    group: usize,
) -> f32 {
    // All supported groups are multiples of 32. The two nibbles
    // correspond to consecutive inputs, unlike GGML's split halves.
    let mut sums = [0.0; 16];
    for (i, (codes, xs)) in packed
        .chunks_exact(group / 2)
        .zip(input.chunks_exact(group))
        .enumerate()
    {
        let scale = bf16(&scales[2 * i..]);
        let bias = bf16(&biases[2 * i..]);
        for (bytes, values) in codes.as_chunks::<16>().0.iter().zip(xs.as_chunks::<32>().0) {
            for j in 0..16 {
                let even = (scale * f32::from(bytes[j] & 15) + bias) * values[2 * j];
                let odd = (scale * f32::from(bytes[j] >> 4) + bias) * values[2 * j + 1];
                sums[j] += even + odd;
            }
        }
    }
    sums.into_iter().sum()
}

pub(crate) fn affine4_scalar(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    input: &[f32],
    group: usize,
) -> f32 {
    let mut total = 0.0;
    for (i, xs) in input.chunks_exact(group).enumerate() {
        let scale = bf16(&scales[2 * i..]);
        let bias = bf16(&biases[2 * i..]);
        let start = i * (group / 2);
        let mut sum = 0.0;
        for (&byte, &[x, y]) in packed[start..start + group / 2]
            .iter()
            .zip(xs.as_chunks::<2>().0)
        {
            sum += (scale * f32::from(byte & 15) + bias) * x;
            sum += (scale * f32::from(byte >> 4) + bias) * y;
        }
        total += sum;
    }
    total
}

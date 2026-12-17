//! GGML's original block formats: Q4_0, Q5_0 and Q8_0, 32 weights per
//! block with one binary16 scale.

use super::blocks_decode;
use super::blocks_dot;
use super::float::half;

pub(crate) fn q4_0_lanes(row: &[u8], input: &[f32]) -> f32 {
    let mut sums = [0.0; 16];
    for (block, xs) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let d = half(block);
        for i in 0..16 {
            let code = block[i + 2];
            let lo = (f32::from(code & 15) - 8.0) * xs[i];
            let hi = (f32::from(code >> 4) - 8.0) * xs[i + 16];
            sums[i] += d * (lo + hi);
        }
    }
    sums.into_iter().sum()
}

pub(crate) fn q4_0_scalar(row: &[u8], input: &[f32]) -> f32 {
    let mut total = 0.0;
    for (block, xs) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(input.as_chunks::<32>().0)
    {
        let mut sum = 0.0;
        for (i, &pair) in block[2..].iter().enumerate() {
            sum += (f32::from(pair & 15) - 8.0) * xs[i];
            sum += (f32::from(pair >> 4) - 8.0) * xs[i + 16];
        }
        total += half(block) * sum;
    }
    total
}

pub(crate) fn decode_q4_0(row: &[u8], output: &mut [f32]) {
    for (block, dst) in row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<32>().0)
    {
        let d = half(block);
        for (i, &pair) in block[2..].iter().enumerate() {
            dst[i] = d * (f32::from(pair & 15) - 8.0);
            dst[i + 16] = d * (f32::from(pair >> 4) - 8.0);
        }
    }
}

/// Q5_0: a binary16 scale, 32 high bits and 16 nibble pairs per 32 values.
/// Value j uses the low nibble of byte j and value j + 16 the high nibble.
#[inline]
fn q5_0_values(block: &[u8; 22]) -> [f32; 32] {
    let d = half(block);
    let high = u32::from_le_bytes([block[2], block[3], block[4], block[5]]);
    let mut values = [0.0; 32];
    for (j, &pair) in block[6..].iter().enumerate() {
        let lo = (pair & 15) | (((high >> j) & 1) as u8) << 4;
        let hi = (pair >> 4) | (((high >> (j + 16)) & 1) as u8) << 4;
        values[j] = (f32::from(lo) - 16.0) * d;
        values[j + 16] = (f32::from(hi) - 16.0) * d;
    }
    values
}

/// Q8_0: a binary16 scale and 32 signed bytes.
#[inline]
fn q8_0_values(block: &[u8; 34]) -> [f32; 32] {
    let d = half(block);
    std::array::from_fn(|j| f32::from(block[2 + j] as i8) * d)
}

pub(crate) fn q5_0_lanes(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, true, q5_0_values)
}

pub(crate) fn q5_0_scalar(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, false, q5_0_values)
}

pub(crate) fn q8_0_lanes(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, true, q8_0_values)
}

pub(crate) fn q8_0_scalar(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, false, q8_0_values)
}

pub(crate) fn decode_q5_0(row: &[u8], output: &mut [f32]) {
    blocks_decode(row, output, q5_0_values);
}

pub(crate) fn decode_q8_0(row: &[u8], output: &mut [f32]) {
    blocks_decode(row, output, q8_0_values);
}

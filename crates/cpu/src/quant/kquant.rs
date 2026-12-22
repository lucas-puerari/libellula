//! GGML K-quants: Q2_K, Q3_K, Q4_K, Q5_K and Q6_K super-blocks of 256
//! weights whose groups carry their own quantized scales.

use super::blocks_decode;
use super::blocks_dot;
use super::float::half;

pub(crate) fn q4_k_factors(factors: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (factors[g] & 63, factors[g + 4] & 63)
    } else {
        let both = factors[g + 4];
        (
            (both & 15) | ((factors[g - 4] >> 6) << 4),
            (both >> 4) | ((factors[g] >> 6) << 4),
        )
    }
}

pub(crate) fn q4_k_lanes(row: &[u8], input: &[f32]) -> f32 {
    q4_k(row, input, true)
}

pub(crate) fn q4_k_scalar(row: &[u8], input: &[f32]) -> f32 {
    q4_k(row, input, false)
}

// A Q4_K superblock contains eight sets of 32 values. Twelve bytes store
// eight 6-bit scales and eight 6-bit minima, followed by 128 packed bytes.
// Inline into the two entry points so the kernel choice stays outside the loop.
#[inline(always)]
fn q4_k(row: &[u8], input: &[f32], lanes: bool) -> f32 {
    let mut total = 0.0;
    for (block, xs) in row
        .as_chunks::<144>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half(block);
        let dmin = half(&block[2..]);
        let factors = &block[4..16];
        let mut sums = [0.0; 8];
        for (g, group) in xs.as_chunks::<32>().0.iter().enumerate() {
            let (s, m) = q4_k_factors(factors, g);
            let scale = d * f32::from(s);
            let min = dmin * f32::from(m);
            let packed = &block[16..].as_chunks::<32>().0[g / 2];
            let shift = (g % 2) * 4;
            if lanes {
                // Independent partial sums allow SIMD without relaxing floating-point
                // semantics. Reduce within each superblock to bound the accumulation depth.
                for (bytes, xs) in packed
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .zip(group.as_chunks::<8>().0)
                {
                    for i in 0..8 {
                        let q = (bytes[i] >> shift) & 15;
                        sums[i] += (scale * f32::from(q) - min) * xs[i];
                    }
                }
            } else {
                let mut sum = 0.0;
                for (byte, x) in packed.iter().zip(group) {
                    let q = (byte >> shift) & 15;
                    sum += (scale * f32::from(q) - min) * x;
                }
                total += sum;
            }
        }
        if lanes {
            total += sums.into_iter().sum::<f32>();
        }
    }
    total
}

pub(crate) fn decode_q4_k(row: &[u8], output: &mut [f32]) {
    for (block, dst) in row
        .as_chunks::<144>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<256>().0)
    {
        let d = half(block);
        let dmin = half(&block[2..]);
        for (g, values) in dst.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let (s, m) = q4_k_factors(&block[4..16], g);
            let scale = d * f32::from(s);
            let min = dmin * f32::from(m);
            let packed = &block[16..].as_chunks::<32>().0[g / 2];
            for (value, &byte) in values.iter_mut().zip(packed) {
                let code = (byte >> ((g % 2) * 4)) & 15;
                *value = scale * f32::from(code) - min;
            }
        }
    }
}

// Q6_K stores 128 bytes of low nibbles, 64 bytes of high pairs, 16 signed
// group scales and one binary16 factor. Each half encodes 128 values.
// A nibble pair spans 64 columns, while a high-bit byte spans four lanes
// at a stride of 32. Only a group of 16 is unpacked at any one time.
#[inline]
fn q6_k_group(block: &[u8; 210], group: usize, d: f32) -> [f32; 16] {
    let lo = &block[..128].as_chunks::<16>().0[(group / 8) * 4 + group % 4];
    let hi = &block[128..192].as_chunks::<16>().0[(group / 8) * 2 + group % 2];
    let lo_shift = ((group / 4) % 2) * 4;
    let hi_shift = ((group / 2) % 4) * 2;
    let scale = d * f32::from(block[192 + group] as i8);
    let mut weights = [0.0; 16];
    for i in 0..16 {
        let code = ((lo[i] >> lo_shift) & 15) | (((hi[i] >> hi_shift) & 3) << 4);
        weights[i] = scale * (f32::from(code) - 32.0);
    }
    weights
}

pub(crate) fn decode_q6_k(row: &[u8], output: &mut [f32]) {
    for (block, dst) in row
        .as_chunks::<210>()
        .0
        .iter()
        .zip(output.as_chunks_mut::<256>().0)
    {
        let d = half(&block[208..]);
        for (g, values) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            *values = q6_k_group(block, g, d);
        }
    }
}

pub(crate) fn q6_k_lanes(row: &[u8], input: &[f32]) -> f32 {
    q6_k(row, input, true)
}

pub(crate) fn q6_k_scalar(row: &[u8], input: &[f32]) -> f32 {
    q6_k(row, input, false)
}

#[inline(always)]
fn q6_k(row: &[u8], input: &[f32], lanes: bool) -> f32 {
    let mut total = 0.0;
    for (block, xs) in row
        .as_chunks::<210>()
        .0
        .iter()
        .zip(input.as_chunks::<256>().0)
    {
        let d = half(&block[208..]);
        let mut sums = [0.0; 16];
        for (g, values) in xs.as_chunks::<16>().0.iter().enumerate() {
            let weights = q6_k_group(block, g, d);
            if lanes {
                for i in 0..16 {
                    sums[i] += weights[i] * values[i];
                }
            } else {
                let mut sum = 0.0;
                for (w, &x) in weights.into_iter().zip(values) {
                    sum += w * x;
                }
                total += sum;
            }
        }
        if lanes {
            total += sums.into_iter().sum::<f32>();
        }
    }
    total
}

// Formats without a quantized-activation path. Each unpacks one block into
// dequantized values, which the decoder and both dot-product orders share.

/// Q5_K: Q4_K's factors and nibbles plus one high bit per value. Bit g of
/// high byte l belongs to value l of group g.
#[inline]
fn q5_k_values(block: &[u8; 176]) -> [f32; 256] {
    let d = half(block);
    let dmin = half(&block[2..]);
    let (high, low) = (&block[16..48], &block[48..]);
    let mut values = [0.0; 256];
    for (g, group) in values.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (s, m) = q4_k_factors(&block[4..16], g);
        let scale = d * f32::from(s);
        let min = dmin * f32::from(m);
        let packed = &low.as_chunks::<32>().0[g / 2];
        for (l, value) in group.iter_mut().enumerate() {
            let code = ((packed[l] >> ((g % 2) * 4)) & 15) | ((high[l] >> g) & 1) << 4;
            *value = scale * f32::from(code) - min;
        }
    }
    values
}

pub(crate) fn q5_k_lanes(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, true, q5_k_values)
}

pub(crate) fn q5_k_scalar(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, false, q5_k_values)
}

pub(crate) fn decode_q5_k(row: &[u8], output: &mut [f32]) {
    blocks_decode(row, output, q5_k_values);
}

/// Where Q2_K and Q3_K keep the two low bits of group `g` (16 values): a
/// 128-value half holds 32 bytes, whose four bit pairs cover four
/// consecutive pairs of groups. Returns the first byte and the shift.
fn two_bit_codes(g: usize) -> (usize, usize) {
    (32 * (g / 8) + 16 * (g % 2), 2 * ((g % 8) / 2))
}

/// Q2_K: 16 bytes of 4-bit scales (low nibble) and minima (high nibble),
/// 64 bytes of 2-bit codes, then binary16 `d` and `dmin`.
#[inline]
fn q2_k_values(block: &[u8; 84]) -> [f32; 256] {
    let d = half(&block[80..]);
    let dmin = half(&block[82..]);
    let mut values = [0.0; 256];
    for (g, group) in values.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let factors = block[g];
        let scale = d * f32::from(factors & 15);
        let min = dmin * f32::from(factors >> 4);
        let (first, shift) = two_bit_codes(g);
        for (value, &byte) in group.iter_mut().zip(&block[16 + first..]) {
            *value = scale * f32::from((byte >> shift) & 3) - min;
        }
    }
    values
}

pub(crate) fn q2_k_lanes(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, true, q2_k_values)
}

pub(crate) fn q2_k_scalar(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, false, q2_k_values)
}

pub(crate) fn decode_q2_k(row: &[u8], output: &mut [f32]) {
    blocks_decode(row, output, q2_k_values);
}

/// Q3_K: 32 bytes of high bits, 64 bytes of 2-bit codes laid out as in
/// Q2_K, 12 bytes of sixteen 6-bit scales and a binary16 `d`. Bit `4h + j`
/// of high byte `16k + l` belongs to value `l` of group `8h + 2j + k`; a
/// clear bit subtracts four. Scale `g` keeps its low nibble in byte `g % 8`
/// (high nibble from group 8 on) and its top two bits in byte `8 + g % 4`.
#[inline]
fn q3_k_values(block: &[u8; 110]) -> [f32; 256] {
    let (high, scales) = (&block[..32], &block[96..108]);
    let d = half(&block[108..]);
    let mut values = [0.0; 256];
    for (g, group) in values.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let code =
            (scales[g % 8] >> (4 * (g / 8))) & 15 | ((scales[8 + g % 4] >> (2 * (g / 4))) & 3) << 4;
        let scale = d * f32::from(code as i8 - 32);
        let (first, shift) = two_bit_codes(g);
        let bit = 4 * (g / 8) + (g % 8) / 2;
        let lows = &block[32 + first..];
        let highs = &high[16 * (g % 2)..];
        for ((value, &low), &high) in group.iter_mut().zip(lows).zip(highs) {
            let q = ((low >> shift) & 3) as i8 - 4 * (1 - ((high >> bit) & 1) as i8);
            *value = scale * f32::from(q);
        }
    }
    values
}

pub(crate) fn q3_k_lanes(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, true, q3_k_values)
}

pub(crate) fn q3_k_scalar(row: &[u8], input: &[f32]) -> f32 {
    blocks_dot(row, input, false, q3_k_values)
}

pub(crate) fn decode_q3_k(row: &[u8], output: &mut [f32]) {
    blocks_decode(row, output, q3_k_values);
}

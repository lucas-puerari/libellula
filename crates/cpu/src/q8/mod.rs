//! GGML Q8_K activations. Quantize once and reuse across all weight rows.
#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "aarch64")]
mod i8mm;
#[cfg(target_arch = "aarch64")]
mod neon;

use crate::Kernel;
use crate::quant::{half, q4_k_factors};

/// Activations to one block per 256 values.
#[cfg(target_arch = "x86_64")]
type Encode = fn(&[f32]) -> Vec<Q8>;
/// One row against one position.
pub(crate) type Dot = fn(&[u8], &[Q8]) -> f32;
/// One row against every prompt position, unpacking the weights once.
pub(crate) type Batch = fn(&[u8], &[Vec<Q8>], &mut [f32]);
/// Two rows against every prompt position: the first row's results, then
/// the second's.
pub(crate) type Pairs = fn((&[u8], &[u8]), &[Vec<Q8>], &mut [f32]);

/// The Q8_K kernels of one weight format.
#[derive(Clone, Copy)]
pub(crate) struct Kernels {
    pub(crate) dot: Dot,
    pub(crate) batch: Batch,
    pub(crate) pairs: Pairs,
}

/// Q4_K kernels if `q4_k`, else Q6_K. `Auto` and `DotProduct` select Arm
/// dot products or x86 AVX2 when the CPU has them, and `Auto` also SMMLA
/// row pairs when it has i8mm. Every choice gives identical results.
pub(crate) fn kernels(q4_k: bool, kernel: Kernel) -> Kernels {
    #[cfg(target_arch = "aarch64")]
    if kernel != Kernel::Scalar
        && let Some(mut arm) = neon::kernels(q4_k)
    {
        if kernel == Kernel::Auto {
            // Without i8mm this keeps the dot products, on the same line so
            // that every CPU covers it.
            arm.pairs = i8mm::pairs(q4_k).unwrap_or(arm.pairs);
        }
        return arm;
    }
    #[cfg(target_arch = "x86_64")]
    if kernel != Kernel::Scalar
        && let Some(x86) = avx2::kernels(q4_k)
    {
        return x86;
    }
    let _ = kernel;
    if q4_k {
        Kernels {
            dot: q4,
            batch: q4_batch,
            pairs: q4_pairs,
        }
    } else {
        Kernels {
            dot: q6,
            batch: q6_batch,
            pairs: q6_pairs,
        }
    }
}

#[derive(Debug)]
pub(crate) struct Q8 {
    pub(super) d: f32,
    pub(super) codes: [[i8; 16]; 16],
    pub(super) sums: [i16; 8],
}

/// Decode the twelve packed 6-bit Q4_K scales and minimums of a superblock.
/// Equivalent to `quant::q4_k_factors` for each of the eight groups.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn factors(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let word = |i: usize| u32::from_le_bytes(packed[i * 4..i * 4 + 4].try_into().unwrap());
    let (a, b, c) = (word(0), word(1), word(2));
    let low = 0x3f3f_3f3f;
    let nibble = 0x0f0f_0f0f;
    let top = 0x0303_0303;
    let scales_high = (c & nibble) | (((a >> 6) & top) << 4);
    let mins_high = ((c >> 4) & nibble) | (((b >> 6) & top) << 4);
    let mut scales = [0; 8];
    let mut mins = [0; 8];
    scales[..4].copy_from_slice(&(a & low).to_le_bytes());
    scales[4..].copy_from_slice(&scales_high.to_le_bytes());
    mins[..4].copy_from_slice(&(b & low).to_le_bytes());
    mins[4..].copy_from_slice(&mins_high.to_le_bytes());
    (scales, mins)
}

/// The caller checks that the column count is a multiple of 256.
pub(crate) fn encode(input: &[f32]) -> Vec<Q8> {
    #[cfg(target_arch = "x86_64")]
    return avx2::encode().unwrap_or(encode_blocks)(input);
    #[cfg(not(target_arch = "x86_64"))]
    encode_blocks(input)
}

#[inline(always)]
fn encode_blocks(input: &[f32]) -> Vec<Q8> {
    let mut blocks = Vec::with_capacity(input.len() / 256);
    for values in input.as_chunks::<256>().0 {
        // GGML keeps the sign of the first largest magnitude and maps it
        // to -127. The reciprocal is taken after rounding to f32.
        // A maximum of positive IEEE bit patterns vectorizes as an
        // unsigned reduction. Recover the first sign in a second pass.
        let max = values.iter().map(|v| v.abs().to_bits()).max().unwrap();
        let peak = *values.iter().find(|v| v.abs().to_bits() == max).unwrap();
        let mut block = Q8 {
            d: 0.0,
            codes: [[0; 16]; 16],
            sums: [0; 8],
        };
        if peak != 0.0 {
            let inverse = -127.0 / peak;
            block.d = 1.0 / inverse;
            for (g, group) in values.as_chunks::<16>().0.iter().enumerate() {
                let mut sum = 0_i16;
                for (i, &v) in group.iter().enumerate() {
                    let code = (v * inverse).round_ties_even() as i8;
                    block.codes[g][i] = code;
                    sum += i16::from(code);
                }
                block.sums[g / 2] += sum;
            }
        }
        blocks.push(block);
    }
    blocks
}

// A fixed-width signed multiply/reduce lets LLVM emit Arm SDOT.
#[inline(always)]
fn dot(a: &[i8; 16], b: &[i8; 16]) -> i32 {
    (0..16).map(|i| i32::from(a[i]) * i32::from(b[i])).sum()
}

// One 32-code Q4_K group: two SDOTs share a single horizontal reduction.
#[inline(always)]
fn dot32(a: &[i8; 32], b: &[i8; 16], c: &[i8; 16]) -> i32 {
    (0..16)
        .map(|i| i32::from(a[i]) * i32::from(b[i]) + i32::from(a[16 + i]) * i32::from(c[i]))
        .sum()
}

pub(crate) fn q4(row: &[u8], x: &[Q8]) -> f32 {
    // Keep unsigned nibbles for USDOT. Center them for signed SDOT otherwise.
    const CENTER: i8 = if cfg!(target_feature = "i8mm") { 0 } else { 8 };
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<144>().0.iter().zip(x) {
        let packed = w[16..].as_chunks::<16>().0;
        let mut weighted = 0;
        let mut offset = 0;
        for g in 0..8 {
            let (s, m) = q4_k_factors(&w[4..16], g);
            let shift = (g % 2) * 4;
            let sum = i32::from(a.sums[g]);
            let (first, second) = (&packed[g / 2 * 2], &packed[g / 2 * 2 + 1]);
            let codes: [i8; 32] = std::array::from_fn(|i| {
                let byte = if i < 16 { first[i] } else { second[i - 16] };
                ((byte >> shift) & 15) as i8 - CENTER
            });
            let product = dot32(&codes, &a.codes[g * 2], &a.codes[g * 2 + 1]);
            weighted += i32::from(s) * (product + i32::from(CENTER) * sum);
            offset += i32::from(m) * sum;
        }
        total += a.d * (half(w) * weighted as f32 - half(&w[2..]) * offset as f32);
    }
    total
}

pub(crate) fn q6(row: &[u8], x: &[Q8]) -> f32 {
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<210>().0.iter().zip(x) {
        let low = w[..128].as_chunks::<16>().0;
        let high = w[128..192].as_chunks::<16>().0;
        let mut weighted = 0;
        // A byte in the high plane contributes to four groups, each
        // separated by 32 columns. Read its paired low nibbles together.
        for (j, top) in high.iter().enumerate() {
            let g = j / 2 * 8 + j % 2;
            let index = j / 2 * 4 + j % 2;
            let lo = &low[index];
            let hi = &low[index + 2];
            // Flip the sign bit of each high pair, then sign-extend each 6-bit code.
            let top = top.map(|b| (b ^ 0xaa) as i8);
            let q0 = std::array::from_fn(|i| (((top[i] << 6) >> 2) & -16) | (lo[i] & 15) as i8);
            let q1 = std::array::from_fn(|i| (((top[i] << 4) >> 2) & -16) | (hi[i] & 15) as i8);
            let q2 = std::array::from_fn(|i| (((top[i] << 2) >> 2) & -16) | (lo[i] >> 4) as i8);
            let q3 = std::array::from_fn(|i| ((top[i] >> 2) & -16) | (hi[i] >> 4) as i8);
            weighted += i32::from(w[192 + g] as i8) * dot(&q0, &a.codes[g]);
            weighted += i32::from(w[194 + g] as i8) * dot(&q1, &a.codes[g + 2]);
            weighted += i32::from(w[196 + g] as i8) * dot(&q2, &a.codes[g + 4]);
            weighted += i32::from(w[198 + g] as i8) * dot(&q3, &a.codes[g + 6]);
        }
        total += (a.d * half(&w[208..])) * weighted as f32;
    }
    total
}

/// Evaluate one Q4_K row against several positions. Each superblock is
/// unpacked once. Every output matches `q4` for the same position exactly:
/// integer sums are order independent and the F32 steps are unchanged.
pub(crate) fn q4_batch(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    const CENTER: i8 = if cfg!(target_feature = "i8mm") { 0 } else { 8 };
    out.fill(0.0);
    for (b, w) in row.as_chunks::<144>().0.iter().enumerate() {
        let packed = w[16..].as_chunks::<16>().0;
        let mut codes = [[0_i8; 32]; 8];
        let mut factors = [(0_u8, 0_u8); 8];
        for g in 0..8 {
            factors[g] = q4_k_factors(&w[4..16], g);
            let shift = (g % 2) * 4;
            let (first, second) = (&packed[g / 2 * 2], &packed[g / 2 * 2 + 1]);
            codes[g] = std::array::from_fn(|i| {
                let byte = if i < 16 { first[i] } else { second[i - 16] };
                ((byte >> shift) & 15) as i8 - CENTER
            });
        }
        let (d, dmin) = (half(w), half(&w[2..]));
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            let a = &x[b];
            let mut weighted = 0;
            let mut offset = 0;
            for (g, &(s, m)) in factors.iter().enumerate() {
                let sum = i32::from(a.sums[g]);
                let product = dot32(&codes[g], &a.codes[g * 2], &a.codes[g * 2 + 1]);
                weighted += i32::from(s) * (product + i32::from(CENTER) * sum);
                offset += i32::from(m) * sum;
            }
            *total += a.d * (d * weighted as f32 - dmin * offset as f32);
        }
    }
}

/// Evaluate one Q6_K row against several positions, unpacking it once.
pub(crate) fn q6_batch(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    out.fill(0.0);
    for (b, w) in row.as_chunks::<210>().0.iter().enumerate() {
        let low = w[..128].as_chunks::<16>().0;
        let high = w[128..192].as_chunks::<16>().0;
        // Codes in the same group order as the activation, with their scales.
        let mut codes = [[0_i8; 16]; 16];
        let mut scales = [0_i32; 16];
        for (j, top) in high.iter().enumerate() {
            let g = j / 2 * 8 + j % 2;
            let index = j / 2 * 4 + j % 2;
            let lo = &low[index];
            let hi = &low[index + 2];
            let top = top.map(|b| (b ^ 0xaa) as i8);
            codes[g] = std::array::from_fn(|i| (((top[i] << 6) >> 2) & -16) | (lo[i] & 15) as i8);
            codes[g + 2] =
                std::array::from_fn(|i| (((top[i] << 4) >> 2) & -16) | (hi[i] & 15) as i8);
            codes[g + 4] =
                std::array::from_fn(|i| (((top[i] << 2) >> 2) & -16) | (lo[i] >> 4) as i8);
            codes[g + 6] = std::array::from_fn(|i| ((top[i] >> 2) & -16) | (hi[i] >> 4) as i8);
            for k in 0..4 {
                scales[g + 2 * k] = i32::from(w[192 + g + 2 * k] as i8);
            }
        }
        let d = half(&w[208..]);
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            let a = &x[b];
            let mut weighted = 0;
            for g in 0..16 {
                weighted += scales[g] * dot(&codes[g], &a.codes[g]);
            }
            *total += (a.d * d) * weighted as f32;
        }
    }
}

/// Two Q4_K rows against every position: the first row's results, then
/// the second's.
pub(crate) fn q4_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let (first, second) = out.split_at_mut(xs.len());
    q4_batch(pair.0, xs, first);
    q4_batch(pair.1, xs, second);
}

/// Two Q6_K rows against every position, laid out like `q4_pairs`.
pub(crate) fn q6_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let (first, second) = out.split_at_mut(xs.len());
    q6_batch(pair.0, xs, first);
    q6_batch(pair.1, xs, second);
}

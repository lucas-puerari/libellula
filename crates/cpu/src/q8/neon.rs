//! Arm NEON dot-product kernels for Q4_K and Q6_K rows against Q8_K
//! activations. This module and `i8mm` are the only ones in the workspace
//! that may use `unsafe`. Here it is needed for two reasons:
//!
//! - Vector loads take raw pointers. Every load reads 16 bytes from a
//!   `&[u8; 16]` or `&[i8; 16]` reference, so it is always in bounds.
//! - Functions with `#[target_feature]` are unsafe to call from code that
//!   lacks those features. NEON is baseline on aarch64, and dotprod is
//!   detected at run time: `kernels` is the only way out of this module to
//!   the safe wrappers, and returns them only on a CPU with dotprod.
//!
//! Each kernel returns exactly the same F32 value as its portable
//! counterpart in `q8`: integer sums are order independent and every
//! floating-point step happens in the same order.
#![expect(unsafe_code)]

use super::{Kernels, Q8};
use crate::quant::half;
use std::arch::aarch64::{
    int8x16_t, int16x8_t, int32x4_t, uint8x8_t, uint8x16_t, vaddvq_s32, vandq_u8, vdotq_s32,
    vdupq_n_s32, vdupq_n_u8, vget_low_s16, vld1_u8, vld1q_s8, vld1q_s16, vld1q_u8, vmlal_high_s16,
    vmlaq_n_s32, vmovl_u8, vmull_s16, vorrq_u8, vreinterpretq_s8_u8, vreinterpretq_s16_u16,
    vshlq_n_u8, vshrq_n_u8, vsubq_s8,
};

/// Decode the twelve packed 6-bit Q4_K scales and minimums of a superblock.
/// Equivalent to `quant::q4_k_factors` for each of the eight groups.
pub(super) fn factors(packed: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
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

#[inline]
#[target_feature(enable = "neon")]
fn bytes(chunk: &[u8; 16]) -> uint8x16_t {
    // SAFETY: the reference covers exactly 16 readable bytes.
    unsafe { vld1q_u8(chunk.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn codes(chunk: &[i8; 16]) -> int8x16_t {
    // SAFETY: the reference covers exactly 16 readable bytes.
    unsafe { vld1q_s8(chunk.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn vld1_u8_array(values: &[u8; 8]) -> uint8x8_t {
    // SAFETY: the reference covers exactly 8 readable bytes.
    unsafe { vld1_u8(values.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn sums(values: &[i16; 8]) -> int16x8_t {
    // SAFETY: the reference covers exactly 8 readable 16-bit values.
    unsafe { vld1q_s16(values.as_ptr()) }
}

fn chunk(data: &[u8], index: usize) -> &[u8; 16] {
    data[index * 16..index * 16 + 16].try_into().unwrap()
}

/// Unsigned Q4_K nibbles for the eight groups of one superblock, each as
/// two vectors in activation order, plus the decoded factors.
pub(super) struct Q4Block {
    pub(super) codes: [[int8x16_t; 2]; 8],
    pub(super) scales: [u8; 8],
    pub(super) mins: int16x8_t,
    pub(super) d: f32,
    pub(super) dmin: f32,
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn q4_block(w: &[u8; 144]) -> Q4Block {
    let (scales, mins) = factors(w[4..16].try_into().unwrap());
    let mask = vdupq_n_u8(15);
    let zero = vreinterpretq_s8_u8(vdupq_n_u8(0));
    let mut codes = [[zero; 2]; 8];
    // Each 32-byte run holds group 2k in its low nibbles and 2k + 1 in its high.
    for (k, pair) in codes.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let [first, second] = pair;
        for (j, (low, high)) in first.iter_mut().zip(second).enumerate() {
            let packed = bytes(chunk(&w[16..], 2 * k + j));
            *low = vreinterpretq_s8_u8(vandq_u8(packed, mask));
            *high = vreinterpretq_s8_u8(vshrq_n_u8::<4>(packed));
        }
    }
    Q4Block {
        codes,
        scales,
        mins: vreinterpretq_s16_u16(vmovl_u8(vld1_u8_array(&mins))),
        d: half(w),
        dmin: half(&w[2..]),
    }
}

/// Minimums times the activation group sums, widened to 32 bits.
#[inline]
#[target_feature(enable = "neon")]
pub(super) fn offset(mins: int16x8_t, a: &Q8) -> i32 {
    let sums = sums(&a.sums);
    let low = vmull_s16(vget_low_s16(mins), vget_low_s16(sums));
    vaddvq_s32(vmlal_high_s16(low, mins, sums))
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(super) fn q4_apply(block: &Q4Block, a: &Q8) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut sum: int32x4_t = zero;
    for g in 0..8 {
        let product = vdotq_s32(
            vdotq_s32(zero, block.codes[g][0], codes(&a.codes[2 * g])),
            block.codes[g][1],
            codes(&a.codes[2 * g + 1]),
        );
        sum = vmlaq_n_s32(sum, product, i32::from(block.scales[g]));
    }
    let offset = offset(block.mins, a);
    let weighted = vaddvq_s32(sum);
    a.d * (block.d * weighted as f32 - block.dmin * offset as f32)
}

#[target_feature(enable = "neon,dotprod")]
fn q4_row(row: &[u8], x: &[Q8]) -> f32 {
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<144>().0.iter().zip(x) {
        total += q4_apply(&q4_block(w), a);
    }
    total
}

#[target_feature(enable = "neon,dotprod")]
fn q4_rows(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    out.fill(0.0);
    for (b, w) in row.as_chunks::<144>().0.iter().enumerate() {
        let block = q4_block(w);
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            *total += q4_apply(&block, &x[b]);
        }
    }
}

/// Signed Q6_K codes for the sixteen groups of one superblock, with scales.
pub(super) struct Q6Block {
    pub(super) codes: [int8x16_t; 16],
    pub(super) scales: [i8; 16],
    pub(super) d: f32,
}

#[inline]
#[target_feature(enable = "neon")]
pub(super) fn q6_block(w: &[u8; 210]) -> Q6Block {
    let low = vdupq_n_u8(15);
    let two = vdupq_n_u8(3);
    let bias = vreinterpretq_s8_u8(vdupq_n_u8(32));
    let mut codes = [bias; 16];
    for half_block in 0..2 {
        let ql = &w[64 * half_block..64 * half_block + 64];
        let qh = &w[128 + 32 * half_block..160 + 32 * half_block];
        let l = [0, 1, 2, 3].map(|i| bytes(chunk(ql, i)));
        let h = [0, 1].map(|i| bytes(chunk(qh, i)));
        // Element 16t + i of this half: low bits from ql, two high bits from qh.
        for t in 0..8 {
            let nibbles = if t < 4 {
                vandq_u8(l[t], low)
            } else {
                vshrq_n_u8::<4>(l[t - 4])
            };
            let high = h[t % 2];
            let bits = match t / 2 {
                0 => vandq_u8(high, two),
                1 => vandq_u8(vshrq_n_u8::<2>(high), two),
                2 => vandq_u8(vshrq_n_u8::<4>(high), two),
                _ => vshrq_n_u8::<6>(high),
            };
            let value = vorrq_u8(nibbles, vshlq_n_u8::<4>(bits));
            codes[8 * half_block + t] = vsubq_s8(vreinterpretq_s8_u8(value), bias);
        }
    }
    Q6Block {
        codes,
        scales: std::array::from_fn(|g| w[192 + g] as i8),
        d: half(&w[208..]),
    }
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
pub(super) fn q6_apply(block: &Q6Block, a: &Q8) -> f32 {
    let zero = vdupq_n_s32(0);
    let mut sum = zero;
    for g in 0..16 {
        let product = vdotq_s32(zero, block.codes[g], codes(&a.codes[g]));
        sum = vmlaq_n_s32(sum, product, i32::from(block.scales[g]));
    }
    (a.d * block.d) * vaddvq_s32(sum) as f32
}

#[target_feature(enable = "neon,dotprod")]
fn q6_row(row: &[u8], x: &[Q8]) -> f32 {
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<210>().0.iter().zip(x) {
        total += q6_apply(&q6_block(w), a);
    }
    total
}

#[target_feature(enable = "neon,dotprod")]
fn q6_rows(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    out.fill(0.0);
    for (b, w) in row.as_chunks::<210>().0.iter().enumerate() {
        let block = q6_block(w);
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            *total += q6_apply(&block, &x[b]);
        }
    }
}

/// The dot-product kernels for Q4_K if `q4_k`, else Q6_K, when this CPU
/// executes the Armv8.2 dot-product instructions.
pub(super) fn kernels(q4_k: bool) -> Option<Kernels> {
    let kernels = if q4_k {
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
    };
    std::arch::is_aarch64_feature_detected!("dotprod").then_some(kernels)
}

// SAFETY (all four wrappers): they are private, and `kernels` hands them
// out only after detecting dotprod. NEON is baseline on aarch64.

fn q4(row: &[u8], x: &[Q8]) -> f32 {
    unsafe { q4_row(row, x) }
}

fn q4_batch(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    unsafe { q4_rows(row, xs, out) }
}

fn q6(row: &[u8], x: &[Q8]) -> f32 {
    unsafe { q6_row(row, x) }
}

fn q6_batch(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    unsafe { q6_rows(row, xs, out) }
}

/// Two Q4_K rows against every position: the first row's results, then
/// the second's. Used where SMMLA is unavailable or not selected.
fn q4_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let (first, second) = out.split_at_mut(xs.len());
    q4_batch(pair.0, xs, first);
    q4_batch(pair.1, xs, second);
}

/// Two Q6_K rows against every position, laid out like `q4_pairs`.
fn q6_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let (first, second) = out.split_at_mut(xs.len());
    q6_batch(pair.0, xs, first);
    q6_batch(pair.1, xs, second);
}

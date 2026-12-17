//! Arm i8mm kernels for prompt batches. One SMMLA multiplies two weight
//! rows by two prompt positions over eight codes, so every loaded weight
//! and activation vector serves twice as many products as an SDOT.
//!
//! Results are bit-identical to the `neon` batch kernels: integer sums are
//! exact and each superblock's floating-point terms, as well as the order
//! in which superblocks accumulate, are unchanged.
//!
//! This module uses `unsafe` for the same reasons as `neon`, plus inline
//! assembly: the SMMLA intrinsic is not stable in Rust. The instruction
//! only reads and writes vector registers. `pairs` is the only way out of
//! this module to the kernels, and returns them only after detecting
//! dotprod and i8mm at run time.
#![expect(unsafe_code)]

use super::neon::{codes, offset, q4_apply, q4_block, q6_apply, q6_block};
use super::{Pairs, Q8};
use std::arch::aarch64::{
    int8x16_t, int32x4_t, vdupq_n_s32, vgetq_lane_s32, vld1q_s32, vmlaq_s32, vreinterpretq_s8_s64,
    vreinterpretq_s64_s8, vzip1q_s64, vzip2q_s64,
};
use std::arch::asm;

/// The SMMLA row-pair kernel for Q4_K if `q4_k`, else Q6_K, when this CPU
/// executes SMMLA and the dot products the kernels share with `neon`.
pub(super) fn pairs(q4_k: bool) -> Option<Pairs> {
    let pairs: Pairs = if q4_k { q4_pairs } else { q6_pairs };
    let detected = std::arch::is_aarch64_feature_detected!("dotprod")
        && std::arch::is_aarch64_feature_detected!("i8mm");
    detected.then_some(pairs)
}

/// `acc` plus the 2 × 2 products of two rows of eight codes in `a` with
/// two in `b`. Lanes: (a0, b0), (a0, b1), (a1, b0), (a1, b1).
#[inline]
#[target_feature(enable = "neon,i8mm")]
fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut acc = acc;
    // SAFETY: a register-only instruction. The enclosing target features
    // include i8mm, and callers check it at run time.
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// SMMLA operands from two 16-code vectors: their first eight codes, then
/// their last eight, each as two stacked rows.
#[inline]
#[target_feature(enable = "neon")]
fn rows(x: int8x16_t, y: int8x16_t) -> [int8x16_t; 2] {
    let (x, y) = (vreinterpretq_s64_s8(x), vreinterpretq_s64_s8(y));
    [
        vreinterpretq_s8_s64(vzip1q_s64(x, y)),
        vreinterpretq_s8_s64(vzip2q_s64(x, y)),
    ]
}

/// Per-row group scales repeated for both positions of a 2 × 2 tile.
#[inline]
#[target_feature(enable = "neon")]
fn tile_scales(first: i32, second: i32) -> int32x4_t {
    let lanes = [first, first, second, second];
    // SAFETY: the array covers exactly four readable 32-bit values.
    unsafe { vld1q_s32(lanes.as_ptr()) }
}

#[inline]
#[target_feature(enable = "neon")]
fn lanes(v: int32x4_t) -> [i32; 4] {
    [
        vgetq_lane_s32::<0>(v),
        vgetq_lane_s32::<1>(v),
        vgetq_lane_s32::<2>(v),
        vgetq_lane_s32::<3>(v),
    ]
}

/// Row and position of each tile lane.
const TILE: [(usize, usize); 4] = [(0, 0), (0, 1), (1, 0), (1, 1)];

#[target_feature(enable = "neon,dotprod,i8mm")]
fn q4_tiles(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let batch = xs.len();
    out.fill(0.0);
    let blocks = pair
        .0
        .as_chunks::<144>()
        .0
        .iter()
        .zip(pair.1.as_chunks::<144>().0);
    for (b, (first, second)) in blocks.enumerate() {
        let w = [q4_block(first), q4_block(second)];
        // Four eight-code steps per 32-code group, both rows stacked.
        let a: [[int8x16_t; 4]; 8] = std::array::from_fn(|g| {
            let [l0, l1] = rows(w[0].codes[g][0], w[1].codes[g][0]);
            let [h0, h1] = rows(w[0].codes[g][1], w[1].codes[g][1]);
            [l0, l1, h0, h1]
        });
        let scales: [int32x4_t; 8] = std::array::from_fn(|g| {
            tile_scales(i32::from(w[0].scales[g]), i32::from(w[1].scales[g]))
        });
        for (p, [x0, x1]) in xs.as_chunks::<2>().0.iter().enumerate() {
            let x = [&x0[b], &x1[b]];
            let mut weighted = vdupq_n_s32(0);
            for g in 0..8 {
                let mut group = vdupq_n_s32(0);
                for h in 0..2 {
                    let [b0, b1] =
                        rows(codes(&x[0].codes[2 * g + h]), codes(&x[1].codes[2 * g + h]));
                    group = smmla(group, a[g][2 * h], b0);
                    group = smmla(group, a[g][2 * h + 1], b1);
                }
                weighted = vmlaq_s32(weighted, group, scales[g]);
            }
            for ((r, j), sum) in TILE.into_iter().zip(lanes(weighted)) {
                let (block, act) = (&w[r], x[j]);
                let shift = block.dmin * offset(block.mins, act) as f32;
                out[r * batch + 2 * p + j] += act.d * (block.d * sum as f32 - shift);
            }
        }
        if batch % 2 == 1 {
            for (r, block) in w.iter().enumerate() {
                out[r * batch + batch - 1] += q4_apply(block, &xs[batch - 1][b]);
            }
        }
    }
}

#[target_feature(enable = "neon,dotprod,i8mm")]
fn q6_tiles(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    let batch = xs.len();
    out.fill(0.0);
    let blocks = pair
        .0
        .as_chunks::<210>()
        .0
        .iter()
        .zip(pair.1.as_chunks::<210>().0);
    for (b, (first, second)) in blocks.enumerate() {
        let w = [q6_block(first), q6_block(second)];
        let a: [[int8x16_t; 2]; 16] = std::array::from_fn(|g| rows(w[0].codes[g], w[1].codes[g]));
        let scales: [int32x4_t; 16] = std::array::from_fn(|g| {
            tile_scales(i32::from(w[0].scales[g]), i32::from(w[1].scales[g]))
        });
        for (p, [x0, x1]) in xs.as_chunks::<2>().0.iter().enumerate() {
            let x = [&x0[b], &x1[b]];
            let mut weighted = vdupq_n_s32(0);
            for g in 0..16 {
                let [b0, b1] = rows(codes(&x[0].codes[g]), codes(&x[1].codes[g]));
                let group = smmla(smmla(vdupq_n_s32(0), a[g][0], b0), a[g][1], b1);
                weighted = vmlaq_s32(weighted, group, scales[g]);
            }
            for ((r, j), sum) in TILE.into_iter().zip(lanes(weighted)) {
                out[r * batch + 2 * p + j] += (x[j].d * w[r].d) * sum as f32;
            }
        }
        if batch % 2 == 1 {
            for (r, block) in w.iter().enumerate() {
                out[r * batch + batch - 1] += q6_apply(block, &xs[batch - 1][b]);
            }
        }
    }
}

// SAFETY (both wrappers): they are private, and `pairs` hands them out
// only after detecting dotprod and i8mm. NEON is baseline on aarch64.

/// Two Q4_K rows against every position: the first row's results, then
/// the second's.
fn q4_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    unsafe { q4_tiles(pair, xs, out) }
}

/// Two Q6_K rows against every position, laid out like `q4_pairs`.
fn q6_pairs(pair: (&[u8], &[u8]), xs: &[Vec<Q8>], out: &mut [f32]) {
    unsafe { q6_tiles(pair, xs, out) }
}

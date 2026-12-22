//! AVX2 kernels for Q4_K and Q6_K rows against Q8_K activations, for x86
//! CPUs. This module uses `unsafe` for the same reasons as `neon`:
//!
//! - Vector loads take raw pointers. Every load reads exactly the array
//!   its reference covers, so it is always in bounds.
//! - Functions with `#[target_feature]` are unsafe to call from code that
//!   lacks those features. `kernels` and `encode` are the only ways out of
//!   this module, and return the safe wrappers only after detecting AVX2
//!   at run time.
//!
//! Each kernel returns exactly the same F32 value as its portable
//! counterpart in `q8`: integer sums are order independent, no 16-bit sum
//! can saturate, and every floating-point step happens in the same order.
#![expect(unsafe_code)]

use super::{Encode, Kernels, Q8, encode_blocks, factors};
use crate::quant::half;
use std::arch::x86_64::{
    __m128i, __m256i, _mm_add_epi32, _mm_cvtepu8_epi16, _mm_cvtsi128_si32, _mm_loadl_epi64,
    _mm_loadu_si128, _mm_madd_epi16, _mm_set1_epi16, _mm_shuffle_epi32, _mm256_abs_epi8,
    _mm256_add_epi32, _mm256_and_si256, _mm256_castsi256_si128, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_or_si256, _mm256_set_m128i,
    _mm256_set1_epi8, _mm256_set1_epi16, _mm256_setzero_si256, _mm256_sign_epi8, _mm256_slli_epi16,
    _mm256_srli_epi16, _mm256_sub_epi8,
};

#[inline]
#[target_feature(enable = "avx2")]
fn bytes(chunk: &[u8; 32]) -> __m256i {
    // SAFETY: the reference covers exactly 32 readable bytes.
    unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) }
}

/// Activation codes of groups `2 * k` and `2 * k + 1`.
#[inline]
#[target_feature(enable = "avx2")]
fn codes(a: &Q8, k: usize) -> __m256i {
    let chunk: &[i8; 32] = &a.codes.as_flattened().as_chunks().0[k];
    // SAFETY: the reference covers exactly 32 readable bytes.
    unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) }
}

#[inline]
#[target_feature(enable = "avx2")]
fn sums(values: &[i16; 8]) -> __m128i {
    // SAFETY: the reference covers exactly 16 readable bytes.
    unsafe { _mm_loadu_si128(values.as_ptr().cast()) }
}

/// Eight bytes widened to 16 bits.
#[inline]
#[target_feature(enable = "avx2")]
fn widen(values: &[u8; 8]) -> __m128i {
    // SAFETY: the load reads eight bytes, exactly what the reference covers.
    _mm_cvtepu8_epi16(unsafe { _mm_loadl_epi64(values.as_ptr().cast()) })
}

#[inline]
#[target_feature(enable = "avx2")]
fn add_lanes(v: __m128i) -> i32 {
    let v = _mm_add_epi32(v, _mm_shuffle_epi32::<0b01_00_11_10>(v));
    _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32::<0b10_11_00_01>(v)))
}

#[inline]
#[target_feature(enable = "avx2")]
fn add_wide_lanes(v: __m256i) -> i32 {
    add_lanes(_mm_add_epi32(
        _mm256_castsi256_si128(v),
        _mm256_extracti128_si256::<1>(v),
    ))
}

/// Unsigned Q4_K nibbles for the eight groups of one superblock, in
/// activation order, plus the decoded factors.
struct Q4Block {
    codes: [__m256i; 8],
    scales: [__m256i; 8],
    mins: __m128i,
    d: f32,
    dmin: f32,
}

#[inline]
#[target_feature(enable = "avx2")]
fn q4_block(w: &[u8; 144]) -> Q4Block {
    let (scales, mins) = factors(w[4..16].try_into().unwrap());
    let mask = _mm256_set1_epi8(15);
    let mut codes = [mask; 8];
    // Each 32-byte run holds group 2k in its low nibbles and 2k + 1 in its high.
    let runs = w[16..].as_chunks::<32>().0;
    for (pair, run) in codes.as_chunks_mut::<2>().0.iter_mut().zip(runs) {
        let packed = bytes(run);
        pair[0] = _mm256_and_si256(packed, mask);
        pair[1] = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), mask);
    }
    let mut factors = [mask; 8];
    for (factor, scale) in factors.iter_mut().zip(scales) {
        *factor = _mm256_set1_epi16(i16::from(scale));
    }
    Q4Block {
        codes,
        scales: factors,
        mins: widen(&mins),
        d: half(w),
        dmin: half(&w[2..]),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn q4_apply(block: &Q4Block, a: &Q8) -> f32 {
    let mut sum = _mm256_setzero_si256();
    for g in 0..8 {
        // At most 2 * 15 * 128 in magnitude per 16-bit lane.
        let products = _mm256_maddubs_epi16(block.codes[g], codes(a, g));
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(products, block.scales[g]));
    }
    let offset = add_lanes(_mm_madd_epi16(block.mins, sums(&a.sums)));
    let weighted = add_wide_lanes(sum);
    a.d * (block.d * weighted as f32 - block.dmin * offset as f32)
}

#[target_feature(enable = "avx2")]
fn q4_row(row: &[u8], x: &[Q8]) -> f32 {
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<144>().0.iter().zip(x) {
        total += q4_apply(&q4_block(w), a);
    }
    total
}

#[target_feature(enable = "avx2")]
fn q4_rows(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    out.fill(0.0);
    for (b, w) in row.as_chunks::<144>().0.iter().enumerate() {
        let block = q4_block(w);
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            *total += q4_apply(&block, &x[b]);
        }
    }
}

/// Signed Q6_K codes of one superblock, two groups per vector, with the
/// scale of each group repeated over its half.
struct Q6Block {
    codes: [__m256i; 8],
    scales: [__m256i; 8],
    d: f32,
}

#[inline]
#[target_feature(enable = "avx2")]
fn q6_block(w: &[u8; 210]) -> Q6Block {
    let nibble = _mm256_set1_epi8(15);
    let two = _mm256_set1_epi8(3);
    let bias = _mm256_set1_epi8(32);
    let low = w[..128].as_chunks::<32>().0;
    let high = w[128..192].as_chunks::<32>().0;
    let mut codes = [bias; 8];
    for (h, out) in codes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let (l0, l1) = (bytes(&low[2 * h]), bytes(&low[2 * h + 1]));
        let top = bytes(&high[h]);
        // Four low bits from one plane, two high bits from the other.
        let parts = [
            (l0, top),
            (l1, _mm256_srli_epi16::<2>(top)),
            (_mm256_srli_epi16::<4>(l0), _mm256_srli_epi16::<4>(top)),
            (_mm256_srli_epi16::<4>(l1), _mm256_srli_epi16::<6>(top)),
        ];
        for (code, (low, high)) in out.iter_mut().zip(parts) {
            let high = _mm256_slli_epi16::<4>(_mm256_and_si256(high, two));
            let value = _mm256_or_si256(_mm256_and_si256(low, nibble), high);
            *code = _mm256_sub_epi8(value, bias);
        }
    }
    let mut scales = [bias; 8];
    for (scale, pair) in scales.iter_mut().zip(w[192..208].as_chunks::<2>().0) {
        let [first, second] = pair.map(|s| i16::from(s as i8));
        *scale = _mm256_set_m128i(_mm_set1_epi16(second), _mm_set1_epi16(first));
    }
    Q6Block {
        codes,
        scales,
        d: half(&w[208..]),
    }
}

#[inline]
#[target_feature(enable = "avx2")]
fn q6_apply(block: &Q6Block, a: &Q8) -> f32 {
    let mut sum = _mm256_setzero_si256();
    for k in 0..8 {
        // The first factor must be unsigned, so the activation's sign moves
        // to the weight. The other way round, -128 would lose its sign.
        let a = codes(a, k);
        let signed = _mm256_sign_epi8(block.codes[k], a);
        // At most 2 * 128 * 32 in magnitude per 16-bit lane.
        let products = _mm256_maddubs_epi16(_mm256_abs_epi8(a), signed);
        sum = _mm256_add_epi32(sum, _mm256_madd_epi16(products, block.scales[k]));
    }
    (a.d * block.d) * add_wide_lanes(sum) as f32
}

#[target_feature(enable = "avx2")]
fn q6_row(row: &[u8], x: &[Q8]) -> f32 {
    let mut total = 0.0;
    for (w, a) in row.as_chunks::<210>().0.iter().zip(x) {
        total += q6_apply(&q6_block(w), a);
    }
    total
}

#[target_feature(enable = "avx2")]
fn q6_rows(row: &[u8], xs: &[Vec<Q8>], out: &mut [f32]) {
    out.fill(0.0);
    for (b, w) in row.as_chunks::<210>().0.iter().enumerate() {
        let block = q6_block(w);
        for (x, total) in xs.iter().zip(out.iter_mut()) {
            *total += q6_apply(&block, &x[b]);
        }
    }
}

/// The portable encoder compiled for AVX2, where rounding is one
/// instruction instead of a library call per value.
#[target_feature(enable = "avx2")]
fn encode_wide(input: &[f32]) -> Vec<Q8> {
    encode_blocks(input)
}

/// The AVX2 kernels for Q4_K if `q4_k`, else Q6_K, when this CPU has AVX2.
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
    is_x86_feature_detected!("avx2").then_some(kernels)
}

/// The activation encoder, when this CPU has AVX2.
pub(super) fn encode() -> Option<Encode> {
    is_x86_feature_detected!("avx2").then_some(encode_avx2)
}

// SAFETY (all five wrappers): they are private, and `kernels` and `encode`
// hand them out only after detecting AVX2.

fn encode_avx2(input: &[f32]) -> Vec<Q8> {
    unsafe { encode_wide(input) }
}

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
/// the second's.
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

//! The loops of `fused` compiled for AVX2 and FMA. `unsafe` is needed only
//! to call functions with `#[target_feature]` from code that lacks those
//! features. The three public functions are the only ways out of this
//! module, and return the safe wrappers only on a CPU that has both.
#![expect(unsafe_code)]

use super::{add_scaled_lanes, dot_lanes, weighted_sum_lanes};

type Dot = fn(&[f32], &[f32]) -> f32;
type AddScaled = fn(&mut [f32], f32, &[f32]);
type WeightedSum = fn(&mut [f32], &[f32], &[f32], usize);

#[inline]
fn detected() -> bool {
    is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
}

#[inline]
pub(super) fn dot() -> Option<Dot> {
    // SAFETY: handed out only after detecting the features.
    detected().then_some(|a, b| unsafe { dot_wide(a, b) })
}

#[inline]
pub(super) fn add_scaled() -> Option<AddScaled> {
    // SAFETY: handed out only after detecting the features.
    detected().then_some(|out, factor, x| unsafe { add_scaled_wide(out, factor, x) })
}

#[inline]
pub(super) fn weighted_sum() -> Option<WeightedSum> {
    // SAFETY: handed out only after detecting the features.
    detected().then_some(|out, w, rows, stride| unsafe { weighted_sum_wide(out, w, rows, stride) })
}

#[target_feature(enable = "avx2,fma")]
fn dot_wide(a: &[f32], b: &[f32]) -> f32 {
    dot_lanes(a, b)
}

#[target_feature(enable = "avx2,fma")]
fn add_scaled_wide(out: &mut [f32], factor: f32, x: &[f32]) {
    add_scaled_lanes(out, factor, x);
}

#[target_feature(enable = "avx2,fma")]
fn weighted_sum_wide(out: &mut [f32], weights: &[f32], rows: &[f32], stride: usize) {
    weighted_sum_lanes(out, weights, rows, stride);
}

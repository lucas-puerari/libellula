//! F32 loops built on fused multiply-add, for attention and other work on
//! activations. Arm64 always has the instruction. The x86-64 baseline does
//! not, and calls a library function for every element, so there the same
//! loops are also compiled for AVX2 and FMA and chosen at run time. A fused
//! multiply-add rounds once by definition, so both give identical results.
#[cfg(target_arch = "x86_64")]
mod avx2;

/// The dot product of the common prefix of `a` and `b`.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    return avx2::dot().unwrap_or(dot_lanes)(a, b);
    #[cfg(not(target_arch = "x86_64"))]
    dot_lanes(a, b)
}

/// Add `factor * x` to `out`, element by element.
#[inline]
pub fn add_scaled(out: &mut [f32], factor: f32, x: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    return avx2::add_scaled().unwrap_or(add_scaled_lanes)(out, factor, x);
    #[cfg(not(target_arch = "x86_64"))]
    add_scaled_lanes(out, factor, x)
}

/// Set `out` to the sum of the rows of `rows`, each times its weight. Rows
/// start every `stride` elements and only their first `out.len()` count.
#[inline]
pub fn weighted_sum(out: &mut [f32], weights: &[f32], rows: &[f32], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    return avx2::weighted_sum().unwrap_or(weighted_sum_lanes)(out, weights, rows, stride);
    #[cfg(not(target_arch = "x86_64"))]
    weighted_sum_lanes(out, weights, rows, stride)
}

/// Sixteen independent lanes keep the products vectorized. A fixed
/// pairwise tree then combines the lanes in four vector steps.
#[inline(always)]
fn dot_lanes(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 16];
    let (x, y) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (u, v) in x.0.iter().zip(y.0) {
        for i in 0..16 {
            lanes[i] = u[i].mul_add(v[i], lanes[i]);
        }
    }
    let mut width = 8;
    while width > 0 {
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
        width /= 2;
    }
    let tail: f32 = x.1.iter().zip(y.1).map(|(u, v)| u * v).sum();
    lanes[0] + tail
}

#[inline(always)]
fn add_scaled_lanes(out: &mut [f32], factor: f32, x: &[f32]) {
    for (o, &v) in out.iter_mut().zip(x) {
        *o = factor.mul_add(v, *o);
    }
}

/// Works on 32 channels at a time so the running sums stay in registers.
#[inline(always)]
fn weighted_sum_lanes(out: &mut [f32], weights: &[f32], rows: &[f32], stride: usize) {
    for (piece, sums) in out.chunks_mut(32).enumerate() {
        let mut local = [0.0_f32; 32];
        for (t, &weight) in weights.iter().enumerate() {
            let start = t * stride + piece * 32;
            for (acc, &x) in local.iter_mut().zip(&rows[start..start + sums.len()]) {
                *acc = weight.mul_add(x, *acc);
            }
        }
        sums.copy_from_slice(&local[..sums.len()]);
    }
}

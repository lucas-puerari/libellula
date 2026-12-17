//! RMS normalization of a vector or of each head.

/// Root-mean-square normalization with one learned multiplier per channel.
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    assert!(!x.is_empty() && x.len() == weight.len());
    assert!(eps.is_finite() && eps > 0.0);
    let inv = inverse_rms(x, eps);
    x.iter().zip(weight).map(|(&v, &w)| v * inv * w).collect()
}

pub(crate) fn rms_norm_heads(values: &mut [f32], weight: &[f32], eps: f32) {
    for head in values.chunks_exact_mut(weight.len()) {
        let inv = inverse_rms(head, eps);
        for (v, &w) in head.iter_mut().zip(weight) {
            *v = *v * inv * w;
        }
    }
}

fn inverse_rms(x: &[f32], eps: f32) -> f32 {
    // Widen before squaring so a large finite input cannot overflow the sum.
    let squares = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
    (squares / x.len() as f64 + f64::from(eps)).sqrt().recip() as f32
}

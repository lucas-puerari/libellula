//! The feed-forward block's activation and its routing to experts.

/// Logistic function.
pub(crate) fn sigmoid(x: f32) -> f32 {
    (1.0 + (-x).exp()).recip()
}

/// Sigmoid linear unit.
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Replace the gate projection with SiLU(gate) times the up projection.
pub fn swiglu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    for (v, &u) in gate.iter_mut().zip(up) {
        let t = (-v.abs()).exp();
        let numerator = if *v < 0.0 { *v * t } else { *v };
        *v = numerator / (1.0 + t) * u;
    }
}

/// Mixture-of-experts gating: softmax over all experts, the `used` most
/// probable in descending order (ties to the lower index), renormalized
/// to sum to one.
pub fn route(logits: &[f32], used: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
    order.truncate(used);
    let chosen: f32 = order.iter().map(|&e| probs[e] / total).sum();
    order
        .into_iter()
        .map(|e| (e, probs[e] / total / chosen))
        .collect()
}

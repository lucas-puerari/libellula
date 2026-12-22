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

/// Replace the gate projection with GELU(gate) times the up projection.
/// This is the tanh approximation: `(1 + tanh(y)) / 2` is `sigmoid(2y)`.
pub fn gelu_glu(gate: &mut [f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len());
    let root = std::f32::consts::FRAC_2_PI.sqrt();
    for (v, &u) in gate.iter_mut().zip(up) {
        let x = *v;
        *v = x * sigmoid(2.0 * root * (x + 0.044_715 * x * x * x)) * u;
    }
}

/// The `used` highest scores in descending order, ties to the lower index.
fn top(scores: &[f32], used: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    order.truncate(used);
    order
}

/// Mixture-of-experts gating with a sigmoid per expert. The bias moves the
/// choice of the `used` experts, not their weights, which sum to one.
pub fn route_sigmoid(logits: &[f32], bias: &[f32], used: usize) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let scores: Vec<f32> = probs.iter().zip(bias).map(|(p, b)| p + b).collect();
    let order = top(&scores, used);
    // llama.cpp's lower bound, the smallest normal F16.
    let chosen = order
        .iter()
        .map(|&e| probs[e])
        .sum::<f32>()
        .max(6.103_515_6e-5);
    order.into_iter().map(|e| (e, probs[e] / chosen)).collect()
}

/// Mixture-of-experts gating: softmax over all experts, the `used` most
/// probable in descending order (ties to the lower index), renormalized
/// to sum to one.
pub fn route(logits: &[f32], used: usize) -> Vec<(usize, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let probs: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let total: f32 = probs.iter().sum();
    let order = top(&probs, used);
    let chosen: f32 = order.iter().map(|&e| probs[e] / total).sum();
    order
        .into_iter()
        .map(|e| (e, probs[e] / total / chosen))
        .collect()
}

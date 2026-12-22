use libellula_inference::math::{KvCache, rms_norm, rope, swiglu};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

fn close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (&a, &e) in actual.iter().zip(expected) {
        assert!((a - e).abs() <= 2e-6 * (1.0 + e.abs()), "{a} vs {e}");
    }
}

#[test]
fn normalization_uses_mean_square_epsilon_and_channel_weights() {
    // (3^2 + 4^2) / 2 + 3.5 = 16
    close(&rms_norm(&[3., -4.], &[2., -3.], 3.5), &[1.5, 3.]);
    close(&rms_norm(&[0., 0.], &[1., 5.], 1e-5), &[0., 0.]);
    close(&rms_norm(&[1e25, -1e25], &[1., 2.], 1e-6), &[1., -2.]);
}

#[test]
fn swiglu_applies_silu_to_the_gate_only() {
    let mut gate = [-1000., -1., 0., 1., 1000.];
    swiglu(&mut gate, &[2., 2., 9., -2., 0.5]);
    close(&gate, &[0., -0.53788286, 0., -1.4621172, 500.]);
}

#[test]
fn rotary_pairs_restart_at_each_head_and_apply_magnitude_at_position_zero() {
    let mut data = [1., 2., 3., 4., -1., 0., 2., -3.];
    rope(&mut data, 4, 0, &[FRAC_PI_4, FRAC_PI_2], 0.5);
    close(&data, &[0.5, 1., 1.5, 2., -0.5, 0., 1., -1.5]);
    rope(&mut data, 4, 2, &[FRAC_PI_4, FRAC_PI_2], 2.0);
    close(&data, &[-2., 1., -3., -4., 0., -1., -2., 3.]);
}

#[test]
fn grouped_attention_uses_the_causal_prefix_and_stable_scaled_softmax() {
    let mut cache = KvCache::new(4, 3);
    let query = [1., 0., 0., 1., 1., 0., 0., 1.];
    let a = 2.0 * 3.0_f32.ln();
    let b = 2.0 * 2.0_f32.ln();
    let first = cache.attend(&query, &[2000., 0., 0., a], &[1., 3., 12., 27.], 2, 0.5);
    close(&first, &[1., 3., 1., 3., 12., 27., 12., 27.]);
    // With scale 1/2, score pairs are [1000,1000], [0,ln3],
    // [0,ln2] and [ln3,0]. The second token gets 1/2, 3/4, 2/3, 1/4.
    let second = cache.attend(&query, &[2000., a, b, 0.], &[9., -1., 0., 3.], 2, 0.5);
    close(&second, &[5., 1., 7., 0., 4., 11., 9., 21.]);
    let third = cache.attend(&[0.; 8], &[0.; 4], &[2., 1., 3., -3.], 2, 0.5);
    close(&third, &[4., 1., 4., 1., 5., 9., 5., 9.]);
}

#[test]
#[should_panic(expected = "KV cache full")]
fn rejects_growth_beyond_the_planned_context() {
    let mut cache = KvCache::new(2, 1);
    let data = [1., 2.];
    cache.attend(&data, &data, &data, 2, 1.);
    cache.attend(&data, &data, &data, 2, 1.);
}

#[test]
fn cached_attention_matches_dense_f64_for_multihead_multiquery_and_grouped_queries() {
    // Recompute each causal prefix from scratch with explicit (token,head,channel)
    // indexing. All scores are small enough to exponentiate directly in f64.
    let dim = 8;
    let heads = 4;
    let count = 11;
    let fixture = |n, offset| {
        (0..n)
            .map(|i: usize| (((i * i + 13 * i + offset) % 31) as f32 - 15.) / 16.)
            .collect::<Vec<_>>()
    };
    let queries = fixture(count * heads * dim, 3);
    for kv_heads in [1, 2, 4] {
        let width = kv_heads * dim;
        let keys = fixture(count * width, 7);
        let values = fixture(count * width, 17);
        let mut cache = KvCache::new(width, count);
        let scale = (dim as f32).sqrt().recip();
        for (t, q) in queries.chunks_exact(heads * dim).enumerate() {
            let at = t * width..(t + 1) * width;
            let result = cache.attend(q, &keys[at.clone()], &values[at], dim, scale);
            let mut reference = Vec::new();
            for h in 0..heads {
                let mut weighted = [0.0; 8];
                let mut total = 0.0;
                for token in 0..=t {
                    let col = (token * kv_heads + h * kv_heads / heads) * dim;
                    let score = (0..dim)
                        .map(|j| f64::from(q[h * dim + j]) * f64::from(keys[col + j]))
                        .sum::<f64>();
                    let w = (score / (dim as f64).sqrt()).exp();
                    total += w;
                    for j in 0..dim {
                        weighted[j] += w * f64::from(values[col + j]);
                    }
                }
                reference.extend(weighted.map(|v| (v / total) as f32));
            }
            close(&result, &reference);
        }
    }
}

#[test]
fn chunked_attention_matches_dense_f64_across_many_key_chunks_and_threads() {
    use libellula_cpu::CpuPool;
    use libellula_inference::math::attend_batch;
    let (heads, kv_heads, count) = (4, 2, 150);
    let value = |n: usize, k: usize| ((n * n + 13 * n + k) % 31) as f32 / 16. - 1.;
    // Head width 8 exercises the scalar tail; 32 exercises the vector lanes.
    // Starting at 80 batches 70 positions; starting at 149 is one decode step.
    for (dim, first) in [(8, 80), (32, 80), (8, 149), (32, 149)] {
        let width = kv_heads * dim;
        let mut cache = KvCache::new(width, count);
        assert!(cache.is_empty());
        for t in 0..count {
            let k: Vec<_> = (0..width).map(|j| value(t * width + j, 7)).collect();
            let v: Vec<_> = (0..width).map(|j| value(t * width + j, 17)).collect();
            cache.append(&k, &v);
        }
        assert_eq!(cache.len(), count);
        let queries: Vec<Vec<f32>> = (first..count)
            .map(|t| {
                (0..heads * dim)
                    .map(|j| value(t * 64 + j, 3) / 4.)
                    .collect()
            })
            .collect();
        let scale = (dim as f32).sqrt().recip();
        let scales = vec![scale; queries.len()];
        // The window of 100 splits into key chunks that start mid-cache, and
        // some positions precede its end.
        for window in [None, Some(100), Some(5)] {
            let attend = |pool: Option<&mut CpuPool>, from| {
                attend_batch(
                    pool,
                    &cache,
                    queries.clone(),
                    first,
                    window,
                    dim,
                    scales.clone(),
                    from,
                )
            };
            let sequential = attend(None, 0);
            for threads in [1, 3, 8] {
                let mut pool = CpuPool::new(threads, false).unwrap();
                assert_eq!(attend(Some(&mut pool), 0), sequential);
                assert_eq!(attend(Some(&mut pool), usize::MAX), sequential);
            }
            for (i, (q, got)) in queries.iter().zip(&sequential).enumerate() {
                let visible = first + i + 1;
                let start = visible.saturating_sub(window.unwrap_or(visible));
                let mut reference = Vec::new();
                for h in 0..heads {
                    let kv = h / (heads / kv_heads);
                    let (mut weighted, mut total) = (vec![0.0; dim], 0.0);
                    for t in start..visible {
                        let col = t * width + kv * dim;
                        let score: f64 = (0..dim)
                            .map(|j| f64::from(q[h * dim + j]) * f64::from(value(col + j, 7)))
                            .sum();
                        let w = (score * f64::from(scale)).exp();
                        total += w;
                        for (j, slot) in weighted.iter_mut().enumerate() {
                            *slot += w * f64::from(value(col + j, 17));
                        }
                    }
                    reference.extend(weighted.iter().map(|v| (v / total) as f32));
                }
                close(got, &reference);
                assert_eq!(cache.attend_prefix(q, visible, window, dim, scale), *got);
            }
        }
    }
}

#[test]
fn routing_takes_the_most_probable_experts_and_renormalizes() {
    use libellula_inference::math::route;
    let (a, b) = (3.0_f32.ln(), 1.0);
    // Probabilities 3:1:1:0+ after softmax; ties go to the lower index.
    let chosen = route(&[0., a, -30., 0., a + b - 1.], 3);
    let ids: Vec<_> = chosen.iter().map(|&(e, _)| e).collect();
    assert_eq!(ids, [1, 4, 0]);
    let weights: Vec<_> = chosen.iter().map(|&(_, w)| w).collect();
    close(&weights, &[0.6, 0.6, 0.2].map(|w: f32| w / 1.4));
    assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    assert_eq!(route(&[2., 2.], 1), [(0, 1.0)]);
}

#[test]
fn gelu_gate_matches_the_tanh_approximation() {
    use libellula_inference::math::gelu_glu;
    let inputs = [-40.0_f32, -3.0, -0.5, 0.0, 0.25, 2.0, 40.0];
    let mut gate = inputs;
    gelu_glu(&mut gate, &[2.0; 7]);
    let expected = inputs.map(|x| {
        let x = f64::from(x);
        let y = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
        (x * (1.0 + y.tanh())) as f32
    });
    close(&gate, &expected);
}

#[test]
fn sigmoid_routing_uses_the_bias_to_choose_but_not_to_weigh() {
    use libellula_inference::math::route_sigmoid;
    // Probabilities 0.75, 0.5, 0.25; the bias puts the last one first.
    let logits = [3.0_f32.ln(), 0., -(3.0_f32.ln())];
    let chosen = route_sigmoid(&logits, &[0., 0., 1.], 2);
    assert_eq!([chosen[0].0, chosen[1].0], [2, 0]);
    close(&[chosen[0].1, chosen[1].1], &[0.25, 0.75]);
    // Ties go to the lower index, and tiny probabilities do not divide by zero.
    assert_eq!(route_sigmoid(&[0., 0.], &[0., 0.], 1), [(0, 1.0)]);
    assert_eq!(route_sigmoid(&[-200.], &[0.], 1), [(0, 0.0)]);
}

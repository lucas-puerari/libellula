use libellula_cpu::{add_scaled, dot, weighted_sum};

fn values(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let next = |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    (0..len).map(next).collect()
}

/// Every loop must round like one fused multiply-add per element, whichever
/// instructions run it. Lengths cover whole vectors and every tail.
#[test]
fn fused_loops_match_one_element_at_a_time_bit_for_bit() {
    // CI sets LIBELLULA_REQUIRE_AVX2 where the vector versions must run.
    #[cfg(target_arch = "x86_64")]
    if std::env::var_os("LIBELLULA_REQUIRE_AVX2").is_some() {
        assert!(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma"));
    }
    for len in 1..100 {
        let (a, b) = (values(len, 1), values(len, 2));
        let whole = len / 16 * 16;
        let mut lanes = [0.0_f32; 16];
        for i in 0..whole {
            lanes[i % 16] = a[i].mul_add(b[i], lanes[i % 16]);
        }
        for width in [8, 4, 2, 1] {
            for i in 0..width {
                lanes[i] += lanes[i + width];
            }
        }
        let tail: f32 = (whole..len).map(|i| a[i] * b[i]).sum();
        assert_eq!(dot(&a, &b).to_bits(), (lanes[0] + tail).to_bits());

        let mut sum = b.clone();
        add_scaled(&mut sum, 0.3, &a);
        for i in 0..len {
            assert_eq!(sum[i].to_bits(), 0.3_f32.mul_add(a[i], b[i]).to_bits());
        }

        // Rows are longer than the output and the last one is cut short.
        let (stride, weights) = (len + 3, values(5, 3));
        let rows = values(4 * stride + len, 4);
        let mut out = vec![9.0; len];
        weighted_sum(&mut out, &weights, &rows, stride);
        for (i, o) in out.iter().enumerate() {
            let expected = weights
                .iter()
                .enumerate()
                .fold(0.0_f32, |acc, (t, w)| w.mul_add(rows[t * stride + i], acc));
            assert_eq!(o.to_bits(), expected.to_bits());
        }
    }
}

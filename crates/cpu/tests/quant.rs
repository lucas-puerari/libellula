use libellula_core::{Matrix, WeightFormat::*};
use libellula_cpu::{
    ComputeError, Kernel, matvec, matvec_affine4, matvec_affine4_with_kernel, matvec_with_kernel,
};
use std::io::ErrorKind;

fn bf16(value: f32) -> [u8; 2] {
    let [0, 0, a, b] = value.to_le_bytes() else {
        panic!("expected exactly representable BF16")
    };
    [a, b]
}

#[test]
fn affine_readers_stop_at_the_last_group_for_every_block_height() {
    for group_size in [32, 64, 128] {
        let cols = group_size * 3;
        let rows = 7;
        let input: Vec<_> = (0..cols).map(|i| (i % 21) as f32 * 0.125 - 1.0).collect();
        let mut weights = vec![];
        let mut scales = vec![];
        let mut biases = vec![];
        let mut expected = vec![];
        for r in 0..rows {
            let mut sum = 0.0;
            for (c, &x) in input.iter().enumerate() {
                let code = ((c * 7 + r * 3) % 16) as u8;
                let scale = (r as f32 - 2.0) * 0.25;
                let bias = (c / group_size) as f32 - 1.5;
                sum += (f32::from(code) * scale + bias) * x;
                if c % group_size == 0 {
                    scales.extend(bf16(scale));
                    biases.extend(bf16(bias));
                }
                if c % 2 == 0 {
                    weights.push(code);
                } else {
                    *weights.last_mut().unwrap() |= code << 4;
                }
            }
            expected.push(sum);
        }
        weights.push(77);
        scales.push(88);
        biases.push(99);
        for height in 1..=rows {
            let budget = 4 * (rows + cols) + height * (cols / 2 + 12);
            let plan = Matrix::new(rows, cols)
                .unwrap()
                .plan_for(Affine4Bf16 { group_size }, budget)
                .unwrap();
            let (mut w, mut s, mut b) = (weights.as_slice(), scales.as_slice(), biases.as_slice());
            assert_eq!(
                matvec_affine4(plan, &mut w, &mut s, &mut b, &input).unwrap(),
                expected
            );
            assert_eq!((w, s, b), (&[77][..], &[88][..], &[99][..]));
        }
    }
}

#[test]
fn rejects_wrong_streams_and_short_reads() {
    let shape = Matrix::new(1, 32).unwrap();
    let plan = shape
        .plan_for(Affine4Bf16 { group_size: 32 }, 1024)
        .unwrap();
    let x = [1.0; 32];
    let bytes = [0; 16];
    assert!(matches!(
        matvec(plan, &bytes[..], &x),
        Err(ComputeError::Layout(_))
    ));
    assert!(matches!(
        matvec_affine4(
            shape.plan(1024).unwrap(),
            &mut &bytes[..],
            &mut &bytes[..],
            &mut &bytes[..],
            &x
        ),
        Err(ComputeError::Layout(_))
    ));
    for (n, s, b) in [(15, 2, 2), (16, 1, 2), (16, 2, 1)] {
        assert!(
            matches!(matvec_affine4(plan,&mut &bytes[..n],&mut &bytes[..s],&mut &bytes[..b],&x),
            Err(ComputeError::Read(e)) if e.kind()==ErrorKind::UnexpectedEof)
        );
    }
}

#[test]
fn q4_0_uses_signed_offsets_split_halves_and_binary16_scales() {
    let mut row = vec![];
    for scale in [0x3800_u16, 0xbc00] {
        row.extend(scale.to_le_bytes());
        row.extend((0..16).map(|i| i | ((15 - i) << 4)));
    }
    let plan = Matrix::new(1, 64).unwrap().plan_for(Q4_0, 296).unwrap();
    for i in 0..64 {
        let mut input = [0.0; 64];
        input[i] = 1.0;
        let code = if i % 32 < 16 { i % 16 } else { 15 - i % 16 };
        let expected = (code as f32 - 8.0) * if i < 32 { 0.5 } else { -1.0 };
        assert_eq!(matvec(plan, &row[..], &input).unwrap(), [expected]);
    }
    let mut subnormal = [0x99; 18];
    subnormal[..2].copy_from_slice(&1u16.to_le_bytes());
    let plan = Matrix::new(1, 32).unwrap().plan_for(Q4_0, 150).unwrap();
    assert_eq!(
        matvec(plan, &subnormal[..], &[1.; 32]).unwrap(),
        [2f32.powi(-19)]
    );
    subnormal[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(matvec(plan, &subnormal[..], &[1.; 32]).unwrap()[0].is_infinite());
}

#[test]
fn q4_k_decodes_all_six_bit_factors_across_rows_and_superblocks() {
    let mut packed = vec![];
    let input: Vec<_> = (0..512).map(|i| (i % 13) as f32 - 6.0).collect();
    let mut expected = vec![];
    for r in 0..5 {
        let mut sum = 0.0;
        for block in 0..2 {
            packed.extend([0, 0x38, 0, 0x34]); // d=0.5 and dmin=0.25
            let mut factors = [0u8; 12];
            let mut codes = [0u8; 128];
            for g in 0..8 {
                let scale = ((g * 17 + block * 5 + r) % 64) as u8;
                let min = ((63 - g * 9 + r * 11) % 64) as u8;
                if g < 4 {
                    factors[g] |= scale;
                    factors[g + 4] |= min;
                } else {
                    factors[g - 4] |= (scale >> 4) << 6;
                    factors[g] |= (min >> 4) << 6;
                    factors[g + 4] = (min << 4) | (scale & 15);
                }
                for j in 0..32 {
                    let q = ((g + 3 * j + r + block) % 16) as u8;
                    codes[g / 2 * 32 + j] |= q << ((g % 2) * 4);
                    let weight = 0.5 * f32::from(scale) * f32::from(q) - 0.25 * f32::from(min);
                    sum += weight * input[block * 256 + g * 32 + j];
                }
            }
            packed.extend(factors);
            packed.extend(codes);
        }
        expected.push(sum);
    }
    let plan = Matrix::new(5, 512)
        .unwrap()
        .plan_for(Q4K, 4 * 517 + 2 * 288)
        .unwrap();
    for kernel in [Kernel::Scalar, Kernel::Auto] {
        assert_eq!(
            matvec_with_kernel(plan, &packed[..], &input, kernel).unwrap(),
            expected
        );
    }
}

#[test]
fn q4_k_reductions_match_f64_with_non_integral_inputs_and_partial_blocks() {
    let mut state = 0x54f0_da17_u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 8
    };
    for blocks in [1, 3, 12, 31] {
        let cols = blocks * 256;
        let rows = 7;
        let input: Vec<_> = (0..cols)
            .map(|_| next() as f32 / 8_388_608.0 - 1.0)
            .collect();
        let mut packed = Vec::new();
        let mut expected = Vec::new();
        for _ in 0..rows {
            let mut sum = 0.0_f64;
            for xs in input.as_chunks::<256>().0 {
                // All groups use d = 2^-10, dmin = 2^-7. Encode random
                // six-bit factors separately from the reference calculation.
                packed.extend([0, 0x14, 0, 0x20]);
                let scales: [u8; 8] = std::array::from_fn(|_| (next() % 64) as u8);
                let mins: [u8; 8] = std::array::from_fn(|_| (next() % 64) as u8);
                for factors in [scales, mins] {
                    packed.extend((0..4).map(|i| factors[i] | (factors[i + 4] >> 4) << 6));
                }
                packed.extend((4..8).map(|i| (scales[i] & 15) | (mins[i] << 4)));
                let codes: [u8; 256] = std::array::from_fn(|_| (next() % 16) as u8);
                for pair in codes.as_chunks::<64>().0 {
                    packed.extend((0..32).map(|i| pair[i] | (pair[i + 32] << 4)));
                }
                for (i, &x) in xs.iter().enumerate() {
                    let weight = f64::from(scales[i / 32]) * f64::from(codes[i]) / 1024.0
                        - f64::from(mins[i / 32]) / 128.0;
                    sum += weight * f64::from(x);
                }
            }
            expected.push(sum);
        }
        let matrix = Matrix::new(rows, cols).unwrap();
        for height in [1, 3, rows] {
            let plan = matrix
                .plan_for(Q4K, 4 * (rows + cols) + height * blocks * 144)
                .unwrap();
            let auto = matvec(plan, &packed[..], &input).unwrap();
            let scalar = matvec_with_kernel(plan, &packed[..], &input, Kernel::Scalar).unwrap();
            for values in [auto, scalar] {
                assert_eq!(values.len(), rows);
                for (&value, &reference) in values.iter().zip(&expected) {
                    assert!(
                        (f64::from(value) - reference).abs() <= 1e-4 + 1e-5 * reference.abs(),
                        "{value} vs {reference} with {cols} columns"
                    );
                }
            }
        }
    }
}

#[test]
fn q4_k_default_and_reference_preserve_their_reduction_orders() {
    // All weights are 1. Adding half an ulp to 1 rounds back to 1 in
    // scalar order. The lane reduction cancels indices 0 and 8 first.
    let mut block = [0x11_u8; 144];
    block[..4].copy_from_slice(&[0, 0x3c, 0, 0]);
    block[4..8].fill(1);
    block[8..12].fill(0);
    block[12..16].fill(1);
    let mut x = [0.0; 256];
    x[0] = 1.0;
    x[1] = f32::EPSILON / 2.0;
    x[8] = -1.0;
    let plan = Matrix::new(1, 256).unwrap().plan_for(Q4K, 2048).unwrap();
    assert_eq!(
        matvec_with_kernel(plan, &block[..], &x, Kernel::Scalar).unwrap(),
        [0.0]
    );
    assert_eq!(
        matvec_with_kernel(plan, &block[..], &x, Kernel::Auto).unwrap(),
        [x[1]]
    );
    assert_eq!(matvec(plan, &block[..], &x).unwrap(), [x[1]]);
}

#[test]
fn q4_0_and_affine_select_distinct_reductions_across_blocks() {
    // All weights are one. In scalar order the first block rounds to one.
    // In lane order the first and last nonzero entries cancel in lane zero.
    let mut x = [0.0; 64];
    x[0] = 1.0;
    x[32] = -1.0;
    let tiny = f32::EPSILON / 2.0;
    let matrix = Matrix::new(1, x.len()).unwrap();
    let plan = matrix.plan_for(Q4_0, 512).unwrap();
    let mut block = [0x99_u8; 18];
    block[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
    let codes = block.repeat(2);
    x[1] = tiny;
    assert_eq!(
        matvec_with_kernel(plan, &codes[..], &x, Kernel::Scalar).unwrap(),
        [0.0]
    );
    assert_eq!(matvec(plan, &codes[..], &x).unwrap(), [tiny]);

    x.swap(1, 2);
    let plan = matrix
        .plan_for(Affine4Bf16 { group_size: 32 }, 512)
        .unwrap();
    let scales = bf16(1.0).repeat(2);
    for (kernel, expected) in [(Kernel::Scalar, 0.0), (Kernel::Auto, tiny)] {
        let y = matvec_affine4_with_kernel(
            plan,
            &mut &[0x11; 32][..],
            &mut scales.as_slice(),
            &mut &[0; 4][..],
            &x,
            kernel,
        )
        .unwrap();
        assert_eq!(y, [expected]);
    }
}

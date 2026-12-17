use libellula_core::{Factor, Matrix, Offsets, PlanError};

#[test]
fn rejects_empty_and_unrepresentable_shapes() {
    for (rows, cols) in [(0, 1), (3, 0)] {
        assert_eq!(Matrix::new(rows, cols).unwrap_err(), PlanError::Empty);
    }
    for (rows, cols) in [(usize::MAX, 2), (1, usize::MAX)] {
        assert_eq!(Matrix::new(rows, cols).unwrap_err(), PlanError::Overflow);
    }
    for cols in [usize::MAX / 4, usize::MAX / 8 + 1] {
        let large = Matrix::new(1, cols).unwrap();
        assert_eq!(large.plan(usize::MAX).unwrap_err(), PlanError::Overflow);
    }
}

#[test]
fn requires_room_for_both_vectors_and_one_full_row() {
    let matrix = Matrix::new(5, 3).unwrap();
    assert_eq!(matrix.bytes(), 60);
    assert_eq!(
        matrix.plan(43).unwrap_err(),
        PlanError::Budget { required: 44 }
    );
    let plan = matrix.plan(44).unwrap();
    assert_eq!(plan.block_rows(), 1);
    assert_eq!(plan.blocks(), 5);
    assert_eq!(plan.peak_bytes(), 44);
}

#[test]
fn rounds_down_and_caps_the_buffer_at_the_matrix_size() {
    let matrix = Matrix::new(5, 3).unwrap();
    for (budget, rows, blocks, peak) in [(67, 2, 3, 56), (92, 5, 1, 92), (usize::MAX, 5, 1, 92)] {
        let plan = matrix.plan(budget).unwrap();
        assert_eq!(plan.matrix().rows(), 5);
        assert_eq!(plan.matrix().cols(), 3);
        assert_eq!(plan.block_rows(), rows);
        assert_eq!(plan.blocks(), blocks);
        assert_eq!(plan.peak_bytes(), peak);
        assert!(plan.peak_bytes() <= budget);
    }
}

#[test]
fn plans_with_encoded_row_sizes_including_all_scale_and_bias_bytes() {
    use libellula_core::WeightFormat::*;
    let matrix = Matrix::new(7, 512).unwrap();
    let vectors = 4 * (7 + 512);
    for (format, stride) in [
        (F32, 2048),
        (Q4_0, 288),
        (Q4K, 288),
        (Affine4Bf16 { group_size: 32 }, 320),
        (Affine4Bf16 { group_size: 64 }, 288),
        (Affine4Bf16 { group_size: 128 }, 272),
        (
            Affine {
                bits: 4,
                group: 64,
                factors: Factor::Bf16,
                offsets: Offsets::Biases,
            },
            288,
        ),
        (
            Affine {
                bits: 4,
                group: 32,
                factors: Factor::F32,
                offsets: Offsets::Biases,
            },
            384,
        ),
        (
            Affine {
                bits: 8,
                group: 32,
                factors: Factor::F16,
                offsets: Offsets::Biases,
            },
            576,
        ),
        (
            Affine {
                bits: 8,
                group: 128,
                factors: Factor::F32,
                offsets: Offsets::Biases,
            },
            544,
        ),
        (
            Affine {
                bits: 4,
                group: 128,
                factors: Factor::F32,
                offsets: Offsets::ZeroPoints,
            },
            274,
        ),
        (
            Affine {
                bits: 8,
                group: 32,
                factors: Factor::F32,
                offsets: Offsets::ZeroPoints,
            },
            592,
        ),
    ] {
        assert_eq!(
            matrix.plan_for(format, vectors + stride - 1).unwrap_err(),
            PlanError::Budget {
                required: vectors + stride
            }
        );
        let plan = matrix.plan_for(format, vectors + stride * 3 - 1).unwrap();
        assert_eq!(plan.format(), format);
        assert_eq!(plan.row_bytes(), stride);
        assert_eq!(plan.weight_bytes(), stride * 7);
        assert_eq!(plan.peak_bytes(), vectors + 2 * stride);
        assert_eq!(plan.block_rows(), 2);
        assert_eq!(plan.blocks(), 4);
    }
}

#[test]
fn rejects_partial_groups_and_unsupported_group_sizes() {
    use libellula_core::WeightFormat::*;
    for (cols, format) in [
        (31, Q4_0),
        (128, Q4K),
        (96, Affine4Bf16 { group_size: 64 }),
        (128, Affine4Bf16 { group_size: 0 }),
        (128, Affine4Bf16 { group_size: 16 }),
        (
            96,
            Affine {
                bits: 4,
                group: 64,
                factors: Factor::Bf16,
                offsets: Offsets::Biases,
            },
        ),
        (
            128,
            Affine {
                bits: 3,
                group: 64,
                factors: Factor::Bf16,
                offsets: Offsets::Biases,
            },
        ),
        (
            128,
            Affine {
                bits: 8,
                group: 16,
                factors: Factor::F32,
                offsets: Offsets::Biases,
            },
        ),
    ] {
        assert_eq!(
            Matrix::new(3, cols)
                .unwrap()
                .plan_for(format, 4096)
                .unwrap_err(),
            PlanError::Layout { format, cols }
        );
    }
}

#[test]
fn pads_packed_zero_points_to_a_whole_byte() {
    let format = libellula_core::WeightFormat::Affine {
        bits: 4,
        group: 128,
        factors: Factor::F16,
        offsets: Offsets::ZeroPoints,
    };
    // Three groups: 192 code bytes, three scales and two zero-point bytes.
    assert_eq!(format.row_bytes(384), Ok(192 + 6 + 2));
    assert!(format.row_bytes(0).is_err());
}

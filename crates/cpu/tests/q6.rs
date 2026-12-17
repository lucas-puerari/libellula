use libellula_core::{Matrix, PlanError, WeightFormat};
use libellula_cpu::{ComputeError, Kernel, decode_row, matvec_profiled, matvec_with_kernel};
use std::io::Cursor;

// Pack from the logical order of the four interleaved codes, independently
// of the per-group addressing used by the decoder.
fn q6_block(seed: usize, negative: bool) -> ([u8; 210], Vec<f32>) {
    let mut block = [0; 210];
    let codes: [u8; 256] = std::array::from_fn(|i| ((i * 13 + seed + i / 32 * 7) % 64) as u8);
    for half in 0..2 {
        for lane in 0..32 {
            let start = 128 * half + lane;
            let [a, b, c, d] = [0, 32, 64, 96].map(|i| codes[start + i]);
            let p = half * 64 + lane;
            block[p] = (a & 15) | (c << 4);
            block[p + 32] = (b & 15) | (d << 4);
            block[128 + half * 32 + lane] =
                (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
        }
    }
    let scales: [i8; 16] = [
        -128, 127, 0, 4, -2, 1, -8, 63, 12, 3, 5, -63, -32, 17, -1, 21,
    ];
    block[192..208].copy_from_slice(&scales.map(|s| s as u8));
    let (bits, factor) = if negative {
        (0xb000_u16, -0.125)
    } else {
        (0x3400_u16, 0.25)
    };
    block[208..].copy_from_slice(&bits.to_le_bytes());
    let expected = codes
        .into_iter()
        .enumerate()
        .map(|(i, code)| factor * f32::from(scales[i / 16]) * (f32::from(code) - 32.0))
        .collect();
    (block, expected)
}

#[test]
fn q6_k_streams_signed_groups_and_superblocks() {
    let format = WeightFormat::Q6K;
    let input: Vec<_> = (0..512).map(|i| (i % 7) as f32 - 3.0).collect();
    let mut data = vec![];
    let mut expected = vec![];
    for seed in 0..7 {
        let mut row = vec![];
        let mut weights = vec![];
        for part in 0..2 {
            let (block, values) = q6_block(3 * seed + part, part == 1);
            row.extend(block);
            weights.extend(values);
        }
        let mut decoded = [0.; 512];
        decode_row(format, &row, &mut decoded).unwrap();
        assert_eq!(decoded.as_slice(), weights.as_slice());
        expected.push(weights.iter().zip(&input).map(|(w, x)| w * x).sum::<f32>());
        data.extend(row);
    }
    data.extend([0xcc; 4]);
    let budget = 4 * (7 + 512) + 4 * 420;
    let plan = Matrix::new(7, 512)
        .unwrap()
        .plan_for(format, budget)
        .unwrap();
    assert_eq!(plan.row_bytes(), 420);
    assert_eq!(plan.peak_bytes(), budget);
    let (result, timing) =
        matvec_profiled(plan, &mut [&mut data.as_slice()], &input, Kernel::Auto).unwrap();
    assert_eq!(result, expected);
    assert!(timing.overlap.is_zero());
    for p in [plan, plan.with_prefetch()] {
        for k in [Kernel::Auto, Kernel::Scalar] {
            let mut reader = Cursor::new(&data);
            assert_eq!(
                matvec_with_kernel(p, &mut reader, &input, k).unwrap(),
                expected
            );
            assert_eq!(reader.position(), 7 * 420);
        }
    }
}

#[test]
fn decodes_single_stream_embedding_formats_in_column_order() {
    let floats = [-1.25_f32, 0., 0.5, 3.0];
    let mut decoded = [0.; 4];
    let bytes: Vec<_> = floats.into_iter().flat_map(f32::to_le_bytes).collect();
    decode_row(WeightFormat::F32, &bytes, &mut decoded).unwrap();
    assert_eq!(decoded, floats);
    for (format, cols, width) in [(WeightFormat::Q4_0, 32, 18), (WeightFormat::Q4K, 256, 144)] {
        let mut packed: Vec<_> = (0..2 * width).map(|i| (i * 37 + 11) as u8).collect();
        for part in packed.chunks_exact_mut(width) {
            part[..4].copy_from_slice(&[0, 0x38, 0, 0x34]);
        }
        let mut decoded = vec![0.; cols * 2];
        decode_row(format, &packed, &mut decoded).unwrap();
        let plan = Matrix::new(1, cols * 2)
            .unwrap()
            .plan_for(format, 4096)
            .unwrap();
        let mut input = vec![0.; cols * 2];
        for (i, &w) in decoded.iter().enumerate() {
            input[i] = 1.;
            let result = matvec_with_kernel(plan, &packed[..], &input, Kernel::Scalar).unwrap();
            assert_eq!(result, [w]);
            input[i] = 0.;
        }
    }
}

#[test]
fn rejects_empty_partial_extra_or_multistream_rows_before_writing() {
    use WeightFormat::*;
    for (fmt, len, bytes) in [
        (Q6K, 256, 209),
        (Q6K, 256, 211),
        (Q6K, 255, 210),
        (Q4K, 0, 0),
        (Q4_0, 33, 18),
        (F32, 1, 5),
        (Affine4Bf16 { group_size: 32 }, 32, 20),
    ] {
        let mut dst = vec![42.; len];
        assert!(
            matches!(decode_row(fmt, &vec![0;bytes], &mut dst), Err(ComputeError::Layout(got)) if got == fmt)
        );
        assert_eq!(dst, vec![42.; len]);
    }
    assert_eq!(F32.row_bytes(usize::MAX), Err(PlanError::Overflow));
}

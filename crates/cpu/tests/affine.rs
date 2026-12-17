use libellula_core::{Factor, Matrix, Offsets, WeightFormat};
use libellula_cpu::{CpuPool, IoPolicy, IoScheduler, Kernel, WeightSource, decode_row, matvec};
use std::sync::Arc;

const ROWS: usize = 37;
// Three groups of 128 leave half a byte of zero-point padding at 4 bits.
const COLS: usize = 384;

fn factor_bytes(value: f32, factors: Factor) -> Vec<u8> {
    match factors {
        // Exactly representable values keep the reference independent of rounding.
        Factor::Bf16 => value.to_le_bytes()[2..].to_vec(),
        // Multiples of 1/8 up to 2 have exact binary16 encodings.
        Factor::F16 => {
            let bits = value.to_bits();
            let sign = (bits >> 16) & 0x8000;
            let exponent = ((bits >> 23) & 0xff) as i32;
            let half = if value == 0. {
                sign
            } else {
                sign | (((exponent - 112) as u32) << 10) | ((bits >> 13) & 0x3ff)
            };
            (half as u16).to_le_bytes().to_vec()
        }
        Factor::F32 => value.to_le_bytes().to_vec(),
    }
}

fn pack(codes: &[u8], bits: usize, out: &mut Vec<u8>) {
    if bits == 4 {
        for pair in codes.chunks(2) {
            out.push(pair[0] | pair.get(1).copied().unwrap_or(0) << 4);
        }
    } else {
        out.extend(codes);
    }
}

/// Interleaved rows and their expanded values: biases, zero points or the
/// middle code.
fn fixture(
    bits: usize,
    group: usize,
    factors: Factor,
    offsets: Offsets,
) -> (Vec<u8>, Vec<Vec<f32>>) {
    let mut bytes = Vec::new();
    let mut values = Vec::new();
    for r in 0..ROWS {
        let codes: Vec<u8> = (0..COLS)
            .map(|c| ((r * 31 + c * 7 + c / 5) % (1 << bits)) as u8)
            .collect();
        let groups = COLS / group;
        let scales: Vec<f32> = (0..groups)
            .map(|g| ((r + g) % 5) as f32 * 0.25 - 0.5)
            .collect();
        let biases: Vec<f32> = (0..groups)
            .map(|g| ((r * 3 + g) % 7) as f32 * -0.125)
            .collect();
        let zeros: Vec<u8> = (0..groups)
            .map(|g| ((r * 5 + g * 3) % (1 << bits)) as u8)
            .collect();
        pack(&codes, bits, &mut bytes);
        for v in &scales {
            bytes.extend(factor_bytes(*v, factors));
        }
        match offsets {
            Offsets::ZeroPoints => pack(&zeros, bits, &mut bytes),
            Offsets::Biases => {
                for v in &biases {
                    bytes.extend(factor_bytes(*v, factors));
                }
            }
            Offsets::Midpoint => {}
        }
        values.push(
            codes
                .iter()
                .enumerate()
                .map(|(c, &q)| {
                    let g = c / group;
                    let middle = (1 << (bits - 1)) as f32;
                    match offsets {
                        Offsets::ZeroPoints => scales[g] * (f32::from(q) - f32::from(zeros[g])),
                        Offsets::Biases => scales[g] * f32::from(q) + biases[g],
                        Offsets::Midpoint => scales[g] * (f32::from(q) - middle),
                    }
                })
                .collect(),
        );
    }
    (bytes, values)
}

fn inputs(batch: usize) -> Vec<Vec<f32>> {
    (0..batch)
        .map(|p| {
            (0..COLS)
                .map(|i| ((i * 37 + p * 11) % 199) as f32 / 23. - 4.)
                .collect()
        })
        .collect()
}

fn close(actual: &[f32], expected: &[f64]) {
    for (a, e) in actual.iter().zip(expected) {
        assert!(
            (f64::from(*a) - e).abs() <= 1e-4 * (1. + e.abs()),
            "{a} vs {e}"
        );
    }
}

#[test]
fn every_affine_layout_decodes_and_multiplies_like_its_expanded_rows() {
    let matrix = Matrix::new(ROWS, COLS).unwrap();
    let mut pool = CpuPool::new(3, true).unwrap();
    for bits in [4, 8] {
        for group in [32, 64, 128] {
            for (factors, offsets) in [Factor::Bf16, Factor::F16, Factor::F32]
                .into_iter()
                .flat_map(|f| {
                    [Offsets::Biases, Offsets::ZeroPoints, Offsets::Midpoint].map(|o| (f, o))
                })
            {
                let format = WeightFormat::Affine {
                    bits,
                    group,
                    factors,
                    offsets,
                };
                let (bytes, values) = fixture(bits, group, factors, offsets);
                let stride = format.row_bytes(COLS).unwrap();
                assert_eq!(bytes.len(), ROWS * stride);
                for (row, expected) in bytes.chunks_exact(stride).zip(&values) {
                    let mut decoded = vec![0.; COLS];
                    decode_row(format, row, &mut decoded).unwrap();
                    assert_eq!(&decoded, expected);
                }
                let xs = inputs(3);
                let reference: Vec<Vec<f64>> = xs
                    .iter()
                    .map(|x| {
                        values
                            .iter()
                            .map(|w| w.iter().zip(x).map(|(&w, &v)| f64::from(w * v)).sum())
                            .collect()
                    })
                    .collect();
                let plan = matrix.plan_for(format, 4 * (ROWS + COLS) + 5 * stride);
                close(
                    &matvec(plan.unwrap(), bytes.as_slice(), &xs[0]).unwrap(),
                    &reference[0],
                );
                let budget = 4 * (ROWS + COLS) + ROWS * stride;
                let mut scheduler =
                    IoScheduler::new(matrix, format, budget, IoPolicy::Sequential).unwrap();
                let shared = Arc::new(bytes);
                let (y, _) = scheduler
                    .execute_resident(&shared, &xs[0], Kernel::Scalar, 2)
                    .unwrap();
                close(&y, &reference[0]);
                let (batch, _) = pool
                    .execute_batch(&mut scheduler, WeightSource::Resident(&shared), &xs)
                    .unwrap();
                for (y, expected) in batch.iter().zip(&reference) {
                    close(y, expected);
                }
            }
        }
    }
}

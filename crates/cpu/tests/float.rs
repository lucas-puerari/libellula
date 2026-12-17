use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{CpuPool, IoPolicy, IoScheduler, Kernel, WeightSource, decode_row, matvec};
use std::sync::Arc;

const ROWS: usize = 19;
// Not a multiple of eight, so the kernels take their tail path.
const COLS: usize = 45;

/// Exactly representable values: multiples of 1/16 between -4 and 4.
fn value(r: usize, c: usize) -> f32 {
    ((r * 37 + c * 11) % 129) as f32 / 16. - 4.
}

fn encode(v: f32, format: WeightFormat) -> [u8; 2] {
    let bits = v.to_bits();
    if format == WeightFormat::Bf16 {
        return [(bits >> 16) as u8, (bits >> 24) as u8];
    }
    let half = if v == 0. {
        0
    } else {
        (bits >> 16) & 0x8000 | (((bits >> 23) & 0xff) - 112) << 10 | (bits >> 13) & 0x3ff
    };
    (half as u16).to_le_bytes()
}

#[test]
fn half_precision_rows_decode_and_multiply_like_f32() {
    let matrix = Matrix::new(ROWS, COLS).unwrap();
    let mut pool = CpuPool::new(3, true).unwrap();
    let xs: Vec<Vec<f32>> = (0..3)
        .map(|p| {
            (0..COLS)
                .map(|i| ((i * 7 + p) % 13) as f32 / 8. - 0.75)
                .collect()
        })
        .collect();
    for format in [WeightFormat::F16, WeightFormat::Bf16] {
        let bytes: Vec<u8> = (0..ROWS)
            .flat_map(|r| (0..COLS).flat_map(move |c| encode(value(r, c), format)))
            .collect();
        let stride = format.row_bytes(COLS).unwrap();
        assert_eq!(stride, 2 * COLS);
        let mut decoded = vec![0.; COLS];
        for (r, row) in bytes.chunks_exact(stride).enumerate() {
            decode_row(format, row, &mut decoded).unwrap();
            assert!(decoded.iter().enumerate().all(|(c, &v)| v == value(r, c)));
        }
        // Every product and partial sum is exact in F32.
        let reference: Vec<Vec<f32>> = xs
            .iter()
            .map(|x| {
                (0..ROWS)
                    .map(|r| (0..COLS).map(|c| value(r, c) * x[c]).sum())
                    .collect()
            })
            .collect();
        let plan = matrix
            .plan_for(format, 4 * (ROWS + COLS) + 3 * stride)
            .unwrap();
        assert_eq!(
            matvec(plan, bytes.as_slice(), &xs[0]).unwrap(),
            reference[0]
        );
        let budget = 4 * (ROWS + COLS) + ROWS * stride;
        let mut scheduler = IoScheduler::new(matrix, format, budget, IoPolicy::Sequential).unwrap();
        let shared = Arc::new(bytes);
        let (y, _) = scheduler
            .execute_resident(&shared, &xs[0], Kernel::Scalar, 2)
            .unwrap();
        assert_eq!(y, reference[0]);
        let (batch, _) = pool
            .execute_batch(&mut scheduler, WeightSource::Resident(&shared), &xs)
            .unwrap();
        assert_eq!(batch, reference);
    }
}

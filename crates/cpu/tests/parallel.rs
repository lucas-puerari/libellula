use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{ComputeError, IoPolicy, IoScheduler, Kernel, Timings};
use std::io::{Cursor, ErrorKind};
use std::time::Duration;

// At 2048 columns these sizes produce two 259-row parallel prefetch
// blocks and a three-row tail. Sequential execution also has a partial
// block and an uneven split among three compute threads.
const ROWS: usize = 521;
const COLS: usize = 2048;
const BLOCK: usize = 518;

fn scheduler(format: WeightFormat, policy: IoPolicy) -> IoScheduler {
    let matrix = Matrix::new(ROWS, COLS).unwrap();
    let budget = 4 * (ROWS + COLS) + BLOCK * format.row_bytes(COLS).unwrap();
    IoScheduler::new(matrix, format, budget, policy).unwrap()
}

fn input() -> Vec<f32> {
    (0..COLS).map(|i| (i % 7) as f32 * 0.1 - 0.23).collect()
}

fn packed(format: WeightFormat) -> Vec<u8> {
    let mut bytes = vec![0; ROWS * format.row_bytes(COLS).unwrap()];
    for (r, row) in bytes
        .chunks_exact_mut(format.row_bytes(COLS).unwrap())
        .enumerate()
    {
        for (i, b) in row.iter_mut().enumerate() {
            *b = (19 * r + 7 * i) as u8;
        }
        match format {
            WeightFormat::F32 => {
                for (i, word) in row.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    word.copy_from_slice(&((r + i) as f32 * 0.01).to_le_bytes());
                }
            }
            WeightFormat::Q4_0 => {
                for b in row.as_chunks_mut::<18>().0 {
                    b[..2].copy_from_slice(&[0, 0x34]);
                }
            }
            WeightFormat::Q4K => {
                for b in row.as_chunks_mut::<144>().0 {
                    b[..4].copy_from_slice(&[0, 0x2c, 0, 0x30]);
                }
            }
            WeightFormat::Q6K => {
                for b in row.as_chunks_mut::<210>().0 {
                    b[208..].copy_from_slice(&[0, 0x24]);
                }
            }
            _ => unreachable!(),
        }
    }
    bytes
}

#[test]
fn streamed_and_resident_rows_preserve_each_kernel_order() {
    use WeightFormat::*;
    let input = input();
    for format in [F32, Q4_0, Q4K, Q6K] {
        let bytes = packed(format);
        for kernel in [Kernel::Scalar, Kernel::Auto] {
            let mut s = scheduler(format, IoPolicy::Sequential);
            let (expected, _) = s
                .execute(&mut [&mut bytes.as_slice()], &input, kernel)
                .unwrap();
            for policy in [IoPolicy::Sequential, IoPolicy::Prefetch] {
                let mut s = scheduler(format, policy);
                let mut reader = Cursor::new(&bytes);
                let (got, times) = s
                    .execute_with_threads(&mut [&mut reader], &input, kernel, 3)
                    .unwrap();
                assert_eq!(reader.position(), bytes.len() as u64);
                assert!(times.overlap <= times.compute.min(times.read));
                assert_eq!(got, expected);
            }
            let cache = scheduler(format, IoPolicy::Adaptive);
            for threads in [1, 3, 64] {
                let (got, times) = cache
                    .execute_resident(&bytes, &input, kernel, threads)
                    .unwrap();
                assert_eq!(got, expected);
                assert!(times.read.is_zero() && times.overlap.is_zero());
            }
        }
    }
}

#[test]
fn affine_shards_use_absolute_row_offsets_in_each_stream() {
    let input = input();
    let codes: Vec<_> = (0..COLS * ROWS / 2)
        .map(|i| (i * 3 + i / 1024) as u8)
        .collect();
    for group_size in [32, 64, 128] {
        let format = WeightFormat::Affine4Bf16 { group_size };
        let groups = COLS * ROWS / group_size;
        let scales: Vec<_> = (0..groups).flat_map(|i| [(i % 79) as u8, 0x3c]).collect();
        let biases: Vec<_> = (0..groups).flat_map(|i| [(i % 91) as u8, 0xbf]).collect();
        for kernel in [Kernel::Scalar, Kernel::Auto] {
            let run = |policy, threads| {
                let mut s = scheduler(format, policy);
                let (mut w, mut a, mut b) =
                    (codes.as_slice(), scales.as_slice(), biases.as_slice());
                let (y, _) = s
                    .execute_with_threads(&mut [&mut w, &mut a, &mut b], &input, kernel, threads)
                    .unwrap();
                assert!(w.is_empty() && a.is_empty() && b.is_empty());
                y
            };
            let expected = run(IoPolicy::Sequential, 1);
            assert_eq!(run(IoPolicy::Sequential, 3), expected);
            assert_eq!(run(IoPolicy::Prefetch, 3), expected);
        }
    }
}

#[test]
fn failures_do_not_advance_the_adaptive_scheduler() {
    use WeightFormat::*;
    let input = input();
    let mut s = scheduler(Q4K, IoPolicy::Adaptive);
    let elapsed = Duration::from_micros(100);
    s.observe(
        elapsed,
        Timings {
            read: elapsed / 2,
            compute: elapsed / 2,
            overlap: Duration::ZERO,
        },
    );
    assert_eq!(s.next_plan().buffers(), 2);
    let bytes = packed(Q4K);
    for threads in [0, 65, usize::MAX] {
        let mut reader = Cursor::new(&bytes);
        assert!(
            matches!(s.execute_with_threads(&mut [&mut reader], &input, Kernel::Auto, threads),
            Err(ComputeError::ThreadCount(actual)) if actual == threads)
        );
        assert_eq!(reader.position(), 0);
        assert!(
            matches!(s.execute_resident(&bytes, &input, Kernel::Auto, threads),
            Err(ComputeError::ThreadCount(actual)) if actual == threads)
        );
    }
    let short = &bytes[..bytes.len() - 1];
    assert!(
        matches!(s.execute_with_threads(&mut [&mut &short[..]], &input, Kernel::Auto, 3),
        Err(ComputeError::Read(e)) if e.kind()==ErrorKind::UnexpectedEof)
    );
    assert!(matches!(
        s.execute_resident(short, &input, Kernel::Auto, 2),
        Err(ComputeError::Layout(Q4K))
    ));
    assert!(matches!(
        s.execute_resident(&bytes, &input[1..], Kernel::Auto, 2),
        Err(ComputeError::InputLength { .. })
    ));
    s.execute_resident(&bytes, &input, Kernel::Auto, 2).unwrap();
    assert_eq!(s.next_plan().buffers(), 2);
    let affine = scheduler(Affine4Bf16 { group_size: 64 }, IoPolicy::Sequential);
    assert!(matches!(
        affine.execute_resident(&bytes, &input, Kernel::Auto, 2),
        Err(ComputeError::Layout(Affine4Bf16 { .. }))
    ));
}

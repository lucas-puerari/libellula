use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{
    ComputeError, CpuPool, IoPolicy, IoScheduler, Kernel, WeightSource, decode_row,
};
use std::sync::Arc;

#[test]
fn pooled_jobs_reuse_workers_and_release_every_block_before_refill() {
    let mut pool = CpuPool::new(4, true).unwrap();
    // Two superblocks, including zeros and an exactly representable signed peak.
    let mut x = [0f32; 512];
    for (i, v) in x[..256].iter_mut().enumerate() {
        *v = (i as i32 % 255 - 127) as f32;
    }
    let rows = 1031;
    let matrix = Matrix::new(rows, x.len()).unwrap();
    for format in [WeightFormat::Q4K, WeightFormat::Q6K] {
        let stride = format.row_bytes(x.len()).unwrap();
        let mut bytes: Vec<u8> = (0..rows * stride)
            .map(|i| (i * 73 + i / 31) as u8)
            .collect();
        for w in bytes.chunks_exact_mut(stride / 2) {
            if format == WeightFormat::Q4K {
                w[..4].copy_from_slice(&[0, 0x20, 0, 0x24]);
            } else {
                w[208..].copy_from_slice(&[0, 0x20]);
            }
        }
        let bytes = Arc::new(bytes);
        let reference: Vec<f32> = bytes
            .chunks_exact(stride)
            .map(|row| {
                let mut weights = [0.; 512];
                decode_row(format, row, &mut weights).unwrap();
                weights
                    .iter()
                    .zip(x)
                    .map(|(&w, v)| f64::from(w) * f64::from(v))
                    .sum::<f64>() as f32
            })
            .collect();
        for io in [IoPolicy::Prefetch, IoPolicy::Sequential, IoPolicy::Adaptive] {
            let mut scheduler =
                IoScheduler::new(matrix, format, (rows + x.len()) * 4 + stride * 948, io).unwrap();
            let source = WeightSource::Resident(&bytes);
            assert_eq!(format!("{source:?}"), "Resident");
            let resident = pool.execute(&mut scheduler, source, &x).unwrap().0;
            assert_eq!(resident, reference);
            let mut input = bytes.as_slice();
            let source = WeightSource::Stream(&mut input);
            assert_eq!(format!("{source:?}"), "Stream");
            assert_eq!(
                pool.execute(&mut scheduler, source, &x).unwrap().0,
                reference
            );
            assert!(input.is_empty());
            assert_eq!(Arc::strong_count(&bytes), 1);
            let mut float_pool = CpuPool::new(3, false).unwrap();
            assert_eq!(
                float_pool
                    .execute(&mut scheduler, WeightSource::Resident(&bytes), &x)
                    .unwrap()
                    .0,
                scheduler
                    .execute_resident(&bytes, &x, Kernel::Auto, 1)
                    .unwrap()
                    .0
            );
        }
    }
}

#[test]
fn rejects_invalid_threads_buffers_and_non_finite_quantization_inputs() {
    for threads in [0, 65] {
        assert!(matches!(
            CpuPool::new(threads, true),
            Err(ComputeError::ThreadCount(_))
        ));
    }
    let mut pool = CpuPool::new(1, true).unwrap();
    let mut scheduler = IoScheduler::new(
        Matrix::new(1, 256).unwrap(),
        WeightFormat::Q4K,
        2048,
        IoPolicy::Sequential,
    )
    .unwrap();
    let short = Arc::new(vec![0; 143]);
    let run = |x: &[f32], pool: &mut CpuPool, s: &mut IoScheduler| {
        pool.execute(s, WeightSource::Resident(&short), x)
    };
    assert!(matches!(
        run(&[f32::NAN; 256], &mut pool, &mut scheduler),
        Err(ComputeError::NonFinite)
    ));
    assert!(matches!(
        run(&[0.; 256], &mut pool, &mut scheduler),
        Err(ComputeError::Layout(_))
    ));
    assert!(matches!(
        run(&[], &mut pool, &mut scheduler),
        Err(ComputeError::InputLength { .. })
    ));
    let mut truncated = short.as_slice();
    assert!(matches!(
        pool.execute(
            &mut scheduler,
            WeightSource::Stream(&mut truncated),
            &[0.; 256]
        ),
        Err(ComputeError::Read(_))
    ));
    assert_eq!(
        pool.execute(
            &mut scheduler,
            WeightSource::Stream(&mut &[0; 144][..]),
            &[0.; 256]
        )
        .unwrap()
        .0,
        [0.0]
    );
}

#[test]
fn batches_share_reads_and_match_single_positions_even_on_partial_blocks() {
    let matrix = Matrix::new(1027, 256).unwrap();
    let stride = 144;
    let mut weights = vec![0x37u8; 1027 * stride];
    for (n, row) in weights.chunks_mut(stride).enumerate() {
        row[..4].copy_from_slice(&[0, 0x20, 0, 0x24]);
        row[17] = n as u8;
    }
    let weights = Arc::new(weights);
    let inputs: Vec<Vec<_>> = (0..3)
        .map(|p| (0..256).map(|i| ((i + p * 3) % 113) as f32 - 60.).collect())
        .collect();
    let mut pool = CpuPool::new(4, true).unwrap();
    let mut scheduler = IoScheduler::new(
        matrix,
        WeightFormat::Q4K,
        4 * (1027 + 256) + stride * 1010,
        IoPolicy::Prefetch,
    )
    .unwrap();
    let expected: Vec<_> = inputs
        .iter()
        .map(|x| {
            pool.execute(&mut scheduler, WeightSource::Resident(&weights), x)
                .unwrap()
                .0
        })
        .collect();
    let mut reader = weights.as_slice();
    let result = pool
        .execute_batch(&mut scheduler, WeightSource::Stream(&mut reader), &inputs)
        .unwrap()
        .0;
    assert!(reader.is_empty());
    assert_eq!(expected, result);
    assert_eq!(
        pool.execute_batch(&mut scheduler, WeightSource::Resident(&weights), &inputs)
            .unwrap()
            .0,
        expected
    );
    let mut broken = &weights[..weights.len() - 1];
    assert!(matches!(
        pool.execute_batch(&mut scheduler, WeightSource::Stream(&mut broken), &inputs),
        Err(ComputeError::Read(_))
    ));
    assert_eq!(Arc::strong_count(&weights), 1);
    for invalid in [vec![], vec![vec![0.0; 256]; 513]] {
        assert!(matches!(
            pool.execute_batch(&mut scheduler, WeightSource::Resident(&weights), &invalid),
            Err(ComputeError::BatchSize)
        ));
    }
}

/// Packed rows with arbitrary codes and scale bits, and finite superblock factors.
fn packed(format: WeightFormat, rows: usize, cols: usize, seed: usize) -> Arc<Vec<u8>> {
    let stride = format.row_bytes(cols).unwrap();
    let mut bytes: Vec<u8> = (0..rows * stride)
        .map(|i| ((i * 131 + seed * 7 + i / 97) % 251) as u8)
        .collect();
    let block = if format == WeightFormat::Q4K {
        144
    } else {
        210
    };
    for w in bytes.chunks_exact_mut(block) {
        if format == WeightFormat::Q4K {
            w[..4].copy_from_slice(&[0x66, 0x1e, 0x33, 0x1c]);
        } else {
            w[208..].copy_from_slice(&[0x66, 0x1e]);
        }
    }
    Arc::new(bytes)
}

fn inputs(batch: usize, cols: usize) -> Vec<Vec<f32>> {
    (0..batch)
        .map(|p| {
            (0..cols)
                .map(|i| ((i * 37 + p * 11) % 199) as f32 / 23. - 4.)
                .collect()
        })
        .collect()
}

fn bits(values: &[Vec<f32>]) -> Vec<Vec<u32>> {
    values
        .iter()
        .map(|v| v.iter().map(|x| x.to_bits()).collect())
        .collect()
}

#[test]
fn optimized_and_portable_q8_kernels_agree_bit_for_bit() {
    let cols = 512;
    let rows = 67;
    // Auto may use SMMLA row pairs, DotProduct never does. Odd row and
    // position counts exercise the single-row and single-position tails.
    // CI sets LIBELLULA_REQUIRE_I8MM where it emulates a CPU with SMMLA.
    #[cfg(target_arch = "aarch64")]
    if std::env::var_os("LIBELLULA_REQUIRE_I8MM").is_some() {
        assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
        assert!(std::arch::is_aarch64_feature_detected!("i8mm"));
    }
    #[cfg(target_arch = "x86_64")]
    if std::env::var_os("LIBELLULA_REQUIRE_AVX2").is_some() {
        assert!(is_x86_feature_detected!("avx2"));
    }
    let mut auto = CpuPool::with_kernel(3, true, Kernel::Auto).unwrap();
    let mut dot = CpuPool::with_kernel(4, true, Kernel::DotProduct).unwrap();
    let mut scalar = CpuPool::with_kernel(2, true, Kernel::Scalar).unwrap();
    for (seed, format) in [WeightFormat::Q4K, WeightFormat::Q6K]
        .into_iter()
        .enumerate()
    {
        let weights = packed(format, rows, cols, seed);
        let budget = (rows + cols) * 4 * 130 + weights.len();
        let mut scheduler = IoScheduler::new(
            Matrix::new(rows, cols).unwrap(),
            format,
            budget,
            IoPolicy::Sequential,
        )
        .unwrap();
        for batch in [1, 2, 5, 130] {
            let x = inputs(batch, cols);
            let mut run = |pool: &mut CpuPool| {
                let source = WeightSource::Resident(&weights);
                bits(&pool.execute_batch(&mut scheduler, source, &x).unwrap().0)
            };
            let reference = run(&mut scalar);
            assert_eq!(run(&mut auto), reference);
            assert_eq!(run(&mut dot), reference);
            let finite = |&v: &u32| f32::from_bits(v).is_finite() && f32::from_bits(v) != 0.0;
            assert!(reference.iter().flatten().all(finite));
        }
    }
}

#[test]
fn fused_parts_match_separate_projections_for_every_position() {
    let cols = 256;
    let shapes = [
        (WeightFormat::Q4K, 40),
        (WeightFormat::Q6K, 24),
        (WeightFormat::F32, 9),
    ];
    let mut parts: Vec<_> = shapes
        .iter()
        .enumerate()
        .map(|(n, &(format, rows))| {
            let weights = if format == WeightFormat::F32 {
                Arc::new(
                    (0..rows * cols)
                        .flat_map(|i| (((i * 7) % 13) as f32 - 6.).to_le_bytes())
                        .collect(),
                )
            } else {
                packed(format, rows, cols, n)
            };
            let budget = (rows + cols) * 4 * 130 + weights.len();
            let matrix = Matrix::new(rows, cols).unwrap();
            let make = || IoScheduler::new(matrix, format, budget, IoPolicy::Sequential).unwrap();
            (make(), make(), weights)
        })
        .collect();
    for (threads, kernel) in [(4, Kernel::Auto), (1, Kernel::Scalar)] {
        let mut pool = CpuPool::with_kernel(threads, true, kernel).unwrap();
        assert_eq!(pool.threads(), threads);
        for batch in [1, 3] {
            let x = inputs(batch, cols);
            let fused: Vec<_> = parts.iter().map(|(s, _, w)| (s, w)).collect();
            let (all, timing) = pool.execute_fused(&fused, &x).unwrap();
            assert!(timing.compute > std::time::Duration::ZERO);
            assert_eq!(all.len(), parts.len());
            for ((_, scheduler, weights), got) in parts.iter_mut().zip(&all) {
                let alone = pool
                    .execute_batch(scheduler, WeightSource::Resident(weights), &x)
                    .unwrap()
                    .0;
                assert_eq!(bits(got), bits(&alone));
            }
            for (_, _, weights) in &parts {
                assert_eq!(Arc::strong_count(weights), 1);
            }
        }
    }
}

#[test]
fn fused_jobs_reject_empty_oversized_or_mismatched_requests() {
    let mut pool = CpuPool::new(2, true).unwrap();
    let matrix = Matrix::new(16, 256).unwrap();
    let scheduler =
        IoScheduler::new(matrix, WeightFormat::Q4K, 1 << 20, IoPolicy::Sequential).unwrap();
    let weights = packed(WeightFormat::Q4K, 16, 256, 1);
    let x = inputs(1, 256);
    let batch = |e| matches!(e, Err(ComputeError::BatchSize));
    assert!(batch(pool.execute_fused(&[], &x)));
    assert!(batch(pool.execute_fused(&[(&scheduler, &weights)], &[])));
    assert!(batch(
        pool.execute_fused(&[(&scheduler, &weights)], &inputs(513, 256))
    ));
    let short = Arc::new(vec![0; 10]);
    assert!(matches!(
        pool.execute_fused(&[(&scheduler, &short)], &x),
        Err(ComputeError::Layout(WeightFormat::Q4K))
    ));
    assert!(matches!(
        pool.execute_fused(&[(&scheduler, &weights)], &inputs(1, 512)),
        Err(ComputeError::InputLength { .. })
    ));
    assert!(matches!(
        pool.execute_fused(&[(&scheduler, &weights)], &[vec![f32::NAN; 256]]),
        Err(ComputeError::NonFinite)
    ));
}

#[test]
fn parallel_tasks_run_once_each_including_after_workers_park() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut pool = CpuPool::new(4, false).unwrap();
    let counts: Arc<Vec<AtomicUsize>> = Arc::new((0..1000).map(|_| AtomicUsize::new(0)).collect());
    for round in 1..=3 {
        let shared = counts.clone();
        pool.parallel_for(
            1000,
            8,
            Arc::new(move |i| {
                shared[i].fetch_add(1, Ordering::Relaxed);
            }),
        );
        assert!(counts.iter().all(|c| c.load(Ordering::Relaxed) == round));
        assert_eq!(Arc::strong_count(&counts), 1);
        // Outlast the spin window so the next round wakes parked workers.
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    pool.parallel_for(0, 4, Arc::new(|_| unreachable!()));
    assert!(format!("{pool:?}").contains("epoch"));
    let mut single = CpuPool::new(1, false).unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let shared = hits.clone();
    single.parallel_for(
        5,
        4,
        Arc::new(move |_| {
            shared.fetch_add(1, Ordering::Relaxed);
        }),
    );
    assert_eq!(hits.load(Ordering::Relaxed), 5);
}

/// The payload of a task panic, so the test can tell it apart.
#[derive(Debug)]
struct TaskFailed;

/// Run two tasks on a four-thread pool, one on the caller and one on a
/// worker, panic in the one `panics_on_caller` selects, and return the
/// payload the caller receives.
fn panic_in_one_participant(
    pool: &mut CpuPool,
    panics_on_caller: bool,
) -> Box<dyn std::any::Any + Send> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};
    let caller = std::thread::current().id();
    // Each side marks its arrival and waits for the other, so neither the
    // caller nor a worker can take both tasks.
    let arrived: Arc<[AtomicBool; 2]> = Arc::new([AtomicBool::new(false), AtomicBool::new(false)]);
    let shared = arrived.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pool.parallel_for(
            2,
            4,
            Arc::new(move |_| {
                let on_caller = std::thread::current().id() == caller;
                shared[usize::from(on_caller)].store(true, Ordering::Release);
                let start = Instant::now();
                while !shared[usize::from(!on_caller)].load(Ordering::Acquire) {
                    assert!(start.elapsed() < Duration::from_secs(10));
                    std::hint::spin_loop();
                }
                if on_caller == panics_on_caller {
                    std::panic::panic_any(TaskFailed);
                }
            }),
        );
    }));
    assert!(arrived.iter().all(|a| a.load(Ordering::Acquire)));
    result.expect_err("the task panic reaches the caller")
}

#[test]
fn task_panics_reach_the_caller_and_leave_the_pool_usable() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let mut pool = CpuPool::new(4, false).unwrap();
    for panics_on_caller in [false, true] {
        let payload = panic_in_one_participant(&mut pool, panics_on_caller);
        assert!(payload.is::<TaskFailed>());
        let hits = Arc::new(AtomicUsize::new(0));
        let shared = hits.clone();
        pool.parallel_for(
            100,
            4,
            Arc::new(move |_| {
                shared.fetch_add(1, Ordering::Relaxed);
            }),
        );
        assert_eq!(hits.load(Ordering::Relaxed), 100);
    }
}

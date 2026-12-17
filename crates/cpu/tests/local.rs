use libellula_core::{MatVecPlan, Matrix, WeightFormat};
use libellula_cpu::{IoPolicy, IoScheduler, Kernel};
use std::env;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::process::{Command, Stdio};

#[test]
#[ignore = "requires a local model and reference, run make validate-matvec"]
fn packed_projection_matches_independent_reference() {
    let path = env::var_os("LIBELLULA_MODEL").unwrap();
    let layout = env::var("LIBELLULA_LAYOUT").unwrap();
    let mut fields = layout.split_whitespace();
    let format = fields.next().unwrap();
    let mut sizes = fields.map(|s| s.parse::<usize>().unwrap());
    let matrix = Matrix::new(sizes.next().unwrap(), sizes.next().unwrap()).unwrap();
    let group_size = sizes.next().unwrap();
    let offsets: Vec<_> = sizes.collect();
    let mut files: Vec<_> = offsets.iter().map(|_| File::open(&path).unwrap()).collect();
    let timed = env::var_os("LIBELLULA_BENCH").is_some();
    let option = |name, default| env::var(name).map_or(default, |s| s.parse().unwrap());
    let (warmup, runs) = if timed {
        (option("WARMUP", 3), option("RUNS", 31))
    } else {
        (0, 1)
    };
    let format = match format {
        "affine4" => WeightFormat::Affine4Bf16 { group_size },
        "Q4_0" => WeightFormat::Q4_0,
        "Q4_K" => WeightFormat::Q4K,
        other => panic!("unsupported layout {other}"),
    };
    let reference = fs::read(env::var_os("LIBELLULA_REFERENCE").unwrap()).unwrap();
    assert_eq!(reference.len(), matrix.rows() * 8);
    let raw = fs::read(env::var_os("LIBELLULA_INPUT").unwrap()).unwrap();
    assert_eq!(raw.len(), matrix.cols() * 4);
    let input: Vec<_> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    drop(raw);
    let mut checked = 0;
    for budget in [64 * 1024, 1024 * 1024, 16 * 1024 * 1024] {
        let plan = match matrix.plan_for(format, budget) {
            Ok(plan) => plan,
            Err(libellula_core::PlanError::Budget { required }) => {
                println!("budget {budget} too small, minimum {required} bytes");
                continue;
            }
            Err(error) => panic!("{error}"),
        };
        checked += 1;
        let mut cases = vec![
            (Kernel::Scalar, IoPolicy::Sequential),
            (Kernel::Auto, IoPolicy::Sequential),
        ];
        if plan.with_prefetch().buffers() == 2 {
            cases.push((Kernel::Auto, IoPolicy::Prefetch));
            cases.push((Kernel::Auto, IoPolicy::Adaptive));
        }
        for (kernel, policy) in cases {
            let mut scheduler = IoScheduler::new(matrix, format, budget, policy).unwrap();
            libellula_bench::validate_counts(warmup, runs).unwrap();
            let mut phases = Vec::with_capacity(warmup + runs);
            let mut prefetched = 0;
            let mut peak = 0;
            let mut max_error = 0.0_f64;
            let samples = libellula_bench::measure(
                warmup,
                runs,
                &mut || {
                    for (file, &offset) in files.iter_mut().zip(&offsets) {
                        file.seek(SeekFrom::Start(offset as u64))?;
                    }
                    let selected = scheduler.next_plan();
                    peak = peak.max(selected.peak_bytes());
                    if phases.len() >= warmup && selected.buffers() == 2 {
                        prefetched += 1;
                    }
                    let (result, stats) = match files.as_mut_slice() {
                        [w, s, b] => scheduler.execute(&mut [w, s, b], &input, kernel)?,
                        [w] => scheduler.execute(&mut [w], &input, kernel)?,
                        _ => panic!("invalid source count"),
                    };
                    phases.push(stats);
                    Ok(result)
                },
                &mut |result| {
                    max_error = max_error.max(verify(result, &reference));
                    Ok(())
                },
            )
            .unwrap();
            let plan = scheduler.preferred_plan();
            if timed {
                let mean_ms = samples.elapsed_ns.iter().sum::<u128>() as f64 / runs as f64 / 1e6;
                println!("I/O {policy:?} | mean {mean_ms:.4} ms | prefetched {prefetched}/{runs}");
                let median = |phase: fn(&libellula_cpu::Timings) -> std::time::Duration| {
                    let mut values: Vec<_> = phases[warmup..].iter().map(phase).collect();
                    values.sort_unstable();
                    values[(runs - 1) / 2].as_secs_f64() * 1e3
                };
                println!(
                    "Phase p50 | read {:.4} ms | compute {:.4} ms | overlap {:.4} ms",
                    median(|t| t.read),
                    median(|t| t.compute),
                    median(|t| t.overlap)
                );
                println!(
                    "{warmup} warmup, {runs} runs | p50 {:.4} ms | p95 {:.4} ms | {:.3} effective GB/s | {:.3} logical GFLOP/s",
                    samples.p50_ns as f64 / 1e6,
                    samples.p95_ns as f64 / 1e6,
                    samples.effective_gbps(plan.weight_bytes()),
                    samples.logical_gflops(matrix.rows(), matrix.cols())
                );
            }
            let baseline = matrix
                .plan(budget)
                .map_or_else(|_| "does not fit".to_owned(), |p| p.blocks().to_string());
            println!(
                "{kernel:?} {policy:?} | budget {budget}, preferred buffers {}, peak {peak}, weights {} (F32 {}), blocks {} (sequential F32 {baseline}), max error {max_error:e}",
                plan.buffers(),
                plan.weight_bytes(),
                matrix.bytes(),
                plan.blocks()
            );
        }
        if let Some(runner) = env::var_os("LIBELLULA_METAL_RUNNER") {
            let mode = env::var_os("LIBELLULA_METAL_MODE").unwrap();
            let check = mode == "--check-math";
            let mut command = Command::new(runner);
            command.arg(mode);
            let (samples, error) = metal_samples(command, plan, &reference, warmup, runs);
            if check {
                println!("Shader arithmetic on CPU | budget {budget}, max error {error:e}");
            } else {
                println!(
                    "Metal | budget {budget}, p50 {:.4} ms | p95 {:.4} ms | max error {error:e}",
                    samples.p50_ns as f64 / 1e6,
                    samples.p95_ns as f64 / 1e6
                );
            }
        }
    }
    assert!(checked > 0, "matrix exceeds all validation budgets");
}

fn verify(result: &[f32], reference: &[u8]) -> f64 {
    assert_eq!(result.len() * 8, reference.len());
    let mut max_error = 0.0_f64;
    for (i, (&value, bytes)) in result.iter().zip(reference.as_chunks::<8>().0).enumerate() {
        let expected = f64::from_le_bytes(*bytes);
        let error = (f64::from(value) - expected).abs();
        assert!(
            expected.is_finite() && error <= 1e-4 + 1e-5 * expected.abs(),
            "row {i}: {value} vs {expected}"
        );
        max_error = max_error.max(error);
    }
    max_error
}

// Keep the optional native adapter out of the Rust runtime. Read one result
// at a time, checking warmups and measured operations against the same oracle.
fn metal_samples(
    mut command: Command,
    plan: MatVecPlan,
    reference: &[u8],
    warmup: usize,
    runs: usize,
) -> (libellula_bench::Samples, f64) {
    let mut child = command
        .arg(plan.block_rows().to_string())
        .arg((warmup + runs).to_string())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stream = child.stdout.take().unwrap();
    let mut elapsed = Vec::new();
    let mut result = vec![0_u8; plan.matrix().rows() * 4];
    let mut error = 0.0_f64;
    for i in 0..warmup + runs {
        let mut ns = [0; 8];
        if stream.read_exact(&mut ns).is_err() || stream.read_exact(&mut result).is_err() {
            panic!(
                "incomplete output from Metal adapter ({})",
                child.wait().unwrap()
            );
        }
        let output: Vec<_> = result
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        error = error.max(verify(&output, reference));
        if i >= warmup {
            elapsed.push(u128::from(u64::from_le_bytes(ns)));
        }
    }
    assert!(child.wait().unwrap().success());
    (libellula_bench::Samples::from_ns(elapsed).unwrap(), error)
}

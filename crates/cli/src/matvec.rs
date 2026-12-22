//! Run a single encoding per process to isolate its RSS high-water mark.
mod fixture;

use crate::parse_bytes;
use fixture::Fixture;
use libellula_bench::{BenchResult, measure, peak_rss_bytes};
use libellula_core::{Factor, Matrix, Offsets, WeightFormat};
use libellula_cpu::{IoPolicy, IoScheduler, Kernel};
use std::time::Duration;

fn raw(values: &[u128]) -> String {
    values
        .iter()
        .map(u128::to_string)
        .collect::<Vec<_>>()
        .join("|")
}

// Unlike an elapsed sample, zero overlap is meaningful.
fn phase(values: impl Iterator<Item = Duration>, csv: bool) -> (u128, String) {
    let mut ns: Vec<_> = values.map(|d| d.as_nanos()).collect();
    let samples = if csv { raw(&ns) } else { String::new() };
    let mid = (ns.len() - 1) / 2;
    (*ns.select_nth_unstable(mid).1, samples)
}

pub fn run(args: &[&str]) -> BenchResult<()> {
    let (mut rows, mut cols) = (2048, 2048);
    let mut budget = 1024 * 1024;
    let (mut warmup, mut runs) = (3, 31);
    let mut label = "f32";
    let mut source = "file";
    let mut policy = "auto";
    let mut prefetch = false;
    let mut adaptive = false;
    let mut csv = false;
    let mut args = args.iter().copied();
    while let Some(flag) = args.next() {
        if flag == "--adaptive" {
            adaptive = true;
            continue;
        }
        if flag == "--prefetch" {
            prefetch = true;
            continue;
        }
        if flag == "--csv" {
            csv = true;
            continue;
        }
        let value = args.next().ok_or("missing benchmark option value")?;
        match flag {
            "--format" => label = value,
            "--kernel" => policy = value,
            "--source" => source = value,
            "--rows" => rows = value.parse()?,
            "--cols" => cols = value.parse()?,
            "--memory" => budget = parse_bytes(value)?,
            "--warmup" => warmup = value.parse()?,
            "--runs" => runs = value.parse()?,
            _ => return Err(format!("unknown benchmark option {flag}").into()),
        }
    }
    let format = match label {
        "f32" => WeightFormat::F32,
        "f16" => WeightFormat::F16,
        "bf16" => WeightFormat::Bf16,
        "q4_0" => WeightFormat::Q4_0,
        "q5_0" => WeightFormat::Q5_0,
        "q5_1" => WeightFormat::Q5_1,
        "q8_0" => WeightFormat::Q8_0,
        "q2_k" => WeightFormat::Q2K,
        "q3_k" => WeightFormat::Q3K,
        "q4_k" => WeightFormat::Q4K,
        "q5_k" => WeightFormat::Q5K,
        "q6_k" => WeightFormat::Q6K,
        "affine32" => WeightFormat::Affine4Bf16 { group_size: 32 },
        "affine64" => WeightFormat::Affine4Bf16 { group_size: 64 },
        "affine128" => WeightFormat::Affine4Bf16 { group_size: 128 },
        "affine4" => WeightFormat::Affine {
            bits: 4,
            group: 64,
            factors: Factor::Bf16,
            offsets: Offsets::Biases,
        },
        _ => return Err("unknown weight format".into()),
    };
    let kernel = match policy {
        "auto" => Kernel::Auto,
        "scalar" => Kernel::Scalar,
        _ => return Err("expected --kernel auto or scalar".into()),
    };
    let ram = match source {
        "ram" => true,
        "file" => false,
        _ => return Err("expected --source ram or file".into()),
    };
    libellula_bench::validate_counts(warmup, runs)?;
    let (io, mode) = match (prefetch, adaptive) {
        (true, true) => return Err("choose either --adaptive or --prefetch".into()),
        (true, false) => (IoPolicy::Prefetch, "prefetch"),
        (false, true) => (IoPolicy::Adaptive, "adaptive"),
        (false, false) => (IoPolicy::Sequential, "sequential"),
    };
    let mut scheduler = IoScheduler::new(Matrix::new(rows, cols)?, format, budget, io)?;
    let (mut fixture, expected) = Fixture::generate(scheduler.next_plan(), ram)?;
    let mut phases = Vec::with_capacity(warmup + runs);
    let mut history = Vec::with_capacity(warmup + runs);
    let mut peak = 0;
    let mut execute = || {
        let plan = scheduler.next_plan();
        let (output, timing) = fixture.execute(&mut scheduler, kernel)?;
        phases.push(timing);
        history.push(plan.buffers() as u128);
        peak = peak.max(plan.peak_bytes());
        Ok(output)
    };
    let mut verify = |values: &[f32]| libellula_bench::verify_exact(&expected, values);
    let samples = measure(warmup, runs, &mut execute, &mut verify)?;
    let rss = peak_rss_bytes().map_or_else(String::new, |v| v.to_string());
    let plan = scheduler.preferred_plan();
    let buffers = plan.buffers();
    let history = &history[warmup..];
    let prefetch_runs = history.iter().filter(|&&n| n == 2).count();
    let phases = &phases[warmup..];
    let (read, reads) = phase(phases.iter().map(|t| t.read), csv);
    let (compute, computes) = phase(phases.iter().map(|t| t.compute), csv);
    let (overlap, overlaps) = phase(phases.iter().map(|t| t.overlap), csv);
    let weights = plan.weight_bytes();
    let blocks = plan.blocks();
    let block_rows = plan.block_rows();
    let p50 = samples.p50_ns;
    let p95 = samples.p95_ns;
    let gbps = samples.effective_gbps(weights);
    let gflops = samples.logical_gflops(rows, cols);
    if csv {
        let buffer_samples = raw(history);
        let raw = raw(&samples.elapsed_ns);
        println!(
            "format,source,rows,cols,budget_bytes,warmup,runs,weight_bytes,block_rows,blocks,planned_peak_bytes,process_peak_rss_bytes,p50_ns,p95_ns,effective_gb_s,logical_gflops,samples_ns,kernel,prefetch,buffers,read_p50_ns,compute_p50_ns,overlap_p50_ns,read_samples_ns,compute_samples_ns,overlap_samples_ns,io_policy,prefetch_runs,buffer_samples"
        );
        println!(
            "{label},{source},{rows},{cols},{budget},{warmup},{runs},{weights},{block_rows},{blocks},{peak},{rss},{p50},{p95},{gbps:.6},{gflops:.6},{raw},{policy},{prefetch},{buffers},{read},{compute},{overlap},{reads},{computes},{overlaps},{mode},{prefetch_runs},{buffer_samples}"
        );
    } else {
        println!(
            "CPU matvec | {label} | kernel {policy} | {rows} x {cols} | {source} | {warmup} warmup + {runs} verified runs"
        );
        println!("I/O {mode} | prefetched {prefetch_runs}/{runs} timed operations");
        println!(
            "Preferred plan | {weights} B | {buffers} buffers | {blocks} blocks of up to {block_rows} rows"
        );
        println!(
            "Phase p50 | read {:.4} ms | compute {:.4} ms | overlap {:.4} ms",
            read as f64 / 1e6,
            compute as f64 / 1e6,
            overlap as f64 / 1e6
        );
        println!("Tensor peak {peak} / {budget} B | process peak RSS {rss} B");
        println!(
            "p50 {:.4} ms | p95 {:.4} ms | {gbps:.3} effective GB/s | {gflops:.3} logical GFLOP/s",
            p50 as f64 / 1e6,
            p95 as f64 / 1e6
        );
        println!(
            "Timing includes rewind, allocation, reads and compute. File reads may use the OS cache."
        );
    }
    Ok(())
}

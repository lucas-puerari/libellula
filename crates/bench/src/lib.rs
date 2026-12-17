//! Repeated CPU matvec measurements. Each call times one complete operation.
//! The caller owns the input, source and correctness oracle.
use std::{error::Error, hint::black_box, time::Instant};

pub type BenchResult<T> = Result<T, Box<dyn Error>>;

#[derive(Debug)]
pub struct Samples {
    /// Elapsed nanoseconds in execution order, excluding warmup runs.
    pub elapsed_ns: Vec<u128>,
    pub p50_ns: u128,
    pub p95_ns: u128,
}

impl Samples {
    /// Nearest-rank percentiles. Round sub-tick durations up to one nanosecond.
    pub fn from_ns(mut elapsed_ns: Vec<u128>) -> BenchResult<Self> {
        if elapsed_ns.is_empty() {
            return Err("at least one measured run is required".into());
        }
        for ns in &mut elapsed_ns {
            *ns = (*ns).max(1);
        }
        let mut sorted = elapsed_ns.clone();
        sorted.sort_unstable();
        let p50_ns = sorted[sorted.len().div_ceil(2) - 1];
        let p95_ns = sorted[sorted.len() - 1 - sorted.len() / 20];
        Ok(Self {
            elapsed_ns,
            p50_ns,
            p95_ns,
        })
    }

    /// Encoded payload per median operation in decimal GB/s.
    pub fn effective_gbps(&self, weight_bytes: usize) -> f64 {
        weight_bytes as f64 / self.p50_ns as f64
    }

    /// Equivalent dense matrix arithmetic, two operations per weight.
    pub fn logical_gflops(&self, rows: usize, cols: usize) -> f64 {
        2.0 * rows as f64 * cols as f64 / self.p50_ns as f64
    }
}

/// Use only when the fixture is exactly representable in every encoding.
pub fn verify_exact(expected: &[f32], actual: &[f32]) -> BenchResult<()> {
    if actual != expected {
        return Err("benchmark output differs from reference".into());
    }
    Ok(())
}

pub fn validate_counts(warmup: usize, runs: usize) -> BenchResult<()> {
    if runs == 0 || runs > 100_000 || warmup > 100_000 {
        return Err("runs must be 1..=100000 and warmup 0..=100000".into());
    }
    Ok(())
}

pub fn measure(
    warmup: usize,
    runs: usize,
    operation: &mut dyn FnMut() -> BenchResult<Vec<f32>>,
    verify: &mut dyn FnMut(&[f32]) -> BenchResult<()>,
) -> BenchResult<Samples> {
    validate_counts(warmup, runs)?;
    let mut elapsed = Vec::with_capacity(runs);
    for i in 0..warmup + runs {
        let start = Instant::now();
        let output = black_box(operation()?);
        let ns = start.elapsed().as_nanos();
        verify(&output)?;
        if i >= warmup {
            elapsed.push(ns);
        }
    }
    Samples::from_ns(elapsed)
}

/// High-water mark of this process, including setup and runtime overhead.
#[cfg(any(target_os = "macos", target_os = "linux"))]
pub fn peak_rss_bytes() -> Option<u64> {
    use nix::sys::resource::{UsageWho, getrusage};
    let rss = getrusage(UsageWho::RUSAGE_SELF).ok()?.max_rss();
    let unit = if cfg!(target_os = "linux") { 1024 } else { 1 };
    Some(rss as u64 * unit)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn peak_rss_bytes() -> Option<u64> {
    None
}

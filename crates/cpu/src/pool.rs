//! One pool per decoder. Workers spin briefly on a shared epoch, then park.
//! Workers and caller claim disjoint row ranges on demand. A job can span
//! several matrices that share one encoded input, so a layer's Q, K and V
//! projections cost one dispatch and one activation encoding.
//! The caller waits for every participating worker before consuming results.
//! A panic in any participant is caught, the job still completes on the
//! other threads, and the caller resumes the first panic once all are done,
//! so the pool stays usable.
use super::kernel::{Kernel, RowKernel, row_kernel};
use super::matvec::validate;
use super::{ComputeError, IoScheduler, Timings, q8, stream};
use libellula_core::{MatVecPlan, WeightFormat};
use std::any::Any;
use std::io::Read;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub enum WeightSource<'a> {
    Resident(&'a Arc<Vec<u8>>),
    Stream(&'a mut dyn Read),
}

impl std::fmt::Debug for WeightSource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Resident(_) => "Resident",
            Self::Stream(_) => "Stream",
        })
    }
}

/// Idle workers keep polling this long after their last job before parking.
/// Decode issues several projections per layer, so the pool stays hot.
const SPIN: Duration = Duration::from_micros(2000);
/// Approximate packed bytes, times prompt positions, assigned to each thread.
const WORK_PER_THREAD: usize = 96 * 1024;

#[derive(Clone, Copy)]
enum Dot {
    Float(RowKernel),
    Packed(q8::Kernels),
}

impl Dot {
    fn new(format: WeightFormat, quantize: bool, kernel: Kernel) -> Result<Self, ComputeError> {
        Ok(match format {
            WeightFormat::Q4K | WeightFormat::Q6K if quantize => {
                Self::Packed(q8::kernels(format == WeightFormat::Q4K, kernel))
            }
            _ => Self::Float(row_kernel(format, kernel)?),
        })
    }
}

/// Every prompt position in F32, plus Q8_K codes when any matrix uses them.
struct Inputs {
    float: Vec<Vec<f32>>,
    packed: Vec<Vec<q8::Q8>>,
}

struct Segment {
    weights: Arc<Vec<u8>>,
    stride: usize,
    first: usize,
    rows: usize,
    dot: Dot,
}

// Keep the contended cursor away from the pointers read by every core.
#[repr(align(128))]
struct Cursor(AtomicUsize);

/// Independent units of work for `CpuPool::parallel_for`.
pub type Task = Arc<dyn Fn(usize) + Send + Sync>;

enum Work {
    Rows {
        inputs: Arc<Inputs>,
        segments: Vec<Segment>,
        rows: usize,
        chunk: usize,
        /// Position-major output stores each position's rows contiguously.
        by_position: bool,
    },
    Tasks {
        count: usize,
        task: Task,
    },
}

struct Job {
    work: Work,
    next: Cursor,
    /// Row results as F32 bits. Empty for independent tasks.
    output: Vec<AtomicU32>,
    /// The first panic of a worker, resumed by the caller.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

impl Job {
    fn compute(&self) {
        match &self.work {
            Work::Rows {
                inputs,
                segments,
                rows,
                chunk,
                by_position,
            } => {
                // Room for a pair of rows at every position.
                let mut values = vec![0.0; 2 * inputs.float.len()];
                loop {
                    let start = self.next.0.fetch_add(*chunk, Ordering::Relaxed);
                    if start >= *rows {
                        break;
                    }
                    let end = (start + chunk).min(*rows);
                    let batch = inputs.float.len();
                    // Output index of row r at position p.
                    let (row_step, position_step) =
                        if *by_position { (1, *rows) } else { (batch, 1) };
                    for s in segments {
                        let (a, b) = (start.max(s.first), end.min(s.first + s.rows));
                        if a >= b {
                            continue;
                        }
                        let bytes = &s.weights[(a - s.first) * s.stride..(b - s.first) * s.stride];
                        // Packed prompt batches take rows in pairs, so every
                        // activation load serves two rows.
                        let paired = batch > 1 && matches!(s.dot, Dot::Packed(..));
                        let step = if paired { 2 } else { 1 };
                        for (k, group) in bytes.chunks(step * s.stride).enumerate() {
                            let count = group.len() / s.stride;
                            match s.dot {
                                Dot::Float(dot) => {
                                    for (v, x) in values.iter_mut().zip(&inputs.float) {
                                        *v = dot(group, x);
                                    }
                                }
                                Dot::Packed(kernels) if batch == 1 => {
                                    values[0] = (kernels.dot)(group, &inputs.packed[0]);
                                }
                                Dot::Packed(kernels) if count == 1 => {
                                    (kernels.batch)(group, &inputs.packed, &mut values[..batch]);
                                }
                                Dot::Packed(kernels) => {
                                    let pair = group.split_at(s.stride);
                                    (kernels.pairs)(pair, &inputs.packed, &mut values);
                                }
                            }
                            for r in 0..count {
                                let base = (a + step * k + r) * row_step;
                                for (p, v) in values[r * batch..(r + 1) * batch].iter().enumerate()
                                {
                                    self.output[base + p * position_step]
                                        .store(v.to_bits(), Ordering::Relaxed);
                                }
                            }
                        }
                    }
                }
            }
            Work::Tasks { count, task } => loop {
                let i = self.next.0.fetch_add(1, Ordering::Relaxed);
                if i >= *count {
                    break;
                }
                task(i);
            },
        }
    }
}

/// The posted job and its epoch, present only for participating workers.
type Slot = Option<(usize, Arc<Job>)>;

struct Shared {
    epoch: AtomicUsize,
    pending: AtomicUsize,
    stop: AtomicBool,
    /// One slot per worker so readers never contend for a lock.
    slots: Vec<Mutex<Slot>>,
    sleepers: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
}

impl Shared {
    /// Return the next epoch, or None on shutdown. Spin first, then park.
    /// `seen` can be one ahead of the published epoch, when the worker took a
    /// job from its slot before the poster published it, so only a later
    /// epoch counts as new.
    fn wait(&self, seen: usize) -> Option<usize> {
        let start = Instant::now();
        let mut spins = 0_u32;
        loop {
            if self.stop.load(Ordering::Acquire) {
                return None;
            }
            let epoch = self.epoch.load(Ordering::Acquire);
            if epoch > seen {
                return Some(epoch);
            }
            spins = spins.wrapping_add(1);
            if !spins.is_multiple_of(256) || start.elapsed() < SPIN {
                std::hint::spin_loop();
                continue;
            }
            // Announce sleep before the final check. The poster bumps the
            // epoch before reading sleepers, so one side always sees the other.
            let guard = self.sleep.lock().unwrap();
            self.sleepers.fetch_add(1, Ordering::SeqCst);
            // Wait only while no job or stop has been posted, rechecking
            // under the lock after every wakeup.
            let idle = |(): &mut ()| {
                self.epoch.load(Ordering::SeqCst) <= seen && !self.stop.load(Ordering::SeqCst)
            };
            drop(self.wake.wait_while(guard, idle).unwrap());
            self.sleepers.fetch_sub(1, Ordering::SeqCst);
        }
    }

    fn notify(&self) {
        if self.sleepers.load(Ordering::SeqCst) > 0 {
            let _guard = self.sleep.lock().unwrap();
            self.wake.notify_all();
        }
    }

    fn work(&self, index: usize) {
        let mut seen = 0;
        while let Some(epoch) = self.wait(seen) {
            seen = epoch;
            // Only participants' slots are filled, and they stay filled until
            // every participant finishes. A worker can observe a later job
            // here, so record its epoch and never claim the same job twice.
            let posted = self.slots[index - 1].lock().unwrap().clone();
            if let Some((epoch, job)) = posted {
                seen = epoch;
                // Count the worker as done even if it panics, or the caller
                // would wait forever.
                if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(|| job.compute())) {
                    job.panic.lock().unwrap().get_or_insert(payload);
                }
                // The caller can reuse buffers once pending reaches zero.
                drop(job);
                self.pending.fetch_sub(1, Ordering::Release);
            }
        }
    }
}

/// A fixed number of compute threads including the caller. The Q8_K path
/// quantizes activations once per job and leaves other formats in F32.
#[derive(Debug)]
pub struct CpuPool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    quantize: bool,
    kernel: Kernel,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared")
            .field("epoch", &self.epoch)
            .finish_non_exhaustive()
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        {
            let _guard = self.shared.sleep.lock().unwrap();
            self.shared.wake.notify_all();
        }
        for handle in self.handles.drain(..) {
            handle.join().unwrap();
        }
    }
}

/// One matrix of a fused job: its plan and resident packed rows.
pub type FusedPart<'a> = (&'a IoScheduler, &'a Arc<Vec<u8>>);
/// Fused results: one vector per part and position.
pub type FusedOutput = Vec<Vec<Vec<f32>>>;

impl CpuPool {
    pub fn new(threads: usize, quantize: bool) -> Result<Self, ComputeError> {
        Self::with_kernel(threads, quantize, Kernel::Auto)
    }

    /// `Kernel::Scalar` keeps the portable reference kernels. Both choices
    /// produce identical results.
    pub fn with_kernel(
        threads: usize,
        quantize: bool,
        kernel: Kernel,
    ) -> Result<Self, ComputeError> {
        if !(1..=64).contains(&threads) {
            return Err(ComputeError::ThreadCount(threads));
        }
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            pending: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            slots: (1..threads).map(|_| Mutex::new(None)).collect(),
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let mut pool = Self {
            shared,
            handles: Vec::new(),
            quantize,
            kernel,
        };
        for index in 1..threads {
            let shared = pool.shared.clone();
            let handle = thread::Builder::new()
                .spawn(move || shared.work(index))
                .map_err(ComputeError::Worker)?;
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    fn encode(
        &self,
        plans: &[MatVecPlan],
        inputs: &[impl AsRef<[f32]>],
    ) -> Result<(Inputs, Vec<Dot>), ComputeError> {
        let dots = plans
            .iter()
            .map(|p| Dot::new(p.format(), self.quantize, self.kernel))
            .collect::<Result<Vec<_>, _>>()?;
        let packed = dots.iter().any(|d| matches!(d, Dot::Packed(..)));
        let mut encoded = Inputs {
            float: Vec::with_capacity(inputs.len()),
            packed: Vec::new(),
        };
        for x in inputs {
            let x = x.as_ref();
            for plan in plans {
                validate(*plan, x, self.threads())?;
            }
            if packed {
                if !x.iter().all(|v| v.is_finite()) {
                    return Err(ComputeError::NonFinite);
                }
                encoded.packed.push(q8::encode(x));
            }
            encoded.float.push(x.to_vec());
        }
        Ok((encoded, dots))
    }

    /// Post a job to the first `n - 1` workers, take part, and wait.
    fn post(&mut self, job: &Arc<Job>, n: usize) {
        if n <= 1 {
            job.compute();
            return;
        }
        let shared = &self.shared;
        shared.pending.store(n - 1, Ordering::Relaxed);
        let epoch = shared.epoch.load(Ordering::Relaxed) + 1;
        let active = &shared.slots[..n - 1];
        for slot in active {
            *slot.lock().unwrap() = Some((epoch, job.clone()));
        }
        shared.epoch.store(epoch, Ordering::SeqCst);
        shared.notify();
        // Workers may still hold the job, so wait for them even if the
        // caller's share panics.
        let caller = panic::catch_unwind(AssertUnwindSafe(|| job.compute()));
        while shared.pending.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        // Release every handle before the caller reuses a block.
        for slot in active {
            slot.lock().unwrap().take();
        }
        if let Some(payload) = caller.err().or_else(|| job.panic.lock().unwrap().take()) {
            panic::resume_unwind(payload);
        }
    }

    /// Run `task(i)` for every `i < count` on up to `threads` threads,
    /// including the caller. Each index runs exactly once. Results must be
    /// published through the task's own synchronized storage. If a task
    /// panics, the remaining indices still run and the panic resumes here.
    pub fn parallel_for(&mut self, count: usize, threads: usize, task: Task) {
        let n = threads.clamp(1, self.threads()).min(count.max(1));
        let job = Arc::new(Job {
            work: Work::Tasks { count, task },
            next: Cursor(AtomicUsize::new(0)),
            output: Vec::new(),
            panic: Mutex::new(None),
        });
        self.post(&job, n);
    }

    /// Compute threads including the caller.
    pub fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    /// Run one job over consecutive segments and return all outputs.
    fn dispatch(
        &mut self,
        inputs: Arc<Inputs>,
        segments: Vec<Segment>,
        by_position: bool,
    ) -> Vec<f32> {
        let batch = inputs.float.len();
        let rows: usize = segments.iter().map(|s| s.rows).sum();
        let bytes: usize = segments.iter().map(|s| s.rows * s.stride).sum();
        // Avoid waking the entire pool for small projections. Every prompt
        // position adds a dot product per row even though bytes are shared.
        let n = bytes
            .saturating_mul(batch)
            .div_ceil(WORK_PER_THREAD)
            .clamp(1, self.threads());
        let job = Arc::new(Job {
            work: Work::Rows {
                inputs,
                segments,
                rows,
                chunk: rows.div_ceil(n * 8).next_multiple_of(16),
                by_position,
            },
            next: Cursor(AtomicUsize::new(0)),
            output: (0..rows * batch).map(|_| AtomicU32::new(0)).collect(),
            panic: Mutex::new(None),
        });
        self.post(&job, n);
        // A range has a single writer. The pending counter's release/acquire
        // pair publishes every worker store before these loads.
        job.output
            .iter()
            .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
            .collect()
    }

    /// The caller reserves one extra F32 input and output vector and budgets
    /// any resident matrix separately. Streamed blocks follow the I/O plan.
    pub fn execute(
        &mut self,
        scheduler: &mut IoScheduler,
        source: WeightSource<'_>,
        x: &[f32],
    ) -> Result<(Vec<f32>, Timings), ComputeError> {
        self.run(scheduler, source, &[x])
    }

    /// Apply one matrix to several positions with a single scan of its rows.
    /// The caller reserves activation and result storage for every position.
    pub fn execute_batch(
        &mut self,
        scheduler: &mut IoScheduler,
        source: WeightSource<'_>,
        inputs: &[Vec<f32>],
    ) -> Result<(Vec<Vec<f32>>, Timings), ComputeError> {
        if let [one] = inputs {
            let (values, timing) = self.execute(scheduler, source, one)?;
            return Ok((vec![values], timing));
        }
        let rows = scheduler.next_plan().matrix().rows();
        check_batch(rows, inputs.len())?;
        let (values, timing) = self.run(scheduler, source, inputs)?;
        Ok((transpose(&values, rows, inputs.len()), timing))
    }

    /// Apply several resident matrices with equal column counts to the same
    /// positions in one dispatch. Returns one vector per part and position.
    pub fn execute_fused(
        &mut self,
        parts: &[FusedPart<'_>],
        inputs: &[Vec<f32>],
    ) -> Result<(FusedOutput, Timings), ComputeError> {
        let start = Instant::now();
        let plans: Vec<_> = parts.iter().map(|(s, _)| s.next_plan()).collect();
        let counts: Vec<_> = plans.iter().map(|p| p.matrix().rows()).collect();
        if inputs.is_empty() || parts.is_empty() {
            return Err(ComputeError::BatchSize);
        }
        check_batch(counts.iter().sum(), inputs.len())?;
        let (encoded, dots) = self.encode(&plans, inputs)?;
        let mut segments = Vec::with_capacity(parts.len());
        let mut first = 0;
        for ((plan, (_, bytes)), dot) in plans.iter().zip(parts).zip(dots) {
            if bytes.len() != plan.weight_bytes() {
                return Err(ComputeError::Layout(plan.format()));
            }
            let rows = plan.matrix().rows();
            segments.push(Segment {
                weights: Arc::clone(bytes),
                stride: plan.row_bytes(),
                first,
                rows,
                dot,
            });
            first += rows;
        }
        let values = self.dispatch(Arc::new(encoded), segments, true);
        let timing = Timings {
            compute: start.elapsed(),
            ..Timings::default()
        };
        Ok((split(&values, &counts, inputs.len()), timing))
    }

    fn run(
        &mut self,
        scheduler: &mut IoScheduler,
        source: WeightSource<'_>,
        inputs: &[impl AsRef<[f32]>],
    ) -> Result<(Vec<f32>, Timings), ComputeError> {
        let plan = scheduler.next_plan();
        let start = Instant::now();
        let (encoded, dots) = self.encode(&[plan], inputs)?;
        let encoded = Arc::new(encoded);
        let dot = dots[0];
        let encode = start.elapsed();
        let stride = plan.row_bytes();
        match source {
            WeightSource::Resident(bytes) => {
                if bytes.len() != plan.weight_bytes() {
                    return Err(ComputeError::Layout(plan.format()));
                }
                let compute = Instant::now();
                let segment = Segment {
                    weights: Arc::clone(bytes),
                    stride,
                    first: 0,
                    rows: plan.matrix().rows(),
                    dot,
                };
                let out = self.dispatch(encoded, vec![segment], false);
                Ok((
                    out,
                    Timings {
                        compute: encode + compute.elapsed(),
                        ..Timings::default()
                    },
                ))
            }
            WeightSource::Stream(reader) => {
                let batch = inputs.len();
                let (out, mut timing) = stream::execute(
                    plan,
                    batch,
                    true,
                    &mut |block, _| reader.read_exact(block),
                    &mut |block, dst| {
                        let segment = Segment {
                            weights: Arc::clone(block),
                            stride,
                            first: 0,
                            rows: dst.len() / batch,
                            dot,
                        };
                        dst.copy_from_slice(&self.dispatch(encoded.clone(), vec![segment], false));
                        Ok(())
                    },
                )?;
                timing.compute += encode;
                scheduler.observe(start.elapsed(), timing);
                Ok((out, timing))
            }
        }
    }
}

/// Most positions one dispatch applies a matrix to.
pub const MAX_BATCH: usize = 512;

fn check_batch(rows: usize, batch: usize) -> Result<(), ComputeError> {
    if !(1..=MAX_BATCH).contains(&batch) || rows.checked_mul(batch).is_none() {
        return Err(ComputeError::BatchSize);
    }
    Ok(())
}

/// Convert row-major `[row][position]` values into per-position vectors.
fn transpose(values: &[f32], rows: usize, batch: usize) -> Vec<Vec<f32>> {
    let mut output = vec![vec![0.0; rows]; batch];
    for (r, row) in values.chunks_exact(batch).enumerate() {
        for (position, &value) in output.iter_mut().zip(row) {
            position[r] = value;
        }
    }
    output
}

/// Split position-major values into per-part, per-position vectors.
fn split(values: &[f32], counts: &[usize], batch: usize) -> Vec<Vec<Vec<f32>>> {
    let total: usize = counts.iter().sum();
    let mut parts = vec![Vec::with_capacity(batch); counts.len()];
    for position in values.chunks_exact(total) {
        let mut rest = position;
        for (part, &rows) in parts.iter_mut().zip(counts) {
            let (head, tail) = rest.split_at(rows);
            part.push(head.to_vec());
            rest = tail;
        }
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_worker_claims_a_job_once_even_before_its_epoch_is_published() {
        // The poster is paused between filling the slot for epoch 2 and
        // publishing it, while a worker that sat out job 1 wakes up late.
        let job = Arc::new(Job {
            work: Work::Tasks {
                count: 1,
                task: Arc::new(|_| {}),
            },
            next: Cursor(AtomicUsize::new(0)),
            output: Vec::new(),
            panic: Mutex::new(None),
        });
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(1),
            pending: AtomicUsize::new(1),
            stop: AtomicBool::new(false),
            slots: vec![Mutex::new(Some((2, job)))],
            sleepers: AtomicUsize::new(0),
            sleep: Mutex::new(()),
            wake: Condvar::new(),
        });
        let worker = thread::spawn({
            let shared = shared.clone();
            move || shared.work(1)
        });
        // Parking proves the worker went idle. A second claim would wrap
        // `pending` and keep it from ever parking.
        let start = Instant::now();
        while shared.sleepers.load(Ordering::SeqCst) == 0 && start.elapsed().as_secs() < 5 {
            thread::yield_now();
        }
        let pending = shared.pending.load(Ordering::SeqCst);
        shared.stop.store(true, Ordering::SeqCst);
        shared.notify();
        worker.join().unwrap();
        assert_eq!(pending, 0);
    }
}

//! One reader on the calling thread, with optional concurrent computation.
use super::{ComputeError, zeros};
use libellula_core::MatVecPlan;
use std::io;
use std::sync::Arc;
use std::sync::mpsc::sync_channel;
use std::thread;
use std::time::{Duration, Instant};

/// Totals for one matrix. Overlap is included in both read and compute.
/// Compute includes any row worker startup. Allocation, prefetch startup,
/// block handoff and rewind are outside both phases.
#[derive(Debug, Default, Clone, Copy)]
pub struct Timings {
    pub read: Duration,
    pub compute: Duration,
    pub overlap: Duration,
}

type Load<'a> = dyn FnMut(&mut [u8], usize) -> io::Result<()> + 'a;
type Compute<'a> = dyn FnMut(&Arc<Vec<u8>>, &mut [f32]) -> io::Result<()> + Send + 'a;

pub(super) fn execute(
    plan: MatVecPlan,
    batch: usize,
    timed: bool,
    load: &mut Load<'_>,
    compute: &mut Compute<'_>,
) -> Result<(Vec<f32>, Timings), ComputeError> {
    let mut output = zeros(plan.matrix().rows() * batch)?;
    let size = plan.block_rows() * plan.row_bytes();
    let mut block = Arc::new(zeros(size)?);
    let mut times = Timings::default();
    if plan.buffers() == 1 {
        for results in output.chunks_mut(plan.block_rows() * batch) {
            let active =
                &mut Arc::get_mut(&mut block).unwrap()[..results.len() / batch * plan.row_bytes()];
            let start = timed.then(Instant::now);
            load(active, results.len() / batch)?;
            let mid = timed.then(Instant::now);
            compute(&block, results).map_err(ComputeError::Worker)?;
            if let (Some(start), Some(mid)) = (start, mid) {
                times.read += mid - start;
                times.compute += mid.elapsed();
            }
        }
    } else {
        let spare = Arc::new(zeros(size)?);
        let (free_tx, free) = sync_channel(2);
        let (ready_tx, ready) = sync_channel::<(Arc<Vec<u8>>, Option<(Instant, Instant)>)>(1);
        free_tx.send(block).unwrap();
        free_tx.send(spare).unwrap();
        // Channels transfer ownership, never copies. On a failed read the
        // producer drops its sender and the scoped worker drains and exits.
        let results = output.chunks_mut(plan.block_rows() * batch);
        times = thread::scope(|scope| -> Result<_, ComputeError> {
            let worker = thread::Builder::new()
                .spawn_scoped(scope, move || {
                    let mut times = Timings::default();
                    let mut previous = None;
                    for (results, (block, read)) in results.zip(ready) {
                        let start = timed.then(Instant::now);
                        compute(&block, results)?;
                        if let (Some((a, b)), Some(start)) = (read, start) {
                            let end = Instant::now();
                            times.read += b - a;
                            times.compute += end - start;
                            // With two buffers only the preceding compute interval
                            // can intersect this read. Exclude time in queues.
                            if let Some((c, d)) = previous {
                                times.overlap += b.min(d).saturating_duration_since(a.max(c));
                            }
                            previous = Some((start, end));
                        }
                        // Both buffers fit even if the reader has just failed.
                        let _ = free_tx.send(block);
                    }
                    Ok(times)
                })
                .map_err(ComputeError::Worker)?;
            let mut remaining = plan.matrix().rows();
            // If a row worker failed, its receiver closes. Finish by
            // propagating the scoped worker's error rather than panicking.
            for mut block in free.iter().take(plan.blocks()) {
                let n = remaining.min(plan.block_rows());
                let active = &mut Arc::get_mut(&mut block).unwrap()[..n * plan.row_bytes()];
                let start = timed.then(Instant::now);
                load(active, n)?;
                let interval = start.map(|t| (t, Instant::now()));
                let _ = ready_tx.send((block, interval));
                remaining -= n;
            }
            drop(ready_tx);
            worker.join().unwrap().map_err(ComputeError::Worker)
        })?;
    }
    Ok((output, times))
}

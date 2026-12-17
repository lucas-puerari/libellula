//! Online I/O selection for repeated projections under one tensor budget.
use super::kernel::{Kernel, row_kernel};
use super::matvec::{packed_rows, run, validate};
use super::{ComputeError, Timings, zeros};
use libellula_core::{MatVecPlan, Matrix, PlanError, WeightFormat};
use std::io::Read;
use std::time::{Duration, Instant};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum IoPolicy {
    #[default]
    Sequential,
    Prefetch,
    Adaptive,
}

// Ignore small changes and require two independent wins. Recheck even if
// the current mode remains fast, as storage/cache conditions can change.
const MARGIN_PERCENT: u128 = 3;
const HOLD_RUNS: usize = 64;

#[derive(Debug)]
enum State {
    Fixed,
    Baseline,
    Trial(Duration),
    Hold(usize),
}

/// Keep one instance per repeated workload (source, shape, kernel and budget).
/// A successful call consumes exactly one matrix. Reposition the streams
/// before each call. Errors leave the scheduling state unchanged.
#[derive(Debug)]
pub struct IoScheduler {
    sequential: MatVecPlan,
    ahead: MatVecPlan,
    preferred: MatVecPlan,
    state: State,
    wins: u8,
    losses: u8,
}

impl IoScheduler {
    pub fn new(
        matrix: Matrix,
        format: WeightFormat,
        budget: usize,
        policy: IoPolicy,
    ) -> Result<Self, PlanError> {
        let sequential = matrix.plan_for(format, budget)?;
        let ahead = sequential.with_prefetch();
        let mut scheduler = Self {
            sequential,
            ahead,
            preferred: sequential,
            state: State::Fixed,
            wins: 0,
            losses: 0,
        };
        match policy {
            IoPolicy::Prefetch => scheduler.preferred = ahead,
            IoPolicy::Adaptive if ahead.buffers() == 2 => scheduler.state = State::Baseline,
            _ => {}
        }
        Ok(scheduler)
    }

    /// Last completed decision. Initially sequential in adaptive mode.
    pub fn preferred_plan(&self) -> MatVecPlan {
        self.preferred
    }

    /// The actual plan for the next operation, including any trial.
    pub fn next_plan(&self) -> MatVecPlan {
        match self.state {
            State::Baseline => self.sequential,
            State::Trial(_) => self.ahead,
            State::Hold(_) | State::Fixed => self.preferred,
        }
    }

    /// Run one projection, including workspace and worker costs in the
    /// decision. Rewind and output verification stay outside the comparison.
    pub fn execute(
        &mut self,
        streams: &mut [&mut dyn Read],
        input: &[f32],
        kernel: Kernel,
    ) -> Result<(Vec<f32>, Timings), ComputeError> {
        self.execute_with_threads(streams, input, kernel, 1)
    }

    /// Set a limit of 1 to 64 compute threads per block, including the
    /// coordinating thread. Small blocks use fewer workers. Prefetch
    /// uses a separate reader in addition to the compute threads.
    pub fn execute_with_threads(
        &mut self,
        streams: &mut [&mut dyn Read],
        input: &[f32],
        kernel: Kernel,
        threads: usize,
    ) -> Result<(Vec<f32>, Timings), ComputeError> {
        let start = Instant::now();
        let (output, timings) = run(self.next_plan(), streams, input, kernel, true, threads)?;
        self.observe(start.elapsed(), timings);
        Ok((output, timings))
    }

    /// Read a complete single-stream matrix directly from a caller-owned
    /// cache entry. The only tensor allocated here is the result vector.
    /// The caller budgets resident bytes. Hits leave scheduling unchanged.
    pub fn execute_resident(
        &self,
        packed: &[u8],
        input: &[f32],
        kernel: Kernel,
        threads: usize,
    ) -> Result<(Vec<f32>, Timings), ComputeError> {
        let plan = self.sequential;
        validate(plan, input, threads)?;
        let dot = row_kernel(plan.format(), kernel)?;
        if packed.len() != plan.weight_bytes() {
            return Err(ComputeError::Layout(plan.format()));
        }
        let mut output = zeros(plan.matrix().rows())?;
        let start = Instant::now();
        packed_rows(plan, dot, input, threads, packed, &mut output)
            .map_err(ComputeError::Worker)?;
        let timings = Timings {
            compute: start.elapsed(),
            ..Timings::default()
        };
        Ok((output, timings))
    }

    /// For external executors or replay, submit one successful observation
    /// of next_plan(). execute() already does this for the built-in executor.
    pub fn observe(&mut self, elapsed: Duration, timings: Timings) {
        match self.state {
            State::Fixed => {}
            State::Hold(1) => self.state = State::Baseline,
            State::Hold(left) => self.state = State::Hold(left - 1),
            State::Baseline => {
                // Even perfect overlap can hide at most the shorter phase.
                let possible = timings.read.min(timings.compute);
                if significant(possible, elapsed) {
                    self.state = State::Trial(elapsed);
                } else {
                    self.vote(false);
                }
            }
            State::Trial(baseline) => {
                // Count only gains supported by measured overlap. A slower
                // run never wins, even if it hides most of the reads.
                let gain = baseline.saturating_sub(elapsed).min(timings.overlap);
                self.vote(significant(gain, baseline));
            }
        }
    }

    fn vote(&mut self, faster: bool) {
        if faster {
            self.wins += 1;
        } else {
            self.losses += 1;
        }
        if self.wins == 2 || self.losses == 2 {
            self.preferred = if self.wins == 2 {
                self.ahead
            } else {
                self.sequential
            };
            self.wins = 0;
            self.losses = 0;
            self.state = State::Hold(HOLD_RUNS);
        } else {
            self.state = State::Baseline;
        }
    }
}

fn significant(gain: Duration, baseline: Duration) -> bool {
    gain.as_nanos() * 100 > baseline.as_nanos() * MARGIN_PERCENT
}

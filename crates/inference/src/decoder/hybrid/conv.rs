//! Depthwise convolution over the current and earlier positions.
use std::collections::VecDeque;

pub(super) struct CausalConv {
    /// `kernel` weights per channel, oldest position first.
    weights: Vec<f32>,
    kernel: usize,
    /// Distance between the positions the kernel reads.
    dilation: usize,
    /// Current and earlier inputs, newest first. Earlier than the first
    /// position the input is zero.
    history: VecDeque<Vec<f32>>,
}

impl CausalConv {
    pub fn new(weights: Vec<f32>, kernel: usize, dilation: usize) -> Self {
        Self {
            weights,
            kernel,
            dilation,
            history: VecDeque::new(),
        }
    }

    /// Convolve at the next position, whose input is `row`.
    pub fn push(&mut self, row: Vec<f32>) -> Vec<f32> {
        let mut output = vec![0.0; row.len()];
        self.history.truncate((self.kernel - 1) * self.dilation);
        self.history.push_front(row);
        for (age, input) in self.history.iter().step_by(self.dilation).enumerate() {
            let tap = self.kernel - 1 - age;
            let weights = self.weights[tap..].iter().step_by(self.kernel);
            for ((o, w), v) in output.iter_mut().zip(weights).zip(input) {
                *o = w.mul_add(*v, *o);
            }
        }
        output
    }
}

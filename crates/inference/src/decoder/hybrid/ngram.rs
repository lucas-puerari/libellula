//! Hashed n-gram embeddings added to every residual stream of one layer.
use super::conv::CausalConv;
use super::grouped_norm;
use super::settings::{self, Settings};
use crate::Result;
use crate::decoder::config::Config;
use crate::decoder::math::{sigmoid, silu};
use crate::weights::source::Source;
use crate::weights::{Projection, Runtime, Weights, apply_shared};
use libellula_cpu::dot;

pub(super) struct Ngram<'a> {
    /// Read by row: the table is large and each token uses a few rows.
    table: Projection<'a>,
    key: Projection<'a>,
    value: Projection<'a>,
    key_norm: Vec<f32>,
    query_norm: Vec<f32>,
    conv_norm: Vec<f32>,
    conv: CausalConv,
    /// The tokens before the next one, newest first.
    context: Vec<u32>,
}

impl<'a> Ngram<'a> {
    pub fn load(weights: &Weights<'a>, source: &Source, c: &Config, s: &Settings) -> Result<Self> {
        let n = &s.ngram;
        let name = |part: &str| format!("blk.{}.{part}.weight", n.layer);
        let wide = s.streams * c.dim;
        let table = "per_layer_token_embd.weight";
        let rows = weights.rows(table)?;
        if n.ranges.iter().any(|&(first, count)| first + count > rows) {
            return Err("n-gram hash ranges exceed the embedding table".into());
        }
        let kernel =
            weights.vector(source, &name("ple_conv1d"), &[n.kernel as u64, wide as u64])?;
        Ok(Self {
            table: weights.projection(table, n.width, rows as usize)?,
            key: weights.projection(&name("ple_key"), c.dim, wide)?,
            value: weights.projection(&name("ple_value"), c.dim, c.dim)?,
            key_norm: weights.norm(source, &name("ple_norm_key"), wide)?,
            query_norm: weights.norm(source, &name("ple_norm_query"), wide)?,
            conv_norm: weights.norm(source, &name("ple_norm_conv"), wide)?,
            conv: CausalConv::new(kernel, n.kernel, n.size),
            context: vec![n.reset; n.size - 1],
        })
    }

    /// Add the embedding of the n-grams ending at each of `tokens`.
    pub fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        s: &settings::Ngram,
        tokens: &[u32],
        x: &mut [Vec<f32>],
    ) -> Result<()> {
        let mut embedded = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let mut row = Vec::with_capacity(c.dim);
            for index in hash_rows(s, token, &self.context) {
                row.extend(self.table.embedding(runtime, index)?);
            }
            embedded.push(row);
            self.context.rotate_right(1);
            self.context[0] = token;
        }
        let mut parts = apply_shared(runtime, &mut [&mut self.key, &mut self.value], &embedded)?;
        let values = parts.pop().unwrap();
        let keys = parts.pop().unwrap();
        for ((x, key), value) in x.iter_mut().zip(keys).zip(values) {
            let key = grouped_norm(&key, &self.key_norm, c.dim, c.eps);
            let query = grouped_norm(x, &self.query_norm, c.dim, c.eps);
            let mut gated = Vec::with_capacity(x.len());
            for (k, q) in key.chunks_exact(c.dim).zip(query.chunks_exact(c.dim)) {
                let score = dot(k, q) / (c.dim as f32).sqrt();
                let gate = sigmoid(score.abs().max(1e-6).sqrt().copysign(score));
                gated.extend(value.iter().map(|v| v * gate));
            }
            let normalized = grouped_norm(&gated, &self.conv_norm, c.dim, c.eps);
            let convolved = self.conv.push(normalized);
            for ((x, g), v) in x.iter_mut().zip(gated).zip(convolved) {
                *x += g + silu(v);
            }
        }
        Ok(())
    }
}

/// Table rows of the 2-gram up to the longest n-gram ending at `token`,
/// after `context` (newest first). A reset token hides everything before it.
fn hash_rows(s: &settings::Ngram, token: u32, context: &[u32]) -> Vec<u32> {
    let per_size = s.ranges.len() / (s.size - 1);
    let mut mixed = u64::from(token).wrapping_mul(s.multipliers[0]);
    let mut cut = false;
    let mut rows = Vec::with_capacity(s.ranges.len());
    for ((&previous, multiplier), ranges) in context
        .iter()
        .zip(&s.multipliers[1..])
        .zip(s.ranges.chunks_exact(per_size))
    {
        cut |= previous == s.reset;
        let previous = if cut { s.reset } else { previous };
        mixed ^= u64::from(previous).wrapping_mul(*multiplier);
        // Ranges are validated to end within u32.
        rows.extend(
            ranges
                .iter()
                .map(|&(first, count)| (first + mixed % count) as u32),
        );
    }
    rows
}

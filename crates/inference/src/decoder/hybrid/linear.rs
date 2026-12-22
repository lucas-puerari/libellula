//! Gated linear attention: each value head keeps a square matrix that
//! decays, is corrected toward the current value and is read by the query.
use super::conv::CausalConv;
use super::settings;
use crate::Result;
use crate::decoder::math::{dot, rms_norm_heads, sigmoid, silu};
use crate::weights::source::Source;
use crate::weights::{Projection, Runtime, Weights};
use std::sync::{Arc, Mutex};

pub(super) struct Linear<'a> {
    /// Queries, keys and values, then the output gate.
    packed: Projection<'a>,
    /// Update rate, then decay, one of each per value head.
    rates: Projection<'a>,
    output: Projection<'a>,
    conv: CausalConv,
    decay_bias: Vec<f32>,
    decay_scale: Vec<f32>,
    norm: Vec<f32>,
    heads: Arc<Vec<Mutex<Head>>>,
}

/// One value head: its matrix, with a row per value channel, and the
/// outputs of the current chunk.
struct Head {
    matrix: Vec<f32>,
    output: Vec<f32>,
}

/// One position's inputs after the convolution.
struct Position {
    queries: Vec<f32>,
    keys: Vec<f32>,
    values: Vec<f32>,
    decay: Vec<f32>,
    rate: Vec<f32>,
}

impl<'a> Linear<'a> {
    pub fn load(
        weights: &Weights<'a>,
        source: &Source,
        s: &settings::Linear,
        dim: usize,
        layer: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let vector = |part: &str, len| weights.norm(source, &name(part), len);
        let (channels, values) = (s.channels(), s.values());
        let shape = [s.kernel as u64, channels as u64];
        let kernel = weights.vector(source, &name("ssm_conv1d.weight"), &shape)?;
        let head = || Head {
            matrix: vec![0.0; s.width * s.width],
            output: Vec::new(),
        };
        Ok(Self {
            packed: weights.projection(&name("attn_qkv_gate.weight"), dim, channels + values)?,
            rates: weights.projection(&name("ssm_beta_alpha.weight"), dim, 2 * s.value_heads)?,
            output: weights.projection(&name("ssm_out.weight"), values, dim)?,
            conv: CausalConv::new(kernel, s.kernel, 1),
            decay_bias: vector("ssm_dt.bias", s.value_heads)?,
            decay_scale: vector("ssm_a", s.value_heads)?,
            norm: vector("ssm_norm.weight", s.width)?,
            heads: Arc::new((0..s.value_heads).map(|_| Mutex::new(head())).collect()),
        })
    }

    pub fn forward(
        &mut self,
        runtime: &mut Runtime,
        s: &settings::Linear,
        x: &[Vec<f32>],
        eps: f32,
    ) -> Result<Vec<Vec<f32>>> {
        let mut packed = self.packed.apply(runtime, x)?;
        let rates = self.rates.apply(runtime, x)?;
        let mut gates = Vec::with_capacity(x.len());
        let mut positions = Vec::with_capacity(x.len());
        for (row, mut rate) in packed.iter_mut().zip(rates) {
            gates.push(row.split_off(s.channels()));
            let mut queries = self.conv.push(std::mem::take(row));
            queries.iter_mut().for_each(|v| *v = silu(*v));
            let mut keys = queries.split_off(s.width * s.key_heads);
            let values = keys.split_off(s.width * s.key_heads);
            unit_heads(&mut queries, s.width, eps);
            unit_heads(&mut keys, s.width, eps);
            let mut decay = rate.split_off(s.value_heads);
            for ((d, bias), scale) in decay
                .iter_mut()
                .zip(&self.decay_bias)
                .zip(&self.decay_scale)
            {
                *d = (softplus(*d + bias) * scale).exp();
            }
            rate.iter_mut().for_each(|v| *v = sigmoid(*v));
            positions.push(Position {
                queries,
                keys,
                values,
                decay,
                rate,
            });
        }
        let (width, key_heads) = (s.width, s.key_heads);
        let heads = self.heads.clone();
        let task = move |h: usize| {
            let head = &mut *heads[h].lock().unwrap();
            head.output.clear();
            for p in &positions {
                let key = h % key_heads * width;
                let value = h * width;
                update_head(
                    head,
                    &p.queries[key..key + width],
                    &p.keys[key..key + width],
                    &p.values[value..value + width],
                    p.decay[h],
                    p.rate[h],
                );
            }
        };
        match &mut runtime.pool {
            Some(pool) => pool.parallel_for(s.value_heads, pool.threads(), Arc::new(task)),
            None => (0..s.value_heads).for_each(task),
        }
        let mut attended = vec![Vec::with_capacity(s.values()); x.len()];
        for head in self.heads.iter() {
            let head = head.lock().unwrap();
            for (row, part) in attended.iter_mut().zip(head.output.chunks_exact(width)) {
                row.extend_from_slice(part);
            }
        }
        for (row, gate) in attended.iter_mut().zip(gates) {
            rms_norm_heads(row, &self.norm, eps);
            for (v, g) in row.iter_mut().zip(gate) {
                *v *= sigmoid(g);
            }
        }
        self.output.apply(runtime, &attended)
    }
}

/// Decay the matrix, move what it returns for `key` toward `value`, then
/// append what it returns for `query`.
fn update_head(head: &mut Head, query: &[f32], key: &[f32], value: &[f32], decay: f32, rate: f32) {
    let scale = (key.len() as f32).sqrt().recip();
    for (row, v) in head.matrix.chunks_exact_mut(key.len()).zip(value) {
        row.iter_mut().for_each(|m| *m *= decay);
        let delta = (v - dot(row, key)) * rate;
        for (m, k) in row.iter_mut().zip(key) {
            *m = delta.mul_add(*k, *m);
        }
        head.output.push(dot(row, query) * scale);
    }
}

/// Scale each head to unit length.
fn unit_heads(x: &mut [f32], width: usize, eps: f32) {
    for head in x.chunks_exact_mut(width) {
        let squares: f64 = head.iter().map(|&v| f64::from(v).powi(2)).sum();
        let inverse = (squares + f64::from(eps)).sqrt().recip() as f32;
        head.iter_mut().for_each(|v| *v *= inverse);
    }
}

fn softplus(x: f32) -> f32 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

//! The Qwen4 decoder: several residual streams mixed before each block
//! (hyper-connections), linear attention in most layers, hashed n-gram
//! embeddings in one layer, and experts plus a gated shared expert.
//!
//! The full-attention layers select positions sparsely only beyond
//! `Settings::attention_budget`, which the generation loop refuses, so here
//! they attend to every earlier position.
mod conv;
mod linear;
mod ngram;
pub(crate) mod settings;

use crate::Result;
use crate::decoder::config::Config;
use crate::decoder::layer::{Ffn, attention, gated_ffn};
use crate::decoder::math::{KvCache, dot, rms_norm, rms_norm_heads, rotate, sigmoid, silu, swiglu};
use crate::weights::source::Source;
use crate::weights::{Projection, Runtime, Weights, apply_shared};
use linear::Linear;
use ngram::Ngram;
use settings::Settings;

pub(crate) struct Hybrid<'a> {
    settings: &'a Settings,
    layers: Vec<Layer<'a>>,
    head: Mixer<'a>,
}

struct Layer<'a> {
    ngram: Option<Ngram<'a>>,
    attention_mixer: Mixer<'a>,
    attention: Attention<'a>,
    ffn_mixer: Mixer<'a>,
    ffn: Ffn<'a>,
    shared_gate: Vec<f32>,
    shared: [Projection<'a>; 3],
}

enum Attention<'a> {
    Linear(Box<Linear<'a>>),
    Full(Box<Full<'a>>),
}

impl<'a> Hybrid<'a> {
    pub fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        s: &'a Settings,
        capacity: usize,
    ) -> Result<Self> {
        let layers = (0..c.layers)
            .map(|i| Layer::load(weights, source, c, s, i, capacity))
            .collect::<Result<_>>()?;
        let head = Mixer::load(weights, source, c, s, "output_hc", "down", s.rank)?;
        Ok(Self {
            settings: s,
            layers,
            head,
        })
    }

    /// Run a chunk of positions, each a concatenation of residual streams.
    pub fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        tokens: &[u32],
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        // Every residual stream starts from the embedding.
        x.iter_mut()
            .for_each(|row| *row = row.repeat(self.settings.streams));
        for layer in &mut self.layers {
            layer.forward(runtime, c, self.settings, tokens, x, pos)?;
        }
        Ok(())
    }

    /// Mix the streams of one position into the input of the output matrix.
    pub fn finish(&mut self, runtime: &mut Runtime, c: &Config, x: Vec<f32>) -> Result<Vec<f32>> {
        let (mut mixed, _) = self.head.mix(runtime, c, &[x])?;
        Ok(mixed.pop().unwrap())
    }
}

impl<'a> Layer<'a> {
    fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        s: &Settings,
        layer: usize,
        capacity: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let mixer = |part: &str| {
            let rows = s.rank + s.streams;
            Mixer::load(
                weights,
                source,
                c,
                s,
                &format!("blk.{layer}.{part}"),
                "down_inject",
                rows,
            )
        };
        let hidden = s.shared_hidden;
        Ok(Self {
            ngram: if s.ngram.layer == layer {
                Some(Ngram::load(weights, source, c, s)?)
            } else {
                None
            },
            attention_mixer: mixer("hc_attn")?,
            attention: if s.linear_layers[layer] {
                let linear = Linear::load(weights, source, &s.linear, c.dim, layer)?;
                Attention::Linear(Box::new(linear))
            } else {
                Attention::Full(Box::new(Full::load(weights, source, c, layer, capacity)?))
            },
            ffn_mixer: mixer("hc_ffn")?,
            ffn: Ffn::load(weights, source, c, layer)?,
            shared_gate: weights.norm(source, &name("ffn_gate_inp_shexp"), c.dim)?,
            shared: [
                weights.projection(&name("ffn_gate_shexp"), c.dim, hidden)?,
                weights.projection(&name("ffn_up_shexp"), c.dim, hidden)?,
                weights.projection(&name("ffn_down_shexp"), hidden, c.dim)?,
            ],
        })
    }

    fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        s: &Settings,
        tokens: &[u32],
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        if let Some(ngram) = &mut self.ngram {
            ngram.forward(runtime, c, &s.ngram, tokens, x)?;
        }
        let (mixed, scatter) = self.attention_mixer.mix(runtime, c, x)?;
        let output = match &mut self.attention {
            Attention::Linear(linear) => linear.forward(runtime, &s.linear, &mixed, c.eps)?,
            Attention::Full(full) => full.forward(runtime, c, &mixed, pos)?,
        };
        add_streams(x, &output, &scatter);

        let (mixed, scatter) = self.ffn_mixer.mix(runtime, c, x)?;
        let mut output = self.ffn.apply(runtime, &mixed)?;
        let shared = gated_ffn(runtime, &mut self.shared, &mixed, swiglu)?;
        for ((output, shared), input) in output.iter_mut().zip(shared).zip(&mixed) {
            let gate = sigmoid(dot(&self.shared_gate, input));
            for (o, v) in output.iter_mut().zip(shared) {
                *o += gate * v;
            }
        }
        add_streams(x, &output, &scatter);
        Ok(())
    }
}

/// One row per position of a chunk.
type Rows = Vec<Vec<f32>>;

/// Averages the normalized residual streams through a low-rank gate. A
/// block's mixer also gives the weights that add its output to each stream.
struct Mixer<'a> {
    norm: Vec<f32>,
    down: Projection<'a>,
    up: Projection<'a>,
    streams: usize,
    rank: usize,
}

impl<'a> Mixer<'a> {
    fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        s: &Settings,
        prefix: &str,
        down: &str,
        rows: usize,
    ) -> Result<Self> {
        let wide = s.streams * c.dim;
        Ok(Self {
            norm: weights.norm(source, &format!("{prefix}_norm.weight"), wide)?,
            down: weights.projection(&format!("{prefix}_{down}.weight"), wide, rows)?,
            up: weights.projection(&format!("{prefix}_up.weight"), s.rank, wide)?,
            streams: s.streams,
            rank: s.rank,
        })
    }

    /// The mixed input of each position and its stream weights, which are
    /// empty for the output head.
    fn mix(&mut self, runtime: &mut Runtime, c: &Config, x: &[Vec<f32>]) -> Result<(Rows, Rows)> {
        let mean = (self.streams as f32).recip();
        let norm: Vec<_> = x
            .iter()
            .map(|row| grouped_norm(row, &self.norm, c.dim, c.eps))
            .collect();
        let mut low = self.down.apply(runtime, &norm)?;
        let mut scatter = Vec::with_capacity(x.len());
        for row in &mut low {
            let mut weights = row.split_off(self.rank);
            row.iter_mut().for_each(|v| *v = silu(*v * mean));
            // An injection of zero adds the block output unchanged.
            weights
                .iter_mut()
                .for_each(|v| *v = 2.0 * sigmoid(*v * mean));
            scatter.push(weights);
        }
        let gates = self.up.apply(runtime, &low)?;
        let mixed = norm.iter().zip(&gates).map(|(row, gate)| {
            let mut mixed = vec![0.0; c.dim];
            for (stream, gate) in row.chunks_exact(c.dim).zip(gate.chunks_exact(c.dim)) {
                for ((m, v), g) in mixed.iter_mut().zip(stream).zip(gate) {
                    *m += v * sigmoid(*g) * mean;
                }
            }
            mixed
        });
        Ok((mixed.collect(), scatter))
    }
}

/// Normalize each residual stream with its own weights.
fn grouped_norm(x: &[f32], weight: &[f32], dim: usize, eps: f32) -> Vec<f32> {
    x.chunks_exact(dim)
        .zip(weight.chunks_exact(dim))
        .flat_map(|(stream, weight)| rms_norm(stream, weight, eps))
        .collect()
}

/// Add a block's output to every stream, scaled by the stream's weight.
fn add_streams(x: &mut [Vec<f32>], output: &[Vec<f32>], scatter: &[Vec<f32>]) {
    for ((row, output), weights) in x.iter_mut().zip(output).zip(scatter) {
        for (stream, weight) in row.chunks_exact_mut(output.len()).zip(weights) {
            for (v, o) in stream.iter_mut().zip(output) {
                *v = weight.mul_add(*o, *v);
            }
        }
    }
}

/// Attention over every earlier position, with an output gate that the
/// query projection returns after each head's query.
struct Full<'a> {
    q: Projection<'a>,
    k: Projection<'a>,
    v: Projection<'a>,
    output: Projection<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    cache: KvCache,
}

impl<'a> Full<'a> {
    fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        layer: usize,
        capacity: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let (q, kv) = (c.heads * c.width, c.kv_heads * c.width);
        Ok(Self {
            q: weights.projection(&name("attn_q"), c.dim, 2 * q)?,
            k: weights.projection(&name("attn_k"), c.dim, kv)?,
            v: weights.projection(&name("attn_v"), c.dim, kv)?,
            output: weights.projection(&name("attn_output"), q, c.dim)?,
            q_norm: weights.norm(source, &name("attn_q_norm"), c.width)?,
            k_norm: weights.norm(source, &name("attn_k_norm"), c.width)?,
            cache: KvCache::new(kv, capacity),
        })
    }

    fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        x: &[Vec<f32>],
        pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut qkv = apply_shared(runtime, &mut [&mut self.q, &mut self.k, &mut self.v], x)?;
        let values = qkv.pop().unwrap();
        let mut keys = qkv.pop().unwrap();
        let mut queries = Vec::with_capacity(x.len());
        let mut gates = Vec::with_capacity(x.len());
        for (i, packed) in qkv.pop().unwrap().iter().enumerate() {
            let (mut query, mut gate) = (Vec::new(), Vec::new());
            for head in packed.chunks_exact(2 * c.width) {
                query.extend_from_slice(&head[..c.width]);
                gate.extend_from_slice(&head[c.width..]);
            }
            for (heads, norm) in [(&mut query, &self.q_norm), (&mut keys[i], &self.k_norm)] {
                rms_norm_heads(heads, norm, c.eps);
                rotate(
                    heads,
                    c.width,
                    pos + i,
                    &c.frequencies,
                    c.magnitude,
                    c.rope_layout,
                );
            }
            self.cache.append(&keys[i], &values[i]);
            queries.push(query);
            gates.push(gate);
        }
        let pool = runtime.pool.as_mut();
        let mut attended = attention(pool, &self.cache, queries, pos, None, c);
        for (row, gate) in attended.iter_mut().zip(gates) {
            for (v, g) in row.iter_mut().zip(gate) {
                *v *= sigmoid(g);
            }
        }
        self.output.apply(runtime, &attended)
    }
}

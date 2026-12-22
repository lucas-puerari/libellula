//! The decoders Libellula implements: hyperparameters, the uniform layer
//! (attention and a dense or mixture-of-experts feed-forward block), the
//! decoders of Gemma 4 and Qwen4 and their numerics.

pub(crate) mod config;
mod gemma;
mod hybrid;
mod layer;
pub mod math;

use crate::Result;
use crate::weights::source::Source;
use crate::weights::{Runtime, Weights};
use config::Config;
use gemma::Gemma;
use hybrid::Hybrid;
use layer::Layer;
use math::rms_norm;

/// The layers between the token embedding and the output matrix.
pub(crate) enum Decoder<'a> {
    Uniform {
        layers: Vec<Layer<'a>>,
        final_norm: Vec<f32>,
    },
    Gemma(Box<Gemma<'a>>),
    Hybrid(Box<Hybrid<'a>>),
}

impl<'a> Decoder<'a> {
    pub fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &'a Config,
        capacity: usize,
    ) -> Result<Self> {
        if let Some(settings) = &c.hybrid {
            let hybrid = Hybrid::load(weights, source, c, settings, capacity)?;
            return Ok(Self::Hybrid(Box::new(hybrid)));
        }
        if let Some(settings) = &c.gemma {
            let gemma = Gemma::load(weights, source, c, settings, capacity)?;
            return Ok(Self::Gemma(Box::new(gemma)));
        }
        Ok(Self::Uniform {
            final_norm: weights.norm(source, "output_norm.weight", c.dim)?,
            layers: (0..c.layers)
                .map(|i| Layer::load(weights, source, c, i, capacity))
                .collect::<Result<_>>()?,
        })
    }

    /// Run a chunk of token embeddings starting at absolute position `pos`
    /// and return the residual state of each.
    pub fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        tokens: &[u32],
        mut x: Vec<Vec<f32>>,
        pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Hybrid(hybrid) => hybrid.forward(runtime, c, tokens, &mut x, pos)?,
            Self::Gemma(gemma) => gemma.forward(runtime, c, &mut x, pos)?,
            Self::Uniform { layers, .. } => {
                if c.glimmer {
                    let ones = vec![1.0; c.dim];
                    x.iter_mut()
                        .for_each(|row| *row = rms_norm(row, &ones, c.eps));
                }
                for layer in layers {
                    layer.forward(runtime, c, &mut x, pos)?;
                }
            }
        }
        Ok(x)
    }

    /// The input of the output matrix for one position's residual state.
    pub fn finish(&mut self, runtime: &mut Runtime, c: &Config, x: Vec<f32>) -> Result<Vec<f32>> {
        match self {
            Self::Uniform { final_norm, .. } => Ok(rms_norm(&x, final_norm, c.eps)),
            Self::Gemma(gemma) => Ok(gemma.finish(c, &x)),
            Self::Hybrid(hybrid) => hybrid.finish(runtime, c, x),
        }
    }
}

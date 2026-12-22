//! Hyperparameters of a hybrid decoder beyond those of a uniform one.
use crate::{Error, Result};
use libellula_gguf::ModelMetadata;

/// Gated linear attention: key and value heads of one width.
pub(crate) struct Linear {
    pub kernel: usize,
    pub width: usize,
    pub key_heads: usize,
    pub value_heads: usize,
}

impl Linear {
    /// Channels of the packed queries, keys and values.
    pub fn channels(&self) -> usize {
        self.width * (2 * self.key_heads + self.value_heads)
    }

    pub fn values(&self) -> usize {
        self.width * self.value_heads
    }
}

/// Embeddings of the last tokens, hashed into rows of one table.
pub(crate) struct Ngram {
    pub layer: usize,
    pub size: usize,
    pub kernel: usize,
    /// Token that ends a context, also used before the first token.
    pub reset: u32,
    pub multipliers: Vec<u64>,
    /// First row and row count of each hash.
    pub ranges: Vec<(u64, u64)>,
    pub width: usize,
}

pub(crate) struct Settings {
    /// Parallel residual streams, mixed before each block.
    pub streams: usize,
    pub rank: usize,
    pub linear: Linear,
    /// Layers with linear attention. The others attend to every position.
    pub linear_layers: Vec<bool>,
    pub ngram: Ngram,
    pub shared_hidden: usize,
    /// Positions the full-attention layers attend to at most. Up to this
    /// length their sparse selection keeps everything.
    pub attention_budget: usize,
}

const INVALID: &str = "missing or invalid hybrid decoder settings";

impl Settings {
    pub fn parse(meta: &ModelMetadata, arch: &str, layers: usize, dim: usize) -> Result<Self> {
        let int = |name: &str| {
            let value = meta.integers.get(&format!("{arch}.{name}")).copied();
            value
                .filter(|v| (1..=1 << 20).contains(v))
                .map(|v| v as usize)
                .ok_or_else(|| Error::Model(format!("{INVALID}: {name}")))
        };
        let array = |name: &str| {
            let values = meta.arrays.get(&format!("{arch}.{name}"));
            values.ok_or_else(|| Error::Model(format!("{INVALID}: {name}")))
        };
        let token = |name: &str| {
            let value = meta.integers.get(&format!("{arch}.{name}")).copied();
            value.ok_or_else(|| Error::Model(format!("{INVALID}: {name}")))
        };
        let linear = Linear {
            kernel: int("ssm.conv_kernel")?,
            width: int("ssm.state_size")?,
            key_heads: int("ssm.group_count")?,
            value_heads: int("ssm.time_step_rank")?,
        };
        let size = int("ple.ngram_size")?;
        let ranges: Vec<_> = array("ple.head_offsets")?
            .iter()
            .copied()
            .zip(array("ple.head_vocab_sizes")?.iter().copied())
            .collect();
        let &[layer] = array("ple.layers")?.as_slice() else {
            return Err("only one n-gram embedding layer is supported".into());
        };
        let settings = Self {
            streams: int("hyper_connection.count")?,
            rank: int("hyper_connection.low_rank")?,
            linear_layers: array("attention.recurrent_layers")?
                .iter()
                .take(layers)
                .map(|&v| v != 0)
                .collect(),
            ngram: Ngram {
                layer: layer as usize,
                size,
                kernel: int("ple.conv_kernel")?,
                reset: token("ple.eos_token_id")?,
                multipliers: array("ple.layer_multipliers")?.clone(),
                width: int("embedding_length_per_layer_input")?,
                ranges,
            },
            shared_hidden: int("expert_shared_feed_forward_length")?,
            attention_budget: int("attention.indexer.top_k")?,
            linear,
        };
        let (l, n) = (&settings.linear, &settings.ngram);
        let hashes = n.size.saturating_sub(1) * int("ple.heads_per_ngram")?;
        if l.values() != int("ssm.inner_size")?
            || !l.value_heads.is_multiple_of(l.key_heads)
            || l.kernel.max(n.kernel) > 64
            || settings.streams > 64
            || settings.linear_layers.len() != layers
            || !(2..=8).contains(&n.size)
            || n.layer >= layers
            || n.multipliers.len() != n.size
            || n.ranges.len() != hashes
            || n.width * hashes != dim
            || n.ranges
                .iter()
                .any(|&(first, rows)| rows == 0 || first.saturating_add(rows) > u32::MAX.into())
        {
            return Err(INVALID.into());
        }
        Ok(settings)
    }

    /// F32 vectors loaded once: norms, convolution weights and the linear
    /// attention's decay parameters.
    pub fn vectors(&self, dim: usize, width: usize) -> u128 {
        let (l, n) = (&self.linear, &self.ngram);
        let wide = (self.streams * dim) as u128;
        let linear = self.linear_layers.iter().filter(|&&v| v).count() as u128;
        let full = self.linear_layers.len() as u128 - linear;
        let layers = linear + full;
        // Two mixer norms per layer and the shared expert's gate.
        layers * (2 * wide + dim as u128)
            + full * 2 * width as u128
            + linear * (l.kernel * l.channels() + 2 * l.value_heads + l.width) as u128
            + (3 + n.kernel as u128) * wide
            + wide
    }

    /// F32 state carried between tokens: the linear attention matrices and
    /// the convolution histories.
    pub fn state(&self, dim: usize) -> u128 {
        let (l, n) = (&self.linear, &self.ngram);
        let linear = self.linear_layers.iter().filter(|&&v| v).count() as u128;
        linear * ((l.values() * l.width) as u128 + (l.kernel * l.channels()) as u128)
            + (((n.kernel - 1) * n.size + 1) * self.streams * dim) as u128
    }

    /// Widest projection input or output.
    pub fn widest(&self, dim: usize) -> u128 {
        let packed = self.linear.channels() + self.linear.values();
        packed.max(self.streams * dim) as u128
    }

    /// Activations of one position: the residual streams, their normalized
    /// copy, gate and update, and the packed linear attention inputs with
    /// their convolved copy and output.
    pub fn activations(&self, dim: usize) -> u128 {
        4 * (self.streams * dim) as u128
            + 3 * (self.linear.channels() + self.linear.values()) as u128
            + 2 * self.rank as u128
            + 3 * self.shared_hidden as u128
    }
}

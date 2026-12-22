use crate::{
    Result, decoder::gemma, decoder::hybrid::settings::Settings, decoder::math::RopeLayout,
};
use libellula_gguf::{Index, ModelMetadata};

// A dense pre-norm decoder with an explicit head width. The attention
// projection can be wider than the residual stream.
pub(crate) struct Config {
    pub layers: usize,
    /// Blocks after the layers, which predict further tokens. Not used.
    pub prediction_blocks: usize,
    pub dim: usize,
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
    pub context: usize,
    pub eps: f32,
    pub qk_norm: bool,
    /// Qwen2 adds learned biases to the query, key and value projections.
    pub qkv_bias: bool,
    /// Mixture-of-experts layers: experts per layer and experts used per
    /// token. Zero experts means dense feed-forward layers.
    pub experts: usize,
    pub experts_used: usize,
    pub rope_layout: RopeLayout,
    pub frequencies: Vec<f32>,
    pub magnitude: f32,
    /// Muse Glimmer normalizes the embedding and the output of each block,
    /// and gates the attention output with a projection of its input.
    pub glimmer: bool,
    /// Sliding-window attention: the window and the layers that use it.
    /// Only those layers rotate queries and keys.
    window: Option<(usize, Vec<bool>)>,
    pub logit_scale: f32,
    /// Bound of the logits, applied as `cap * tanh(logit / cap)`.
    pub logit_cap: Option<f32>,
    /// Settings of the hybrid Qwen4 decoder.
    pub hybrid: Option<Settings>,
    /// Settings of the Gemma 4 decoder.
    pub gemma: Option<gemma::Settings>,
    original_context: usize,
    temperature: f32,
}

impl Config {
    pub fn parse(index: &Index, meta: &ModelMetadata) -> Result<Self> {
        let arch = index.architecture.as_deref().unwrap_or_default();
        if !matches!(
            arch,
            "gemma4"
                | "mistral3"
                | "llama"
                | "muse-glimmer"
                | "qwen2"
                | "qwen3"
                | "qwen3moe"
                | "qwen4exp"
        ) {
            return Err(format!("unsupported decoder architecture {arch:?}").into());
        }
        let key = |k: &str| format!("{arch}.{k}");
        let int = |k: &str| meta.integers.get(&key(k)).copied().map(|x| x as usize);
        let float = |k: &str, default| meta.floats.get(&key(k)).copied().unwrap_or(default);
        let hybrid = arch == "qwen4exp";
        let gemma = arch == "gemma4";
        let moe = hybrid || arch == "qwen3moe" || (gemma && int("expert_count").is_some());
        let prediction_blocks = int("nextn_predict_layers").unwrap_or(0);
        let layers = int("block_count")
            .unwrap_or(0)
            .saturating_sub(prediction_blocks);
        let dim = int("embedding_length").unwrap_or(0);
        let experts = int("expert_count").unwrap_or(0);
        let experts_used = int("expert_used_count").unwrap_or(0);
        let hidden = if moe {
            if experts_used == 0 || experts_used > experts || experts > 4096 {
                return Err("unsupported expert counts".into());
            }
            int("expert_feed_forward_length").unwrap_or(0)
        } else {
            0
        };
        // Gemma 4 layers have a dense block next to the experts.
        let hidden = if gemma || !moe {
            int("feed_forward_length").unwrap_or(0)
        } else {
            hidden
        };
        let heads = int("attention.head_count").unwrap_or(0);
        let gemma = if gemma {
            Some(gemma::Settings::parse(index, meta, layers, heads)?)
        } else {
            None
        };
        let kv_heads = match &gemma {
            Some(gemma) => gemma.kv_heads(),
            None => int("attention.head_count_kv").unwrap_or(heads),
        };
        let context = int("context_length").unwrap_or(0);
        let width = int("attention.key_length").unwrap_or(dim / heads.max(1));
        let rotary = int("rope.dimension_count").unwrap_or(width);
        let eps = float("attention.layer_norm_rms_epsilon", 0.0);
        let glimmer = arch == "muse-glimmer";
        let mut base = float("rope.freq_base", 10000.0);
        let sliding = int("attention.sliding_window").unwrap_or(0);
        let mut window = None;
        if glimmer {
            // Only the sliding layers rotate, so theirs is the only base.
            base = float("rope.freq_base_swa", base);
            let pattern = meta
                .arrays
                .get(&key("attention.sliding_window_pattern"))
                .filter(|p| p.len() == layers && sliding > 0)
                .ok_or("missing or invalid sliding window settings")?;
            window = Some((sliding, pattern.iter().map(|&v| v != 0).collect()));
        }
        let logit_scale = float("logit_scale", 1.0);
        let logit_cap = Some(float("final_logit_softcapping", 0.0)).filter(|&cap| cap != 0.0);
        let temperature = float("attention.temperature_scale", 0.0);
        let original_context = int("rope.scaling.original_context_length").unwrap_or(context);
        if [
            layers,
            dim,
            hidden,
            heads,
            kv_heads,
            width,
            context,
            original_context,
        ]
        .contains(&0)
            || layers > 4096
            || width > 65536
            || !width.is_multiple_of(2)
            || !heads.is_multiple_of(kv_heads)
            || int("attention.value_length").unwrap_or(width) != width
            || (rotary != width && !hybrid)
            || rotary > width
            || !rotary.is_multiple_of(2)
            || (sliding != 0 && !glimmer && gemma.is_none())
            || !logit_scale.is_finite()
            || logit_cap.is_some_and(|cap| !cap.is_finite() || cap < 0.0)
            || !eps.is_finite()
            || eps <= 0.0
            || !base.is_finite()
            || base <= 1.0
            || !temperature.is_finite()
            || temperature < 0.0
        {
            return Err(
                "unsupported decoder dimensions, normalization or attention settings".into(),
            );
        }
        let scaling = meta
            .strings
            .get(&key("rope.scaling.type"))
            .map(String::as_str);
        let (factor, low, high, magnitude) = match scaling {
            None | Some("none") => (1., 0., 1., 1.),
            Some("yarn") => {
                let factor = float("rope.scaling.factor", 0.);
                let fast = float("rope.scaling.yarn_beta_fast", 32.);
                let slow = float("rope.scaling.yarn_beta_slow", 1.);
                let log_mul = float("rope.scaling.yarn_log_multiplier", 0.);
                if ![factor, fast, slow, log_mul].iter().all(|v| v.is_finite())
                    || factor < 1.
                    || slow <= 0.
                    || fast <= slow
                    || log_mul < 0.
                {
                    return Err("invalid YaRN parameters".into());
                }
                let correction = |rotations| {
                    let cycles: f32 = original_context as f32 / (rotations * std::f32::consts::TAU);
                    width as f32 * cycles.ln() / (2. * base.ln())
                };
                let log = 0.1 * factor.ln();
                (
                    factor,
                    correction(fast).floor().max(0.),
                    correction(slow).ceil(),
                    (1. + log) / (1. + log_mul * log),
                )
            }
            _ => return Err("unsupported RoPE scaling".into()),
        };
        let frequencies = (0..rotary / 2)
            .map(|i| {
                let ramp = ((i as f32 - low) / (high - low).max(0.001)).clamp(0., 1.);
                base.powf(-2. * i as f32 / rotary as f32) * (1. - ramp + ramp / factor)
            })
            .collect();
        Ok(Self {
            layers,
            prediction_blocks,
            dim,
            hidden,
            heads,
            kv_heads,
            width,
            context,
            eps,
            qk_norm: glimmer || matches!(arch, "qwen3" | "qwen3moe"),
            qkv_bias: arch == "qwen2",
            experts: if moe { experts } else { 0 },
            experts_used,
            rope_layout: if hybrid || matches!(arch, "qwen2" | "qwen3" | "qwen3moe") {
                RopeLayout::SplitHalf
            } else {
                RopeLayout::Adjacent
            },
            frequencies,
            magnitude,
            glimmer,
            window,
            logit_scale,
            logit_cap,
            hybrid: if hybrid {
                Some(Settings::parse(meta, arch, layers, dim)?)
            } else {
                None
            },
            gemma,
            original_context,
            temperature,
        })
    }

    /// F32 vectors loaded once: norms, and Qwen2's projection biases.
    pub fn norm_values(&self) -> u128 {
        if let Some(hybrid) = &self.hybrid {
            return hybrid.vectors(self.dim, self.width);
        }
        if let Some(gemma) = &self.gemma {
            return gemma.vectors(self.dim, self.width, self.experts);
        }
        let pairs = 2 * self.layers as u128;
        let blocks = pairs * (1 + u128::from(self.glimmer));
        let biases = (self.heads + 2 * self.kv_heads) as u128 * self.width as u128;
        (blocks + 1) * self.dim as u128
            + pairs * self.width as u128 * u128::from(self.qk_norm)
            + self.layers as u128 * biases * u128::from(self.qkv_bias)
    }

    /// Keys per position in the KV caches of all layers.
    pub fn kv_width(&self) -> usize {
        self.gemma.as_ref().map_or_else(
            || self.kv_heads * self.width * self.cached_layers(),
            gemma::Settings::kv_width,
        )
    }

    /// Layers with a KV cache.
    fn cached_layers(&self) -> usize {
        self.hybrid.as_ref().map_or(self.layers, |h| {
            h.linear_layers.iter().filter(|&&linear| !linear).count()
        })
    }

    /// Tensors of the decoder besides the embedding and output matrices.
    pub fn tensor_count(&self) -> usize {
        if self.hybrid.is_some() {
            // Mixers, experts and shared expert, then the attention, the
            // n-gram layer and table, and the output mixer.
            let full = self.cached_layers();
            return 14 * self.layers + 10 * full + 7 * (self.layers - full) + 7 + 3;
        }
        if let Some(gemma) = &self.gemma {
            return gemma.tensors(self.experts);
        }
        let layer = 9
            + usize::from(self.experts > 0)
            + 3 * usize::from(self.glimmer)
            + 2 * usize::from(self.qk_norm)
            + 3 * usize::from(self.qkv_bias);
        layer * self.layers + 1
    }

    /// Positions a layer attends to, itself included; `None` is all of them.
    pub fn window(&self, layer: usize) -> Option<usize> {
        let (size, layers) = self.window.as_ref()?;
        layers[layer].then_some(*size)
    }

    /// Whether a layer rotates its queries and keys.
    pub fn rotates(&self, layer: usize) -> bool {
        self.window.is_none() || self.window(layer).is_some()
    }

    pub fn attention_scale(&self, position: usize) -> f32 {
        let segment = position / self.original_context;
        (1.0 + self.temperature * (segment as f32).ln_1p()) / (self.width as f32).sqrt()
    }
}

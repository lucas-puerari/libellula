//! The Gemma 4 decoder. Layers alternate between a sliding window and the
//! whole sequence, and the two kinds differ in head width, key-value heads
//! and rotation. Mixture-of-experts layers add routed experts to a dense
//! block, each with its own norms.
use crate::Result;
use crate::decoder::config::Config;
use crate::decoder::layer::{PARALLEL_ATTENTION, add_residual, gated_ffn, mixture};
use crate::decoder::math::{self, KvCache, RopeLayout, gelu_glu, rms_norm, rms_norm_heads, rotate};
use crate::weights::source::Source;
use crate::weights::{Projection, Runtime, Weights, apply_shared};
use libellula_gguf::{Index, ModelMetadata};

/// What distinguishes a layer's attention from the other layers'.
struct Shape {
    kv_heads: usize,
    width: usize,
    window: Option<usize>,
    /// Whether the keys, before their norm, are also the values.
    keys_are_values: bool,
}

pub(crate) struct Settings {
    shapes: Vec<Shape>,
    expert_hidden: usize,
    /// Whether each expert's gate and up rows are stored as one matrix.
    fused_experts: bool,
    base: f32,
    window_base: f32,
}

impl Settings {
    pub fn parse(index: &Index, meta: &ModelMetadata, layers: usize, heads: usize) -> Result<Self> {
        let int = |k: &str| {
            let value = meta.integers.get(&format!("gemma4.{k}"));
            value.copied().unwrap_or(0) as usize
        };
        if int("attention.shared_kv_layers") != 0 || int("embedding_length_per_layer_input") != 0 {
            return Err(
                "Gemma 4 models with shared KV layers or per-layer embeddings are not supported"
                    .into(),
            );
        }
        let array = |k: &str| meta.arrays.get(&format!("gemma4.{k}"));
        let sliding = array("attention.sliding_window_pattern").filter(|p| p.len() == layers);
        let kv_heads = array("attention.head_count_kv")
            .cloned()
            .unwrap_or_else(|| vec![int("attention.head_count_kv") as u64; layers]);
        let window = int("attention.sliding_window");
        let (width, window_width) = (int("attention.key_length"), int("attention.key_length_swa"));
        let float = |k: &str| meta.floats.get(&format!("gemma4.{k}")).copied();
        let base = float("rope.freq_base").unwrap_or(1e6);
        let window_base = float("rope.freq_base_swa").unwrap_or(1e4);
        let valid_kv = |&kv: &u64| kv != 0 && (heads as u64).is_multiple_of(kv);
        let Some(sliding) = sliding.filter(|_| {
            window != 0
                && window_width != 0
                && window_width <= width
                && window_width.is_multiple_of(2)
                && int("attention.value_length_swa") == window_width
                && int("rope.dimension_count_swa") == window_width
                && kv_heads.len() == layers
                && kv_heads.iter().all(valid_kv)
                && window_base.is_finite()
                && window_base > 1.0
        }) else {
            return Err("missing or invalid Gemma 4 attention settings".into());
        };
        let has = |name: &str| index.tensors.iter().any(|t| t.name == name);
        let shapes = sliding.iter().zip(&kv_heads).enumerate();
        Ok(Self {
            shapes: shapes
                .map(|(i, (&slides, &kv))| Shape {
                    kv_heads: kv as usize,
                    width: if slides != 0 { window_width } else { width },
                    window: (slides != 0).then_some(window),
                    keys_are_values: !has(&format!("blk.{i}.attn_v.weight")),
                })
                .collect(),
            expert_hidden: int("expert_feed_forward_length"),
            fused_experts: has("blk.0.ffn_gate_up_exps.weight"),
            base,
            window_base,
        })
    }

    /// The most key-value heads of any layer.
    pub fn kv_heads(&self) -> usize {
        self.shapes.iter().map(|s| s.kv_heads).max().unwrap_or(0)
    }

    /// Values per position in the keys of every layer's KV cache.
    pub fn kv_width(&self) -> usize {
        self.shapes.iter().map(|s| s.kv_heads * s.width).sum()
    }

    /// F32 vectors loaded once: norms, scales and rotation factors.
    pub fn vectors(&self, dim: usize, width: usize, experts: usize) -> u128 {
        let mixture = if experts > 0 { 4 * dim + experts } else { 0 };
        let layers: usize = self
            .shapes
            .iter()
            .map(|s| 4 * dim + 2 * s.width + 1 + mixture)
            .sum();
        // The two frequency tables are half as long as the factors each.
        (layers + dim + 2 * width) as u128
    }

    pub fn tensors(&self, experts: usize) -> usize {
        let mixture = match (experts, self.fused_experts) {
            (0, _) => 0,
            (_, true) => 8,
            (_, false) => 9,
        };
        let shared = self.shapes.iter().filter(|s| s.keys_are_values).count();
        self.shapes.len() * (14 + mixture) - shared + 2
    }
}

struct Experts<'a> {
    pre_norm: Vec<f32>,
    dense_post_norm: Vec<f32>,
    post_norm: Vec<f32>,
    router_scale: Vec<f32>,
    router: Projection<'a>,
    projections: Vec<[Projection<'a>; 3]>,
    /// Multiplier of each expert's output.
    scales: Vec<f32>,
}

struct Layer<'a> {
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attention_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffn_norm: Vec<f32>,
    /// Multiplier of the layer's output, residual included.
    scale: f32,
    q: Projection<'a>,
    k: Projection<'a>,
    v: Option<Projection<'a>>,
    output: Projection<'a>,
    dense: [Projection<'a>; 3],
    experts: Option<Experts<'a>>,
    cache: KvCache,
}

pub(crate) struct Gemma<'a> {
    settings: &'a Settings,
    layers: Vec<Layer<'a>>,
    final_norm: Vec<f32>,
    /// Radians per position of the layers over the whole sequence and of
    /// those over the window.
    frequencies: Vec<f32>,
    window_frequencies: Vec<f32>,
}

impl<'a> Gemma<'a> {
    pub fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &'a Config,
        settings: &'a Settings,
        capacity: usize,
    ) -> Result<Self> {
        let factors = weights.norm(source, "rope_freqs.weight", c.width / 2)?;
        let frequency =
            |base: f32, i: usize, width: usize| base.powf(-2. * i as f32 / width as f32);
        let window_width = settings.shapes.iter().find(|s| s.window.is_some());
        let window_width = window_width.map_or(0, |s| s.width);
        Ok(Self {
            settings,
            layers: settings
                .shapes
                .iter()
                .enumerate()
                .map(|(i, shape)| Layer::load(weights, source, c, settings, i, shape, capacity))
                .collect::<Result<_>>()?,
            final_norm: weights.norm(source, "output_norm.weight", c.dim)?,
            frequencies: factors
                .iter()
                .enumerate()
                .map(|(i, factor)| frequency(settings.base, i, c.width) / factor)
                .collect(),
            window_frequencies: (0..window_width / 2)
                .map(|i| frequency(settings.window_base, i, window_width))
                .collect(),
        })
    }

    pub fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        let scale = (c.dim as f32).sqrt();
        x.iter_mut().flatten().for_each(|v| *v *= scale);
        for (layer, shape) in self.layers.iter_mut().zip(&self.settings.shapes) {
            let frequencies = if shape.window.is_some() {
                &self.window_frequencies
            } else {
                &self.frequencies
            };
            layer.attend(runtime, c, shape, frequencies, x, pos)?;
            let output = layer.feed_forward(runtime, c, x)?;
            add_residual(x, normalize(&output, &layer.post_ffn_norm, c.eps));
            x.iter_mut().flatten().for_each(|v| *v *= layer.scale);
        }
        Ok(())
    }

    pub fn finish(&self, c: &Config, x: &[f32]) -> Vec<f32> {
        rms_norm(x, &self.final_norm, c.eps)
    }
}

impl<'a> Layer<'a> {
    fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        settings: &Settings,
        layer: usize,
        shape: &Shape,
        capacity: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let norm = |part, len| weights.norm(source, &name(part), len);
        let project = |part, cols, rows| weights.projection(&name(part), cols, rows);
        let (q, kv) = (c.heads * shape.width, shape.kv_heads * shape.width);
        Ok(Self {
            q_norm: norm("attn_q_norm", shape.width)?,
            k_norm: norm("attn_k_norm", shape.width)?,
            attention_norm: norm("attn_norm", c.dim)?,
            post_attention_norm: norm("post_attention_norm", c.dim)?,
            ffn_norm: norm("ffn_norm", c.dim)?,
            post_ffn_norm: norm("post_ffw_norm", c.dim)?,
            scale: norm("layer_output_scale", 1)?[0],
            q: project("attn_q", c.dim, q)?,
            k: project("attn_k", c.dim, kv)?,
            v: if shape.keys_are_values {
                None
            } else {
                Some(project("attn_v", c.dim, kv)?)
            },
            output: project("attn_output", q, c.dim)?,
            dense: [
                project("ffn_gate", c.dim, c.hidden)?,
                project("ffn_up", c.dim, c.hidden)?,
                project("ffn_down", c.hidden, c.dim)?,
            ],
            experts: if c.experts > 0 {
                Some(Experts::load(weights, source, c, settings, layer)?)
            } else {
                None
            },
            cache: KvCache::new(kv, capacity),
        })
    }

    fn attend(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        shape: &Shape,
        frequencies: &[f32],
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        let norm = normalize(x, &self.attention_norm, c.eps);
        let mut parts = vec![&mut self.q, &mut self.k];
        parts.extend(&mut self.v);
        let mut projected = apply_shared(runtime, &mut parts, &norm)?.into_iter();
        let mut queries = projected.next().unwrap();
        let mut keys = projected.next().unwrap();
        let mut values = projected.next().unwrap_or_else(|| keys.clone());
        let ones = vec![1.0; shape.width];
        for i in 0..x.len() {
            rms_norm_heads(&mut queries[i], &self.q_norm, c.eps);
            rms_norm_heads(&mut keys[i], &self.k_norm, c.eps);
            rms_norm_heads(&mut values[i], &ones, c.eps);
            for heads in [&mut queries[i], &mut keys[i]] {
                rotate(
                    heads,
                    shape.width,
                    pos + i,
                    frequencies,
                    1.0,
                    RopeLayout::SplitHalf,
                );
            }
            self.cache.append(&keys[i], &values[i]);
        }
        // Normalized queries and keys need no further scaling.
        let attended = math::attend_batch(
            runtime.pool.as_mut(),
            &self.cache,
            queries,
            pos,
            shape.window,
            shape.width,
            vec![1.0; x.len()],
            PARALLEL_ATTENTION,
        );
        let output = self.output.apply(runtime, &attended)?;
        add_residual(x, normalize(&output, &self.post_attention_norm, c.eps));
        Ok(())
    }

    /// The dense block, plus the routed experts if the layer has them.
    fn feed_forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        x: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>> {
        let norm = normalize(x, &self.ffn_norm, c.eps);
        let dense = gated_ffn(runtime, &mut self.dense, &norm, gelu_glu)?;
        let Some(experts) = &mut self.experts else {
            return Ok(dense);
        };
        let mut output = normalize(&dense, &experts.dense_post_norm, c.eps);
        let routed = normalize(x, &experts.router_scale, c.eps);
        let logits = experts.router.apply(runtime, &routed)?;
        let norm = normalize(x, &experts.pre_norm, c.eps);
        let routes: Vec<_> = logits
            .iter()
            .map(|scores| {
                let mut route = math::route(scores, c.experts_used);
                for (expert, weight) in &mut route {
                    *weight *= experts.scales[*expert];
                }
                route
            })
            .collect();
        let mixed = mixture(runtime, &routes, &mut experts.projections, &norm, gelu_glu);
        add_residual(&mut output, normalize(&mixed?, &experts.post_norm, c.eps));
        Ok(output)
    }
}

impl<'a> Experts<'a> {
    fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        settings: &Settings,
        layer: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let norm = |part, len| weights.norm(source, &name(part), len);
        let hidden = settings.expert_hidden;
        let load = |part, cols, rows, parts| {
            weights.expert_parts(&name(part), cols, rows, c.experts, parts)
        };
        let (gates, ups) = if settings.fused_experts {
            // Each expert's gate rows, then its up rows.
            let mut gates = Vec::with_capacity(c.experts);
            let mut ups = Vec::with_capacity(c.experts);
            for (i, half) in load("ffn_gate_up_exps.weight", c.dim, hidden, 2)?
                .into_iter()
                .enumerate()
            {
                [&mut gates, &mut ups][i % 2].push(half);
            }
            (gates, ups)
        } else {
            (
                load("ffn_gate_exps.weight", c.dim, hidden, 1)?,
                load("ffn_up_exps.weight", c.dim, hidden, 1)?,
            )
        };
        let downs = load("ffn_down_exps.weight", hidden, c.dim, 1)?;
        // The router reads the normalized state divided by sqrt(dim).
        let mut router_scale = norm("ffn_gate_inp.scale", c.dim)?;
        let root = (c.dim as f32).sqrt();
        router_scale.iter_mut().for_each(|v| *v /= root);
        Ok(Self {
            pre_norm: norm("pre_ffw_norm_2.weight", c.dim)?,
            dense_post_norm: norm("post_ffw_norm_1.weight", c.dim)?,
            post_norm: norm("post_ffw_norm_2.weight", c.dim)?,
            router_scale,
            router: weights.projection(&name("ffn_gate_inp.weight"), c.dim, c.experts)?,
            projections: gates
                .into_iter()
                .zip(ups)
                .zip(downs)
                .map(|((g, u), d)| [g, u, d])
                .collect(),
            scales: norm("ffn_down_exps.scale", c.experts)?,
        })
    }
}

fn normalize(rows: &[Vec<f32>], weight: &[f32], eps: f32) -> Vec<Vec<f32>> {
    rows.iter().map(|row| rms_norm(row, weight, eps)).collect()
}

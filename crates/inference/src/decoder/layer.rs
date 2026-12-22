//! One decoder layer: attention with a persistent KV cache, then a dense or
//! mixture-of-experts SwiGLU feed-forward block.
use crate::Result;
use crate::decoder::config::Config;
use crate::decoder::math::{self, KvCache, rms_norm, rms_norm_heads, rotate, swiglu};
use crate::weights::source::Source;
use crate::weights::{self, Projection, Runtime, Weights, apply_shared};
use libellula_cpu::CpuPool;

pub(crate) struct Layer<'a> {
    qk_norm: Option<(Vec<f32>, Vec<f32>)>,
    qkv_bias: Option<[Vec<f32>; 3]>,
    attention_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// Muse Glimmer: norms of the attention and feed-forward outputs, and
    /// the projection that gates the attention output.
    glimmer: Option<Glimmer<'a>>,
    q: Projection<'a>,
    k: Projection<'a>,
    v: Projection<'a>,
    output: Projection<'a>,
    ffn: Ffn<'a>,
    cache: KvCache,
    window: Option<usize>,
    rotates: bool,
}

struct Glimmer<'a> {
    post_attention: Vec<f32>,
    post_ffn: Vec<f32>,
    gate: Projection<'a>,
}

/// Epsilon of Muse Glimmer's block output norms; not in the metadata.
const POST_NORM_EPS: f32 = 1e-8;

pub(crate) enum Ffn<'a> {
    Dense(Box<[Projection<'a>; 3]>),
    /// A router and gate, up and down projections per expert.
    Experts {
        router: Box<Projection<'a>>,
        experts: Vec<[Projection<'a>; 3]>,
        used: usize,
        glm: Option<GlmExperts<'a>>,
    },
}

/// GLM-4.5: what biases the choice of experts, and the gate, up and down
/// projections of an expert that every token uses.
pub(crate) struct GlmExperts<'a> {
    bias: Vec<f32>,
    shared: Box<[Projection<'a>; 3]>,
}

impl<'a> Ffn<'a> {
    pub(crate) fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        layer: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let project = |part, cols, rows| weights.projection(&name(part), cols, rows);
        if let Some(hidden) = c.dense_hidden(layer) {
            return Ok(Self::Dense(Box::new([
                project("ffn_gate", c.dim, hidden)?,
                project("ffn_up", c.dim, hidden)?,
                project("ffn_down", hidden, c.dim)?,
            ])));
        }
        let bias = format!("blk.{layer}.exp_probs_b.bias");
        let experts = |part| weights.experts(&name(part), c.dim, c.hidden, c.experts);
        let down = weights.experts(&name("ffn_down_exps"), c.hidden, c.dim, c.experts)?;
        let gates = experts("ffn_gate_exps")?.into_iter();
        let ups = experts("ffn_up_exps")?.into_iter();
        Ok(Self::Experts {
            router: Box::new(project("ffn_gate_inp", c.dim, c.experts)?),
            experts: gates
                .zip(ups)
                .zip(down)
                .map(|((g, u), d)| [g, u, d])
                .collect(),
            used: c.experts_used,
            glm: match &c.glm {
                Some(glm) => Some(GlmExperts {
                    bias: weights.norm(source, &bias, c.experts)?,
                    shared: Box::new([
                        project("ffn_gate_shexp", c.dim, glm.shared_hidden)?,
                        project("ffn_up_shexp", c.dim, glm.shared_hidden)?,
                        project("ffn_down_shexp", glm.shared_hidden, c.dim)?,
                    ]),
                }),
                None => None,
            },
        })
    }

    pub(crate) fn apply(&mut self, runtime: &mut Runtime, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        match self {
            Self::Dense(projections) => gated_ffn(runtime, projections, x, swiglu),
            Self::Experts {
                router,
                experts,
                used,
                glm,
            } => {
                let logits = router.apply(runtime, x)?;
                let routes = logits.iter().map(|scores| match glm {
                    Some(glm) => math::route_sigmoid(scores, &glm.bias, *used),
                    None => math::route(scores, *used),
                });
                let routes: Vec<_> = routes.collect();
                let mut output = mixture(runtime, &routes, experts, x, swiglu)?;
                if let Some(glm) = glm {
                    add_residual(&mut output, gated_ffn(runtime, &mut glm.shared, x, swiglu)?);
                }
                Ok(output)
            }
        }
    }
}

impl<'a> Layer<'a> {
    pub(crate) fn load(
        weights: &Weights<'a>,
        source: &Source,
        c: &Config,
        layer: usize,
        capacity: usize,
    ) -> Result<Self> {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        let project = |part, cols, rows| weights.projection(&name(part), cols, rows);
        let q = c.heads * c.width;
        let kv = c.kv_heads * c.width;
        // GLM-4.5 names the norm before the feed-forward block after the
        // attention it follows.
        let ffn_norm = match c.glm {
            Some(_) => "post_attention_norm",
            None => "ffn_norm",
        };
        Ok(Self {
            qk_norm: if c.qk_norm {
                Some((
                    weights.norm(source, &name("attn_q_norm"), c.width)?,
                    weights.norm(source, &name("attn_k_norm"), c.width)?,
                ))
            } else {
                None
            },
            qkv_bias: if c.qkv_bias {
                let bias =
                    |part, len| weights.norm(source, &format!("blk.{layer}.attn_{part}.bias"), len);
                Some([bias("q", q)?, bias("k", kv)?, bias("v", kv)?])
            } else {
                None
            },
            attention_norm: weights.norm(source, &name("attn_norm"), c.dim)?,
            ffn_norm: weights.norm(source, &name(ffn_norm), c.dim)?,
            glimmer: if c.glimmer {
                Some(Glimmer {
                    post_attention: weights.norm(source, &name("post_attention_norm"), c.dim)?,
                    post_ffn: weights.norm(source, &name("post_ffw_norm"), c.dim)?,
                    gate: project("attn_gate", c.dim, q)?,
                })
            } else {
                None
            },
            q: project("attn_q", c.dim, q)?,
            k: project("attn_k", c.dim, kv)?,
            v: project("attn_v", c.dim, kv)?,
            output: project("attn_output", q, c.dim)?,
            ffn: Ffn::load(weights, source, c, layer)?,
            cache: KvCache::new(kv, capacity),
            window: c.window(layer),
            rotates: c.rotates(layer),
        })
    }

    /// Apply attention and the feed-forward block, each with a residual,
    /// to a chunk of positions starting at absolute position `pos`.
    pub(crate) fn forward(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        self.attend(runtime, c, x, pos)?;
        let norm: Vec<_> = x
            .iter()
            .map(|v| rms_norm(v, &self.ffn_norm, c.eps))
            .collect();
        let mut output = self.ffn.apply(runtime, &norm)?;
        if let Some(glimmer) = &self.glimmer {
            normalize(&mut output, &glimmer.post_ffn);
        }
        add_residual(x, output);
        Ok(())
    }

    fn attend(
        &mut self,
        runtime: &mut Runtime,
        c: &Config,
        x: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<()> {
        let norm: Vec<_> = x
            .iter()
            .map(|v| rms_norm(v, &self.attention_norm, c.eps))
            .collect();
        let mut parts = vec![&mut self.q, &mut self.k, &mut self.v];
        if let Some(glimmer) = &mut self.glimmer {
            parts.push(&mut glimmer.gate);
        }
        let mut qkv = apply_shared(runtime, &mut parts, &norm)?;
        let gates = self.glimmer.is_some().then(|| qkv.pop().unwrap());
        if let Some(biases) = &self.qkv_bias {
            for (outputs, bias) in qkv.iter_mut().zip(biases) {
                for output in outputs {
                    for (o, b) in output.iter_mut().zip(bias) {
                        *o += b;
                    }
                }
            }
        }
        let values = qkv.pop().unwrap();
        let mut keys = qkv.pop().unwrap();
        let mut queries = qkv.pop().unwrap();
        // Append the whole chunk first. Each position still attends to
        // exactly its own causal prefix, including across chunks.
        for i in 0..x.len() {
            if let Some((q, k)) = &self.qk_norm {
                rms_norm_heads(&mut queries[i], q, c.eps);
                rms_norm_heads(&mut keys[i], k, c.eps);
            }
            if self.rotates {
                for heads in [&mut queries[i], &mut keys[i]] {
                    rotate(
                        heads,
                        c.width,
                        pos + i,
                        &c.frequencies,
                        c.magnitude,
                        c.rope_layout,
                    );
                }
            }
            self.cache.append(&keys[i], &values[i]);
        }
        let pool = runtime.pool.as_mut();
        let mut attended = attention(pool, &self.cache, queries, pos, self.window, c);
        for (heads, gate) in attended.iter_mut().zip(gates.iter().flatten()) {
            for (v, g) in heads.iter_mut().zip(gate) {
                *v *= math::sigmoid(*g);
            }
        }
        let mut output = self.output.apply(runtime, &attended)?;
        if let Some(glimmer) = &self.glimmer {
            normalize(&mut output, &glimmer.post_attention);
        }
        add_residual(x, output);
        Ok(())
    }
}

/// The weighted sum of the experts each position is routed to. Positions
/// are grouped by expert so each selected expert runs once per chunk. Those
/// that are not resident are loaded concurrently. With a single position, as
/// in decode, the resident experts run meanwhile. The sum is always in index
/// order, so the output does not depend on what was resident.
pub(crate) fn mixture(
    runtime: &mut Runtime,
    routes: &[Vec<(usize, f32)>],
    experts: &mut [[Projection<'_>; 3]],
    norm: &[Vec<f32>],
    activation: Activation,
) -> Result<Vec<Vec<f32>>> {
    let mut positions = vec![Vec::new(); experts.len()];
    for (position, route) in routes.iter().enumerate() {
        for &(expert, weight) in route {
            positions[expert].push((position, weight));
        }
    }
    let spans: Vec<_> = experts
        .iter()
        .zip(&positions)
        .filter(|(_, route)| !route.is_empty())
        .flat_map(|(projections, _)| projections.iter().map(Projection::span))
        .collect();
    let mut early = vec![None; experts.len()];
    let run_resident = |runtime: &mut Runtime| {
        // A chunk would keep the results of every expert at every position.
        if norm.len() > 1 {
            return Ok(());
        }
        for ((projections, route), result) in experts.iter_mut().zip(&positions).zip(&mut early) {
            if !route.is_empty() && projections.iter().all(|p| p.is_resident(runtime)) {
                *result = Some(gated_ffn(runtime, projections, norm, activation)?);
            }
        }
        Ok(())
    };
    weights::admit_while(runtime, &spans, run_resident)?;
    let mut output = vec![vec![0.0; norm[0].len()]; norm.len()];
    for ((projections, route), early) in experts.iter_mut().zip(&positions).zip(early) {
        if route.is_empty() {
            continue;
        }
        let results = match early {
            Some(results) => results,
            None => {
                let inputs: Vec<_> = route.iter().map(|&(p, _)| norm[p].clone()).collect();
                gated_ffn(runtime, projections, &inputs, activation)?
            }
        };
        for (&(position, weight), result) in route.iter().zip(results) {
            for (o, r) in output[position].iter_mut().zip(result) {
                *o += weight * r;
            }
        }
    }
    runtime.cache.release();
    Ok(output)
}

/// Minimum multiply-adds before attention is split across the pool.
pub(crate) const PARALLEL_ATTENTION: usize = 1 << 16;

/// Attend every position of a chunk starting at absolute position `pos`.
pub(crate) fn attention(
    pool: Option<&mut CpuPool>,
    cache: &KvCache,
    queries: Vec<Vec<f32>>,
    pos: usize,
    window: Option<usize>,
    c: &Config,
) -> Vec<Vec<f32>> {
    let scales: Vec<_> = (0..queries.len())
        .map(|i| c.attention_scale(pos + i))
        .collect();
    math::attend_batch(
        pool,
        cache,
        queries,
        pos,
        window,
        c.width,
        scales,
        PARALLEL_ATTENTION,
    )
}

/// Combines the gate projection, in place, with the up projection.
pub(crate) type Activation = fn(&mut [f32], &[f32]);

/// Gate, up and down projections with a gated activation between them.
pub(crate) fn gated_ffn(
    runtime: &mut Runtime,
    [gate, up, down]: &mut [Projection<'_>; 3],
    x: &[Vec<f32>],
    activation: Activation,
) -> Result<Vec<Vec<f32>>> {
    let mut ffn = apply_shared(runtime, &mut [gate, up], x)?;
    let up = ffn.pop().unwrap();
    let mut gate = ffn.pop().unwrap();
    for (g, up) in gate.iter_mut().zip(up) {
        activation(g, &up);
    }
    down.apply(runtime, &gate)
}

fn normalize(rows: &mut [Vec<f32>], weight: &[f32]) {
    for row in rows {
        *row = rms_norm(row, weight, POST_NORM_EPS);
    }
}

pub(crate) fn add_residual(x: &mut [Vec<f32>], deltas: Vec<Vec<f32>>) {
    for (row, delta) in x.iter_mut().zip(deltas) {
        for (value, update) in row.iter_mut().zip(delta) {
            *value += update;
        }
    }
}

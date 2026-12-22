//! The generation loop: model setup, memory budget, prompt chunks and
//! greedy decode.
use crate::Error::Request;
use crate::decoder::Decoder;
use crate::decoder::config::Config;
use crate::tokenizer::Tokenizer;
use crate::weights::cache::WeightCache;
use crate::weights::{Runtime, Weights, expert_spans};
use crate::{Execution, Generation, Options, Prompt, Result, Stats};
use libellula_cpu::CpuPool;
use libellula_gguf::{ModelMetadata, Tensor};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn encode(
    prompt: Prompt<'_>,
    meta: ModelMetadata,
    vocab: usize,
) -> Result<(Vec<u32>, Option<Tokenizer>)> {
    match prompt {
        Prompt::Ids(ids) => Ok((ids.to_vec(), None)),
        Prompt::Text(text) => {
            let string = |key: &str| meta.strings.get(key).map(String::as_str);
            let build = match (string("tokenizer.ggml.model"), string("tokenizer.ggml.pre")) {
                _ if meta.tokens.len() != vocab => None,
                (Some("gemma4"), _) => Some(Tokenizer::new_gemma as fn(_, _) -> _),
                (Some("gpt2"), Some("tekken")) => Some(Tokenizer::new as _),
                (Some("gpt2"), Some("qwen2")) => Some(Tokenizer::new_qwen2 as _),
                (Some("gpt2"), Some("qwen4")) => Some(Tokenizer::new_qwen4 as _),
                (Some("gpt2"), Some("glm4")) => Some(Tokenizer::new_glm4 as _),
                (Some("gpt2"), Some("inkling2")) => Some(Tokenizer::new_gpt4o as _),
                _ => None,
            };
            let build = build.ok_or(Request(
                "text requires a matching Tekken, Qwen, GLM-4, GPT-4o or Gemma vocabulary, use --ids for raw tokens"
                    .into(),
            ))?;
            let tokenizer: Tokenizer = build(meta.tokens, meta.merges)?;
            let mut ids = tokenizer.encode(text)?;
            if meta.integers.get("tokenizer.ggml.add_bos_token") == Some(&1) {
                let bos = *meta
                    .integers
                    .get("tokenizer.ggml.bos_token_id")
                    .ok_or("missing BOS token")?;
                ids.insert(0, bos);
            }
            Ok((ids, Some(tokenizer)))
        }
    }
}

/// Matrices in the order a forward pass first uses them: per layer the
/// attention projections, the router or dense feed-forward, then each
/// expert's gate, up and down in index order, and finally the output head.
fn preload_order(c: &Config, tensors: &HashMap<&str, &Tensor>, head: &str) -> Vec<(u64, usize)> {
    let mut spans = Vec::with_capacity(c.layers * (8 + 3 * c.experts) + 1);
    let span = |t: &Tensor| (t.offset, t.bytes as usize);
    for layer in 0..c.layers {
        let tensor = |part: &str| tensors.get(format!("blk.{layer}.{part}.weight").as_str());
        for part in [
            "ple_key",
            "ple_value",
            "hc_attn_down_inject",
            "hc_attn_up",
            "attn_qkv_gate",
            "ssm_beta_alpha",
            "ssm_out",
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_gate",
            "attn_output",
            "hc_ffn_down_inject",
            "hc_ffn_up",
            "ffn_gate_shexp",
            "ffn_up_shexp",
            "ffn_down_shexp",
            "ffn_gate_inp",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            spans.extend(tensor(part).map(|t| span(t)));
        }
        if let [Some(gate_up), Some(down)] = ["ffn_gate_up_exps", "ffn_down_exps"].map(tensor) {
            // Two matrices per expert, then its down projection.
            let halves: Vec<_> = expert_spans(gate_up, 2 * c.experts).collect();
            for (pair, d) in halves.chunks(2).zip(expert_spans(down, c.experts)) {
                spans.extend(pair);
                spans.push(d);
            }
        }
        if let [Some(gate), Some(up), Some(down)] =
            ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].map(tensor)
        {
            let [gate, up, down] = [gate, up, down].map(|t| expert_spans(t, c.experts));
            for ((g, u), d) in gate.zip(up).zip(down) {
                spans.extend([g, u, d]);
            }
        }
    }
    for name in ["output_hc_down.weight", "output_hc_up.weight"] {
        spans.extend(tensors.get(name).map(|t| span(t)));
    }
    spans.push(span(tensors[head]));
    spans
}

// Use wide arithmetic before converting sizes from untrusted GGUF dimensions.
// Conservatively charge all temporary vectors, including the final logits.
fn budget(
    c: &Config,
    vocab: usize,
    capacity: usize,
    bytes: usize,
    pooled: bool,
    batch: usize,
) -> Result<(usize, usize)> {
    let d = c.dim as u128;
    let hidden = c.widest_hidden() as u128;
    let kv = c.kv_heads as u128 * c.width as u128;
    let q = c.heads as u128 * c.width as u128;
    let cache = 2 * c.kv_width() as u128 * capacity as u128;
    let norms = c.norm_values();
    let scratch = 4 * d
        + 2 * q
        + 2 * kv
        + 3 * hidden
        + 2 * c.experts as u128
        + vocab as u128
        + capacity as u128
        + c.frequencies.len() as u128;
    // Workers share one owned activation and return at most one extra
    // output vector in total. Q8_K activations are smaller than F32.
    // Muse Glimmer's attention gate is as wide as the queries.
    let gate = q * u128::from(c.glimmer);
    let (state, activations, widest) = c.hybrid.as_ref().map_or((0, 0, 0), |h| {
        (h.state(c.dim), h.activations(c.dim), h.widest(c.dim))
    });
    let max_width = d.max(q).max(kv).max(hidden).max(widest);
    let pool = if pooled {
        max_width + max_width.max(vocab as u128)
    } else {
        0
    };
    // Only the last prompt position needs vocabulary logits. For each
    // extra position allow all layer vectors, worker input and results.
    let extra = (batch as u128 - 1) * (4 * d + 2 * q + gate + 2 * kv + 2 * hidden + 2 * max_width);
    // Expert layers also hold the routed output, each expert's copied
    // inputs, its gate, up and down results and router logits per position.
    // In decode the results of all experts in use are kept until summed.
    let experts = if c.experts > 0 {
        batch as u128 * (3 * d + 2 * hidden + c.experts as u128) + c.experts_used as u128 * d
    } else {
        0
    };
    let hybrid = state + batch as u128 * activations;
    let reserved = 4 * (cache + norms + scratch + gate + pool + extra + experts + hybrid);
    if reserved >= bytes as u128 {
        return Err(Request(format!(
            "invalid tensor budget, need {reserved} bytes plus a weight row"
        )));
    }
    Ok((4 * cache as usize, bytes - reserved as usize))
}

pub(crate) fn generate_inner(
    path: &Path,
    prompt: Prompt<'_>,
    limit: usize,
    options: Options,
) -> Result<Generation> {
    let start = Instant::now();
    // Prompt batches need the pool; the pool quantizes only for Q8.
    let pool = match options.execution {
        Execution::Scoped if options.prefill_batch == 1 => None,
        Execution::Scoped | Execution::Pool => Some(false),
        Execution::Q8 => Some(true),
    };
    if !(1..=64).contains(&options.threads) {
        return Err(Request("threads must be in 1..=64".into()));
    }
    if options.cache_bytes >= options.memory || options.memory > isize::MAX as usize {
        return Err(Request(
            "invalid tensor budget, cache must fit and leave space for execution".into(),
        ));
    }
    let (index, meta, source) = crate::format::open(path)?;
    let c = Config::parse(&index, &meta)?;
    let embedding = "token_embd.weight";
    let tensors: HashMap<_, _> = index.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let vocab = *tensors
        .get(embedding)
        .and_then(|t| t.dimensions.get(1))
        .ok_or("missing token embedding matrix")?;
    let unused = c.layers..c.layers + c.prediction_blocks;
    let used = index.tensors.iter().filter(|t| {
        let block = t
            .name
            .strip_prefix("blk.")
            .and_then(|n| n.split('.').next());
        !block
            .and_then(|b| b.parse().ok())
            .is_some_and(|b: usize| unused.contains(&b))
    });
    if vocab > u32::MAX as u64
        || used.count() != c.tensor_count() + 1 + usize::from(tensors.contains_key("output.weight"))
    {
        return Err("unsupported vocabulary size or extra/missing decoder tensors".into());
    }
    let vocab = vocab as usize;
    let eos = meta.integers.get("tokenizer.ggml.eos_token_id").copied();
    // Pinned weights in first-use order. Missing tensors fail validation below.
    let output_name = if tensors.contains_key("output.weight") {
        "output.weight"
    } else {
        embedding
    };
    let spans = preload_order(&c, &tensors, output_name);
    // Build the tokenizer while the weights load.
    let mut cache = WeightCache::new(options.cache_bytes, options.cache_policy);
    let (encoded, preloaded) = std::thread::scope(|scope| {
        let tokens = scope.spawn(|| encode(prompt, meta, vocab));
        let preloaded = cache.preload(&source, &spans, options.threads);
        (tokens.join().unwrap(), preloaded)
    });
    let (prompt_ids, tokenizer) = encoded?;
    let (count, bytes) = preloaded?;
    if eos.is_some_and(|id| id as usize >= vocab) {
        return Err("EOS token outside the vocabulary".into());
    }
    if prompt_ids.is_empty() || prompt_ids.iter().any(|&id| id as usize >= vocab) || limit == 0 {
        return Err(Request(
            "expected valid prompt tokens and a positive generation limit".into(),
        ));
    }
    // The last predicted token never needs a forward pass.
    let capacity = prompt_ids
        .len()
        .checked_add(limit - 1)
        .ok_or(Request("context overflow".into()))?;
    if capacity > c.context {
        return Err(Request("prompt and generation exceed model context".into()));
    }
    if let Some(hybrid) = &c.hybrid
        && capacity > hybrid.attention_budget
    {
        return Err(Request(format!(
            "prompt and generation exceed {} positions, beyond which this model's sparse attention is not supported",
            hybrid.attention_budget
        )));
    }
    let batch = options.prefill_batch.min(prompt_ids.len());
    let (kv_bytes, block_budget) = budget(
        &c,
        vocab,
        capacity,
        options.memory - options.cache_bytes,
        pool.is_some(),
        batch,
    )?;
    let weights = Weights {
        tensors,
        formats: source.formats(),
        block_bytes: block_budget,
        policy: options.io,
    };
    let emb = weights.projection(embedding, c.dim, vocab)?;
    let mut output = weights.projection(output_name, c.dim, vocab)?;
    let mut decoder = Decoder::load(&weights, &source, &c, capacity)?;
    let mut runtime = Runtime {
        source: Arc::new(source),
        cache,
        threads: options.threads,
        block_bytes: block_budget,
        pool: pool
            .map(|q8| CpuPool::new(options.threads, q8))
            .transpose()?,
        stats: Stats {
            prefill_batch: batch,
            bytes_read: (c.norm_values() * 4) as u64 + bytes,
            cache_misses: count,
            ..Stats::default()
        },
    };
    let mut ids = Vec::new();
    let mut logits = Vec::new();
    let mut first_top = Vec::new();
    let prefill_start = Instant::now();
    runtime.stats.setup = prefill_start - start;
    let mut pos = 0;
    while pos < capacity {
        let tokens = if pos < prompt_ids.len() {
            &prompt_ids[pos..(pos + batch).min(prompt_ids.len())]
        } else {
            std::slice::from_ref(&ids[pos - prompt_ids.len()])
        };
        let mut x = Vec::with_capacity(tokens.len());
        for &token in tokens {
            x.push(emb.embedding(&mut runtime, token)?);
        }
        let mut x = decoder.forward(&mut runtime, &c, tokens, x, pos)?;
        pos += x.len();
        if pos < prompt_ids.len() {
            continue;
        }
        let last = x.pop().unwrap();
        let final_input = decoder.finish(&mut runtime, &c, last)?;
        let mut scores = output.apply(&mut runtime, &[final_input])?.pop().unwrap();
        for score in &mut scores {
            *score *= c.logit_scale;
            if let Some(cap) = c.logit_cap {
                *score = cap * (*score / cap).tanh();
            }
        }
        let mut best = 0;
        for (i, &score) in scores.iter().enumerate() {
            if !score.is_finite() {
                return Err("non-finite model logits".into());
            }
            if score > scores[best] {
                best = i;
            }
        }
        if ids.is_empty() {
            let mut order: Vec<usize> = (0..scores.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            first_top = order
                .iter()
                .take(5)
                .map(|&i| (i as u32, scores[i]))
                .collect();
        }
        ids.push(best as u32);
        logits.push(scores[best]);
        let elapsed = prefill_start.elapsed();
        if ids.len() == 1 {
            runtime.stats.prefill = elapsed;
        } else {
            runtime.stats.decode = elapsed - runtime.stats.prefill;
        }
        if Some(best as u32) == eos {
            break;
        }
    }
    let count = ids.len() - usize::from(ids.last().copied() == eos);
    let text = tokenizer.map(|t| t.decode(&ids[..count])).transpose()?;
    runtime.stats.cache_used = runtime.cache.used_bytes();
    Ok(Generation {
        prompt_ids,
        ids,
        logits,
        first_top,
        text,
        kv_bytes,
        block_budget,
        stats: runtime.stats,
    })
}

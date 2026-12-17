//! Single-sequence, streaming CPU decoder. One projection scheduler per weight
//! matrix, with persistent per-layer KV state across prompt and decode steps.
mod decoder;
mod format;
mod generate;
pub mod tokenizer;
mod weights;

pub use decoder::math;
use libellula_cpu::IoPolicy;
use std::path::Path;
use std::time::Duration;
pub use weights::cache::{self, CachePolicy};

/// Why loading a model or generating from it failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The options or prompt cannot run with this model: a budget too
    /// small, a thread or batch count out of range, a prompt beyond the
    /// model's context.
    #[error("{0}")]
    Request(String),
    /// The model is malformed or inconsistent, or uses a format, type or
    /// setting Libellula does not support.
    #[error("{0}")]
    Model(String),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    /// A matrix plan: no room for one row in the budget, or a matrix
    /// shape the weight format cannot hold.
    #[error(transparent)]
    Plan(#[from] libellula_core::PlanError),
    #[error(transparent)]
    Compute(#[from] libellula_cpu::ComputeError),
}

/// Loader checks report a malformed or unsupported model with a message.
impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Model(message)
    }
}

impl From<&str> for Error {
    fn from(message: &str) -> Self {
        Self::Model(message.to_owned())
    }
}

type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
pub enum Prompt<'a> {
    /// Ordinary text, without a chat template. Honor the file's BOS setting.
    Text(&'a str),
    /// Exact token sequence, including any desired control tokens.
    Ids(&'a [u32]),
}

/// How projections use the CPU threads.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Execution {
    /// Workers started for each projection, with F32 activations.
    #[default]
    Scoped,
    /// Workers kept for the whole sequence, with F32 activations.
    Pool,
    /// Workers kept for the whole sequence. Q4_K and Q6_K projections use
    /// Q8_K activations, which can change the greedy output.
    Q8,
}

/// Per-sequence execution configuration. The cache reservation is part of memory.
#[derive(Debug, Clone, Copy)]
pub struct Options {
    pub memory: usize,
    pub io: IoPolicy,
    pub threads: usize,
    pub cache_bytes: usize,
    pub cache_policy: CachePolicy,
    pub execution: Execution,
    /// Prompt positions per forward pass, from 1 to 512, while decode stays
    /// serial. Each chunk reads every matrix once, so larger chunks read
    /// less; mixture-of-experts prompts touch most experts in every chunk.
    /// Above 1, scoped execution runs on the pool.
    pub prefill_batch: usize,
}

impl Default for Options {
    /// A 16 MiB budget streamed sequentially by one thread, without a cache.
    fn default() -> Self {
        Self {
            memory: 16 << 20,
            io: IoPolicy::Sequential,
            threads: 1,
            cache_bytes: 0,
            cache_policy: CachePolicy::Pinned,
            execution: Execution::Scoped,
            prefill_batch: 1,
        }
    }
}

/// Setup includes metadata, tokenization, norm loading and, with the pinned
/// cache policy, loading the matrices that fit. Prefill ends at
/// the first greedy selection. Decode covers only subsequent forward passes.
#[derive(Debug, Default)]
pub struct Stats {
    pub prefill_batch: usize,
    pub setup: Duration,
    pub prefill: Duration,
    pub decode: Duration,
    /// Projection timings only. Overlap is included in both read and compute.
    pub read: Duration,
    pub compute: Duration,
    pub overlap: Duration,
    pub projection: Duration,
    /// Logical file payload including norms and embedding rows, excluding GGUF metadata.
    pub bytes_read: u64,
    pub cache_hits: usize,
    pub cache_misses: usize,
    pub cache_used: usize,
    pub cache_bytes_saved: u64,
}

#[derive(Debug)]
pub struct Generation {
    pub prompt_ids: Vec<u32>,
    /// Includes the EOS token if one was selected.
    pub ids: Vec<u32>,
    pub logits: Vec<f32>,
    /// The five highest first-token logits, best first (ties to the lower
    /// ID), to judge how close greedy decisions are.
    pub first_top: Vec<(u32, f32)>,
    pub text: Option<String>,
    pub kv_bytes: usize,
    pub block_budget: usize,
    pub stats: Stats,
}

/// Generate greedily from a dense or mixture-of-experts decoder in any
/// supported format. The tensor budget covers activations, KV cache,
/// normalization weights, the weight cache and streamed weight blocks. The
/// tokenizer, metadata, returned token IDs and allocator overhead are separate.
pub fn generate(
    path: &Path,
    prompt: Prompt<'_>,
    limit: usize,
    options: Options,
) -> Result<Generation> {
    if !(1..=libellula_cpu::MAX_BATCH).contains(&options.prefill_batch) {
        return Err(Error::Request(format!(
            "prefill batch must be in 1..={}",
            libellula_cpu::MAX_BATCH
        )));
    }
    generate::generate_inner(path, prompt, limit, options)
}

/// Whether a model of any format has mixture-of-experts layers. A model
/// that cannot be opened has none: generating from it reports why.
pub fn has_experts(path: &Path) -> bool {
    format::open(path).is_ok_and(|(index, _, _)| {
        index
            .tensors
            .iter()
            .any(|t| t.name.ends_with("_exps.weight"))
    })
}

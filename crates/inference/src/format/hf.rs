//! Hugging Face model files shared by the MLX and ONNX loaders:
//! `config.json` and `tokenizer.json`. Loaders return GGUF tensor names and
//! metadata keys, so the decoder and the tokenizer handle every format alike.

use crate::Result;
use libellula_gguf::{Index, ModelMetadata, Tensor};
use serde_json::Value;
use std::fs::File;
use std::io::Read;
use std::path::Path;

const MAX_CONFIG: u64 = 1 << 20;
const MAX_TOKENIZER: u64 = 64 << 20;

pub(crate) fn json(path: &Path, limit: u64) -> Result<Value> {
    let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut text = String::new();
    file.take(limit + 1).read_to_string(&mut text)?;
    if text.len() as u64 > limit {
        return Err(format!("{} is too large", path.display()).into());
    }
    Ok(serde_json::from_str(&text)?)
}

/// A file named by a model file, such as a shard or ONNX external data:
/// only a plain name in the model directory, never a path out of it.
pub(crate) fn file(dir: &Path, name: &str) -> Result<std::path::PathBuf> {
    let plain = Path::new(name).file_name().is_some_and(|f| f == name);
    if !plain || name.contains(['/', '\\']) || name.starts_with('.') {
        return Err(format!("invalid file name {name:?} in the model").into());
    }
    Ok(dir.join(name))
}

/// `config.json` and its decoder architecture.
pub(crate) fn config(dir: &Path) -> Result<(Value, &'static str)> {
    let config = json(&dir.join("config.json"), MAX_CONFIG)?;
    let arch = match config["model_type"].as_str() {
        Some("qwen2") => "qwen2",
        Some("qwen3") => "qwen3",
        Some("qwen3_moe") => "qwen3moe",
        other => return Err(format!("unsupported model type {other:?}").into()),
    };
    Ok((config, arch))
}

pub(crate) fn index(arch: &str, tensors: Vec<Tensor>) -> Index {
    Index {
        name: None,
        architecture: Some(arch.into()),
        alignment: 1,
        data_start: 0,
        tensors,
    }
}

/// A config value as a u32, if present.
fn int(value: &Value, key: &str) -> Result<Option<u32>> {
    if value.is_null() {
        return Ok(None);
    }
    let number = value.as_u64().and_then(|v| u32::try_from(v).ok());
    Ok(Some(
        number.ok_or_else(|| format!("invalid {key} in config.json"))?,
    ))
}

/// Hyperparameters from `config.json`, vocabulary from `tokenizer.json`.
pub(crate) fn metadata(dir: &Path, config: &Value, arch: &str) -> Result<ModelMetadata> {
    // Newer configs move rope_theta into rope_parameters.
    let rope = &config["rope_parameters"];
    if !config["rope_scaling"].is_null()
        || !matches!(rope["rope_type"].as_str(), None | Some("default"))
        || config["use_sliding_window"] == true
    {
        return Err("unsupported rope scaling or sliding window in config.json".into());
    }
    // Libellula routes like Qwen3 MoE: softmax, top experts renormalized, on
    // every layer, without shared experts.
    if arch == "qwen3moe"
        && (config["norm_topk_prob"] != true
            || !matches!(config["decoder_sparse_step"].as_u64(), None | Some(1))
            || config["mlp_only_layers"]
                .as_array()
                .is_some_and(|layers| !layers.is_empty()))
    {
        return Err("unsupported mixture-of-experts routing in config.json".into());
    }
    let mut meta = ModelMetadata::default();
    for (key, name) in [
        ("num_hidden_layers", "block_count"),
        ("hidden_size", "embedding_length"),
        ("intermediate_size", "feed_forward_length"),
        ("num_attention_heads", "attention.head_count"),
        ("num_key_value_heads", "attention.head_count_kv"),
        ("max_position_embeddings", "context_length"),
        ("head_dim", "attention.key_length"),
        // Newer configs rename num_experts.
        ("num_local_experts", "expert_count"),
        ("num_experts", "expert_count"),
        ("num_experts_per_tok", "expert_used_count"),
        ("moe_intermediate_size", "expert_feed_forward_length"),
    ] {
        if let Some(value) = int(&config[key], key)? {
            meta.integers.insert(format!("{arch}.{name}"), value);
        }
    }
    for (value, name) in [
        (&config["rms_norm_eps"], "attention.layer_norm_rms_epsilon"),
        (&config["rope_theta"], "rope.freq_base"),
        (&rope["rope_theta"], "rope.freq_base"),
    ] {
        if let Some(value) = value.as_f64() {
            meta.floats.insert(format!("{arch}.{name}"), value as f32);
        }
    }
    // A list names several end tokens; generation stops at the first.
    let eos = match &config["eos_token_id"] {
        Value::Array(ids) => ids.first().unwrap_or(&Value::Null),
        id => id,
    };
    if let Some(eos) = int(eos, "eos_token_id")? {
        meta.integers
            .insert("tokenizer.ggml.eos_token_id".into(), eos);
    }
    let vocab =
        int(&config["vocab_size"], "vocab_size")?.ok_or("missing vocab_size in config.json")?;
    let tokenizer = json(&dir.join("tokenizer.json"), MAX_TOKENIZER)?;
    vocabulary(&tokenizer, vocab as usize, &mut meta)?;
    Ok(meta)
}

/// Byte-level BPE vocabulary and merges, padded to the embedding rows. Other
/// tokenizer models leave the vocabulary empty, so prompts must be token IDs.
fn vocabulary(tokenizer: &Value, vocab: usize, meta: &mut ModelMetadata) -> Result<()> {
    let model = &tokenizer["model"];
    let invalid = || "unsupported tokenizer.json, expected a byte-level BPE model";
    match model["type"].as_str() {
        Some("BPE") => {}
        Some(_) => return Ok(()),
        None => return Err(invalid().into()),
    }
    let mut tokens: Vec<Option<String>> = vec![None; vocab];
    let added = tokenizer["added_tokens"].as_array().map(Vec::as_slice);
    let words = model["vocab"].as_object().ok_or_else(invalid)?;
    let pairs = words.iter().map(|(t, id)| (t.as_str(), id.as_u64()));
    let extra = added
        .unwrap_or_default()
        .iter()
        .map(|t| (t["content"].as_str().unwrap_or_default(), t["id"].as_u64()));
    for (token, id) in pairs.chain(extra) {
        let slot = id
            .and_then(|id| tokens.get_mut(id as usize))
            .ok_or("tokenizer.json token ID outside the vocabulary")?;
        if slot.as_ref().is_some_and(|t| t != token) {
            return Err("tokenizer.json assigns one ID to two tokens".into());
        }
        *slot = Some(token.to_owned());
    }
    meta.tokens = tokens
        .into_iter()
        .enumerate()
        .map(|(id, t)| t.unwrap_or_else(|| format!("[PAD{id}]")))
        .collect();
    let merges = model["merges"].as_array().ok_or_else(invalid)?;
    meta.merges = merges
        .iter()
        .map(|m| match m {
            Value::String(pair) => Some(pair.clone()),
            Value::Array(pair) => match pair.as_slice() {
                [Value::String(a), Value::String(b)] => Some(format!("{a} {b}")),
                _ => None,
            },
            _ => None,
        })
        .collect::<Option<_>>()
        .ok_or_else(invalid)?;
    meta.strings
        .insert("tokenizer.ggml.model".into(), "gpt2".into());
    meta.strings
        .insert("tokenizer.ggml.pre".into(), "qwen2".into());
    Ok(())
}

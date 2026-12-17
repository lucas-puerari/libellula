//! Shared setup for the directory-based fuzz targets.

use serde_json::json;
use std::path::{Path, PathBuf};
use std::sync::LazyLock;

/// A model directory with a fixed Qwen3 `config.json` and `tokenizer.json`,
/// so the fuzzer spends its time on the weight file itself.
static DIR: LazyLock<PathBuf> = LazyLock::new(|| {
    let dir = std::env::temp_dir().join(format!("libellula-fuzz-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create the fuzz model directory");
    let config = json!({
        "model_type": "qwen3",
        "num_hidden_layers": 1,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "eos_token_id": 3,
        "vocab_size": 4,
    });
    let tokenizer = json!({
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": [["a", "b"]]},
        "added_tokens": [{"id": 3, "content": "<|im_end|>"}],
    });
    std::fs::write(dir.join("config.json"), config.to_string()).expect("write config.json");
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string())
        .expect("write tokenizer.json");
    dir
});

/// Write `data` as `file` in the model directory and return the directory.
pub fn model_dir(file: &str, data: &[u8]) -> &'static Path {
    std::fs::write(DIR.join(file), data).expect("write the fuzz input");
    &DIR
}

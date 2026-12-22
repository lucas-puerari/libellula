//! Shared by the MLX and ONNX tests: a tiny decoder whose quantized
//! weights are random, and its dequantized F32 GGUF twin.
#![allow(dead_code)]

use serde_json::{Value, json};
use std::path::Path;
use std::process::Command;
use tempfile::NamedTempFile;

pub const DIM: usize = 64;
pub const HIDDEN: usize = 128;
pub const WIDTH: usize = 32;
pub const VOCAB: usize = 9;
/// Layers: enough for two-digit layer numbers.
pub const LAYERS: usize = 11;
/// Mixture of experts: experts, experts per token, expert hidden size.
pub const EXPERTS: usize = 4;
pub const USED: usize = 2;
pub const EXPERT_HIDDEN: usize = 64;

pub fn config(arch: &str) -> Value {
    json!({
        "model_type": arch,
        "num_hidden_layers": LAYERS,
        "hidden_size": DIM,
        "intermediate_size": HIDDEN,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": WIDTH,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "rope_scaling": null,
        "eos_token_id": [7, 8],
        "vocab_size": VOCAB,
        "num_experts": if arch == "qwen3_moe" { json!(EXPERTS) } else { Value::Null },
        "num_experts_per_tok": if arch == "qwen3_moe" { json!(USED) } else { Value::Null },
        "moe_intermediate_size": if arch == "qwen3_moe" { json!(EXPERT_HIDDEN) } else { Value::Null },
        "norm_topk_prob": arch == "qwen3_moe",
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
    })
}

/// Seven words, a merge and an end token; ID 8 is padding.
pub fn tokenizer() -> Value {
    let mut vocab = serde_json::Map::new();
    for (id, token) in ["a", "b", "c", "d", "e", "ab", "f"].iter().enumerate() {
        vocab.insert((*token).into(), json!(id));
    }
    json!({
        "model": {"type": "BPE", "vocab": vocab, "merges": [["a", "b"]]},
        "added_tokens": [{"id": 7, "content": "<|im_end|>"}],
    })
}

/// Little-endian bytes of `value` as BF16, F16 or F32.
pub fn factor(value: f32, dtype: &str) -> Vec<u8> {
    match dtype {
        "BF16" => value.to_le_bytes()[2..].to_vec(),
        "F16" => {
            // Exact for the multiples of 1/64 used here.
            let bits = value.to_bits();
            let exponent = ((bits >> 23) & 0xff) as i32 - 112;
            let half = if value == 0. {
                0
            } else {
                (bits >> 16) & 0x8000 | (exponent as u32) << 10 | (bits >> 13) & 0x3ff
            };
            (half as u16).to_le_bytes().to_vec()
        }
        _ => value.to_le_bytes().to_vec(),
    }
}

pub struct Rng(u32);

impl Default for Rng {
    fn default() -> Self {
        Self(0x9e37_79b9)
    }
}

impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 >> 16
    }
}

/// GGUF name, dimensions (innermost first) and F32 values of every tensor,
/// and the half-precision type of matrices that have one.
#[derive(Default)]
pub struct Twin(
    pub Vec<(String, Vec<u64>, Vec<f32>)>,
    pub std::collections::HashMap<String, &'static str>,
);

impl Twin {
    /// An F32 GGUF file with rotary base `base`, optionally with a Q8_0
    /// final norm, which is not a float vector.
    pub fn gguf(&self, arch: &str, base: f32, quantized_norm: bool) -> NamedTempFile {
        self.write(arch, base, quantized_norm, false)
    }

    /// Like `gguf`, with F16 and BF16 matrices where the model has them.
    pub fn gguf_half(&self, arch: &str, base: f32) -> NamedTempFile {
        self.write(arch, base, false, true)
    }

    fn write(&self, arch: &str, base: f32, quantized_norm: bool, half: bool) -> NamedTempFile {
        fn string(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes());
        }
        let mut meta = Vec::new();
        let mut keys = 0u64;
        let mut key = |meta: &mut Vec<u8>, name: &str, typ: u32| {
            keys += 1;
            string(meta, name);
            meta.extend(typ.to_le_bytes());
        };
        key(&mut meta, "general.architecture", 8);
        string(&mut meta, arch);
        for (name, value) in [
            ("block_count", LAYERS as u32),
            ("context_length", 64),
            ("embedding_length", DIM as u32),
            ("feed_forward_length", HIDDEN as u32),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", WIDTH as u32),
            ("expert_count", EXPERTS as u32),
            ("expert_used_count", USED as u32),
            ("expert_feed_forward_length", EXPERT_HIDDEN as u32),
        ] {
            if name.starts_with("expert") && arch != "qwen3moe" {
                continue;
            }
            key(&mut meta, &format!("{arch}.{name}"), 4);
            meta.extend(value.to_le_bytes());
        }
        for (name, value) in [
            ("rope.freq_base", base),
            ("attention.layer_norm_rms_epsilon", 1e-6),
        ] {
            key(&mut meta, &format!("{arch}.{name}"), 6);
            meta.extend(value.to_le_bytes());
        }
        let (mut index, mut data) = (Vec::new(), Vec::new());
        for (name, dims, values) in &self.0 {
            data.resize(data.len().next_multiple_of(32), 0);
            string(&mut index, name);
            index.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                index.extend(d.to_le_bytes());
            }
            let typed = self.1.get(name).filter(|_| half);
            if let Some(&dtype) = typed {
                let id: u32 = match dtype {
                    "F16" => 1,
                    "BF16" => 30,
                    // Q4_1, which Libellula does not read: 20 bytes per 32 values.
                    _ => 3,
                };
                index.extend(id.to_le_bytes());
                index.extend((data.len() as u64).to_le_bytes());
                if id == 3 {
                    data.extend(vec![0; values.len() / 32 * 20]);
                } else {
                    data.extend(values.iter().flat_map(|&v| factor(v, dtype)));
                }
            } else if quantized_norm && name == "output_norm.weight" {
                index.extend(8u32.to_le_bytes());
                index.extend((data.len() as u64).to_le_bytes());
                data.extend([0; 68]);
            } else {
                index.extend(0u32.to_le_bytes());
                index.extend((data.len() as u64).to_le_bytes());
                data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((self.0.len() as u64).to_le_bytes());
        bytes.extend(keys.to_le_bytes());
        bytes.extend(meta);
        bytes.extend(index);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(data);
        let file = NamedTempFile::new().unwrap();
        std::fs::write(file.path(), bytes).unwrap();
        file
    }
}

pub fn generate(path: &Path, args: &[&str]) -> (bool, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .arg("generate")
        .arg(path)
        .args(args)
        .output()
        .unwrap();
    let text = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    (out.status.success(), text)
}

/// Without options, a model with experts uses an evicting cache and one
/// prompt chunk, as a GGUF one does.
pub fn uses_expert_defaults(model: &Path) {
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .args(["benchmark", "inference"])
        .arg(model)
        .args(["--ids", "0,5", "--max-tokens", "1", "--cache", "1KiB"])
        .output()
        .unwrap();
    let text = String::from_utf8(out.stdout).unwrap();
    assert!(out.status.success(), "{text}");
    assert!(text.contains("Execution pool | prefill batch 2"), "{text}");
    assert!(text.contains("Weight cache adaptive"), "{text}");
}

fn line<'a>(text: &'a str, prefix: &str) -> &'a str {
    text.lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_default()
}

fn logits(text: &str) -> Vec<f32> {
    let list = line(text, "Winning logits [").trim_start_matches("Winning logits [");
    list.trim_end_matches(']')
        .split(", ")
        .map(|v| v.parse().unwrap())
        .collect()
}

/// `model` generates the twin's IDs, with logits within 0.001 of the
/// largest, streamed,
/// resident, pooled and with Q8 prompt batches.
pub fn matches_twin(model: &Path, twin: &Path) {
    let ids = ["--ids", "0,5,2,3,1,4", "--max-tokens", "8"];
    let (ok, expected) = generate(twin, &[&ids[..], &["--memory", "64MiB"]].concat());
    assert!(ok, "{expected}");
    for mode in [
        &["--memory", "64MiB"][..],
        &["--memory", "64MiB", "--cache", "32MiB", "--pool"],
        &[
            "--memory",
            "64MiB",
            "--cache",
            "32MiB",
            "--q8",
            "--prefill-batch",
            "4",
        ],
        &["--memory", "256KiB", "--cache", "0"],
    ] {
        let (ok, text) = generate(model, &[&ids[..], mode].concat());
        assert!(ok, "{text}");
        assert_eq!(
            line(&text, "Generated IDs"),
            line(&expected, "Generated IDs"),
            "{mode:?}"
        );
        // Rounding differs from the twin's and grows with depth, so the
        // tolerance follows the run's largest logit, not each token's.
        let expected = logits(&expected);
        let scale = 1. + expected.iter().fold(0f32, |peak, e| peak.max(e.abs()));
        for (a, e) in logits(&text).iter().zip(expected) {
            assert!((a - e).abs() <= 1e-3 * scale, "{mode:?} {a} {e}");
        }
    }
    // Text prompts use the byte-level vocabulary.
    let (ok, text) = generate(model, &["--prompt", "ab", "--max-tokens", "2"]);
    assert!(ok && text.contains("Prompt IDs [5]"), "{text}");
}

pub fn fails(path: &Path, message: &str) {
    let (ok, text) = generate(path, &["--ids", "0", "--max-tokens", "1"]);
    assert!(
        !ok && text.contains(message),
        "expected {message:?}, got {text}"
    );
}

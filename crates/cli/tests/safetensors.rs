//! Safetensors model directories, unquantized or MLX quantized. A random quantized model must generate exactly
//! what its dequantized F32 GGUF twin generates; broken directories fail
//! with a clear message.

mod hf;

use hf::{
    DIM, EXPERT_HIDDEN, EXPERTS, HIDDEN, LAYERS, Rng, Twin, VOCAB, WIDTH, factor, fails, generate,
    matches_twin, uses_expert_defaults,
};
use serde_json::{Value, json};
use tempfile::TempDir;

/// One safetensors tensor and its dequantized values for the twin.
struct Entry {
    name: String,
    dtype: &'static str,
    shape: Vec<u64>,
    bytes: Vec<u8>,
}

struct Model {
    config: Value,
    tokenizer: Value,
    entries: Vec<Entry>,
    twin: Twin,
    rng: Rng,
    /// Store matrices unquantized, in the dtype of their factors.
    plain: bool,
}

impl Model {
    fn new(arch: &str) -> Self {
        let mut config = hf::config(arch);
        config["quantization"] = json!({"group_size": 64, "bits": 4});
        Self {
            config,
            tokenizer: hf::tokenizer(),
            entries: Vec::new(),
            twin: Twin::default(),
            rng: Rng::default(),
            plain: false,
        }
    }

    fn next(&mut self) -> u32 {
        self.rng.next()
    }

    fn vector(&mut self, hf: &str, gguf: &str, len: usize, dtype: &'static str) {
        let values: Vec<f32> = (0..len)
            .map(|_| 0.5 + (self.next() % 32) as f32 / 32.)
            .collect();
        let bytes = values.iter().flat_map(|&v| factor(v, dtype)).collect();
        self.entries.push(Entry {
            name: hf.into(),
            dtype,
            shape: vec![len as u64],
            bytes,
        });
        self.twin.0.push((gguf.into(), vec![len as u64], values));
    }

    /// A quantized matrix with `rows` outputs and `cols` inputs.
    fn matrix(
        &mut self,
        hf: &str,
        gguf: &str,
        rows: usize,
        cols: usize,
        quant: (usize, usize, &'static str),
    ) {
        let (bits, group, dtype) = quant;
        if self.plain {
            // Multiples of 1/64 below 1/4 are exact in every float type.
            let values: Vec<f32> = (0..rows * cols)
                .map(|_| (self.next() % 32) as f32 / 64. - 0.25)
                .collect();
            self.entries.push(Entry {
                name: format!("{hf}.weight"),
                dtype,
                shape: vec![rows as u64, cols as u64],
                bytes: values.iter().flat_map(|&v| factor(v, dtype)).collect(),
            });
            self.twin.0.push((
                format!("{gguf}.weight"),
                vec![cols as u64, rows as u64],
                values,
            ));
            if dtype != "F32" {
                self.twin.1.insert(format!("{gguf}.weight"), dtype);
            }
            return;
        }
        let groups = cols / group;
        let mut codes = vec![0u32; rows * cols * bits / 32];
        let (mut scales, mut biases, mut values) = (Vec::new(), Vec::new(), Vec::new());
        for r in 0..rows {
            let s: Vec<f32> = (0..groups)
                .map(|_| (1 + self.next() % 4) as f32 / 64.)
                .collect();
            let b: Vec<f32> = s.iter().map(|&s| -s * (1 << (bits - 1)) as f32).collect();
            for c in 0..cols {
                let q = self.next() % (1 << bits);
                let bit = (r * cols + c) * bits;
                codes[bit / 32] |= q << (bit % 32);
                values.push(s[c / group] * q as f32 + b[c / group]);
            }
            scales.extend(s.iter().flat_map(|&v| factor(v, dtype)));
            biases.extend(b.iter().flat_map(|&v| factor(v, dtype)));
        }
        let shape = vec![rows as u64, groups as u64];
        let words = (cols * bits / 32) as u64;
        self.entries.extend([
            Entry {
                name: format!("{hf}.weight"),
                dtype: "U32",
                shape: vec![rows as u64, words],
                bytes: codes.iter().flat_map(|c| c.to_le_bytes()).collect(),
            },
            Entry {
                name: format!("{hf}.scales"),
                dtype,
                shape: shape.clone(),
                bytes: scales,
            },
            Entry {
                name: format!("{hf}.biases"),
                dtype,
                shape,
                bytes: biases,
            },
        ]);
        self.twin.0.push((
            format!("{gguf}.weight"),
            vec![cols as u64, rows as u64],
            values,
        ));
    }

    /// The same model with unquantized matrices.
    fn plain(arch: &str) -> Self {
        let mut m = Self::new(arch);
        m.plain = true;
        m.config["quantization"] = Value::Null;
        m.build_into(arch)
    }

    /// `LAYERS` layers. The embedding has F32 factors, layer 0 F16 and
    /// 8-bit groups of 32 for its feed-forward, the others BF16.
    fn build(arch: &str) -> Self {
        Self::new(arch).build_into(arch)
    }

    fn build_into(mut self, arch: &str) -> Self {
        let m = &mut self;
        let bf16 = (4, 64, "BF16");
        m.matrix(
            "model.embed_tokens",
            "token_embd",
            VOCAB,
            DIM,
            (4, 64, "F32"),
        );
        m.vector("model.norm.weight", "output_norm.weight", DIM, "BF16");
        for layer in 0..LAYERS {
            let (hf, gguf) = (format!("model.layers.{layer}"), format!("blk.{layer}"));
            let quant = if layer == 0 { (4, 64, "F16") } else { bf16 };
            let ffn = if layer == 0 { (8, 32, "F16") } else { bf16 };
            if layer == 0 && !m.plain {
                let experts = if arch == "qwen3_moe" {
                    "switch_mlp."
                } else {
                    ""
                };
                for part in ["gate_proj", "up_proj", "down_proj"] {
                    m.config["quantization"][format!("{hf}.mlp.{experts}{part}")] =
                        json!({"group_size": 32, "bits": 8});
                }
            }
            let norm = |p: &str| (format!("{hf}.{p}.weight"), format!("{gguf}.{p}.weight"));
            let (h, g) = norm("input_layernorm");
            m.vector(&h, &g.replace("input_layernorm", "attn_norm"), DIM, "BF16");
            let (h, g) = norm("post_attention_layernorm");
            m.vector(
                &h,
                &g.replace("post_attention_layernorm", "ffn_norm"),
                DIM,
                "F32",
            );
            for (part, name, rows, cols) in [
                ("self_attn.q_proj", "attn_q", 2 * WIDTH, DIM),
                ("self_attn.k_proj", "attn_k", WIDTH, DIM),
                ("self_attn.v_proj", "attn_v", WIDTH, DIM),
                ("self_attn.o_proj", "attn_output", DIM, 2 * WIDTH),
            ] {
                m.matrix(
                    &format!("{hf}.{part}"),
                    &format!("{gguf}.{name}"),
                    rows,
                    cols,
                    quant,
                );
            }
            if arch == "qwen3_moe" {
                // An 8-bit router, as MLX quantizes it.
                if !m.plain {
                    m.config["quantization"][format!("{hf}.mlp.gate")] =
                        json!({"group_size": 64, "bits": 8});
                }
                let router = if m.plain {
                    (4, 64, "F32")
                } else {
                    (8, 64, "F16")
                };
                let gate = (format!("{hf}.mlp.gate"), format!("{gguf}.ffn_gate_inp"));
                m.matrix(&gate.0, &gate.1, EXPERTS, DIM, router);
                for (part, name, rows, cols) in [
                    ("gate_proj", "ffn_gate_exps", EXPERT_HIDDEN, DIM),
                    ("up_proj", "ffn_up_exps", EXPERT_HIDDEN, DIM),
                    ("down_proj", "ffn_down_exps", DIM, EXPERT_HIDDEN),
                ] {
                    m.experts(&hf, part, &format!("{gguf}.{name}"), (rows, cols), ffn);
                }
            } else {
                for (part, name, rows, cols) in [
                    ("mlp.gate_proj", "ffn_gate", HIDDEN, DIM),
                    ("mlp.up_proj", "ffn_up", HIDDEN, DIM),
                    ("mlp.down_proj", "ffn_down", DIM, HIDDEN),
                ] {
                    m.matrix(
                        &format!("{hf}.{part}"),
                        &format!("{gguf}.{name}"),
                        rows,
                        cols,
                        ffn,
                    );
                }
            }
            head_norms(m, arch, &hf, &gguf);
        }
        self
    }

    /// The experts of one projection: separate tensors for Hugging Face,
    /// one 3D tensor per part for MLX, and one 3D tensor in the twin.
    fn experts(
        &mut self,
        hf: &str,
        part: &str,
        gguf: &str,
        (rows, cols): (usize, usize),
        quant: (usize, usize, &'static str),
    ) {
        let mut values = Vec::new();
        let first = self.entries.len();
        for e in 0..EXPERTS {
            self.matrix(
                &format!("{hf}.mlp.experts.{e}.{part}"),
                "x",
                rows,
                cols,
                quant,
            );
            values.extend(self.twin.0.pop().unwrap().2);
            self.twin.1.remove("x.weight");
        }
        if self.plain {
            if quant.2 != "F32" {
                self.twin.1.insert(format!("{gguf}.weight"), quant.2);
            }
        } else {
            let parts: Vec<Entry> = self.entries.drain(first..).collect();
            for (i, suffix) in ["weight", "scales", "biases"].iter().enumerate() {
                let stacked: Vec<&Entry> = parts.iter().skip(i).step_by(3).collect();
                let mut shape = vec![EXPERTS as u64];
                shape.extend(&stacked[0].shape);
                self.entries.push(Entry {
                    name: format!("{hf}.mlp.switch_mlp.{part}.{suffix}"),
                    dtype: stacked[0].dtype,
                    shape,
                    bytes: stacked.iter().flat_map(|e| e.bytes.clone()).collect(),
                });
            }
        }
        let dims = vec![cols as u64, rows as u64, EXPERTS as u64];
        self.twin.0.push((format!("{gguf}.weight"), dims, values));
    }

    fn header(&self) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        header.insert("__metadata__".into(), json!({"format": "mlx"}));
        let mut offset = 0;
        for e in &self.entries {
            let end = offset + e.bytes.len();
            header.insert(
                e.name.clone(),
                json!({"dtype": e.dtype, "shape": e.shape, "data_offsets": [offset, end]}),
            );
            offset = end;
        }
        serde_json::to_vec(&header).unwrap()
    }

    fn save_with(&self, header: &[u8]) -> TempDir {
        let dir = TempDir::new().unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        for e in &self.entries {
            bytes.extend(&e.bytes);
        }
        std::fs::write(dir.path().join("model.safetensors"), bytes).unwrap();
        std::fs::write(dir.path().join("config.json"), self.config.to_string()).unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            self.tokenizer.to_string(),
        )
        .unwrap();
        dir
    }

    fn save(&self) -> TempDir {
        self.save_with(&self.header())
    }

    /// Three shards that take the tensors in turn, so the parts of one
    /// quantized matrix lie in different files, and their index.
    fn save_sharded(&self) -> (TempDir, Value) {
        let dir = self.save_with(b"{}");
        std::fs::remove_file(dir.path().join("model.safetensors")).unwrap();
        let mut map = serde_json::Map::new();
        for shard in 0..3 {
            let name = format!("model-0000{}-of-00003.safetensors", shard + 1);
            let (mut header, mut data) = (serde_json::Map::new(), Vec::<u8>::new());
            for e in self.entries.iter().skip(shard).step_by(3) {
                let end = data.len() + e.bytes.len();
                header.insert(
                    e.name.clone(),
                    json!({"dtype": e.dtype, "shape": e.shape, "data_offsets": [data.len(), end]}),
                );
                data.extend(&e.bytes);
                map.insert(e.name.clone(), json!(name));
            }
            let header = serde_json::to_vec(&header).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(data);
            std::fs::write(dir.path().join(name), bytes).unwrap();
        }
        let index = json!({"metadata": {}, "weight_map": map});
        write_index(dir.path(), &index);
        (dir, index)
    }
}

/// Attention biases (Qwen2) or query and key norms (Qwen3).
fn head_norms(m: &mut Model, arch: &str, hf: &str, gguf: &str) {
    if arch == "qwen2" {
        for (p, len) in [("q", 2 * WIDTH), ("k", WIDTH), ("v", WIDTH)] {
            m.vector(
                &format!("{hf}.self_attn.{p}_proj.bias"),
                &format!("{gguf}.attn_{p}.bias"),
                len,
                "BF16",
            );
        }
        return;
    }
    m.vector(
        &format!("{hf}.self_attn.q_norm.weight"),
        &format!("{gguf}.attn_q_norm.weight"),
        WIDTH,
        "F16",
    );
    m.vector(
        &format!("{hf}.self_attn.k_norm.weight"),
        &format!("{gguf}.attn_k_norm.weight"),
        WIDTH,
        "BF16",
    );
}

fn write_index(dir: &std::path::Path, index: &Value) {
    let path = dir.join("model.safetensors.index.json");
    std::fs::write(path, index.to_string()).unwrap();
}

#[test]
fn quantized_models_match_their_dequantized_twins_in_every_mode() {
    for arch in ["qwen3", "qwen2"] {
        let model = Model::build(arch);
        let twin = model.twin.gguf(arch, 1e6, false);
        matches_twin(model.save().path(), twin.path());
    }
    let model = Model::build("qwen3");
    let twin = model.twin.gguf("qwen3", 1e6, false);
    matches_twin(model.save_sharded().0.path(), twin.path());
}

#[test]
fn unquantized_models_match_their_twins_in_every_mode() {
    for arch in ["qwen3", "qwen2"] {
        let model = Model::plain(arch);
        let twin = model.twin.gguf(arch, 1e6, false);
        matches_twin(model.save().path(), twin.path());
        // The same matrices as F16 and BF16 GGUF tensors give the same output.
        let half = model.twin.gguf_half(arch, 1e6);
        matches_twin(model.save().path(), half.path());
    }
    matches_twin(
        Model::plain("qwen3").save_sharded().0.path(),
        Model::plain("qwen3").twin.gguf("qwen3", 1e6, false).path(),
    );
    let mut model = Model::plain("qwen3");
    model.twin.1.insert("blk.0.attn_q.weight".into(), "Q4_1");
    fails(
        model.twin.gguf_half("qwen3", 1e6).path(),
        "unsupported Q4_1 weights for blk.0.attn_q.weight",
    );
    // MLX configs repeat their quantization as quantization_config; other
    // schemes have only the latter.
    let mut model = Model::plain("qwen3");
    model.config["quantization_config"] = json!({"quant_method": "gptq"});
    fails(model.save().path(), "unsupported quantization_config");
    let mut model = Model::plain("qwen3");
    model.entries[0].dtype = "U32";
    fails(
        model.save().path(),
        "missing quantization factors for model.embed_tokens",
    );
}

/// Apply `change` to a fresh model and expect `message`.
fn broken(change: impl FnOnce(&mut Model), message: &str) {
    let mut model = Model::build("qwen3");
    change(&mut model);
    fails(model.save().path(), message);
}

#[test]
fn rejects_unsupported_or_inconsistent_configs() {
    broken(
        |m| m.config["model_type"] = json!("llama"),
        "unsupported model type",
    );
    broken(
        |m| m.config["rope_scaling"] = json!({"type": "yarn"}),
        "unsupported rope scaling",
    );
    broken(
        |m| m.config["rope_parameters"] = json!({"rope_type": "yarn"}),
        "unsupported rope scaling",
    );
    broken(
        |m| m.config["use_sliding_window"] = json!(true),
        "sliding window",
    );
    broken(
        |m| m.config["hidden_size"] = json!(-1),
        "invalid hidden_size",
    );
    broken(
        |m| m.config["eos_token_id"] = json!("x"),
        "invalid eos_token_id",
    );
    broken(
        |m| m.config["vocab_size"] = Value::Null,
        "missing vocab_size",
    );
    broken(
        |m| m.config["quantization"] = json!({}),
        "missing quantization parameters",
    );
    broken(
        |m| m.config["quantization"]["model.embed_tokens"] = json!({"group_size": 64, "bits": 3}),
        "unsupported quantization of model.embed_tokens",
    );
    // Without an end token generation runs to the limit.
    let mut model = Model::build("qwen3");
    model.config["eos_token_id"] = Value::Null;
    let (ok, text) = generate(model.save().path(), &["--ids", "0", "--max-tokens", "1"]);
    assert!(ok, "{text}");
}

#[test]
fn rejects_unsupported_tokenizers() {
    broken(
        |m| m.tokenizer["model"]["type"] = Value::Null,
        "expected a byte-level BPE",
    );
    broken(
        |m| m.tokenizer["model"]["vocab"] = json!([]),
        "expected a byte-level BPE",
    );
    broken(
        |m| m.tokenizer["model"]["merges"] = json!([1]),
        "expected a byte-level BPE",
    );
    broken(
        |m| m.tokenizer["model"]["merges"] = json!([["a"]]),
        "expected a byte-level BPE",
    );
    broken(
        |m| m.tokenizer["added_tokens"] = json!([{"id": 9, "content": "x"}]),
        "outside the vocabulary",
    );
    broken(
        |m| m.tokenizer["added_tokens"] = json!([{"id": 0, "content": "x"}]),
        "one ID to two tokens",
    );
    // String merges and a missing added-token list are accepted.
    let mut model = Model::build("qwen3");
    model.tokenizer["model"]["merges"] = json!(["a b"]);
    model.tokenizer["added_tokens"] = Value::Null;
    let (ok, text) = generate(
        model.save().path(),
        &["--prompt", "ab", "--max-tokens", "1"],
    );
    assert!(ok && text.contains("Prompt IDs [5]"), "{text}");
}

#[test]
fn other_tokenizers_accept_only_token_ids() {
    let ids = ["--ids", "0,5", "--max-tokens", "3"];
    let mut model = Model::build("qwen3");
    let (ok, expected) = generate(model.save().path(), &ids);
    assert!(ok, "{expected}");
    model.tokenizer["model"] = json!({"type": "Unigram", "vocab": [["a", 0.0]]});
    let (ok, text) = generate(model.save().path(), &ids);
    let generated = |out: &str| {
        out.lines()
            .find(|l| l.contains("Generated IDs"))
            .map(str::to_owned)
    };
    assert!(ok && generated(&text).is_some(), "{text}");
    assert_eq!(generated(&text), generated(&expected));
    let (ok, text) = generate(model.save().path(), &["--prompt", "a", "--max-tokens", "1"]);
    assert!(!ok && text.contains("use --ids"), "{text}");
}

#[test]
fn reads_the_newer_name_of_the_expert_count() {
    let ids = ["--ids", "0,5", "--max-tokens", "3"];
    let mut model = Model::build("qwen3_moe");
    let (ok, expected) = generate(model.save().path(), &ids);
    assert!(ok, "{expected}");
    model.config["num_local_experts"] = model.config["num_experts"].take();
    let (ok, text) = generate(model.save().path(), &ids);
    let generated = |out: &str| {
        out.lines()
            .find(|l| l.contains("Generated IDs"))
            .map(str::to_owned)
    };
    assert!(ok && generated(&text).is_some(), "{text}");
    assert_eq!(generated(&text), generated(&expected));
}

#[test]
fn rejects_unexpected_or_inconsistent_tensors() {
    let rename = |from: &'static str, to: &'static str| {
        move |m: &mut Model| {
            let e = m.entries.iter_mut().find(|e| e.name == from).unwrap();
            e.name = to.into();
        }
    };
    let norm = "model.layers.0.input_layernorm.weight";
    broken(
        rename(norm, "model.layers.x.input_layernorm.weight"),
        "unexpected tensor",
    );
    broken(
        rename(norm, "model.layers.0.unknown.weight"),
        "unexpected tensor",
    );
    broken(rename(norm, "nodot"), "unexpected tensor");
    broken(
        rename(norm, "model.layers.0.input_layernorm.other"),
        "unexpected tensor",
    );
    broken(
        rename("model.norm.weight", "lm_head.scales"),
        "unexpected tensor",
    );
    broken(
        |m| m.entries.retain(|e| e.name != "model.embed_tokens.scales"),
        "missing quantization factors for model.embed_tokens",
    );
    broken(
        |m| {
            m.entries
                .iter_mut()
                .find(|e| e.name == "model.embed_tokens.scales")
                .unwrap()
                .shape = vec![VOCAB as u64, 2]
        },
        "invalid safetensors header",
    );
    broken(
        |m| {
            let e = m
                .entries
                .iter_mut()
                .find(|e| e.name == "model.embed_tokens.scales")
                .unwrap();
            e.shape = vec![VOCAB as u64];
            e.bytes.truncate(VOCAB * 4);
        },
        "unexpected quantized shapes",
    );
    // Scales and biases stored as packed words instead of floats.
    broken(
        |m| {
            for e in m.entries.iter_mut().filter(|e| {
                e.name == "model.embed_tokens.scales" || e.name == "model.embed_tokens.biases"
            }) {
                e.dtype = "U32";
                e.bytes
                    .resize(4 * e.shape.iter().product::<u64>() as usize, 0);
            }
        },
        "unsupported quantization of model.embed_tokens",
    );
    broken(
        |m| {
            let e = m
                .entries
                .iter_mut()
                .find(|e| e.name == "model.embed_tokens.biases")
                .unwrap();
            e.dtype = "BF16";
            e.bytes.truncate(e.bytes.len() / 2);
        },
        "unsupported quantization of model.embed_tokens",
    );
    broken(
        |m| {
            let e = m
                .entries
                .iter_mut()
                .find(|e| e.name == "model.norm.weight")
                .unwrap();
            e.dtype = "U32";
            e.bytes.extend(e.bytes.clone());
        },
        "unexpected tensor model.norm.weight",
    );
    // A matrix without rows passes the loader; no token fits its vocabulary.
    broken(
        |m| {
            for e in m.entries.iter_mut().filter(|e| {
                e.name.starts_with("lm_head") || e.name.starts_with("model.embed_tokens")
            }) {
                e.shape[0] = 0;
                e.bytes.clear();
            }
        },
        "EOS token outside the vocabulary",
    );
}

#[test]
fn rejects_broken_files() {
    let model = Model::build("qwen3");
    let (ok, text) = generate(model.twin.gguf("qwen3", 1e6, true).path(), &["--ids", "0"]);
    assert!(
        !ok && text.contains("expected float vector weights for output_norm.weight"),
        "{text}"
    );
    let header = model.header();
    for (bytes, message) in [
        (b"[]".to_vec(), "not an object"),
        (br#"{"x": {"dtype": "I8", "shape": [1], "data_offsets": [0, 1]}}"#.to_vec(), "unsupported dtype for x"),
        (br#"{"x": {"dtype": "F32", "shape": [1]}}"#.to_vec(), "invalid safetensors header: x"),
        (br#"{"x": {"dtype": "F32", "shape": [4611686018427387904, 8], "data_offsets": [0, 4]}}"#.to_vec(), "invalid safetensors header: x"),
        (br#"{"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4000000000]}}"#.to_vec(), "invalid safetensors header: x"),
        (b"{".to_vec(), "EOF"),
    ] {
        fails(model.save_with(&bytes).path(), message);
    }
    let dir = model.save_with(&header);
    let file = dir.path().join("model.safetensors");
    let mut bytes = std::fs::read(&file).unwrap();
    bytes[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&file, &bytes).unwrap();
    fails(dir.path(), "invalid safetensors header: size");
    std::fs::write(dir.path().join("config.json"), " ".repeat((1 << 20) + 1)).unwrap();
    fails(dir.path(), "config.json is too large");
    std::fs::write(dir.path().join("config.json"), "{").unwrap();
    fails(dir.path(), "EOF");
    std::fs::remove_file(dir.path().join("config.json")).unwrap();
    fails(dir.path(), "config.json");
    let dir = model.save();
    std::fs::remove_file(dir.path().join("model.safetensors")).unwrap();
    fails(dir.path(), "model.safetensors");
}

#[test]
fn rejects_broken_shard_indexes() {
    let model = Model::build("qwen3");
    let (dir, index) = model.save_sharded();
    let embedding = "model.embed_tokens.weight";
    let shard = |i: usize| json!(format!("model-0000{i}-of-00003.safetensors"));
    let changed = |change: &dyn Fn(&mut Value)| {
        let mut index = index.clone();
        change(&mut index);
        write_index(dir.path(), &index);
    };
    let invalid = "invalid safetensors index";
    let too_many: serde_json::Map<_, _> = (0..1025)
        .map(|i| (i.to_string(), json!(i.to_string())))
        .collect();
    for (change, message) in [
        (
            Box::new(|i: &mut Value| *i = json!({})) as Box<dyn Fn(&mut Value)>,
            invalid,
        ),
        (Box::new(|i| i["weight_map"] = json!({})), invalid),
        (Box::new(|i| i["weight_map"][embedding] = json!(1)), invalid),
        (
            Box::new(move |i| i["weight_map"] = Value::Object(too_many.clone())),
            invalid,
        ),
        (
            Box::new(|i| i["weight_map"][embedding] = json!("../model.safetensors")),
            "invalid file name",
        ),
        (
            Box::new(|i| i["weight_map"][embedding] = json!(".model.safetensors")),
            "invalid file name",
        ),
        (
            Box::new(|i| i["weight_map"][embedding] = json!("absent.safetensors")),
            "absent.safetensors",
        ),
        (
            Box::new(move |i| i["weight_map"][embedding] = shard(2)),
            "model.embed_tokens.weight is not in the safetensors index",
        ),
        (
            Box::new(|i| i["weight_map"]["extra"] = json!("model-00001-of-00003.safetensors")),
            "missing tensors in safetensors shards",
        ),
    ] {
        changed(&*change);
        fails(dir.path(), message);
    }
    std::fs::write(dir.path().join("model.safetensors.index.json"), "[").unwrap();
    fails(dir.path(), "EOF");
}

#[test]
fn mixture_of_experts_models_match_their_twins_in_every_mode() {
    // Hugging Face stores each expert apart; MLX stacks them in 3D.
    let plain = Model::plain("qwen3_moe");
    let twin = plain.twin.gguf("qwen3moe", 1e6, false);
    matches_twin(plain.save().path(), twin.path());
    matches_twin(plain.save_sharded().0.path(), twin.path());
    matches_twin(
        plain.save().path(),
        plain.twin.gguf_half("qwen3moe", 1e6).path(),
    );
    let mlx = Model::build("qwen3_moe");
    let dir = mlx.save();
    matches_twin(dir.path(), mlx.twin.gguf("qwen3moe", 1e6, false).path());
    uses_expert_defaults(dir.path());
}

type EntryChange<'a> = (Box<dyn Fn(&mut Entry) + 'a>, &'a str);

#[test]
fn rejects_other_routing_and_inconsistent_experts() {
    let routing = "unsupported mixture-of-experts routing";
    for (key, value) in [
        ("norm_topk_prob", json!(false)),
        ("decoder_sparse_step", json!(2)),
        ("mlp_only_layers", json!([1])),
    ] {
        let mut model = Model::plain("qwen3_moe");
        model.config[key] = value;
        fails(model.save().path(), routing);
    }
    let expert = |e: usize, part: &str| format!("model.layers.1.mlp.experts.{e}.{part}.weight");
    let unsupported = "unsupported experts for blk.1.ffn_up_exps.weight";
    let changes: [EntryChange<'_>; 3] = [
        (Box::new(|e| e.name = expert(7, "up_proj")), unsupported),
        (Box::new(|e| e.shape = vec![32, 128]), unsupported),
        (
            Box::new(|e| (e.dtype, e.shape) = ("U32", vec![32, 64])),
            unsupported,
        ),
    ];
    for (change, message) in changes {
        let mut model = Model::plain("qwen3_moe");
        let target = expert(1, "up_proj");
        change(model.entries.iter_mut().find(|e| e.name == target).unwrap());
        fails(model.save().path(), message);
    }
    // Every expert must have the same type as the first.
    let mut model = Model::plain("qwen3_moe");
    let target = expert(3, "up_proj");
    let entry = model.entries.iter_mut().find(|e| e.name == target).unwrap();
    entry.dtype = if entry.dtype == "BF16" { "F16" } else { "BF16" };
    fails(model.save().path(), unsupported);
    // Names that only look like experts.
    for name in [
        "model.layers.1.mlp.experts.0.mid_proj.weight",
        "model.layers.x.mlp.experts.0.up_proj.weight",
        "model.layers.1.mlp.experts.x.up_proj.weight",
        "model.layers.1.mlp.experts.0up_proj.weight",
    ] {
        let mut model = Model::plain("qwen3_moe");
        model.entries[0].name = name.into();
        fails(model.save().path(), &format!("unexpected tensor {name}"));
    }
    // A 3D MLX tensor whose leading dimension differs from its scales'.
    let mut model = Model::build("qwen3_moe");
    let codes = "model.layers.0.mlp.switch_mlp.gate_proj.weight";
    let entry = model.entries.iter_mut().find(|e| e.name == codes).unwrap();
    entry.shape = vec![2, 2 * entry.shape[1], entry.shape[2]];
    fails(
        model.save().path(),
        "model.layers.0.mlp.switch_mlp.gate_proj",
    );
}

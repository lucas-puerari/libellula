use std::io::Write;
use tempfile::NamedTempFile;

fn string(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

#[derive(Default)]
struct Fixture {
    meta: Vec<u8>,
    entries: u64,
    index: Vec<u8>,
    count: u64,
    data: Vec<u8>,
}

impl Fixture {
    fn key(&mut self, name: &str, typ: u32) {
        self.entries += 1;
        string(&mut self.meta, name);
        self.meta.extend(typ.to_le_bytes());
    }
    fn text(&mut self, key: &str, value: &str) {
        self.key(key, 8);
        string(&mut self.meta, value);
    }
    fn tensor(&mut self, name: &str, dims: &[u64], dtype: u32, values: &[f32]) {
        self.count += 1;
        self.data.resize(self.data.len().next_multiple_of(32), 0);
        string(&mut self.index, name);
        self.index.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            self.index.extend(d.to_le_bytes());
        }
        self.index.extend(dtype.to_le_bytes());
        self.index.extend((self.data.len() as u64).to_le_bytes());
        self.data
            .extend(values.iter().flat_map(|x| x.to_le_bytes()));
    }
    fn save(self) -> NamedTempFile {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(self.count.to_le_bytes());
        bytes.extend(self.entries.to_le_bytes());
        bytes.extend(self.meta);
        bytes.extend(self.index);
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.extend(self.data);
        let mut file = NamedTempFile::new().unwrap();
        file.write_all(&bytes).unwrap();
        file
    }
}

// One layer with two query heads and one KV head. One-hot embeddings
// make the output projection a deterministic transition a -> b -> c -> EOS.
pub fn model(case: &str) -> NamedTempFile {
    if let Some(variant) = case.strip_prefix("qwen3:") {
        return qwen(variant, "qwen3");
    }
    if let Some(variant) = case.strip_prefix("qwen2:") {
        return qwen(variant, "qwen2");
    }
    if let Some(variant) = case.strip_prefix("muse-glimmer:") {
        return glimmer(variant);
    }
    if let Some(variant) = case.strip_prefix("gemma4:") {
        return gemma(variant);
    }
    if let Some(variant) = case.strip_prefix("glm4moe:") {
        return glm(variant);
    }
    if let Some(variant) = case.strip_prefix("qwen4exp:") {
        return hybrid(variant);
    }
    if let Some(variant) = case.strip_prefix("qwen3moe:") {
        return qwen(variant, "qwen3moe");
    }
    let mut m = Fixture::default();
    let arch = match case {
        "arch" => "unknown",
        "yarn" => "mistral3",
        _ => "llama",
    };
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 1u32),
        ("context_length", 16),
        ("embedding_length", 4),
        ("feed_forward_length", 256),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
    ] {
        m.key(&format!("{arch}.{name}"), 4);
        m.meta.extend(value.to_le_bytes());
    }
    m.key(&format!("{arch}.attention.layer_norm_rms_epsilon"), 6);
    m.meta
        .extend(if case == "eps" { 0f32 } else { 1e-5f32 }.to_le_bytes());
    if matches!(case, "yarn" | "factor" | "scaling") {
        m.text(
            &format!("{arch}.rope.scaling.type"),
            if case == "scaling" { "bad" } else { "yarn" },
        );
        m.key(&format!("{arch}.rope.scaling.factor"), 6);
        m.meta
            .extend(if case == "factor" { 0f32 } else { 2f32 }.to_le_bytes());
    }
    m.text(
        "tokenizer.ggml.pre",
        if case == "pre" { "unknown" } else { "tekken" },
    );
    m.text("tokenizer.ggml.model", "gpt2");
    m.key("tokenizer.ggml.add_bos_token", 7);
    m.meta.push(u8::from(case != "no_bos"));
    m.key("tokenizer.ggml.bos_token_id", 4);
    m.meta.extend(0u32.to_le_bytes());
    m.key("tokenizer.ggml.eos_token_id", 4);
    m.meta.extend(3u32.to_le_bytes());
    m.key("tokenizer.ggml.tokens", 9);
    m.meta.extend(8u32.to_le_bytes());
    m.meta.extend(4u64.to_le_bytes());
    for name in ["a", "b", "c", "</s>"] {
        string(&mut m.meta, name);
    }
    let identity = [
        1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.,
    ];
    m.tensor(
        "token_embd.weight",
        &[4, 4],
        // Q4_1, which Libellula does not decode.
        if case == "embedding" { 3 } else { 0 },
        &identity,
    );
    if !matches!(case, "attention" | "ffn" | "tied") {
        let mut transition = identity;
        transition.rotate_right(4);
        m.tensor("output.weight", &[4, 4], 0, &transition);
    }
    let norm = if case == "nan" { f32::NAN } else { 1. };
    m.tensor(
        "output_norm.weight",
        &[4],
        u32::from(case == "norm"),
        &[norm; 4],
    );
    m.tensor("blk.0.attn_norm.weight", &[4], 0, &[1.; 4]);
    m.tensor("blk.0.ffn_norm.weight", &[4], 0, &[1.; 4]);
    m.tensor(
        if case == "missing" {
            "other"
        } else {
            "blk.0.attn_q.weight"
        },
        &[4, 4],
        0,
        &[0.; 16],
    );
    m.tensor(
        "blk.0.attn_k.weight",
        &[4, if case == "shape" { 1 } else { 2 }],
        0,
        &[0.; 8],
    );
    let mut v = [0.; 8];
    let mut out = [0.; 16];
    if case == "attention" {
        v[0] = 1.;
        out[8] = 2.;
    }
    m.tensor("blk.0.attn_v.weight", &[4, 2], 0, &v);
    m.tensor("blk.0.attn_output.weight", &[4, 4], 0, &out);
    let mut up = [0.; 1024];
    let mut down = [0.; 1024];
    if case == "ffn" {
        up[0] = 1.;
        down[256] = 1.;
    }
    m.tensor("blk.0.ffn_up.weight", &[4, 256], 0, &up);
    m.tensor("blk.0.ffn_gate.weight", &[4, 256], 0, &up);
    if case != "count" {
        let dtype = match case {
            "q4_0" => 2,
            "q4_k" => 12,
            "q6_k" => 14,
            "q5_0" => 6,
            "q5_1" => 7,
            "q8_0" => 8,
            "q5_k" => 13,
            "q2_k" => 10,
            "q3_k" => 11,
            _ => 0,
        };
        m.tensor("blk.0.ffn_down.weight", &[256, 4], dtype, &down);
    }
    m.save()
}

/// Reproducible weights in `base - scale..base + scale`.
struct Random(u64);

impl Random {
    fn values(&mut self, count: u64, base: f32, scale: f32) -> Vec<f32> {
        (0..count)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
                let unit = (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.;
                base + scale * unit
            })
            .collect()
    }
}

// A Muse Glimmer decoder with random weights: five layers, of which the
// fourth attends to everything and the others to the last four positions.
fn glimmer(case: &str) -> NamedTempFile {
    let arch = "muse-glimmer";
    let mut m = Fixture::default();
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 5u32),
        ("context_length", 128),
        ("embedding_length", 8),
        ("feed_forward_length", 12),
        ("vocab_size", 8),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
        (
            "attention.sliding_window",
            if case == "window" { 0 } else { 4 },
        ),
    ] {
        m.key(&format!("{arch}.{name}"), 4);
        m.meta.extend(value.to_le_bytes());
    }
    let cap = if case == "cap" { -1f32 } else { 3. };
    let scale = if case == "scale" { f32::NAN } else { 0.5 };
    for (name, value) in [
        ("rope.freq_base", 10000f32),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("final_logit_softcapping", cap),
        ("logit_scale", scale),
    ] {
        m.key(&format!("{arch}.{name}"), 6);
        m.meta.extend(value.to_le_bytes());
    }
    m.key(&format!("{arch}.attention.sliding_window_pattern"), 9);
    m.meta.extend(7u32.to_le_bytes());
    let pattern = &[1, 1, 1, 0, 1][usize::from(case == "pattern")..];
    m.meta.extend((pattern.len() as u64).to_le_bytes());
    m.meta.extend(pattern);
    if case == "text" {
        m.text("tokenizer.ggml.model", "gpt2");
        m.text("tokenizer.ggml.pre", "inkling2");
        for (name, words) in [
            ("tokens", &["a", "b", "ab", "1", "2", "12", "Ġ", "</s>"][..]),
            ("merges", &["a b"]),
        ] {
            m.key(&format!("tokenizer.ggml.{name}"), 9);
            m.meta.extend(8u32.to_le_bytes());
            m.meta.extend((words.len() as u64).to_le_bytes());
            for word in words {
                string(&mut m.meta, word);
            }
        }
    } else {
        m.text("tokenizer.ggml.model", "no_vocab");
    }
    let mut random = Random(1);
    let mut tensor = |name: &str, dims: &[u64], base: f32, scale: f32| {
        let values = random.values(dims.iter().product(), base, scale);
        m.tensor(name, dims, 0, &values);
    };
    tensor("token_embd.weight", &[8, 8], 0., 1.);
    tensor("output.weight", &[8, 8], 0., 1.);
    tensor("output_norm.weight", &[8], 1., 0.3);
    for layer in 0..5 {
        for (part, dims, base, scale) in [
            ("attn_norm", &[8][..], 1., 0.3),
            ("post_attention_norm", &[8], 1., 0.3),
            ("ffn_norm", &[8], 1., 0.3),
            ("post_ffw_norm", &[8], 1., 0.3),
            ("attn_q_norm", &[4], 2., 0.3),
            ("attn_k_norm", &[4], 1., 0.3),
            ("attn_q", &[8, 16], 0., 1.),
            ("attn_k", &[8, 8], 0., 1.),
            ("attn_v", &[8, 8], 0., 1.),
            ("attn_gate", &[8, 16], 0., 1.),
            ("attn_output", &[16, 8], 0., 1.),
            ("ffn_gate", &[8, 12], 0., 1.),
            ("ffn_up", &[8, 12], 0., 1.),
            ("ffn_down", &[12, 8], 0., 1.),
        ] {
            tensor(&format!("blk.{layer}.{part}.weight"), dims, base, scale);
        }
    }
    m.save()
}

// A Gemma 4 decoder with random weights: two layers over the last four
// positions, then one over everything whose keys are also its values.
// Cases starting with "fused" or "split" add experts.
fn gemma(case: &str) -> NamedTempFile {
    let arch = "gemma4";
    let experts = case.starts_with("fused") || case.starts_with("split");
    let mut m = Fixture::default();
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 3u32),
        ("context_length", 128),
        ("embedding_length", 8),
        ("feed_forward_length", 12),
        ("vocab_size", 8),
        ("attention.head_count", 4),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("attention.key_length_swa", 4),
        ("attention.value_length_swa", 4),
        ("rope.dimension_count", 8),
        ("rope.dimension_count_swa", 4),
        (
            "attention.sliding_window",
            if case == "window" { 0 } else { 4 },
        ),
        ("attention.shared_kv_layers", u32::from(case == "shared")),
        ("embedding_length_per_layer_input", 0),
    ] {
        m.key(&format!("{arch}.{name}"), 4);
        m.meta.extend(value.to_le_bytes());
    }
    if experts {
        for (name, value) in [
            ("expert_count", 4u32),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 6),
        ] {
            m.key(&format!("{arch}.{name}"), 4);
            m.meta.extend(value.to_le_bytes());
        }
    }
    for (name, value) in [
        ("rope.freq_base", 1e6f32),
        ("rope.freq_base_swa", 1e4),
        ("attention.layer_norm_rms_epsilon", 1e-6),
        ("final_logit_softcapping", 4.),
    ] {
        m.key(&format!("{arch}.{name}"), 6);
        m.meta.extend(value.to_le_bytes());
    }
    m.key(&format!("{arch}.attention.sliding_window_pattern"), 9);
    m.meta.extend(7u32.to_le_bytes());
    let pattern = &[1, 1, 0][usize::from(case == "pattern")..];
    m.meta.extend((pattern.len() as u64).to_le_bytes());
    m.meta.extend(pattern);
    // One count for every layer, or one per layer.
    let kv_heads = if case == "scalar" { [2; 3] } else { [2, 2, 1] };
    if case == "scalar" {
        m.key(&format!("{arch}.attention.head_count_kv"), 4);
        m.meta.extend(2u32.to_le_bytes());
    } else {
        m.key(&format!("{arch}.attention.head_count_kv"), 9);
        m.meta.extend(5u32.to_le_bytes());
        m.meta.extend(3u64.to_le_bytes());
        for heads in kv_heads {
            m.meta.extend((heads as u32).to_le_bytes());
        }
    }
    if case == "text" {
        m.text("tokenizer.ggml.model", "gemma4");
        for (name, words) in [
            (
                "tokens",
                &["a", "b", "▁", "▁a", "\n", "\n\n", "<0xC3>", "<0xA8>"][..],
            ),
            ("merges", &["▁ a"]),
        ] {
            m.key(&format!("tokenizer.ggml.{name}"), 9);
            m.meta.extend(8u32.to_le_bytes());
            m.meta.extend((words.len() as u64).to_le_bytes());
            for word in words {
                string(&mut m.meta, word);
            }
        }
    } else {
        m.text("tokenizer.ggml.model", "no_vocab");
    }
    let mut random = Random(5);
    let mut tensor = |name: &str, dims: &[u64], base: f32, scale: f32| {
        let values = random.values(dims.iter().product(), base, scale);
        m.tensor(name, dims, 0, &values);
    };
    tensor("token_embd.weight", &[8, 8], 0., 0.5);
    tensor("output_norm.weight", &[8], 1., 0.3);
    for (layer, kv) in kv_heads.into_iter().enumerate() {
        let width = if layer < 2 { 4 } else { 8 };
        for (part, dims, base, scale) in [
            ("attn_norm.weight", &[8][..], 1., 0.3),
            ("post_attention_norm.weight", &[8], 1., 0.3),
            ("ffn_norm.weight", &[8], 1., 0.3),
            ("post_ffw_norm.weight", &[8], 1., 0.3),
            ("layer_output_scale.weight", &[1], 0.8, 0.1),
            ("attn_q_norm.weight", &[width], 1., 0.3),
            ("attn_k_norm.weight", &[width], 1., 0.3),
            ("attn_q.weight", &[8, 4 * width], 0., 1.),
            ("attn_k.weight", &[8, kv * width], 0., 1.),
            ("attn_v.weight", &[8, kv * width], 0., 1.),
            ("attn_output.weight", &[4 * width, 8], 0., 1.),
            ("ffn_gate.weight", &[8, 12], 0., 1.),
            ("ffn_up.weight", &[8, 12], 0., 1.),
            ("ffn_down.weight", &[12, 8], 0., 1.),
        ] {
            if layer < 2 || part != "attn_v.weight" {
                tensor(&format!("blk.{layer}.{part}"), dims, base, scale);
            }
        }
        if !experts {
            continue;
        }
        for (part, dims, base, scale) in [
            ("pre_ffw_norm_2.weight", &[8][..], 1., 0.3),
            ("post_ffw_norm_1.weight", &[8], 1., 0.3),
            ("post_ffw_norm_2.weight", &[8], 1., 0.3),
            ("ffn_gate_inp.scale", &[8], 2., 0.5),
            ("ffn_gate_inp.weight", &[8, 4], 0., 1.),
            ("ffn_down_exps.scale", &[4], 1., 0.5),
            ("ffn_down_exps.weight", &[6, 8, 4], 0., 1.),
        ] {
            tensor(&format!("blk.{layer}.{part}"), dims, base, scale);
        }
        if case.starts_with("fused") {
            let name = format!("blk.{layer}.ffn_gate_up_exps.weight");
            tensor(&name, &[8, 12, 4], 0., 1.);
        } else {
            for part in ["gate", "up"] {
                let name = format!("blk.{layer}.ffn_{part}_exps.weight");
                tensor(&name, &[8, 6, 4], 0., 1.);
            }
        }
    }
    // The first half of the full-attention heads' pairs rotates.
    m.tensor("rope_freqs.weight", &[4], 0, &[1., 1., 1e30, 1e30]);
    m.save()
}

// A GLM-4.5 decoder with random weights: a dense layer, two with experts
// and a prediction block that is not used. Router biases outweigh the
// differences between probabilities.
fn glm(case: &str) -> NamedTempFile {
    let arch = "glm4moe";
    let mut m = Fixture::default();
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 4u32),
        ("context_length", 128),
        ("embedding_length", 8),
        ("feed_forward_length", if case == "hidden" { 0 } else { 12 }),
        ("vocab_size", 8),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        // Half of each head rotates.
        ("rope.dimension_count", 4),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_group_count", if case == "groups" { 2 } else { 1 }),
        ("expert_feed_forward_length", 6),
        ("expert_shared_count", u32::from(case != "shared")),
        ("expert_gating_func", if case == "gating" { 1 } else { 2 }),
        (
            "leading_dense_block_count",
            if case == "lead" { 9 } else { 1 },
        ),
        ("nextn_predict_layers", 1),
    ] {
        m.key(&format!("{arch}.{name}"), 4);
        m.meta.extend(value.to_le_bytes());
    }
    for (name, value) in [
        ("rope.freq_base", 1e6f32),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        (
            "expert_weights_scale",
            if case == "scale" { 2. } else { 1. },
        ),
    ] {
        m.key(&format!("{arch}.{name}"), 6);
        m.meta.extend(value.to_le_bytes());
    }
    m.key(&format!("{arch}.expert_weights_norm"), 7);
    m.meta.push(u8::from(case != "sum"));
    if case == "sections" {
        m.key(&format!("{arch}.rope.dimension_sections"), 9);
        m.meta.extend(5u32.to_le_bytes());
        m.meta.extend(4u64.to_le_bytes());
        for n in [1u32, 1, 0, 0] {
            m.meta.extend(n.to_le_bytes());
        }
    }
    if case == "text" {
        m.text("tokenizer.ggml.model", "gpt2");
        m.text("tokenizer.ggml.pre", "glm4");
        for (name, words) in [
            ("tokens", &["a", "b", "ab", "Ġ", "1", "2", "12", "121"][..]),
            ("merges", &["a b", "1 2"]),
        ] {
            m.key(&format!("tokenizer.ggml.{name}"), 9);
            m.meta.extend(8u32.to_le_bytes());
            m.meta.extend((words.len() as u64).to_le_bytes());
            for word in words {
                string(&mut m.meta, word);
            }
        }
    } else {
        m.text("tokenizer.ggml.model", "no_vocab");
    }
    let mut random = Random(9);
    let mut tensor = |name: &str, dims: &[u64], base: f32, scale: f32| {
        let values = random.values(dims.iter().product(), base, scale);
        m.tensor(name, dims, 0, &values);
    };
    tensor("token_embd.weight", &[8, 8], 0., 0.5);
    tensor("output_norm.weight", &[8], 1., 0.3);
    tensor("output.weight", &[8, 8], 0., 1.);
    for layer in 0..4 {
        let mut part = |part: &str, dims: &[u64], base: f32, scale: f32| {
            tensor(&format!("blk.{layer}.{part}"), dims, base, scale);
        };
        for name in ["attn_norm.weight", "post_attention_norm.weight"] {
            part(name, &[8], 1., 0.3);
        }
        if case == "norms" {
            part("attn_q_norm.weight", &[8], 1., 0.3);
            part("attn_k_norm.weight", &[8], 1., 0.3);
        }
        for (name, width) in [("q", 32), ("k", 16), ("v", 16)] {
            part(&format!("attn_{name}.weight"), &[8, width], 0., 1.);
            part(&format!("attn_{name}.bias"), &[width], 0., 0.5);
        }
        part("attn_output.weight", &[32, 8], 0., 1.);
        if layer == 0 {
            part("ffn_gate.weight", &[8, 12], 0., 1.);
            part("ffn_up.weight", &[8, 12], 0., 1.);
            part("ffn_down.weight", &[12, 8], 0., 1.);
            continue;
        }
        part("ffn_gate_inp.weight", &[8, 4], 0., 1.);
        part("exp_probs_b.bias", &[4], 0., 1.);
        for name in ["gate", "up"] {
            part(&format!("ffn_{name}_exps.weight"), &[8, 6, 4], 0., 1.);
            part(&format!("ffn_{name}_shexp.weight"), &[8, 6], 0., 1.);
        }
        part("ffn_down_exps.weight", &[6, 8, 4], 0., 1.);
        part("ffn_down_shexp.weight", &[6, 8], 0., 1.);
        if layer == 3 {
            part("nextn.eh_proj.weight", &[16, 8], 0., 1.);
            for name in ["enorm", "hnorm", "shared_head_norm"] {
                part(&format!("nextn.{name}.weight"), &[8], 1., 0.3);
            }
        }
    }
    m.save()
}

// A Qwen4 decoder with random weights: linear attention in every layer but
// the fourth, the n-gram embedding in the second and one prediction block.
fn hybrid(case: &str) -> NamedTempFile {
    let arch = "qwen4exp";
    let mut m = Fixture::default();
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 6u32),
        ("nextn_predict_layers", 1),
        ("context_length", 128),
        ("embedding_length", 8),
        ("vocab_size", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 4),
        ("expert_count", 3),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 6),
        ("expert_shared_feed_forward_length", 5),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 4),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.inner_size", if case == "inner" { 12 } else { 8 }),
        ("hyper_connection.count", 2),
        ("hyper_connection.low_rank", 3),
        ("attention.indexer.head_count", 1),
        ("attention.indexer.key_length", 4),
        ("attention.indexer.top_k", 32),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 1),
        ("ple.conv_kernel", 2),
        ("ple.eos_token_id", 4),
        ("embedding_length_per_layer_input", 4),
    ] {
        if case != name {
            m.key(&format!("{arch}.{name}"), 4);
            m.meta.extend(value.to_le_bytes());
        }
    }
    for (name, value) in [
        ("rope.freq_base", 10000f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        m.key(&format!("{arch}.{name}"), 6);
        m.meta.extend(value.to_le_bytes());
    }
    let ple_layers = if case == "layers" { &[1, 2][..] } else { &[1] };
    for (name, kind, values) in [
        ("rope.dimension_sections", 4u32, &[1u64, 1, 0, 0][..]),
        ("attention.compress_ratios", 4, &[0, 0, 0, 4, 0, 4]),
        ("attention.recurrent_layers", 7, &[1, 1, 1, 0, 1, 0]),
        ("ple.layers", 4, ple_layers),
        (
            "ple.layer_multipliers",
            10,
            &[23703573157769, 20109073645365, 8052911324071],
        ),
        ("ple.head_offsets", 10, &[0, 11]),
        ("ple.head_vocab_sizes", 10, &[11, 13]),
    ] {
        if case == name {
            continue;
        }
        m.key(&format!("{arch}.{name}"), 9);
        m.meta.extend(kind.to_le_bytes());
        m.meta.extend((values.len() as u64).to_le_bytes());
        for value in values {
            let width = match kind {
                4 => 4,
                7 => 1,
                _ => 8,
            };
            m.meta.extend(&value.to_le_bytes()[..width]);
        }
    }
    if case == "text" {
        m.text("tokenizer.ggml.model", "gpt2");
        m.text("tokenizer.ggml.pre", "qwen4");
        for (name, words) in [
            ("tokens", &["a", "b", "ab", "1", "2", "12", "Ġ", "</s>"][..]),
            ("merges", &["a b"]),
        ] {
            m.key(&format!("tokenizer.ggml.{name}"), 9);
            m.meta.extend(8u32.to_le_bytes());
            m.meta.extend((words.len() as u64).to_le_bytes());
            for word in words {
                string(&mut m.meta, word);
            }
        }
    } else {
        m.text("tokenizer.ggml.model", "no_vocab");
    }
    let mut random = Random(2);
    let mut tensor = |name: &str, dims: &[u64], base: f32, scale: f32| {
        let values = random.values(dims.iter().product(), base, scale);
        m.tensor(name, dims, 0, &values);
    };
    tensor("token_embd.weight", &[8, 8], 0., 1.);
    tensor("output.weight", &[8, 8], 0., 1.);
    let rows = if case == "table" { 23 } else { 24 };
    let table = if case == "missing" {
        "other.weight"
    } else {
        "per_layer_token_embd.weight"
    };
    tensor(table, &[4, rows], 0., 1.);
    tensor("output_hc_norm.weight", &[16], 1., 0.3);
    tensor("output_hc_down.weight", &[16, 3], 0., 1.);
    tensor("output_hc_up.weight", &[3, 16], 0., 1.);
    for layer in 0..6 {
        let mut parts = vec![
            ("hc_attn_norm.weight", &[16][..], 1., 0.3),
            ("hc_attn_down_inject.weight", &[16, 5], 0., 1.),
            ("hc_attn_up.weight", &[3, 16], 0., 1.),
            ("hc_ffn_norm.weight", &[16], 1., 0.3),
            ("hc_ffn_down_inject.weight", &[16, 5], 0., 1.),
            ("hc_ffn_up.weight", &[3, 16], 0., 1.),
            ("ffn_gate_inp.weight", &[8, 3], 0., 1.),
            ("ffn_gate_inp_shexp.weight", &[8], 0., 1.),
            ("ffn_gate_exps.weight", &[8, 6, 3], 0., 1.),
            ("ffn_up_exps.weight", &[8, 6, 3], 0., 1.),
            ("ffn_down_exps.weight", &[6, 8, 3], 0., 1.),
            ("ffn_gate_shexp.weight", &[8, 5], 0., 1.),
            ("ffn_up_shexp.weight", &[8, 5], 0., 1.),
            ("ffn_down_shexp.weight", &[5, 8], 0., 1.),
        ];
        if [3, 5].contains(&layer) {
            parts.extend([
                ("attn_q.weight", &[8, 32][..], 0., 1.),
                ("attn_k.weight", &[8, 8], 0., 1.),
                ("attn_v.weight", &[8, 8], 0., 1.),
                ("attn_output.weight", &[16, 8], 0., 1.),
                ("attn_q_norm.weight", &[8], 1., 0.3),
                ("attn_k_norm.weight", &[8], 1., 0.3),
                ("indexer.q_proj.weight", &[8, 4], 0., 1.),
                ("indexer.k_proj.weight", &[8, 4], 0., 1.),
                ("indexer.q_norm.weight", &[4], 1., 0.3),
                ("indexer.k_norm.weight", &[4], 1., 0.3),
            ]);
        } else {
            parts.extend([
                ("attn_qkv_gate.weight", &[8, 24][..], 0., 1.),
                ("ssm_conv1d.weight", &[4, 16], 0., 1.),
                ("ssm_dt.bias", &[2], 0., 1.),
                ("ssm_a", &[2], -0.6, 0.2),
                ("ssm_beta_alpha.weight", &[8, 4], 0., 1.),
                ("ssm_norm.weight", &[4], 1., 0.3),
                ("ssm_out.weight", &[8, 8], 0., 1.),
            ]);
        }
        if layer == 1 {
            parts.extend([
                ("ple_key.weight", &[8, 16][..], 0., 1.),
                ("ple_value.weight", &[8, 8], 0., 1.),
                ("ple_conv1d.weight", &[2, 16], 0., 1.),
                ("ple_norm_key.weight", &[16], 1., 0.3),
                ("ple_norm_query.weight", &[16], 1., 0.3),
                ("ple_norm_conv.weight", &[16], 1., 0.3),
            ]);
        }
        if layer == 5 {
            parts.extend([
                ("nextn.eh_proj.weight", &[16, 8][..], 0., 1.),
                ("nextn.enorm.weight", &[8], 1., 0.3),
                ("nextn.hnorm.weight", &[16], 1., 0.3),
                ("nextn.hc_head_norm.weight", &[16], 1., 0.3),
                ("nextn.hc_head_down.weight", &[16, 3], 0., 1.),
                ("nextn.hc_head_up.weight", &[3, 16], 0., 1.),
            ]);
        }
        for (part, dims, base, scale) in parts {
            tensor(&format!("blk.{layer}.{part}"), dims, base, scale);
        }
    }
    m.save()
}

// A tied-output dense Qwen3 decoder. Two query heads of width four share
// one KV head. As in Qwen3 the query projection may be wider than the model.
// The Qwen2 variant has projection biases instead of query and key norms.
fn qwen(case: &str, arch: &str) -> NamedTempFile {
    let mut m = Fixture::default();
    m.text("general.architecture", arch);
    for (name, value) in [
        ("block_count", 1u32),
        ("context_length", 16),
        ("embedding_length", 4),
        ("feed_forward_length", 12),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
    ] {
        m.key(&format!("{arch}.{name}"), 4);
        m.meta.extend(value.to_le_bytes());
    }
    if arch == "qwen3moe" {
        let used = if case == "experts" { 5u32 } else { 2 };
        for (name, value) in [
            ("expert_count", 4u32),
            ("expert_used_count", used),
            ("expert_feed_forward_length", 4),
        ] {
            m.key(&format!("{arch}.{name}"), 4);
            m.meta.extend(value.to_le_bytes());
        }
    }
    for (name, value) in [
        ("rope.freq_base", 1_000_000_f32),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        m.key(&format!("{arch}.{name}"), 6);
        m.meta.extend(value.to_le_bytes());
    }
    m.text(
        "tokenizer.ggml.pre",
        if case == "pre" { "unknown" } else { "qwen2" },
    );
    m.text(
        "tokenizer.ggml.model",
        if case == "model" { "llama" } else { "gpt2" },
    );
    m.key("tokenizer.ggml.add_bos_token", 7);
    m.meta.push(0);
    m.key("tokenizer.ggml.eos_token_id", 4);
    m.meta.extend(5u32.to_le_bytes());
    let vocab = ["a", "b", "c", "B", "aB", "<|im_end|>"];
    let tokens = if case == "vocab" {
        &vocab[..5]
    } else {
        &vocab[..]
    };
    for (name, words) in [("tokens", tokens), ("merges", &["a B"][..])] {
        m.key(&format!("tokenizer.ggml.{name}"), 9);
        m.meta.extend(8u32.to_le_bytes());
        m.meta.extend((words.len() as u64).to_le_bytes());
        for word in words {
            string(&mut m.meta, word);
        }
    }

    let mut embeddings = [0.; 24];
    for (i, id) in [0, 1, 2, 4].into_iter().enumerate() {
        embeddings[id * 4 + i] = 1.;
    }
    m.tensor("token_embd.weight", &[4, 6], 0, &embeddings);
    for name in [
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        m.tensor(name, &[4], 0, &[1.; 4]);
    }
    if arch == "qwen2" {
        // All projection weights are zero, so every value equals the V bias.
        // The output maps its channel 2 onto 'c'; without the bias the
        // residual alone repeats the last token.
        for (part, len) in [("q", 8), ("k", 4), ("v", 4)] {
            if case == format!("missing_{part}") {
                continue;
            }
            let mut bias = vec![0.25; len];
            if part == "v" {
                bias = vec![0., 0., 1., 0.];
            }
            let len = if case == format!("shape_{part}") {
                len + 1
            } else {
                len
            };
            bias.resize(len, 0.);
            m.tensor(&format!("blk.0.attn_{part}.bias"), &[len as u64], 0, &bias);
        }
        let mut out = [0.; 32];
        out[2 * 8 + 2] = 2.;
        m.tensor("blk.0.attn_q.weight", &[4, 8], 0, &[0.; 32]);
        m.tensor("blk.0.attn_k.weight", &[4, 4], 0, &[0.; 16]);
        m.tensor("blk.0.attn_v.weight", &[4, 4], 0, &[0.; 16]);
        m.tensor("blk.0.attn_output.weight", &[8, 4], 0, &out);
        m.tensor("blk.0.ffn_gate.weight", &[4, 12], 0, &[0.; 48]);
        m.tensor("blk.0.ffn_up.weight", &[4, 12], 0, &[0.; 48]);
        m.tensor("blk.0.ffn_down.weight", &[12, 4], 0, &[0.; 48]);
        return m.save();
    }
    for (part, scales) in [("q", [1.5, 1., 0.25, 1.]), ("k", [0.25, 1., 1.5, 1.])] {
        if case == format!("missing_{part}") {
            continue;
        }
        let name = format!("blk.0.attn_{part}_norm.weight");
        if case == format!("shape_{part}") {
            m.tensor(&name, &[8], 0, &[1.; 8]);
        } else {
            m.tensor(&name, &[4], 0, &scales);
        }
    }

    if arch == "qwen3moe" {
        // Attention is zero. For 'a' the normalized input is 2 in channel 0,
        // so router logits are [0, 0, 10, 8]: experts 2 and 3 with weights
        // 0.88 and 0.12. Each expert's first hidden unit is silu(2) * 2.
        // Expert 2 writes it to 'c', expert 3 three times as much to 'b'.
        // Correct weights pick 'c'; equal weights would pick 'b' and wrong
        // experts leave 'a'. For 'b' all logits tie, so experts 0 and 1,
        // which write nothing, are chosen.
        m.tensor("blk.0.attn_q.weight", &[4, 8], 0, &[0.; 32]);
        m.tensor("blk.0.attn_k.weight", &[4, 4], 0, &[0.; 16]);
        m.tensor("blk.0.attn_v.weight", &[4, 4], 0, &[0.; 16]);
        m.tensor("blk.0.attn_output.weight", &[8, 4], 0, &[0.; 32]);
        let mut router = [0.; 16];
        router[2 * 4] = 5.;
        router[3 * 4] = 4.;
        m.tensor("blk.0.ffn_gate_inp.weight", &[4, 4], 0, &router);
        let mut gate = [0.; 64];
        for e in 0..4 {
            gate[e * 16] = 1.;
        }
        let rows = if case == "shape_exps" { 3 } else { 4 };
        m.tensor("blk.0.ffn_gate_exps.weight", &[4, 4, 4], 0, &gate);
        m.tensor("blk.0.ffn_up_exps.weight", &[4, rows, 4], 0, &gate);
        let mut down = [0.; 64];
        down[2 * 16 + 2 * 4] = 1.;
        down[3 * 16 + 4] = 3.;
        m.tensor("blk.0.ffn_down_exps.weight", &[4, 4, 4], 0, &down);
        return m.save();
    }

    // Only the small second query contributes to the output. A single
    // normalization across the full projection leaves it too small.
    let mut q = [0.; 32];
    q[1] = 1.;
    q[4 * 4 + 1] = 0.02;
    let mut k = [0.; 16];
    k[2 * 4] = 0.02;
    let mut v = [0.; 16];
    v[0] = 1.;
    let mut out = [0.; 32];
    out[2 * 8 + 4] = 0.525;
    m.tensor("blk.0.attn_q.weight", &[4, 8], 0, &q);
    m.tensor("blk.0.attn_k.weight", &[4, 4], 0, &k);
    m.tensor("blk.0.attn_v.weight", &[4, 4], 0, &v);
    m.tensor("blk.0.attn_output.weight", &[8, 4], 0, &out);
    m.tensor("blk.0.ffn_gate.weight", &[4, 12], 0, &[0.; 48]);
    m.tensor("blk.0.ffn_up.weight", &[4, 12], 0, &[0.; 48]);
    m.tensor("blk.0.ffn_down.weight", &[12, 4], 0, &[0.; 48]);
    m.save()
}

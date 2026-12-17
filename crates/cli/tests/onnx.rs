//! ONNX Runtime GenAI model directories. A random block-quantized model
//! must generate exactly what its dequantized F32 GGUF twin generates;
//! broken graphs fail with a clear message. The qwen3 model mixes the
//! naming of onnx-community exports (layer 0: separate projections with
//! zero points) and of the ONNX Runtime GenAI builder (later layers: fused
//! projections, symmetric codes); the qwen2 model is a builder export with
//! attention biases and an embedding tied to the head; the qwen3_moe model
//! has QMoE experts and an unquantized embedding.

mod hf;

use hf::{
    DIM, EXPERT_HIDDEN, EXPERTS, HIDDEN, LAYERS, Rng, Twin, USED, VOCAB, WIDTH, factor, fails,
    matches_twin, uses_expert_defaults,
};
use serde_json::{Value, json};
use tempfile::TempDir;

const FLOAT: u64 = 1;
const UINT8: u64 = 2;
const INT64: u64 = 7;
const FLOAT16: u64 = 10;
const BFLOAT16: u64 = 16;
/// The tables use this base although config.json says 1000000.
const TABLE_BASE: f64 = 10_000.;

const Q_PROJ: &str = "/model/layers.0/attn/q_proj/MatMulNBits";
const K_PROJ: &str = "/model/layers.0/attn/k_proj/MatMulNBits";

/// Bits, block size, scale type and whether there are zero points.
#[derive(Clone, Copy)]
struct Quant(usize, usize, u64, bool);

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn int(out: &mut Vec<u8>, field: u64, v: u64) {
    varint(out, field << 3);
    varint(out, v);
}

fn bytes(out: &mut Vec<u8>, field: u64, data: &[u8]) {
    varint(out, field << 3 | 2);
    varint(out, data.len() as u64);
    out.extend(data);
}

struct Init {
    name: String,
    dtype: u64,
    dims: Vec<u64>,
    data: Vec<u8>,
    /// Extra encoded fields.
    extra: Vec<u8>,
    /// External data entries (key, value); empty for inline data.
    external: Vec<(String, String)>,
}

impl Init {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        // Dimensions are packed for 3D tensors and repeated otherwise.
        if self.dims.len() == 3 {
            let mut packed = Vec::new();
            for &d in &self.dims {
                varint(&mut packed, d);
            }
            bytes(&mut out, 1, &packed);
        } else {
            for &d in &self.dims {
                int(&mut out, 1, d);
            }
        }
        int(&mut out, 2, self.dtype);
        bytes(&mut out, 8, self.name.as_bytes());
        if self.external.is_empty() {
            bytes(&mut out, 9, &self.data);
        } else {
            for (key, value) in &self.external {
                let mut entry = Vec::new();
                bytes(&mut entry, 1, key.as_bytes());
                bytes(&mut entry, 2, value.as_bytes());
                // Unknown fields, skipped.
                bytes(&mut entry, 3, b"x");
                int(&mut entry, 4, 1);
                bytes(&mut out, 13, &entry);
            }
            int(&mut out, 14, 1);
        }
        out.extend(&self.extra);
        out
    }
}

#[derive(Default)]
struct Node {
    name: String,
    op: String,
    inputs: Vec<String>,
    outputs: Vec<String>,
    ints: Vec<(&'static str, i64)>,
    floats: Vec<(&'static str, f32)>,
    strings: Vec<(&'static str, &'static str)>,
}

impl Node {
    fn new(op: &str, inputs: &[&str], ints: &[(&'static str, i64)]) -> Self {
        Self {
            name: format!("/{op}"),
            op: op.into(),
            inputs: inputs.iter().map(|&i| i.into()).collect(),
            outputs: Vec::new(),
            ints: ints.to_vec(),
            floats: Vec::new(),
            strings: Vec::new(),
        }
    }

    fn named(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for input in &self.inputs {
            bytes(&mut out, 1, input.as_bytes());
        }
        for output in &self.outputs {
            bytes(&mut out, 2, output.as_bytes());
        }
        bytes(&mut out, 3, self.name.as_bytes());
        bytes(&mut out, 4, self.op.as_bytes());
        bytes(&mut out, 7, b"com.microsoft");
        // An unknown varint field.
        int(&mut out, 30, 1);
        for (name, value) in &self.ints {
            let mut attribute = Vec::new();
            bytes(&mut attribute, 1, name.as_bytes());
            int(&mut attribute, 3, *value as u64);
            int(&mut attribute, 20, 2);
            bytes(&mut out, 5, &attribute);
        }
        for (name, value) in &self.strings {
            let mut attribute = Vec::new();
            bytes(&mut attribute, 1, name.as_bytes());
            bytes(&mut attribute, 4, value.as_bytes());
            int(&mut attribute, 20, 3);
            bytes(&mut out, 5, &attribute);
        }
        for (name, value) in &self.floats {
            let mut attribute = Vec::new();
            bytes(&mut attribute, 1, name.as_bytes());
            varint(&mut attribute, 2 << 3 | 5);
            attribute.extend(value.to_le_bytes());
            bytes(&mut attribute, 21, b"doc");
            bytes(&mut out, 5, &attribute);
        }
        out
    }
}

struct Model {
    config: Value,
    inits: Vec<Init>,
    nodes: Vec<Node>,
    twin: Twin,
    rng: Rng,
    /// External data files.
    files: Vec<(String, Vec<u8>)>,
}

impl Model {
    fn init(&mut self, name: &str, dtype: u64, dims: &[u64], data: Vec<u8>) {
        self.inits.push(Init {
            name: name.into(),
            dtype,
            dims: dims.to_vec(),
            data,
            extra: Vec::new(),
            external: Vec::new(),
        });
    }

    fn find(&mut self, name: &str) -> &mut Init {
        self.inits.iter_mut().find(|i| i.name == name).unwrap()
    }

    fn node(&mut self, op: &str) -> &mut Node {
        self.nodes.iter_mut().find(|n| n.op == op).unwrap()
    }

    fn vector(&mut self, name: &str, gguf: &str, len: usize, dtype: u64) {
        let values: Vec<f32> = (0..len)
            .map(|_| 0.5 + (self.rng.next() % 32) as f32 / 32.)
            .collect();
        let kind = match dtype {
            FLOAT16 => "F16",
            BFLOAT16 => "BF16",
            _ => "F32",
        };
        let data = values.iter().flat_map(|&v| factor(v, kind)).collect();
        self.init(name, dtype, &[len as u64], data);
        self.twin.0.push((gguf.into(), vec![len as u64], values));
    }

    /// Add a node, its output named after it unless it has outputs, and
    /// return its first output.
    fn push(&mut self, mut node: Node) -> String {
        if node.outputs.is_empty() {
            node.outputs = vec![format!("{}/output_0", node.name)];
        }
        let output = node.outputs[0].clone();
        self.nodes.push(node);
        output
    }

    /// Add a node with `count` outputs and return them.
    fn push_split(&mut self, mut node: Node, names: Vec<String>) -> Vec<String> {
        node.outputs = names.clone();
        self.nodes.push(node);
        names
    }

    fn node_named(&mut self, name: &str) -> &mut Node {
        self.nodes.iter_mut().find(|n| n.name == name).unwrap()
    }

    /// Codes, scales and zero points, or symmetric codes around the middle
    /// code, of a block-quantized matrix with `cols` inputs whose rows are
    /// the `parts` one after the other, and the dequantized twins.
    fn quantize(
        &mut self,
        prefix: &str,
        parts: &[(String, usize)],
        cols: usize,
        quant: Quant,
        matmul: bool,
    ) -> [String; 3] {
        let Quant(bits, block, dtype, zero) = quant;
        let blocks = cols / block;
        let kind = match dtype {
            FLOAT16 => "F16",
            BFLOAT16 => "BF16",
            _ => "F32",
        };
        let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
        let (mut codes, mut scales, mut zeros, mut values) = (vec![], vec![], vec![], vec![]);
        for _ in 0..rows {
            let s: Vec<f32> = (0..blocks)
                .map(|_| (1 + self.rng.next() % 4) as f32 / 64.)
                .collect();
            let z: Vec<u32> = (0..blocks)
                .map(|_| match zero {
                    true => self.rng.next() % (1 << bits),
                    false => 1 << (bits - 1),
                })
                .collect();
            let q: Vec<u32> = (0..cols).map(|_| self.rng.next() % (1 << bits)).collect();
            for (c, &q) in q.iter().enumerate() {
                values.push(s[c / block] * (q as f32 - z[c / block] as f32));
            }
            for (packed, out) in [(&q, &mut codes), (&z, &mut zeros)] {
                if bits == 4 {
                    out.extend(
                        packed
                            .chunks(2)
                            .map(|p| (p[0] | p.get(1).unwrap_or(&0) << 4) as u8),
                    );
                } else {
                    out.extend(packed.iter().map(|&v| v as u8));
                }
            }
            scales.extend(s.iter().flat_map(|&v| factor(v, kind)));
        }
        let mut names = [".qweight", ".scales", ".qzeros"].map(|s| format!("{prefix}{s}"));
        let (rows, blocks) = (rows as u64, blocks as u64);
        let zero_width = (blocks * bits as u64).div_ceil(8);
        let width = cols as u64 * bits as u64 / 8;
        match matmul {
            true => self.init(&names[0], UINT8, &[rows, blocks, width / blocks], codes),
            false => self.init(&names[0], UINT8, &[rows, width], codes),
        }
        self.init(&names[1], dtype, &[rows, blocks], scales);
        match zero {
            true => self.init(&names[2], UINT8, &[rows, zero_width], zeros),
            false => names[2].clear(),
        }
        let mut values = values.chunks(cols);
        for (gguf, rows) in parts {
            let part = values.by_ref().take(*rows).flatten().copied().collect();
            self.twin.0.push((
                format!("{gguf}.weight"),
                vec![cols as u64, *rows as u64],
                part,
            ));
        }
        names
    }

    /// A MatMulNBits node named `node` computing the `parts` of `input`,
    /// returning its output.
    fn matmul(
        &mut self,
        node: &str,
        parts: &[(String, usize)],
        cols: usize,
        quant: Quant,
        input: &str,
    ) -> String {
        let module = node.trim_start_matches('/').replace('/', ".");
        let names = self.quantize(&module, parts, cols, quant, true);
        let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
        let ints = [
            ("K", cols as i64),
            ("N", rows as i64),
            ("bits", quant.0 as i64),
            ("block_size", quant.1 as i64),
            ("accuracy_level", 4),
        ];
        let inputs: Vec<&str> = [input, &names[0], &names[1], &names[2]]
            .into_iter()
            .filter(|i| !i.is_empty())
            .collect();
        self.push(Node::new("MatMulNBits", &inputs, &ints).named(node))
    }

    /// One layer wired as the exporters wire it: projections separate in
    /// onnx-community naming or fused in builder naming, its attention
    /// biases if `bias` (qwen2, packed q|k|v without norms) or q and k
    /// norms, and experts instead of a feed-forward if `moe`.
    fn layer(&mut self, layer: usize, fused: bool, bias: bool, moe: bool, quant: [Quant; 2]) {
        let path = format!("/model/layers.{layer}");
        let hf = format!("model.layers.{layer}");
        let part = |name: &str, rows: usize| (format!("blk.{layer}.{name}"), rows);
        let [quant, down] = quant;
        // The first layer's norm has no residual to add.
        let weight = format!("{hf}.input_layernorm.weight");
        let norm = match layer {
            0 => Node::new("SimplifiedLayerNormalization", &["x", &weight], &[]),
            _ => Node::new(
                "SkipSimplifiedLayerNormalization",
                &["x", "residual", &weight],
                &[],
            ),
        };
        let x = self.push(norm.named(&format!("{path}/input_layernorm/LayerNorm")));
        let [q, k, v]: [String; 3] = if fused {
            let qkv = [
                part("attn_q", 2 * WIDTH),
                part("attn_k", WIDTH),
                part("attn_v", WIDTH),
            ];
            let node = format!("{path}/attn/qkv_proj/MatMul_Q8");
            let out = self.matmul(&node, &qkv, DIM, quant, &x);
            if bias {
                let name = format!("{hf}.attn.qkv_proj.Add.bias");
                let mut data = Vec::new();
                for (gguf, rows) in &qkv {
                    let values: Vec<f32> = (0..*rows)
                        .map(|_| (self.rng.next() % 32) as f32 / 64. - 0.25)
                        .collect();
                    data.extend(values.iter().flat_map(|v| v.to_le_bytes()));
                    let name = format!("{gguf}.bias");
                    self.twin.0.push((name, vec![*rows as u64], values));
                }
                self.init(&name, FLOAT, &[4 * WIDTH as u64], data);
                let add = Node::new("Add", &[&out, &name], &[]);
                let add = self.push(add.named(&format!("{path}/attn/qkv_proj/Add")));
                [add, String::new(), String::new()]
            } else {
                let split = format!("{path}/attn/qkv_proj/Split");
                let node = Node::new("Split", &[&out, "sizes"], &[("axis", -1)]).named(&split);
                let names = (0..3).map(|i| format!("{split}/output_{i}")).collect();
                self.push_split(node, names).try_into().unwrap()
            }
        } else {
            [
                ("attn/q_proj", "attn_q", 2 * WIDTH),
                ("attn/k_proj", "attn_k", WIDTH),
                ("attn/v_proj", "attn_v", WIDTH),
            ]
            .map(|(module, name, rows)| {
                let node = format!("{path}/{module}/MatMulNBits");
                self.matmul(&node, &[part(name, rows)], DIM, quant, &x)
            })
        };
        let [q, k, v] = if bias {
            [q, k, v]
        } else {
            // Per head, between reshapes.
            let norm = |m: &mut Self, value: &str, name: &str| {
                let module = format!("{path}/attn/{name}");
                let reshape = Node::new("Reshape", &[value, "shape"], &[]);
                let heads = m.push(reshape.named(&format!("{module}/Reshape_1")));
                let weight = format!("{hf}.attn.{name}.layernorm.weight");
                let norm = Node::new("SimplifiedLayerNormalization", &[&heads, &weight], &[]);
                let normed = m.push(norm.named(&format!("{module}/SimplifiedLayerNormalization")));
                let reshape = Node::new("Reshape", &[&normed, "shape"], &[]);
                m.push(reshape.named(&format!("{module}/Reshape_2")))
            };
            // A cast to the same type changes nothing.
            let cast = Node::new("Cast", &[&v], &[("to", 1)]);
            let v = self.push(cast.named(&format!("{path}/attn/v_proj/Cast")));
            [norm(self, &q, "q_norm"), norm(self, &k, "k_norm"), v]
        };
        let mut attention = Node::new(
            "GroupQueryAttention",
            &[&q, &k, &v],
            &[
                ("num_heads", 2),
                ("kv_num_heads", 1),
                ("do_rotary", 1),
                ("rotary_interleaved", 0),
            ],
        )
        .named(&format!("{path}/attn/GroupQueryAttention"));
        // The scale is optional; when present it must be 1/sqrt(width).
        if layer == 0 {
            attention.floats = vec![("scale", 1. / (WIDTH as f32).sqrt()), ("softcap", 0.)];
        }
        let attention = self.push(attention);
        let o = format!("{path}/attn/o_proj/MatMul_Q8");
        let o = self.matmul(
            &o,
            &[part("attn_output", DIM)],
            2 * WIDTH,
            quant,
            &attention,
        );
        let weight = format!("{hf}.post_attention_layernorm.weight");
        let norm = Node::new("SkipSimplifiedLayerNormalization", &["x", &o, &weight], &[]);
        let x = self.push(norm.named(&format!("{path}/post_attention_layernorm/SkipLayerNorm")));
        if moe {
            self.moe(layer, quant, down.2, &x);
            return;
        }
        let [gate, up]: [String; 2] = if fused {
            let gate_up = [part("ffn_gate", HIDDEN), part("ffn_up", HIDDEN)];
            let node = format!("{path}/mlp/gate_up_proj/MatMul_Q8");
            let out = self.matmul(&node, &gate_up, DIM, quant, &x);
            let split = Node::new("Split", &[&out], &[("axis", -1), ("num_outputs", 2)]);
            let split = split.named(&format!("{path}/mlp/gate_up_proj/Split"));
            let names = ["gate_proj", "up_proj"]
                .map(|p| format!("{path}/mlp/{p}/MatMul/output_0"))
                .to_vec();
            self.push_split(split, names).try_into().unwrap()
        } else {
            [("mlp/gate_proj", "ffn_gate"), ("mlp/up_proj", "ffn_up")].map(|(module, name)| {
                let node = format!("{path}/{module}/MatMulNBits");
                self.matmul(&node, &[part(name, HIDDEN)], DIM, quant, &x)
            })
        };
        let sigmoid = Node::new("Sigmoid", &[&gate], &[]);
        let sigmoid = self.push(sigmoid.named(&format!("{path}/mlp/act_fn/Sigmoid")));
        // Either operand order multiplies the same.
        let (silu, product) = match layer {
            0 => ([&gate, &sigmoid], [0, 1]),
            _ => ([&sigmoid, &gate], [1, 0]),
        };
        let silu = Node::new("Mul", &[silu[0].as_str(), silu[1]], &[]);
        let silu = self.push(silu.named(&format!("{path}/mlp/act_fn/Mul")));
        let operands = [silu.as_str(), up.as_str()];
        let mul = Node::new("Mul", &[operands[product[0]], operands[product[1]]], &[]);
        let mul = self.push(mul.named(&format!("{path}/mlp/Mul")));
        let down_proj = format!("{path}/mlp/down_proj/MatMul_Q8");
        self.matmul(&down_proj, &[part("ffn_down", DIM)], HIDDEN, down, &mul);
    }

    /// Symmetric codes and scales of each of `rows` rows of `cols` columns.
    /// Their values are the last twin entry.
    fn symmetric(&mut self, rows: usize, cols: usize, quant: Quant) -> Vec<[Vec<u8>; 2]> {
        let names = self.quantize("x", &[("x".into(), rows)], cols, quant, true);
        let mut take = |name: &str| {
            let index = self.inits.iter().position(|i| i.name == name).unwrap();
            self.inits.remove(index).data
        };
        let (codes, scales) = (take(&names[0]), take(&names[1]));
        let (code_row, scale_row) = (codes.len() / rows, scales.len() / rows);
        (0..rows)
            .map(|r| {
                [
                    codes[r * code_row..(r + 1) * code_row].to_vec(),
                    scales[r * scale_row..(r + 1) * scale_row].to_vec(),
                ]
            })
            .collect()
    }

    /// A QMoE node with symmetric experts, the down projection's scales in
    /// `down`, and its 8-bit router. Layer 0 also has zero biases, a quant
    /// type and per-projection bits.
    fn moe(&mut self, layer: usize, quant: Quant, down: u64, x: &str) {
        let Quant(bits, block, dtype, _) = quant;
        let quant = Quant(bits, block, dtype, false);
        let down_quant = Quant(bits, block, down, false);
        let path = format!("/model/layers.{layer}/moe");
        let gguf = format!("blk.{layer}");
        let router = [(format!("{gguf}.ffn_gate_inp"), EXPERTS)];
        let router_quant = Quant(8, 32, FLOAT, false);
        let router = self.matmul(
            &format!("{path}/router/MatMul_Q8"),
            &router,
            DIM,
            router_quant,
            x,
        );
        let reshape = Node::new("Reshape", &[&router, "shape"], &[]);
        let router = self.push(reshape.named(&format!("{path}/router/Reshape")));
        let (mut fc1, mut fc2) = ([vec![], vec![]], [vec![], vec![]]);
        let mut twins: [Vec<f32>; 3] = Default::default();
        for _ in 0..EXPERTS {
            let gate = self.symmetric(EXPERT_HIDDEN, DIM, quant);
            twins[0].extend(self.twin.0.pop().unwrap().2);
            let up = self.symmetric(EXPERT_HIDDEN, DIM, quant);
            twins[1].extend(self.twin.0.pop().unwrap().2);
            let down = self.symmetric(DIM, EXPERT_HIDDEN, down_quant);
            twins[2].extend(self.twin.0.pop().unwrap().2);
            // Gate and up rows alternate.
            for row in gate.iter().zip(&up).flat_map(|(g, u)| [g, u]) {
                fc1[0].extend(&row[0]);
                fc1[1].extend(&row[1]);
            }
            for row in &down {
                fc2[0].extend(&row[0]);
                fc2[1].extend(&row[1]);
            }
        }
        let (e, hidden, dim) = (EXPERTS as u64, EXPERT_HIDDEN as u64, DIM as u64);
        let prefix = format!("model.layers.{layer}.moe.experts");
        let mut inputs = vec![x.to_string(), router];
        for (name, [codes, scales], rows, cols, dtype) in [
            ("gate_up_proj", fc1, 2 * hidden, dim, dtype),
            ("down_proj", fc2, dim, hidden, down),
        ] {
            let names = ["qweight", "scales", "bias"].map(|s| format!("{prefix}.{name}.{s}"));
            let width = cols * bits as u64 / 8;
            self.init(&names[0], UINT8, &[e, rows, width], codes);
            self.init(&names[1], dtype, &[e, rows, cols / block as u64], scales);
            if layer == 0 {
                let zeros = vec![0; (4 * e * rows) as usize];
                self.init(&names[2], FLOAT, &[e, rows], zeros);
            } else {
                inputs.extend([names[0].clone(), names[1].clone(), String::new()]);
                continue;
            }
            inputs.extend(names);
        }
        inputs.resize(14, String::new());
        for (name, (cols, rows), values) in [
            ("ffn_gate_exps", (dim, hidden), &twins[0]),
            ("ffn_up_exps", (dim, hidden), &twins[1]),
            ("ffn_down_exps", (hidden, dim), &twins[2]),
        ] {
            let dims = vec![cols, rows, e];
            self.twin
                .0
                .push((format!("{gguf}.{name}.weight"), dims, values.clone()));
        }
        let inputs: Vec<&str> = inputs.iter().map(String::as_str).collect();
        let mut node = Node::new(
            "QMoE",
            &inputs,
            &[
                ("expert_weight_bits", bits as i64),
                ("block_size", block as i64),
                ("k", USED as i64),
                ("normalize_routing_weights", 1),
                ("swiglu_fusion", 1),
                ("use_sparse_mixer", 0),
            ],
        )
        .named(&format!("{path}/QMoE"));
        node.floats = vec![("activation_alpha", 1.), ("activation_beta", 0.)];
        node.strings = vec![("activation_type", "swiglu")];
        if layer == 0 {
            node.strings.push(("quant_type", "int"));
            node.ints.push(("fc1_expert_weight_bits", bits as i64));
        }
        self.push(node);
    }

    /// `LAYERS` layers, the first 4-bit in blocks of 32 with F32 scales,
    /// the others 8-bit in blocks of 64 with F16 scales and BF16 scales for
    /// their down projections. The embedding and head share 8-bit codes in
    /// blocks of 32: stored for the embedding in qwen3, for the head in
    /// qwen2. The qwen3_moe embedding is unquantized, in `embedding`.
    fn build(arch: &str) -> Self {
        Self::build_with(arch, BFLOAT16)
    }

    fn build_with(arch: &str, embedding_type: u64) -> Self {
        let qwen3 = arch == "qwen3";
        let moe = arch == "qwen3_moe";
        let mut config = hf::config(arch);
        config["rope_theta"] = Value::Null;
        config["rope_parameters"] = json!({"rope_theta": 1_000_000.0, "rope_type": "default"});
        let mut m = Self {
            config,
            inits: Vec::new(),
            nodes: Vec::new(),
            twin: Twin::default(),
            rng: Rng::default(),
            files: Vec::new(),
        };
        let shared = Quant(8, 32, FLOAT, qwen3);
        let ints = [("bits", 8), ("block_size", 32)];
        let embedding = [("token_embd".to_string(), VOCAB)];
        if qwen3 {
            let names = m.quantize("model.embed_tokens", &embedding, DIM, shared, false);
            let gather = Node::new(
                "GatherBlockQuantized",
                &[&names[0], "input_ids", &names[1], &names[2]],
                &ints,
            );
            m.nodes
                .push(gather.named("/model/embed_tokens/GatherBlockQuantized"));
        }
        if moe {
            // These random weights generate an end token, which the twin
            // does not have: run both to the limit.
            m.config["eos_token_id"] = Value::Null;
            let values: Vec<f32> = (0..VOCAB * DIM)
                .map(|_| (m.rng.next() % 64) as f32 / 64. - 0.5)
                .collect();
            let kind = match embedding_type {
                FLOAT16 => "F16",
                BFLOAT16 => "BF16",
                _ => "F32",
            };
            let data = values.iter().flat_map(|&v| factor(v, kind)).collect();
            let name = "model.embed_tokens.weight";
            m.init(name, embedding_type, &[VOCAB as u64, DIM as u64], data);
            let dims = vec![DIM as u64, VOCAB as u64];
            m.twin.0.push(("token_embd.weight".into(), dims, values));
            let gather = Node::new("Gather", &[name, "input_ids"], &[("axis", 0)]);
            m.nodes.push(gather.named("/model/embed_tokens/Gather"));
        }
        for layer in 0..LAYERS {
            let hf = format!("model.layers.{layer}");
            let gguf = format!("blk.{layer}");
            let (quant, down) = match layer {
                0 => (Quant(4, 32, FLOAT, qwen3), Quant(4, 32, FLOAT, qwen3)),
                _ => (Quant(8, 64, FLOAT16, false), Quant(8, 64, BFLOAT16, false)),
            };
            m.vector(
                &format!("{hf}.input_layernorm.weight"),
                &format!("{gguf}.attn_norm.weight"),
                DIM,
                FLOAT,
            );
            m.vector(
                &format!("{hf}.post_attention_layernorm.weight"),
                &format!("{gguf}.ffn_norm.weight"),
                DIM,
                FLOAT,
            );
            if arch != "qwen2" {
                let (q, k) = if layer == 0 {
                    (FLOAT16, FLOAT)
                } else {
                    (FLOAT, BFLOAT16)
                };
                m.vector(
                    &format!("{hf}.attn.q_norm.layernorm.weight"),
                    &format!("{gguf}.attn_q_norm.weight"),
                    WIDTH,
                    q,
                );
                m.vector(
                    &format!("{hf}.attn.k_norm.layernorm.weight"),
                    &format!("{gguf}.attn_k_norm.weight"),
                    WIDTH,
                    k,
                );
            }
            let fused = !qwen3 || layer > 0;
            m.layer(layer, fused, arch == "qwen2", moe, [quant, down]);
        }
        let weight = &format!("model.layers.{LAYERS}.final_norm_layernorm.weight");
        m.vector(weight, "output_norm.weight", DIM, FLOAT);
        let norm = Node::new(
            "SkipSimplifiedLayerNormalization",
            &["x", "residual", weight],
            &[],
        );
        let x = m.push(norm.named(&format!(
            "/model/layers.{LAYERS}/final_norm_layernorm/SkipLayerNorm"
        )));
        let head_ints = [
            ("K", DIM as i64),
            ("N", VOCAB as i64),
            ("bits", 8),
            ("block_size", 32),
        ];
        if qwen3 {
            // The head reads the embedding codes through a Reshape.
            let names = ["model.embed_tokens.scales", "model.embed_tokens.qzeros"];
            let head = Node::new(
                "MatMulNBits",
                &[&x, "/lm_head/Reshape_tied_output", names[0], names[1]],
                &head_ints,
            );
            m.nodes.push(head.named("/lm_head/MatMulNBits"));
        } else if moe {
            let head = [("output".to_string(), VOCAB)];
            m.matmul("/lm_head/MatMul_Q8", &head, DIM, shared, &x);
        } else {
            // The embedding reads the head codes through a Reshape; the
            // twin has only the embedding, which the decoder reuses.
            m.matmul("/lm_head/MatMul_Q8", &embedding, DIM, shared, &x);
            let gather = Node::new(
                "GatherBlockQuantized",
                &[
                    "/model/embed_tokens/Reshape/output_0",
                    "input_ids",
                    "lm_head.MatMul_Q8.scales",
                ],
                &[
                    ("bits", 8),
                    ("block_size", 32),
                    ("gather_axis", 0),
                    ("quantize_axis", 1),
                ],
            );
            m.nodes
                .push(gather.named("/model/embed_tokens/GatherBlockQuantized"));
        }
        // A Gather that reads no weights, as in the attention mask.
        m.nodes.push(Node::new("Gather", &["mask", "indices"], &[]));
        let half = WIDTH / 2;
        let angle = |p: usize, i: usize| p as f64 * TABLE_BASE.powf(-2. * i as f64 / WIDTH as f64);
        for (name, f) in [
            ("cos_cache", f64::cos as fn(f64) -> f64),
            ("sin_cache", f64::sin),
        ] {
            let data = (0..128 * half)
                .flat_map(|j| (f(angle(j / half, j % half)) as f32).to_le_bytes())
                .collect();
            m.init(name, FLOAT, &[128, half as u64], data);
        }
        m.init(
            "/lm_head/Reshape_tied_shape",
            INT64,
            &[1],
            3i64.to_le_bytes().to_vec(),
        );
        // Fields Libellula skips: a documentation string and an unknown varint.
        let mut extra = Vec::new();
        bytes(&mut extra, 12, b"doc");
        int(&mut extra, 20, 1);
        m.inits[0].extra = extra;
        m
    }

    fn encode(&self) -> Vec<u8> {
        let mut graph = Vec::new();
        bytes(&mut graph, 2, b"main");
        int(&mut graph, 99, 1);
        for node in &self.nodes {
            bytes(&mut graph, 1, &node.encode());
        }
        for init in &self.inits {
            bytes(&mut graph, 5, &init.encode());
        }
        let mut model = Vec::new();
        int(&mut model, 1, 8);
        let mut opset = Vec::new();
        int(&mut opset, 2, 21);
        bytes(&mut model, 8, &opset);
        // An unknown fixed64 field.
        varint(&mut model, 30 << 3 | 1);
        model.extend([0; 8]);
        bytes(&mut model, 7, &graph);
        model
    }

    /// Move every initializer's data to one of two external files. The
    /// first omits its offset, which defaults to zero.
    fn externalize(&mut self) {
        for (i, init) in self.inits.iter_mut().enumerate() {
            let file = ["model.onnx.data", "weights.bin"][i % 2];
            let data = match self.files.iter_mut().find(|(f, _)| f == file) {
                Some((_, data)) => data,
                None => {
                    self.files.push((file.into(), Vec::new()));
                    &mut self.files.last_mut().unwrap().1
                }
            };
            init.external = vec![("location".into(), file.into())];
            if i > 0 {
                init.external
                    .push(("offset".into(), data.len().to_string()));
            }
            init.external
                .push(("length".into(), init.data.len().to_string()));
            data.extend(&init.data);
        }
    }

    fn save_raw(&self, onnx: &[u8]) -> TempDir {
        let dir = TempDir::new().unwrap();
        for (name, data) in &self.files {
            std::fs::write(dir.path().join(name), data).unwrap();
        }
        std::fs::write(dir.path().join("model.onnx"), onnx).unwrap();
        std::fs::write(dir.path().join("config.json"), self.config.to_string()).unwrap();
        std::fs::write(
            dir.path().join("tokenizer.json"),
            hf::tokenizer().to_string(),
        )
        .unwrap();
        dir
    }

    fn save(&self) -> TempDir {
        self.save_raw(&self.encode())
    }
}

#[test]
fn block_quantized_models_match_their_dequantized_twins_in_every_mode() {
    for arch in ["qwen3", "qwen2"] {
        let model = Model::build(arch);
        let twin = model.twin.gguf(arch, TABLE_BASE as f32, false);
        let dir = model.save();
        matches_twin(dir.path(), twin.path());
        // A model file can be named directly.
        matches_twin(&dir.path().join("model.onnx"), twin.path());
        let mut model = Model::build(arch);
        model.externalize();
        matches_twin(model.save().path(), twin.path());
    }
}

#[test]
fn mixture_of_experts_models_match_their_twins_in_every_mode() {
    for embedding in [FLOAT, FLOAT16, BFLOAT16] {
        let model = Model::build_with("qwen3_moe", embedding);
        let twin = model.twin.gguf("qwen3moe", TABLE_BASE as f32, false);
        matches_twin(model.save().path(), twin.path());
    }
    let mut model = Model::build("qwen3_moe");
    let twin = model.twin.gguf("qwen3moe", TABLE_BASE as f32, false);
    model.externalize();
    let dir = model.save();
    matches_twin(dir.path(), twin.path());
    uses_expert_defaults(dir.path());
}

#[test]
fn rejects_experts_and_embeddings_it_would_compute_differently() {
    const QMOE: &str = "/model/layers.0/moe/QMoE";
    const PREFIX: &str = "model.layers.0.moe.experts.gate_up_proj";
    let unsupported = format!("unsupported QMoE {QMOE}");
    let moe = |change: fn(&mut Model), message: &str| broken_in("qwen3_moe", change, message);
    // Routing, activation and layout attributes.
    moe(|m| m.node_named(QMOE).ints[2].1 = 1, &unsupported);
    moe(|m| m.node_named(QMOE).ints[0].1 = 2, &unsupported);
    moe(|m| m.node_named(QMOE).ints[6].1 = 8, &unsupported);
    moe(|m| m.node_named(QMOE).strings[0].1 = "gelu", &unsupported);
    moe(|m| m.node_named(QMOE).strings[1].1 = "fp4", &unsupported);
    moe(
        |m| m.node_named(QMOE).floats.push(("swiglu_limit", 7.)),
        &unsupported,
    );
    // Zero points.
    moe(
        |m| m.node_named(QMOE).inputs[11] = "zp".into(),
        &unsupported,
    );
    // Weights.
    moe(
        |m| m.node_named(QMOE).inputs[2] = "absent".into(),
        &unsupported,
    );
    moe(
        |m| m.find(&format!("{PREFIX}.scales")).dtype = UINT8,
        &unsupported,
    );
    moe(
        |m| m.find(&format!("{PREFIX}.qweight")).dims[0] = 3,
        &unsupported,
    );
    moe(
        |m| m.find(&format!("{PREFIX}.bias")).data[3] = 0x3f,
        &unsupported,
    );
    moe(
        |m| m.find(&format!("{PREFIX}.bias")).dtype = FLOAT16,
        &unsupported,
    );
    moe(
        |m| m.node_named(QMOE).name = "/model/layers.x/moe/QMoE".into(),
        "unsupported QMoE /model/layers.x/moe/QMoE",
    );
    const GATHER: &str = "/model/embed_tokens/Gather";
    const EMBEDDING: &str = "model.embed_tokens.weight";
    let gather = format!("unsupported Gather {GATHER}");
    moe(
        |m| m.find(EMBEDDING).dims = vec![(VOCAB * DIM) as u64],
        &gather,
    );
    moe(|m| m.find(EMBEDDING).dtype = INT64, &gather);
    moe(|m| m.find(EMBEDDING).data.push(0), &gather);
    moe(|m| m.node_named(GATHER).ints[0].1 = 1, &gather);
    moe(
        |m| m.node_named(GATHER).name = "/model/x/Gather".into(),
        "unsupported Gather /model/x/Gather",
    );
}

/// Apply `change` to a fresh model of `arch` and expect `message`.
fn broken_in(arch: &str, change: impl FnOnce(&mut Model), message: &str) {
    let mut model = Model::build(arch);
    change(&mut model);
    fails(model.save().path(), message);
}

/// Apply `change` to a fresh qwen3 model and expect `message`.
fn broken(change: impl FnOnce(&mut Model), message: &str) {
    broken_in("qwen3", change, message);
}

#[test]
fn rejects_graphs_libellula_would_compute_differently() {
    broken(
        |m| m.nodes.push(Node::new("Softmax", &[], &[])),
        "unsupported ONNX operator Softmax",
    );
    let attention = "unsupported attention in the ONNX graph";
    broken(|m| m.node("GroupQueryAttention").ints[0].1 = 4, attention);
    broken(|m| m.node("GroupQueryAttention").ints[3].1 = 1, attention);
    broken(
        |m| m.node("GroupQueryAttention").floats[0].1 = 0.5,
        attention,
    );
    broken(
        |m| m.nodes.retain(|n| n.op != "GroupQueryAttention"),
        "unexpected attention layer count",
    );
    let tied = "unsupported tied weights";
    broken(|m| m.node_named("/lm_head/MatMulNBits").ints[2].1 = 4, tied);
    // Only the embedding and the head can share codes.
    broken(|m| m.node_named(Q_PROJ).inputs[1] = "absent".into(), tied);
    broken_in(
        "qwen2",
        |m| m.node_named("/lm_head/MatMul_Q8").inputs[1] = "absent".into(),
        tied,
    );
    let split = "unsupported Split";
    broken(|m| m.nodes.push(Node::new("Split", &["x"], &[])), split);
    broken(
        |m| m.node_named("/model/layers.1/mlp/gate_up_proj/Split").ints[0].1 = 1,
        split,
    );
    let rope = "unsupported rotary tables";
    broken(|m| m.inits.retain(|i| i.name != "sin_cache"), rope);
    broken(|m| m.find("cos_cache").dims = vec![64, 32], rope);
    broken(|m| m.find("cos_cache").data[4 * 21 + 3] ^= 0x80, rope);
}

/// The first output of the node `node`.
fn out(node: &str) -> String {
    format!("{node}/output_0")
}

/// The first layer's attention node.
fn gqa(m: &mut Model) -> &mut Node {
    m.node_named("/model/layers.0/attn/GroupQueryAttention")
}

#[test]
fn rejects_graphs_wired_differently() {
    const L0: &str = "/model/layers.0";
    const L1: &str = "/model/layers.1";
    let wired = |arch: &str, change: fn(&mut Model), node: &str| {
        broken_in(
            arch,
            change,
            &format!("unsupported wiring of {node} in the ONNX graph"),
        );
    };
    let attention = |layer: &str| format!("{layer}/attn/GroupQueryAttention");
    let qwen3 = |change: fn(&mut Model), node: &str| wired("qwen3", change, node);
    // The key and value outputs of a fused projection swapped.
    qwen3(
        |m| {
            m.node_named(&format!("{L1}/attn/qkv_proj/Split"))
                .outputs
                .swap(1, 2)
        },
        &attention(L1),
    );
    // Gate and up swapped, so SiLU applies to the up product.
    qwen3(
        |m| {
            m.node_named(&format!("{L1}/mlp/gate_up_proj/Split"))
                .outputs
                .swap(0, 1)
        },
        &format!("{L1}/mlp/down_proj/MatMul_Q8"),
    );
    qwen3(
        |m| {
            m.node_named(&format!("{L0}/mlp/act_fn/Sigmoid")).inputs[0] =
                format!("{L0}/mlp/up_proj/MatMulNBits/output_0")
        },
        &format!("{L0}/mlp/down_proj/MatMul_Q8"),
    );
    // Attention inputs: the query as key, a query without its norm or
    // with the key's, packed with norms, from nowhere, from a cycle.
    qwen3(
        |m| gqa(m).inputs[1] = format!("{L0}/attn/q_norm/Reshape_2/output_0"),
        &attention(L0),
    );
    qwen3(
        |m| gqa(m).inputs[0] = format!("{L0}/attn/q_proj/MatMulNBits/output_0"),
        &attention(L0),
    );
    qwen3(
        |m| {
            m.node_named(&format!("{L0}/attn/q_norm/SimplifiedLayerNormalization"))
                .inputs[1] = "model.layers.0.attn.k_norm.layernorm.weight".into()
        },
        &attention(L0),
    );
    qwen3(
        |m| {
            let node = m.node_named(&format!("{L1}/attn/GroupQueryAttention"));
            node.inputs = vec![
                format!("{L1}/attn/qkv_proj/MatMul_Q8/output_0"),
                String::new(),
                String::new(),
            ];
        },
        &attention(L1),
    );
    qwen3(|m| gqa(m).inputs[0] = "absent".into(), &attention(L0));
    qwen3(
        |m| gqa(m).inputs[2] = format!("{L0}/mlp/act_fn/Mul/output_0"),
        &attention(L0),
    );
    for op in ["Reshape", "SimplifiedLayerNormalization"] {
        broken(
            |m| {
                gqa(m).inputs[2] = "cycle".into();
                let mut node = Node::new(
                    op,
                    &["cycle", "model.layers.0.attn.k_norm.layernorm.weight"],
                    &[],
                );
                node.outputs = vec!["cycle".into()];
                m.nodes.push(node);
            },
            &format!("unsupported wiring of {}", attention(L0)),
        );
    }
    // A split of an unfused product, or past the fused matrices.
    qwen3(
        |m| {
            m.node_named(&format!("{L1}/attn/qkv_proj/Split")).inputs[0] =
                out(&format!("{L1}/attn/o_proj/MatMul_Q8"))
        },
        &attention(L1),
    );
    qwen3(
        |m| {
            m.node_named(&format!("{L1}/attn/qkv_proj/Split"))
                .outputs
                .push("extra".into());
            m.node_named(&format!("{L1}/attn/GroupQueryAttention"))
                .inputs[2] = "extra".into();
        },
        &attention(L1),
    );
    // Blocks reading the wrong norm, a norm's residual output, something
    // other than a norm, or a norm without its weight.
    qwen3(
        |m| {
            m.node_named(Q_PROJ).inputs[0] =
                out(&format!("{L0}/post_attention_layernorm/SkipLayerNorm"))
        },
        Q_PROJ,
    );
    qwen3(
        |m| {
            let node = m.node_named(&format!("{L1}/input_layernorm/LayerNorm"));
            node.outputs.push("residual_out".into());
            m.node_named(&format!("{L1}/attn/qkv_proj/MatMul_Q8"))
                .inputs[0] = "residual_out".into();
        },
        &format!("{L1}/attn/qkv_proj/MatMul_Q8"),
    );
    qwen3(
        |m| {
            m.node_named(&format!("{L0}/mlp/gate_proj/MatMulNBits"))
                .inputs[0] = out(Q_PROJ)
        },
        &format!("{L0}/mlp/gate_proj/MatMulNBits"),
    );
    qwen3(
        |m| {
            m.node_named(&format!("{L0}/input_layernorm/LayerNorm"))
                .inputs
                .truncate(1)
        },
        Q_PROJ,
    );
    qwen3(
        |m| {
            m.node_named("/lm_head/MatMulNBits").inputs[0] =
                out(&format!("{L0}/post_attention_layernorm/SkipLayerNorm"))
        },
        "/lm_head/MatMulNBits",
    );
    // The output projection reading another layer's attention.
    qwen3(
        |m| {
            m.node_named(&format!("{L1}/attn/o_proj/MatMul_Q8")).inputs[0] =
                out("/model/layers.0/attn/GroupQueryAttention")
        },
        &format!("{L1}/attn/o_proj/MatMul_Q8"),
    );
    // Experts following another layer's router.
    wired(
        "qwen3_moe",
        |m| {
            m.node_named(&format!("{L0}/moe/QMoE")).inputs[1] =
                out(&format!("{L1}/moe/router/Reshape"))
        },
        &format!("{L0}/moe/QMoE"),
    );
    broken(
        |m| {
            let mut node = Node::new("Reshape", &["x"], &[]);
            node.outputs = vec![out(Q_PROJ)];
            m.nodes.push(node);
        },
        "invalid ONNX model: duplicate output",
    );
}

#[test]
fn rejects_attention_biases_it_cannot_split() {
    const ADD: &str = "/model/layers.0/attn/qkv_proj/Add";
    const BIAS: &str = "model.layers.0.attn.qkv_proj.Add.bias";
    let unsupported = format!("unsupported Add {ADD}");
    let broken = |change: fn(&mut Model), message: &str| broken_in("qwen2", change, message);
    broken(|m| m.node_named(ADD).inputs.truncate(1), &unsupported);
    broken(|m| m.find(BIAS).dtype = FLOAT16, &unsupported);
    broken(
        |m| m.find(BIAS).dims = vec![2, 2 * WIDTH as u64],
        &unsupported,
    );
    broken(|m| m.find(BIAS).data.push(0), &unsupported);
    broken(
        |m| {
            let init = m.find(BIAS);
            init.dims = vec![3 * WIDTH as u64];
            init.data.truncate(12 * WIDTH);
        },
        &unsupported,
    );
    for name in [
        "/model/layers.0/attn/qkv_proj/Add_1",
        "/model/layers.0/mlp/gate_up_proj/Add",
        "/Add",
    ] {
        broken_in(
            "qwen2",
            |m| m.node_named(ADD).name = name.into(),
            &format!("unsupported Add {name}"),
        );
    }
}

#[test]
fn rejects_unsupported_or_inconsistent_weights() {
    let q = "model.layers.0.attn.q_proj.MatMulNBits";
    let node = "/model/layers.0/attn/q_proj/MatMulNBits";
    let unsupported = format!("unsupported quantization of {node}");
    let unsupported = unsupported.as_str();
    broken(|m| m.node_named(Q_PROJ).inputs.truncate(2), unsupported);
    broken(
        |m| m.node_named(Q_PROJ).inputs[3] = "absent".into(),
        unsupported,
    );
    // A bias or column order input.
    broken(
        |m| m.node_named(Q_PROJ).inputs.push("bias".into()),
        unsupported,
    );
    broken(
        |m| m.find(&format!("{q}.scales")).dtype = UINT8,
        unsupported,
    );
    broken(
        |m| m.find(&format!("{q}.qzeros")).dtype = FLOAT,
        unsupported,
    );
    broken(|m| m.node_named(Q_PROJ).ints[1].1 = 3, unsupported);
    broken(|m| m.node_named(Q_PROJ).ints[2].1 = 3, unsupported);
    broken(
        |m| {
            m.find(&format!("{q}.qweight"))
                .data
                .pop()
                .map(|_| ())
                .unwrap()
        },
        unsupported,
    );
    for axis in [("gather_axis", 1), ("quantize_axis", 0)] {
        broken(
            |m| m.nodes[0].ints.push(axis),
            "unsupported quantization of /model/embed_tokens/GatherBlockQuantized",
        );
    }
    // A fused projection whose rows do not match config.json.
    broken(
        |m| m.config["intermediate_size"] = json!(HIDDEN / 2),
        "unsupported quantization of /model/layers.1/mlp/gate_up_proj/MatMul_Q8",
    );
    for name in [
        "/model/layers.0/attn/x_proj/MatMulNBits",
        "/model/layers.x/attn/q_proj/MatMulNBits",
        "/model/layers.0",
        "/q_proj",
    ] {
        broken(
            |m| m.node_named(Q_PROJ).name = name.into(),
            &format!("unexpected ONNX matrix {name}"),
        );
    }
    broken(
        |m| m.node_named(K_PROJ).name = node.into(),
        "duplicate ONNX weight blk.0.attn_q.weight",
    );
    broken(
        |m| m.init("bias", FLOAT, &[4], vec![0; 16]),
        "unexpected ONNX weight bias",
    );
    broken(
        |m| m.init("model.layers.0.unknown.weight", FLOAT, &[4], vec![0; 16]),
        "unexpected ONNX weight model.layers.0.unknown.weight",
    );
    let norm = "model.layers.0.input_layernorm.weight";
    broken(
        |m| m.find(norm).dims = vec![2, 32],
        &format!("unexpected ONNX weight {norm}"),
    );
    broken(
        |m| m.find(norm).data.push(0),
        &format!("invalid ONNX model: {norm}"),
    );
    let external = |change: fn(&mut Init), message: &str| {
        broken(
            |m| {
                m.externalize();
                change(&mut m.inits[1]);
            },
            message,
        );
    };
    external(
        |i| i.external.truncate(2),
        "invalid ONNX model: external data",
    );
    external(
        |i| i.external[1].1 = "x".into(),
        "invalid ONNX model: external data",
    );
    external(
        |i| i.external[0].1 = "../model.onnx.data".into(),
        "invalid file name",
    );
    external(|i| i.external[0].1 = "absent.data".into(), "absent.data");
    external(
        |i| i.external[2].1 = u64::MAX.to_string(),
        "invalid ONNX model: ",
    );
    external(
        |i| i.external[1].1 = "1000000".into(),
        "invalid ONNX model: ",
    );
    broken(|m| m.inits[0].dims = vec![1; 9], "too many dimensions");
    broken(
        |m| m.nodes[0].op = "\u{80}".into(),
        "unsupported ONNX operator",
    );
}

#[test]
fn rejects_malformed_protobuf() {
    let model = Model::build("qwen3");
    let mut huge = vec![0x12];
    varint(&mut huge, u64::MAX);
    // A graph whose length overflows the reader's position.
    let mut overflow = vec![0x3a];
    varint(&mut overflow, u64::MAX);
    let mut nodes = Vec::new();
    for _ in 0..(1 << 18) + 1 {
        nodes.extend([0x0a, 0x00]);
    }
    let mut many = Vec::new();
    bytes(&mut many, 7, &nodes);
    let mut long_node = Vec::new();
    bytes(&mut long_node, 1, &[0; 8]);
    long_node.truncate(3);
    let mut bad_string = Vec::new();
    bytes(&mut bad_string, 4, &[0xff]);
    let mut graph = Vec::new();
    bytes(&mut graph, 1, &bad_string);
    let mut invalid = Vec::new();
    bytes(&mut invalid, 7, &graph);
    for (bytes, message) in [
        (vec![0xff; 11], "varint"),
        (vec![0x0b], "wire type"),
        (vec![0x3a, 0x01, 0x08, 0x05], "truncated message"),
        (vec![0x3a, 0x10], "truncated message"),
        (overflow, "truncated message"),
        ([&[0x3a, 0x03][..], &long_node].concat(), "field length"),
        (huge, "length"),
        (invalid, "string"),
        (many, "too many nodes or initializers"),
    ] {
        fails(
            model.save_raw(&bytes).path(),
            &format!("invalid ONNX model: {message}"),
        );
    }
    let dir = model.save();
    std::fs::remove_file(dir.path().join("model.onnx")).unwrap();
    fails(&dir.path().join("model.onnx"), "model.onnx");
}

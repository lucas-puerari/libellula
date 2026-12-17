//! ONNX Runtime GenAI decoders: a directory with `model.onnx`,
//! `config.json` and `tokenizer.json`. Only the weights are read: block
//! quantized `MatMulNBits` and `GatherBlockQuantized` initializers become
//! interleaved affine rows, with zero points or symmetric, and the graph is
//! checked against the decoder Libellula implements instead of being
//! interpreted. A node's role comes from its name, which every exporter
//! derives from the module path: `/model/layers.0/attn/qkv_proj/MatMul`,
//! and the graph's edges must connect those roles the way the decoder
//! does.
//! Mixture-of-experts layers are `QMoE` nodes, whose fused gate and up
//! experts interleave their rows.

mod experts;
mod proto;
mod weights;
mod wiring;

use super::{float_dtype, hf};
use crate::Result;
use crate::weights::source::ReadAt;
use crate::weights::source::Source;
use libellula_gguf::{ModelMetadata, Tensor};
use proto::{FLOAT, Initializer, Node, float_type, graph, invalid};
use serde_json::Value;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use weights::{head_width, rename};

/// Operators of the exported Qwen decoders. Anything else is a graph
/// Libellula would not compute the same way.
const OPERATORS: [&str; 17] = [
    "Add",
    "Cast",
    "Constant",
    "Gather",
    "GatherBlockQuantized",
    "GroupQueryAttention",
    "MatMulNBits",
    "Mul",
    "QMoE",
    "ReduceSum",
    "Reshape",
    "Shape",
    "Sigmoid",
    "SimplifiedLayerNormalization",
    "SkipSimplifiedLayerNormalization",
    "Split",
    "Sub",
];

/// Positions of the rotary tables checked against the derived base.
const ROPE_CHECK: u64 = 128;

/// The rotary base the graph's cos and sin tables were computed with. The
/// tables are what ONNX Runtime applies, so they win over `config.json`.
/// They must hold standard rotary angles over whole heads.
fn rope_base(source: &Source, inits: &HashMap<String, Initializer>, width: u64) -> Result<f32> {
    let unsupported = || "unsupported rotary tables in the ONNX graph";
    let [Some(cos), Some(sin)] = ["cos_cache", "sin_cache"].map(|n| inits.get(n)) else {
        return Err(unsupported().into());
    };
    let half = width / 2;
    let rows = ROPE_CHECK;
    let read = |t: &Initializer| -> Result<Vec<f32>> {
        if t.dtype != FLOAT
            || t.dims.len() != 2
            || t.dims[1] != half
            || t.dims[0] < rows
            || half < 2
        {
            return Err(unsupported().into());
        }
        let mut bytes = vec![0; (rows * half * 4) as usize];
        source.read_at(&mut bytes, t.offset)?;
        Ok(bytes
            .as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect())
    };
    let (cos, sin) = (read(cos)?, read(sin)?);
    // At position 1 the angle of pair i is base^(-2i / width).
    let first = f64::from(sin[half as usize + 1]).atan2(f64::from(cos[half as usize + 1]));
    let base = (-first.ln() * width as f64 / 2.).exp();
    for (i, (&c, &s)) in cos.iter().zip(&sin).enumerate() {
        let (p, pair) = ((i as u64 / half) as f64, (i as u64 % half) as f64);
        let angle = p * base.powf(-2. * pair / width as f64);
        if (f64::from(c) - angle.cos()).abs() > 1e-4 || (f64::from(s) - angle.sin()).abs() > 1e-4 {
            return Err(unsupported().into());
        }
    }
    Ok(base as f32)
}

/// Check the attention nodes against `config.json`.
fn attention(nodes: &[&Node], config: &Value) -> Result<()> {
    let int = |key: &str| config[key].as_i64().unwrap_or(0);
    let width = head_width(config) as i64;
    for node in nodes {
        let scale = node.floats.get("scale").copied().unwrap_or(0.);
        let expected = 1. / (width as f32).sqrt();
        if node.ints.get("num_heads") != Some(&int("num_attention_heads"))
            || node.ints.get("kv_num_heads") != Some(&int("num_key_value_heads"))
            || node.ints.get("do_rotary") != Some(&1)
            || node.ints.get("rotary_interleaved").copied().unwrap_or(0) != 0
            || node.floats.get("softcap").copied().unwrap_or(0.) != 0.
            || (scale != 0. && (scale - expected).abs() > 1e-6)
        {
            return Err("unsupported attention in the ONNX graph".into());
        }
    }
    if nodes.len() as i64 != int("num_hidden_layers") {
        return Err("unexpected attention layer count in the ONNX graph".into());
    }
    Ok(())
}

/// Resolve external data to source offsets, adding each data file once.
fn external(
    dir: &Path,
    mut inits: HashMap<String, Initializer>,
    source: &mut Source,
) -> Result<HashMap<String, Initializer>> {
    let locations: BTreeSet<String> = inits.values().filter_map(|i| i.location.clone()).collect();
    for location in locations {
        let path = hf::file(dir, &location)?;
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let length = file.metadata()?.len();
        let base = source.add(file)?;
        for (name, init) in &mut inits {
            if init.location.as_ref() != Some(&location) {
                continue;
            }
            if init
                .offset
                .checked_add(init.bytes)
                .is_none_or(|end| end > length)
            {
                return Err(invalid(name));
            }
            init.offset += base;
        }
    }
    Ok(inits)
}

/// Open an ONNX Runtime GenAI model directory, or a `.onnx` file whose
/// directory holds `config.json` and `tokenizer.json`.
pub(crate) fn open(path: &Path) -> Result<(libellula_gguf::Index, ModelMetadata, Source)> {
    let (dir, model) = if path.is_dir() {
        (path, path.join("model.onnx"))
    } else {
        (path.parent().unwrap_or(Path::new(".")), path.to_owned())
    };
    let (config, arch) = hf::config(dir)?;
    let file = File::open(&model).map_err(|e| format!("{}: {e}", model.display()))?;
    let (nodes, inits) = graph(&file)?;
    if let Some(op) = nodes.iter().find(|n| !OPERATORS.contains(&n.op.as_str())) {
        return Err(format!("unsupported ONNX operator {}", op.op).into());
    }
    let attention_nodes: Vec<_> = nodes
        .iter()
        .filter(|n| n.op == "GroupQueryAttention")
        .collect();
    attention(&attention_nodes, &config)?;
    let mut source = Source::new(file)?;
    let inits = external(dir, inits, &mut source)?;
    let mut tensors = Vec::new();
    let mut used = HashSet::new();
    weights::weights(
        &nodes,
        &inits,
        &config,
        &mut source,
        &mut tensors,
        &mut used,
    )?;
    // Every other float initializer must be a norm weight. Integer shape
    // constants and the rotary tables, recomputed from rope_theta, are not
    // weights.
    for (name, init) in &inits {
        let Some(factor) = float_type(init.dtype) else {
            continue;
        };
        let width = factor.bytes() as u64;
        if used.contains(name) || name == "cos_cache" || name == "sin_cache" {
            continue;
        }
        let unexpected = || format!("unexpected ONNX weight {name}");
        let module = name.strip_suffix(".weight").ok_or_else(unexpected)?;
        let gguf = rename(module).ok_or_else(unexpected)?;
        let &[len] = init.dims.as_slice() else {
            return Err(unexpected().into());
        };
        if init.bytes != len * width {
            return Err(invalid(name));
        }
        tensors.push(Tensor {
            name: format!("{gguf}.weight"),
            dimensions: vec![len],
            dtype: float_dtype(factor),
            offset: init.offset,
            bytes: init.bytes,
        });
    }
    let mut names = HashSet::new();
    if let Some(t) = tensors.iter().find(|t| !names.insert(&t.name)) {
        return Err(format!("duplicate ONNX weight {}", t.name).into());
    }
    wiring::wiring(&nodes, &inits, &config)?;
    let base = rope_base(&source, &inits, head_width(&config))?;
    let mut meta = hf::metadata(dir, &config, arch)?;
    meta.floats.insert(format!("{arch}.rope.freq_base"), base);
    Ok((hf::index(arch, tensors), meta, source))
}

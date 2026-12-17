//! The matrices of a graph, found by node name: block-quantized
//! `MatMulNBits` and `GatherBlockQuantized` initializers as interleaved
//! affine rows, fused projections split by rows, tied embeddings and
//! heads, unquantized embeddings and attention biases.

use super::experts::experts;
use super::proto::{FLOAT, Initializer, Node, UINT8, float_type};
use crate::Result;
use crate::format::float_dtype;
use crate::weights::source::Source;
use libellula_core::{Factor, Offsets, WeightFormat};
use libellula_gguf::{Dtype, Tensor};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// GGUF name of an exported norm, without the `.weight` suffix.
pub(super) fn rename(module: &str) -> Option<String> {
    let (layer, part) = module.strip_prefix("model.layers.")?.split_once('.')?;
    let layer: u32 = layer.parse().ok()?;
    let part = match part {
        "input_layernorm" => "attn_norm",
        "post_attention_layernorm" => "ffn_norm",
        "final_norm_layernorm" => return Some("output_norm".into()),
        "attn.q_norm.layernorm" => "attn_q_norm",
        "attn.k_norm.layernorm" => "attn_k_norm",
        _ => return None,
    };
    Some(format!("blk.{layer}.{part}"))
}

/// The width of an attention head: `head_dim`, or the hidden size split
/// across the heads.
pub(super) fn head_width(config: &Value) -> u64 {
    let int = |key: &str| config[key].as_u64().unwrap_or(0);
    config["head_dim"]
        .as_u64()
        .unwrap_or(int("hidden_size") / int("num_attention_heads").max(1))
}

/// The GGUF matrices a projection node computes, with their rows, from
/// the node's name: fused projections hold several matrices one after the
/// other. `None` for a node that is not a projection Libellula knows.
pub(super) fn projection(node: &str, config: &Value) -> Option<Vec<(String, u64)>> {
    let int = |key: &str| config[key].as_u64().unwrap_or(0);
    let width = head_width(config);
    let (q, kv) = (
        int("num_attention_heads") * width,
        int("num_key_value_heads") * width,
    );
    let hidden = int("intermediate_size");
    if node.starts_with("/model/embed_tokens/") {
        return Some(vec![("token_embd".into(), 0)]);
    }
    if node.starts_with("/lm_head/") {
        return Some(vec![("output".into(), 0)]);
    }
    let (layer, rest) = node.strip_prefix("/model/layers.")?.split_once('/')?;
    let layer: u32 = layer.parse().ok()?;
    if rest.starts_with("moe/router/") {
        return Some(vec![(format!("blk.{layer}.ffn_gate_inp"), 0)]);
    }
    let (module, _) = rest.split_once("_proj/")?;
    let parts: &[(&str, u64)] = match module {
        "attn/q" => &[("attn_q", 0)],
        "attn/k" => &[("attn_k", 0)],
        "attn/v" => &[("attn_v", 0)],
        "attn/qkv" => &[("attn_q", q), ("attn_k", kv), ("attn_v", kv)],
        "attn/o" => &[("attn_output", 0)],
        "mlp/gate" => &[("ffn_gate", 0)],
        "mlp/up" => &[("ffn_up", 0)],
        "mlp/gate_up" => &[("ffn_gate", hidden), ("ffn_up", hidden)],
        "mlp/down" => &[("ffn_down", 0)],
        _ => return None,
    };
    Some(
        parts
            .iter()
            .map(|&(part, rows)| (format!("blk.{layer}.{part}"), rows))
            .collect(),
    )
}

/// The layout of a block-quantized matrix from a `MatMulNBits` or
/// `GatherBlockQuantized` node whose codes, scales and zero points are the
/// initializers `names`. Without zero points the codes are symmetric.
pub(super) struct Quantized {
    format: WeightFormat,
    rows: u64,
    cols: u64,
    /// Physical offset and bytes per row of codes, scales and zero points.
    parts: Vec<(u64, u64)>,
}

impl Quantized {
    /// Register rows `first..first + rows` as one matrix named `name`.
    fn register(&self, source: &mut Source, name: String, first: u64, rows: u64) -> Tensor {
        let parts = self
            .parts
            .iter()
            .map(|&(o, w)| (o + first * w, w))
            .collect();
        let (offset, bytes) = source.interleave(self.format, rows, parts);
        Tensor {
            name,
            dimensions: vec![self.cols, rows],
            dtype: Dtype::Affine,
            offset,
            bytes,
        }
    }
}

pub(super) fn quantized(
    node: &Node,
    names: [&str; 3],
    inits: &HashMap<String, Initializer>,
    cols: Option<u64>,
) -> Result<Quantized> {
    let unsupported = || format!("unsupported quantization of {}", node.name);
    let [Some(codes), Some(scales)] = [names[0], names[1]].map(|n| inits.get(n)) else {
        return Err(unsupported().into());
    };
    let zeros = match names[2] {
        "" => None,
        name => Some(inits.get(name).ok_or_else(unsupported)?),
    };
    let int = |key: &str| node.ints.get(key).copied().unwrap_or(0);
    let (bits, group) = (int("bits") as usize, int("block_size") as usize);
    let Some(factors) = float_type(scales.dtype) else {
        return Err(unsupported().into());
    };
    let rows = codes.dims.first().copied().unwrap_or(0);
    let cols = match cols {
        Some(k) => k,
        None => codes.bytes / rows.max(1) * 8 / bits.max(1) as u64,
    };
    let format = WeightFormat::Affine {
        bits,
        group,
        factors,
        offsets: if zeros.is_some() {
            Offsets::ZeroPoints
        } else {
            Offsets::Midpoint
        },
    };
    let Ok(stride) = format.row_bytes(cols as usize) else {
        return Err(unsupported().into());
    };
    let groups = cols / group as u64;
    let mut parts = vec![
        (codes, cols * bits as u64 / 8),
        (scales, groups * factors.bytes() as u64),
    ];
    parts.extend(zeros.map(|z| (z, (groups * bits as u64).div_ceil(8))));
    if parts.iter().any(|&(t, width)| t.bytes != rows * width)
        || codes.dtype != UINT8
        || zeros.is_some_and(|z| z.dtype != UINT8)
        || node.ints.get("N").is_some_and(|&n| n as u64 != rows)
        || parts.iter().map(|&(_, w)| w).sum::<u64>() != stride as u64
    {
        return Err(unsupported().into());
    }
    Ok(Quantized {
        format,
        rows,
        cols,
        parts: parts.iter().map(|&(t, w)| (t.offset, w)).collect(),
    })
}

/// The matrices and attention biases of the graph. A matrix whose codes
/// are not an initializer is tied: it must use the scales and quantization
/// of another matrix, through a Reshape of that matrix's codes.
pub(super) fn weights(
    nodes: &[Node],
    inits: &HashMap<String, Initializer>,
    config: &Value,
    source: &mut Source,
    tensors: &mut Vec<Tensor>,
    used: &mut HashSet<String>,
) -> Result<()> {
    let mut stored = HashMap::new();
    let mut tied = Vec::new();
    for node in nodes {
        let input = |i: usize| node.inputs.get(i).map_or("", String::as_str);
        let (names, cols) = match node.op.as_str() {
            // (A, B, scales, zero points) and (data, indices, scales, zero points).
            "MatMulNBits" => (
                [input(1), input(2), input(3)],
                Some(node.ints.get("K").copied().unwrap_or(0) as u64),
            ),
            "GatherBlockQuantized" => ([input(0), input(2), input(3)], None),
            "Add" => {
                bias(node, inits, config, tensors, used)?;
                continue;
            }
            "Gather" => {
                gather(node, inits, config, tensors, used)?;
                continue;
            }
            "QMoE" => {
                experts(node, inits, config, source, tensors, used)?;
                continue;
            }
            // Fused outputs split along their last axis, in the order of
            // the fused matrix's rows: `wiring` checks where each goes.
            "Split" => {
                let fused = ["/attn/qkv_proj/", "/mlp/gate_up_proj/"];
                if !fused.iter().any(|f| node.name.contains(f))
                    || node.ints.get("axis").copied().unwrap_or(0) != -1
                {
                    return Err(format!("unsupported Split {} in the ONNX graph", node.name).into());
                }
                continue;
            }
            _ => continue,
        };
        let matrices = projection(&node.name, config)
            .ok_or_else(|| format!("unexpected ONNX matrix {}", node.name))?;
        // No bias or column order for MatMulNBits, and the embedding is
        // gathered by rows and quantized along them.
        if node.inputs.iter().skip(4).any(|i| !i.is_empty())
            || !matches!(node.ints.get("gather_axis"), None | Some(0))
            || !matches!(node.ints.get("quantize_axis"), None | Some(1 | -1))
        {
            return Err(format!("unsupported quantization of {}", node.name).into());
        }
        let key = (
            [names[1], names[2]],
            node.ints.get("bits").copied(),
            node.ints.get("block_size").copied(),
        );
        if !inits.contains_key(names[0]) {
            tied.push((key, matrices));
            continue;
        }
        let matrix = quantized(node, names, inits, cols)?;
        let total: u64 = matrices.iter().map(|&(_, rows)| rows).sum();
        if total != 0 && total != matrix.rows {
            return Err(format!("unsupported quantization of {}", node.name).into());
        }
        let mut first = 0;
        for (name, rows) in &matrices {
            let rows = if *rows == 0 { matrix.rows } else { *rows };
            let tensor = matrix.register(source, format!("{name}.weight"), first, rows);
            stored.insert(key, tensors.len());
            tensors.push(tensor);
            first += rows;
        }
        used.extend(
            names
                .into_iter()
                .filter(|n| !n.is_empty())
                .map(String::from),
        );
    }
    // The decoder reuses the embedding as a missing output head, so a tied
    // head disappears and a tied embedding takes over the head's matrix.
    let head = "unsupported tied weights in the ONNX graph";
    for (key, matrices) in tied {
        let (name, partner) = match matrices[0].0.as_str() {
            "token_embd" => ("token_embd", "output"),
            "output" => ("output", "token_embd"),
            _ => return Err(head.into()),
        };
        let index = *stored
            .get(&key)
            .filter(|&&i| tensors[i].name == format!("{partner}.weight"))
            .ok_or(head)?;
        if name == "token_embd" {
            tensors[index].name = "token_embd.weight".into();
        }
    }
    Ok(())
}

/// An unquantized embedding, if the Gather reads an initializer.
pub(super) fn gather(
    node: &Node,
    inits: &HashMap<String, Initializer>,
    config: &Value,
    tensors: &mut Vec<Tensor>,
    used: &mut HashSet<String>,
) -> Result<()> {
    let Some(init) = node.inputs.first().and_then(|name| inits.get(name)) else {
        return Ok(());
    };
    // Width zero rejects data that is not float.
    let (factor, width) = match float_type(init.dtype) {
        Some(factor) => (factor, factor.bytes() as u64),
        None => (Factor::F32, 0),
    };
    let embedding = projection(&node.name, config).is_some_and(|m| m[0].0 == "token_embd");
    let &[rows, cols] = init.dims.as_slice() else {
        return Err(format!("unsupported Gather {} in the ONNX graph", node.name).into());
    };
    if !embedding
        || width == 0
        || init.bytes != rows * cols * width
        || node.ints.get("axis").is_some_and(|&a| a != 0)
    {
        return Err(format!("unsupported Gather {} in the ONNX graph", node.name).into());
    }
    tensors.push(Tensor {
        name: "token_embd.weight".into(),
        dimensions: vec![cols, rows],
        dtype: float_dtype(factor),
        offset: init.offset,
        bytes: init.bytes,
    });
    used.insert(node.inputs[0].clone());
    Ok(())
}

/// The bias of an attention projection, split like its matrix.
pub(super) fn bias(
    node: &Node,
    inits: &HashMap<String, Initializer>,
    config: &Value,
    tensors: &mut Vec<Tensor>,
    used: &mut HashSet<String>,
) -> Result<()> {
    let unsupported = || format!("unsupported Add {} in the ONNX graph", node.name);
    let name = node.inputs.get(1).ok_or_else(unsupported)?;
    let init = inits
        .get(name)
        .filter(|i| i.dtype == FLOAT && i.dims.len() == 1);
    let matrices = projection(&node.name, config).filter(|m| m[0].0.contains(".attn_"));
    let (Some(init), Some(matrices), true) = (init, matrices, node.name.ends_with("_proj/Add"))
    else {
        return Err(unsupported().into());
    };
    let total: u64 = matrices.iter().map(|&(_, rows)| rows).sum();
    let len = init.dims[0];
    if (total != 0 && total != len) || init.bytes != 4 * len {
        return Err(unsupported().into());
    }
    let mut first = 0;
    for (matrix, rows) in matrices {
        let rows = if rows == 0 { len } else { rows };
        tensors.push(Tensor {
            name: format!("{matrix}.bias"),
            dimensions: vec![rows],
            dtype: Dtype::F32,
            offset: init.offset + 4 * first,
            bytes: 4 * rows,
        });
        first += rows;
    }
    used.insert(name.clone());
    Ok(())
}

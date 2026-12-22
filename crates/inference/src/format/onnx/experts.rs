//! Mixture-of-experts layers: `QMoE` nodes whose fused gate and up
//! experts interleave their rows.

use super::proto::{FLOAT, Initializer, Node, UINT8, float_type};
use crate::Result;
use crate::weights::source::ReadAt;
use crate::weights::source::Source;
use libellula_core::{Offsets, WeightFormat};
use libellula_gguf::{Dtype, Tensor};
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// The experts of a `QMoE` node: symmetric codes on the `MatMulNBits` grid,
/// fused gate and up rows interleaved, zero biases, and Qwen3 routing
/// (softmax over the router logits, top k, renormalized).
pub(super) fn experts(
    node: &Node,
    inits: &HashMap<String, Initializer>,
    config: &Value,
    source: &mut Source,
    tensors: &mut Vec<Tensor>,
    used: &mut HashSet<String>,
) -> Result<()> {
    let unsupported = || format!("unsupported QMoE {} in the ONNX graph", node.name);
    let int = |key: &str| config[key].as_u64().unwrap_or(0);
    let (experts, hidden, dim) = (
        int("num_experts").max(int("num_local_experts")),
        int("moe_intermediate_size"),
        int("hidden_size"),
    );
    let layer = moe_layer(&node.name);
    let attr = |key: &str| node.ints.get(key).copied();
    let float = |key: &str| node.floats.get(key).copied();
    let (bits, group) = (attr("expert_weight_bits"), attr("block_size"));
    let input = |i: usize| node.inputs.get(i).map_or("", String::as_str);
    let routing = node.strings.get("activation_type").map(String::as_str) == Some("swiglu")
        && float("activation_alpha") == Some(1.)
        && float("activation_beta") == Some(0.)
        && float("swiglu_limit").is_none()
        && attr("swiglu_fusion") == Some(1)
        && attr("normalize_routing_weights") == Some(1)
        && attr("use_sparse_mixer").unwrap_or(0) == 0
        && attr("k") == Some(int("num_experts_per_tok") as i64)
        && node.strings.get("quant_type").is_none_or(|q| q == "int")
        && ["fc1", "fc2", "fc3"]
            .iter()
            .all(|fc| attr(&format!("{fc}_expert_weight_bits")).is_none_or(|b| Some(b) == bits))
        // No third projection or zero points.
        && (8..node.inputs.len()).all(|i| input(i).is_empty());
    let (Some(layer), true, Some(bits @ (4 | 8)), Some(group)) = (layer, routing, bits, group)
    else {
        return Err(unsupported().into());
    };
    let (bits, group) = (bits as u64, group as u64);
    // (codes, scales, bias, rows per expert, columns) of fc1 and fc2.
    let [fc1, fc2] = [(2, 2 * hidden, dim), (5, dim, hidden)].map(|(i, rows, cols)| {
        let tensor = |i: usize| inits.get(input(i));
        (tensor(i), tensor(i + 1), input(i + 2), rows, cols)
    });
    let mut parts = Vec::new();
    for (codes, scales, bias, rows, cols) in [fc1, fc2] {
        let (Some(codes), Some(scales)) = (codes, scales) else {
            return Err(unsupported().into());
        };
        let Some(factors) = float_type(scales.dtype) else {
            return Err(unsupported().into());
        };
        let format = WeightFormat::Affine {
            bits: bits as usize,
            group: group as usize,
            factors,
            offsets: Offsets::Midpoint,
        };
        let groups = cols / group.max(1);
        let widths = (cols * bits / 8, groups * factors.bytes() as u64);
        if codes.dtype != UINT8
            || codes.dims != [experts, rows, widths.0]
            || scales.dims != [experts, rows, groups]
            || format.row_bytes(cols as usize).ok() != Some((widths.0 + widths.1) as usize)
            || !zero(bias, experts * rows, inits, source)?
        {
            return Err(unsupported().into());
        }
        used.extend([input(2), input(3), input(4), input(5), input(6), input(7)].map(String::from));
        parts.push((format, codes.offset, scales.offset, widths, rows, cols));
    }
    let [
        (gate_up, codes, scales, (code_width, scale_width), _, _),
        down,
    ] = [parts[0], parts[1]];
    // Expert e's gate row r is fused row 2r of expert e, which is fused
    // row 2(e * hidden + r): every other row from the first or the second.
    for (name, first) in [("ffn_gate_exps", 0), ("ffn_up_exps", 1)] {
        let parts = vec![
            (codes + first * code_width, code_width),
            (scales + first * scale_width, scale_width),
        ];
        let (offset, bytes) = source.interleave_every(gate_up, experts * hidden, 2, parts);
        tensors.push(Tensor {
            name: format!("blk.{layer}.{name}.weight"),
            dimensions: vec![dim, hidden, experts],
            dtype: Dtype::Affine,
            offset,
            bytes,
        });
    }
    let (format, codes, scales, (code_width, scale_width), _, _) = down;
    let parts = vec![(codes, code_width), (scales, scale_width)];
    let (offset, bytes) = source.interleave(format, experts * dim, parts);
    tensors.push(Tensor {
        name: format!("blk.{layer}.ffn_down_exps.weight"),
        dimensions: vec![hidden, dim, experts],
        dtype: Dtype::Affine,
        offset,
        bytes,
    });
    Ok(())
}

/// The layer of a `QMoE` node, from its name.
pub(super) fn moe_layer(name: &str) -> Option<u32> {
    name.strip_prefix("/model/layers.")?
        .strip_suffix("/moe/QMoE")?
        .parse()
        .ok()
}

/// Whether the optional bias `name` is absent or `len` F32 zeros.
pub(super) fn zero(
    name: &str,
    len: u64,
    inits: &HashMap<String, Initializer>,
    source: &Source,
) -> Result<bool> {
    if name.is_empty() {
        return Ok(true);
    }
    let Some(bias) = inits
        .get(name)
        .filter(|b| b.dtype == FLOAT && b.bytes == 4 * len)
    else {
        return Ok(false);
    };
    let mut bytes = vec![0; bias.bytes as usize];
    source.read_at(&mut bytes, bias.offset)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .all(|b| f32::from_le_bytes(*b) == 0.))
}

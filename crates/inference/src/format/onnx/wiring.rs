//! The graph's edges: the matrices found by name must be connected the
//! way the decoder connects them.

use super::experts::moe_layer;
use super::proto::{Initializer, Node, invalid};
use super::weights::{projection, rename};
use crate::Result;
use serde_json::Value;
use std::collections::{HashMap, HashSet};

/// Hops through the graph before giving up on a value's origin.
pub(super) const HOPS: usize = 16;

/// The GGUF name of a norm weight initializer, empty if it is not one.
pub(super) fn norm(weight: &str) -> String {
    weight
        .strip_suffix(".weight")
        .and_then(rename)
        .unwrap_or_default()
}

/// The two inputs of a binary node, in both orders.
pub(super) fn pairs(node: &Node) -> [(&str, &str); 2] {
    let input = |i: usize| node.inputs.get(i).map_or("", String::as_str);
    [(input(0), input(1)), (input(1), input(0))]
}

/// The node and output index that compute each value of the graph.
pub(super) struct Edges<'a> {
    producers: HashMap<&'a str, (&'a Node, usize)>,
    inits: &'a HashMap<String, Initializer>,
    config: &'a Value,
}

impl<'a> Edges<'a> {
    fn new(
        nodes: &'a [Node],
        inits: &'a HashMap<String, Initializer>,
        config: &'a Value,
    ) -> Result<Self> {
        let mut producers = HashMap::new();
        for node in nodes {
            for (i, output) in node.outputs.iter().enumerate() {
                if !output.is_empty() && producers.insert(output.as_str(), (node, i)).is_some() {
                    return Err(invalid("duplicate output"));
                }
            }
        }
        Ok(Self {
            producers,
            inits,
            config,
        })
    }

    /// The node and output computing `value`, through reshapes and casts.
    fn producer(&self, mut value: &'a str) -> Option<(&'a Node, usize)> {
        for _ in 0..HOPS {
            let &(node, output) = self.producers.get(value)?;
            if !matches!(node.op.as_str(), "Reshape" | "Cast") {
                return Some((node, output));
            }
            value = node.inputs.first()?;
        }
        None
    }

    /// The GGUF matrices whose product `value` is, through a bias, a split
    /// of a fused product and norms, with the GGUF names of those norms.
    fn matrices(&self, mut value: &'a str) -> Option<(Vec<String>, Vec<String>)> {
        let (mut split, mut norms) = (None, Vec::new());
        for _ in 0..HOPS {
            let (node, output) = self.producer(value)?;
            let input = |i: usize| node.inputs.get(i).map_or("", String::as_str);
            match node.op.as_str() {
                "SimplifiedLayerNormalization" => norms.push(norm(input(1))),
                "Add" if self.inits.contains_key(input(1)) => {}
                "Split" if split.is_none() => split = Some(output),
                "MatMulNBits" => {
                    let parts = projection(&node.name, self.config)?;
                    let parts: Vec<_> = parts.into_iter().map(|(name, _)| name).collect();
                    return match split {
                        None => Some((parts, norms)),
                        Some(i) if parts.len() > 1 => Some((vec![parts.get(i)?.clone()], norms)),
                        Some(_) => None,
                    };
                }
                _ => return None,
            }
            value = input(0);
        }
        None
    }

    /// Whether `value` is exactly the product of the matrix `name`.
    fn product(&self, value: &'a str, name: &str) -> bool {
        self.matrices(value) == Some((vec![name.into()], Vec::new()))
    }

    /// The GGUF name of the norm whose output `value` is.
    fn normalized(&self, value: &'a str) -> Option<String> {
        let (node, 0) = self.producer(value)? else {
            return None;
        };
        let weight = match node.op.as_str() {
            "SimplifiedLayerNormalization" => 1,
            "SkipSimplifiedLayerNormalization" => 2,
            _ => return None,
        };
        Some(norm(node.inputs.get(weight)?))
    }

    /// Whether `value` is SiLU of the `gate` product times the `up` product.
    fn swiglu(&self, value: &'a str, gate: &str, up: &str) -> bool {
        let mul = |value: &'a str| self.producer(value).filter(|(n, _)| n.op == "Mul");
        let sigmoid = |value: &'a str| {
            self.producer(value)
                .is_some_and(|(n, _)| n.op == "Sigmoid" && self.product(pairs(n)[0].0, gate))
        };
        let silu = |value: &'a str| {
            mul(value).is_some_and(|(n, _)| {
                pairs(n)
                    .iter()
                    .any(|&(x, s)| self.product(x, gate) && sigmoid(s))
            })
        };
        mul(value).is_some_and(|(n, _)| {
            pairs(n)
                .iter()
                .any(|&(a, u)| silu(a) && self.product(u, up))
        })
    }
}

/// Check that the graph's edges compute what the decoder computes with the
/// matrices `weights` found by name: each block reads its own norm, q, k
/// and v reach attention in that order through their own norms, the
/// output projection reads that attention, SiLU applies to the gate and
/// not the up product, and the experts follow their router.
pub(super) fn wiring(
    nodes: &[Node],
    inits: &HashMap<String, Initializer>,
    config: &Value,
) -> Result<()> {
    let edges = Edges::new(nodes, inits, config)?;
    let norms: HashSet<String> = inits.keys().map(|name| norm(name)).collect();
    let wrong = |node: &Node| format!("unsupported wiring of {} in the ONNX graph", node.name);
    // The layer of each attention node, from its query.
    let mut attention = HashMap::new();
    for node in nodes.iter().filter(|n| n.op == "GroupQueryAttention") {
        let input = |i: usize| node.inputs.get(i).map_or("", String::as_str);
        let query = edges.matrices(input(0)).unwrap_or_default().0;
        let layer = query.first().and_then(|q| q.strip_suffix(".attn_q"));
        let layer = layer.ok_or_else(|| wrong(node))?;
        let name = |part: &str| format!("{layer}.{part}");
        // Without its own norm when the model has none.
        let normed = |part: &str| norms.get(&name(part)).cloned().into_iter().collect();
        let ok = if input(1).is_empty() && input(2).is_empty() {
            // Packed q|k|v, which attention splits itself: no norms.
            let fused = ["attn_q", "attn_k", "attn_v"].map(name).to_vec();
            edges.matrices(input(0)) == Some((fused, Vec::new()))
                && ["attn_q_norm", "attn_k_norm"]
                    .iter()
                    .all(|n| !norms.contains(&name(n)))
        } else {
            [
                ("attn_q", "attn_q_norm"),
                ("attn_k", "attn_k_norm"),
                ("attn_v", ""),
            ]
            .iter()
            .enumerate()
            .all(|(i, &(part, norm))| {
                edges.matrices(input(i)) == Some((vec![name(part)], normed(norm)))
            })
        };
        if !ok {
            return Err(wrong(node).into());
        }
        attention.insert(node.name.as_str(), layer.to_string());
    }
    for node in nodes {
        let input = node.inputs.first().map_or("", String::as_str);
        let reads = |norm: String| edges.normalized(input) == Some(norm);
        let ok = match node.op.as_str() {
            "QMoE" => {
                let layer = format!("blk.{}", moe_layer(&node.name).unwrap_or_default());
                let router = node.inputs.get(1).map_or("", String::as_str);
                edges.product(router, &format!("{layer}.ffn_gate_inp"))
                    && reads(format!("{layer}.ffn_norm"))
            }
            "MatMulNBits" => {
                let parts = projection(&node.name, config).unwrap_or_default();
                let first = parts.first().map_or("", |(name, _)| name.as_str());
                let (layer, part) = first.rsplit_once('.').unwrap_or(("", first));
                let name = |part: &str| format!("{layer}.{part}");
                match part {
                    "attn_q" | "attn_k" | "attn_v" => reads(name("attn_norm")),
                    "ffn_gate" | "ffn_up" | "ffn_gate_inp" => reads(name("ffn_norm")),
                    "attn_output" => edges.producer(input).is_some_and(|(n, _)| {
                        n.op == "GroupQueryAttention"
                            && attention.get(n.name.as_str()) == Some(&layer.to_string())
                    }),
                    "ffn_down" => edges.swiglu(input, &name("ffn_gate"), &name("ffn_up")),
                    _ => reads("output_norm".into()),
                }
            }
            _ => continue,
        };
        if !ok {
            return Err(wrong(node).into());
        }
    }
    Ok(())
}

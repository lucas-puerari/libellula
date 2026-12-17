//! Safetensors models: a directory with `config.json`, `tokenizer.json`
//! and `model.safetensors`, or shards listed by
//! `model.safetensors.index.json`. Shards are laid end to end in one
//! `Source`, and every tensor offset is a source offset.
//!
//! Matrices are F32, F16 or BF16 as published on Hugging Face, or MLX
//! quantized: packed codes, scales and biases as three tensors, read as
//! interleaved affine rows.

use super::{float_dtype, hf};
use crate::Result;
use crate::weights::source::Source;
use libellula_core::{Factor, Offsets, WeightFormat};
use libellula_gguf::{Dtype, Index, ModelMetadata, Tensor};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Real indexes list a few dozen shards.
const MAX_SHARDS: usize = 1024;
const MAX_INDEX: u64 = 16 << 20;

const MAX_HEADER: u64 = 100 << 20;

/// How a safetensors tensor stores its elements.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stored {
    /// Little-endian words of packed quantized codes (MLX).
    U32,
    Float(Factor),
}

/// One safetensors tensor, with its offset in the `Source`.
#[derive(Debug)]
pub(crate) struct Entry {
    pub dtype: Stored,
    pub shape: Vec<u64>,
    pub offset: u64,
}

/// The tensors of one file whose first byte is at `base` in the source.
fn header(file: &mut File, base: u64) -> Result<HashMap<String, Entry>> {
    let invalid = |what: &str| format!("invalid safetensors header: {what}");
    let length = file.metadata()?.len();
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    if size > MAX_HEADER || 8 + size > length {
        return Err(invalid("size").into());
    }
    let mut text = vec![0; size as usize];
    file.read_exact(&mut text)?;
    let Value::Object(map) = serde_json::from_slice(&text)? else {
        return Err(invalid("not an object").into());
    };
    let start_of_data = 8 + size;
    let mut entries = HashMap::new();
    for (name, value) in map {
        if name == "__metadata__" {
            continue;
        }
        let (dtype, width) = match value["dtype"].as_str() {
            Some("U32") => (Stored::U32, 4),
            Some("F32") => (Stored::Float(Factor::F32), 4),
            Some("BF16") => (Stored::Float(Factor::Bf16), 2),
            Some("F16") => (Stored::Float(Factor::F16), 2),
            _ => return Err(format!("unsupported dtype for {name}").into()),
        };
        let numbers = |key: &str| -> Option<Vec<u64>> {
            value[key].as_array()?.iter().map(Value::as_u64).collect()
        };
        let (Some(shape), Some(&[start, end])) =
            (numbers("shape"), numbers("data_offsets").as_deref())
        else {
            return Err(invalid(&name).into());
        };
        let bytes = shape
            .iter()
            .try_fold(width, |n: u64, &d| n.checked_mul(d))
            .ok_or_else(|| invalid(&name))?;
        if end.checked_sub(start) != Some(bytes) || end > length - start_of_data {
            return Err(invalid(&name).into());
        }
        let offset = base + start_of_data + start;
        entries.insert(
            name,
            Entry {
                dtype,
                shape,
                offset,
            },
        );
    }
    Ok(entries)
}

fn open_file(path: &Path) -> Result<File> {
    File::open(path).map_err(|e| format!("{}: {e}", path.display()).into())
}

/// Every tensor of the model in `dir`, and the source holding them.
fn open(dir: &Path) -> Result<(HashMap<String, Entry>, Source)> {
    let single = dir.join("model.safetensors");
    let index = dir.join("model.safetensors.index.json");
    if single.exists() || !index.exists() {
        let mut file = open_file(&single)?;
        let source = Source::new(file.try_clone()?)?;
        return Ok((header(&mut file, 0)?, source));
    }
    let index = hf::json(&index, MAX_INDEX)?;
    let invalid = || "invalid safetensors index";
    let map = index["weight_map"].as_object().ok_or_else(invalid)?;
    let mut shards = BTreeSet::new();
    for shard in map.values() {
        shards.insert(shard.as_str().ok_or_else(invalid)?);
    }
    if shards.is_empty() || shards.len() > MAX_SHARDS {
        return Err(invalid().into());
    }
    let (mut entries, mut source) = (HashMap::new(), None::<Source>);
    for shard in shards {
        let mut file = open_file(&hf::file(dir, shard)?)?;
        let base = match &mut source {
            Some(source) => source.add(file.try_clone()?)?,
            None => {
                source = Some(Source::new(file.try_clone()?)?);
                0
            }
        };
        for (name, entry) in header(&mut file, base)? {
            // Each tensor must be where the index says, and only there.
            if map.get(&name).and_then(Value::as_str) != Some(shard) {
                return Err(format!("{name} is not in the safetensors index as {shard}").into());
            }
            entries.insert(name, entry);
        }
    }
    if entries.len() != map.len() {
        return Err("missing tensors in safetensors shards".into());
    }
    Ok((entries, source.unwrap()))
}

/// GGUF name of an HF module, without the `.weight` or `.bias` suffix.
fn rename(module: &str) -> Option<String> {
    match module {
        "model.embed_tokens" => return Some("token_embd".into()),
        "model.norm" => return Some("output_norm".into()),
        "lm_head" => return Some("output".into()),
        _ => {}
    }
    let (layer, part) = module.strip_prefix("model.layers.")?.split_once('.')?;
    let layer: u32 = layer.parse().ok()?;
    let part = match part {
        "input_layernorm" => "attn_norm",
        "post_attention_layernorm" => "ffn_norm",
        "self_attn.q_proj" => "attn_q",
        "self_attn.k_proj" => "attn_k",
        "self_attn.v_proj" => "attn_v",
        "self_attn.o_proj" => "attn_output",
        "self_attn.q_norm" => "attn_q_norm",
        "self_attn.k_norm" => "attn_k_norm",
        "mlp.gate_proj" => "ffn_gate",
        "mlp.up_proj" => "ffn_up",
        "mlp.down_proj" => "ffn_down",
        // Mixture of experts: the router, and MLX's experts stacked in 3D.
        "mlp.gate" => "ffn_gate_inp",
        "mlp.switch_mlp.gate_proj" => "ffn_gate_exps",
        "mlp.switch_mlp.up_proj" => "ffn_up_exps",
        "mlp.switch_mlp.down_proj" => "ffn_down_exps",
        _ => return None,
    };
    Some(format!("blk.{layer}.{part}"))
}

/// Bits and group size of a module: a per-module entry overrides the default.
fn quantization(config: &Value, module: &str) -> Result<(usize, usize)> {
    let get = |q: &Value| {
        Some((
            q["bits"].as_u64()? as usize,
            q["group_size"].as_u64()? as usize,
        ))
    };
    let q = &config["quantization"];
    match q.get(module) {
        Some(entry) => get(entry),
        None => get(q),
    }
    .ok_or_else(|| format!("missing quantization parameters for {module}").into())
}

fn matrix(
    config: &Value,
    entries: &HashMap<String, Entry>,
    source: &mut Source,
    module: &str,
    name: String,
) -> Result<Tensor> {
    let codes = &entries[&format!("{module}.weight")];
    let (Some(scales), Some(biases)) = (
        entries.get(&format!("{module}.scales")),
        entries.get(&format!("{module}.biases")),
    ) else {
        // An unquantized matrix is read as stored. Callers pass only
        // weights of two or three dimensions.
        let Stored::Float(factor) = codes.dtype else {
            return Err(format!("missing quantization factors for {module}").into());
        };
        return Ok(Tensor {
            name,
            dimensions: codes.shape.iter().rev().copied().collect(),
            dtype: float_dtype(factor),
            offset: codes.offset,
            bytes: codes.shape.iter().product::<u64>() * factor.bytes() as u64,
        });
    };
    let (bits, group) = quantization(config, module)?;
    // Packed scales are refused below, after the format check.
    let factors = match scales.dtype {
        Stored::Float(factor) => factor,
        Stored::U32 => Factor::F32,
    };
    let format = WeightFormat::Affine {
        bits,
        group,
        factors,
        offsets: Offsets::Biases,
    };
    // Stacked experts add a leading dimension to all three tensors.
    let (lead, codes_shape, scales_shape) = match (codes.shape.as_slice(), scales.shape.as_slice())
    {
        ([e, c @ ..], [f, s @ ..]) if codes.shape.len() == 3 && e == f => (*e, c, s),
        (c, s) => (1, c, s),
    };
    let (&[rows, packed], &[_, groups]) = (codes_shape, scales_shape) else {
        return Err(format!("unexpected quantized shapes for {module}").into());
    };
    let cols = packed * 32 / bits.max(1) as u64;
    // The format check comes first: it rejects a zero group size.
    if format.row_bytes(cols as usize).is_err()
        || codes.dtype != Stored::U32
        || scales.dtype == Stored::U32
        || biases.dtype != scales.dtype
        || biases.shape != scales.shape
        || scales_shape != [rows, cols / group as u64]
        || groups * group as u64 != cols
    {
        return Err(format!("unsupported quantization of {module}").into());
    }
    let factor = groups * factors.bytes() as u64;
    // Each expert's rows follow the previous expert's, so an expert is a
    // contiguous slice of the interleaved range.
    let (offset, bytes) = source.interleave(
        format,
        lead * rows,
        vec![
            (codes.offset, packed * 4),
            (scales.offset, factor),
            (biases.offset, factor),
        ],
    );
    let mut dimensions = vec![cols, rows];
    if codes.shape.len() == 3 {
        dimensions.push(lead);
    }
    Ok(Tensor {
        name,
        dimensions,
        dtype: Dtype::Affine,
        offset,
        bytes,
    })
}

/// GGUF name and expert index of one Hugging Face expert matrix,
/// `model.layers.L.mlp.experts.E.{gate,up,down}_proj.weight`.
fn expert(key: &str) -> Option<(String, u64)> {
    let rest = key
        .strip_prefix("model.layers.")?
        .strip_suffix("_proj.weight")?;
    let (layer, rest) = rest.split_once(".mlp.experts.")?;
    let (index, part) = rest.split_once('.')?;
    let layer: u32 = layer.parse().ok()?;
    if !matches!(part, "gate" | "up" | "down") {
        return None;
    }
    Some((
        format!("blk.{layer}.ffn_{part}_exps.weight"),
        index.parse().ok()?,
    ))
}

/// One 3D tensor per layer and projection from separately stored experts,
/// which must be numbered from zero and share their shape and type.
fn stack(name: String, experts: &BTreeMap<u64, &Entry>, source: &mut Source) -> Result<Tensor> {
    let first = experts.values().next().unwrap();
    let consistent = experts.keys().copied().eq(0..experts.len() as u64)
        && experts
            .values()
            .all(|e| e.shape == first.shape && e.dtype == first.dtype && e.shape.len() == 2);
    let (true, Stored::Float(factor)) = (consistent, first.dtype) else {
        return Err(format!("unsupported experts for {name}").into());
    };
    let bytes = first.shape.iter().product::<u64>() * factor.bytes() as u64;
    let (offset, bytes) = source.concat(experts.values().map(|e| (e.offset, bytes)).collect());
    Ok(Tensor {
        name,
        dimensions: vec![first.shape[1], first.shape[0], experts.len() as u64],
        dtype: float_dtype(factor),
        offset,
        bytes,
    })
}

fn tensors(
    config: &Value,
    entries: &HashMap<String, Entry>,
    source: &mut Source,
) -> Result<Vec<Tensor>> {
    let mut tensors = Vec::new();
    let mut experts: BTreeMap<String, BTreeMap<u64, &Entry>> = BTreeMap::new();
    for (key, entry) in entries {
        if let Some((name, index)) = expert(key) {
            experts.entry(name).or_default().insert(index, entry);
            continue;
        }
        let Some((module, suffix)) = key.rsplit_once('.') else {
            return Err(format!("unexpected tensor {key}").into());
        };
        let name = rename(module).ok_or_else(|| format!("unexpected tensor {key}"))?;
        match (suffix, entry.dtype) {
            // Quantization factors belong to their module's weight.
            ("scales" | "biases", _) if entries.contains_key(&format!("{module}.weight")) => {}
            ("weight", _) if matches!(entry.shape.len(), 2 | 3) => {
                tensors.push(matrix(
                    config,
                    entries,
                    source,
                    module,
                    format!("{name}.weight"),
                )?);
            }
            ("weight" | "bias", Stored::Float(factor)) if entry.shape.len() == 1 => {
                tensors.push(Tensor {
                    name: format!("{name}.{suffix}"),
                    dimensions: entry.shape.clone(),
                    dtype: float_dtype(factor),
                    offset: entry.offset,
                    bytes: entry.shape[0] * factor.bytes() as u64,
                });
            }
            _ => return Err(format!("unexpected tensor {key}").into()),
        }
    }
    for (name, experts) in experts {
        tensors.push(stack(name, &experts, source)?);
    }
    Ok(tensors)
}

/// Open a safetensors model directory, MLX-quantized or not.
pub(crate) fn open_model(dir: &Path) -> Result<(Index, ModelMetadata, Source)> {
    let (config, arch) = hf::config(dir)?;
    // Other quantization schemes (GPTQ, AWQ, FP8...) store their matrices
    // in layouts Libellula does not read.
    if !config["quantization_config"].is_null() && config["quantization"].is_null() {
        return Err("unsupported quantization_config in config.json".into());
    }
    let (entries, mut source) = open(dir)?;
    let tensors = tensors(&config, &entries, &mut source)?;
    Ok((
        hf::index(arch, tensors),
        hf::metadata(dir, &config, arch)?,
        source,
    ))
}

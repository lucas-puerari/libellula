use super::{Le, ReadBytesExt, invalid};
use std::collections::HashMap;
use std::io::{self, Read, Seek};

// GGUF metadata value types.
const UINT8: u32 = 0;
const INT8: u32 = 1;
const UINT16: u32 = 2;
const INT16: u32 = 3;
const UINT32: u32 = 4;
const INT32: u32 = 5;
const FLOAT32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const UINT64: u32 = 10;
const INT64: u32 = 11;
const FLOAT64: u32 = 12;

/// Longest array kept as a model setting; longer ones are skipped.
const MAX_ARRAY: u64 = 4096;

pub(super) trait Source: Read + Seek {}
impl<R: Read + Seek> Source for R {}
pub(super) struct Metadata {
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub alignment: u64,
}

pub(super) fn string(input: &mut (impl Read + ?Sized), limit: u64) -> io::Result<String> {
    let len = input.read_u64::<Le>()?;
    if len > limit {
        return Err(invalid("GGUF string exceeds length limit"));
    }
    let mut bytes = vec![0; len as usize];
    input.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|_| invalid("invalid UTF-8 in GGUF string"))
}

pub(super) fn read(
    input: &mut dyn Source,
    count: u64,
    mut model: Option<&mut ModelMetadata>,
) -> io::Result<Metadata> {
    let mut remaining = 64 * 1024 * 1024;
    let mut meta = Metadata {
        name: None,
        architecture: None,
        alignment: 32,
    };
    for _ in 0..count {
        let key = string(input, 65535)?;
        let kind = input.read_u32::<Le>()?;
        match (key.as_str(), kind) {
            ("general.name", STRING) => meta.name = Some(string(input, 65535)?),
            ("general.architecture", STRING) => {
                meta.architecture = Some(string(input, 65535)?);
            }
            ("general.alignment", UINT32) => {
                meta.alignment = input.read_u32::<Le>()?.into();
                if !meta.alignment.is_power_of_two() {
                    return Err(invalid("invalid GGUF alignment"));
                }
            }
            ("general.alignment" | "general.name" | "general.architecture", _) => {
                return Err(invalid("incorrect type for GGUF general metadata"));
            }
            _ => match model.as_deref_mut() {
                Some(model) => model.read_entry(input, key, kind, &mut remaining)?,
                None => skip(input, kind, 1, 0)?,
            },
        }
    }
    Ok(meta)
}

/// Inference metadata indexed by full GGUF keys. Boolean settings use 0/1
/// and negative integers keep their 32-bit pattern.
/// The vocabulary and merge lists preserve the on-disk token and rank order.
#[derive(Debug, Default)]
pub struct ModelMetadata {
    pub integers: HashMap<String, u32>,
    pub floats: HashMap<String, f32>,
    pub strings: HashMap<String, String>,
    /// Boolean (0/1) and integer arrays, such as per-layer settings.
    /// Negative values keep their 32-bit pattern.
    pub arrays: HashMap<String, Vec<u64>>,
    pub tokens: Vec<String>,
    pub merges: Vec<String>,
}

impl ModelMetadata {
    fn read_entry(
        &mut self,
        input: &mut dyn Source,
        key: String,
        kind: u32,
        remaining: &mut u64,
    ) -> io::Result<()> {
        // Keys can precede general.architecture. Keep the original prefixes
        // and let the model loader choose its architecture after parsing.
        if self.integers.contains_key(&key)
            || self.floats.contains_key(&key)
            || self.strings.contains_key(&key)
            || self.arrays.contains_key(&key)
        {
            return Err(invalid("duplicate GGUF model setting"));
        }
        let bytes = key.len() as u64;
        match key.as_str() {
            "tokenizer.ggml.tokens" => return table(input, kind, &mut self.tokens, remaining),
            "tokenizer.ggml.merges" => return table(input, kind, &mut self.merges, remaining),
            "tokenizer.ggml.add_bos_token" if kind != BOOL => {
                return Err(invalid("expected a GGUF boolean"));
            }
            "tokenizer.ggml.bos_token_id" | "tokenizer.ggml.eos_token_id" if kind != UINT32 => {
                return Err(invalid("expected a GGUF token ID"));
            }
            name if name.ends_with(".rope.scaling.type")
                || matches!(name, "tokenizer.ggml.pre" | "tokenizer.ggml.model") =>
            {
                if kind != STRING {
                    return Err(invalid("expected a GGUF string setting"));
                }
                let value = string(input, (*remaining).min(65535))?;
                *remaining -= value.len() as u64;
                self.strings.insert(key, value);
            }
            _ if kind == BOOL => {
                let value = input.read_u8()?;
                if value > 1 {
                    return Err(invalid("invalid GGUF boolean"));
                }
                self.integers.insert(key, u32::from(value));
            }
            _ if matches!(kind, UINT32 | INT32) => {
                self.integers.insert(key, input.read_u32::<Le>()?);
            }
            _ if kind == UINT16 => {
                self.integers.insert(key, input.read_u16::<Le>()?.into());
            }
            _ if kind == FLOAT32 => {
                self.floats.insert(key, input.read_f32::<Le>()?);
            }
            _ if kind == ARRAY => {
                let item = input.read_u32::<Le>()?;
                let count = input.read_u64::<Le>()?;
                if !matches!(item, BOOL | INT32 | UINT32 | UINT64) || count > MAX_ARRAY {
                    return skip(input, item, count, 1);
                }
                charge(remaining, count * size_of::<u64>() as u64)?;
                let values = (0..count).map(|_| match item {
                    BOOL => input.read_u8().map(u64::from),
                    UINT64 => input.read_u64::<Le>(),
                    _ => input.read_u32::<Le>().map(u64::from),
                });
                self.arrays.insert(key, values.collect::<io::Result<_>>()?);
            }
            _ => return skip(input, kind, 1, 0),
        }
        charge(remaining, bytes + size_of::<(String, String)>() as u64)
    }
}

fn charge(remaining: &mut u64, bytes: u64) -> io::Result<()> {
    *remaining = remaining
        .checked_sub(bytes)
        .ok_or(invalid("GGUF model metadata exceeds 64 MiB"))?;
    Ok(())
}

fn table(
    input: &mut dyn Source,
    kind: u32,
    values: &mut Vec<String>,
    remaining: &mut u64,
) -> io::Result<()> {
    if kind != ARRAY || input.read_u32::<Le>()? != STRING || !values.is_empty() {
        return Err(invalid("expected a single GGUF string array"));
    }
    let count = input.read_u64::<Le>()?;
    if count > 1_000_000 {
        return Err(invalid("GGUF tokenizer table exceeds entry limit"));
    }
    charge(remaining, count * size_of::<String>() as u64)?;
    values.reserve_exact(count as usize);
    for _ in 0..count {
        let value = string(input, (*remaining).min(65535))?;
        *remaining -= value.len() as u64;
        values.push(value);
    }
    Ok(())
}

// Skip tokenizer vocabulary, merges and other metadata without retaining them.
fn skip(input: &mut dyn Source, kind: u32, count: u64, depth: u8) -> io::Result<()> {
    let width = match kind {
        UINT8 | INT8 | BOOL => 1,
        UINT16 | INT16 => 2,
        UINT32 | INT32 | FLOAT32 => 4,
        UINT64 | INT64 | FLOAT64 => 8,
        STRING => {
            for _ in 0..count {
                let size = input.read_u64::<Le>()?;
                advance(input, size)?;
            }
            return Ok(());
        }
        ARRAY if depth < 8 => {
            for _ in 0..count {
                let item = input.read_u32::<Le>()?;
                let entries = input.read_u64::<Le>()?;
                skip(input, item, entries, depth + 1)?;
            }
            return Ok(());
        }
        _ => return Err(invalid("unknown or excessively nested GGUF metadata type")),
    };
    advance(
        input,
        count
            .checked_mul(width)
            .ok_or(invalid("GGUF array size overflow"))?,
    )
}

fn advance(input: &mut (impl Seek + ?Sized), size: u64) -> io::Result<()> {
    input.seek_relative(
        size.try_into()
            .map_err(|_| invalid("GGUF metadata too large"))?,
    )
}

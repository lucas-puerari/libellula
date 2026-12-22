//! GGUF models: one file, or the parts llama.cpp's `gguf-split` writes,
//! named `<name>-00001-of-00003.gguf`. Every part is a GGUF file with its
//! own tensors, and the first one also holds the model's metadata. Parts are
//! laid end to end in one `Source`.

use crate::weights::source::Source;
use crate::{Error, Result};
use libellula_gguf::{Index, ModelMetadata};
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

/// A GGUF file the reader refuses is a model error; a failed read stays I/O.
fn read(path: &Path) -> Result<(Index, ModelMetadata, File)> {
    let mut reader = BufReader::new(File::open(path)?);
    let (index, meta) = Index::read_model(&mut reader).map_err(|error| match error.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::Unsupported => Error::Model(error.to_string()),
        _ => Error::Io(error),
    })?;
    Ok((index, meta, reader.into_inner()))
}

pub(crate) fn open(path: &Path) -> Result<(Index, ModelMetadata, Source)> {
    let (mut index, meta, file) = read(path)?;
    let mut source = Source::new(file)?;
    let setting = |meta: &ModelMetadata, key: &str| meta.integers.get(key).copied();
    let count = setting(&meta, "split.count").unwrap_or(1);
    if count < 2 {
        return Ok((index, meta, source));
    }
    let name = path.file_name().and_then(|n| n.to_str());
    let stem = name
        .and_then(|n| n.strip_suffix(&format!("-00001-of-{count:05}.gguf")))
        .filter(|_| setting(&meta, "split.no") == Some(0))
        .ok_or_else(|| {
            format!("open a split GGUF by its first part, named <name>-00001-of-{count:05}.gguf")
        })?;
    for part in 1..count {
        let path = path.with_file_name(format!("{stem}-{:05}-of-{count:05}.gguf", part + 1));
        let invalid = |error: String| format!("{}: {error}", path.display());
        let (piece, settings, file) = read(&path).map_err(|e| invalid(e.to_string()))?;
        if setting(&settings, "split.no") != Some(part)
            || setting(&settings, "split.count") != Some(count)
        {
            return Err(invalid(format!("not part {} of {count}", part + 1)).into());
        }
        let base = source.add(file)?;
        index.tensors.extend(piece.tensors.into_iter().map(|mut t| {
            t.offset += base;
            t
        }));
    }
    let names: HashSet<_> = index.tensors.iter().map(|t| &t.name).collect();
    if names.len() != index.tensors.len() {
        return Err("duplicate tensor name across the parts of a split GGUF".into());
    }
    if setting(&meta, "split.tensors.count").map(|n| n as usize) != Some(names.len()) {
        return Err("a split GGUF does not hold the number of tensors it declares".into());
    }
    Ok((index, meta, source))
}

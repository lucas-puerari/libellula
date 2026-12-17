//! Model files and directories: GGUF, safetensors (Hugging Face or MLX) and
//! ONNX Runtime GenAI. Every format is translated on load into GGUF tensor
//! names and metadata keys over one weight source, so the decoder does not
//! depend on the format.

mod hf;
mod onnx;
mod safetensors;

use crate::weights::source::Source;
use crate::{Error, Result};
use libellula_core::Factor;
use libellula_gguf::{Dtype, Index, ModelMetadata};
use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

/// The tensor type of unquantized weights stored as `factor`.
pub(crate) fn float_dtype(factor: Factor) -> Dtype {
    match factor {
        Factor::F32 => Dtype::F32,
        Factor::F16 => Dtype::F16,
        Factor::Bf16 => Dtype::Bf16,
    }
}

/// A GGUF file the reader refuses is a model error; a failed read stays I/O.
fn gguf_error(error: io::Error) -> Error {
    match error.kind() {
        io::ErrorKind::InvalidData | io::ErrorKind::Unsupported => Error::Model(error.to_string()),
        _ => Error::Io(error),
    }
}

/// A GGUF file, an ONNX model or a safetensors model directory.
pub(crate) fn open(path: &Path) -> Result<(Index, ModelMetadata, Source)> {
    let onnx = path.extension().is_some_and(|e| e == "onnx");
    if onnx || path.join("model.onnx").is_file() {
        return onnx::open(path);
    }
    if path.is_dir() {
        return safetensors::open_model(path);
    }
    let mut reader = BufReader::new(File::open(path)?);
    let (index, meta) = Index::read_model(&mut reader).map_err(gguf_error)?;
    Ok((index, meta, Source::new(reader.into_inner())?))
}

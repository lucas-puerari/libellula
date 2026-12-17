//! Text reports for the Libellula command-line tools.
use libellula_gguf::Index;
use std::io::{self, Write};

/// Emit one tensor at a time, escaping control characters from the input file.
pub fn write_index(index: &Index, out: &mut dyn Write) -> io::Result<()> {
    writeln!(
        out,
        "GGUF v3 | {} tensors | {}-byte alignment",
        index.tensors.len(),
        index.alignment
    )?;
    writeln!(
        out,
        "Name: {:?} | Architecture: {:?}",
        index.name.as_deref().unwrap_or("unknown"),
        index.architecture.as_deref().unwrap_or("unknown")
    )?;
    writeln!(out, "Tensor data starts at byte {}", index.data_start)?;
    writeln!(out, "Offset (bytes)\tSize (bytes)\tType\tDimensions\tName")?;
    for t in &index.tensors {
        writeln!(
            out,
            "{}\t{}\t{}\t{:?}\t{:?}",
            t.offset, t.bytes, t.dtype, t.dimensions, t.name
        )?;
    }
    Ok(())
}

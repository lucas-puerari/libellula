//! GGUF v3 little-endian tensor index. Offsets exposed to callers are absolute.
//! Layout: <https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>

mod metadata;

pub use metadata::ModelMetadata;

use byteorder::{LittleEndian as Le, ReadBytesExt};
use std::collections::HashSet;
use std::io::{self, Read, Seek, SeekFrom, Take};

#[derive(Debug)]
pub struct Index {
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub alignment: u64,
    pub data_start: u64,
    pub tensors: Vec<Tensor>,
}

/// How a tensor stores its elements: a GGML type, or `Affine` for an
/// interleaved matrix of affine codes and factors that a safetensors or
/// ONNX loader builds. Displays as the GGML name (`Q4_K`) or `AFFINE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    F32,
    F16,
    Bf16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Affine,
}

impl Dtype {
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Bf16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2K => "Q2_K",
            Self::Q3K => "Q3_K",
            Self::Q4K => "Q4_K",
            Self::Q5K => "Q5_K",
            Self::Q6K => "Q6_K",
            Self::Q8K => "Q8_K",
            Self::Affine => "AFFINE",
        }
    }
}

impl std::fmt::Display for Dtype {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    /// Innermost dimension first (columns, rows for a matrix).
    pub dimensions: Vec<u64>,
    pub dtype: Dtype,
    pub offset: u64,
    pub bytes: u64,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

impl Tensor {
    /// Restrict the reader to this tensor, excluding all padding and adjacent weights.
    pub fn reader<'a, R: Read + Seek>(&self, file: &'a mut R) -> io::Result<Take<&'a mut R>> {
        file.seek(SeekFrom::Start(self.offset))?;
        Ok(file.take(self.bytes))
    }

    fn parse(source: &mut (impl Read + ?Sized)) -> io::Result<Self> {
        let name = metadata::string(source, 64)?;
        let rank = source.read_u32::<Le>()?;
        if name.is_empty() || !(1..=4).contains(&rank) {
            return Err(invalid("invalid GGUF tensor name or rank"));
        }
        let mut dimensions = Vec::new();
        for _ in 0..rank {
            dimensions.push(source.read_u64::<Le>()?);
        }
        // (ggml type id, type, elements per block, encoded bytes per block).
        // https://github.com/ggml-org/llama.cpp/blob/master/gguf-py/gguf/constants.py
        const LAYOUTS: &[(u32, Dtype, u64, u64)] = &[
            (0, Dtype::F32, 1, 4),
            (1, Dtype::F16, 1, 2),
            (30, Dtype::Bf16, 1, 2),
            (2, Dtype::Q4_0, 32, 18),
            (3, Dtype::Q4_1, 32, 20),
            (6, Dtype::Q5_0, 32, 22),
            (7, Dtype::Q5_1, 32, 24),
            (8, Dtype::Q8_0, 32, 34),
            (9, Dtype::Q8_1, 32, 36),
            (10, Dtype::Q2K, 256, 84),
            (11, Dtype::Q3K, 256, 110),
            (12, Dtype::Q4K, 256, 144),
            (13, Dtype::Q5K, 256, 176),
            (14, Dtype::Q6K, 256, 210),
            (15, Dtype::Q8K, 256, 292),
        ];
        let id = source.read_u32::<Le>()?;
        let &(_, dtype, block, width) =
            LAYOUTS.iter().find(|entry| entry.0 == id).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::Unsupported,
                    format!("unsupported GGML type {id}"),
                )
            })?;
        if dimensions.contains(&0) || !dimensions[0].is_multiple_of(block) {
            return Err(invalid(
                "invalid GGUF tensor shape or incomplete quantization block",
            ));
        }
        let bytes = dimensions[1..]
            .iter()
            .copied()
            .chain([width])
            .try_fold(dimensions[0] / block, u64::checked_mul)
            .ok_or(invalid("GGUF tensor size overflow"))?;
        let offset = source.read_u64::<Le>()?;
        Ok(Self {
            name,
            dimensions,
            dtype,
            offset,
            bytes,
        })
    }
}

impl Index {
    /// Parse descriptors without allocating or decoding the tensor payloads.
    pub fn read(source: &mut (impl Read + Seek)) -> io::Result<Self> {
        Self::parse(source, None)
    }

    /// Retain the numeric hyperparameters, tokenizer settings, vocabulary
    /// and merge rules needed for inference. Tensor data stays on disk.
    pub fn read_model(source: &mut (impl Read + Seek)) -> io::Result<(Self, ModelMetadata)> {
        let mut model = ModelMetadata::default();
        let index = Self::parse(source, Some(&mut model))?;
        Ok((index, model))
    }

    fn parse(
        source: &mut dyn metadata::Source,
        model: Option<&mut ModelMetadata>,
    ) -> io::Result<Self> {
        let len = source.seek(SeekFrom::End(0))?;
        source.rewind()?;
        let mut magic = [0; 4];
        source.read_exact(&mut magic)?;
        if &magic != b"GGUF" || source.read_u32::<Le>()? != 3 {
            return Err(invalid("expected a little-endian GGUF v3 file"));
        }
        let count = source.read_u64::<Le>()?;
        let pairs = source.read_u64::<Le>()?;
        if count > 1_000_000 || pairs > 1_000_000 {
            return Err(invalid("GGUF index exceeds supported entry count"));
        }
        let meta = metadata::read(source, pairs, model)?;
        let mut tensors = Vec::new();
        for _ in 0..count {
            tensors.push(Tensor::parse(source)?);
        }
        let alignment = meta.alignment;
        let position = source.stream_position()?;
        if position > len {
            return Err(invalid("truncated GGUF metadata"));
        }
        let data_start = position
            .checked_next_multiple_of(alignment)
            .ok_or(invalid("GGUF data offset overflow"))?;
        tensors.sort_unstable_by_key(|t| t.offset);
        let mut names = HashSet::new();
        let mut end = data_start;
        for tensor in &mut tensors {
            if !names.insert(&tensor.name) {
                return Err(invalid("duplicate GGUF tensor name"));
            }
            if !tensor.offset.is_multiple_of(alignment) {
                return Err(invalid("unaligned GGUF tensor offset"));
            }
            tensor.offset = data_start
                .checked_add(tensor.offset)
                .ok_or(invalid("GGUF offset overflow"))?;
            if tensor.offset < end {
                return Err(invalid("overlapping GGUF tensors"));
            }
            end = tensor
                .offset
                .checked_add(tensor.bytes)
                .ok_or(invalid("GGUF end offset overflow"))?;
            if end > len {
                return Err(invalid("GGUF tensor extends beyond end of file"));
            }
        }
        Ok(Self {
            name: meta.name,
            architecture: meta.architecture,
            alignment,
            data_start,
            tensors,
        })
    }
}

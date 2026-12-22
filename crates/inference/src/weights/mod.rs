//! Weight access at generation time: each projection reads its matrix
//! from the weight cache or streams it from the source in row blocks.

pub mod cache;
pub(crate) mod source;

use crate::{Result, Stats};
use cache::WeightCache;
use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{CpuPool, IoPolicy, IoScheduler, Kernel, WeightSource, decode_row, f16_to_f32};
use libellula_gguf::{Dtype, Tensor};
use source::{ReadAt, Source};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

/// File offset and size of each expert's matrix in a 3D expert tensor.
pub(crate) fn expert_spans(tensor: &Tensor, count: usize) -> impl Iterator<Item = (u64, usize)> {
    let bytes = tensor.bytes / count as u64;
    let offset = tensor.offset;
    (0..count as u64).map(move |e| (offset + e * bytes, bytes as usize))
}

/// Per-generation state. Offsets are unique within the validated index.
/// The source and its cache never outlive one another.
pub(crate) struct Runtime {
    /// Shared with the threads that read experts during compute.
    pub source: Arc<Source>,
    pub cache: WeightCache,
    pub threads: usize,
    /// Budget for weights that are not cached.
    pub block_bytes: usize,
    pub pool: Option<CpuPool>,
    pub stats: Stats,
}

pub(crate) struct Weights<'a> {
    pub tensors: HashMap<&'a str, &'a Tensor>,
    /// Formats of interleaved matrices (dtype `AFFINE`) by start offset;
    /// an expert slice has the format of the matrix it lies in.
    pub formats: BTreeMap<u64, WeightFormat>,
    pub block_bytes: usize,
    pub policy: IoPolicy,
}

impl<'a> Weights<'a> {
    fn tensor(&self, name: &str, shape: &[u64]) -> Result<&'a Tensor> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor {name}"))?;
        if t.dimensions != shape {
            return Err(format!("unexpected shape for {name}, expected {shape:?}").into());
        }
        Ok(t)
    }

    /// A float vector: normalization weights or attention biases.
    pub fn norm(&self, source: &Source, name: &str, dim: usize) -> Result<Vec<f32>> {
        self.vector(source, name, &[dim as u64])
    }

    /// Rows of a matrix whose count is not a hyperparameter.
    pub fn rows(&self, name: &str) -> Result<u64> {
        let rows = self.tensors.get(name).and_then(|t| t.dimensions.get(1));
        Ok(*rows.ok_or_else(|| format!("missing tensor {name}"))?)
    }

    /// Every value of a small float tensor, in file order.
    pub fn vector(&self, source: &Source, name: &str, shape: &[u64]) -> Result<Vec<f32>> {
        let t = self.tensor(name, shape)?;
        let dim = shape.iter().product::<u64>() as usize;
        let width = match t.dtype {
            Dtype::F32 => 4,
            Dtype::Bf16 | Dtype::F16 => 2,
            _ => return Err(format!("expected float vector weights for {name}").into()),
        };
        let mut bytes = vec![0; dim * width];
        source.read_at(&mut bytes, t.offset)?;
        Ok(match t.dtype {
            Dtype::F32 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            Dtype::Bf16 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|&[lo, hi]| f32::from_le_bytes([0, 0, lo, hi]))
                .collect(),
            _ => bytes.as_chunks().0.iter().map(|&b| f16_to_f32(b)).collect(),
        })
    }

    pub fn projection(&self, name: &str, cols: usize, rows: usize) -> Result<Projection<'a>> {
        let tensor = self.tensor(name, &[cols as u64, rows as u64])?;
        self.project(Cow::Borrowed(tensor), cols, rows)
    }

    /// One projection per expert, each a contiguous slice of a 3D tensor
    /// and cached as a separate matrix.
    pub fn experts(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Vec<Projection<'a>>> {
        self.expert_parts(name, cols, rows, count, 1)
    }

    /// Like `experts`, for a tensor that stacks `parts` matrices of `rows`
    /// rows per expert: all parts of the first expert, then the next.
    pub fn expert_parts(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
        parts: usize,
    ) -> Result<Vec<Projection<'a>>> {
        let tensor = self.tensor(name, &[cols as u64, (rows * parts) as u64, count as u64])?;
        expert_spans(tensor, count * parts)
            .map(|(offset, bytes)| {
                let expert = Tensor {
                    offset,
                    bytes: bytes as u64,
                    dimensions: vec![cols as u64, rows as u64],
                    ..tensor.clone()
                };
                self.project(Cow::Owned(expert), cols, rows)
            })
            .collect()
    }

    fn project(&self, tensor: Cow<'a, Tensor>, cols: usize, rows: usize) -> Result<Projection<'a>> {
        let name = &tensor.name;
        let format = match tensor.dtype {
            Dtype::F32 => WeightFormat::F32,
            Dtype::F16 => WeightFormat::F16,
            Dtype::Bf16 => WeightFormat::Bf16,
            Dtype::Q4_0 => WeightFormat::Q4_0,
            Dtype::Q5_0 => WeightFormat::Q5_0,
            Dtype::Q5_1 => WeightFormat::Q5_1,
            Dtype::Q8_0 => WeightFormat::Q8_0,
            Dtype::Q2K => WeightFormat::Q2K,
            Dtype::Q3K => WeightFormat::Q3K,
            Dtype::Q4K => WeightFormat::Q4K,
            Dtype::Q5K => WeightFormat::Q5K,
            Dtype::Q6K => WeightFormat::Q6K,
            Dtype::Affine => *self.formats.range(..=tensor.offset).next_back().unwrap().1,
            dtype => return Err(format!("unsupported {dtype} weights for {name}").into()),
        };
        let matrix = Matrix::new(rows, cols)?;
        // The global activation reserve already covers both vectors.
        let budget = self.block_bytes.saturating_add(4 * (cols + rows));
        let scheduler = IoScheduler::new(matrix, format, budget, self.policy)?;
        Ok(Projection { tensor, scheduler })
    }
}

/// Apply matrices that share one input. When a pool is active and every
/// matrix is already resident, they run as a single dispatch with one
/// activation encoding. No admission happens while handles are held.
pub(crate) fn apply_shared(
    runtime: &mut Runtime,
    parts: &mut [&mut Projection<'_>],
    x: &[Vec<f32>],
) -> Result<Vec<Vec<Vec<f32>>>> {
    let resident = parts
        .iter()
        .all(|p| runtime.cache.contains(p.tensor.offset));
    let Some(pool) = runtime.pool.as_mut().filter(|_| resident) else {
        return parts.iter_mut().map(|p| p.apply(runtime, x)).collect();
    };
    let start = Instant::now();
    let stats = &mut runtime.stats;
    let mut handles = Vec::with_capacity(parts.len());
    for p in parts.iter() {
        let (bytes, preloaded) = runtime.cache.get_shared(p.tensor.offset).unwrap();
        if !preloaded {
            stats.cache_hits += 1;
            stats.cache_bytes_saved += p.tensor.bytes;
        }
        handles.push(bytes.clone());
    }
    let fused: Vec<_> = parts
        .iter()
        .zip(&handles)
        .map(|(p, h)| (&p.scheduler, h))
        .collect();
    let (y, timing) = pool.execute_fused(&fused, x)?;
    stats.projection += start.elapsed();
    stats.compute += timing.compute;
    Ok(y)
}

/// Load matrices about to be used concurrently, as a cache miss each, while
/// `work` runs. The work may only use resident matrices. Matrices the cache
/// policy rejects are read too if the streaming budget holds all of them, so
/// call `release` on the cache before anything streams. Otherwise they are
/// streamed later as usual.
pub(crate) fn admit_while(
    runtime: &mut Runtime,
    spans: &[(u64, usize)],
    work: impl FnOnce(&mut Runtime) -> Result<()>,
) -> Result<()> {
    let start = Instant::now();
    let mut admission = runtime.cache.plan(spans, runtime.block_bytes);
    let (source, threads) = (runtime.source.clone(), runtime.threads);
    let planned = start.elapsed();
    let (read, worked) = admission.read_while(&*source, threads, || {
        let start = Instant::now();
        work(runtime).map(|()| start.elapsed())
    });
    let (read, worked) = (read?, worked?);
    let (count, bytes) = runtime.cache.publish(admission);
    let overlap = read.min(worked);
    let stats = &mut runtime.stats;
    stats.cache_misses += count;
    stats.bytes_read += bytes;
    stats.read += planned + read;
    stats.overlap += overlap;
    stats.projection += planned + read - overlap;
    Ok(())
}

pub(crate) struct Projection<'a> {
    tensor: Cow<'a, Tensor>,
    scheduler: IoScheduler,
}

impl Projection<'_> {
    /// File offset and size of the encoded matrix.
    pub fn span(&self) -> (u64, usize) {
        (self.tensor.offset, self.tensor.bytes as usize)
    }

    pub fn is_resident(&self, runtime: &Runtime) -> bool {
        runtime.cache.contains(self.tensor.offset)
    }

    pub fn apply(&mut self, runtime: &mut Runtime, x: &[Vec<f32>]) -> Result<Vec<Vec<f32>>> {
        let start = Instant::now();
        let stats = &mut runtime.stats;
        let key = self.tensor.offset;
        let size = self.tensor.bytes;
        let threads = runtime.threads;
        let mut reader;
        let source = if let Some((bytes, preloaded)) = runtime.cache.get_shared(key) {
            if !preloaded {
                stats.cache_hits += 1;
                stats.cache_bytes_saved += size;
            }
            WeightSource::Resident(bytes)
        } else {
            stats.cache_misses += 1;
            stats.bytes_read += size;
            reader = runtime.source.reader(key, size);
            let len = usize::try_from(size)
                .ok()
                .ok_or("matrix exceeds the address space")?;
            let fill = Instant::now();
            if let Some(bytes) = runtime.cache.insert_shared(key, len, &mut reader)? {
                stats.read += fill.elapsed();
                WeightSource::Resident(bytes)
            } else {
                WeightSource::Stream(&mut reader)
            }
        };
        let (y, timing) = if let Some(pool) = &mut runtime.pool {
            pool.execute_batch(&mut self.scheduler, source, x)?
        } else {
            // The scoped decoder only processes one token at a time.
            let input = &x[0];
            let projection = match source {
                WeightSource::Resident(bytes) => {
                    self.scheduler
                        .execute_resident(bytes, input, Kernel::Auto, threads)
                }
                WeightSource::Stream(reader) => {
                    self.scheduler
                        .execute_with_threads(&mut [reader], input, Kernel::Auto, threads)
                }
            };
            let (y, timing) = projection?;
            (vec![y], timing)
        };
        stats.projection += start.elapsed();
        stats.read += timing.read;
        stats.compute += timing.compute;
        stats.overlap += timing.overlap;
        Ok(y)
    }

    pub fn embedding(&self, runtime: &mut Runtime, token: u32) -> Result<Vec<f32>> {
        let plan = self.scheduler.next_plan();
        let stride = plan.row_bytes();
        let offset = self.tensor.offset + u64::from(token) * stride as u64;
        let mut bytes = vec![0; stride];
        runtime.source.read_at(&mut bytes, offset)?;
        runtime.stats.bytes_read += stride as u64;
        let mut x = vec![0.; plan.matrix().cols()];
        decode_row(plan.format(), &bytes, &mut x)?;
        Ok(x)
    }
}

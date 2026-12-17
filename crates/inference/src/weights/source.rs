//! The weight files as the decoder sees them: the files of a model laid end
//! to end in one physical offset space, so a sharded model reads like one
//! file. A matrix stored as several tensors, such as MLX codes, scales and
//! biases, gets a virtual range past the last file whose rows are
//! assembled from one row of each tensor when read. Tensors stored apart
//! that the decoder reads as one, such as the experts of a layer, get a
//! virtual range that concatenates them.

use libellula_core::WeightFormat;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};

/// Positional reads that fill the whole buffer, safe to share across threads.
pub trait ReadAt: Sync {
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()>;
}

impl ReadAt for File {
    #[cfg(unix)]
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::unix::fs::FileExt;
        self.read_exact_at(buffer, offset)
    }

    #[cfg(windows)]
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()> {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buffer.len() {
            match self.seek_read(&mut buffer[done..], offset + done as u64)? {
                0 => return Err(io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
}

/// Rows assembled per read, to bound scratch memory for large blocks.
const CHUNK: u64 = 1 << 20;

#[derive(Debug)]
struct Interleaved {
    format: WeightFormat,
    rows: u64,
    /// Physical offset and bytes per row of each part, in row order.
    parts: Vec<(u64, u64)>,
    /// Physical rows from one row of a part to the next: 2 for every other
    /// row of a part.
    pitch: u64,
}

impl Interleaved {
    fn stride(&self) -> u64 {
        self.parts.iter().map(|&(_, width)| width).sum()
    }
}

#[derive(Debug)]
enum Virtual {
    Rows(Interleaved),
    /// Physical offset and length of each piece, in order.
    Concat(Vec<(u64, u64)>),
}

impl Virtual {
    fn len(&self) -> u64 {
        match self {
            Self::Rows(m) => m.rows * m.stride(),
            Self::Concat(pieces) => pieces.iter().map(|&(_, len)| len).sum(),
        }
    }
}

#[derive(Debug)]
pub(crate) struct Source {
    /// Each file by the physical offset of its first byte.
    files: BTreeMap<u64, File>,
    end: u64,
    /// Virtual start of each interleaved matrix or concatenation.
    matrices: BTreeMap<u64, Virtual>,
}

impl Source {
    pub fn new(file: File) -> io::Result<Self> {
        let mut source = Self {
            files: BTreeMap::new(),
            end: 0,
            matrices: BTreeMap::new(),
        };
        source.add(file)?;
        Ok(source)
    }

    /// Append a file and return the physical offset of its first byte.
    /// Files come before interleaved matrices, whose ranges follow them.
    pub fn add(&mut self, file: File) -> io::Result<u64> {
        debug_assert!(self.matrices.is_empty());
        let base = self.end;
        self.end += file.metadata()?.len();
        self.files.insert(base, file);
        Ok(base)
    }

    /// Register a matrix of `rows` rows in `format`, each the concatenation
    /// of one row of every part, and return its virtual offset and encoded
    /// size. Parts are distinct validated tensors within the file, so the
    /// virtual ranges together are no longer than the file.
    pub fn interleave(
        &mut self,
        format: WeightFormat,
        rows: u64,
        parts: Vec<(u64, u64)>,
    ) -> (u64, u64) {
        self.interleave_every(format, rows, 1, parts)
    }

    /// Like `interleave`, taking one physical row of each part in `pitch`.
    pub fn interleave_every(
        &mut self,
        format: WeightFormat,
        rows: u64,
        pitch: u64,
        parts: Vec<(u64, u64)>,
    ) -> (u64, u64) {
        let matrix = Interleaved {
            format,
            rows,
            parts,
            pitch,
        };
        let span = |w: u64| (rows.saturating_sub(1) * pitch + 1) * w;
        debug_assert!(matrix.parts.iter().all(|&(o, w)| o + span(w) <= self.end));
        self.register(Virtual::Rows(matrix))
    }

    /// Register validated tensors read as one, in order, and return their
    /// virtual offset and total size.
    pub fn concat(&mut self, pieces: Vec<(u64, u64)>) -> (u64, u64) {
        debug_assert!(pieces.iter().all(|&(o, len)| o + len <= self.end));
        self.register(Virtual::Concat(pieces))
    }

    fn register(&mut self, matrix: Virtual) -> (u64, u64) {
        let start = match self.matrices.last_key_value() {
            Some((&start, last)) => start + last.len(),
            None => self.end,
        };
        let bytes = matrix.len();
        if bytes > 0 {
            self.matrices.insert(start, matrix);
        }
        (start, bytes)
    }

    /// The format of each interleaved matrix by virtual offset. A slice of
    /// one, such as an expert of a 3D tensor, has the format of the matrix
    /// that starts at or before it.
    pub fn formats(&self) -> BTreeMap<u64, WeightFormat> {
        self.matrices
            .iter()
            .filter_map(|(&offset, m)| match m {
                Virtual::Rows(m) => Some((offset, m.format)),
                Virtual::Concat(_) => None,
            })
            .collect()
    }

    /// A sequential reader over `bytes` bytes starting at `offset`.
    pub fn reader(&self, offset: u64, bytes: u64) -> Reader<'_> {
        Reader {
            source: self,
            offset,
            end: offset.saturating_add(bytes),
        }
    }

    fn read_rows(&self, m: &Interleaved, buffer: &mut [u8], at: u64) -> io::Result<()> {
        let stride = m.stride();
        let end = at + buffer.len() as u64;
        debug_assert!(end <= m.rows * stride);
        let per_chunk = (CHUNK / stride).max(1);
        let (mut scratch, mut part) = (Vec::new(), Vec::new());
        let mut row = at / stride;
        while row * stride < end {
            let last = (row + per_chunk).min(end.div_ceil(stride));
            scratch.resize(((last - row) * stride) as usize, 0);
            let mut prefix = 0;
            for &(offset, width) in &m.parts {
                // From the first byte of the first row to the last of the last.
                let pitch = m.pitch * width;
                part.resize(((last - row - 1) * pitch + width) as usize, 0);
                self.read_at(&mut part, offset + row * pitch)?;
                for i in 0..(last - row) as usize {
                    let (from, at) = (i * pitch as usize, i * stride as usize + prefix);
                    scratch[at..at + width as usize]
                        .copy_from_slice(&part[from..from + width as usize]);
                }
                prefix += width as usize;
            }
            let (lo, hi) = ((row * stride).max(at), (last * stride).min(end));
            buffer[(lo - at) as usize..(hi - at) as usize].copy_from_slice(
                &scratch[(lo - row * stride) as usize..(hi - row * stride) as usize],
            );
            row = last;
        }
        Ok(())
    }
}

impl ReadAt for Source {
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> io::Result<()> {
        if offset < self.end {
            // Tensors never span files, so a read that leaves its file is
            // cut short there and fails.
            let (&base, file) = self.files.range(..=offset).next_back().unwrap();
            return file.read_at(buffer, offset - base);
        }
        // Callers only read within registered matrices.
        let (&start, matrix) = self.matrices.range(..=offset).next_back().unwrap();
        match matrix {
            Virtual::Rows(m) => self.read_rows(m, buffer, offset - start),
            Virtual::Concat(pieces) => {
                let (mut at, mut done, mut base) = (offset - start, 0, 0);
                for &(physical, len) in pieces {
                    if done < buffer.len() && at < base + len {
                        let n = ((base + len - at) as usize).min(buffer.len() - done);
                        self.read_at(&mut buffer[done..done + n], physical + at - base)?;
                        (done, at) = (done + n, at + n as u64);
                    }
                    base += len;
                }
                Ok(())
            }
        }
    }
}

/// Reads a range of a `Source` front to back.
#[derive(Debug)]
pub(crate) struct Reader<'a> {
    source: &'a Source,
    offset: u64,
    end: u64,
}

impl Read for Reader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let n = buffer.len().min((self.end - self.offset) as usize);
        self.source.read_at(&mut buffer[..n], self.offset)?;
        self.offset += n as u64;
        Ok(n)
    }
}

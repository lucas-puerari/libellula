//! Storage-independent planning for a row-major matrix-vector product.

use std::mem::size_of;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PlanError {
    #[error("matrix dimensions must be positive")]
    Empty,
    #[error("matrix dimensions overflow the addressable size")]
    Overflow,
    #[error("invalid group size or incomplete group for {format:?} with {cols} columns")]
    Layout { format: WeightFormat, cols: usize },
    #[error("memory budget too small: need at least {required} bytes for the vectors and one row")]
    Budget { required: usize },
}

/// Physical row layout. Input and output vectors always use f32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFormat {
    F32,
    /// Unquantized binary16 and bfloat16 weights.
    F16,
    Bf16,
    Q4_0,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    /// Two packed unsigned values per byte plus separate BF16 scales and biases.
    Affine4Bf16 {
        group_size: usize,
    },
    /// One stream of rows, each holding its unsigned codes (4 bits, two per
    /// byte with the first value in the low nibble, or 8 bits), then one
    /// scale per group, then the group offsets that `offsets` describes.
    Affine {
        bits: usize,
        group: usize,
        factors: Factor,
        offsets: Offsets,
    },
}

/// What follows the scales of an affine row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Offsets {
    /// One bias per group, stored like the scales: value = scale * code +
    /// bias (MLX).
    Biases,
    /// One unsigned zero point per group, packed like the codes and padded
    /// to a whole byte: value = scale * (code - zero point) (ONNX).
    ZeroPoints,
    /// Nothing: the zero point is the middle code, 8 or 128, as in
    /// symmetric ONNX weights.
    Midpoint,
}

/// Storage of an affine row's scales and biases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Factor {
    Bf16,
    F16,
    F32,
}

impl Factor {
    pub fn bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

impl WeightFormat {
    /// Encoded length of a complete, nonempty row, including group factors.
    pub fn row_bytes(self, cols: usize) -> Result<usize, PlanError> {
        let invalid = PlanError::Layout { format: self, cols };
        let (group, bytes) = match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q5_0 => (32, 22),
            Self::Q5_1 => (32, 24),
            Self::Q8_0 => (32, 34),
            Self::Q2K => (256, 84),
            Self::Q3K => (256, 110),
            Self::Q4K => (256, 144),
            Self::Q5K => (256, 176),
            Self::Q6K => (256, 210),
            Self::Affine4Bf16 {
                group_size: g @ (32 | 64 | 128),
            } => (g, g / 2 + 4),
            Self::Affine {
                bits: bits @ (4 | 8),
                group: g @ (32 | 64 | 128),
                factors,
                offsets,
            } if cols > 0 && cols.is_multiple_of(g) => {
                let groups = cols / g;
                let offsets = match offsets {
                    Offsets::Biases => groups * factors.bytes(),
                    Offsets::ZeroPoints => (groups * bits).div_ceil(8),
                    Offsets::Midpoint => 0,
                };
                return Ok(cols * bits / 8 + groups * factors.bytes() + offsets);
            }
            Self::Affine4Bf16 { .. } | Self::Affine { .. } => return Err(invalid),
        };
        if cols == 0 || !cols.is_multiple_of(group) {
            return Err(invalid);
        }
        (cols / group).checked_mul(bytes).ok_or(PlanError::Overflow)
    }
}

/// A logical matrix. No weights are allocated by the planner.
#[derive(Debug, Clone, Copy)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    bytes: usize,
}

impl Matrix {
    pub fn new(rows: usize, cols: usize) -> Result<Self, PlanError> {
        if rows == 0 || cols == 0 {
            return Err(PlanError::Empty);
        }
        let bytes = rows
            .checked_mul(cols)
            .and_then(|n| n.checked_mul(size_of::<f32>()))
            .ok_or(PlanError::Overflow)?;
        Ok(Self { rows, cols, bytes })
    }

    pub fn rows(self) -> usize {
        self.rows
    }
    pub fn cols(self) -> usize {
        self.cols
    }
    /// Logical size if expanded to f32.
    pub fn bytes(self) -> usize {
        self.bytes
    }

    /// Keep both vectors resident and reuse the remaining space for complete rows.
    pub fn plan(self, budget_bytes: usize) -> Result<MatVecPlan, PlanError> {
        self.plan_for(WeightFormat::F32, budget_bytes)
    }

    pub fn plan_for(
        self,
        format: WeightFormat,
        budget_bytes: usize,
    ) -> Result<MatVecPlan, PlanError> {
        let row_bytes = format.row_bytes(self.cols)?;
        let vectors = (self.cols * size_of::<f32>())
            .checked_add(self.rows * size_of::<f32>())
            .ok_or(PlanError::Overflow)?;
        let required = vectors.checked_add(row_bytes).ok_or(PlanError::Overflow)?;
        if budget_bytes < required {
            return Err(PlanError::Budget { required });
        }
        let block_rows = ((budget_bytes - vectors) / row_bytes).min(self.rows);
        Ok(MatVecPlan {
            matrix: self,
            format,
            row_bytes,
            block_rows,
            buffers: 1,
            peak_bytes: vectors + block_rows * row_bytes,
        })
    }
}

/// Validated sizes shared by the executor and the reporting layer.
#[derive(Debug, Clone, Copy)]
pub struct MatVecPlan {
    matrix: Matrix,
    format: WeightFormat,
    row_bytes: usize,
    block_rows: usize,
    buffers: usize,
    peak_bytes: usize,
}

impl MatVecPlan {
    /// Reserve two equal blocks for one-block lookahead. Keep a single
    /// buffer when the whole matrix fits or only one row can be held.
    pub fn with_prefetch(mut self) -> Self {
        if self.buffers == 1 && self.blocks() > 1 && self.block_rows >= 2 {
            self.peak_bytes -= (self.block_rows % 2) * self.row_bytes;
            self.block_rows /= 2;
            self.buffers = 2;
        }
        self
    }

    /// Number of simultaneously resident weight buffers.
    pub fn buffers(self) -> usize {
        self.buffers
    }

    pub fn format(self) -> WeightFormat {
        self.format
    }
    pub fn row_bytes(self) -> usize {
        self.row_bytes
    }
    pub fn weight_bytes(self) -> usize {
        self.row_bytes * self.matrix.rows
    }
    pub fn matrix(self) -> Matrix {
        self.matrix
    }
    pub fn block_rows(self) -> usize {
        self.block_rows
    }
    pub fn blocks(self) -> usize {
        self.matrix.rows.div_ceil(self.block_rows)
    }
    pub fn peak_bytes(self) -> usize {
        self.peak_bytes
    }
}

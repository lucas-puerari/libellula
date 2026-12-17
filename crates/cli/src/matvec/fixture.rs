//! Generate the same deterministic, exactly representable weights in every layout.
use libellula_bench::BenchResult;
use libellula_core::{MatVecPlan, WeightFormat};
use std::io::{Cursor, Read, Seek, Write};

trait Stream: Read + Write + Seek {}
impl<T: Read + Write + Seek> Stream for T {}

pub(super) struct Fixture {
    weights: Box<dyn Stream>,
    factors: Option<(Box<dyn Stream>, Box<dyn Stream>)>,
    input: Vec<f32>,
}

fn stream(ram: bool, capacity: usize) -> BenchResult<Box<dyn Stream>> {
    if ram {
        // Avoid counting temporary copies during Vec growth in the RSS peak.
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(capacity)?;
        Ok(Box::new(Cursor::new(bytes)))
    } else {
        Ok(Box::new(tempfile::tempfile()?))
    }
}

// Code q represents q - 8. GGML stores two halves in each byte, whereas
// affine weights store consecutive pairs. Scales are one in every format.
fn encode(codes: &[u8], format: WeightFormat, out: &mut Vec<u8>) {
    out.clear();
    match format {
        WeightFormat::F32 => {
            for &q in codes {
                out.extend((f32::from(q) - 8.0).to_le_bytes());
            }
        }
        WeightFormat::Bf16 => {
            for &q in codes {
                out.extend(((f32::from(q) - 8.0).to_bits() >> 16).to_le_bytes()[..2].iter());
            }
        }
        WeightFormat::F16 => {
            // Small integers: sign, exponent and the top mantissa bits.
            for &q in codes {
                let bits = (f32::from(q) - 8.0).to_bits();
                let half = if q == 8 {
                    0
                } else {
                    (bits >> 16) & 0x8000
                        | (((bits >> 23) & 0xff) - 112) << 10
                        | (bits >> 13) & 0x3ff
                };
                out.extend((half as u16).to_le_bytes());
            }
        }
        WeightFormat::Q4_0 => {
            for block in codes.as_chunks::<32>().0 {
                out.extend(0x3c00_u16.to_le_bytes());
                for i in 0..16 {
                    out.push(block[i] | block[i + 16] << 4);
                }
            }
        }
        WeightFormat::Q5_0 => {
            // Q5_0 subtracts 16, so code q is stored as q + 8 with its fifth
            // bit in the 32-bit high mask.
            for block in codes.as_chunks::<32>().0 {
                let five = block.map(|q| q + 8);
                let high = (0..32).fold(0_u32, |mask, j| mask | u32::from(five[j] >> 4) << j);
                out.extend(0x3c00_u16.to_le_bytes());
                out.extend(high.to_le_bytes());
                for i in 0..16 {
                    out.push((five[i] & 15) | (five[i + 16] & 15) << 4);
                }
            }
        }
        WeightFormat::Q8_0 => {
            for block in codes.as_chunks::<32>().0 {
                out.extend(0x3c00_u16.to_le_bytes());
                out.extend(block.iter().map(|&q| q.wrapping_sub(8)));
            }
        }
        WeightFormat::Q5K => {
            // Like Q4_K below: scale one, minimum eight and no high bits.
            for block in codes.as_chunks::<256>().0 {
                out.extend([0, 60, 0, 60]);
                out.extend([1; 4]);
                out.extend([8; 4]);
                out.extend([0x81; 4]);
                out.extend([0; 32]);
                for pair in block.as_chunks::<64>().0 {
                    for i in 0..32 {
                        out.push(pair[i] | pair[i + 32] << 4);
                    }
                }
            }
        }
        WeightFormat::Q4K => {
            for block in codes.as_chunks::<256>().0 {
                out.extend([0, 60, 0, 60]);
                out.extend([1; 4]);
                out.extend([8; 4]);
                out.extend([0x81; 4]);
                for pair in block.as_chunks::<64>().0 {
                    for i in 0..32 {
                        out.push(pair[i] | pair[i + 32] << 4);
                    }
                }
            }
        }
        WeightFormat::Q6K => {
            for block in codes.as_chunks::<256>().0 {
                let mut packed = [0_u8; 192];
                for (i, &q) in block.iter().enumerate() {
                    let code = q + 24; // Q6_K stores signed values with a +32 offset.
                    let half = i / 128;
                    packed[half * 64 + i % 64] |= (code & 15) << ((i / 64 % 2) * 4);
                    packed[128 + half * 32 + i % 32] |= (code >> 4) << ((i / 32 % 4) * 2);
                }
                out.extend(packed);
                out.extend([1; 16]);
                out.extend(0x3c00_u16.to_le_bytes());
            }
        }
        WeightFormat::Affine4Bf16 { .. } => {
            for &[lo, hi] in codes.as_chunks::<2>().0 {
                out.push(lo | hi << 4);
            }
        }
        // The benchmark parser only offers 4-bit groups of 64 with BF16
        // scales of one and biases of minus eight.
        WeightFormat::Affine { group, .. } => {
            for &[lo, hi] in codes.as_chunks::<2>().0 {
                out.push(lo | hi << 4);
            }
            out.extend([0x80, 0x3f].repeat(codes.len() / group));
            out.extend([0, 0xc1].repeat(codes.len() / group));
        }
    }
}

impl Fixture {
    pub(super) fn generate(plan: MatVecPlan, ram: bool) -> BenchResult<(Self, Vec<f32>)> {
        let matrix = plan.matrix();
        let cols = matrix.cols();
        let mut weight_bytes = plan.weight_bytes();
        let mut factors = None;
        let mut scales = Vec::new();
        let mut biases = Vec::new();
        if let WeightFormat::Affine4Bf16 { group_size } = plan.format() {
            let side_bytes = matrix.rows() * (cols / group_size) * 2;
            weight_bytes -= 2 * side_bytes;
            factors = Some((stream(ram, side_bytes)?, stream(ram, side_bytes)?));
            scales = [0x80, 0x3f].repeat(cols / group_size);
            biases = [0, 0xc1].repeat(cols / group_size);
        }
        let mut weights = stream(ram, weight_bytes)?;
        let input: Vec<_> = (0..cols)
            .map(|i| ((i % 17 * 13 % 17) as f32 - 8.0) / 8.0)
            .collect();
        let mut expected = Vec::with_capacity(matrix.rows());
        let mut codes = vec![0u8; cols];
        let mut encoded = Vec::with_capacity(plan.row_bytes());
        let mut state = 0x9e3779b9_u32;
        for _ in 0..matrix.rows() {
            let mut sum = 0.0;
            for (code, x) in codes.iter_mut().zip(&input) {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                *code = (state >> 28) as u8;
                sum += (f32::from(*code) - 8.0) * x;
            }
            expected.push(sum);
            encode(&codes, plan.format(), &mut encoded);
            weights.write_all(&encoded)?;
            if let Some((s, b)) = &mut factors {
                s.write_all(&scales)?;
                b.write_all(&biases)?;
            }
        }
        Ok((
            Self {
                weights,
                factors,
                input,
            },
            expected,
        ))
    }

    pub(super) fn execute(
        &mut self,
        scheduler: &mut libellula_cpu::IoScheduler,
        kernel: libellula_cpu::Kernel,
    ) -> BenchResult<(Vec<f32>, libellula_cpu::Timings)> {
        self.weights.rewind()?;
        let w = self.weights.as_mut();
        let output = if let Some((scales, biases)) = &mut self.factors {
            scales.rewind()?;
            biases.rewind()?;
            let mut streams: [&mut dyn Read; 3] = [w, scales.as_mut(), biases.as_mut()];
            scheduler.execute(&mut streams, &self.input, kernel)
        } else {
            scheduler.execute(&mut [w], &self.input, kernel)
        };
        Ok(output?)
    }
}

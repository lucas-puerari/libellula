//! Unquantized F32, F16 and BF16 rows, and the binary16 decoder the
//! quantized formats use for their scales.

// Decode the binary16 scale, including signed zeros and subnormals.
pub(crate) fn half(bytes: &[u8]) -> f32 {
    let bits = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    let sign = (bits & 0x8000) << 16;
    let raw = bits & 0x7fff;
    let magnitude = if (0x400..0x7c00).contains(&raw) {
        (raw << 13) + (112 << 23)
    } else if raw < 0x400 {
        (raw as f32 * (1.0 / 16_777_216.0)).to_bits()
    } else {
        0x7f80_0000 | ((raw & 1023) << 13)
    };
    f32::from_bits(sign | magnitude)
}

pub(crate) fn bf16(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([0, 0, bytes[0], bytes[1]])
}

/// Storage of an interleaved affine row's scales and biases.
pub(crate) trait Factors {
    const BYTES: usize;
    fn get(bytes: &[u8], i: usize) -> f32;
}

pub(crate) struct Bf16;

pub(crate) struct F16;

pub(crate) struct F32;

impl Factors for Bf16 {
    const BYTES: usize = 2;
    fn get(bytes: &[u8], i: usize) -> f32 {
        bf16(&bytes[2 * i..])
    }
}

impl Factors for F16 {
    const BYTES: usize = 2;
    fn get(bytes: &[u8], i: usize) -> f32 {
        half(&bytes[2 * i..])
    }
}

impl Factors for F32 {
    const BYTES: usize = 4;
    fn get(bytes: &[u8], i: usize) -> f32 {
        f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
    }
}

/// Dot product of an unquantized BF16 or F16 row with F32 input, in eight
/// independent lanes so the loop vectorizes.
pub(crate) fn float_row<S: Factors>(row: &[u8], input: &[f32]) -> f32 {
    let mut lanes = [0f32; 8];
    let (blocks, rest) = input.as_chunks::<8>();
    for (b, x) in blocks.iter().enumerate() {
        let w = &row[b * 8 * S::BYTES..];
        for (l, lane) in lanes.iter_mut().enumerate() {
            *lane += S::get(w, l) * x[l];
        }
    }
    let start = blocks.len() * 8;
    let tail = rest
        .iter()
        .enumerate()
        .map(|(i, x)| S::get(row, start + i) * x);
    lanes.iter().sum::<f32>() + tail.sum::<f32>()
}

pub(crate) fn decode_float<S: Factors>(row: &[u8], output: &mut [f32]) {
    for (i, value) in output.iter_mut().enumerate() {
        *value = S::get(row, i);
    }
}

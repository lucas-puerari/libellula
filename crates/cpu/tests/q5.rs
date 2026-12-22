//! Q5_0, Q5_1, Q8_0, Q2_K, Q3_K and Q5_K blocks built from known codes following
//! the GGML layouts. Decoding must be exact; dot products must match f64 sums.
use libellula_core::{Matrix, WeightFormat};
use libellula_cpu::{Kernel, decode_row, matvec_with_kernel};

const SCALES: [(u16, f32); 4] = [
    (0x3800, 0.5),
    (0x3400, 0.25),
    (0x4000, 2.0),
    (0xb000, -0.125),
];

fn q5_0_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (bits, d) = SCALES[seed % 4];
    let codes: Vec<u32> = (0..32).map(|j| ((j * 7 + seed * 5) % 32) as u32).collect();
    let high = (0..32).fold(0_u32, |mask, j| mask | (codes[j] >> 4) << j);
    let mut block = bits.to_le_bytes().to_vec();
    block.extend(high.to_le_bytes());
    block.extend((0..16).map(|j| (codes[j] & 15 | (codes[j + 16] & 15) << 4) as u8));
    (
        block,
        codes.iter().map(|&c| (c as f32 - 16.0) * d).collect(),
    )
}

fn q5_1_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (min_bits, min) = SCALES[(seed + 1) % 4];
    let (_, d) = SCALES[seed % 4];
    let (mut block, centered) = q5_0_block(seed);
    block.splice(2..2, min_bits.to_le_bytes());
    // Q5_0 subtracts 16 scales from the same codes.
    (block, centered.iter().map(|v| v + 16.0 * d + min).collect())
}

fn q8_0_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (bits, d) = SCALES[seed % 4];
    let codes: Vec<i8> = (0..32)
        .map(|j| ((j * 37 + seed * 11) % 256) as u8 as i8)
        .collect();
    let mut block = bits.to_le_bytes().to_vec();
    block.extend(codes.iter().map(|&q| q as u8));
    (block, codes.iter().map(|&q| f32::from(q) * d).collect())
}

fn q5_k_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (d_bits, d) = SCALES[seed % 4];
    let (m_bits, dmin) = SCALES[(seed + 1) % 4];
    let scales: Vec<u8> = (0..8).map(|g| ((g * 23 + seed * 3) % 64) as u8).collect();
    let mins: Vec<u8> = (0..8)
        .map(|g| ((g * 41 + seed * 7 + 5) % 64) as u8)
        .collect();
    let mut factors = [0_u8; 12];
    for g in 0..8 {
        let (s, m) = (scales[g], mins[g]);
        if g < 4 {
            factors[g] |= s;
            factors[g + 4] |= m;
        } else {
            factors[g + 4] = (s & 15) | (m & 15) << 4;
            factors[g - 4] |= (s >> 4) << 6;
            factors[g] |= (m >> 4) << 6;
        }
    }
    let codes: Vec<u8> = (0..256)
        .map(|i| ((i * 13 + seed * 17) % 32) as u8)
        .collect();
    let (mut high, mut low) = ([0_u8; 32], [0_u8; 128]);
    let mut values = Vec::new();
    for g in 0..8 {
        let scale = d * f32::from(scales[g]);
        let min = dmin * f32::from(mins[g]);
        for l in 0..32 {
            let code = codes[g * 32 + l];
            low[(g / 2) * 32 + l] |= (code & 15) << ((g % 2) * 4);
            high[l] |= (code >> 4) << g;
            values.push(scale * f32::from(code) - min);
        }
    }
    let mut block = d_bits.to_le_bytes().to_vec();
    block.extend(m_bits.to_le_bytes());
    block.extend(factors);
    block.extend(high);
    block.extend(low);
    (block, values)
}

// Q2_K and Q3_K fill their 2-bit codes in GGML's loop order: two halves
// of 128 values, four bit pairs each covering two groups of 16 values.
fn two_bit_order() -> impl Iterator<Item = (usize, usize, usize)> {
    (0..2).flat_map(|half| {
        (0..4).flat_map(move |pair| {
            (0..2).flat_map(move |k| (0..16).map(move |l| (half, pair, k * 16 + l)))
        })
    })
}

fn q2_k_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (d_bits, d) = SCALES[seed % 4];
    let (m_bits, dmin) = SCALES[(seed + 3) % 4];
    let factors: Vec<u8> = (0..16)
        .map(|g| ((g * 37 + seed * 11) % 256) as u8)
        .collect();
    let mut qs = [0_u8; 64];
    let mut values = Vec::new();
    for (i, (half, pair, byte)) in two_bit_order().enumerate() {
        let code = ((i * 7 + seed * 3) % 4) as u8;
        qs[32 * half + byte] |= code << (2 * pair);
        let f = factors[i / 16];
        values.push(d * f32::from(f & 15) * f32::from(code) - dmin * f32::from(f >> 4));
    }
    let mut block = factors;
    block.extend(qs);
    block.extend(d_bits.to_le_bytes());
    block.extend(m_bits.to_le_bytes());
    (block, values)
}

fn q3_k_block(seed: usize) -> (Vec<u8>, Vec<f32>) {
    let (d_bits, d) = SCALES[seed % 4];
    let scales: Vec<u8> = (0..16).map(|g| ((g * 29 + seed * 5) % 64) as u8).collect();
    let mut packed = [0_u8; 12];
    for (g, &s) in scales.iter().enumerate() {
        packed[g % 8] |= (s & 15) << (4 * (g / 8));
        packed[8 + g % 4] |= (s >> 4) << (2 * (g / 4));
    }
    let (mut high, mut qs) = ([0_u8; 32], [0_u8; 64]);
    let mut values = Vec::new();
    for (i, (half, pair, byte)) in two_bit_order().enumerate() {
        let code = ((i * 5 + seed * 13) % 8) as u8; // value code - 4
        qs[32 * half + byte] |= (code & 3) << (2 * pair);
        high[byte] |= (code >> 2) << (4 * half + pair);
        let scale = d * f32::from(scales[i / 16] as i8 - 32);
        values.push(scale * f32::from(code as i8 - 4));
    }
    let mut block = high.to_vec();
    block.extend(qs);
    block.extend(packed);
    block.extend(d_bits.to_le_bytes());
    (block, values)
}

#[test]
fn new_formats_decode_exactly_and_dot_like_f64_in_both_orders() {
    type Builder = fn(usize) -> (Vec<u8>, Vec<f32>);
    let cases: [(WeightFormat, usize, Builder); 6] = [
        (WeightFormat::Q5_0, 32, q5_0_block),
        (WeightFormat::Q5_1, 32, q5_1_block),
        (WeightFormat::Q8_0, 32, q8_0_block),
        (WeightFormat::Q2K, 256, q2_k_block),
        (WeightFormat::Q3K, 256, q3_k_block),
        (WeightFormat::Q5K, 256, q5_k_block),
    ];
    for (format, block, build) in cases {
        let (rows, cols) = (5, block * 3);
        let input: Vec<f32> = (0..cols)
            .map(|i| ((i * 29) % 31) as f32 / 7.0 - 2.0)
            .collect();
        let mut bytes = Vec::new();
        let mut expected = Vec::new();
        for r in 0..rows {
            let mut row_bytes = Vec::new();
            let mut values = Vec::new();
            for b in 0..3 {
                let (encoded, decoded) = build(r * 3 + b);
                row_bytes.extend(encoded);
                values.extend(decoded);
            }
            let mut decoded = vec![0.0; cols];
            decode_row(format, &row_bytes, &mut decoded).unwrap();
            assert_eq!(decoded, values, "{format:?} row {r}");
            let sum: f64 = values
                .iter()
                .zip(&input)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum();
            expected.push(sum);
            bytes.extend(row_bytes);
        }
        let plan = Matrix::new(rows, cols)
            .unwrap()
            .plan_for(format, 1 << 20)
            .unwrap();
        for kernel in [Kernel::Scalar, Kernel::Auto] {
            let got = matvec_with_kernel(plan, bytes.as_slice(), &input, kernel).unwrap();
            for (g, e) in got.iter().zip(&expected) {
                assert!(
                    (f64::from(*g) - e).abs() <= 1e-4 * (1.0 + e.abs()),
                    "{format:?} {g} {e}"
                );
            }
        }
        assert!(format.row_bytes(cols + 1).is_err());
    }
}

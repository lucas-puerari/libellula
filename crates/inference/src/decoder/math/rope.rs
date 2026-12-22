//! Rotary position embeddings.

/// Rotate adjacent pairs in every head using radians per token. Channels
/// past two per frequency are left as they are.
/// Frequencies and the amplitude multiplier include any model-specific scaling.
pub fn rope(x: &mut [f32], head_dim: usize, pos: usize, frequencies: &[f32], magnitude: f32) {
    rotate(
        x,
        head_dim,
        pos,
        frequencies,
        magnitude,
        RopeLayout::Adjacent,
    );
}

#[derive(Clone, Copy)]
pub(crate) enum RopeLayout {
    Adjacent,
    SplitHalf,
}

pub(crate) fn rotate(
    x: &mut [f32],
    head_dim: usize,
    pos: usize,
    frequencies: &[f32],
    magnitude: f32,
    layout: RopeLayout,
) {
    assert!(head_dim > 0 && head_dim.is_multiple_of(2));
    assert!(x.len().is_multiple_of(head_dim) && frequencies.len() <= head_dim / 2);
    for (i, &freq) in frequencies.iter().enumerate() {
        let (sin, cos) = (pos as f32 * freq).sin_cos();
        let (sin, cos) = (sin * magnitude, cos * magnitude);
        let (j, k) = match layout {
            RopeLayout::Adjacent => (2 * i, 2 * i + 1),
            RopeLayout::SplitHalf => (i, i + frequencies.len()),
        };
        for head in x.chunks_exact_mut(head_dim) {
            let (a, b) = (head[j], head[k]);
            head[j] = a * cos - b * sin;
            head[k] = a * sin + b * cos;
        }
    }
}

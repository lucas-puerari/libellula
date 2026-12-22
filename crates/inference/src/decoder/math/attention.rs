//! Causal attention over the KV cache, split into key chunks whose partial
//! softmax results merge in key order.

use libellula_cpu::CpuPool;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Sixteen independent lanes keep the products vectorized. A fixed
/// pairwise tree then combines the lanes in four vector steps.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; 16];
    let (x, y) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (u, v) in x.0.iter().zip(y.0) {
        for i in 0..16 {
            lanes[i] = u[i].mul_add(v[i], lanes[i]);
        }
    }
    let mut width = 8;
    while width > 0 {
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
        width /= 2;
    }
    let tail: f32 = x.1.iter().zip(y.1).map(|(u, v)| u * v).sum();
    lanes[0] + tail
}

/// Keys per attention partial. Chunking depends only on the sequence
/// length, so results do not depend on the number of threads.
pub(crate) const KEY_CHUNK: usize = 64;

/// Floats per head in a partial: running maximum, exponent sum, then the
/// unnormalized weighted values.
pub(crate) fn partial_len(head_dim: usize) -> usize {
    head_dim + 2
}

/// Attend the consecutive query heads in `queries` that share one KV head
/// to cached positions `from..to` of that head, starting at channel `start`.
/// Each key and value row is read once for the whole group. Writes one
/// partial per head into `out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_partial(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    width: usize,
    start: usize,
    (from, to): (usize, usize),
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
) {
    let count = to - from;
    let group = queries.len() / head_dim;
    let mut scores = vec![0.0; group * count];
    fn rows(
        data: &[f32],
        width: usize,
        (from, to): (usize, usize),
        start: usize,
        head_dim: usize,
    ) -> impl Iterator<Item = (usize, &[f32])> {
        data[from * width..to * width]
            .chunks_exact(width)
            .map(move |row| &row[start..start + head_dim])
            .enumerate()
    }
    for (t, key) in rows(keys, width, (from, to), start, head_dim) {
        for (g, query) in queries.chunks_exact(head_dim).enumerate() {
            scores[g * count + t] = dot(query, key) * scale;
        }
    }
    for (row, partial) in scores
        .chunks_exact_mut(count)
        .zip(out.chunks_exact_mut(partial_len(head_dim)))
    {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut total = 0.0;
        for s in row.iter_mut() {
            *s = (*s - max).exp();
            total += *s;
        }
        partial[0] = max;
        partial[1] = total;
        partial[2..].fill(0.0);
    }
    // Accumulate 32 channels at a time so the running sums stay in registers.
    for (weights, partial) in scores
        .chunks_exact(count)
        .zip(out.chunks_exact_mut(partial_len(head_dim)))
    {
        for (piece, sums) in partial[2..].chunks_mut(32).enumerate() {
            let mut local = [0.0_f32; 32];
            let offset = start + piece * 32;
            for (&weight, (_, value)) in
                weights
                    .iter()
                    .zip(rows(values, width, (from, to), offset, sums.len()))
            {
                for (acc, &x) in local.iter_mut().zip(value) {
                    *acc = weight.mul_add(x, *acc);
                }
            }
            sums.copy_from_slice(&local[..sums.len()]);
        }
    }
}

/// Combine one head's partials, in key order, into normalized output.
pub(crate) fn merge(partials: &[f32], stride: usize, head_dim: usize, out: &mut [f32]) {
    let max = partials
        .chunks_exact(stride)
        .map(|p| p[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    out.fill(0.0);
    for p in partials.chunks_exact(stride) {
        let factor = (p[0] - max).exp();
        total += p[1] * factor;
        for (o, &x) in out.iter_mut().zip(&p[2..2 + head_dim]) {
            *o += factor * x;
        }
    }
    let inverse = total.recip();
    for o in out {
        *o *= inverse;
    }
}

/// All chunks of one KV head for the query heads that share it, over cached
/// positions `first..count`, merged in key order. `source` holds keys, values and the KV width.
fn attend_kv(
    queries: &[f32],
    (keys, values, width): (&[f32], &[f32], usize),
    kv: usize,
    (first, count): (usize, usize),
    head_dim: usize,
    scale: f32,
    out: &mut [f32],
) {
    let stride = partial_len(head_dim);
    let heads = queries.len() / head_dim;
    let per_chunk = heads * stride;
    let mut partials = vec![0.0; (count - first).div_ceil(KEY_CHUNK) * per_chunk];
    // Layout: [chunk][head][partial].
    for (chunk, part) in partials.chunks_exact_mut(per_chunk).enumerate() {
        let from = first + chunk * KEY_CHUNK;
        let range = (from, (from + KEY_CHUNK).min(count));
        attend_partial(
            queries,
            keys,
            values,
            width,
            kv * head_dim,
            range,
            head_dim,
            scale,
            part,
        );
    }
    for (g, result) in out.chunks_exact_mut(head_dim).enumerate() {
        let head: Vec<f32> = partials
            .chunks_exact(per_chunk)
            .flat_map(|c| c[g * stride..(g + 1) * stride].iter().copied())
            .collect();
        merge(&head, stride, head_dim, result);
    }
}

/// A single layer's keys and values in token-major order, with no head duplication.
/// Storage is shared with compute workers during attention and is only
/// extended once every worker has released it.
#[derive(Debug)]
pub struct KvCache {
    keys: Arc<Vec<f32>>,
    values: Arc<Vec<f32>>,
    width: usize,
    capacity: usize,
}

impl KvCache {
    /// Reserve storage for `capacity` tokens across all KV heads.
    pub fn new(kv_width: usize, capacity: usize) -> Self {
        assert!(kv_width > 0 && capacity > 0);
        let elements = kv_width
            .checked_mul(capacity)
            .expect("KV cache size overflow");
        Self {
            keys: Arc::new(Vec::with_capacity(elements)),
            values: Arc::new(Vec::with_capacity(elements)),
            width: kv_width,
            capacity,
        }
    }

    /// Cached positions.
    pub fn len(&self) -> usize {
        self.keys.len() / self.width
    }

    /// True before the first append.
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Append one position's rotated keys and unrotated values.
    pub fn append(&mut self, k: &[f32], v: &[f32]) {
        assert!(k.len() == self.width && v.len() == self.width);
        assert!(self.len() < self.capacity, "KV cache full");
        Arc::make_mut(&mut self.keys).extend_from_slice(k);
        Arc::make_mut(&mut self.values).extend_from_slice(v);
    }

    /// Attend all query heads over the first `count` cached positions, or
    /// the last `window` of them. Consecutive query heads share a KV head.
    pub fn attend_prefix(
        &self,
        q: &[f32],
        count: usize,
        window: Option<usize>,
        head_dim: usize,
        scale: f32,
    ) -> Vec<f32> {
        assert!(head_dim > 0 && self.width.is_multiple_of(head_dim));
        assert!(!q.is_empty() && q.len().is_multiple_of(self.width));
        assert!(count > 0 && count <= self.len());
        let visible = (window_start(count, window), count);
        let mut output = vec![0.0; q.len()];
        let span = q.len() / (self.width / head_dim);
        for (kv, (queries, result)) in q
            .chunks_exact(span)
            .zip(output.chunks_exact_mut(span))
            .enumerate()
        {
            let source = (&self.keys[..], &self.values[..], self.width);
            attend_kv(queries, source, kv, visible, head_dim, scale, result);
        }
        output
    }

    /// Shared handles for parallel attention, with the KV width.
    pub(crate) fn shared(&self) -> (Arc<Vec<f32>>, Arc<Vec<f32>>, usize) {
        (self.keys.clone(), self.values.clone(), self.width)
    }

    /// Append the current rotated keys and unrotated values, then attend
    /// over the resulting causal prefix. Consecutive query heads share a KV
    /// head. The supplied scale multiplies the query/key dot product.
    pub fn attend(
        &mut self,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        head_dim: usize,
        scale: f32,
    ) -> Vec<f32> {
        self.append(k, v);
        self.attend_prefix(q, self.len(), None, head_dim, scale)
    }
}

/// First cached position a query sees when `count` positions precede or
/// equal its own and it attends to at most the last `window`.
fn window_start(count: usize, window: Option<usize>) -> usize {
    window.map_or(0, |w| count.saturating_sub(w))
}

/// Attend each of `queries`, at absolute positions `pos..`, to its causal
/// prefix in `cache`, or to the last `window` positions of that prefix. Uses the pool once the total query-key work reaches
/// `parallel_from` multiply-adds. Both paths split keys into the same
/// chunks, so the result does not depend on the pool or its thread count.
#[allow(clippy::too_many_arguments)]
pub fn attend_batch(
    pool: Option<&mut CpuPool>,
    cache: &KvCache,
    queries: Vec<Vec<f32>>,
    pos: usize,
    window: Option<usize>,
    head_dim: usize,
    scales: Vec<f32>,
    parallel_from: usize,
) -> Vec<Vec<f32>> {
    assert!(!queries.is_empty() && queries.len() == scales.len());
    let q_width = queries[0].len();
    let visible = move |i: usize| (window_start(pos + i + 1, window), pos + i + 1);
    let keys_seen = move |i: usize| visible(i).1 - visible(i).0;
    let work: usize = (0..queries.len()).map(|i| keys_seen(i) * q_width).sum();
    let Some(pool) = pool.filter(|p| p.threads() > 1 && work >= parallel_from) else {
        return queries
            .iter()
            .enumerate()
            .map(|(i, q)| cache.attend_prefix(q, pos + i + 1, window, head_dim, scales[i]))
            .collect();
    };
    let (keys, values, kv_width) = cache.shared();
    let kv_heads = kv_width / head_dim;
    // Consecutive query heads sharing one KV head form a contiguous span.
    let span = q_width / kv_heads;
    let group = span / head_dim;
    let stride = partial_len(head_dim);
    let batch = queries.len();
    let threads = pool.threads();
    if batch * kv_heads >= 2 * threads {
        // Enough positions: each task owns one position and KV head and
        // merges its own chunks, exactly as the sequential path does.
        let output: Arc<Vec<AtomicU32>> =
            Arc::new((0..batch * q_width).map(|_| AtomicU32::new(0)).collect());
        let shared = (output.clone(), Arc::new(queries));
        pool.parallel_for(
            batch * kv_heads,
            threads,
            Arc::new(move |task| {
                let (output, queries) = &shared;
                let (i, kv) = (task / kv_heads, task % kv_heads);
                let mut result = vec![0.0; span];
                let source = (&keys[..], &values[..], kv_width);
                let q = &queries[i][kv * span..(kv + 1) * span];
                attend_kv(q, source, kv, visible(i), head_dim, scales[i], &mut result);
                let base = i * q_width + kv * span;
                for (slot, v) in output[base..base + span].iter().zip(result) {
                    slot.store(v.to_bits(), Ordering::Relaxed);
                }
            }),
        );
        return output
            .chunks_exact(q_width)
            .map(|row| {
                row.iter()
                    .map(|v| f32::from_bits(v.load(Ordering::Relaxed)))
                    .collect()
            })
            .collect();
    }
    // Few positions (decode): one task per position, KV head and key chunk. Positions may have
    // different chunk counts, so index tasks through a prefix table.
    let mut first = Vec::with_capacity(batch + 1);
    first.push(0);
    for i in 0..batch {
        first.push(first[i] + keys_seen(i).div_ceil(KEY_CHUNK) * kv_heads);
    }
    let tasks = first[batch];
    let partials: Arc<Vec<AtomicU32>> = Arc::new(
        (0..tasks * group * stride)
            .map(|_| AtomicU32::new(0))
            .collect(),
    );
    let queries = Arc::new(queries);
    let shared = (partials.clone(), queries.clone(), first.clone());
    pool.parallel_for(
        tasks,
        threads,
        Arc::new(move |task| {
            let (partials, queries, first) = &shared;
            let i = first.partition_point(|&f| f <= task) - 1;
            let local = task - first[i];
            // Chunk-major within a position: [chunk][kv head].
            let (chunk, kv) = (local / kv_heads, local % kv_heads);
            let (start, count) = visible(i);
            let from = start + chunk * KEY_CHUNK;
            let mut result = vec![0.0; group * stride];
            attend_partial(
                &queries[i][kv * span..(kv + 1) * span],
                &keys,
                &values,
                kv_width,
                kv * head_dim,
                (from, (from + KEY_CHUNK).min(count)),
                head_dim,
                scales[i],
                &mut result,
            );
            let base = task * group * stride;
            for (slot, v) in partials[base..base + group * stride].iter().zip(result) {
                slot.store(v.to_bits(), Ordering::Relaxed);
            }
        }),
    );
    // parallel_for returns after every task's stores are published.
    let load = |slot: &AtomicU32| f32::from_bits(slot.load(Ordering::Relaxed));
    let mut output = vec![vec![0.0; q_width]; batch];
    for (i, out) in output.iter_mut().enumerate() {
        let chunks = keys_seen(i).div_ceil(KEY_CHUNK);
        for (h, head) in out.chunks_exact_mut(head_dim).enumerate() {
            let (kv, g) = (h / group, h % group);
            let mut parts = Vec::with_capacity(chunks * stride);
            for chunk in 0..chunks {
                let base = ((first[i] + chunk * kv_heads + kv) * group + g) * stride;
                parts.extend(partials[base..base + stride].iter().map(load));
            }
            merge(&parts, stride, head_dim, head);
        }
    }
    output
}

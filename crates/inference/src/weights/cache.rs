//! Whole encoded matrices keyed by absolute tensor offset in one model.
//! The payload budget excludes metadata. Resident entries and recent access
//! history have independent caps, even for streams of tiny or unique weights.

pub use super::source::ReadAt;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Mixture-of-experts models cache every expert matrix separately.
const MAX_ENTRIES: usize = 1 << 17;
/// Preload reads in pieces so one large matrix still uses every thread.
const PRELOAD_CHUNK: usize = 4 << 20;

const WINDOW: usize = 4_096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CachePolicy {
    /// Keep the first matrices that fit. Useful for repeated dense scans.
    Pinned,
    /// Evict the least recently used matrix first.
    Lru,
    /// Count accesses since admission, breaking ties by recency.
    Lfu,
    /// Protect against scans while allowing repeated misses to displace
    /// less popular residents as the workload changes.
    Adaptive,
}

#[derive(Debug)]
struct Entry {
    data: Arc<Vec<u8>>,
    last: u64,
    accesses: u64,
}

// Exact counts over the last WINDOW eligible accesses, including bypasses.
// A miss is counted by insert, not get, so get followed by insert counts once.
#[derive(Debug, Default)]
struct History {
    recent: VecDeque<u64>,
    counts: HashMap<u64, u64>,
}

impl History {
    fn record(&mut self, key: u64) {
        if self.recent.len() == WINDOW {
            let oldest = self.recent.pop_front().unwrap();
            let count = self.counts.get_mut(&oldest).unwrap();
            *count -= 1;
            if *count == 0 {
                self.counts.remove(&oldest);
            }
        }
        self.recent.push_back(key);
        *self.counts.entry(key).or_default() += 1;
    }

    fn frequency(&self, key: u64) -> u64 {
        self.counts.get(&key).copied().unwrap_or_default()
    }
}

/// Matrices to read and their buffers: those the policy admitted, then guests.
#[derive(Debug)]
pub(crate) struct Admission {
    chosen: Vec<(u64, usize)>,
    admitted: usize,
    buffers: Vec<Vec<u8>>,
}

impl Admission {
    /// Read every matrix concurrently, with positional reads, while `work`
    /// runs on this thread. Returns how long the reads took, and the work's
    /// result. Without matrices to read it starts no threads.
    pub(crate) fn read_while<T>(
        &mut self,
        file: &impl ReadAt,
        threads: usize,
        work: impl FnOnce() -> T,
    ) -> (io::Result<Duration>, T) {
        let mut pieces = Vec::new();
        for (&(offset, _), data) in self.chosen.iter().zip(&mut self.buffers) {
            for (i, piece) in data.chunks_mut(PRELOAD_CHUNK).enumerate() {
                pieces.push((offset + (i * PRELOAD_CHUNK) as u64, piece));
            }
        }
        let readers = threads.max(1).min(pieces.len());
        let queue = Mutex::new(pieces.into_iter());
        let next = || queue.lock().unwrap().next();
        let start = Instant::now();
        std::thread::scope(|scope| {
            let read = || {
                while let Some((offset, piece)) = next() {
                    file.read_at(piece, offset)?;
                }
                Ok::<_, io::Error>(start.elapsed())
            };
            let workers: Vec<_> = (0..readers).map(|_| scope.spawn(read)).collect();
            let result = work();
            let last = workers
                .into_iter()
                .try_fold(Duration::ZERO, |last, worker| {
                    Ok(last.max(worker.join().unwrap()?))
                });
            (last, result)
        })
    }
}

/// A buffer of `size` bytes to overwrite: an evicted matrix of the same size,
/// whose pages are already mapped, or new zeroed memory. The system maps new
/// pages on first write, so the threads that read into them share that cost.
fn buffer(size: usize, spare: &mut Vec<Vec<u8>>) -> Vec<u8> {
    match spare.iter().position(|data| data.len() == size) {
        Some(i) => spare.swap_remove(i),
        None => vec![0; size],
    }
}

/// A cache belongs to one immutable model. Store at most 131,072 matrices.
/// Adaptive policy uses the last 4,096 eligible accesses for admission.
#[derive(Debug)]
pub struct WeightCache {
    budget: usize,
    used: usize,
    policy: CachePolicy,
    entries: HashMap<u64, Entry>,
    clock: u64,
    history: History,
    /// Keys whose current access `admit` already counted and decided. The
    /// next get or insert consumes the mark instead of counting again, and
    /// a rejected matrix streams without a second admission attempt.
    decided: HashSet<u64>,
    /// Rejected matrices read for the work at hand, outside the budget. The
    /// caller pays for them and drops them with `release`.
    guests: HashMap<u64, Arc<Vec<u8>>>,
}

impl WeightCache {
    pub fn new(budget: usize, policy: CachePolicy) -> Self {
        Self {
            budget,
            used: 0,
            policy,
            entries: HashMap::new(),
            clock: 0,
            history: History::default(),
            decided: HashSet::new(),
            guests: HashMap::new(),
        }
    }

    pub fn used_bytes(&self) -> usize {
        self.used
    }

    /// Register a hit and borrow its packed bytes. On a miss, call insert
    /// with the size and a reader positioned at the start of this matrix.
    pub fn get(&mut self, key: u64) -> Option<&[u8]> {
        self.get_shared(key).map(|(data, _)| data.as_slice())
    }

    /// Report whether the matrix is in memory, without counting an access.
    pub fn contains(&self, key: u64) -> bool {
        self.entries.contains_key(&key) || self.guests.contains_key(&key)
    }

    /// Drop the matrices read outside the budget.
    pub(crate) fn release(&mut self) {
        self.guests.clear();
    }

    /// Drop any cloned handles before the next admission so the payload
    /// budget also covers all outstanding work in the compute pool. The flag
    /// marks the first use of a preloaded entry, whose read preload counted.
    pub(crate) fn get_shared(&mut self, key: u64) -> Option<(&Arc<Vec<u8>>, bool)> {
        if let Some(data) = self.guests.get(&key) {
            return Some((data, true));
        }
        let entry = self.entries.get_mut(&key)?;
        if !self.decided.remove(&key) && self.policy == CachePolicy::Adaptive {
            self.history.record(key);
        }
        self.clock = self.clock.saturating_add(1);
        entry.last = self.clock;
        let preloaded = entry.accesses == 0;
        entry.accesses = entry.accesses.saturating_add(1);
        Some((&entry.data, preloaded))
    }

    /// An existing entry or a bypass leaves the reader untouched. On a miss,
    /// read exactly size bytes only after freeing space for the entire matrix.
    /// If loading fails, victims stay evicted and no partial entry is published.
    pub fn insert(
        &mut self,
        key: u64,
        size: usize,
        reader: &mut dyn Read,
    ) -> io::Result<Option<&[u8]>> {
        let entry = self.insert_shared(key, size, reader)?;
        Ok(entry.map(|data| data.as_slice()))
    }

    pub(crate) fn insert_shared(
        &mut self,
        key: u64,
        size: usize,
        reader: &mut dyn Read,
    ) -> io::Result<Option<&Arc<Vec<u8>>>> {
        if let Some(entry) = self.entries.get(&key) {
            if entry.data.len() != size {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "inconsistent matrix size",
                ));
            }
            return Ok(self.get_shared(key).map(|(data, _)| data));
        }
        if self.decided.remove(&key) {
            return Ok(None);
        }
        if size == 0 || size > self.budget || size > isize::MAX as usize {
            return Ok(None);
        }
        // Compare only prior accesses. Counting the current miss first
        // would favor each incoming matrix during a cyclic scan when the
        // history window is not a multiple of the scan length.
        let mut spare = Vec::new();
        let admitted = self.make_space(key, size, 0, &mut spare);
        if self.policy == CachePolicy::Adaptive {
            self.history.record(key);
        }
        if !admitted {
            return Ok(None);
        }
        let mut data = buffer(size, &mut spare);
        drop(spare);
        reader.read_exact(&mut data)?;
        self.clock = self.clock.saturating_add(1);
        self.used += size;
        let entry = self.entries.entry(key).or_insert(Entry {
            data: Arc::new(data),
            last: self.clock,
            accesses: 1,
        });
        Ok(Some(&entry.data))
    }

    /// Pinned caches only: admit matrices in first-use order while they fit,
    /// reading them concurrently in chunks with positional reads. Returns
    /// the admitted count and bytes. This yields the same resident set as
    /// admitting each matrix on its first miss. Other policies load nothing.
    pub fn preload(
        &mut self,
        file: &impl ReadAt,
        spans: &[(u64, usize)],
        threads: usize,
    ) -> io::Result<(usize, u64)> {
        if self.policy != CachePolicy::Pinned {
            return Ok((0, 0));
        }
        // A pinned cache never evicts, so admission is exactly "fits now".
        self.admit(file, spans, threads)
    }

    /// Admit matrices that are not resident, in order, exactly as a miss on
    /// each would under the cache policy, then read the admitted ones
    /// concurrently with positional reads. Rejected matrices stay on disk.
    /// Returns the admitted count and bytes. Victims stay evicted on errors.
    /// The next get or insert of a decided matrix is the access counted here.
    pub fn admit(
        &mut self,
        file: &impl ReadAt,
        spans: &[(u64, usize)],
        threads: usize,
    ) -> io::Result<(usize, u64)> {
        let mut admission = self.plan(spans, 0);
        admission.read_while(file, threads, || ()).0?;
        Ok(self.publish(admission))
    }

    /// The first step of `admit`: decide, and evict to make room. Until
    /// `publish`, insert nothing else: the room is not reserved. If all the
    /// matrices the policy rejects fit in `room` bytes, they are read too, as
    /// guests until `release`. Otherwise all of them stay on disk.
    pub(crate) fn plan(&mut self, spans: &[(u64, usize)], room: usize) -> Admission {
        self.decided.clear();
        let mut chosen: Vec<(u64, usize)> = Vec::new();
        let mut seen = HashSet::new();
        let mut reserved = 0;
        let mut spare = Vec::new();
        let mut rejected = Vec::new();
        for &(key, size) in spans {
            if self.entries.contains_key(&key) || !seen.insert(key) {
                continue;
            }
            if size == 0 || size > self.budget || size > isize::MAX as usize {
                rejected.push((key, size));
                continue;
            }
            // Chosen matrices are not entries yet, so they are never victims.
            let admitted = self.make_space(key, size, chosen.len(), &mut spare);
            if self.policy == CachePolicy::Adaptive {
                self.history.record(key);
            }
            self.decided.insert(key);
            if admitted {
                self.used += size;
                reserved += size;
                chosen.push((key, size));
            } else {
                rejected.push((key, size));
            }
        }
        self.used -= reserved;
        let admitted = chosen.len();
        let total = rejected
            .iter()
            .try_fold(0_usize, |sum, &(_, size)| sum.checked_add(size));
        if total.is_some_and(|total| total <= room) {
            chosen.extend(rejected);
        }
        let sizes = chosen.iter().map(|&(_, size)| size);
        let buffers = sizes.map(|size| buffer(size, &mut spare)).collect();
        Admission {
            chosen,
            admitted,
            buffers,
        }
    }

    /// The last step of `admit`: insert what was read, as entries whose first
    /// access is not yet counted. Returns their count and bytes.
    pub(crate) fn publish(&mut self, admission: Admission) -> (usize, u64) {
        let Admission {
            chosen,
            admitted,
            buffers,
        } = admission;
        let bytes = chosen.iter().map(|&(_, size)| size as u64).sum();
        for (i, (&(key, size), data)) in chosen.iter().zip(buffers).enumerate() {
            if i >= admitted {
                self.guests.insert(key, Arc::new(data));
                continue;
            }
            self.clock = self.clock.saturating_add(1);
            self.used += size;
            self.entries.insert(
                key,
                Entry {
                    data: Arc::new(data),
                    last: self.clock,
                    accesses: 0,
                },
            );
        }
        (chosen.len(), bytes)
    }

    /// Evict what the policy allows until `size` bytes fit, or evict nothing
    /// and return false. The buffers of the victims go to `spare`.
    /// `pending` counts admitted matrices that are not entries yet.
    fn make_space(
        &mut self,
        key: u64,
        size: usize,
        pending: usize,
        spare: &mut Vec<Vec<u8>>,
    ) -> bool {
        let free = self.budget - self.used;
        if size <= free && self.entries.len() + pending < MAX_ENTRIES {
            return true;
        }
        if self.policy == CachePolicy::Pinned {
            return false;
        }
        let adaptive = self.policy == CachePolicy::Adaptive;
        let candidate = self.history.frequency(key);
        if adaptive && candidate == 0 {
            return false;
        }

        // A large candidate may need multiple victims. Check admission
        // before removing anything, and avoid copying resident payloads.
        let mut victims: Vec<_> = self
            .entries
            .iter()
            .map(|(&id, entry)| {
                let frequency = match self.policy {
                    CachePolicy::Lfu => entry.accesses,
                    CachePolicy::Adaptive => self.history.frequency(id),
                    _ => 0,
                };
                (frequency, entry.last, id, entry.data.len())
            })
            .collect();
        // Visit victims in ascending order. Usually one or two suffice, so
        // select each minimum instead of sorting every entry.
        let mut available = free;
        let mut needed = 0;
        for i in 0..victims.len() {
            let (min, _) = victims[i..]
                .iter()
                .enumerate()
                .min_by_key(|&(_, victim)| victim)
                .unwrap();
            victims.swap(i, i + min);
            let (frequency, _, _, bytes) = victims[i];
            if adaptive && frequency >= candidate {
                return false;
            }
            available += bytes;
            needed += 1;
            if available >= size {
                break;
            }
        }
        // Pending matrices are never victims, so evicting every entry may
        // still leave too little room.
        if available < size || self.entries.len() - needed + pending >= MAX_ENTRIES {
            return false;
        }
        for &(_, _, id, bytes) in &victims[..needed] {
            let victim = self.entries.remove(&id);
            spare.extend(victim.and_then(|entry| Arc::into_inner(entry.data)));
            self.used -= bytes;
        }
        true
    }
}

use libellula_inference::cache::{CachePolicy::*, WeightCache};
use std::io::{Cursor, ErrorKind};

fn request(cache: &mut WeightCache, key: u64, size: usize) -> bool {
    let mut reader = Cursor::new(vec![key as u8; size + 1]);
    let value = cache.insert(key, size, &mut reader).unwrap();
    if let Some(bytes) = value {
        assert_eq!(bytes, &reader.get_ref()[..size]);
        assert_eq!(reader.position(), size as u64);
        true
    } else {
        assert_eq!(reader.position(), 0);
        false
    }
}

#[test]
fn bypasses_empty_or_oversized_matrices_without_touching_the_reader() {
    for policy in [Pinned, Lru, Lfu, Adaptive] {
        let mut disabled = WeightCache::new(0, policy);
        assert!(!request(&mut disabled, 1, 1));
        let mut cache = WeightCache::new(4, policy);
        assert!(request(&mut cache, 4, 4));
        assert!(!request(&mut cache, 5, 5));
        assert!(!request(&mut cache, 0, 0));
        assert_eq!(cache.used_bytes(), 4);
        assert_eq!(cache.get(4), Some([4; 4].as_slice()));
    }
    let mut cache = WeightCache::new(usize::MAX, Lru);
    assert!(
        cache
            .insert(0, usize::MAX, &mut std::io::empty())
            .unwrap()
            .is_none()
    );
}

#[test]
fn pinned_is_first_fit_and_same_offset_never_reloads() {
    let mut cache = WeightCache::new(5, Pinned);
    assert!(request(&mut cache, 11, 3));
    assert!(!request(&mut cache, 12, 3));
    assert!(request(&mut cache, 13, 2));
    let mut source = Cursor::new([9; 6]);
    assert_eq!(cache.insert(11, 3, &mut source).unwrap().unwrap(), &[11; 3]);
    assert_eq!(
        cache.insert(11, 4, &mut source).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(source.position(), 0);
    assert_eq!(cache.used_bytes(), 5);
    assert_eq!(cache.get(12), None);
}

#[test]
fn lru_evicts_multiple_whole_matrices_and_tracks_exact_bytes() {
    let mut cache = WeightCache::new(10, Lru);
    for (key, size) in [(0, 2), (2, 5), (7, 3)] {
        assert!(request(&mut cache, key, size));
    }
    assert!(cache.get(0).is_some());
    assert!(request(&mut cache, 10, 6));
    assert_eq!(cache.used_bytes(), 8);
    assert!(cache.get(2).is_none());
    assert!(cache.get(7).is_none());
    assert!(cache.get(0).is_some());
    assert_eq!(cache.get(10).unwrap(), &[10; 6]);
}

#[test]
fn lfu_keeps_frequent_entries_and_resolves_ties_by_recency() {
    let mut cache = WeightCache::new(3, Lfu);
    assert!(request(&mut cache, 1, 1));
    assert!(cache.get(1).is_some());
    assert!(request(&mut cache, 2, 1));
    assert!(request(&mut cache, 3, 1));
    assert!(request(&mut cache, 4, 1));
    assert!(cache.get(2).is_none());
    for id in [1, 3, 4] {
        assert!(cache.get(id).is_some());
    }
}

#[test]
fn adaptive_scans_keep_the_first_fit_and_count_each_miss_once() {
    let mut cache = WeightCache::new(2, Adaptive);
    // The scan length does not divide the history window. Keep scanning
    // past rollover to catch any bias toward the most recent request.
    for _ in 0..500 {
        for key in 0..9 {
            if cache.get(key).is_none() {
                let admitted = request(&mut cache, key, 1);
                assert_eq!(admitted, key < 2);
            }
        }
        assert_eq!(cache.used_bytes(), 2);
    }
    // A repeatedly requested new matrix displaces the older resident at
    // equal victim frequencies. No useful entry is replaced by a single scan.
    assert!(request(&mut cache, 8, 1));
    assert!(cache.get(0).is_none());
    assert!(cache.get(1).is_some());
    assert!(cache.get(8).is_some());
}

#[test]
fn adaptive_rejection_never_discards_a_subset_of_the_needed_victims() {
    let mut cache = WeightCache::new(5, Adaptive);
    assert!(request(&mut cache, 1, 2));
    assert!(request(&mut cache, 2, 3));
    assert!(cache.get(2).is_some());
    assert!(!request(&mut cache, 3, 5));
    assert!(!request(&mut cache, 3, 5));
    assert_eq!(cache.used_bytes(), 5);
    assert!(cache.get(1).is_some());
    assert!(cache.get(2).is_some());
    assert!(!request(&mut cache, 3, 5));
    assert!(!request(&mut cache, 3, 5));
    assert!(request(&mut cache, 3, 5));
    assert_eq!(cache.get(3).unwrap(), &[3; 5]);
    assert_eq!(cache.used_bytes(), 5);
}

#[test]
fn adaptive_expires_stale_popularity_without_admitting_one_off_scans() {
    let mut cache = WeightCache::new(1, Adaptive);
    assert!(request(&mut cache, 0, 1));
    for _ in 0..64 {
        assert!(cache.get(0).is_some());
    }
    for id in 1..=4_096 {
        assert!(!request(&mut cache, id, 1));
    }
    // The old entry has aged out of the frequency window.
    assert!(!request(&mut cache, 9_999, 1));
    assert!(request(&mut cache, 9_999, 1));
    assert!(cache.get(0).is_none());
}

#[test]
fn failed_fill_after_eviction_never_exposes_partial_weights() {
    let mut cache = WeightCache::new(7, Lru);
    assert!(request(&mut cache, 1, 4));
    assert!(request(&mut cache, 2, 3));
    let err = cache.insert(3, 4, &mut &[9; 3][..]).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(cache.used_bytes(), 3);
    assert!(cache.get(1).is_none());
    assert!(cache.get(2).is_some());
    assert!(cache.get(3).is_none());
    assert!(request(&mut cache, 3, 4));
    assert_eq!(cache.used_bytes(), 7);
}

#[test]
fn caps_resident_metadata_even_for_one_byte_entries() {
    for policy in [Pinned, Lru] {
        let mut cache = WeightCache::new(262_144, policy);
        for id in 0..131_072 {
            assert!(request(&mut cache, id, 1));
        }
        assert_eq!(request(&mut cache, 131_072, 1), policy == Lru);
        assert_eq!(cache.used_bytes(), 131_072);
        assert_eq!(cache.get(0).is_some(), policy == Pinned);
    }
}

#[test]
fn pinned_preload_reads_first_fitting_spans_in_parallel_and_skips_duplicates() {
    let mut file = tempfile::tempfile().unwrap();
    let data: Vec<u8> = (0..64u8).collect();
    std::io::Write::write_all(&mut file, &data).unwrap();
    let mut cache = WeightCache::new(12, Pinned);
    let spans = [(0, 4), (0, 4), (8, 100), (4, 0), (16, 4), (32, 4), (40, 8)];
    // 0..4 fits, the duplicate is skipped, 8+100 and empty spans are bypassed,
    // 16..20 and 32..36 fit, and 40..48 exceeds the remaining 4 bytes.
    assert_eq!(cache.preload(&file, &spans, 3).unwrap(), (3, 12));
    assert_eq!(cache.used_bytes(), 12);
    for key in [0, 16, 32] {
        assert!(cache.contains(key));
        assert_eq!(
            cache.get(key).unwrap(),
            &data[key as usize..key as usize + 4]
        );
    }
    assert!(!cache.contains(40));
    assert_eq!(cache.preload(&file, &spans, 1).unwrap(), (0, 0));
    let mut beyond = WeightCache::new(1 << 20, Pinned);
    let error = beyond.preload(&file, &[(60, 8)], 2).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(beyond.used_bytes(), 0);
    for policy in [Lru, Lfu, Adaptive] {
        let mut other = WeightCache::new(64, policy);
        assert_eq!(other.preload(&file, &spans, 2).unwrap(), (0, 0));
        assert!(!other.contains(0));
    }
}

#[test]
fn preload_respects_the_entry_cap() {
    let mut file = tempfile::tempfile().unwrap();
    std::io::Write::write_all(&mut file, &vec![7; 131_088]).unwrap();
    let spans: Vec<_> = (0..131_088u64).map(|k| (k, 1)).collect();
    let mut cache = WeightCache::new(1 << 20, Pinned);
    assert_eq!(cache.preload(&file, &spans, 0).unwrap(), (131_072, 131_072));
}

#[test]
fn admit_follows_the_policy_and_never_evicts_its_own_batch() {
    let mut file = tempfile::tempfile().unwrap();
    let data: Vec<u8> = (0..64u8).collect();
    std::io::Write::write_all(&mut file, &data).unwrap();
    let mut cache = WeightCache::new(8, Lru);
    assert_eq!(cache.admit(&file, &[(0, 4)], 2).unwrap(), (1, 4));
    // 16 fits, its duplicate, the oversized and the empty span are skipped,
    // 32 evicts the older 0, and 40 finds only pending matrices to evict.
    let spans = [(16, 4), (16, 4), (8, 100), (4, 0), (32, 4), (40, 4)];
    assert_eq!(cache.admit(&file, &spans, 3).unwrap(), (2, 8));
    assert_eq!(cache.used_bytes(), 8);
    assert!(!cache.contains(0) && !cache.contains(40));
    for key in [16, 32] {
        assert_eq!(
            cache.get(key).unwrap(),
            &data[key as usize..key as usize + 4]
        );
    }
    // Again, 40 evicts the least recently used 16.
    assert_eq!(cache.admit(&file, &spans, 1).unwrap(), (1, 4));
    assert!(cache.contains(40) && cache.contains(32) && !cache.contains(16));
    let mut pinned = WeightCache::new(4, Pinned);
    assert_eq!(pinned.admit(&file, &[(0, 4), (8, 4)], 2).unwrap(), (1, 4));
    let mut adaptive = WeightCache::new(4, Adaptive);
    assert_eq!(adaptive.admit(&file, &[(0, 4), (8, 4)], 2).unwrap(), (1, 4));
    // 8 ties the resident 0 after its second request and wins on the third.
    assert_eq!(adaptive.admit(&file, &[(8, 4)], 2).unwrap(), (0, 0));
    assert_eq!(adaptive.admit(&file, &[(8, 4)], 2).unwrap(), (1, 4));
    assert!(adaptive.contains(8) && !adaptive.contains(0));
    let mut beyond = WeightCache::new(1 << 20, Lfu);
    let error = beyond.admit(&file, &[(60, 8)], 2).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(beyond.used_bytes(), 0);
}

#[test]
fn admit_counts_pending_matrices_against_the_entry_cap() {
    let mut file = tempfile::tempfile().unwrap();
    std::io::Write::write_all(&mut file, &vec![7; 131_073]).unwrap();
    let spans: Vec<_> = (0..131_073u64).map(|k| (k, 1)).collect();
    let mut cache = WeightCache::new(1 << 20, Lru);
    assert_eq!(cache.admit(&file, &spans, 4).unwrap(), (131_072, 131_072));
}

#[test]
fn admitted_and_rejected_matrices_count_once_and_rejections_stream() {
    let mut file = tempfile::tempfile().unwrap();
    std::io::Write::write_all(&mut file, &[3; 16]).unwrap();
    // 8 finds only the pending 0 to evict. Its later miss streams instead of
    // evicting 0 in a second admission attempt.
    let mut lru = WeightCache::new(4, Lru);
    assert_eq!(lru.admit(&file, &[(0, 4), (8, 4)], 1).unwrap(), (1, 4));
    assert_eq!(lru.get(0), Some([3; 4].as_slice()));
    assert!(!request(&mut lru, 8, 4));
    assert!(lru.contains(0));
    assert!(request(&mut lru, 8, 4));
    // Using an admitted matrix is the access admit counted, so 8 ties the
    // resident 0 on its second miss and replaces it on the third.
    let mut adaptive = WeightCache::new(4, Adaptive);
    assert_eq!(adaptive.admit(&file, &[(0, 4)], 1).unwrap(), (1, 4));
    assert!(adaptive.get(0).is_some());
    assert!(!request(&mut adaptive, 8, 4));
    assert!(!request(&mut adaptive, 8, 4));
    assert!(request(&mut adaptive, 8, 4));
}

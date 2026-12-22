mod support;

use libellula_cpu::IoPolicy;
use libellula_inference::{CachePolicy, Execution, Options, Prompt, generate};
use support::model;

const OPTIONS: Options = Options {
    memory: 32 << 10,
    io: IoPolicy::Adaptive,
    threads: 4,
    cache_bytes: 16 << 10,
    cache_policy: CachePolicy::Pinned,
    execution: Execution::Scoped,
    prefill_batch: 1,
};

#[test]
fn resident_and_streamed_projections_produce_identical_logits_and_account_for_all_payloads() {
    let file = model("plain");
    let run = |options| generate(file.path(), Prompt::Text("a"), 5, options).unwrap();
    let streamed = run(Options {
        memory: OPTIONS.memory,
        io: OPTIONS.io,
        ..Options::default()
    });
    // Two prompt positions and two decode steps. The first output is predicted
    // on the second prompt position. EOS needs no further pass.
    let layer_bytes = 64 + 32 + 32 + 64 + 3 * 4096;
    let payload = 3 * 16 + 4 * (16 + layer_bytes) + 3 * 64;
    assert_eq!(streamed.ids, [1, 2, 3]);
    assert_eq!(streamed.stats.bytes_read, payload);
    assert_eq!(streamed.stats.cache_misses, 4 * 7 + 3);
    assert_eq!(streamed.stats.cache_hits, 0);
    for cache_policy in [
        CachePolicy::Pinned,
        CachePolicy::Lru,
        CachePolicy::Lfu,
        CachePolicy::Adaptive,
    ] {
        let result = run(Options {
            cache_policy,
            ..OPTIONS
        });
        assert_eq!(result.ids, streamed.ids);
        assert_eq!(result.logits, streamed.logits);
        assert_eq!(
            result.block_budget + OPTIONS.cache_bytes,
            streamed.block_budget
        );
        let s = result.stats;
        assert_eq!(s.cache_used as u64, layer_bytes + 64);
        assert_eq!(s.cache_misses, 8);
        assert_eq!(s.cache_hits, 23);
        assert_eq!(s.cache_bytes_saved, 3 * layer_bytes + 2 * 64);
        assert_eq!(s.bytes_read + s.cache_bytes_saved, payload);
        assert_eq!(s.overlap.as_nanos(), 0);
        assert!(s.projection >= s.read + s.compute);
    }
}

#[test]
fn small_cache_respects_budget_while_streaming_remaining_packed_weights() {
    for case in [
        "q4_0",
        "q5_0",
        "q5_1",
        "q8_0",
        "q5_k",
        "q2_k",
        "q3_k",
        "q4_k",
        "q6_k",
        "tied",
        "ffn",
        "attention",
    ] {
        let file = model(case);
        let run = |cache_bytes| {
            generate(
                file.path(),
                Prompt::Ids(&[0, 1]),
                3,
                Options {
                    cache_bytes,
                    io: IoPolicy::Prefetch,
                    ..OPTIONS
                },
            )
            .unwrap()
        };
        let baseline = run(0);
        for size in [1, 128, 4096, 16384] {
            let result = run(size);
            assert_eq!(result.logits, baseline.logits);
            assert_eq!(result.ids, baseline.ids);
            assert!(result.stats.cache_used <= size);
            assert_eq!(
                result.stats.bytes_read + result.stats.cache_bytes_saved,
                baseline.stats.bytes_read
            );
        }
    }
}

#[test]
fn invalid_options_cannot_overcommit_the_tensor_budget() {
    let file = model("plain");
    for (threads, cache_bytes) in [
        (0, 0),
        (65, 0),
        (1, OPTIONS.memory),
        (1, usize::MAX),
        (1, OPTIONS.memory - 1),
    ] {
        assert!(
            generate(
                file.path(),
                Prompt::Ids(&[0]),
                1,
                Options {
                    threads,
                    cache_bytes,
                    ..OPTIONS
                }
            )
            .is_err()
        );
    }
}

#[test]
fn fused_resident_projections_match_streamed_pool_execution() {
    for case in ["plain", "q4_k", "q6_k", "attention", "ffn"] {
        let file = model(case);
        for q8 in [false, true] {
            let run = |cache_bytes, cache_policy| {
                let options = Options {
                    memory: 1 << 20,
                    cache_bytes,
                    cache_policy,
                    execution: if q8 { Execution::Q8 } else { Execution::Pool },
                    prefill_batch: 2,
                    ..OPTIONS
                };
                generate(file.path(), Prompt::Ids(&[0, 1, 1]), 4, options).unwrap()
            };
            let streamed = run(0, CachePolicy::Pinned);
            for policy in [CachePolicy::Pinned, CachePolicy::Lru] {
                let resident = run(1 << 19, policy);
                assert_eq!(resident.ids, streamed.ids, "{case} q8={q8}");
                assert_eq!(resident.logits, streamed.logits, "{case} q8={q8}");
                let s = resident.stats;
                // Every matrix is read exactly once; all later uses are hits.
                assert_eq!(
                    s.bytes_read + s.cache_bytes_saved,
                    streamed.stats.bytes_read
                );
                assert_eq!(
                    s.cache_hits + s.cache_misses,
                    streamed.stats.cache_misses + streamed.stats.cache_hits
                );
                assert!(s.cache_hits > 0);
            }
        }
    }
}

#[test]
fn experts_give_the_same_logits_whether_cached_read_ahead_or_streamed() {
    for case in ["qwen3moe:valid", "glm4moe:valid"] {
        let file = model(case);
        let run = |memory, cache_bytes, cache_policy| {
            let options = Options {
                memory,
                cache_bytes,
                cache_policy,
                execution: Execution::Pool,
                prefill_batch: 2,
                ..OPTIONS
            };
            generate(file.path(), Prompt::Ids(&[1, 0, 1]), 4, options)
        };
        let ahead = run(1 << 20, 0, CachePolicy::Lru).unwrap();
        // The smallest budget that runs has no room for a layer's experts.
        let reserved = (1 << 20) - ahead.block_budget;
        let streamed = (1..).find_map(|extra| run(reserved + extra, 0, CachePolicy::Lru).ok());
        let streamed = streamed.unwrap();
        assert!(streamed.block_budget < ahead.block_budget);
        let reads = |s: &libellula_inference::Stats| {
            (
                s.bytes_read + s.cache_bytes_saved,
                s.cache_hits + s.cache_misses,
            )
        };
        assert_eq!(streamed.stats.cache_hits, 0);
        for cache_bytes in [0, 64, 256, 1 << 19] {
            for policy in [CachePolicy::Lru, CachePolicy::Lfu, CachePolicy::Adaptive] {
                let result = run(1 << 20, cache_bytes, policy).unwrap();
                assert_eq!(result.ids, streamed.ids, "{case} {cache_bytes} {policy:?}");
                assert_eq!(result.logits, streamed.logits);
                assert_eq!(reads(&result.stats), reads(&streamed.stats));
                assert!(result.stats.cache_used <= cache_bytes);
            }
        }
    }
}

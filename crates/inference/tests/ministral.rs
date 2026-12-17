use libellula_cpu::IoPolicy;
use libellula_inference::{CachePolicy, Options, Prompt, generate};
use std::path::PathBuf;

// References from scripts/llama-cpu.cpp on a copy of Ministral 3 3B Instruct
// 2512 Q4_K_M dequantized to F32 with llama-quantize, so llama.cpp quantizes
// no activations. On the last three prompts they agree within 1e-4 with an
// earlier, separately written decoder.
#[test]
#[ignore = "requires local Ministral weights, run make validate-generation"]
fn real_greedy_tokens_match_independent_reference() {
    let path = PathBuf::from(std::env::var_os("LIBELLULA_MODEL").unwrap());
    for (prompt, text, policy, cache_policy, ids, logits) in [
        (
            "The chemical symbol for gold is",
            " **Au**, which is derived",
            IoPolicy::Sequential,
            CachePolicy::Pinned,
            [1603, 19452, 6143, 1799, 1395, 13233],
            [13.3292, 19.642, 17.2058, 13.3605, 14.5777, 14.9087],
        ),
        (
            "La capitale italiana è",
            " una delle città più antiche",
            IoPolicy::Adaptive,
            CachePolicy::Adaptive,
            [2331, 9207, 26809, 8307, 2834, 8477],
            [10.5881, 14.4755, 14.3137, 14.5753, 12.4856, 22.9385],
        ),
        (
            "1, 2, 3,",
            " 4, 5,",
            IoPolicy::Prefetch,
            CachePolicy::Lru,
            [1032, 1052, 1044, 1032, 1053, 1044],
            [12.5824, 18.4401, 12.3523, 13.4125, 19.8128, 12.6071],
        ),
        (
            "Hello",
            ", I am trying to create",
            IoPolicy::Sequential,
            CachePolicy::Lfu,
            [1044, 1362, 1855, 6370, 1317, 4305],
            [10.8522, 12.2513, 14.9907, 10.299, 17.154, 12.0469],
        ),
    ] {
        let start = std::time::Instant::now();
        let defaults = Options {
            io: policy,
            ..Options::default()
        };
        let result = generate(&path, Prompt::Text(prompt), 6, defaults).unwrap();
        assert_eq!(result.ids, ids, "{prompt}");
        assert_eq!(result.text.as_deref(), Some(text));
        let error = result
            .logits
            .iter()
            .zip(logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            error < 0.001,
            "{prompt} error {error}, scores {:?}",
            result.logits
        );
        println!(
            "{policy:?} {prompt:?} -> {text:?} | max logit error {error:.6} | {:.3} s",
            start.elapsed().as_secs_f64()
        );

        let options = Options {
            memory: 64 << 20,
            io: policy,
            threads: 8,
            cache_bytes: 32 << 20,
            cache_policy,
            ..defaults
        };
        let parallel = generate(&path, Prompt::Text(prompt), 6, options).unwrap();
        assert_eq!(parallel.ids, result.ids);
        assert_eq!(parallel.logits, result.logits);
        assert_eq!(parallel.text, result.text);
        let stats = parallel.stats;
        assert!(stats.cache_used > 0 && stats.cache_used <= options.cache_bytes);
        assert_eq!(
            stats.bytes_read + stats.cache_bytes_saved,
            result.stats.bytes_read
        );
        println!(
            "8 threads, {cache_policy:?}, {} hits, {} bytes saved",
            stats.cache_hits, stats.cache_bytes_saved
        );
    }
}

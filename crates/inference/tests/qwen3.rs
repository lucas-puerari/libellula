use libellula_cpu::IoPolicy;
use libellula_inference::{CachePolicy, Execution, Options, Prompt, generate};
use std::path::PathBuf;

// Prompt IDs and the first two continuations from the scripts/llama-cpu.cpp helper: MODEL
// PROMPT 8 6 using ordinary text without a chat template.
#[test]
#[ignore = "set LIBELLULA_QWEN_MODEL to a local Qwen3-0.6B-Q4_K_M.gguf"]
fn real_qwen3_greedy_tokens_match_native_references() {
    let path = PathBuf::from(std::env::var_os("LIBELLULA_QWEN_MODEL").unwrap());
    let options = Options {
        memory: 32 << 20,
        io: IoPolicy::Sequential,
        threads: 8,
        cache_bytes: 0,
        cache_policy: CachePolicy::Pinned,
        execution: Execution::Pool,
        prefill_batch: 4,
    };
    for (prompt, input, ids, q8_ids) in [
        // The sixth token is a near tie. On an F32 copy of the weights
        // llama.cpp picks 11483 at 17.5295, like the F32 path. With its
        // quantized activations it picks 4396, like Q8.
        (
            "The chemical symbol for gold is",
            &[785, 11483, 7735, 369, 6623, 374][..],
            [32050, 13, 3555, 374, 279, 11483],
            [32050, 13, 3555, 374, 279, 4396],
        ),
        (
            "1, 2, 3,",
            &[16, 11, 220, 17, 11, 220, 18, 11][..],
            [220, 19, 11, 220, 20, 11],
            [220, 19, 11, 220, 20, 11],
        ),
        // F32 matches Colibri on the same prompt IDs. The first token is a
        // near tie: llama.cpp scores 650 at 13.50 and 1187 at 13.31, and
        // picks [650, 6, 4798, 1853, 95421, 817]. Q8 activations also pick
        // 650 and agree with llama.cpp for three tokens.
        (
            "La capitale italiana è",
            &[8747, 60410, 1574, 88359, 11422][..],
            [1187, 96939, 1853, 45501, 13, 4929],
            [650, 6, 4798, 2889, 45040, 390],
        ),
    ] {
        let result = generate(&path, Prompt::Text(prompt), 6, options).unwrap();
        println!("{prompt:?} -> {:?} {:?}", result.text, result.ids);
        assert_eq!(result.prompt_ids, input, "{prompt}");
        assert_eq!(result.ids, ids, "{prompt}");
        let resident = Options {
            memory: 512 << 20,
            cache_bytes: 384 << 20,
            execution: Execution::Q8,
            prefill_batch: 8,
            ..options
        };
        let fast = generate(&path, Prompt::Text(prompt), 6, resident).unwrap();
        assert_eq!(fast.ids, q8_ids, "Q8 {prompt}");
        assert_eq!(fast.stats.cache_misses, 197);
        assert!(fast.stats.cache_hits > 0);
    }
}

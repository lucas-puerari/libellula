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

// Qwen3-0.6B as Q2_K and Q3_K_M: mostly Q2_K or Q3_K tensors, with Q3_K,
// Q4_K, Q5_K and Q6_K. The references come from scripts/llama-cpu.cpp on an
// F32 copy of each file (llama-quantize --allow-requantize ... F32), so both
// engines use F32 activations. On the quantized files llama.cpp rounds
// activations to Q8_K and diverges after 18 (Q2_K) and 12 (Q3_K_M) tokens.
#[test]
#[ignore = "set LIBELLULA_QWEN_Q2_MODEL and LIBELLULA_QWEN_Q3_MODEL to local Qwen3-0.6B-Q2_K.gguf and Qwen3-0.6B-Q3_K_M.gguf"]
fn real_qwen3_low_bit_k_quants_match_f32_references() {
    let cases: [(&str, [u32; 32], [f32; 32]); 2] = [
        (
            "LIBELLULA_QWEN_Q2_MODEL",
            [
                1304, 12148, 32, 25, 362, 198, 33, 25, 425, 198, 34, 25, 356, 198, 35, 25, 422,
                271, 10061, 594, 1490, 1112, 576, 3405, 374, 911, 279, 11483, 7735, 369, 6623, 13,
            ],
            [
                16.1029, 17.7690, 18.9155, 17.2098, 16.9339, 19.2069, 25.5284, 28.8499, 21.2309,
                24.3769, 28.8400, 28.8522, 22.4307, 26.6275, 30.1547, 26.7217, 21.4077, 22.3331,
                17.1774, 20.0397, 20.7895, 19.8821, 16.7873, 19.2351, 21.2529, 19.2951, 19.6810,
                20.2914, 22.2583, 23.1044, 22.0516, 22.9028,
            ],
        ),
        (
            "LIBELLULA_QWEN_Q3_MODEL",
            [
                32050, 13, 3555, 374, 279, 11483, 7735, 369, 279, 2392, 448, 279, 1852, 1372, 315,
                462, 34411, 438, 264, 20628, 19124, 315, 6623, 30, 7281, 11, 1128, 374, 279, 11483,
                7735, 369,
            ],
            [
                19.7498, 20.6373, 18.9982, 20.2585, 20.3626, 18.2053, 20.4416, 22.2296, 17.8676,
                16.9723, 17.1296, 20.6476, 18.7097, 19.5587, 24.1584, 20.0843, 26.6136, 23.0916,
                16.0646, 16.5202, 21.6461, 22.5716, 17.1199, 21.2542, 17.3835, 23.2058, 21.2318,
                22.4649, 23.7604, 20.1162, 24.3748, 23.2847,
            ],
        ),
    ];
    for (variable, ids, logits) in cases {
        let path = PathBuf::from(std::env::var_os(variable).unwrap());
        let options = Options {
            memory: 1 << 30,
            io: IoPolicy::Sequential,
            threads: 8,
            cache_bytes: 512 << 20,
            cache_policy: CachePolicy::Pinned,
            execution: Execution::Pool,
            prefill_batch: 8,
        };
        let prompt = [785, 11483, 7735, 369, 6623, 374];
        let result = generate(&path, Prompt::Ids(&prompt), 32, options).unwrap();
        assert_eq!(result.ids, ids, "{variable}");
        let error = result
            .logits
            .iter()
            .zip(logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        println!("{variable}: 32 IDs equal, max logit error {error:.6}");
        assert!(
            error < 0.001,
            "{variable} error {error}, scores {:?}",
            result.logits
        );
    }
}

use libellula_cpu::IoPolicy;
use libellula_inference::{CachePolicy, Execution, Options, Prompt, generate};
use std::path::PathBuf;

/// One prompt, its token IDs, and the greedy IDs and winning logits of
/// ONNX Runtime GenAI.
type Reference = (&'static str, &'static [u32], [u32; 6], [f32; 6]);

/// Generate each reference prompt streamed and resident, from the
/// directory in `var`, and compare with ONNX Runtime GenAI.
fn matches_onnx_runtime(var: &str, references: [Reference; 3]) {
    let path = PathBuf::from(std::env::var_os(var).unwrap());
    let streamed = Options {
        memory: 32 << 20,
        io: IoPolicy::Sequential,
        threads: 8,
        cache_bytes: 0,
        cache_policy: CachePolicy::Pinned,
        execution: Execution::Scoped,
        prefill_batch: 1,
    };
    let resident = Options {
        memory: 1 << 30,
        cache_bytes: 900 << 20,
        execution: Execution::Q8,
        prefill_batch: 8,
        ..streamed
    };
    for (prompt, input, ids, logits) in references {
        let results = [
            generate(&path, Prompt::Text(prompt), 6, streamed).unwrap(),
            generate(&path, Prompt::Text(prompt), 6, resident).unwrap(),
        ];
        for result in results {
            println!("{prompt:?} -> {:?} {:?}", result.text, result.ids);
            assert_eq!(result.prompt_ids, input, "{prompt}");
            assert_eq!(result.ids, ids, "{prompt}");
            for (actual, expected) in result.logits.iter().zip(logits) {
                assert!(
                    (actual - expected).abs() < 1e-3,
                    "{prompt}: {actual} vs {expected}"
                );
            }
        }
    }
}

const GOLD: &str = "The chemical symbol for gold is";
const GOLD_IDS: &[u32] = &[785, 11483, 7735, 369, 6623, 374];
const COUNT: &str = "1, 2, 3,";
const COUNT_IDS: &[u32] = &[16, 11, 220, 17, 11, 220, 18, 11];
const ITALIAN: &str = "La capitale italiana è";
const ITALIAN_IDS: &[u32] = &[8747, 60410, 1574, 88359, 11422];

// References from scripts/onnx-reference.py MODEL 6 PROMPT: ONNX Runtime
// GenAI with accuracy_level 0, so activations stay F32. This export's
// rotary tables use base 10000 although config.json says 1000000; Libellula
// follows the tables, as ONNX Runtime does.
#[test]
#[ignore = "set LIBELLULA_ONNX_MODEL to the pinned Qwen3-0.6B ONNX Runtime GenAI directory"]
fn pinned_onnx_qwen3_matches_onnx_runtime() {
    matches_onnx_runtime(
        "LIBELLULA_ONNX_MODEL",
        [
            (
                GOLD,
                GOLD_IDS,
                [32050, 13, 3555, 374, 279, 11483],
                [20.0538, 20.9108, 19.166, 19.9993, 21.026, 18.6726],
            ),
            (
                COUNT,
                COUNT_IDS,
                [220, 19, 11, 220, 20, 11],
                [19.859, 21.4554, 18.2088, 20.9002, 22.908, 17.7594],
            ),
            (
                ITALIAN,
                ITALIAN_IDS,
                [3815, 3070, 79, 1442, 5690, 334],
                [14.0634, 14.8126, 14.9036, 17.9114, 16.6036, 15.0731],
            ),
        ],
    );
}

// The builder exports of `make export-onnx`, with the builder versions of
// scripts/onnx-builder-requirements.txt: symmetric codes, fused
// projections, external data. References as above.
#[test]
#[ignore = "set LIBELLULA_ONNX_QWEN2_MODEL to the Qwen2.5-0.5B builder export"]
fn builder_onnx_qwen2_int4_matches_onnx_runtime() {
    matches_onnx_runtime(
        "LIBELLULA_ONNX_QWEN2_MODEL",
        [
            (
                GOLD,
                GOLD_IDS,
                [30743, 624, 32, 13, 32050, 198],
                [19.2136, 21.4164, 20.9596, 23.1547, 16.7393, 18.7139],
            ),
            (
                COUNT,
                COUNT_IDS,
                [220, 19, 11, 220, 20, 11],
                [20.4264, 23.1436, 18.1092, 20.5796, 23.3237, 17.6216],
            ),
            (
                ITALIAN,
                ITALIAN_IDS,
                [650, 6, 474, 26466, 33689, 3001],
                [11.528, 12.2147, 14.0192, 20.0549, 13.0174, 21.4371],
            ),
        ],
    );
}

#[test]
#[ignore = "set LIBELLULA_ONNX_INT8_MODEL to the Qwen3-0.6B 8-bit builder export"]
fn builder_onnx_qwen3_int8_matches_onnx_runtime() {
    matches_onnx_runtime(
        "LIBELLULA_ONNX_INT8_MODEL",
        [
            (
                GOLD,
                GOLD_IDS,
                [32050, 13, 3555, 374, 279, 11483],
                [19.4738, 21.0075, 18.4097, 19.9427, 20.8855, 17.6061],
            ),
            (
                COUNT,
                COUNT_IDS,
                [220, 19, 11, 220, 20, 11],
                [20.2028, 21.76, 18.2448, 20.7683, 22.8754, 17.7918],
            ),
            (
                ITALIAN,
                ITALIAN_IDS,
                [1187, 96939, 1853, 45501, 13, 4929],
                [13.9751, 14.8691, 15.8333, 14.1121, 17.1205, 16.7431],
            ),
        ],
    );
}

// scripts/export-onnx-qwen3moe.py on the two layers of Qwen3-30B-A3B that
// make fetch-moe-safetensors keeps: QMoE experts, 4-bit in blocks of 32.
// References as above.
#[test]
#[ignore = "set LIBELLULA_ONNX_MOE_MODEL to the two-layer Qwen3-30B-A3B ONNX export"]
fn moe_onnx_qwen3_matches_onnx_runtime() {
    matches_onnx_runtime(
        "LIBELLULA_ONNX_MOE_MODEL",
        [
            (
                GOLD,
                GOLD_IDS,
                [117179, 106884, 93418, 93418, 11243, 74037],
                [10.7812, 10.7318, 16.2384, 13.9037, 15.4123, 16.4982],
            ),
            (
                COUNT,
                COUNT_IDS,
                [118276, 81955, 124686, 43773, 109191, 110111],
                [13.8621, 13.1144, 11.5558, 12.1371, 13.8709, 12.8092],
            ),
            (
                ITALIAN,
                ITALIAN_IDS,
                [73129, 100990, 117608, 85327, 65476, 79515],
                [10.9885, 15.3161, 14.3102, 11.1491, 11.3648, 11.1446],
            ),
        ],
    );
}

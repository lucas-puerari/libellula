use libellula_cpu::IoPolicy;
use libellula_inference::{CachePolicy, Execution, Options, Prompt, generate};
use std::path::PathBuf;

// References from scripts/mlx-reference.py MODEL 6 PROMPT: mlx-lm on the
// CPU with every BF16 or F16 parameter, scales and biases included, cast
// to F32. mlx-lm also loads unquantized Hugging Face directories.
type Case = (&'static str, &'static [u32], [u32; 6], [f32; 6]);

#[test]
#[ignore = "set LIBELLULA_MLX_MODEL to a local Qwen3-0.6B MLX 4-bit directory"]
fn real_mlx_qwen3_matches_mlx_lm() {
    check("LIBELLULA_MLX_MODEL", QWEN3);
}

/// F16 scales, biases and norms, and attention biases.
#[test]
#[ignore = "set LIBELLULA_MLX_QWEN2_MODEL to a local Qwen2.5-0.5B-Instruct MLX 4-bit directory"]
fn real_mlx_qwen2_matches_mlx_lm() {
    check("LIBELLULA_MLX_QWEN2_MODEL", QWEN2);
}

/// Unquantized BF16 matrices, tied output head.
#[test]
#[ignore = "set LIBELLULA_HF_MODEL to a local Qwen3-0.6B safetensors directory"]
fn real_bf16_qwen3_matches_mlx_lm() {
    check("LIBELLULA_HF_MODEL", HF_QWEN3);
}

#[test]
#[ignore = "set LIBELLULA_HF_QWEN2_MODEL to a local Qwen2.5-0.5B-Instruct safetensors directory"]
fn real_bf16_qwen2_matches_mlx_lm() {
    check("LIBELLULA_HF_QWEN2_MODEL", HF_QWEN2);
}

/// Qwen3-30B-A3B truncated to two layers by scripts/truncate-safetensors.py:
/// 128 experts per layer, 8 per token, stored apart in BF16.
#[test]
#[ignore = "set LIBELLULA_MOE_HF_MODEL to a two-layer Qwen3-30B-A3B safetensors directory"]
fn real_bf16_qwen3_moe_matches_mlx_lm() {
    check("LIBELLULA_MOE_HF_MODEL", MOE_HF);
}

/// The same truncation of the MLX 4-bit model: experts stacked in 3D and
/// an 8-bit router.
#[test]
#[ignore = "set LIBELLULA_MOE_MLX_MODEL to a two-layer Qwen3-30B-A3B MLX 4-bit directory"]
fn real_mlx_qwen3_moe_matches_mlx_lm() {
    check("LIBELLULA_MOE_MLX_MODEL", MOE_MLX);
}

const MOE_HF: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [117179, 106884, 76379, 11083, 10377, 74679],
        [10.3102, 11.125, 16.556, 11.8872, 12.392, 11.2692],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [118276, 17836, 82, 105064, 87948, 27480],
        [13.8653, 13.6883, 17.261, 9.7258, 14.2358, 10.2688],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [73129, 100990, 117608, 85327, 25248, 12767],
        [10.7362, 14.5978, 13.9211, 11.0697, 11.2728, 10.6953],
    ),
];

const MOE_MLX: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [117179, 106884, 93418, 93418, 11243, 74037],
        [10.0763, 12.2903, 16.7349, 14.937, 15.1691, 15.5156],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [118276, 17836, 82, 105064, 89633, 50948],
        [14.0278, 14.0357, 17.3376, 9.8006, 14.5206, 12.25],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [73129, 100990, 65799, 98213, 50179, 2632],
        [11.2195, 14.9155, 13.6054, 12.1875, 15.1764, 15.3682],
    ),
];

const HF_QWEN3: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [32050, 13, 3555, 374, 279, 11483],
        [19.5522, 21.0283, 18.4374, 19.8901, 20.9053, 17.6236],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [220, 19, 11, 220, 20, 11],
        [20.2118, 21.8069, 18.2887, 20.7779, 22.861, 17.8002],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [1187, 96939, 1853, 45501, 13, 4929],
        [13.8866, 14.8331, 15.8445, 14.2382, 17.0548, 16.6616],
    ),
];

const HF_QWEN2: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [30743, 624, 32, 13, 32050, 198],
        [18.1067, 22.5251, 21.394, 23.5447, 16.8952, 20.6546],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [220, 19, 11, 220, 20, 11],
        [20.9239, 23.94, 18.5912, 20.7031, 23.6402, 18.4664],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [1187, 60410, 1574, 1594, 7106, 2367],
        [10.6617, 13.4773, 24.7005, 13.6426, 10.9968, 20.7976],
    ),
];

const QWEN2: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [30743, 624, 32, 13, 32050, 198],
        [18.3935, 21.7613, 22.4958, 23.6355, 17.2433, 20.8436],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [220, 19, 11, 220, 20, 11],
        [21.8867, 23.8352, 18.3429, 21.364, 23.6913, 18.2545],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [650, 6, 474, 26466, 33689, 3001],
        [11.4145, 12.7901, 15.0819, 18.3052, 13.1538, 21.9022],
    ),
];

const QWEN3: [Case; 3] = [
    (
        "The chemical symbol for gold is",
        &[785, 11483, 7735, 369, 6623, 374],
        [32050, 13, 3555, 374, 279, 829],
        [16.9426, 19.3708, 17.365, 18.8195, 19.8265, 18.13],
    ),
    (
        "1, 2, 3,",
        &[16, 11, 220, 17, 11, 220, 18, 11],
        [220, 19, 11, 220, 20, 11],
        [19.2809, 21.1101, 17.3538, 19.6002, 21.6671, 16.8459],
    ),
    (
        "La capitale italiana è",
        &[8747, 60410, 1574, 88359, 11422],
        [650, 24743, 23500, 1853, 274, 12523],
        [13.9905, 13.5088, 21.6085, 15.3603, 12.083, 19.6511],
    ),
];

fn check(variable: &str, cases: [Case; 3]) {
    let path = PathBuf::from(std::env::var_os(variable).unwrap());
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
        memory: 512 << 20,
        cache_bytes: 384 << 20,
        execution: Execution::Q8,
        prefill_batch: 8,
        ..streamed
    };
    for (prompt, input, ids, logits) in cases {
        for options in [streamed, resident] {
            let result = generate(&path, Prompt::Text(prompt), 6, options).unwrap();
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

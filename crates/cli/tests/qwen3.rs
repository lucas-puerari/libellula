mod support;

use std::process::Command;

fn run(case: &str, prompt: &str, options: &[&str], success: bool) -> String {
    let file = support::model(&if case.contains(':') {
        case.to_string()
    } else {
        format!("qwen3:{case}")
    });
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .arg("generate")
        .arg(file.path())
        .args(["--prompt", prompt, "--max-tokens", "1"])
        .args(options)
        .output()
        .unwrap();
    let msg = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert_eq!(out.status.success(), success, "{case} {options:?} {msg}");
    msg
}

#[test]
fn normalizes_each_query_and_key_head_before_split_half_rope() {
    // The second query and cached key have magnitude close to 3 in
    // channels 0 and 2. Split-half RoPE gives a score of 4.5 sin(1)
    // for 'a', zero for 'b'. Its probability exceeds 0.953, so the
    // 'c' channel (2 * 0.525 * probability) beats the residual 'b'.
    // "bab" also rotates the key at a nonzero position.
    for options in [&[][..], &["--prefill-batch", "2", "--threads", "2"]] {
        for (prompt, ids) in [("ab", "[0, 1]"), ("bab", "[1, 0, 1]")] {
            let out = run("valid", prompt, options, true);
            assert!(out.contains(&format!("Prompt IDs {ids}")), "{out}");
            assert!(out.contains("Generated IDs [2]"), "{out}");
            assert!(out.contains("Completion \"c\""), "{out}");
        }
    }
    assert!(run("valid", "b", &[], true).contains("Generated IDs [1]"));
}

#[test]
fn uses_qwen2_mixed_case_merges_without_adding_bos() {
    let out = run("valid", "aB", &[], true);
    assert!(out.contains("Prompt IDs [4]"), "{out}");
    assert!(out.contains("Generated IDs [4]"), "{out}");
}

#[test]
fn rejects_broken_qwen3_metadata_and_normalization_weights() {
    for (case, expected) in [
        ("vocab", "vocabulary"),
        ("model", "vocabulary"),
        ("pre", "vocabulary"),
        ("missing_q", "missing decoder tensors"),
        ("missing_k", "missing decoder tensors"),
        ("shape_q", "unexpected shape for blk.0.attn_q_norm.weight"),
        ("shape_k", "unexpected shape for blk.0.attn_k_norm.weight"),
    ] {
        let out = run(case, "ab", &[], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

#[test]
fn qwen2_adds_projection_biases_without_head_norms() {
    // Zero weights leave only the V bias, which the output maps to 'c'.
    for options in [&[][..], &["--q8", "--threads", "2", "--cache", "1KiB"]] {
        for prompt in ["a", "ab"] {
            let out = run("qwen2:valid", prompt, options, true);
            assert!(out.contains("Generated IDs [2]"), "{out}");
        }
    }
    for (case, expected) in [
        ("qwen2:missing_q", "missing decoder tensors"),
        ("qwen2:missing_v", "missing decoder tensors"),
        ("qwen2:shape_k", "unexpected shape for blk.0.attn_k.bias"),
    ] {
        let out = run(case, "ab", &[], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

#[test]
fn qwen3moe_routes_each_position_to_its_weighted_top_experts() {
    for options in [
        &[][..],
        &["--q8", "--threads", "2"],
        &[
            "--pool",
            "--threads",
            "3",
            "--cache",
            "1KiB",
            "--cache-policy",
            "lfu",
        ],
    ] {
        let out = run("qwen3moe:valid", "a", options, true);
        assert!(out.contains("Generated IDs [2]"), "{out}");
        assert!(out.contains("First-token top logits [(2, "), "{out}");
        assert!(run("qwen3moe:valid", "b", options, true).contains("Generated IDs [1]"));
        // A batched prompt routes each position separately.
        let out = run(
            "qwen3moe:valid",
            "ba",
            &[&["--prefill-batch", "2"][..], options].concat(),
            true,
        );
        assert!(out.contains("Generated IDs [2]"), "{out}");
    }
    // Without options a MoE model uses an evicting cache and one prompt chunk.
    let model = support::model("qwen3moe:valid");
    let benchmark = |options: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
            .args(["benchmark", "inference"])
            .arg(model.path())
            .args(["--prompt", "ba", "--max-tokens", "1", "--cache", "1KiB"])
            .args(options)
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let out = benchmark(&[]);
    assert!(out.contains("Execution pool | prefill batch 2"), "{out}");
    assert!(out.contains("Weight cache adaptive"), "{out}");
    let out = benchmark(&["--cache-policy", "pinned", "--prefill-batch", "1"]);
    assert!(
        out.contains("prefill batch 1") && out.contains("Weight cache pinned"),
        "{out}"
    );
    for (case, expected) in [
        ("qwen3moe:experts", "unsupported expert counts"),
        (
            "qwen3moe:shape_exps",
            "unexpected shape for blk.0.ffn_up_exps.weight",
        ),
    ] {
        let out = run(case, "a", &[], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

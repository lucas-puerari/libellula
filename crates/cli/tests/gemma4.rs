mod support;

use std::process::Command;

const PROMPT: [&str; 2] = ["--ids", "1,2,3,4,5,6,7,0,1,3,5,7"];

fn run(case: &str, prompt: [&str; 2], options: &[&str], success: bool) -> String {
    let file = support::model(&format!("gemma4:{case}"));
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .arg("generate")
        .arg(file.path())
        .args(prompt)
        .args(options)
        .output()
        .unwrap();
    let msg = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert_eq!(out.status.success(), success, "{case} {options:?} {msg}");
    msg
}

/// The generated IDs and the first token's top logits.
type Expected = ([u32; 6], [(u32, f64); 5]);

#[test]
fn matches_llama_cpp_for_every_layout_and_execution_mode() {
    // llama.cpp's F32 logits, computed with GELU itself instead of its
    // 16-bit table, for the same files and prompt.
    let cases: [(&str, Expected); 4] = [
        (
            "dense",
            (
                [0, 0, 3, 0, 0, 3],
                [
                    (0, 0.680_157_8),
                    (5, 0.516_145_0),
                    (2, 0.303_220_5),
                    (4, 0.264_150_8),
                    (1, 0.262_757_4),
                ],
            ),
        ),
        (
            "scalar",
            (
                [5, 7, 5, 5, 7, 7],
                [
                    (5, 0.684_088_6),
                    (4, 0.498_202_7),
                    (6, 0.163_521_3),
                    (2, -0.035_575_0),
                    (3, -0.156_494_3),
                ],
            ),
        ),
        (
            "fused",
            (
                [6, 6, 7, 7, 7, 7],
                [
                    (6, 0.414_382_5),
                    (5, 0.366_831_5),
                    (2, 0.157_151_7),
                    (1, 0.092_412_5),
                    (7, 0.061_708_1),
                ],
            ),
        ),
        (
            "split",
            (
                [1, 1, 6, 1, 0, 0],
                [
                    (1, 0.421_034_7),
                    (4, 0.113_223_0),
                    (5, -0.024_175_6),
                    (6, -0.078_079_4),
                    (2, -0.119_596_5),
                ],
            ),
        ),
    ];
    for (case, (ids, expected)) in cases {
        for options in [
            &[][..],
            &["--prefill-batch", "1"],
            &["--prefill-batch", "5", "--threads", "3"],
            &["--q8", "--threads", "2", "--cache", "1MiB"],
            &["--cache", "1MiB", "--cache-policy", "pinned"],
        ] {
            let options = [&["--max-tokens", "6"], options].concat();
            let out = run(case, PROMPT, &options, true);
            assert!(
                out.contains(&format!("Generated IDs {ids:?}")),
                "{case} {out}"
            );
            let top = out.split("top logits [").nth(1).unwrap();
            let top = top.split(']').next().unwrap().replace(['(', ')'], "");
            let top: Vec<f64> = top.split(", ").map(|v| v.parse().unwrap()).collect();
            for (got, (id, logit)) in top.chunks(2).zip(expected) {
                assert!(
                    got[0] == f64::from(id) && (got[1] - logit).abs() < 1e-4,
                    "{case} {out}"
                );
            }
        }
    }
}

#[test]
fn reads_text_with_the_gemma_tokenizer() {
    let out = run(
        "text",
        ["--prompt", "b a\n\nè"],
        &["--max-tokens", "1"],
        true,
    );
    assert!(out.contains("Prompt IDs [1, 3, 5, 6, 7]"), "{out}");
}

#[test]
fn rejects_unsupported_variants_and_broken_settings() {
    for (case, expected) in [
        ("window", "Gemma 4 attention settings"),
        ("pattern", "Gemma 4 attention settings"),
        ("shared", "shared KV layers or per-layer embeddings"),
    ] {
        let out = run(case, ["--ids", "1"], &["--max-tokens", "1"], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

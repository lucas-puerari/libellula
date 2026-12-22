mod support;

use std::process::Command;

const PROMPT: [&str; 2] = ["--ids", "1,2,3,4,5,6,7,0,1,3,5,7"];

fn run(case: &str, prompt: [&str; 2], options: &[&str], success: bool) -> String {
    let file = support::model(&format!("glm4moe:{case}"));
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
fn matches_llama_cpp_with_and_without_query_and_key_norms() {
    // llama.cpp's F32 logits for the same files and prompt.
    let cases: [(&str, Expected); 2] = [
        (
            "plain",
            (
                [3, 3, 3, 3, 3, 3],
                [
                    (3, 2.248_149_9),
                    (6, 0.876_153_2),
                    (0, 0.303_852_6),
                    (5, 0.001_815_9),
                    (1, -0.294_730_6),
                ],
            ),
        ),
        (
            "norms",
            (
                [3, 3, 5, 5, 5, 5],
                [
                    (3, 2.383_250_5),
                    (6, 1.913_524_0),
                    (5, 1.474_463_7),
                    (1, 1.451_179_3),
                    (0, 0.732_632_1),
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
fn reads_text_with_the_glm4_tokenizer() {
    let out = run(
        "text",
        ["--prompt", "ab 12112"],
        &["--max-tokens", "1"],
        true,
    );
    assert!(out.contains("Prompt IDs [2, 3, 7, 6]"), "{out}");
}

#[test]
fn rejects_other_routing_rotation_and_feed_forward_settings() {
    for case in [
        "gating", "sum", "groups", "scale", "sections", "lead", "hidden", "shared",
    ] {
        let out = run(case, ["--ids", "1"], &["--max-tokens", "1"], false);
        let expected = "GLM-4.5 routing, rotation or feed-forward settings";
        assert!(out.contains(expected), "{case} {out}");
    }
}

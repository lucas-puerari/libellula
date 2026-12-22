mod support;

use std::process::Command;

fn run(case: &str, prompt: [&str; 2], options: &[&str], success: bool) -> String {
    let file = support::model(&format!("muse-glimmer:{case}"));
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

#[test]
fn matches_llama_cpp_beyond_the_sliding_window() {
    // llama.cpp's F32 logits for the same file and prompt.
    let expected = [
        (0, 0.925_314_7),
        (7, 0.716_948_9),
        (2, 0.239_697_5),
        (4, 0.056_717_1),
        (6, -0.164_328_3),
    ];
    for options in [
        &[][..],
        &["--prefill-batch", "5", "--threads", "3"],
        &["--q8", "--threads", "2", "--cache", "1MiB"],
    ] {
        let ids = ["--ids", "1,2,3,4,5,6,7,0,1,3,5,7"];
        let out = run(
            "valid",
            ids,
            &[&["--max-tokens", "6"], options].concat(),
            true,
        );
        assert!(out.contains("Generated IDs [0, 7, 1, 0, 5, 1]"), "{out}");
        let top = out.split("top logits [").nth(1).unwrap();
        let top = top.split(']').next().unwrap().replace(['(', ')'], "");
        let top: Vec<f64> = top.split(", ").map(|v| v.parse().unwrap()).collect();
        for (got, (id, logit)) in top.chunks(2).zip(expected) {
            assert!(
                got[0] == f64::from(id) && (got[1] - logit).abs() < 1e-4,
                "{out}"
            );
        }
    }
}

#[test]
fn reads_text_with_the_gpt4o_tokenizer() {
    let out = run("text", ["--prompt", "ab 12"], &["--max-tokens", "1"], true);
    assert!(out.contains("Prompt IDs [2, 6, 5]"), "{out}");
}

#[test]
fn rejects_broken_window_and_logit_settings() {
    for (case, expected) in [
        ("window", "sliding window settings"),
        ("pattern", "sliding window settings"),
        ("cap", "unsupported decoder dimensions"),
        ("scale", "unsupported decoder dimensions"),
    ] {
        let out = run(case, ["--ids", "1"], &["--max-tokens", "1"], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

mod support;

use std::process::Command;

const PROMPT: [&str; 2] = ["--ids", "1,2,3,4,5,6,7,0,1,3,5,7"];

fn run(case: &str, prompt: [&str; 2], options: &[&str], success: bool) -> String {
    let file = support::model(&format!("qwen4exp:{case}"));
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
fn matches_llama_cpp_in_every_execution_mode() {
    // llama.cpp's F32 logits for the same file and prompt.
    let expected = [
        (5, 1.434_417_8),
        (2, 0.932_078_8),
        (7, 0.296_802_8),
        (6, 0.075_898_4),
        (1, 0.054_026_9),
    ];
    for options in [
        &[][..],
        &["--prefill-batch", "1"],
        &["--prefill-batch", "5", "--threads", "3"],
        &["--q8", "--threads", "2", "--cache", "1MiB"],
        &["--cache", "1MiB", "--cache-policy", "pinned"],
    ] {
        let options = [&["--max-tokens", "6"], options].concat();
        let out = run("valid", PROMPT, &options, true);
        // The fourth token ends the n-gram context of the ones after it.
        assert!(out.contains("Generated IDs [5, 6, 6, 4, 0, 1]"), "{out}");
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
fn reads_text_with_the_qwen4_tokenizer() {
    let out = run("text", ["--prompt", "ab 12"], &["--max-tokens", "1"], true);
    assert!(out.contains("Prompt IDs [2, 6, 3, 4]"), "{out}");
}

#[test]
fn refuses_lengths_where_sparse_attention_would_drop_positions() {
    run("valid", PROMPT, &["--max-tokens", "21"], true);
    let out = run("valid", PROMPT, &["--max-tokens", "22"], false);
    assert!(out.contains("exceed 32 positions"), "{out}");
}

#[test]
fn rejects_broken_hybrid_settings() {
    for (case, expected) in [
        ("ssm.conv_kernel", "decoder settings: ssm.conv_kernel"),
        ("ple.eos_token_id", "decoder settings: ple.eos_token_id"),
        (
            "attention.recurrent_layers",
            "decoder settings: attention.recurrent_layers",
        ),
        ("layers", "only one n-gram embedding layer"),
        ("inner", "invalid hybrid decoder settings"),
        ("table", "exceed the embedding table"),
        ("missing", "missing tensor per_layer_token_embd.weight"),
    ] {
        let out = run(case, PROMPT, &["--max-tokens", "1"], false);
        assert!(out.contains(expected), "{case} {out}");
    }
}

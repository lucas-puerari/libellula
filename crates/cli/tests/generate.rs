mod support;

use std::process::Command;
use support::model;

fn run(case: &str, args: &[&str], success: bool) -> String {
    invoke(&["generate"], case, args, success)
}

fn invoke(command: &[&str], case: &str, args: &[&str], success: bool) -> String {
    let file = model(case);
    let out = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .args(command)
        .arg(file.path())
        .args(args)
        .output()
        .unwrap();
    let msg = String::from_utf8([out.stdout, out.stderr].concat()).unwrap();
    assert_eq!(out.status.success(), success, "{case} {args:?} {msg}");
    msg
}

#[test]
fn generates_greedily_and_stops_before_decoding_eos() {
    for case in [
        "plain", "q4_0", "q5_0", "q5_1", "q8_0", "q2_k", "q3_k", "q4_k", "q5_k", "q6_k", "yarn",
    ] {
        let msg = run(
            case,
            &[
                "--prompt",
                "a",
                "--max-tokens",
                "5",
                "--memory",
                "8KiB",
                "--adaptive",
            ],
            true,
        );
        assert!(msg.contains("Prompt IDs [0, 0]"));
        assert!(msg.contains("Generated IDs [1, 2, 3]"));
        assert!(msg.contains("Completion \"bc\""));
        assert!(msg.contains("KV cache 96 B"));
    }
}

#[test]
fn cached_prefix_and_feed_forward_change_the_prediction() {
    for (case, input, id) in [
        ("attention", "1", 1),
        ("attention", "0,1", 2),
        ("ffn", "0", 1),
        ("tied", "0", 0),
    ] {
        let msg = run(
            case,
            &["--ids", input, "--max-tokens", "1", "--prefetch"],
            true,
        );
        assert!(msg.contains(&format!("Generated IDs [{id}]")), "{msg}");
    }
}

#[test]
fn rejects_broken_layouts_and_unsupported_architectures() {
    for case in [
        "arch",
        "eps",
        "factor",
        "scaling",
        "pre",
        "embedding",
        "nan",
        "count",
        "shape",
        "missing",
    ] {
        assert!(run(case, &["--prompt", "a"], false).contains("libellula:"));
    }
    // F16 norms are float vectors too.
    run("norm", &["--prompt", "a"], true);
}

#[test]
fn rejects_invalid_commands_and_insufficient_budget() {
    for args in [
        &["--other", "x"][..],
        &["--ids", "xx"],
        &["--ids", "4"],
        &["--ids", "0", "--memory", "2"],
        &["--ids", "0", "--max-tokens", "0"],
        &["--ids", "0", "--max-tokens", "17"],
        &["--ids", "0", "--prefetch", "--adaptive"],
        &["--ids", "0", "--memory"],
        &["--ids", "0", "--max-tokens"],
    ] {
        assert!(run("plain", args, false).contains("libellula:"));
    }
}

#[test]
fn respects_disabled_bos_and_rejects_an_empty_sequence() {
    let output = run("no_bos", &["--prompt", "a", "--max-tokens", "1"], true);
    assert!(output.contains("Prompt IDs [0]"));
    assert!(output.contains("Generated IDs [1]"));
    assert!(run("no_bos", &["--prompt", ""], false).contains("expected valid prompt tokens"));
}

fn csv_fields(output: &str) -> std::collections::HashMap<&str, &str> {
    let mut lines = output.lines();
    let keys: Vec<_> = lines.next().unwrap().split(',').collect();
    let values: Vec<_> = lines.next().unwrap().split(',').collect();
    assert_eq!(keys.len(), values.len());
    assert!(lines.next().is_none());
    let fields = keys
        .iter()
        .copied()
        .zip(values)
        .collect::<std::collections::HashMap<_, _>>();
    assert_eq!(fields.len(), keys.len());
    fields
}

#[test]
fn inference_report_counts_forward_passes_and_includes_cache_and_timing_data() {
    for policy in ["pinned", "lru", "lfu", "adaptive"] {
        let out = invoke(
            &["benchmark", "inference"],
            "plain",
            &[
                "--prompt",
                "a",
                "--max-tokens",
                "5",
                "--threads",
                "2",
                "--memory",
                "64KiB",
                "--cache",
                "16KiB",
                "--cache-policy",
                policy,
                "--adaptive",
                "--csv",
            ],
            true,
        );
        let f = csv_fields(&out);
        let n = |key: &str| f[key].parse::<u128>().unwrap();
        assert_eq!(f["cache_policy"], policy);
        assert_eq!(f["io_policy"], "adaptive");
        assert_eq!(f["prompt_ids"], "0|0");
        assert_eq!(f["ids"], "1|2|3");
        assert_eq!(n("threads"), 2);
        assert_eq!(n("memory_bytes"), 65536);
        assert_eq!(n("cache_bytes"), 16384);
        assert_eq!(n("max_tokens"), 5);
        assert_eq!(n("prompt_tokens"), 2);
        assert_eq!(n("generated_tokens"), 3);
        assert_eq!(n("decode_tokens"), 2);
        assert_eq!(n("forward_passes"), 4);
        assert_eq!(n("kv_bytes"), 96);
        assert_eq!(n("ttft_ns"), n("setup_ns") + n("prefill_ns"));
        assert!(n("elapsed_ns") >= n("ttft_ns") + n("decode_ns"));
        assert_eq!(
            n("projection_overhead_ns"),
            (n("projection_ns") + n("overlap_ns")).saturating_sub(n("read_ns") + n("compute_ns"))
        );
        assert!(n("cache_used") <= n("cache_bytes"));
        assert!(n("cache_used") + n("block_budget") + n("kv_bytes") <= n("memory_bytes"));
        assert!(n("cache_hits") > 0 && n("cache_misses") > 0 && n("cache_bytes_saved") > 0);
        let read_per = f["bytes_per_forward"].parse::<f64>().unwrap();
        assert_eq!(read_per, n("bytes_read") as f64 / 4.0);
        for phase in ["prefill", "decode"] {
            let time = n(&format!("{phase}_ns"));
            let rate = f[format!("{phase}_tokens_s").as_str()]
                .parse::<f64>()
                .unwrap();
            assert!((rate - 2e9 / time as f64).abs() < 1e-5);
        }
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        assert!(n("process_peak_rss_bytes") > 0);
    }
}

#[test]
fn generation_supports_machine_readable_output_and_immediate_eos() {
    let out = run("plain", &["--ids", "2", "--csv"], true);
    let f = csv_fields(&out);
    assert_eq!(f["threads"], "1");
    assert_eq!(f["execution"], "scoped");
    assert_eq!(f["io_policy"], "sequential");
    assert_eq!(f["cache_policy"], "pinned");
    assert_eq!(f["cache_bytes"], "0");
    assert_eq!(f["prompt_ids"], "2");
    assert_eq!(f["ids"], "3");
    assert_eq!(f["forward_passes"], "1");
    assert_eq!(f["decode_tokens"], "0");
    assert_eq!(f["decode_tokens_s"], "0.000000");
}

#[test]
fn inference_benchmark_explains_measurements_for_humans() {
    let out = invoke(
        &["benchmark", "inference"],
        "plain",
        &["--ids", "0", "--prefetch", "--threads", "2"],
        true,
    );
    for marker in [
        "Execution scoped",
        "Prompt IDs [0]",
        "Generated IDs [1, 2, 3]",
        "CPU threads 2",
        "I/O prefetch",
        "peak RSS",
        "TTFT",
        "setup",
        "prefill",
        "Decode",
        "tokens/s",
        "read",
        "compute",
        "overlap",
        "estimated overhead",
        "B per forward",
        "Weight cache pinned",
    ] {
        assert!(out.contains(marker), "{marker} missing from {out}");
    }
}

#[test]
fn rejects_bad_inference_options() {
    for options in [
        &["--threads"][..],
        &["--threads", "0"],
        &["--threads", "65"],
        &["--threads", "-1"],
        &["--cache"],
        &["--cache", "4GB"],
        &["--cache-policy"],
        &["--cache-policy", "fifo"],
        &["--csv", "--csv"],
        &["--adaptive", "--prefetch"],
    ] {
        let args = [&["--ids", "0"][..], options].concat();
        assert!(invoke(&["benchmark", "inference"], "plain", &args, false).contains("libellula:"));
    }
}

#[test]
fn pooled_execution_modes_work_for_text_ids_and_f32_fallback() {
    for (flag, mode) in [("--pool", "pool"), ("--q8", "q8")] {
        let out = run("plain", &["--prompt", "a", "--threads", "2", flag], true);
        assert!(out.contains(&format!("Execution {mode}")));
        assert!(out.contains("Completion \"bc\""));
        for case in ["plain", "q4_0", "q4_k", "q6_k"] {
            let csv = invoke(
                &["benchmark", "inference"],
                case,
                &["--ids", "0", flag, "--threads", "2", "--csv"],
                true,
            );
            let f = csv_fields(&csv);
            assert_eq!(f["execution"], mode);
            assert_eq!(f["ids"], "1|2|3");
        }
    }
}

#[test]
fn rejects_duplicate_or_conflicting_execution_modes() {
    for command in [&["generate"][..], &["benchmark", "inference"]] {
        for (a, b) in [
            ("--pool", "--q8"),
            ("--q8", "--pool"),
            ("--q8", "--q8"),
            ("--pool", "--pool"),
        ] {
            let error = invoke(command, "plain", &["--ids", "0", a, b], false);
            assert!(error.contains("select only one of --pool or --q8"));
        }
    }
}

#[test]
fn prefill_shares_matrix_reads_and_preserves_causal_positions() {
    for case in ["plain", "attention", "tied", "ffn", "q4_k", "q6_k"] {
        for mode in ["--pool", "--q8"] {
            let args = [
                "--ids",
                "0,1,1,0,1",
                mode,
                "--prefetch",
                "--max-tokens",
                "3",
                "--csv",
            ];
            let plain = run(case, &args, true);
            let one = csv_fields(&plain);
            for (requested, actual) in [("2", "2"), ("3", "3"), ("64", "5")] {
                let output = run(
                    case,
                    &[&args[..], &["--prefill-batch", requested]].concat(),
                    true,
                );
                let many = csv_fields(&output);
                assert_eq!(one["ids"], many["ids"]);
                assert_eq!(many["prefill_batch"], actual);
                assert!(
                    many["bytes_read"].parse::<u64>().unwrap() < one["bytes_read"].parse().unwrap()
                );
                assert!(
                    many["block_budget"].parse::<usize>().unwrap()
                        < one["block_budget"].parse().unwrap()
                );
            }
        }
    }
    for value in ["0", "513", "xx"] {
        assert!(
            run("plain", &["--ids", "1", "--prefill-batch", value], false).contains("libellula:")
        );
    }
    assert!(run("plain", &["--ids", "1", "--prefill-batch"], false).contains("missing prefill"));
    assert!(
        run(
            "plain",
            &["--ids", "1,2,1", "--prefill-batch", "3", "--memory", "4KiB"],
            false
        )
        .contains("budget")
    );
    assert!(
        run("plain", &["--ids", "1,2", "--prefill-batch", "2"], true).contains("Execution pool")
    );
}

#[test]
fn text_only_prints_just_the_continuation_for_text_generation() {
    assert_eq!(
        run("plain", &["--prompt", "a", "--text-only"], true),
        "bc\n"
    );
    for args in [
        &["--ids", "1", "--text-only"][..],
        &["--prompt", "a", "--text-only", "--csv"],
        &["--prompt", "a", "--csv", "--text-only"],
        &["--prompt", "a", "--text-only", "--text-only"],
    ] {
        assert!(run("plain", args, false).contains("conflicting"));
    }
    assert!(
        invoke(
            &["benchmark", "inference"],
            "plain",
            &["--prompt", "a", "--text-only"],
            false
        )
        .contains("conflicting")
    );
}

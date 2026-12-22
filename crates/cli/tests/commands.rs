use std::process::Command;

fn run(args: &[&str], success: bool) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_libellula"))
        .args(args)
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert_eq!(
        output.status.success(),
        success,
        "{args:?} {stdout} {stderr}"
    );
    if success { stdout } else { stderr }
}

#[test]
fn describes_commands_and_host() {
    for args in [&[][..], &["--help"], &["-h"]] {
        assert!(run(args, true).contains("libellula benchmark memory"));
    }
    for flag in ["--version", "-V"] {
        assert_eq!(
            run(&[flag], true).trim(),
            concat!("libellula ", env!("CARGO_PKG_VERSION"))
        );
    }
    let report = run(&["inspect", "hardware"], true);
    assert!(report.contains(std::env::consts::ARCH));
    assert!(report.contains("Available CPU threads:"));
    assert!(report.contains("Backend: CPU"));
    assert!(run(&["unknown"], false).contains("Usage:"));
}

#[test]
fn streams_and_checks_a_file_larger_than_the_budget() {
    let result = run(&["benchmark", "memory", "--memory", "1MiB"], true);
    assert!(result.contains("16777216 bytes"));
    assert!(result.contains("Peak tensor payload: 1048576 bytes"));
    assert!(result.contains("Blocks: 17 (up to 251 rows each)"));
    assert!(result.contains("Verified 4096 outputs"));
}

#[test]
fn handles_other_sizes_and_rejects_bad_budgets() {
    let benchmark = |size: &str, success| run(&["benchmark", "memory", "--memory", size], success);
    assert!(benchmark("1GiB", true).contains("Blocks: 1 ("));
    for size in ["24575", "0B", "23KiB"] {
        assert!(benchmark(size, false).contains("at least 24576 bytes"));
    }
    for size in ["MiB", "1MB", "-1", "18446744073709551615GiB"] {
        assert!(benchmark(size, false).contains("libellula:"));
    }
}

#[test]
fn inspects_a_file_and_reports_bad_headers() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("model with spaces.gguf");
    let inspect = |success| run(&["inspect", path.to_str().unwrap()], success);
    assert!(inspect(false).contains("libellula:"));
    std::fs::write(&path, b"wrong").unwrap();
    assert!(inspect(false).contains("GGUF v3"));

    // One f32 vector, 4 elements at absolute offset 64.
    let mut file = b"GGUF\x03\0\0\0".to_vec();
    file.extend(1u64.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.extend(4u64.to_le_bytes());
    file.extend(b"bias");
    file.extend(1u32.to_le_bytes());
    file.extend(4u64.to_le_bytes());
    file.extend(0u32.to_le_bytes());
    file.extend(0u64.to_le_bytes());
    file.resize(80, 0);
    std::fs::write(&path, file).unwrap();
    let output = inspect(true);
    assert!(output.contains("64\t16\tF32\t[4]\t\"bias\""));
}

#[test]
fn report_escapes_control_characters_and_propagates_short_writes() {
    let index = libellula_gguf::Index {
        name: Some("example\nname".into()),
        architecture: Some("llama".into()),
        data_start: 256,
        alignment: 32,
        tensors: vec![libellula_gguf::Tensor {
            name: "weights".into(),
            offset: 256,
            bytes: 64,
            dtype: libellula_gguf::Dtype::F32,
            dimensions: vec![4, 4],
        }],
    };
    let mut report = vec![];
    libellula_cli::write_index(&index, &mut report).unwrap();
    assert!(
        std::str::from_utf8(&report)
            .unwrap()
            .contains("example\\nname")
    );
    for limit in 0..report.len() {
        let mut buffer = vec![0; limit];
        let error = libellula_cli::write_index(&index, &mut buffer.as_mut_slice()).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::WriteZero);
        assert_eq!(buffer, report[..limit]);
    }
}

#[test]
fn measures_all_layouts_on_both_sources_and_exports_every_sample() {
    for source in ["ram", "file"] {
        for (format, stride) in [
            ("f32", 1024),
            ("f16", 512),
            ("bf16", 512),
            ("q4_0", 144),
            ("q5_0", 176),
            ("q5_1", 192),
            ("q8_0", 272),
            ("q5_k", 176),
            ("q2_k", 84),
            ("q3_k", 110),
            ("q4_k", 144),
            ("q6_k", 210),
            ("affine32", 160),
            ("affine64", 144),
            ("affine128", 136),
            ("affine4", 144),
        ] {
            let text = run(
                &[
                    "benchmark",
                    "matvec",
                    "--format",
                    format,
                    "--rows",
                    "17",
                    "--cols",
                    "256",
                    "--memory",
                    "3KiB",
                    "--source",
                    source,
                    "--warmup",
                    "1",
                    "--runs",
                    "5",
                    "--csv",
                ],
                true,
            );
            let mut lines = text.lines();
            let header = lines.next().unwrap();
            let data = lines.next().unwrap();
            assert!(lines.next().is_none());
            let fields: std::collections::HashMap<_, _> =
                header.split(',').zip(data.split(',')).collect();
            let number = |key: &str| fields[key].parse::<usize>().unwrap();
            assert_eq!(fields["format"], format);
            assert_eq!(fields["source"], source);
            assert_eq!(fields["kernel"], "auto");
            assert_eq!(number("weight_bytes"), stride * 17);
            assert_eq!(number("runs"), 5);
            assert_eq!(number("warmup"), 1);
            assert_eq!(
                number("block_rows"),
                ((3072 - 4 * (17 + 256)) / stride).min(17)
            );
            assert!(number("planned_peak_bytes") <= 3072);
            assert_eq!(number("blocks"), 17usize.div_ceil(number("block_rows")));
            let mut samples: Vec<_> = fields["samples_ns"]
                .split('|')
                .map(|s| s.parse::<usize>().unwrap())
                .collect();
            samples.sort_unstable();
            assert_eq!(samples.len(), 5);
            assert_eq!(number("p50_ns"), samples[2]);
            assert_eq!(number("p95_ns"), samples[4]);
            assert!(samples[0] > 0);
        }
    }
}

#[test]
fn explains_benchmark_scope_and_rejects_bad_options() {
    let text = run(
        &[
            "benchmark",
            "matvec",
            "--rows",
            "3",
            "--cols",
            "32",
            "--runs",
            "1",
            "--warmup",
            "0",
        ],
        true,
    );
    for marker in ["3 x 32", "p50", "p95", "GB/s", "GFLOP/s", "RSS", "OS cache"] {
        assert!(text.contains(marker));
    }
    for flags in [
        &["--source", "x"][..],
        &["--format", "invalid"],
        &["--kernel", "invalid"],
        &["--bad", "x"],
        &["--runs"],
        &["--rows", "0"],
        &["--memory", "1"],
        &["--format", "q4_k", "--cols", "32"],
        &["--cols", "16", "--rows", "2", "--runs", "0"],
    ] {
        let args = [&["benchmark", "matvec"][..], flags].concat();
        assert!(run(&args, false).contains("libellula:"));
    }
}

#[test]
fn selects_q4_k_kernel_explicitly() {
    for kernel in ["auto", "scalar"] {
        let text = run(
            &[
                "benchmark",
                "matvec",
                "--format",
                "q4_k",
                "--rows",
                "5",
                "--cols",
                "512",
                "--kernel",
                kernel,
                "--runs",
                "1",
                "--warmup",
                "0",
            ],
            true,
        );
        assert!(text.contains(&format!("kernel {kernel}")));
    }
}

#[test]
fn reports_each_timed_phase_and_distinguishes_prefetch_from_fallback() {
    for (budget, buffers, height) in [("3KiB", "2", "6"), ("2KiB", "2", "3"), ("8KiB", "1", "17")] {
        let text = run(
            &[
                "benchmark",
                "matvec",
                "--prefetch",
                "--memory",
                budget,
                "--rows",
                "17",
                "--cols",
                "256",
                "--format",
                "q4_k",
                "--warmup",
                "2",
                "--runs",
                "4",
                "--csv",
            ],
            true,
        );
        let mut lines = text.lines();
        let fields: std::collections::HashMap<_, _> = lines
            .next()
            .unwrap()
            .split(',')
            .zip(lines.next().unwrap().split(','))
            .collect();
        assert_eq!(fields["prefetch"], "true");
        assert_eq!(fields["buffers"], buffers);
        assert_eq!(fields["block_rows"], height);
        let samples = |name: &str| {
            fields[name]
                .split('|')
                .map(|s| s.parse::<u128>().unwrap())
                .collect::<Vec<_>>()
        };
        let [read, compute, overlap, total] = [
            "read_samples_ns",
            "compute_samples_ns",
            "overlap_samples_ns",
            "samples_ns",
        ]
        .map(samples);
        for (values, name) in [
            (&read, "read_p50_ns"),
            (&compute, "compute_p50_ns"),
            (&overlap, "overlap_p50_ns"),
        ] {
            assert_eq!(values.len(), 4);
            let mut ordered = values.clone();
            ordered.sort_unstable();
            assert_eq!(fields[name], ordered[1].to_string());
        }
        for i in 0..4 {
            assert!(overlap[i] <= read[i].min(compute[i]));
            assert!(read[i] + compute[i] - overlap[i] <= total[i]);
            if buffers == "1" {
                assert_eq!(overlap[i], 0);
            }
        }
    }
}

#[test]
fn adaptive_io_exposes_the_actual_schedule_and_counts_only_measured_runs() {
    let args = [
        "benchmark",
        "matvec",
        "--format",
        "q4_k",
        "--rows",
        "17",
        "--cols",
        "256",
        "--adaptive",
    ];
    assert!(run(&[&args[..], &["--prefetch"]].concat(), false).contains("choose either"));
    let text = run(
        &[
            &args[..],
            &["--memory", "3KiB", "--warmup", "0", "--runs", "1"],
        ]
        .concat(),
        true,
    );
    assert!(text.contains("I/O adaptive | prefetched 0/1"));
    for budget in ["3KiB", "8KiB"] {
        let csv = run(
            &[
                &args[..],
                &["--memory", budget, "--warmup", "2", "--runs", "17", "--csv"],
            ]
            .concat(),
            true,
        );
        let mut lines = csv.lines();
        let fields: std::collections::HashMap<_, _> = lines
            .next()
            .unwrap()
            .split(',')
            .zip(lines.next().unwrap().split(','))
            .collect();
        assert_eq!(fields["io_policy"], "adaptive");
        let buffers: Vec<_> = fields["buffer_samples"].split('|').collect();
        assert_eq!(buffers.len(), 17);
        assert!(buffers.iter().all(|&b| b == "1" || b == "2"));
        let ahead = buffers.iter().filter(|&&b| b == "2").count();
        assert_eq!(fields["prefetch_runs"], ahead.to_string());
        if budget == "8KiB" {
            assert_eq!(ahead, 0);
        }
    }
}

#[cfg(unix)]
#[test]
fn model_paths_need_not_be_utf8_but_other_arguments_must_be() {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    let invalid = OsStr::from_bytes(b"model-\xff.gguf");
    let libellula = env!("CARGO_BIN_EXE_libellula");
    for (args, message) in [
        (vec![OsStr::new("inspect"), invalid], "libellula: "),
        (
            vec![
                OsStr::new("generate"),
                invalid,
                OsStr::new("--ids"),
                OsStr::new("1"),
            ],
            "libellula: ",
        ),
        (
            vec![
                OsStr::new("generate"),
                OsStr::new("m.gguf"),
                OsStr::new("--prompt"),
                invalid,
            ],
            "libellula: arguments other than the model path must be UTF-8",
        ),
    ] {
        let output = Command::new(libellula).args(&args).output().unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        // A refused argument is an ordinary error, not a panic (exit code 101).
        assert_eq!(output.status.code(), Some(1), "{args:?} {stderr}");
        assert!(stderr.starts_with(message), "{args:?} {stderr}");
        assert!(!stderr.contains("panicked"), "{stderr}");
    }
}

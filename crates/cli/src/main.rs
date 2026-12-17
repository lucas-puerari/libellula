//! Libellula command-line experiments.

mod benchmark;
mod generate;
mod matvec;

use std::{
    env,
    error::Error,
    ffi::OsString,
    fs::File,
    io::{self, BufReader},
    path::Path,
    process::ExitCode,
    thread,
};

const HELP: &str = "Libellula

Usage:
  libellula --version
  libellula generate <model.gguf|safetensors-dir|onnx-dir> (--prompt TEXT [--text-only] | --ids ID,ID,...)
  libellula benchmark inference <model.gguf|safetensors-dir|onnx-dir> (--prompt TEXT | --ids ID,ID,...)
    Options for generate and benchmark inference
      [--max-tokens N] [--memory SIZE] [--threads 1..64] [--prefetch|--adaptive]
      [--cache SIZE] [--cache-policy pinned|lru|lfu|adaptive] [--pool|--q8] [--prefill-batch 1..512] [--csv]
    Execution defaults to scoped workers with F32 activations.
      --pool  Reuse workers with F32 activations.
      --q8    Reuse workers with Q8_K activations for Q4_K and Q6_K weights.
              Other weight formats keep F32 activations.

  libellula inspect hardware
  libellula inspect <model.gguf>
  libellula benchmark matvec [--format f32|f16|bf16|q4_0|q4_k|q6_k|affine32|affine64|affine128|affine4]
      [--rows N] [--cols N] [--memory SIZE] [--source file|ram]
      [--kernel auto|scalar] [--prefetch|--adaptive] [--warmup N] [--runs N] [--csv]
  libellula benchmark memory --memory <bytes|KiB|MiB|GiB>

Example: libellula benchmark memory --memory 1MiB";

fn main() -> ExitCode {
    let args: Vec<OsString> = env::args_os().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("libellula: {error}");
            ExitCode::FAILURE
        }
    }
}

/// A model path may be any OS string, so paths that are not UTF-8 open
/// as given. Every other argument must be UTF-8.
fn run(raw: &[OsString]) -> Result<(), Box<dyn Error>> {
    let text: Vec<_> = raw.iter().map(|arg| arg.to_string_lossy()).collect();
    let args: Vec<&str> = text.iter().map(AsRef::as_ref).collect();
    let path = match args.as_slice() {
        ["generate" | "inspect", ..] => 1,
        ["benchmark", "inference", ..] => 2,
        _ => usize::MAX,
    };
    if (0..raw.len()).any(|i| i != path && raw[i].to_str().is_none()) {
        return Err("arguments other than the model path must be UTF-8".into());
    }
    match args.as_slice() {
        ["--version" | "-V"] => println!("libellula {}", env!("CARGO_PKG_VERSION")),
        [] | ["--help" | "-h"] => println!("{HELP}"),
        ["generate", _, kind, value, options @ ..] => {
            generate::run(Path::new(&raw[1]), kind, value, options, false)?
        }
        ["benchmark", "inference", _, kind, value, options @ ..] => {
            generate::run(Path::new(&raw[2]), kind, value, options, true)?
        }
        ["inspect", "hardware"] => {
            println!("Host: {} ({})", env::consts::OS, env::consts::ARCH);
            println!(
                "Available CPU threads: {}",
                thread::available_parallelism()?
            );
            println!("Backend: CPU");
        }
        ["inspect", _] => {
            let mut source = BufReader::new(File::open(&raw[1])?);
            let index = libellula_gguf::Index::read(&mut source)?;
            libellula_cli::write_index(&index, &mut io::stdout().lock())?;
        }
        ["benchmark", "matvec", options @ ..] => matvec::run(options)?,
        ["benchmark", "memory", "--memory", value] => benchmark::run(parse_bytes(value)?)?,
        _ => return Err(format!("invalid arguments\n\n{HELP}").into()),
    }
    Ok(())
}

fn parse_bytes(value: &str) -> Result<usize, &'static str> {
    let end = value.bytes().take_while(u8::is_ascii_digit).count();
    let (number, unit) = value.split_at(end);
    let factor = match unit {
        "" | "B" => 1,
        "KiB" => 1 << 10,
        "MiB" => 1 << 20,
        "GiB" => 1 << 30,
        _ => return Err("expected bytes or a KiB, MiB or GiB suffix"),
    };
    number
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(factor))
        .ok_or("invalid or overflowing memory size")
}

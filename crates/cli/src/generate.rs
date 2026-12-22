use crate::parse_bytes;
use libellula_cpu::IoPolicy;
use libellula_inference::{
    CachePolicy, Execution, Generation, Options, Prompt, generate, has_experts,
};
use std::error::Error;
use std::path::Path;
use std::time::{Duration, Instant};

pub fn run(
    path: &Path,
    kind: &str,
    value: &str,
    args: &[&str],
    benchmark: bool,
) -> Result<(), Box<dyn Error>> {
    let ids;
    let prompt = match kind {
        "--prompt" => Prompt::Text(value),
        "--ids" => {
            ids = value
                .split(',')
                .map(str::parse)
                .collect::<Result<Vec<u32>, _>>()?;
            Prompt::Ids(&ids)
        }
        _ => return Err("expected --prompt TEXT or --ids ID,ID,...".into()),
    };
    let mut options = Options::default();
    let mut policy = None;
    let mut limit = 8;
    let mut batch = None;
    let mut csv = false;
    let mut text_only = false;
    let mut args = args.iter().copied();
    while let Some(flag) = args.next() {
        match flag {
            "--max-tokens" => limit = args.next().ok_or("missing token limit")?.parse()?,
            "--memory" => options.memory = parse_bytes(args.next().ok_or("missing budget")?)?,
            "--prefill-batch" if batch.is_none() => {
                batch = Some(
                    args.next()
                        .ok_or("missing prefill batch")?
                        .parse::<usize>()?,
                );
            }
            "--threads" => {
                options.threads = args.next().ok_or("missing thread count")?.parse()?;
                if !(1..=64).contains(&options.threads) {
                    return Err("expected --threads in 1..=64".into());
                }
            }
            "--cache" => {
                options.cache_bytes = parse_bytes(args.next().ok_or("missing cache size")?)?
            }
            "--cache-policy" => {
                policy = match args.next() {
                    Some("pinned") => Some(CachePolicy::Pinned),
                    Some("lru") => Some(CachePolicy::Lru),
                    Some("lfu") => Some(CachePolicy::Lfu),
                    Some("adaptive") => Some(CachePolicy::Adaptive),
                    _ => return Err("expected --cache-policy pinned, lru, lfu or adaptive".into()),
                };
            }
            "--adaptive" if options.io == IoPolicy::Sequential => options.io = IoPolicy::Adaptive,
            "--prefetch" if options.io == IoPolicy::Sequential => options.io = IoPolicy::Prefetch,
            "--pool" if options.execution == Execution::Scoped => {
                options.execution = Execution::Pool;
            }
            "--q8" if options.execution == Execution::Scoped => options.execution = Execution::Q8,
            "--pool" | "--q8" => return Err("select only one of --pool or --q8".into()),
            "--csv" if !csv && !text_only => csv = true,
            "--text-only" if !benchmark && !csv && !text_only && kind == "--prompt" => {
                text_only = true;
            }
            _ => return Err(format!("invalid or conflicting generation option {flag}").into()),
        }
    }

    let start = Instant::now();
    // A pinned cache keeps whichever experts the first tokens used, and one
    // that always admits never hits when a token needs more than it holds.
    // Short prompt chunks reread most experts. Explicit options always win.
    if (policy.is_none() || batch.is_none()) && has_experts(path) {
        policy.get_or_insert(CachePolicy::Adaptive);
        batch.get_or_insert(libellula_cpu::MAX_BATCH);
    }
    options.cache_policy = policy.unwrap_or(CachePolicy::Pinned);
    options.prefill_batch = batch.unwrap_or(1);
    // Prompt batches run on the pool.
    let mode = match options.execution {
        Execution::Q8 => "q8",
        Execution::Scoped if options.prefill_batch == 1 => "scoped",
        Execution::Scoped | Execution::Pool => "pool",
    };
    let result = generate(path, prompt, limit, options)?;
    let elapsed = start.elapsed();
    if text_only {
        println!(
            "{}",
            result.text.as_deref().expect("text prompt was tokenized")
        );
        return Ok(());
    }
    if !csv {
        println!(
            "Execution {mode} | prefill batch {}",
            result.stats.prefill_batch
        );
        println!("Prompt IDs {:?}", result.prompt_ids);
        println!("Generated IDs {:?}", result.ids);
        println!("Winning logits {:?}", result.logits);
        println!("First-token top logits {:?}", result.first_top);
        println!(
            "KV cache {} B | weight buffer budget {} B | elapsed {:.3} s",
            result.kv_bytes,
            result.block_budget,
            elapsed.as_secs_f64()
        );
        if let Some(text) = &result.text {
            println!("Completion {text:?}");
        }
    }
    if benchmark || csv {
        report(&result, options, limit, elapsed, csv, mode);
    }
    Ok(())
}

fn token_list(ids: &[u32]) -> String {
    ids.iter().map(u32::to_string).collect::<Vec<_>>().join("|")
}

fn rate(count: usize, duration: Duration) -> f64 {
    if count == 0 || duration.is_zero() {
        return 0.0;
    }
    count as f64 / duration.as_secs_f64()
}

fn report(
    result: &Generation,
    options: Options,
    limit: usize,
    elapsed: Duration,
    csv: bool,
    mode: &str,
) {
    let rss = libellula_bench::peak_rss_bytes().map_or_else(String::new, |v| v.to_string());
    let io = format!("{:?}", options.io).to_ascii_lowercase();
    let policy = format!("{:?}", options.cache_policy).to_ascii_lowercase();
    let s = &result.stats;
    let ttft = s.setup + s.prefill;
    let prompt = result.prompt_ids.len();
    let generated = result.ids.len();
    // The last prompt step predicts the first output, including immediate EOS.
    let decode = generated.saturating_sub(1);
    let forwards = prompt + decode;
    let prefill_rate = rate(prompt, s.prefill);
    let decode_rate = rate(decode, s.decode);
    let bytes_per_forward = s.bytes_read as f64 / forwards as f64;
    let overhead = (s.projection + s.overlap).saturating_sub(s.read + s.compute);
    if csv {
        let fields = [
            ("threads", options.threads.to_string()),
            ("memory_bytes", options.memory.to_string()),
            ("io_policy", io),
            ("cache_policy", policy),
            ("cache_bytes", options.cache_bytes.to_string()),
            ("max_tokens", limit.to_string()),
            ("prompt_ids", token_list(&result.prompt_ids)),
            ("ids", token_list(&result.ids)),
            ("prompt_tokens", prompt.to_string()),
            ("generated_tokens", generated.to_string()),
            ("decode_tokens", decode.to_string()),
            ("forward_passes", forwards.to_string()),
            ("elapsed_ns", elapsed.as_nanos().to_string()),
            ("setup_ns", s.setup.as_nanos().to_string()),
            ("ttft_ns", ttft.as_nanos().to_string()),
            ("prefill_ns", s.prefill.as_nanos().to_string()),
            ("decode_ns", s.decode.as_nanos().to_string()),
            ("prefill_tokens_s", format!("{prefill_rate:.6}")),
            ("decode_tokens_s", format!("{decode_rate:.6}")),
            ("read_ns", s.read.as_nanos().to_string()),
            ("compute_ns", s.compute.as_nanos().to_string()),
            ("overlap_ns", s.overlap.as_nanos().to_string()),
            ("projection_ns", s.projection.as_nanos().to_string()),
            ("projection_overhead_ns", overhead.as_nanos().to_string()),
            ("bytes_read", s.bytes_read.to_string()),
            ("bytes_per_forward", format!("{bytes_per_forward:.6}")),
            ("cache_hits", s.cache_hits.to_string()),
            ("cache_misses", s.cache_misses.to_string()),
            ("cache_used", s.cache_used.to_string()),
            ("cache_bytes_saved", s.cache_bytes_saved.to_string()),
            ("kv_bytes", result.kv_bytes.to_string()),
            ("block_budget", result.block_budget.to_string()),
            ("process_peak_rss_bytes", rss),
            ("execution", mode.to_owned()),
            ("prefill_batch", s.prefill_batch.to_string()),
        ];
        println!(
            "{}",
            fields
                .iter()
                .map(|(key, _)| *key)
                .collect::<Vec<_>>()
                .join(",")
        );
        println!("{}", fields.map(|(_, v)| v).join(","));
        return;
    }
    let ms = |duration: Duration| duration.as_secs_f64() * 1e3;
    println!(
        "CPU threads {} | I/O {io} | tensor budget {} B | peak RSS {rss} B",
        options.threads, options.memory
    );
    println!(
        "TTFT {:.3} ms | setup {:.3} ms | prefill {:.3} ms ({prompt} tokens, {prefill_rate:.2} tokens/s)",
        ms(ttft),
        ms(s.setup),
        ms(s.prefill)
    );
    println!(
        "Decode {:.3} ms ({decode} tokens, {decode_rate:.2} tokens/s) | {generated} generated tokens",
        ms(s.decode)
    );
    println!(
        "Projections {:.3} ms | read {:.3} ms | compute {:.3} ms | overlap {:.3} ms | estimated overhead {:.3} ms",
        ms(s.projection),
        ms(s.read),
        ms(s.compute),
        ms(s.overlap),
        ms(overhead)
    );
    println!(
        "{} B read | {forwards} forward passes | {bytes_per_forward:.1} B per forward",
        s.bytes_read
    );
    println!(
        "Weight cache {policy} | {} / {} B | {} hits | {} misses | {} B saved",
        s.cache_used, options.cache_bytes, s.cache_hits, s.cache_misses, s.cache_bytes_saved
    );
}

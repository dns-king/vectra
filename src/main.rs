use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand};
use serde::Serialize;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
use vectra::{EmbeddingRuntime, RuntimeConfig, fingerprint::sha256_file};

#[derive(Parser)]
struct Cli {
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,
    #[arg(long, global = true)]
    offline: bool,
    #[arg(long, global = true, default_value = vectra::MODEL_REVISION)]
    revision: String,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Embed {
        #[arg(long, conflicts_with = "input_file")]
        text: Option<String>,
        #[arg(long)]
        input_file: Option<PathBuf>,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long, default_value_t = 8)]
        batch_size: usize,
    },
    Bench {
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long, default_value = "1,2,4,8", value_delimiter = ',')]
        batch_sizes: Vec<usize>,
        #[arg(long, default_value_t = 5)]
        warmup: usize,
        #[arg(long, default_value_t = 20)]
        iterations: usize,
        #[arg(long, default_value_t = 3)]
        trials: usize,
        #[arg(long)]
        output: Option<PathBuf>,
    },
}
#[derive(Serialize)]
struct Record<'a> {
    text: &'a str,
    embedding: &'a [f32],
}
#[derive(Serialize)]
struct BenchRecord {
    model: vectra::ModelMetadata,
    batch_size: usize,
    configuration_order: Vec<usize>,
    configuration_position: usize,
    dataset_sha256: String,
    input_sequence_lengths: Vec<usize>,
    load_ms: f64,
    warmup_iterations: usize,
    minimum_measured_batches_per_trial: usize,
    trial_count: usize,
    trials: Vec<TrialRecord>,
    average_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    average_document_latency_ms: f64,
    documents_per_second: f64,
    tokens_per_second: f64,
    total_measured_documents: usize,
    total_measured_tokens: usize,
    throughput_min_documents_per_second: f64,
    throughput_max_documents_per_second: f64,
    build_profile: &'static str,
    logical_processors: usize,
    cpu_model: Option<String>,
    ram_bytes: Option<u64>,
    operating_system: &'static str,
    architecture: &'static str,
    rustc_version: Option<String>,
}
#[derive(Serialize)]
struct TrialRecord {
    trial: usize,
    latencies_ms: Vec<f64>,
    elapsed_ms: f64,
    average_ms: f64,
    p50_ms: f64,
    p95_ms: f64,
    documents_per_second: f64,
    tokens_per_second: f64,
}
fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() as f64 * p).ceil() as usize).saturating_sub(1)]
}
fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?.trim().to_string();
    if text.is_empty() { None } else { Some(text) }
}
fn lines(path: &PathBuf) -> Result<Vec<String>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let lines: Vec<String> = BufReader::new(file)
        .lines()
        .collect::<std::io::Result<_>>()?;
    ensure!(!lines.is_empty(), "input file is empty");
    ensure!(
        lines.iter().all(|s| !s.trim().is_empty()),
        "input file contains an empty line"
    );
    Ok(lines)
}
fn output(path: Option<PathBuf>) -> Result<Box<dyn Write>> {
    Ok(match path {
        Some(p) => Box::new(BufWriter::new(File::create(p)?)),
        None => Box::new(std::io::stdout().lock()),
    })
}
fn main() -> Result<()> {
    let cli = Cli::parse();
    let config = RuntimeConfig {
        model_dir: cli.model_dir,
        offline: cli.offline,
        revision: cli.revision,
    };
    match cli.command {
        Command::Embed {
            text,
            input_file,
            output: out,
            batch_size,
        } => {
            ensure!(batch_size > 0, "batch size must be positive");
            ensure!(
                text.is_some() || input_file.is_some(),
                "provide --text or --input-file"
            );
            let texts = match (text, input_file) {
                (Some(t), _) => vec![t],
                (_, Some(p)) => lines(&p)?,
                _ => unreachable!(),
            };
            let runtime = EmbeddingRuntime::load(config)?;
            let mut writer = output(out)?;
            for chunk in texts.chunks(batch_size) {
                let embeddings = runtime.embed_batch(chunk)?;
                for (text, embedding) in chunk.iter().zip(&embeddings) {
                    serde_json::to_writer(
                        &mut writer,
                        &Record {
                            text,
                            embedding: &embedding.values,
                        },
                    )?;
                    writeln!(writer)?;
                }
            }
        }
        Command::Bench {
            input_file,
            batch_sizes,
            warmup,
            iterations,
            trials,
            output: out,
        } => {
            ensure!(
                iterations > 0 && trials > 0,
                "iteration counts must be positive"
            );
            ensure!(
                !batch_sizes.is_empty() && batch_sizes.iter().all(|&n| n > 0),
                "batch sizes must be positive"
            );
            let dataset_sha256 = sha256_file(&input_file)?;
            let texts = lines(&input_file)?;
            let start = Instant::now();
            let runtime = EmbeddingRuntime::load(config)?;
            let load_ms = start.elapsed().as_secs_f64() * 1000.0;
            let maximum_batch = *batch_sizes.iter().max().context("no batch sizes")?;
            let repetitions = (maximum_batch * iterations).div_ceil(texts.len()).max(1);
            let workload: Vec<String> = texts
                .iter()
                .cycle()
                .take(repetitions * texts.len())
                .cloned()
                .collect();
            let lengths = runtime.token_lengths(&workload)?;
            let cpu_model = command_output(
                "powershell",
                &[
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name",
                ],
            );
            let ram_bytes = command_output(
                "powershell",
                &[
                    "-NoProfile",
                    "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
                ],
            )
            .and_then(|s| s.parse().ok());
            let rustc_version = command_output("rustc", &["--version"]);
            let mut writer = output(out)?;
            for (position, &size) in batch_sizes.iter().enumerate() {
                for i in 0..warmup {
                    let start = (i * size) % workload.len();
                    let batch: Vec<String> = (0..size)
                        .map(|j| workload[(start + j) % workload.len()].clone())
                        .collect();
                    runtime.embed_batch(&batch)?;
                }
                let mut trial_records = Vec::with_capacity(trials);
                let mut all_latencies = Vec::new();
                for trial in 0..trials {
                    let mut latencies = Vec::with_capacity(workload.len().div_ceil(size));
                    let trial_start = Instant::now();
                    for chunk in workload.chunks(size) {
                        let batch_start = Instant::now();
                        runtime.embed_batch(chunk)?;
                        latencies.push(batch_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    let elapsed_ms = trial_start.elapsed().as_secs_f64() * 1000.0;
                    let mut sorted = latencies.clone();
                    sorted.sort_by(f64::total_cmp);
                    let token_count: usize = lengths.iter().sum();
                    trial_records.push(TrialRecord {
                        trial: trial + 1,
                        average_ms: latencies.iter().sum::<f64>() / latencies.len() as f64,
                        p50_ms: percentile(&sorted, 0.5),
                        p95_ms: percentile(&sorted, 0.95),
                        documents_per_second: workload.len() as f64 * 1000.0 / elapsed_ms,
                        tokens_per_second: token_count as f64 * 1000.0 / elapsed_ms,
                        latencies_ms: latencies.clone(),
                        elapsed_ms,
                    });
                    all_latencies.extend(latencies);
                }
                let total_elapsed_ms: f64 = trial_records.iter().map(|r| r.elapsed_ms).sum();
                let total_documents = workload.len() * trials;
                let total_tokens = lengths.iter().sum::<usize>() * trials;
                let mut sorted = all_latencies.clone();
                sorted.sort_by(f64::total_cmp);
                let record = BenchRecord {
                    model: runtime.metadata().clone(),
                    batch_size: size,
                    configuration_order: batch_sizes.clone(),
                    configuration_position: position + 1,
                    input_sequence_lengths: lengths.clone(),
                    dataset_sha256: dataset_sha256.clone(),
                    load_ms,
                    warmup_iterations: warmup,
                    minimum_measured_batches_per_trial: iterations,
                    trial_count: trials,
                    average_ms: all_latencies.iter().sum::<f64>() / all_latencies.len() as f64,
                    p50_ms: percentile(&sorted, 0.5),
                    p95_ms: percentile(&sorted, 0.95),
                    average_document_latency_ms: total_elapsed_ms / total_documents as f64,
                    documents_per_second: total_documents as f64 * 1000.0 / total_elapsed_ms,
                    tokens_per_second: total_tokens as f64 * 1000.0 / total_elapsed_ms,
                    total_measured_documents: total_documents,
                    total_measured_tokens: total_tokens,
                    throughput_min_documents_per_second: trial_records
                        .iter()
                        .map(|r| r.documents_per_second)
                        .fold(f64::INFINITY, f64::min),
                    throughput_max_documents_per_second: trial_records
                        .iter()
                        .map(|r| r.documents_per_second)
                        .fold(0.0, f64::max),
                    trials: trial_records,
                    build_profile: if cfg!(debug_assertions) {
                        "debug"
                    } else {
                        "release"
                    },
                    logical_processors: std::thread::available_parallelism()?.get(),
                    cpu_model: cpu_model.clone(),
                    ram_bytes,
                    operating_system: std::env::consts::OS,
                    architecture: std::env::consts::ARCH,
                    rustc_version: rustc_version.clone(),
                };
                serde_json::to_writer(&mut writer, &record)?;
                writeln!(writer)?;
            }
        }
    }
    Ok(())
}

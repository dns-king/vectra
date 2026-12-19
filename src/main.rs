use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
use vectra::{EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig, fingerprint::sha256_file};

#[derive(Clone, Copy, ValueEnum)]
enum CliModel {
    Minilm,
    MultilingualE5Small,
}
impl From<CliModel> for ModelKind {
    fn from(value: CliModel) -> Self {
        match value {
            CliModel::Minilm => Self::MiniLm,
            CliModel::MultilingualE5Small => Self::MultilingualE5Small,
        }
    }
}
#[derive(Clone, Copy, ValueEnum)]
enum CliRole {
    Query,
    Passage,
}
impl From<CliRole> for EmbeddingRole {
    fn from(value: CliRole) -> Self {
        match value {
            CliRole::Query => Self::Query,
            CliRole::Passage => Self::Passage,
        }
    }
}

#[derive(Parser)]
struct Cli {
    #[arg(long, global = true)]
    model_dir: Option<PathBuf>,
    #[arg(long, global = true)]
    offline: bool,
    #[arg(long, global = true)]
    revision: Option<String>,
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    Models {
        #[command(subcommand)]
        command: ModelsCommand,
    },
    Embed {
        #[arg(long, value_enum, default_value_t = CliModel::Minilm)]
        model: CliModel,
        #[arg(long, value_enum, default_value_t = CliRole::Query)]
        role: CliRole,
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
        #[arg(long, value_enum, default_value_t = CliModel::Minilm)]
        model: CliModel,
        #[arg(long, value_enum, default_value_t = CliRole::Query)]
        role: CliRole,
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
#[derive(Subcommand)]
enum ModelsCommand {
    List,
}
#[derive(Serialize)]
struct Record<'a> {
    text: &'a str,
    embedding: &'a [f32],
}
#[derive(Serialize)]
struct BenchRecord {
    model: vectra::ModelMetadata,
    embedding_role: &'static str,
    batch_size: usize,
    configuration_order: Vec<usize>,
    configuration_position: usize,
    dataset_sha256: String,
    input_sequence_lengths: Vec<usize>,
    warmup_start_unix_ms: u64,
    measurement_start_unix_ms: u64,
    measurement_end_unix_ms: u64,
    batch_input_indices: Vec<Vec<usize>>,
    batch_sequence_lengths: Vec<Vec<usize>>,
    batch_padding_ratios: Vec<f64>,
    padding_ratio: f64,
    average_sequence_length: f64,
    minimum_sequence_length: usize,
    maximum_sequence_length: usize,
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
    start_unix_ms: u64,
    end_unix_ms: u64,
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
fn unix_ms() -> Result<u64> {
    Ok(u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_millis(),
    )?)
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
    let config_for = |model: ModelKind| RuntimeConfig {
        model_dir: cli.model_dir.clone(),
        offline: cli.offline,
        revision: cli
            .revision
            .clone()
            .unwrap_or_else(|| model.revision().into()),
    };
    match cli.command {
        Command::Models {
            command: ModelsCommand::List,
        } => {
            let models = [ModelKind::MiniLm, ModelKind::MultilingualE5Small];
            serde_json::to_writer_pretty(std::io::stdout(), &models.map(|m| serde_json::json!({"name":m.name(),"model_id":m.id(),"revision":m.revision(),"architecture":"BertModel","tokenizer":m.tokenizer_type(),"dimension":vectra::DIMENSION,"max_tokens":m.max_tokens()})))?;
            println!();
        }
        Command::Embed {
            model,
            role,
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
            let kind = ModelKind::from(model);
            let runtime = EmbeddingRuntime::load_model(config_for(kind), kind)?;
            let mut writer = output(out)?;
            for chunk in texts.chunks(batch_size) {
                let embeddings = runtime.embed_batch_with_role(chunk, role.into())?;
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
            model,
            role,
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
            let kind = ModelKind::from(model);
            let runtime = EmbeddingRuntime::load_model(config_for(kind), kind)?;
            let load_ms = start.elapsed().as_secs_f64() * 1000.0;
            let maximum_batch = *batch_sizes.iter().max().context("no batch sizes")?;
            let repetitions = (maximum_batch * iterations).div_ceil(texts.len()).max(1);
            let workload: Vec<String> = texts
                .iter()
                .cycle()
                .take(repetitions * texts.len())
                .cloned()
                .collect();
            let lengths = runtime.token_lengths_with_role(&workload, role.into())?;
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
                let batch_input_indices: Vec<Vec<usize>> = (0..workload.len())
                    .collect::<Vec<_>>()
                    .chunks(size)
                    .map(|chunk| chunk.iter().map(|index| index % texts.len()).collect())
                    .collect();
                let batch_sequence_lengths: Vec<Vec<usize>> =
                    lengths.chunks(size).map(<[usize]>::to_vec).collect();
                let batch_padding_ratios: Vec<f64> = batch_sequence_lengths
                    .iter()
                    .map(|batch| {
                        let actual: usize = batch.iter().sum();
                        let padded = batch.iter().max().copied().unwrap_or(0) * batch.len();
                        (padded - actual) as f64 / padded as f64
                    })
                    .collect();
                let actual_tokens: usize = lengths.iter().sum();
                let padded_tokens: usize = batch_sequence_lengths
                    .iter()
                    .map(|batch| batch.iter().max().copied().unwrap_or(0) * batch.len())
                    .sum();
                let warmup_start_unix_ms = unix_ms()?;
                for i in 0..warmup {
                    let start = (i * size) % workload.len();
                    let batch: Vec<String> = (0..size)
                        .map(|j| workload[(start + j) % workload.len()].clone())
                        .collect();
                    runtime.embed_batch_with_role(&batch, role.into())?;
                }
                let mut trial_records = Vec::with_capacity(trials);
                let mut all_latencies = Vec::new();
                let measurement_start_unix_ms = unix_ms()?;
                for trial in 0..trials {
                    let mut latencies = Vec::with_capacity(workload.len().div_ceil(size));
                    let trial_wall_start = unix_ms()?;
                    let trial_start = Instant::now();
                    for chunk in workload.chunks(size) {
                        let batch_start = Instant::now();
                        runtime.embed_batch_with_role(chunk, role.into())?;
                        latencies.push(batch_start.elapsed().as_secs_f64() * 1000.0);
                    }
                    let elapsed_ms = trial_start.elapsed().as_secs_f64() * 1000.0;
                    let trial_wall_end = unix_ms()?;
                    let mut sorted = latencies.clone();
                    sorted.sort_by(f64::total_cmp);
                    let token_count: usize = lengths.iter().sum();
                    trial_records.push(TrialRecord {
                        trial: trial + 1,
                        start_unix_ms: trial_wall_start,
                        end_unix_ms: trial_wall_end,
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
                let measurement_end_unix_ms = unix_ms()?;
                let total_elapsed_ms: f64 = trial_records.iter().map(|r| r.elapsed_ms).sum();
                let total_documents = workload.len() * trials;
                let total_tokens = lengths.iter().sum::<usize>() * trials;
                let mut sorted = all_latencies.clone();
                sorted.sort_by(f64::total_cmp);
                let record = BenchRecord {
                    model: runtime.metadata().clone(),
                    embedding_role: match role {
                        CliRole::Query => "query",
                        CliRole::Passage => "passage",
                    },
                    batch_size: size,
                    configuration_order: batch_sizes.clone(),
                    configuration_position: position + 1,
                    input_sequence_lengths: lengths.clone(),
                    warmup_start_unix_ms,
                    measurement_start_unix_ms,
                    measurement_end_unix_ms,
                    batch_input_indices,
                    batch_sequence_lengths,
                    batch_padding_ratios,
                    padding_ratio: (padded_tokens - actual_tokens) as f64 / padded_tokens as f64,
                    average_sequence_length: actual_tokens as f64 / lengths.len() as f64,
                    minimum_sequence_length: *lengths.iter().min().context("empty lengths")?,
                    maximum_sequence_length: *lengths.iter().max().context("empty lengths")?,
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

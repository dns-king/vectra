use anyhow::{Context, Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use std::{
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
    path::PathBuf,
    time::Instant,
};
use vectra::{
    BackendKind, BatchingConfig, BatchingStrategy, EmbeddingRole, EmbeddingRuntime, ModelKind,
    RuntimeConfig, fingerprint::sha256_file,
};

#[derive(Clone, Copy, ValueEnum)]
enum CliBatchingStrategy {
    Sequential,
    LengthBucketed,
}
impl From<CliBatchingStrategy> for BatchingStrategy {
    fn from(value: CliBatchingStrategy) -> Self {
        match value {
            CliBatchingStrategy::Sequential => Self::Sequential,
            CliBatchingStrategy::LengthBucketed => Self::LengthBucketed,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliBackend {
    Candle,
    ControlledF32,
    ControlledQ8Contraction,
}
impl From<CliBackend> for BackendKind {
    fn from(value: CliBackend) -> Self {
        match value {
            CliBackend::Candle => Self::Candle,
            CliBackend::ControlledF32 => Self::ControlledF32,
            CliBackend::ControlledQ8Contraction => Self::ControlledQ8Contraction,
        }
    }
}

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
        #[arg(long, value_enum, default_value_t = CliBackend::Candle, hide = true)]
        experimental_backend: CliBackend,
        #[arg(long, hide = true)]
        experimental_fused_pooling: bool,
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
        #[arg(long, value_enum, default_value_t = CliBatchingStrategy::Sequential)]
        batching_strategy: CliBatchingStrategy,
        #[arg(long, default_value_t = 64)]
        bucket_window_size: usize,
    },
    Bench {
        #[arg(long)]
        profile_transformer: bool,
        #[arg(long, value_enum, default_value_t = CliBackend::Candle, hide = true)]
        experimental_backend: CliBackend,
        #[arg(long, hide = true)]
        experimental_fused_pooling: bool,
        #[arg(long, value_enum, default_value_t = CliModel::Minilm)]
        model: CliModel,
        #[arg(long, value_enum, default_value_t = CliRole::Query)]
        role: CliRole,
        #[arg(long)]
        input_file: PathBuf,
        #[arg(long, default_value = "1,2,4,8", value_delimiter = ',')]
        batch_sizes: Vec<usize>,
        #[arg(long, value_enum, value_delimiter = ',', default_value = "sequential")]
        batching_strategies: Vec<CliBatchingStrategy>,
        #[arg(long, default_value_t = 64)]
        bucket_window_size: usize,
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
    load_start_unix_ms: u64,
    first_warmup_ms: Option<f64>,
    pooling_kernel: &'static str,
    model: vectra::ModelMetadata,
    embedding_role: &'static str,
    batch_size: usize,
    tokenization_windows_per_trial: usize,
    batching_strategy: BatchingStrategy,
    bucket_window_size: usize,
    strategy_order: Vec<BatchingStrategy>,
    pipeline_stage_ms: StageRecord,
    configuration_order: Vec<usize>,
    configuration_position: usize,
    dataset_sha256: String,
    input_sequence_lengths: Vec<usize>,
    warmup_start_unix_ms: u64,
    measurement_start_unix_ms: u64,
    measurement_end_unix_ms: u64,
    batch_input_indices: Vec<Vec<usize>>,
    batch_sequence_lengths: Vec<Vec<usize>>,
    measured_batch_count_per_trial: usize,
    incomplete_final_batch_size: Option<usize>,
    batch_padding_ratios: Vec<f64>,
    padding_ratio: f64,
    actual_input_tokens_per_trial: usize,
    padded_tokens_per_trial: usize,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    traces: Vec<vectra::backend::Trace>,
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
    pipeline_stage_ms: StageRecord,
}
#[derive(Clone, Copy, Default, Serialize)]
struct StageRecord {
    tokenization: f64,
    planning: f64,
    tensor_construction: f64,
    transformer: f64,
    pooling: f64,
    normalization: f64,
    pooling_normalization: f64,
    output_restoration: f64,
    end_to_end: f64,
}
impl From<&vectra::PipelineProfile> for StageRecord {
    fn from(p: &vectra::PipelineProfile) -> Self {
        Self {
            tokenization: p.tokenization_ms,
            planning: p.planning_ms,
            tensor_construction: p.tensor_construction_ms,
            transformer: p.transformer_ms,
            pooling: p.pooling_ms,
            normalization: p.normalization_ms,
            pooling_normalization: p.pooling_normalization_ms,
            output_restoration: p.output_restoration_ms,
            end_to_end: p.end_to_end_ms,
        }
    }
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
            experimental_backend,
            experimental_fused_pooling,
            model,
            role,
            text,
            input_file,
            output: out,
            batch_size,
            batching_strategy,
            bucket_window_size,
        } => {
            let batching = BatchingConfig {
                strategy: batching_strategy.into(),
                batch_size,
                bucket_window_size,
            };
            batching.validate()?;
            ensure!(
                text.is_some() || input_file.is_some(),
                "provide --text or --input-file"
            );
            let kind = ModelKind::from(model);
            let mut runtime = EmbeddingRuntime::load_with_backend(
                config_for(kind),
                kind,
                experimental_backend.into(),
            )?;
            runtime.set_experimental_fused_pooling(experimental_fused_pooling);
            let mut writer = output(out)?;
            let write_chunk = |chunk: &[String], writer: &mut Box<dyn Write>| -> Result<()> {
                let embeddings = runtime.embed_texts_with_strategy(chunk, role.into(), batching)?;
                for (text, embedding) in chunk.iter().zip(embeddings.iter()) {
                    serde_json::to_writer(
                        &mut *writer,
                        &Record {
                            text,
                            embedding: &embedding.values,
                        },
                    )?;
                    writeln!(writer)?;
                }
                Ok(())
            };
            if let Some(text) = text {
                write_chunk(&[text], &mut writer)?;
            } else if let Some(path) = input_file {
                let file =
                    File::open(&path).with_context(|| format!("opening {}", path.display()))?;
                let window_size = (bucket_window_size / batch_size).max(1) * batch_size;
                let mut chunk = Vec::with_capacity(window_size);
                let limit = chunk.capacity();
                let mut count = 0;
                for line in BufReader::new(file).lines() {
                    let line = line?;
                    ensure!(!line.trim().is_empty(), "input file contains an empty line");
                    chunk.push(line);
                    count += 1;
                    if chunk.len() == limit {
                        write_chunk(&chunk, &mut writer)?;
                        chunk.clear();
                    }
                }
                ensure!(count > 0, "input file is empty");
                if !chunk.is_empty() {
                    write_chunk(&chunk, &mut writer)?;
                }
            }
        }
        Command::Bench {
            profile_transformer,
            experimental_backend,
            experimental_fused_pooling,
            model,
            role,
            input_file,
            batch_sizes,
            batching_strategies,
            bucket_window_size,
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
            ensure!(
                !batching_strategies.is_empty(),
                "at least one batching strategy is required"
            );
            let dataset_sha256 = sha256_file(&input_file)?;
            let texts = lines(&input_file)?;
            let load_start_unix_ms = unix_ms()?;
            let start = Instant::now();
            let kind = ModelKind::from(model);
            let mut runtime = EmbeddingRuntime::load_with_backend(
                config_for(kind),
                kind,
                experimental_backend.into(),
            )?;
            runtime.set_experimental_fused_pooling(experimental_fused_pooling);
            runtime.set_transformer_profiling(profile_transformer)?;
            let load_ms = start.elapsed().as_secs_f64() * 1000.0;
            let maximum_batch = *batch_sizes.iter().max().context("no batch sizes")?;
            let repetitions = (maximum_batch * iterations).div_ceil(texts.len()).max(1);
            let workload: Vec<String> = texts
                .iter()
                .cycle()
                .take(repetitions * texts.len())
                .cloned()
                .collect();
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
            for (position, (strategy, size)) in batching_strategies
                .iter()
                .flat_map(|s| batch_sizes.iter().map(move |n| (*s, *n)))
                .enumerate()
            {
                let batching = BatchingConfig {
                    strategy: strategy.into(),
                    batch_size: size,
                    bucket_window_size,
                };
                batching.validate()?;
                let warmup_start_unix_ms = unix_ms()?;
                let mut first_warmup_ms = None;
                for i in 0..warmup {
                    let start = (i * size) % workload.len();
                    let batch: Vec<String> = (0..size)
                        .map(|j| workload[(start + j) % workload.len()].clone())
                        .collect();
                    let first = Instant::now();
                    runtime.embed_texts_with_strategy(&batch, role.into(), batching)?;
                    if i == 0 {
                        first_warmup_ms = Some(first.elapsed().as_secs_f64() * 1000.);
                    }
                }
                let mut trial_records = Vec::with_capacity(trials);
                let mut all_latencies = Vec::new();
                let mut representative = None;
                let mut stage_totals = StageRecord::default();
                let measurement_start_unix_ms = unix_ms()?;
                for trial in 0..trials {
                    let trial_wall_start = unix_ms()?;
                    let trial_start = Instant::now();
                    let (_, mut profile) =
                        runtime.embed_texts_profiled(&workload, role.into(), batching)?;
                    let elapsed_ms = trial_start.elapsed().as_secs_f64() * 1000.0;
                    let trial_wall_end = unix_ms()?;
                    let latencies = profile.batch_latencies_ms.clone();
                    let mut sorted = latencies.clone();
                    sorted.sort_by(f64::total_cmp);
                    let token_count = profile.actual_tokens;
                    let stages = StageRecord::from(&profile);
                    let traces = std::mem::take(&mut profile.traces);
                    stage_totals.tokenization += stages.tokenization;
                    stage_totals.planning += stages.planning;
                    stage_totals.tensor_construction += stages.tensor_construction;
                    stage_totals.transformer += stages.transformer;
                    stage_totals.pooling_normalization += stages.pooling_normalization;
                    stage_totals.pooling += stages.pooling;
                    stage_totals.normalization += stages.normalization;
                    stage_totals.output_restoration += stages.output_restoration;
                    stage_totals.end_to_end += stages.end_to_end;
                    if representative.is_none() {
                        representative = Some(profile);
                    }
                    trial_records.push(TrialRecord {
                        traces,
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
                        pipeline_stage_ms: stages,
                    });
                    all_latencies.extend(latencies);
                }
                let profile = representative.context("no measured profile")?;
                let lengths = &profile.input_sequence_lengths;
                let batch_input_indices: Vec<Vec<usize>> = profile
                    .batch_input_indices
                    .iter()
                    .map(|batch| batch.iter().map(|index| index % texts.len()).collect())
                    .collect();
                let batch_sequence_lengths = profile.batch_sequence_lengths.clone();
                let batch_padding_ratios: Vec<f64> = batch_sequence_lengths
                    .iter()
                    .map(|batch| {
                        let actual: usize = batch.iter().sum();
                        let padded = batch.iter().max().copied().unwrap_or(0) * batch.len();
                        (padded - actual) as f64 / padded as f64
                    })
                    .collect();
                let actual_tokens = profile.actual_tokens;
                let padded_tokens = profile.padded_tokens;
                let measurement_end_unix_ms = unix_ms()?;
                let total_elapsed_ms: f64 = trial_records.iter().map(|r| r.elapsed_ms).sum();
                let total_documents = workload.len() * trials;
                let total_tokens = actual_tokens * trials;
                let mut sorted = all_latencies.clone();
                sorted.sort_by(f64::total_cmp);
                let record = BenchRecord {
                    load_start_unix_ms,
                    first_warmup_ms,
                    pooling_kernel: if experimental_fused_pooling {
                        "experimental_fused_cpu"
                    } else {
                        "candle_masked_mean"
                    },
                    model: runtime.metadata().clone(),
                    embedding_role: match role {
                        CliRole::Query => "query",
                        CliRole::Passage => "passage",
                    },
                    batch_size: size,
                    tokenization_windows_per_trial: profile.tokenization_windows,
                    batching_strategy: strategy.into(),
                    bucket_window_size,
                    strategy_order: batching_strategies.iter().map(|s| (*s).into()).collect(),
                    pipeline_stage_ms: stage_totals,
                    configuration_order: batch_sizes.clone(),
                    configuration_position: position + 1,
                    input_sequence_lengths: lengths.clone(),
                    warmup_start_unix_ms,
                    measurement_start_unix_ms,
                    measurement_end_unix_ms,
                    batch_input_indices,
                    batch_sequence_lengths,
                    measured_batch_count_per_trial: profile.batch_input_indices.len(),
                    incomplete_final_batch_size: profile
                        .batch_input_indices
                        .last()
                        .and_then(|batch| (batch.len() < size).then_some(batch.len())),
                    batch_padding_ratios,
                    padding_ratio: (padded_tokens - actual_tokens) as f64 / padded_tokens as f64,
                    actual_input_tokens_per_trial: actual_tokens,
                    padded_tokens_per_trial: padded_tokens,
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

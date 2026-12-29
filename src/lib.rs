use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::Config;
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Cache, Repo, RepoType};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizers::{Encoding, Tokenizer, TruncationParams};
pub mod backend;
pub mod cpu;
pub mod fingerprint;
pub mod quantization;
pub use backend::BackendKind;
use backend::BackendModel;
use fingerprint::{ArtifactFingerprints, fingerprint_named_files};

pub const MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";
pub const MODEL_REVISION: &str = "0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8";
pub const PINNED_ARTIFACT_SHA256: &str =
    "4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a";
pub const MAX_TOKENS: usize = 256;
pub const DIMENSION: usize = 384;
pub const E5_MODEL_ID: &str = "intfloat/multilingual-e5-small";
pub const E5_MODEL_REVISION: &str = "614241f622f53c4eeff9890bdc4f31cfecc418b3";
pub const E5_PINNED_ARTIFACT_SHA256: &str =
    "bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133";
pub const E5_MAX_TOKENS: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    MiniLm,
    MultilingualE5Small,
}

impl ModelKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::MiniLm => "minilm",
            Self::MultilingualE5Small => "multilingual-e5-small",
        }
    }
    pub fn id(self) -> &'static str {
        match self {
            Self::MiniLm => MODEL_ID,
            Self::MultilingualE5Small => E5_MODEL_ID,
        }
    }
    pub fn revision(self) -> &'static str {
        match self {
            Self::MiniLm => MODEL_REVISION,
            Self::MultilingualE5Small => E5_MODEL_REVISION,
        }
    }
    pub fn max_tokens(self) -> usize {
        match self {
            Self::MiniLm => MAX_TOKENS,
            Self::MultilingualE5Small => E5_MAX_TOKENS,
        }
    }
    pub fn tokenizer_type(self) -> &'static str {
        match self {
            Self::MiniLm => "WordPiece",
            Self::MultilingualE5Small => "XLMRobertaTokenizer (Unigram)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmbeddingRole {
    Query,
    Passage,
}

impl EmbeddingRole {
    fn prefix(self) -> &'static str {
        match self {
            Self::Query => "query: ",
            Self::Passage => "passage: ",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum BatchingStrategy {
    #[default]
    Sequential,
    LengthBucketed,
}

#[derive(Clone, Copy, Debug)]
pub struct BatchingConfig {
    pub strategy: BatchingStrategy,
    pub batch_size: usize,
    pub bucket_window_size: usize,
}

impl Default for BatchingConfig {
    fn default() -> Self {
        Self {
            strategy: BatchingStrategy::Sequential,
            batch_size: 8,
            bucket_window_size: 64,
        }
    }
}

impl BatchingConfig {
    pub fn validate(self) -> Result<()> {
        ensure!(self.batch_size > 0, "batch size must be positive");
        ensure!(
            self.bucket_window_size > 0,
            "bucket window size must be positive"
        );
        if self.strategy == BatchingStrategy::LengthBucketed {
            ensure!(
                self.bucket_window_size >= self.batch_size,
                "bucket window size must be at least the batch size"
            );
        }
        Ok(())
    }
}

#[derive(Debug, Default, Serialize)]
pub struct PipelineProfile {
    pub traces: Vec<backend::Trace>,
    pub tokenization_windows: usize,
    pub tokenization_ms: f64,
    pub planning_ms: f64,
    pub tensor_construction_ms: f64,
    pub transformer_ms: f64,
    pub pooling_ms: f64,
    pub normalization_ms: f64,
    pub pooling_normalization_ms: f64,
    pub output_restoration_ms: f64,
    pub end_to_end_ms: f64,
    pub batch_latencies_ms: Vec<f64>,
    pub batch_input_indices: Vec<Vec<usize>>,
    pub batch_sequence_lengths: Vec<Vec<usize>>,
    pub input_sequence_lengths: Vec<usize>,
    pub actual_tokens: usize,
    pub padded_tokens: usize,
}

impl PipelineProfile {
    pub fn padding_ratio(&self) -> f64 {
        if self.padded_tokens == 0 {
            0.0
        } else {
            (self.padded_tokens - self.actual_tokens) as f64 / self.padded_tokens as f64
        }
    }
}

struct ScheduledEncoding {
    index: usize,
    effective_len: usize,
    encoding: Encoding,
}

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub model_dir: Option<PathBuf>,
    pub offline: bool,
    pub revision: String,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            model_dir: None,
            offline: false,
            revision: MODEL_REVISION.into(),
        }
    }
}

impl RuntimeConfig {
    pub fn for_model(model: ModelKind) -> Self {
        Self {
            revision: model.revision().into(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Embedding {
    pub values: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelMetadata {
    pub model_name: &'static str,
    pub model_id: Option<String>,
    pub revision: Option<String>,
    pub artifact_equivalent_revision: Option<String>,
    pub source: &'static str,
    pub verification: &'static str,
    pub artifacts: ArtifactFingerprints,
    pub architecture: &'static str,
    pub tokenizer_type: &'static str,
    pub dimension: usize,
    pub max_tokens: usize,
    pub device: &'static str,
    pub backend: &'static str,
    pub precision_policy: &'static str,
    pub quantized_projection_count: usize,
    pub q8_weight_bytes: usize,
    pub weight_conversion_ms: f64,
}

pub struct EmbeddingRuntime {
    model: BackendModel,
    trace_enabled: bool,
    backend: BackendKind,
    kind: ModelKind,
    tokenizer: Tokenizer,
    pad_id: u32,
    metadata: ModelMetadata,
    experimental_fused_pooling: bool,
}

fn model_files(config: &RuntimeConfig, model: ModelKind) -> Result<Vec<(&'static str, PathBuf)>> {
    let mut names = vec!["config.json", "tokenizer.json", "model.safetensors"];
    if model == ModelKind::MultilingualE5Small {
        names.extend([
            "1_Pooling/config.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer_config.json",
        ]);
    }
    if let Some(dir) = &config.model_dir {
        return Ok(names
            .into_iter()
            .map(|name| (name, dir.join(name)))
            .collect());
    }
    ensure!(
        config.revision.len() == 40 && config.revision.bytes().all(|b| b.is_ascii_hexdigit()),
        "Hugging Face revision must be an immutable 40-character commit SHA"
    );
    let repo = Repo::with_revision(model.id().into(), RepoType::Model, config.revision.clone());
    if config.offline {
        let cache = Cache::from_env();
        let files = names
            .into_iter()
            .map(|name| {
                cached_pinned_file(&cache, &repo, &config.revision, name)
                    .with_context(|| {
                        format!(
                            "{name} is absent from the local Hugging Face cache for revision {}",
                            config.revision
                        )
                    })
                    .map(|path| (name, path))
            })
            .collect::<Result<Vec<_>>>()?;
        verify_hub_paths(&files, &config.revision)?;
        return Ok(files);
    }
    let cache = Cache::from_env();
    let api = ApiBuilder::from_env()
        .with_retries(2)
        .build()?
        .repo(repo.clone());
    let files = names
        .into_iter()
        .map(|name| {
            cached_pinned_file(&cache, &repo, &config.revision, name)
                .map(Ok)
                .unwrap_or_else(|| api.get(name))
                .map(|path| (name, path))
                .with_context(|| format!("failed to acquire {name}"))
        })
        .collect::<Result<Vec<_>>>()?;
    verify_hub_paths(&files, &config.revision)?;
    Ok(files)
}

fn cached_pinned_file(cache: &Cache, repo: &Repo, revision: &str, name: &str) -> Option<PathBuf> {
    let cached = cache.repo(repo.clone());
    let exact = cached.pointer_path(revision).join(name);
    if exact.is_file() { Some(exact) } else { None }
}

fn verify_hub_paths(files: &[(&str, PathBuf)], revision: &str) -> Result<()> {
    for (name, file) in files {
        ensure!(
            file.ends_with(Path::new("snapshots").join(revision).join(name)),
            "cached file is not from configured revision: {}",
            file.display()
        );
    }
    Ok(())
}

pub fn masked_mean(hidden: &Tensor, mask: &Tensor) -> Result<Tensor> {
    let (batch, tokens, _) = hidden.dims3()?;
    ensure!(
        mask.dims2()? == (batch, tokens),
        "attention mask shape mismatch"
    );
    let mask = mask.to_dtype(DType::F32)?.unsqueeze(2)?;
    let count = mask.sum(1)?;
    ensure!(
        count.to_vec2::<f32>()?.iter().all(|row| row[0] > 0.0),
        "empty attention mask"
    );
    Ok(hidden.broadcast_mul(&mask)?.sum(1)?.broadcast_div(&count)?)
}

fn fused_binary_mean(
    hidden: &[f32],
    mask: &[u32],
    batch: usize,
    tokens: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    ensure!(
        hidden.len() == batch * tokens * dim && mask.len() == batch * tokens,
        "fused pooling shape mismatch"
    );
    let mut output = vec![0.0f32; batch * dim];
    for b in 0..batch {
        let mut count = 0u32;
        for t in 0..tokens {
            match mask[b * tokens + t] {
                0 => continue,
                1 => count += 1,
                _ => bail!("non-binary attention mask"),
            }
            let input = &hidden[(b * tokens + t) * dim..(b * tokens + t + 1) * dim];
            let pooled = &mut output[b * dim..(b + 1) * dim];
            for (dst, src) in pooled.iter_mut().zip(input) {
                *dst += src;
            }
        }
        ensure!(count > 0, "empty attention mask");
        for value in &mut output[b * dim..(b + 1) * dim] {
            *value /= count as f32;
        }
    }
    Ok(output)
}

pub fn normalize_l2(values: &mut [f32]) -> Result<()> {
    ensure!(!values.is_empty(), "empty embedding");
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "non-finite embedding value"
    );
    let norm = values
        .iter()
        .map(|v| (*v as f64) * (*v as f64))
        .sum::<f64>()
        .sqrt();
    ensure!(
        norm > 0.0 && norm.is_finite(),
        "zero or invalid embedding norm"
    );
    for v in values {
        *v = (*v as f64 / norm) as f32;
    }
    Ok(())
}

impl EmbeddingRuntime {
    pub fn load(config: RuntimeConfig) -> Result<Self> {
        Self::load_model(config, ModelKind::MiniLm)
    }

    pub fn load_model(config: RuntimeConfig, kind: ModelKind) -> Result<Self> {
        Self::load_with_backend(config, kind, BackendKind::Candle)
    }

    /// Loads an opt-in transformer backend. The existing Candle F32 path remains the default.
    pub fn load_with_backend(
        config: RuntimeConfig,
        kind: ModelKind,
        backend: BackendKind,
    ) -> Result<Self> {
        let files = model_files(&config, kind)?;
        let config_path = &files[0].1;
        let tokenizer_path = &files[1].1;
        let weights_path = &files[2].1;
        for (name, path) in &files {
            ensure!(
                path.metadata()?.len() > 0,
                "model artifact is empty: {name}"
            );
        }
        let artifacts = fingerprint_named_files(&files)?;
        let local = config.model_dir.is_some();
        let expected = match kind {
            ModelKind::MiniLm => PINNED_ARTIFACT_SHA256,
            ModelKind::MultilingualE5Small => E5_PINNED_ARTIFACT_SHA256,
        };
        if !local && config.revision == kind.revision() {
            ensure!(
                artifacts.overall_sha256 == expected,
                "pinned model artifact fingerprint mismatch"
            );
        }
        let equivalent = artifacts.overall_sha256 == expected;
        let model_config: Config = serde_json::from_slice(&std::fs::read(config_path)?)?;
        ensure!(
            model_config.hidden_size == DIMENSION,
            "expected {DIMENSION} hidden dimensions"
        );
        ensure!(
            model_config.max_position_embeddings >= kind.max_tokens(),
            "model position limit is too small"
        );
        if kind == ModelKind::MultilingualE5Small {
            ensure!(
                model_config.num_hidden_layers == 12
                    && model_config.num_attention_heads == 12
                    && model_config.intermediate_size == 1536
                    && model_config.vocab_size == 250037
                    && model_config.max_position_embeddings == 512
                    && model_config.type_vocab_size == 2,
                "multilingual E5 BERT configuration mismatch"
            );
            ensure!(
                model_config.model_type.as_deref() == Some("bert"),
                "multilingual E5 must declare BERT model type"
            );
            let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(config_path)?)?;
            ensure!(
                raw["architectures"][0] == "BertModel"
                    && raw["tokenizer_class"] == "XLMRobertaTokenizer",
                "multilingual E5 architecture/tokenizer declaration mismatch"
            );
            let read_json = |name: &str| -> Result<serde_json::Value> {
                let path = files
                    .iter()
                    .find(|(entry, _)| *entry == name)
                    .map(|(_, path)| path)
                    .context("required E5 sidecar missing")?;
                Ok(serde_json::from_slice(&std::fs::read(path)?)?)
            };
            ensure!(
                read_json("tokenizer_config.json")?["model_max_length"] == 512,
                "E5 tokenizer limit mismatch"
            );
            ensure!(
                read_json("special_tokens_map.json")?["pad_token"] == "<pad>",
                "E5 pad token mismatch"
            );
            ensure!(
                read_json("sentence_bert_config.json")?["max_seq_length"] == 512,
                "E5 sentence length mismatch"
            );
            let pooling = read_json("1_Pooling/config.json")?;
            ensure!(
                pooling["pooling_mode_mean_tokens"] == true
                    && pooling["pooling_mode_cls_token"] == false,
                "E5 pooling configuration mismatch"
            );
        }
        let mut tokenizer =
            Tokenizer::from_file(tokenizer_path).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        let pad_id = match kind {
            ModelKind::MiniLm => u32::try_from(model_config.pad_token_id)?,
            ModelKind::MultilingualE5Small => {
                ensure!(
                    model_config.pad_token_id == 0,
                    "unexpected E5 config pad_token_id"
                );
                ensure!(
                    tokenizer.token_to_id("<s>") == Some(0)
                        && tokenizer.token_to_id("</s>") == Some(2),
                    "E5 special token IDs mismatch"
                );
                let id = tokenizer
                    .token_to_id("<pad>")
                    .context("E5 tokenizer lacks <pad>")?;
                ensure!(id == 1, "E5 tokenizer pad ID mismatch");
                id
            }
        };
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: kind.max_tokens(),
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("truncation: {e}"))?;
        // Batches are padded after scheduling. Tokenizer truncation and special tokens stay unchanged.
        tokenizer.with_padding(None);
        let device = Device::Cpu;
        // SAFETY: Candle memory maps a validated, existing Safetensors file; the model retains mapped weights.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(weights_path),
                DType::F32,
                &device,
            )?
        };
        let model = BackendModel::load(vb, &model_config, backend)?;
        let load_metrics = model.load_metrics();
        ensure!(
            fingerprint_named_files(&files)? == artifacts,
            "model artifacts changed during loading"
        );
        Ok(Self {
            model,
            trace_enabled: false,
            backend,
            kind,
            tokenizer,
            pad_id,
            experimental_fused_pooling: false,
            metadata: ModelMetadata {
                model_name: kind.name(),
                model_id: if local { None } else { Some(kind.id().into()) },
                revision: if local { None } else { Some(config.revision) },
                artifact_equivalent_revision: if equivalent {
                    Some(kind.revision().into())
                } else {
                    None
                },
                source: if local {
                    "local_directory"
                } else {
                    "hugging_face_commit"
                },
                verification: if local {
                    if equivalent {
                        "sha256_matches_known_pinned_artifacts_provenance_unknown"
                    } else {
                        "sha256_only_provenance_unknown"
                    }
                } else {
                    "commit_path_and_sha256"
                },
                artifacts,
                architecture: "BertModel",
                tokenizer_type: kind.tokenizer_type(),
                dimension: DIMENSION,
                max_tokens: kind.max_tokens(),
                device: "cpu",
                backend: backend.name(),
                precision_policy: if backend == BackendKind::ControlledQ8Contraction {
                    "q8_0-ffn-contraction-f32-other"
                } else {
                    "f32"
                },
                quantized_projection_count: load_metrics.quantized_projection_count,
                q8_weight_bytes: load_metrics.q8_weight_bytes,
                weight_conversion_ms: load_metrics.weight_conversion_ms,
            },
        })
    }

    pub fn set_transformer_profiling(&mut self, enabled: bool) -> Result<()> {
        ensure!(
            !enabled || self.backend != BackendKind::Candle,
            "component profiling requires a controlled backend"
        );
        self.trace_enabled = enabled;
        Ok(())
    }
    pub fn backend(&self) -> BackendKind {
        self.backend
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Selects the experimental CPU pooling path for controlled comparisons.
    /// The default remains Candle's masked mean implementation.
    pub fn set_experimental_fused_pooling(&mut self, enabled: bool) {
        self.experimental_fused_pooling = enabled;
    }
    pub fn dimension(&self) -> usize {
        self.metadata.dimension
    }
    pub fn embed(&self, text: &str) -> Result<Embedding> {
        self.embed_with_role(text, EmbeddingRole::Query)
    }
    pub fn embed_with_role(&self, text: &str, role: EmbeddingRole) -> Result<Embedding> {
        self.embed_batch_with_role(&[text.to_owned()], role)?
            .into_iter()
            .next()
            .context("missing embedding")
    }
    pub fn token_lengths(&self, texts: &[String]) -> Result<Vec<usize>> {
        self.token_lengths_with_role(texts, EmbeddingRole::Query)
    }
    pub fn token_lengths_with_role(
        &self,
        texts: &[String],
        role: EmbeddingRole,
    ) -> Result<Vec<usize>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self.encode(texts, role)?;
        Ok(encodings
            .iter()
            .map(|e| e.get_attention_mask().iter().map(|&v| v as usize).sum())
            .collect())
    }
    fn encode(&self, texts: &[String], role: EmbeddingRole) -> Result<Vec<tokenizers::Encoding>> {
        ensure!(
            texts.iter().all(|s| !s.trim().is_empty()),
            "empty text is not supported"
        );
        let inputs = if self.kind == ModelKind::MultilingualE5Small {
            ensure!(
                texts
                    .iter()
                    .all(|s| !s.starts_with("query: ") && !s.starts_with("passage: ")),
                "E5 input already has a task prefix; pass raw text with an explicit role"
            );
            texts
                .iter()
                .map(|s| format!("{}{}", role.prefix(), s))
                .collect()
        } else {
            texts.to_vec()
        };
        self.tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| anyhow::anyhow!("tokenization: {e}"))
    }
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Embedding>> {
        self.embed_batch_with_role(texts, EmbeddingRole::Query)
    }
    pub fn embed_batch_with_role(
        &self,
        texts: &[String],
        role: EmbeddingRole,
    ) -> Result<Vec<Embedding>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        self.embed_texts_with_strategy(
            texts,
            role,
            BatchingConfig {
                batch_size: texts.len(),
                bucket_window_size: texts.len(),
                ..BatchingConfig::default()
            },
        )
    }

    pub fn embed_texts_with_strategy(
        &self,
        texts: &[String],
        role: EmbeddingRole,
        config: BatchingConfig,
    ) -> Result<Vec<Embedding>> {
        Ok(self.embed_texts_profiled(texts, role, config)?.0)
    }

    pub fn embed_texts_profiled(
        &self,
        texts: &[String],
        role: EmbeddingRole,
        config: BatchingConfig,
    ) -> Result<(Vec<Embedding>, PipelineProfile)> {
        config.validate()?;
        let start = Instant::now();
        let mut profile = PipelineProfile {
            input_sequence_lengths: vec![0; texts.len()],
            ..PipelineProfile::default()
        };
        let mut result = Vec::with_capacity(texts.len());
        // Align windows to complete batches so both strategies tokenize the same inputs
        // per call while sequential batch boundaries remain contiguous across windows.
        let window_size =
            (config.bucket_window_size / config.batch_size).max(1) * config.batch_size;
        for (window_index, window) in texts.chunks(window_size).enumerate() {
            let offset = window_index * window_size;
            let token_start = Instant::now();
            let encodings = self.encode(window, role)?;
            profile.tokenization_windows += 1;
            profile.tokenization_ms += token_start.elapsed().as_secs_f64() * 1000.0;
            let plan_start = Instant::now();
            let mut scheduled = Vec::with_capacity(encodings.len());
            for (local_index, encoding) in encodings.into_iter().enumerate() {
                let index = offset + local_index;
                let effective_len = encoding
                    .get_attention_mask()
                    .iter()
                    .map(|&v| v as usize)
                    .sum();
                ensure!(
                    effective_len > 0 && encoding.len() <= self.metadata.max_tokens,
                    "invalid sequence length"
                );
                profile.input_sequence_lengths[index] = effective_len;
                scheduled.push(ScheduledEncoding {
                    index,
                    effective_len,
                    encoding,
                });
            }
            if config.strategy == BatchingStrategy::LengthBucketed {
                scheduled.sort_by_key(|item| (item.effective_len, item.index));
            }
            profile.planning_ms += plan_start.elapsed().as_secs_f64() * 1000.0;
            let mut ordered: Vec<Option<Embedding>> =
                std::iter::repeat_with(|| None).take(window.len()).collect();
            for batch in scheduled.chunks(config.batch_size) {
                let batch_start = Instant::now();
                let embeddings = self.execute_scheduled_batch(batch, &mut profile)?;
                profile
                    .batch_latencies_ms
                    .push(batch_start.elapsed().as_secs_f64() * 1000.0);
                profile
                    .batch_input_indices
                    .push(batch.iter().map(|item| item.index).collect());
                profile
                    .batch_sequence_lengths
                    .push(batch.iter().map(|item| item.effective_len).collect());
                let restore_start = Instant::now();
                for (item, embedding) in batch.iter().zip(embeddings) {
                    ensure!(
                        ordered[item.index - offset].is_none(),
                        "duplicate scheduled output"
                    );
                    ordered[item.index - offset] = Some(embedding);
                }
                profile.output_restoration_ms += restore_start.elapsed().as_secs_f64() * 1000.0;
            }
            let restore_start = Instant::now();
            for embedding in ordered {
                result.push(embedding.context("missing scheduled output")?);
            }
            profile.output_restoration_ms += restore_start.elapsed().as_secs_f64() * 1000.0;
        }
        profile.end_to_end_ms = start.elapsed().as_secs_f64() * 1000.0;
        Ok((result, profile))
    }

    fn execute_scheduled_batch(
        &self,
        batch: &[ScheduledEncoding],
        profile: &mut PipelineProfile,
    ) -> Result<Vec<Embedding>> {
        let tensor_start = Instant::now();
        let sequence = batch
            .iter()
            .map(|item| item.encoding.len())
            .max()
            .context("empty batch")?;
        ensure!(
            sequence > 0 && sequence <= self.metadata.max_tokens,
            "invalid sequence length"
        );
        let capacity = batch.len() * sequence;
        let mut ids = Vec::with_capacity(capacity);
        let mut types = Vec::with_capacity(capacity);
        let mut masks = Vec::with_capacity(capacity);
        for item in batch {
            let encoding = &item.encoding;
            ensure!(
                encoding.get_ids().len() == encoding.get_type_ids().len()
                    && encoding.get_ids().len() == encoding.get_attention_mask().len(),
                "tokenizer encoding shape mismatch"
            );
            let padding = sequence - encoding.len();
            ids.extend_from_slice(encoding.get_ids());
            ids.extend(std::iter::repeat_n(self.pad_id, padding));
            types.extend_from_slice(encoding.get_type_ids());
            types.extend(std::iter::repeat_n(0, padding));
            masks.extend_from_slice(encoding.get_attention_mask());
            masks.extend(std::iter::repeat_n(0, padding));
            profile.actual_tokens += item.effective_len;
        }
        profile.padded_tokens += capacity;
        let shape = (batch.len(), sequence);
        let ids = Tensor::from_vec(ids, shape, &Device::Cpu)?;
        let types = Tensor::from_vec(types, shape, &Device::Cpu)?;
        let mask = Tensor::from_vec(masks, shape, &Device::Cpu)?;
        profile.tensor_construction_ms += tensor_start.elapsed().as_secs_f64() * 1000.0;

        let forward_start = Instant::now();
        let trace = if self.trace_enabled {
            profile.traces.push(Default::default());
            profile.traces.last_mut()
        } else {
            None
        };
        let hidden = self.model.forward(&ids, &types, &mask, trace)?;
        ensure!(
            hidden.dims3()? == (batch.len(), sequence, DIMENSION),
            "unexpected BERT output shape"
        );
        profile.transformer_ms += forward_start.elapsed().as_secs_f64() * 1000.0;

        let pooling_start = Instant::now();
        let mut rows = if self.experimental_fused_pooling {
            let values = hidden.flatten_all()?.to_vec1::<f32>()?;
            let attention = mask.flatten_all()?.to_vec1::<u32>()?;
            fused_binary_mean(&values, &attention, batch.len(), sequence, DIMENSION)?
                .as_chunks::<DIMENSION>()
                .0
                .iter()
                .map(|row| row.to_vec())
                .collect()
        } else {
            masked_mean(&hidden, &mask)?.to_vec2::<f32>()?
        };
        if rows.len() != batch.len() {
            bail!("embedding batch dimension mismatch");
        }
        profile.pooling_ms += pooling_start.elapsed().as_secs_f64() * 1000.0;
        let normalization_start = Instant::now();
        let embeddings = rows
            .iter_mut()
            .map(|row| {
                ensure!(row.len() == DIMENSION, "embedding dimension mismatch");
                normalize_l2(row)?;
                Ok(Embedding {
                    values: std::mem::take(row),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        profile.normalization_ms += normalization_start.elapsed().as_secs_f64() * 1000.0;
        profile.pooling_normalization_ms += pooling_start.elapsed().as_secs_f64() * 1000.0;
        Ok(embeddings)
    }
}

pub fn model_directory_exists(path: &Path) -> bool {
    ["config.json", "tokenizer.json", "model.safetensors"]
        .iter()
        .all(|n| path.join(n).is_file())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn hub_revision_must_match_cached_snapshot() -> Result<()> {
        let config = RuntimeConfig::default();
        assert_eq!(config.revision, MODEL_REVISION);
        let files = ["config.json", "tokenizer.json", "model.safetensors"].map(|name| {
            (
                name,
                PathBuf::from("cache")
                    .join("snapshots")
                    .join(MODEL_REVISION)
                    .join(name),
            )
        });
        verify_hub_paths(&files, MODEL_REVISION)?;
        assert!(verify_hub_paths(&files, "1110a243fdf4706b3f48f1d95db1a4f5529b4d41").is_err());
        Ok(())
    }
    #[test]
    fn empty_cached_artifact_is_rejected() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for name in ["config.json", "tokenizer.json", "model.safetensors"] {
            std::fs::write(dir.path().join(name), [])?;
        }
        let config = RuntimeConfig {
            model_dir: Some(dir.path().into()),
            offline: true,
            ..RuntimeConfig::default()
        };
        let error = EmbeddingRuntime::load(config)
            .err()
            .context("empty model accepted")?;
        assert!(error.to_string().contains("model artifact is empty"));
        Ok(())
    }
    #[test]
    fn offline_snapshot_resolution_needs_exact_commit_not_ref() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cache = Cache::new(dir.path().into());
        let repo = Repo::with_revision(
            E5_MODEL_ID.into(),
            RepoType::Model,
            E5_MODEL_REVISION.into(),
        );
        let snapshot = cache.repo(repo.clone()).pointer_path(E5_MODEL_REVISION);
        std::fs::create_dir_all(&snapshot)?;
        std::fs::write(snapshot.join("config.json"), b"pinned")?;
        assert_eq!(
            cached_pinned_file(&cache, &repo, E5_MODEL_REVISION, "config.json"),
            Some(snapshot.join("config.json"))
        );
        assert!(
            cached_pinned_file(&cache, &repo, E5_MODEL_REVISION, "model.safetensors").is_none()
        );
        assert!(cached_pinned_file(&cache, &repo, MODEL_REVISION, "config.json").is_none());
        Ok(())
    }
    #[test]
    fn pooling_excludes_padding() -> Result<()> {
        let h = Tensor::from_vec(vec![2f32, 4., 6., 8., 100., 100.], (1, 3, 2), &Device::Cpu)?;
        let m = Tensor::from_vec(vec![1u32, 1, 0], (1, 3), &Device::Cpu)?;
        assert_eq!(masked_mean(&h, &m)?.to_vec2::<f32>()?, vec![vec![4., 6.]]);
        assert_eq!(
            fused_binary_mean(&[2., 4., 6., 8., 100., 100.], &[1, 1, 0], 1, 3, 2)?,
            vec![4., 6.]
        );
        assert!(fused_binary_mean(&[1.], &[2], 1, 1, 1).is_err());
        assert!(fused_binary_mean(&[1.], &[0], 1, 1, 1).is_err());
        Ok(())
    }
    #[test]
    fn normalization_checks() -> Result<()> {
        let mut v = [3., 4.];
        normalize_l2(&mut v)?;
        assert!((v[0] - 0.6).abs() < 1e-6);
        assert!((v[1] - 0.8).abs() < 1e-6);
        assert!(normalize_l2(&mut [0., 0.]).is_err());
        assert!(normalize_l2(&mut [f32::NAN]).is_err());
        Ok(())
    }

    #[test]
    fn pooling_batch_order_and_shape_errors() -> Result<()> {
        let h = Tensor::from_vec(
            vec![1f32, 9., 50., 50., 3., 7., 100., 100.],
            (2, 2, 2),
            &Device::Cpu,
        )?;
        let mask = Tensor::from_vec(vec![1u32, 0, 1, 0], (2, 2), &Device::Cpu)?;
        assert_eq!(
            masked_mean(&h, &mask)?.to_vec2::<f32>()?,
            vec![vec![1., 9.], vec![3., 7.]]
        );
        let invalid = Tensor::from_vec(vec![1u32, 1], (1, 2), &Device::Cpu)?;
        assert!(masked_mean(&h, &invalid).is_err());
        let zero = Tensor::from_vec(vec![0u32, 0, 0, 0], (2, 2), &Device::Cpu)?;
        assert!(masked_mean(&h, &zero).is_err());
        Ok(())
    }

    #[test]
    fn normalization_large_finite_values() -> Result<()> {
        let mut values = [f32::MAX, f32::MAX];
        normalize_l2(&mut values)?;
        assert!(values.iter().all(|v| v.is_finite()));
        let norm = values
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn tokenization_truncates_and_pads_to_longest() -> Result<()> {
        use tokenizers::{
            PaddingParams, PaddingStrategy, models::wordpiece::WordPiece,
            pre_tokenizers::whitespace::Whitespace,
        };
        let model = WordPiece::builder()
            .vocab([("[UNK]".to_string(), 0), ("word".to_string(), 1)])
            .unk_token("[UNK]".into())
            .build()
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: MAX_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            pad_id: 0,
            ..Default::default()
        }));
        let long = std::iter::repeat_n("word", MAX_TOKENS + 10)
            .collect::<Vec<_>>()
            .join(" ");
        let encoded = tokenizer
            .encode_batch(vec![long, "word".into()], true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        assert_eq!(encoded[0].len(), MAX_TOKENS);
        assert_eq!(encoded[1].len(), MAX_TOKENS);
        assert_eq!(
            encoded[1]
                .get_attention_mask()
                .iter()
                .filter(|&&v| v == 1)
                .count(),
            1
        );
        Ok(())
    }
}

use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use hf_hub::api::sync::ApiBuilder;
use hf_hub::{Repo, RepoType};
use serde::Serialize;
use std::path::{Path, PathBuf};
use tokenizers::{PaddingDirection, PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};
pub mod fingerprint;
use fingerprint::{ArtifactFingerprints, fingerprint_files};

pub const MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";
pub const MODEL_REVISION: &str = "0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8";
pub const PINNED_ARTIFACT_SHA256: &str =
    "4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a";
pub const MAX_TOKENS: usize = 256;
pub const DIMENSION: usize = 384;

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

#[derive(Clone, Debug, Serialize)]
pub struct Embedding {
    pub values: Vec<f32>,
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelMetadata {
    pub model_id: Option<String>,
    pub revision: Option<String>,
    pub artifact_equivalent_revision: Option<String>,
    pub source: &'static str,
    pub verification: &'static str,
    pub artifacts: ArtifactFingerprints,
    pub dimension: usize,
    pub max_tokens: usize,
    pub device: &'static str,
}

pub struct EmbeddingRuntime {
    model: BertModel,
    tokenizer: Tokenizer,
    metadata: ModelMetadata,
}

fn model_files(config: &RuntimeConfig) -> Result<[PathBuf; 3]> {
    let names = ["config.json", "tokenizer.json", "model.safetensors"];
    if let Some(dir) = &config.model_dir {
        return Ok(names.map(|name| dir.join(name)));
    }
    ensure!(
        config.revision.len() == 40 && config.revision.bytes().all(|b| b.is_ascii_hexdigit()),
        "Hugging Face revision must be an immutable 40-character commit SHA"
    );
    let repo = Repo::with_revision(MODEL_ID.into(), RepoType::Model, config.revision.clone());
    if config.offline {
        let cache = hf_hub::Cache::from_env();
        let repo = cache.repo(repo);
        let files = [
            repo.get(names[0]).with_context(|| {
                format!(
                    "{} is absent from the local Hugging Face cache for revision {}",
                    names[0], config.revision
                )
            })?,
            repo.get(names[1]).with_context(|| {
                format!(
                    "{} is absent from the local Hugging Face cache for revision {}",
                    names[1], config.revision
                )
            })?,
            repo.get(names[2]).with_context(|| {
                format!(
                    "{} is absent from the local Hugging Face cache for revision {}",
                    names[2], config.revision
                )
            })?,
        ];
        verify_hub_paths(&files, &config.revision)?;
        return Ok(files);
    }
    let api = ApiBuilder::from_env().build()?.repo(repo);
    let files = [api.get(names[0])?, api.get(names[1])?, api.get(names[2])?];
    verify_hub_paths(&files, &config.revision)?;
    Ok(files)
}

fn verify_hub_paths(files: &[PathBuf; 3], revision: &str) -> Result<()> {
    for file in files {
        let snapshot = file
            .parent()
            .and_then(Path::file_name)
            .and_then(|v| v.to_str());
        ensure!(
            snapshot == Some(revision),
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
        let [config_path, tokenizer_path, weights_path] = model_files(&config)?;
        let artifacts = fingerprint_files(&[
            config_path.clone(),
            tokenizer_path.clone(),
            weights_path.clone(),
        ])?;
        let local = config.model_dir.is_some();
        let equivalent = artifacts.overall_sha256 == PINNED_ARTIFACT_SHA256;
        let model_config: Config = serde_json::from_slice(&std::fs::read(&config_path)?)?;
        ensure!(
            model_config.hidden_size == DIMENSION,
            "expected {DIMENSION} hidden dimensions"
        );
        ensure!(
            model_config.max_position_embeddings >= MAX_TOKENS,
            "model position limit is too small"
        );
        let mut tokenizer =
            Tokenizer::from_file(&tokenizer_path).map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
        tokenizer
            .with_truncation(Some(TruncationParams {
                max_length: MAX_TOKENS,
                ..Default::default()
            }))
            .map_err(|e| anyhow::anyhow!("truncation: {e}"))?;
        let pad_id = u32::try_from(model_config.pad_token_id)?;
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::BatchLongest,
            direction: PaddingDirection::Right,
            pad_id,
            pad_token: "[PAD]".into(),
            ..Default::default()
        }));
        let device = Device::Cpu;
        // SAFETY: Candle memory maps a validated, existing Safetensors file; the model retains mapped weights.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&weights_path),
                DType::F32,
                &device,
            )?
        };
        let model = BertModel::load(vb, &model_config)?;
        ensure!(
            fingerprint_files(&[config_path, tokenizer_path, weights_path])? == artifacts,
            "model artifacts changed during loading"
        );
        Ok(Self {
            model,
            tokenizer,
            metadata: ModelMetadata {
                model_id: if local { None } else { Some(MODEL_ID.into()) },
                revision: if local { None } else { Some(config.revision) },
                artifact_equivalent_revision: if equivalent {
                    Some(MODEL_REVISION.into())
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
                dimension: DIMENSION,
                max_tokens: MAX_TOKENS,
                device: "cpu",
            },
        })
    }

    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }
    pub fn dimension(&self) -> usize {
        self.metadata.dimension
    }
    pub fn embed(&self, text: &str) -> Result<Embedding> {
        self.embed_batch(&[text.to_owned()])?
            .into_iter()
            .next()
            .context("missing embedding")
    }
    pub fn token_lengths(&self, texts: &[String]) -> Result<Vec<usize>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self.encode(texts)?;
        Ok(encodings
            .iter()
            .map(|e| e.get_attention_mask().iter().map(|&v| v as usize).sum())
            .collect())
    }
    fn encode(&self, texts: &[String]) -> Result<Vec<tokenizers::Encoding>> {
        ensure!(
            texts.iter().all(|s| !s.trim().is_empty()),
            "empty text is not supported"
        );
        self.tokenizer
            .encode_batch(texts.to_vec(), true)
            .map_err(|e| anyhow::anyhow!("tokenization: {e}"))
    }
    pub fn embed_batch(&self, texts: &[String]) -> Result<Vec<Embedding>> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let encodings = self.encode(texts)?;
        let batch = encodings.len();
        let sequence = encodings[0].len();
        ensure!(
            sequence > 0 && sequence <= MAX_TOKENS,
            "invalid sequence length"
        );
        let flatten = |f: fn(&tokenizers::Encoding) -> &[u32]| -> Vec<u32> {
            encodings
                .iter()
                .flat_map(|e| f(e).iter().copied())
                .collect()
        };
        let ids = Tensor::from_vec(
            flatten(tokenizers::Encoding::get_ids),
            (batch, sequence),
            &Device::Cpu,
        )?;
        let types = Tensor::from_vec(
            flatten(tokenizers::Encoding::get_type_ids),
            (batch, sequence),
            &Device::Cpu,
        )?;
        let mask = Tensor::from_vec(
            flatten(tokenizers::Encoding::get_attention_mask),
            (batch, sequence),
            &Device::Cpu,
        )?;
        let hidden = self.model.forward(&ids, &types, Some(&mask))?;
        ensure!(
            hidden.dims3()? == (batch, sequence, DIMENSION),
            "unexpected BERT output shape"
        );
        let pooled = masked_mean(&hidden, &mask)?;
        let mut rows = pooled.to_vec2::<f32>()?;
        if rows.len() != batch {
            bail!("embedding batch dimension mismatch");
        }
        rows.iter_mut()
            .map(|row| {
                ensure!(row.len() == DIMENSION, "embedding dimension mismatch");
                normalize_l2(row)?;
                Ok(Embedding {
                    values: std::mem::take(row),
                })
            })
            .collect()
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
            PathBuf::from("cache")
                .join("snapshots")
                .join(MODEL_REVISION)
                .join(name)
        });
        verify_hub_paths(&files, MODEL_REVISION)?;
        assert!(verify_hub_paths(&files, "1110a243fdf4706b3f48f1d95db1a4f5529b4d41").is_err());
        Ok(())
    }
    #[test]
    fn pooling_excludes_padding() -> Result<()> {
        let h = Tensor::from_vec(vec![2f32, 4., 6., 8., 100., 100.], (1, 3, 2), &Device::Cpu)?;
        let m = Tensor::from_vec(vec![1u32, 1, 0], (1, 3), &Device::Cpu)?;
        assert_eq!(masked_mean(&h, &m)?.to_vec2::<f32>()?, vec![vec![4., 6.]]);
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
        use tokenizers::{models::wordpiece::WordPiece, pre_tokenizers::whitespace::Whitespace};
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

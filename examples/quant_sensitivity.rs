//! Numerical sensitivity of BERT embeddings to Q8_0 weight reconstruction.
//! The resulting transformer executes F32 operations; this is not quantized inference.
use anyhow::{Context, Result, ensure};
use candle_core::{
    DType, Device, Tensor,
    quantized::{GgmlDType, QTensor},
    safetensors,
};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config};
use serde_json::{Value, json};
use std::{collections::HashMap, path::Path, time::Instant};
use tokenizers::{Tokenizer, TruncationParams};
use vectra::{
    BatchingConfig, BatchingStrategy, Embedding, EmbeddingRole, EmbeddingRuntime, ModelKind,
    RuntimeConfig, masked_mean, normalize_l2, quantization::reconstruction_error,
};

fn selected(name: &str, group: &str, layers: usize) -> bool {
    if !name.starts_with("encoder.layer.") {
        return false;
    }
    let attention = [
        ".attention.self.query.weight",
        ".attention.self.key.weight",
        ".attention.self.value.weight",
        ".attention.output.dense.weight",
    ]
    .iter()
    .any(|suffix| name.ends_with(suffix));
    let ffn = name.ends_with(".intermediate.dense.weight")
        || (name.ends_with(".output.dense.weight") && !name.contains(".attention."));
    let projection = attention || ffn;
    let layer = name
        .strip_prefix("encoder.layer.")
        .and_then(|tail| tail.split('.').next())
        .and_then(|index| index.parse::<usize>().ok());
    match group {
        "attention" => attention,
        "ffn" => ffn,
        "both" => projection,
        "early" => projection && layer.is_some_and(|index| index < layers / 3),
        "middle" => {
            projection && layer.is_some_and(|index| index >= layers / 3 && index < 2 * layers / 3)
        }
        "late" => {
            projection && layer.is_some_and(|index| index >= 2 * layers / 3 && index < layers)
        }
        _ => false,
    }
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum()
}

fn compare_embeddings(reference: &[Embedding], candidate: &[Embedding]) -> Result<Value> {
    ensure!(
        reference.len() == candidate.len() && !reference.is_empty(),
        "embedding count mismatch"
    );
    let mut max_abs = 0f64;
    let mut cosines = Vec::with_capacity(reference.len());
    let mut max_norm_error = 0f64;
    for (a, b) in reference.iter().zip(candidate) {
        ensure!(
            a.values.len() == b.values.len(),
            "embedding dimension mismatch"
        );
        ensure!(
            b.values.iter().all(|v| v.is_finite()),
            "non-finite embedding"
        );
        for (&x, &y) in a.values.iter().zip(&b.values) {
            max_abs = max_abs.max((x as f64 - y as f64).abs());
        }
        let cosine = dot(&a.values, &b.values);
        cosines.push(cosine);
        max_norm_error = max_norm_error.max((dot(&b.values, &b.values).sqrt() - 1.0).abs());
    }
    let n = reference.len();
    let mut pair_errors = Vec::new();
    let mut top1_matches = 0usize;
    for i in 0..n {
        let mut ref_best = (f64::NEG_INFINITY, usize::MAX);
        let mut q_best = (f64::NEG_INFINITY, usize::MAX);
        for j in 0..n {
            if i == j {
                continue;
            }
            let ar = dot(&reference[i].values, &reference[j].values);
            let aq = dot(&candidate[i].values, &candidate[j].values);
            if i < j {
                pair_errors.push((ar - aq).abs());
            }
            if ar > ref_best.0 || (ar == ref_best.0 && j < ref_best.1) {
                ref_best = (ar, j);
            }
            if aq > q_best.0 || (aq == q_best.0 && j < q_best.1) {
                q_best = (aq, j);
            }
        }
        top1_matches += usize::from(ref_best.1 == q_best.1);
    }
    let pair_mean = pair_errors.iter().sum::<f64>() / pair_errors.len() as f64;
    let pair_max = pair_errors.iter().copied().fold(0.0, f64::max);
    Ok(json!({
        "count":n,"dimension":reference[0].values.len(),
        "max_coordinate_abs":max_abs,
        "mean_same_document_cosine":cosines.iter().sum::<f64>() / n as f64,
        "minimum_same_document_cosine":cosines.iter().copied().fold(f64::INFINITY, f64::min),
        "maximum_l2_norm_error":max_norm_error,
        "mean_pairwise_cosine_abs_error":pair_mean,
        "maximum_pairwise_cosine_abs_error":pair_max,
        "top1_neighbor_agreement":top1_matches as f64 / n as f64,
    }))
}

fn model_embeddings(
    model: &BertModel,
    tokenizer: &Tokenizer,
    texts: &[String],
    kind: ModelKind,
    role: EmbeddingRole,
) -> Result<Vec<Embedding>> {
    let mut output = Vec::with_capacity(texts.len());
    let pad_id = if kind == ModelKind::MiniLm { 0 } else { 1 };
    for chunk in texts.chunks(4) {
        let inputs: Vec<String> = chunk
            .iter()
            .map(|text| {
                if kind == ModelKind::MiniLm {
                    text.clone()
                } else {
                    format!(
                        "{}{}",
                        if role == EmbeddingRole::Query {
                            "query: "
                        } else {
                            "passage: "
                        },
                        text
                    )
                }
            })
            .collect();
        let encodings = tokenizer
            .encode_batch(inputs, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        let sequence = encodings
            .iter()
            .map(|e| e.len())
            .max()
            .context("empty encoding batch")?;
        let capacity = chunk.len() * sequence;
        let mut ids = Vec::with_capacity(capacity);
        let mut types = Vec::with_capacity(capacity);
        let mut masks = Vec::with_capacity(capacity);
        for encoding in &encodings {
            let padding = sequence - encoding.len();
            ids.extend_from_slice(encoding.get_ids());
            ids.extend(std::iter::repeat_n(pad_id, padding));
            types.extend_from_slice(encoding.get_type_ids());
            types.extend(std::iter::repeat_n(0u32, padding));
            masks.extend_from_slice(encoding.get_attention_mask());
            masks.extend(std::iter::repeat_n(0u32, padding));
        }
        let shape = (chunk.len(), sequence);
        let ids = Tensor::from_vec(ids, shape, &Device::Cpu)?;
        let types = Tensor::from_vec(types, shape, &Device::Cpu)?;
        let mask = Tensor::from_vec(masks, shape, &Device::Cpu)?;
        let hidden = model.forward(&ids, &types, Some(&mask))?;
        let rows = masked_mean(&hidden, &mask)?.to_vec2::<f32>()?;
        for mut values in rows {
            normalize_l2(&mut values)?;
            output.push(Embedding { values });
        }
    }
    Ok(output)
}

fn load_lines(path: &str) -> Result<Vec<String>> {
    Ok(std::fs::read_to_string(path)?
        .lines()
        .map(str::to_owned)
        .collect())
}

fn retrieval_metrics(
    reference_queries: &[Embedding],
    reference_passages: &[Embedding],
    candidate_queries: &[Embedding],
    candidate_passages: &[Embedding],
    expected: &[usize],
) -> Result<Value> {
    ensure!(
        reference_queries.len() == expected.len() && candidate_queries.len() == expected.len(),
        "retrieval query count mismatch"
    );
    ensure!(
        reference_passages.len() == candidate_passages.len() && !reference_passages.is_empty(),
        "retrieval passage count mismatch"
    );
    ensure!(
        expected.iter().all(|&i| i < reference_passages.len()),
        "retrieval label is outside passage set"
    );
    let ranks = |queries: &[Embedding], passages: &[Embedding]| -> Vec<(usize, usize)> {
        queries
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let mut scores: Vec<(f64, usize)> = passages
                    .iter()
                    .enumerate()
                    .map(|(j, p)| (dot(&q.values, &p.values), j))
                    .collect();
                scores.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let rank = scores
                    .iter()
                    .position(|(_, j)| *j == expected[i])
                    .unwrap_or_default()
                    + 1;
                (scores[0].1, rank)
            })
            .collect()
    };
    let f32 = ranks(reference_queries, reference_passages);
    let reconstructed = ranks(candidate_queries, candidate_passages);
    let summarize = |results: &[(usize, usize)]| -> Value {
        json!({
            "recall_at_1": results.iter().filter(|x| x.1 <= 1).count() as f64 / results.len() as f64,
            "recall_at_5": results.iter().filter(|x| x.1 <= 5).count() as f64 / results.len() as f64,
            "mrr": results.iter().map(|x| 1.0 / x.1 as f64).sum::<f64>() / results.len() as f64,
            "top1_indices": results.iter().map(|x| x.0).collect::<Vec<_>>(),
            "ranks": results.iter().map(|x| x.1).collect::<Vec<_>>(),
        })
    };
    Ok(json!({
        "query_count":expected.len(),"passage_count":reference_passages.len(),
        "expected_indices":expected,
        "f32":summarize(&f32),"reconstructed_f32":summarize(&reconstructed),
        "top1_agreement_with_f32":f32.iter().zip(&reconstructed).filter(|(a,b)| a.0 == b.0).count() as f64 / expected.len() as f64,
    }))
}

fn run(model_dir: &Path, kind: ModelKind, group: &str) -> Result<()> {
    ensure!(
        [
            "none",
            "attention",
            "ffn",
            "both",
            "early",
            "middle",
            "late"
        ]
        .contains(&group),
        "unsupported group"
    );
    let mut texts = if kind == ModelKind::MiniLm {
        load_lines("benchmarks/fixtures/sentences.txt")?
    } else {
        load_lines("benchmarks/fixtures/e5_short.txt")?
    };
    texts.extend(if kind == ModelKind::MiniLm {
        load_lines("benchmarks/fixtures/long_sentences.txt")?
    } else {
        load_lines("benchmarks/fixtures/e5_medium.txt")?
    });
    let role = EmbeddingRole::Passage;
    let runtime = EmbeddingRuntime::load_model(
        RuntimeConfig {
            model_dir: Some(model_dir.to_path_buf()),
            offline: true,
            ..RuntimeConfig::default()
        },
        kind,
    )?;
    let artifact_sha256 = runtime.metadata().artifacts.overall_sha256.clone();
    let batching = BatchingConfig {
        strategy: BatchingStrategy::Sequential,
        batch_size: 4,
        bucket_window_size: 64,
    };
    let (reference, profile) = runtime.embed_texts_profiled(&texts, role, batching)?;
    let retrieval_inputs = if kind == ModelKind::MultilingualE5Small {
        let fixture: Value =
            serde_json::from_slice(&std::fs::read("tests/fixtures/e5_retrieval.json")?)?;
        let passages: Vec<String> = fixture["passages"]
            .as_array()
            .context("passages missing")?
            .iter()
            .map(|v| v.as_str().context("invalid passage").map(str::to_owned))
            .collect::<Result<_>>()?;
        let queries: Vec<String> = fixture["queries"]
            .as_array()
            .context("queries missing")?
            .iter()
            .map(|v| {
                v["text"]
                    .as_str()
                    .context("invalid query")
                    .map(str::to_owned)
            })
            .collect::<Result<_>>()?;
        let expected: Vec<usize> = fixture["queries"]
            .as_array()
            .context("queries missing")?
            .iter()
            .map(|v| {
                v["expected"]
                    .as_u64()
                    .context("invalid expected index")
                    .map(|i| i as usize)
            })
            .collect::<Result<_>>()?;
        let baseline_passages =
            runtime.embed_texts_with_strategy(&passages, EmbeddingRole::Passage, batching)?;
        let baseline_queries =
            runtime.embed_texts_with_strategy(&queries, EmbeddingRole::Query, batching)?;
        Some((
            passages,
            queries,
            expected,
            baseline_passages,
            baseline_queries,
        ))
    } else {
        None
    };
    drop(runtime);
    let config: Config = serde_json::from_slice(&std::fs::read(model_dir.join("config.json"))?)?;
    let mut tokenizer = Tokenizer::from_file(model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tokenizer: {e}"))?;
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: kind.max_tokens(),
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("truncation: {e}"))?;
    tokenizer.with_padding(None);
    let start = Instant::now();
    let mut tensors: HashMap<String, Tensor> =
        safetensors::load(model_dir.join("model.safetensors"), &Device::Cpu)?;
    let load_ms = start.elapsed().as_secs_f64() * 1000.0;
    let mut tensor_metrics = Vec::new();
    let mut quantized_bytes = 0usize;
    let mut selected_parameters = 0usize;
    let start = Instant::now();
    for (name, tensor) in &mut tensors {
        if !selected(name, group, config.num_hidden_layers) {
            continue;
        }
        let original = tensor.flatten_all()?.to_vec1::<f32>()?;
        let qtensor = QTensor::quantize(tensor, GgmlDType::Q8_0)?;
        quantized_bytes += qtensor.storage_size_in_bytes();
        selected_parameters += original.len();
        let reconstructed = qtensor.dequantize(&Device::Cpu)?;
        let values = reconstructed.flatten_all()?.to_vec1::<f32>()?;
        let error = reconstruction_error(&original, &values)?;
        tensor_metrics.push(json!({
            "name":name,"shape":tensor.dims(),"parameters":original.len(),
            "max_abs":error.max_abs,"mean_abs":error.mean_abs,
            "rmse":error.rmse,"relative_frobenius":error.relative_frobenius,
            "sqnr_db":error.sqnr_db,
        }));
        *tensor = reconstructed;
    }
    let conversion_ms = start.elapsed().as_secs_f64() * 1000.0;
    tensor_metrics.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    let model = BertModel::load(
        VarBuilder::from_tensors(tensors, DType::F32, &Device::Cpu),
        &config,
    )?;
    let candidate = model_embeddings(&model, &tokenizer, &texts, kind, role)?;
    let comparison = compare_embeddings(&reference, &candidate)?;
    let retrieval =
        if let Some((passages, queries, expected, baseline_passages, baseline_queries)) =
            retrieval_inputs
        {
            let reconstructed_passages =
                model_embeddings(&model, &tokenizer, &passages, kind, EmbeddingRole::Passage)?;
            let reconstructed_queries =
                model_embeddings(&model, &tokenizer, &queries, kind, EmbeddingRole::Query)?;
            Some(retrieval_metrics(
                &baseline_queries,
                &baseline_passages,
                &reconstructed_queries,
                &reconstructed_passages,
                &expected,
            )?)
        } else {
            None
        };
    let mut result = json!({
        "model":kind.name(),"group":group,"execution":"q8_0_reconstructed_f32",
        "source_artifact_sha256":artifact_sha256,"documents":texts.len(),
        "input_sequence_lengths":profile.input_sequence_lengths,
        "selected_tensors":tensor_metrics.len(),"selected_parameters":selected_parameters,
        "q8_0_stored_bytes_for_selected":quantized_bytes,
        "f32_bytes_for_selected":selected_parameters*4,
        "safetensors_load_ms":load_ms,"conversion_ms":conversion_ms,
        "embedding_comparison":comparison,"tensor_metrics":tensor_metrics,
        "retrieval":retrieval,
    });
    if std::env::var("VECTRA_M5_INCLUDE_EMBEDDINGS").as_deref() == Ok("1") {
        result["reference_embeddings"] =
            json!(reference.iter().map(|e| &e.values).collect::<Vec<_>>());
        result["candidate_embeddings"] =
            json!(candidate.iter().map(|e| &e.values).collect::<Vec<_>>());
    }
    println!("{result}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    ensure!(
        args.len() == 4,
        "usage: quant_sensitivity MODEL_DIR minilm|e5 none|attention|ffn|both|early|middle|late"
    );
    let kind = match args[2].as_str() {
        "minilm" => ModelKind::MiniLm,
        "e5" => ModelKind::MultilingualE5Small,
        _ => anyhow::bail!("unsupported model"),
    };
    run(Path::new(&args[1]), kind, &args[3])
}

#[cfg(test)]
mod tests {
    use super::selected;

    #[test]
    fn projection_groups_do_not_overlap() {
        let attention = "encoder.layer.0.attention.output.dense.weight";
        let ffn = "encoder.layer.0.output.dense.weight";
        assert!(selected(attention, "attention", 6));
        assert!(!selected(attention, "ffn", 6));
        assert!(!selected(ffn, "attention", 6));
        assert!(selected(ffn, "ffn", 6));
        assert!(!selected(
            "encoder.layer.0.output.LayerNorm.weight",
            "both",
            6
        ));
        assert!(selected("encoder.layer.0.output.dense.weight", "early", 6));
        assert!(!selected("encoder.layer.3.output.dense.weight", "early", 6));
        assert!(selected("encoder.layer.3.output.dense.weight", "middle", 6));
        assert!(selected("encoder.layer.5.output.dense.weight", "late", 6));
    }
}

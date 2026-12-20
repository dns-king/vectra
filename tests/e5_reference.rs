use vectra::{EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig};

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR and VECTRA_E5_REFERENCE_JSONL from tools/reference_e5.py"]
fn candle_matches_cpu_reference() -> anyhow::Result<()> {
    let dir = std::path::PathBuf::from(std::env::var("VECTRA_E5_MODEL_DIR")?);
    let reference_path = std::env::var("VECTRA_E5_REFERENCE_JSONL")?;
    let rows: Vec<serde_json::Value> = std::fs::read_to_string(reference_path)?
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()?;
    let texts: Vec<String> = rows
        .iter()
        .map(|row| {
            row["text"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| anyhow::anyhow!("missing reference text"))
        })
        .collect::<anyhow::Result<_>>()?;
    let mut config = RuntimeConfig::for_model(ModelKind::MultilingualE5Small);
    config.model_dir = Some(dir.clone());
    config.offline = true;
    let runtime = EmbeddingRuntime::load_model(config, ModelKind::MultilingualE5Small)?;
    let candle = runtime.embed_batch_with_role(&texts, EmbeddingRole::Query)?;
    let tokenizer = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut global_max = 0.0f64;
    for ((text, reference), actual) in texts.iter().zip(&rows).zip(&candle) {
        let encoding = tokenizer
            .encode(format!("query: {text}"), true)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ref_ids: Vec<u32> = reference["token_ids"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing token IDs"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .map(|n| n as u32)
                    .ok_or_else(|| anyhow::anyhow!("bad token ID"))
            })
            .collect::<anyhow::Result<_>>()?;
        assert_eq!(encoding.get_ids(), &ref_ids[..encoding.len()]);
        let values: Vec<f64> = reference["embedding"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing embedding"))?
            .iter()
            .map(|v| v.as_f64().ok_or_else(|| anyhow::anyhow!("bad embedding")))
            .collect::<anyhow::Result<_>>()?;
        assert_eq!(values.len(), actual.values.len());
        let max_abs = values
            .iter()
            .zip(&actual.values)
            .map(|(a, b)| (a - *b as f64).abs())
            .fold(0.0f64, f64::max);
        let cosine: f64 = values
            .iter()
            .zip(&actual.values)
            .map(|(a, b)| a * *b as f64)
            .sum();
        global_max = global_max.max(max_abs);
        assert!(
            max_abs <= 1e-6,
            "reference max absolute difference: {max_abs}"
        );
        assert!(cosine >= 0.999999, "reference cosine: {cosine}");
    }
    eprintln!(
        "reference parity: {} rows, max absolute difference {global_max:.3e}",
        rows.len()
    );
    Ok(())
}

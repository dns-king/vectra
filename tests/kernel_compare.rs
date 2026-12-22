use anyhow::Result;
use vectra::{
    BatchingConfig, BatchingStrategy, EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig,
};

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR and local E5 artifacts"]
fn e5_fused_pooling_matches_candle_end_to_end() -> Result<()> {
    let dir = std::env::var("VECTRA_E5_MODEL_DIR")?;
    let mut runtime = EmbeddingRuntime::load_model(
        RuntimeConfig {
            model_dir: Some(dir.into()),
            offline: true,
            ..RuntimeConfig::default()
        },
        ModelKind::MultilingualE5Small,
    )?;
    let texts: Vec<String> = std::fs::read_to_string("benchmarks/fixtures/e5_medium.txt")?
        .lines()
        .take(16)
        .map(str::to_owned)
        .collect();
    let batching = BatchingConfig {
        strategy: BatchingStrategy::Sequential,
        batch_size: 4,
        bucket_window_size: 16,
    };
    let baseline = runtime.embed_texts_with_strategy(&texts, EmbeddingRole::Passage, batching)?;
    runtime.set_experimental_fused_pooling(true);
    let candidate = runtime.embed_texts_with_strategy(&texts, EmbeddingRole::Passage, batching)?;
    let mut max_abs = 0.0f32;
    for (left, right) in baseline.iter().zip(&candidate) {
        for (&a, &b) in left.values.iter().zip(&right.values) {
            max_abs = max_abs.max((a - b).abs());
        }
    }
    println!("E5 medium fused pooling max absolute embedding difference: {max_abs:e}");
    assert!(max_abs <= 1e-5, "fused pooling numerical mismatch");
    Ok(())
}

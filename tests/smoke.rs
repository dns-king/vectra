use vectra::{DIMENSION, EmbeddingRuntime, RuntimeConfig};

#[test]
#[ignore = "requires VECTRA_MODEL_DIR with config.json, tokenizer.json, and model.safetensors"]
fn cpu_model_smoke() -> anyhow::Result<()> {
    let dir = std::env::var("VECTRA_MODEL_DIR")?;
    let runtime = EmbeddingRuntime::load(RuntimeConfig {
        model_dir: Some(dir.into()),
        offline: true,
        ..Default::default()
    })?;
    assert_eq!(runtime.metadata().device, "cpu");
    assert_eq!(runtime.metadata().source, "local_directory");
    assert!(runtime.metadata().revision.is_none());
    assert!(!runtime.metadata().artifacts.overall_sha256.is_empty());
    if runtime.metadata().artifacts.overall_sha256 == vectra::PINNED_ARTIFACT_SHA256 {
        assert_eq!(
            runtime.metadata().artifact_equivalent_revision.as_deref(),
            Some(vectra::MODEL_REVISION)
        );
    }
    let single = runtime.embed("A short sentence")?;
    let batch = runtime.embed_batch(&["A short sentence".into(), "Another sentence".into()])?;
    let repeat = runtime.embed("A short sentence")?;
    for (a, b) in single.values.iter().zip(&repeat.values) {
        assert!((a - b).abs() <= 1e-6);
    }
    assert_eq!(batch.len(), 2);
    for embedding in [&single, &batch[0], &batch[1]] {
        assert_eq!(embedding.values.len(), DIMENSION);
        assert!(embedding.values.iter().all(|v| v.is_finite()));
        let norm = embedding
            .values
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
    }
    let max_difference = single
        .values
        .iter()
        .zip(&batch[0].values)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(
        max_difference < 1e-4,
        "single vs batch max difference: {max_difference}"
    );
    Ok(())
}

#[test]
#[ignore = "requires pinned model artifacts previously acquired in HF_HOME"]
fn pinned_revision_offline_smoke() -> anyhow::Result<()> {
    let runtime = EmbeddingRuntime::load(RuntimeConfig {
        offline: true,
        ..Default::default()
    })?;
    assert_eq!(
        runtime.metadata().revision.as_deref(),
        Some(vectra::MODEL_REVISION)
    );
    assert_eq!(runtime.metadata().source, "hugging_face_commit");
    assert_eq!(runtime.metadata().verification, "commit_path_and_sha256");
    let first = runtime.embed("A reproducible sentence")?;
    let second = runtime.embed("A reproducible sentence")?;
    let batch =
        runtime.embed_batch(&["A reproducible sentence".into(), "Another sentence".into()])?;
    assert_eq!(first.values.len(), DIMENSION);
    for (a, b) in first.values.iter().zip(&second.values) {
        assert!((a - b).abs() <= 1e-6);
    }
    for (a, b) in first.values.iter().zip(&batch[0].values) {
        assert!((a - b).abs() <= 1e-4);
    }
    Ok(())
}

#[test]
#[ignore = "requires VECTRA_PINNED_MODEL_DIR containing the pinned revision artifacts"]
fn pinned_artifact_local_smoke() -> anyhow::Result<()> {
    let dir = std::env::var("VECTRA_PINNED_MODEL_DIR")?;
    let runtime = EmbeddingRuntime::load(RuntimeConfig {
        model_dir: Some(dir.into()),
        offline: true,
        ..Default::default()
    })?;
    assert_eq!(
        runtime.metadata().artifacts.overall_sha256,
        vectra::PINNED_ARTIFACT_SHA256
    );
    assert_eq!(
        runtime.metadata().artifact_equivalent_revision.as_deref(),
        Some(vectra::MODEL_REVISION)
    );
    assert!(runtime.metadata().revision.is_none());
    let first = runtime.embed("Pinned artifact verification")?;
    let batch = runtime.embed_batch(&[
        "Pinned artifact verification".into(),
        "Different input".into(),
    ])?;
    assert_eq!(first.values.len(), DIMENSION);
    for (a, b) in first.values.iter().zip(&batch[0].values) {
        assert!((a - b).abs() <= 1e-4);
    }
    Ok(())
}

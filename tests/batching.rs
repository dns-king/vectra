use anyhow::Result;
use vectra::{
    BatchingConfig, BatchingStrategy, EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig,
};

fn check_model(variable: &str, kind: ModelKind) -> Result<()> {
    let config = RuntimeConfig {
        model_dir: Some(std::env::var(variable)?.into()),
        offline: true,
        ..RuntimeConfig::default()
    };
    let runtime = EmbeddingRuntime::load_model(config, kind)?;
    let texts: Vec<String> = [
        "A short sentence.",
        "This is a longer sentence about machine learning and natural language understanding across different languages.",
        "One.",
        "Another medium length passage discussing transformer inference on a CPU.",
        "Tiny.",
        "Η μηχανική μάθηση επεξεργάζεται κείμενο.",
        "One.",
    ].into_iter().map(str::to_owned).collect();
    let sequential = BatchingConfig {
        strategy: BatchingStrategy::Sequential,
        batch_size: 2,
        bucket_window_size: 4,
    };
    let bucketed = BatchingConfig {
        strategy: BatchingStrategy::LengthBucketed,
        ..sequential
    };
    let (baseline, sequential_profile) =
        runtime.embed_texts_profiled(&texts, EmbeddingRole::Query, sequential)?;
    let (reordered, bucket_profile) =
        runtime.embed_texts_profiled(&texts, EmbeddingRole::Query, bucketed)?;
    let (repeated, repeated_profile) =
        runtime.embed_texts_profiled(&texts, EmbeddingRole::Query, bucketed)?;
    assert_eq!(
        sequential_profile.tokenization_windows,
        bucket_profile.tokenization_windows
    );
    assert_eq!(sequential_profile.tokenization_windows, 2);
    let wide = BatchingConfig {
        bucket_window_size: 7,
        ..bucketed
    };
    let wide_embeddings = runtime.embed_texts_with_strategy(&texts, EmbeddingRole::Query, wide)?;
    assert_eq!(
        bucket_profile.batch_input_indices,
        repeated_profile.batch_input_indices
    );
    assert_eq!(
        bucket_profile.input_sequence_lengths,
        repeated_profile.input_sequence_lengths
    );
    assert_eq!(bucket_profile.actual_tokens, repeated_profile.actual_tokens);
    assert_eq!(bucket_profile.padded_tokens, repeated_profile.padded_tokens);
    assert_eq!(
        bucket_profile.actual_tokens,
        bucket_profile.input_sequence_lengths.iter().sum::<usize>()
    );
    assert_eq!(baseline.len(), texts.len());
    assert_eq!(reordered.len(), texts.len());
    assert!(bucket_profile.padding_ratio() <= sequential_profile.padding_ratio());
    let mut indices: Vec<usize> = bucket_profile
        .batch_input_indices
        .iter()
        .flatten()
        .copied()
        .collect();
    indices.sort_unstable();
    assert_eq!(indices, (0..texts.len()).collect::<Vec<_>>());
    for (text, ((normal, sorted), again)) in texts
        .iter()
        .zip(baseline.iter().zip(&reordered).zip(&repeated))
    {
        let single = runtime.embed_with_role(text, EmbeddingRole::Query)?;
        for (a, (b, c)) in normal
            .values
            .iter()
            .zip(sorted.values.iter().zip(&single.values))
        {
            assert!((a - b).abs() < 1e-4, "bucketed mismatch");
            assert!((a - c).abs() < 1e-4, "single mismatch");
        }
        for (a, b) in sorted.values.iter().zip(&again.values) {
            assert!((a - b).abs() < 1e-6, "repeat mismatch");
        }
    }
    for (a, b) in reordered.iter().zip(&wide_embeddings) {
        for (x, y) in a.values.iter().zip(&b.values) {
            assert!((x - y).abs() < 1e-4, "window mismatch");
        }
    }
    assert_eq!(reordered[2].values, reordered[6].values);
    assert!(
        runtime
            .embed_texts_with_strategy(&[], EmbeddingRole::Query, bucketed)?
            .is_empty()
    );
    Ok(())
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR"]
fn e5_batching() -> Result<()> {
    check_model("VECTRA_E5_MODEL_DIR", ModelKind::MultilingualE5Small)
}

#[test]
#[ignore = "requires VECTRA_MODEL_DIR"]
fn minilm_batching() -> Result<()> {
    check_model("VECTRA_MODEL_DIR", ModelKind::MiniLm)
}

#[test]
fn invalid_batching_configuration() {
    assert!(
        BatchingConfig {
            batch_size: 0,
            ..BatchingConfig::default()
        }
        .validate()
        .is_err()
    );
    assert!(
        BatchingConfig {
            strategy: BatchingStrategy::LengthBucketed,
            batch_size: 8,
            bucket_window_size: 4,
        }
        .validate()
        .is_err()
    );
}

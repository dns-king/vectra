use anyhow::{Result, ensure};
use vectra::{
    BackendKind, BatchingConfig, BatchingStrategy, EmbeddingRole, EmbeddingRuntime, ModelKind,
    RuntimeConfig,
};

fn compare(kind: ModelKind, variable: &str, candidate: BackendKind) -> Result<()> {
    let directory = std::env::var(variable)?;
    let config = RuntimeConfig {
        model_dir: Some(directory.into()),
        offline: true,
        ..RuntimeConfig::for_model(kind)
    };
    let reference = EmbeddingRuntime::load_model(config.clone(), kind)?;
    let experimental = EmbeddingRuntime::load_with_backend(config, kind, candidate)?;
    ensure!(
        reference.backend() == BackendKind::Candle && experimental.backend() == candidate,
        "backend selection mismatch"
    );
    ensure!(
        reference.metadata().artifacts == experimental.metadata().artifacts,
        "model artifact identity mismatch"
    );
    let texts = if kind == ModelKind::MiniLm {
        vec![
            "A short sentence.".to_string(),
            "Machine learning systems run locally on a CPU.".to_string(),
            "A short sentence.".to_string(),
            "Longer text about document retrieval and neural embeddings. ".repeat(30),
        ]
    } else {
        vec![
            "Machine learning systems run locally.".to_string(),
            "Wie funktioniert maschinelles Lernen?".to_string(),
            "Η μηχανική μάθηση επεξεργάζεται κείμενο.".to_string(),
            "機械学習のモデルを比較します。".to_string(),
            "למידת מכונה מעבדת טקסט.".to_string(),
            "Los modelos multilingües comparan documentos.".to_string(),
        ]
    };
    let role = EmbeddingRole::Passage;
    let mut max_abs = 0f32;
    let mut min_cosine = 1f64;
    let mut max_relative_l2 = 0f64;
    for batching in [
        BatchingConfig {
            strategy: BatchingStrategy::Sequential,
            batch_size: 1,
            bucket_window_size: 8,
        },
        BatchingConfig {
            strategy: BatchingStrategy::Sequential,
            batch_size: 4,
            bucket_window_size: 8,
        },
        BatchingConfig {
            strategy: BatchingStrategy::LengthBucketed,
            batch_size: 4,
            bucket_window_size: 8,
        },
    ] {
        let (left, _) = reference.embed_texts_profiled(&texts, role, batching)?;
        let (right, _) = experimental.embed_texts_profiled(&texts, role, batching)?;
        ensure!(
            left.len() == texts.len() && right.len() == texts.len(),
            "embedding count mismatch"
        );
        for (a, b) in left.iter().zip(&right) {
            ensure!(
                a.values.len() == 384 && b.values.len() == 384,
                "embedding dimension mismatch"
            );
            ensure!(
                a.values.iter().chain(&b.values).all(|v| v.is_finite()),
                "non-finite embedding"
            );
            let mut dot = 0f64;
            let mut aa = 0f64;
            let mut bb = 0f64;
            let mut error = 0f64;
            for (&x, &y) in a.values.iter().zip(&b.values) {
                max_abs = max_abs.max((x - y).abs());
                dot += x as f64 * y as f64;
                aa += (x as f64).powi(2);
                bb += (y as f64).powi(2);
                error += (x as f64 - y as f64).powi(2);
            }
            ensure!(
                (aa.sqrt() - 1.0).abs() < 1e-5 && (bb.sqrt() - 1.0).abs() < 1e-5,
                "embedding norm mismatch"
            );
            min_cosine = min_cosine.min(dot / (aa.sqrt() * bb.sqrt()));
            max_relative_l2 = max_relative_l2.max((error / aa).sqrt());
        }
    }
    let (abs_limit, cosine_limit, relative_limit) = match candidate {
        BackendKind::ControlledF32 => (3e-5, 0.999999, 0.0001),
        // These are conservative screening limits informed by the previous all-projection
        // Q8_0 reconstruction experiment; passing does not prove general semantic parity.
        BackendKind::ControlledQ8Contraction => (0.01, 0.9997, 0.03),
        BackendKind::Candle => (0.0, 1.0, 0.0),
    };
    eprintln!(
        "{} {}: max_abs={max_abs}, min_cosine={min_cosine}, max_relative_l2={max_relative_l2}",
        kind.name(),
        candidate.name()
    );
    ensure!(
        max_abs <= abs_limit && min_cosine >= cosine_limit && max_relative_l2 <= relative_limit,
        "backend numerical acceptance failed"
    );
    Ok(())
}

#[test]
#[ignore = "requires VECTRA_MODEL_DIR"]
fn minilm_controlled_f32() -> Result<()> {
    compare(
        ModelKind::MiniLm,
        "VECTRA_MODEL_DIR",
        BackendKind::ControlledF32,
    )
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR"]
fn e5_controlled_f32() -> Result<()> {
    compare(
        ModelKind::MultilingualE5Small,
        "VECTRA_E5_MODEL_DIR",
        BackendKind::ControlledF32,
    )
}

#[test]
#[ignore = "requires VECTRA_MODEL_DIR"]
fn minilm_q8_contraction() -> Result<()> {
    compare(
        ModelKind::MiniLm,
        "VECTRA_MODEL_DIR",
        BackendKind::ControlledQ8Contraction,
    )
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR"]
fn e5_q8_contraction() -> Result<()> {
    compare(
        ModelKind::MultilingualE5Small,
        "VECTRA_E5_MODEL_DIR",
        BackendKind::ControlledQ8Contraction,
    )
}

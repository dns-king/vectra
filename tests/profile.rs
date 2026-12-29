use anyhow::Result;
use vectra::{
    BackendKind, BatchingConfig, BatchingStrategy, EmbeddingRole, EmbeddingRuntime, ModelKind,
    RuntimeConfig,
};

#[test]
#[ignore = "requires VECTRA_MODEL_DIR with pinned MiniLM artifacts"]
fn benchmark_fixture_parity() -> Result<()> {
    let config = RuntimeConfig {
        offline: true,
        model_dir: Some(std::env::var("VECTRA_MODEL_DIR")?.into()),
        ..Default::default()
    };
    let mut reference = EmbeddingRuntime::load(config.clone())?;
    assert!(reference.set_transformer_profiling(true).is_err());
    assert_eq!(
        reference.metadata().artifacts.overall_sha256,
        vectra::PINNED_ARTIFACT_SHA256
    );
    let mut texts: Vec<String> = include_str!("../benchmarks/fixtures/sentences.txt")
        .lines()
        .chain(include_str!("../benchmarks/fixtures/long_sentences.txt").lines())
        .map(String::from)
        .collect();
    texts.push(texts[0].clone());
    texts.push("truncation example ".repeat(300));
    let role = EmbeddingRole::Passage;
    let single = BatchingConfig {
        batch_size: 1,
        ..Default::default()
    };
    let baseline = reference.embed_texts_with_strategy(&texts, role, single)?;
    for kind in [
        BackendKind::ControlledF32,
        BackendKind::ControlledQ8Contraction,
    ] {
        let mut runtime =
            EmbeddingRuntime::load_with_backend(config.clone(), ModelKind::MiniLm, kind)?;
        let q8 = kind == BackendKind::ControlledQ8Contraction;
        assert_eq!(
            runtime.metadata().quantized_projection_count,
            if q8 { 6 } else { 0 }
        );
        let mut maximum = 0f64;
        let mut cosine = 1f64;
        let mut relative = 0f64;
        for batch_size in [1, 4] {
            for strategy in [
                BatchingStrategy::Sequential,
                BatchingStrategy::LengthBucketed,
            ] {
                let batching = BatchingConfig {
                    batch_size,
                    strategy,
                    ..single
                };
                let (plain, profile) = runtime.embed_texts_profiled(&texts, role, batching)?;
                assert!(profile.traces.is_empty());
                runtime.set_transformer_profiling(true)?;
                let (traced, detail) = runtime.embed_texts_profiled(&texts, role, batching)?;
                runtime.set_transformer_profiling(false)?;
                assert_eq!(detail.traces.len(), texts.len().div_ceil(batch_size));
                assert_eq!(detail.input_sequence_lengths.last(), Some(&256));
                for (trace, lens) in detail.traces.iter().zip(&detail.batch_sequence_lengths) {
                    assert_eq!(
                        (trace.batch, trace.sequence),
                        (lens.len(), *lens.iter().max().unwrap())
                    );
                    assert_eq!((trace.hidden, trace.intermediate), (384, 1536));
                    assert_eq!(trace.layers.len(), 6);
                    for (i, l) in trace.layers.iter().enumerate() {
                        assert_eq!(l.index, i);
                        assert_eq!(l.ms.len(), 14);
                        assert!(l.inclusive_ms.is_finite() && l.inclusive_ms >= 0.);
                        assert!(l.ms.values().all(|t| t.is_finite() && *t >= 0.));
                    }
                }
                assert_eq!(plain.len(), texts.len());
                assert_eq!(traced.len(), texts.len());
                for ((a, b), c) in baseline.iter().zip(&plain).zip(&traced) {
                    assert_eq!(b.values, c.values);
                    assert_eq!(b.values.len(), 384);
                    let (mut aa, mut bb, mut dot, mut err) = (0., 0., 0., 0.);
                    for (&x, &y) in a.values.iter().zip(&b.values) {
                        let (x, y) = (x as f64, y as f64);
                        maximum = maximum.max((x - y).abs());
                        aa += x * x;
                        bb += y * y;
                        dot += x * y;
                        err += (x - y).powi(2);
                    }
                    assert!((bb.sqrt() - 1.).abs() < 1e-5);
                    cosine = cosine.min(dot / (aa * bb).sqrt());
                    relative = relative.max((err / aa).sqrt());
                }
            }
        }
        eprintln!("{kind:?}: max {maximum}, min cosine {cosine}, max relative {relative}");
        if q8 {
            assert!(maximum <= 0.01 && cosine >= 0.9997 && relative <= 0.03);
        } else {
            assert!(maximum <= 3e-5 && cosine >= 0.999999 && relative <= 0.0001);
        }
    }
    Ok(())
}

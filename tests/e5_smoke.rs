use vectra::{DIMENSION, EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig};

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR with official tokenizer artifacts"]
fn multilingual_tokenizer_reference_ids() -> anyhow::Result<()> {
    use tokenizers::{PaddingParams, PaddingStrategy, Tokenizer, TruncationParams};
    let dir = std::path::PathBuf::from(std::env::var("VECTRA_E5_MODEL_DIR")?);
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    assert_eq!(config["pad_token_id"], 0);
    let mut tokenizer =
        Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow::anyhow!("{e}"))?;
    assert_eq!(tokenizer.token_to_id("<s>"), Some(0));
    assert_eq!(tokenizer.token_to_id("<pad>"), Some(1));
    assert_eq!(tokenizer.token_to_id("</s>"), Some(2));
    tokenizer
        .with_truncation(Some(TruncationParams {
            max_length: 512,
            ..Default::default()
        }))
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    tokenizer.with_padding(Some(PaddingParams {
        strategy: PaddingStrategy::BatchLongest,
        pad_id: 1,
        pad_token: "<pad>".into(),
        ..Default::default()
    }));
    let texts = [
        "query: Hello world",
        "query: Wie funktioniert maschinelles Lernen?",
        "query: ¿Cómo funciona el aprendizaje automático?",
        "query: Πώς λειτουργεί η μηχανική μάθηση;",
        "query: 機械学習はどのように機能しますか？",
        "query: איך למידת מכונה פועלת?",
    ];
    let expected: [&[u32]; 6] = [
        &[0, 41, 1294, 12, 35378, 8999, 2],
        &[
            0, 41, 1294, 12, 4887, 83301, 6, 119230, 14388, 75438, 33, 32, 2,
        ],
        &[
            0, 41, 1294, 12, 3936, 58024, 26558, 88, 123165, 210693, 32, 2,
        ],
        &[
            0, 41, 1294, 12, 75357, 167216, 781, 52375, 5463, 38975, 3431, 25954, 74, 2,
        ],
        &[
            0, 41, 1294, 12, 6, 50866, 107528, 342, 121705, 24525, 5182, 1894, 32, 2,
        ],
        &[
            0, 41, 1294, 12, 6255, 657, 218264, 6, 224747, 124505, 609, 32, 2,
        ],
    ];
    let encodings = tokenizer
        .encode_batch(texts.to_vec(), true)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    for (encoding, expected_ids) in encodings.iter().zip(expected) {
        assert_eq!(&encoding.get_ids()[..expected_ids.len()], expected_ids);
        assert!(
            encoding.get_ids()[expected_ids.len()..]
                .iter()
                .all(|&id| id == 1)
        );
        assert_eq!(
            encoding
                .get_attention_mask()
                .iter()
                .filter(|&&v| v == 1)
                .count(),
            expected_ids.len()
        );
        assert!(encoding.get_type_ids().iter().all(|&id| id == 0));
    }
    Ok(())
}

fn runtime() -> anyhow::Result<EmbeddingRuntime> {
    let dir = std::env::var("VECTRA_E5_MODEL_DIR")?;
    let mut config = RuntimeConfig::for_model(ModelKind::MultilingualE5Small);
    config.model_dir = Some(dir.into());
    config.offline = true;
    EmbeddingRuntime::load_model(config, ModelKind::MultilingualE5Small)
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR with pinned multilingual E5 artifacts"]
fn multilingual_cpu_smoke() -> anyhow::Result<()> {
    let runtime = runtime()?;
    assert_eq!(runtime.metadata().device, "cpu");
    assert_eq!(runtime.metadata().architecture, "BertModel");
    assert_eq!(runtime.metadata().max_tokens, 512);
    let texts = [
        "How does machine learning work?",
        "Wie funktioniert maschinelles Lernen?",
        "¿Cómo funciona el aprendizaje automático?",
        "Πώς λειτουργεί η μηχανική μάθηση;",
        "機械学習はどのように機能しますか？",
        "איך למידת מכונה פועלת?",
    ]
    .map(str::to_owned);
    let lengths = runtime.token_lengths_with_role(&texts, EmbeddingRole::Query)?;
    assert_eq!(lengths.len(), texts.len());
    assert!(lengths.iter().all(|&n| n > 2 && n <= 512));
    let batch = runtime.embed_batch_with_role(&texts, EmbeddingRole::Query)?;
    assert_eq!(batch.len(), texts.len());
    for (text, embedding) in texts.iter().zip(&batch) {
        assert_eq!(embedding.values.len(), DIMENSION);
        assert!(embedding.values.iter().all(|v| v.is_finite()));
        let norm = embedding
            .values
            .iter()
            .map(|v| (*v as f64).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() <= 1e-5);
        let single = runtime.embed_with_role(text, EmbeddingRole::Query)?;
        let max_difference = single
            .values
            .iter()
            .zip(&embedding.values)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            max_difference <= 1e-4,
            "single/batch difference for {text}: {max_difference}"
        );
    }
    let query = runtime.embed_with_role(&texts[0], EmbeddingRole::Query)?;
    let passage = runtime.embed_with_role(&texts[0], EmbeddingRole::Passage)?;
    assert!(
        query
            .values
            .iter()
            .zip(&passage.values)
            .any(|(a, b)| (a - b).abs() > 1e-6)
    );
    assert!(
        runtime
            .embed_with_role("query: already prefixed", EmbeddingRole::Query)
            .is_err()
    );
    Ok(())
}

#[test]
#[ignore = "requires E5 artifacts in the selected HF_HOME cache"]
fn multilingual_offline_cache_smoke() -> anyhow::Result<()> {
    let mut config = RuntimeConfig::for_model(ModelKind::MultilingualE5Small);
    config.offline = true;
    let runtime = EmbeddingRuntime::load_model(config, ModelKind::MultilingualE5Small)?;
    assert_eq!(
        runtime.metadata().revision.as_deref(),
        Some(vectra::E5_MODEL_REVISION)
    );
    assert_eq!(
        runtime.embed("A multilingual query")?.values.len(),
        DIMENSION
    );
    Ok(())
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR; small semantic diagnostic, not a quality benchmark"]
fn multilingual_semantic_diagnostic() -> anyhow::Result<()> {
    let runtime = runtime()?;
    let fixture: serde_json::Value =
        serde_json::from_slice(&std::fs::read("tests/fixtures/e5_retrieval.json")?)?;
    let passages: Vec<String> = fixture["passages"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing passages"))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| anyhow::anyhow!("invalid passage"))
        })
        .collect::<anyhow::Result<_>>()?;
    let queries = fixture["queries"]
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("missing queries"))?;
    let query_texts: Vec<String> = queries
        .iter()
        .map(|v| {
            v["text"]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| anyhow::anyhow!("invalid query"))
        })
        .collect::<anyhow::Result<_>>()?;
    let passage_embeddings = runtime.embed_batch_with_role(&passages, EmbeddingRole::Passage)?;
    let query_embeddings = runtime.embed_batch_with_role(&query_texts, EmbeddingRole::Query)?;
    let mut correct = 0usize;
    let mut reciprocal_rank = 0.0;
    for (query, label) in query_embeddings.iter().zip(queries) {
        let expected = label["expected"]
            .as_u64()
            .ok_or_else(|| anyhow::anyhow!("invalid label"))? as usize;
        let mut scores: Vec<(usize, f32)> = passage_embeddings
            .iter()
            .enumerate()
            .map(|(i, passage)| {
                (
                    i,
                    query
                        .values
                        .iter()
                        .zip(&passage.values)
                        .map(|(a, b)| a * b)
                        .sum(),
                )
            })
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let rank = scores
            .iter()
            .position(|(index, _)| *index == expected)
            .ok_or_else(|| anyhow::anyhow!("label out of range"))?
            + 1;
        correct += usize::from(rank == 1);
        reciprocal_rank += 1.0 / rank as f64;
    }
    eprintln!(
        "small diagnostic: Recall@1={:.3}, MRR={:.3} ({} queries, {} passages)",
        correct as f64 / queries.len() as f64,
        reciprocal_rank / queries.len() as f64,
        queries.len(),
        passages.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires VECTRA_E5_MODEL_DIR; verifies benchmark lengths with the runtime tokenizer"]
fn multilingual_benchmark_fixture_lengths() -> anyhow::Result<()> {
    let runtime = runtime()?;
    for (group, low, high) in [("short", 1, 64), ("medium", 65, 256), ("long", 257, 512)] {
        let path = format!("benchmarks/fixtures/e5_{group}.txt");
        let texts: Vec<String> = std::fs::read_to_string(path)?
            .lines()
            .map(str::to_owned)
            .collect();
        assert_eq!(texts.len(), 12);
        let lengths = runtime.token_lengths_with_role(&texts, EmbeddingRole::Passage)?;
        assert!(
            lengths.iter().all(|&n| (low..=high).contains(&n)),
            "{group}: {lengths:?}"
        );
        if group == "long" {
            assert!(lengths.iter().all(|&n| n >= 380));
        }
    }
    Ok(())
}

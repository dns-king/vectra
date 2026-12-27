use anyhow::{Result, bail};
use vectra::{EmbeddingRole, EmbeddingRuntime, ModelKind, RuntimeConfig};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (kind, question, documents) = match args.next().as_deref() {
        None | Some("minilm") => (
            ModelKind::MiniLm,
            "How can I improve CPU inference performance?",
            [
                "Optimizing matrix multiplication can accelerate neural network execution on CPUs.",
                "Length-aware batching reduces unnecessary padding during transformer inference.",
                "The restaurant serves traditional Italian cuisine.",
                "The weather is expected to remain sunny tomorrow.",
            ],
        ),
        Some("e5") => (
            ModelKind::MultilingualE5Small,
            "How can I reduce transformer inference latency?",
            [
                "The restaurant serves traditional Italian cuisine.",
                "Kürzere Eingaben können die Latenz bei der Transformer-Inferenz reduzieren.",
                "Agrupar textos de longitud similar reduce el relleno durante la inferencia.",
                "明日は晴れるでしょう。",
            ],
        ),
        _ => bail!("expected minilm or e5"),
    };
    let mut config = RuntimeConfig::for_model(kind);
    if let Some(directory) = args.next() {
        config.model_dir = Some(directory.into());
        config.offline = true;
    }
    if args.next().is_some() {
        bail!("usage: semantic_search [minilm|e5] [MODEL_DIR]");
    }

    let runtime = EmbeddingRuntime::load_model(config, kind)?;
    let query = runtime.embed_with_role(question, EmbeddingRole::Query)?;
    let texts = documents.map(String::from);
    let passages = runtime.embed_batch_with_role(&texts, EmbeddingRole::Passage)?;

    // Both vectors have unit length, so their dot product is cosine similarity.
    let mut hits: Vec<_> = passages
        .iter()
        .zip(&texts)
        .map(|(passage, text)| {
            let score = query
                .values
                .iter()
                .zip(&passage.values)
                .map(|(a, b)| a * b)
                .sum::<f32>();
            (score, text)
        })
        .collect();
    hits.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (score, text) in hits {
        println!("{score:.4}  {text}");
    }
    Ok(())
}

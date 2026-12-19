# VECTRA

VECTRA is a CPU-only Rust library and CLI for 384-dimensional sentence embeddings from `sentence-transformers/all-MiniLM-L6-v2` and `intfloat/multilingual-e5-small`. It uses Candle 0.11.1 for F32 BERT inference, Hugging Face Tokenizers for model-specific truncation and dynamic padding, masked mean pooling, and L2 normalization. It needs no GPU or CUDA.

## Build and model acquisition

Install stable Rust with the MSVC target and Windows C++ build tools. Run `cargo build --release`. The first command without `--model-dir` downloads required artifacts through `hf-hub` and caches them. MiniLM defaults to immutable revision `0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8`; multilingual E5 defaults to `614241f622f53c4eeff9890bdc4f31cfecc418b3`. Override with `--revision` only when deliberately testing another immutable commit. E5 acquisition includes the configuration, tokenizer JSON, Safetensors weights, and four small tokenizer/pooling configuration files. The standalone SentencePiece file is not loaded because `tokenizer.json` contains the Unigram tokenizer.

For a local model directory, pass `--model-dir PATH --offline`. Without a local directory, `--offline` reads the Hugging Face cache at the selected revision and fails if a required file is missing. Set `HF_HOME` to choose an isolated cache for both acquisition and offline inference. The exact-commit snapshot resolver works with caches acquired by the Rust or Python Hub clients, including Python caches without a `refs/<commit>` file. Pinned artifacts are checked against known SHA-256 fingerprints before model initialization. Local files are fingerprinted, but no repository revision is inferred from their contents. No model files are stored in this repository.

## CLI

```powershell
cargo run --release -- embed --text "Example sentence"
cargo run --release -- models list
cargo run --release -- embed --model multilingual-e5-small --role query --text "Wie funktioniert maschinelles Lernen?"
cargo run --release -- embed --model multilingual-e5-small --role passage --input-file documents.txt --output embeddings.jsonl --batch-size 4
cargo run --release -- --model-dir C:\models\all-MiniLM-L6-v2 --offline embed --input-file texts.txt --output embeddings.jsonl --batch-size 8
cargo run --release -- bench --input-file benchmarks/fixtures/sentences.txt --batch-sizes 1,2,4,8 --warmup 5 --iterations 20 --trials 3 --output benchmark.jsonl
```

For E5, `query` prepends `query: ` and `passage` prepends `passage: `. The existing `embed()` API and CLI default to the query role for E5; MiniLM ignores the role and retains its original input behavior. Use query for symmetric similarity and clustering. Already-prefixed E5 text is rejected to prevent accidental double prefixes. MiniLM has a 256-token limit and WordPiece tokenizer; E5 has a 512-token limit and XLM-R Unigram tokenizer. The actual E5 tokenizer uses `<pad>` ID 1 even though the model config says `pad_token_id` 0. Attention masks and dynamic padding follow the tokenizer. See [E5 validation](docs/MULTILINGUAL_E5.md).

Embedding output is JSONL with `text` and `embedding`. Benchmark output is JSONL with per-trial and aggregate latencies, P50, P95, throughput, token lengths, batch composition, padding ratios, artifact fingerprints, source and revision status, configuration order, loading time, build profile, CPU, RAM, and Rust version. Defaults are 5 warm-up batches, 3 trials, and at least 20 measured batches per trial. Each batch size processes the same repeated input dataset. Loading is separate from inference timing. Batch latency includes tokenization. Use release mode for meaningful measurements. See [the initial baseline](docs/BENCHMARK_BASELINE.md), [the MiniLM length and order study](docs/BENCHMARK_LENGTH_ORDER_STUDY.md), [the E5 acquisition and characterization study](docs/MILESTONE_2_1.md), [the medium E5 CPU telemetry study](docs/MILESTONE_2_2.md), and [its LibreHardwareMonitor repeat](docs/E5_MEDIUM_LHM_REPEAT.md).

## Library

```rust
use vectra::{EmbeddingRuntime, RuntimeConfig};

fn main() -> anyhow::Result<()> {
    let runtime = EmbeddingRuntime::load(RuntimeConfig::default())?;
    let embedding = runtime.embed("Example sentence")?;
    assert_eq!(embedding.values.len(), runtime.dimension());
    let batch = runtime.embed_batch(&["one".into(), "two".into()])?;
    assert_eq!(batch.len(), 2);
    Ok(())
}
```

For E5, use `EmbeddingRuntime::load_model(RuntimeConfig::for_model(ModelKind::MultilingualE5Small), ModelKind::MultilingualE5Small)` and `embed_with_role(text, EmbeddingRole::Query)` or `embed_batch_with_role(texts, EmbeddingRole::Passage)`. Set `model_dir` and `offline` on that configuration for local execution. `metadata()` reports architecture, tokenizer, revision provenance, device, dimensions, maximum tokens, and SHA-256 fingerprints.

An empty batch returns an empty vector. Empty or whitespace-only texts are rejected. Zero-norm and non-finite outputs are errors.

## Validation

Run `cargo fmt -- --check`, `cargo check`, `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo build --release`. Ordinary tests do not download weights. MiniLM's ignored local smoke test requires `$env:VECTRA_MODEL_DIR`; E5's ignored tests require `$env:VECTRA_E5_MODEL_DIR`. Run `cargo test --test e5_smoke -- --ignored --nocapture` for E5 model tests. `cargo test --test e5_reference -- --ignored --nocapture` also requires `$env:VECTRA_E5_REFERENCE_JSONL`, produced by the optional `tools/reference_e5.py` with installed Transformers and PyTorch CPU. Cache-based offline tests require prior acquisition. `examples/hub_probe.rs` is an opt-in network diagnostic; use `tools/run_hub_probe.ps1` with an isolated cache and a process deadline, since the locked Hub client does not expose a whole-transfer deadline. For the E5 workload study, generate fixtures with `python tools/make_e5_benchmark_fixtures.py --tokenizer PATH_TO_TOKENIZER_JSON`, then run `tools/run_e5_study.ps1 -OutputDir .hf-e5-study-repeat1` after `cargo build --release`. Choose a new output directory for each run; the script refuses to overwrite existing results.

## Limits

Only these two pinned model architectures have been tested. The API uses F32 CPU inference. The benchmark is a baseline, not a cross-model performance claim. Local model directories have artifact hashes but unknown repository provenance. No quantization, GPU execution, vector indexing, or thread tuning is included.

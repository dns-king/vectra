# VECTRA

VECTRA is a CPU-only Rust library and CLI for 384-dimensional sentence embeddings from `sentence-transformers/all-MiniLM-L6-v2`. It uses Candle 0.11.1 for F32 BERT inference, Hugging Face Tokenizers for 256-wordpiece truncation and dynamic padding, masked mean pooling, and L2 normalization. This first version establishes a measurable baseline on Windows x86-64; it needs no GPU or CUDA.

## Build and model acquisition

Install stable Rust with the MSVC target and Windows C++ build tools. Run `cargo build --release`. The first command without `--model-dir` downloads `config.json`, `tokenizer.json`, and `model.safetensors` through `hf-hub` and caches them. The default model revision is pinned to `0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8`, which contains Safetensors weights. Override it with `--revision` if needed. The official Candle example instead defaults to `refs/pr/21`; VECTRA uses the pinned commit for reproducibility.

For a local directory containing those three files, pass `--model-dir PATH --offline`. Without a local directory, `--offline` reads the Hugging Face cache at the selected revision and fails if a file is missing. Set `HF_HOME` to choose an isolated cache for both acquisition and offline inference. No model files are stored in this repository.

## CLI

```powershell
cargo run --release -- embed --text "Example sentence"
cargo run --release -- --model-dir C:\models\all-MiniLM-L6-v2 --offline embed --input-file texts.txt --output embeddings.jsonl --batch-size 8
cargo run --release -- bench --input-file benchmarks/fixtures/sentences.txt --batch-sizes 1,2,4,8 --warmup 5 --iterations 20 --trials 3 --output benchmark.jsonl
```

Embedding output is JSONL with `text` and `embedding`. Benchmark output is JSONL with per-trial and aggregate latencies, P50, P95, throughput, token lengths, artifact fingerprints, source and revision status, configuration order, loading time, build profile, CPU, RAM, and Rust version. Defaults are 5 warm-up batches, 3 trials, and at least 20 measured batches per trial. Each batch size processes the same repeated input dataset. Loading is separate from inference timing. Use release mode for meaningful measurements. See [the initial baseline](docs/BENCHMARK_BASELINE.md) and [the short/long order study](docs/BENCHMARK_LENGTH_ORDER_STUDY.md).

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

An empty batch returns an empty vector. Empty or whitespace-only texts are rejected. Zero-norm and non-finite outputs are errors.

## Validation

Run `cargo fmt -- --check`, `cargo check`, `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo build --release`. Unit tests use synthetic tensors and do not download weights. The ignored local smoke test requires a model directory: set `$env:VECTRA_MODEL_DIR` in PowerShell and run `cargo test --test smoke cpu_model_smoke -- --ignored --nocapture`. A second ignored test checks pinned-revision offline loading if the Rust Hugging Face cache has been populated.

## Limits

Only the specified MiniLM BERT model is supported. The API uses F32 CPU inference. The benchmark uses a fixed workload for each batch size and is a baseline, not a performance comparison. No quantization, GPU execution, vector indexing, or thread tuning is included.

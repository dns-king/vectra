# VECTRA

VECTRA is a CPU-first Rust library and CLI for normalized 384-dimensional sentence embeddings. It runs the pinned `sentence-transformers/all-MiniLM-L6-v2` and `intfloat/multilingual-e5-small` BERT checkpoints with Candle, F32 precision, masked mean pooling, and L2 normalization. It supports local model directories, Hugging Face caching, and offline inference.

## Build and models

Install stable Rust with the Windows MSVC build tools, then run `cargo build --release`. The first online model load acquires the required files through `hf-hub`. Use `--model-dir PATH --offline` for an existing local model directory, or set `HF_HOME` and use `--offline` to load the exact cached revision. Model weights are not stored in this repository.

MiniLM uses a WordPiece tokenizer and a 256-token limit. E5 uses the provided XLM-R Unigram tokenizer and a 512-token limit. E5 query inputs receive `query: `; passage inputs receive `passage: `. The default role is query. Pass raw text rather than adding a prefix yourself.

## CLI

```powershell
cargo run --release -- models list
cargo run --release -- embed --text "Example sentence"
cargo run --release -- embed --model multilingual-e5-small --role query --text "Wie funktioniert maschinelles Lernen?"
cargo run --release -- embed --model multilingual-e5-small --role passage --input-file documents.txt --output embeddings.jsonl --batch-size 4 --batching-strategy length-bucketed --bucket-window-size 64
cargo run --release -- bench --model multilingual-e5-small --role passage --input-file benchmarks/fixtures/e5_short.txt --batch-sizes 1,2,4,8 --batching-strategies sequential,length-bucketed --output benchmark.jsonl
```

Embedding output is JSONL with the original text and its embedding. Sequential batching is the default. Length bucketing sorts inputs within bounded tokenizer windows, pads each batch to its longest sequence, and restores input order. Both strategies tokenize the same input windows. Benchmark JSONL records model and dataset fingerprints, batch composition, timing, throughput, padding, and configuration order. Use release builds for performance measurements.

## Library

```rust
use vectra::{EmbeddingRuntime, RuntimeConfig};

fn main() -> anyhow::Result<()> {
    let runtime = EmbeddingRuntime::load(RuntimeConfig::default())?;
    let embedding = runtime.embed("Example sentence")?;
    assert_eq!(embedding.values.len(), runtime.dimension());
    Ok(())
}
```

For E5, load `ModelKind::MultilingualE5Small` with `EmbeddingRuntime::load_model`, then call `embed_with_role` or `embed_batch_with_role`. For length-aware processing, call `embed_texts_with_strategy` with `BatchingConfig { strategy: BatchingStrategy::LengthBucketed, batch_size: 4, bucket_window_size: 64 }`. `embed_texts_profiled` also returns stage timings and padding counts.

An experimental backend seam now permits `EmbeddingRuntime::load_with_backend(config, model_kind, BackendKind::ControlledF32)` or `BackendKind::ControlledQ8Contraction`. The controlled path uses Candle tensor primitives and the same preprocessing and pooling; the Q8 variant quantizes only feed-forward contraction weights once at load. `embed` and `bench` expose a hidden `--experimental-backend controlled-f32` or `controlled-q8-contraction` option. Omitting it preserves the existing Candle F32 default. Backend identity and weight-conversion data appear in model metadata. These paths are research options, not performance defaults. The independent ONNX Runtime CPU control is an isolated Python research script, not a VECTRA runtime backend; see [RESULTS.md](RESULTS.md).

`vectra::cpu::detect()` reports host instruction-set availability. It does not change Candle's backend. Benchmark JSONL reports pooling and normalization timings separately while preserving the prior combined timing field. `cargo run --release --example kernel_probe` runs a synthetic kernel experiment. For controlled end-to-end studies, `embed` and `bench` accept the hidden `--experimental-fused-pooling` switch; benchmark records identify the selected pooling kernel. Candle remains the default. The opt-in path has passed E5 medium-input numerical checks, but its end-to-end performance benefit is not established; see `RESULTS.md`.

## Validation and results

Run `cargo fmt -- --check`, `cargo check`, `cargo test`, `cargo clippy --all-targets -- -D warnings`, and `cargo build --release`. Ordinary tests do not download model files. Model-dependent tests are explicitly ignored until the model directory environment variables are set. The optional `tools/reference_e5.py` compares E5 output with a CPU reference and is not a production dependency.

Measured results and their limits are in [RESULTS.md](RESULTS.md). Throughput varies by workload and host state; the reported numbers are observations from one local CPU system, not general performance guarantees.

## Quantization research tools

`vectra::quantization` provides a deterministic symmetric INT8 numerical reference and reconstruction error metrics. `cargo run --release --example quant_matmul_probe` screens Candle Q8_0 matmul against F32 on synthetic projection shapes. `cargo run --release --example quant_sensitivity -- MODEL_DIR e5 both` runs the model weight-reconstruction sensitivity harness with local E5 artifacts; use `minilm` for MiniLM. These standalone research tools do not change the default Candle F32 path. The separate opt-in Q8 contraction backend is described above. The latest screening data and limitations are summarized in [RESULTS.md](RESULTS.md).

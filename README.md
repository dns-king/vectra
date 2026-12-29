# VECTRA

**CPU-first sentence embeddings in Rust** · Candle 0.11.1 · 384 dimensions · Active development

VECTRA turns text into unit vectors for semantic search. Run MiniLM or multilingual E5 from the CLI, or load a model once and reuse it from Rust. Both work offline with local artifacts.

VECTRA also serves as a test bed for CPU inference. On a Core i5-12450H, increasing MiniLM’s batch size from 1 to 8 raised throughput from **60.63 to 106.45 documents/s** while P95 batch latency rose from **19.36 to 78.66 ms**. The [measurements](RESULTS.md) show how sequence length, CPU placement and numerical precision affect the trade-off.

[Quick start](#quick-start) · [Semantic search](#semantic-search) · [Performance](#performance) · [Numerical checks](#numerical-checks)

## Architecture

![Text receives model-specific prefixes, tokenization and truncation. VECTRA plans and pads batches, runs one BERT backend, pools unmasked tokens, normalizes each vector and restores input order before returning Rust vectors or JSONL.](assets/architecture.svg)

Length bucketing groups similar token counts within a bounded window. Each batch pads to its longest sequence. The same mask excludes padding from attention and mean pooling. Restoring input order after normalization keeps each vector paired with its source text.

All three paths share this pipeline. **Candle F32** is the default. The experimental controlled encoder exposes each projection, so the Q8_0 variant can quantize only the feed-forward contraction weights once at load. Attention, expansion and normalization stay in F32.

## Quick start

Install stable Rust and the MSVC C++ build tools on Windows. In PowerShell with Git installed, run

```powershell
git clone https://github.com/dns-king/vectra.git
Set-Location vectra
cargo build --release
$exe = ".\target\release\vectra.exe"
& $exe --help
& $exe models list
```

The first online load downloads the pinned MiniLM artifacts through Hugging Face Hub. Inspect the vector length without printing every coordinate.

```powershell
$row = & $exe embed --text "How does batching work?" | ConvertFrom-Json
$row.embedding.Count
```

Each JSONL record contains the original text and a 384-element, L2-normalized embedding. With the same cache available, embed one document per line offline.

```powershell
& $exe --offline embed --input-file benchmarks/fixtures/sentences.txt --batch-size 4 --output embeddings.jsonl
```

For a local snapshot, replace the directory below with one containing `config.json`, `tokenizer.json` and `model.safetensors`.

```powershell
& $exe --offline --model-dir .\models\minilm embed --text "Local inference"
```

## Semantic search

[The Rust example](examples/semantic_search.rs) embeds one query and four passages, then sorts their dot products. For unit vectors, the dot product equals cosine similarity. No index is needed for four documents.

```powershell
cargo run --release --example semantic_search -- minilm
```

For “How can I improve CPU inference performance?” the local release build printed

```text
0.5215  Optimizing matrix multiplication can accelerate neural network execution on CPUs.
0.2869  Length-aware batching reduces unnecessary padding during transformer inference.
0.0601  The restaurant serves traditional Italian cuisine.
-0.0165  The weather is expected to remain sunny tomorrow.
```

### Multilingual retrieval

```powershell
cargo run --release --example semantic_search -- e5
```

For “How can I reduce transformer inference latency?” E5 ranked a German passage first. The example passes raw text to the query and passage APIs so the runtime adds each prefix once.

```text
0.8658  Kürzere Eingaben können die Latenz bei der Transformer-Inferenz reduzieren.
0.8113  Agrupar textos de longitud similar reduce el relleno durante la inferencia.
0.7344  明日は晴れるでしょう。
0.6859  The restaurant serves traditional Italian cuisine.
```

Append a local model directory after either model name to run offline. Scores are specific to each model and these four candidates.

## Performance

Measurements used release builds on Windows 11 with an Intel Core i5-12450H and 16 GB RAM. Throughput counts documents over elapsed embedding time, excluding model load. Compare configurations **within each study**.

### Transformer backends

![Median MiniLM throughput by backend. At batch 4, Candle, controlled F32 and selective Q8_0 processed 204.44, 241.00 and 240.31 short documents/s versus 7.54, 7.67 and 7.92 long documents/s.](assets/throughput.svg)

B1 and B4 denote batch sizes 1 and 4. The [backend screen](RESULTS.md#experimental-transformer-backends-and-selective-q8_0) used P-core affinity, four requested Rayon threads and three counterbalanced blocks. Each process warmed up for three batches and measured eight. The two panels use different scales.

Long inputs favored batch 1 across all three backends. Short controlled F32 batch 1 ranged from 72.75 to 139.45 documents/s. These brief runs leave the backend ranking uncertain. The independent Python ONNX Runtime control timed only pretokenized transformer execution and is excluded here.

### Batch size and latency

![MiniLM batch sizes 1, 2, 4 and 8 delivered 60.63, 84.68, 80.39 and 106.45 documents/s. P95 batch latency rose at every step.](assets/batching.svg)

The [initial MiniLM study](RESULTS.md#minilm) repeated eight short texts across 160 documents per trial after five warm-up batches. Batch 2 delivered higher throughput and lower P95 batch latency than batch 4 on this fixture. Batch latency measures a whole batch and excludes queueing.

### CPU placement

![Across four paired E5 blocks, P-core throughput ranged from 9.034 to 10.681 documents/s and unrestricted throughput from 5.675 to 6.375.](assets/placement.svg)

The [E5 placement repeat](RESULTS.md#e5-placement-repeat-with-hardware-telemetry) used medium passages, three warm-up batches and nine measured batches per process. Scheduler traces placed unrestricted execution on E cores in all four blocks. These observations cannot isolate affinity from clock, temperature or power changes.

## Numerical checks

Controlled F32 matched Candle exactly on the tested padded and truncated hidden states and on normalized embeddings across single, sequential and length-bucketed batches. The [backend tests](tests/backend_compare.rs) measured the following deviations for selective Q8_0 relative to Candle F32.

| Model | Max coordinate error | Min cosine | Max relative L2 |
| --- | ---: | ---: | ---: |
| MiniLM | 0.003645 | 0.999750 | 0.02238 |
| E5 | 0.001626 | 0.999960 | 0.00891 |

On the [six-language diagnostic](tests/fixtures/backend_geometry.json), E5 Recall@1 stayed at 10/12 and mean reciprocal rank at 0.8869. Five complete rankings changed. This small hand-written set leaves broader retrieval quality open.

## Models and CLI

| CLI model | Checkpoint | Tokenizer | Token limit |
| --- | --- | --- | ---: |
| `minilm` (default) | `sentence-transformers/all-MiniLM-L6-v2` | WordPiece | 256 |
| `multilingual-e5-small` | `intfloat/multilingual-e5-small` | XLM-R Unigram | 512 |

Both checkpoints use BERT. Limits include special tokens and any prefix. E5 defaults to `query` for similarity. Use `passage` for indexed documents. MiniLM adds no role prefix.

```powershell
& $exe embed --model multilingual-e5-small --role query --text "Wie funktioniert maschinelles Lernen?"
& $exe embed --model multilingual-e5-small --role passage --input-file benchmarks/fixtures/e5_short.txt --batch-size 4 --batching-strategy length-bucketed --bucket-window-size 64 --output passages.jsonl
```

Use `HF_HOME` to select the Hub cache. Offline cache loading requires the exact revision shown by `models list`. Local E5 snapshots also need `tokenizer_config.json`, `special_tokens_map.json`, `sentence_bert_config.json` and `1_Pooling/config.json`.

## Rust library

[The example](examples/semantic_search.rs) shows how to reuse `EmbeddingRuntime::load_model`, call `embed_with_role` and `embed_batch_with_role`, and read `Embedding.values`. For default MiniLM use `EmbeddingRuntime::load(RuntimeConfig::default())` and `embed`. Use `embed_texts_with_strategy` to select batching or `embed_texts_profiled` for stage timings and padding counts.

For experiments, `load_with_backend` accepts `BackendKind::ControlledF32` or `BackendKind::ControlledQ8Contraction`. Both `embed` and `bench` accept the hidden `--experimental-backend` values `candle`, `controlled-f32` and `controlled-q8-contraction`. The separate `--experimental-fused-pooling` switch selects an experimental mean-pooling kernel.

## Reproducing experiments

Run a local backend screen with the cached MiniLM model. Repeat with each backend and with `long_sentences.txt`, varying execution order across processes. Matching the published CPU placement requires setting affinity separately for your topology.

```powershell
& $exe --offline bench --input-file benchmarks/fixtures/sentences.txt --batch-sizes 1 --warmup 3 --iterations 8 --trials 1 --experimental-backend controlled-f32
```

Use `--batch-sizes 1,2,4,8` and `--batching-strategies sequential,length-bucketed` for a batching study. Benchmark JSONL includes artifact and dataset fingerprints, backend, batch composition, stage timings, padding and individual latencies.

Regenerate the three charts from [RESULTS.md](RESULTS.md) with Python 3.10+ and the standard library.

```powershell
python tools/generate_readme_charts.py
```

The [generator](tools/generate_readme_charts.py) also accepts `--raw-root PATH` to cross-check local captures. The [architecture diagram](assets/architecture.svg) is maintained separately.

## Development

```powershell
cargo fmt -- --check
cargo check --all-targets
cargo test
cargo clippy --all-targets -- -D warnings
cargo build --release
```

Ordinary tests run without downloading weights. Set `VECTRA_MODEL_DIR` and `VECTRA_E5_MODEL_DIR` to local snapshots before running `cargo test --release --test backend_compare -- --ignored --test-threads=1`. The optional [E5 reference script](tools/reference_e5.py) checks against a Python CPU implementation.

The [kernel probe](examples/kernel_probe.rs) and [Q8_0 matmul probe](examples/quant_matmul_probe.rs) measure isolated operations. The [sensitivity harness](examples/quant_sensitivity.rs) takes `MODEL_DIR e5 both` or `MODEL_DIR minilm both` and evaluates reconstructed F32 weights. Only the selective backend runs quantized projections inside the encoder. `vectra::cpu::detect()` reports available CPU features without selecting a backend.

## License

VECTRA is licensed under the [Apache License, Version 2.0](LICENSE). Third-party dependencies and separately downloaded model artifacts retain their own licenses.

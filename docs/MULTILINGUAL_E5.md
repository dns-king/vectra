# Multilingual E5 validation record

## Model and implementation

The selected Hugging Face commit is `614241f622f53c4eeff9890bdc4f31cfecc418b3` for `intfloat/multilingual-e5-small`. The inspected `config.json` declares `BertModel`: 12 layers, width 384, 12 heads, intermediate width 1536, 512 positions, and two token type embeddings. The Safetensors checkpoint has unprefixed BERT tensor names and F32 weights. Candle 0.11.1's BERT implementation loads and executes these tensors without renaming them. CPU is the only execution device.

The official `tokenizer.json` contains an XLM-R Unigram tokenizer. Its special IDs are `<s>` 0, `<pad>` 1, `</s>` 2, and `<unk>` 3. The model config says `pad_token_id` 0; the actual tokenizer and reference tokenizer pad with 1. Runtime masks mark pad positions zero and other positions one, and masked mean pooling excludes pads. Candle's BERT position IDs begin at zero. Comparison against Transformers CPU outputs (below) supports this behavior. The standalone `sentencepiece.bpe.model` is redundant for the loaded tokenizer JSON and is not used in inference or the loaded-artifact fingerprint.

E5 text receives `query: ` or `passage: ` before tokenization. The query role is the default for the legacy `embed` and `embed_batch` methods. Already prefixed input is rejected. MiniLM receives no prefix and retains its existing 256-token WordPiece behavior. E5 truncates at 512 tokens, including special and prefix tokens. Both models use mask-aware mean pooling and L2 normalization.

The loaded-artifact SHA-256 fingerprint for the pinned artifacts acquired for this study is `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`. The official Python Hub client's per-file acquisition metadata records commit `614241f622f53c4eeff9890bdc4f31cfecc418b3` for the config, tokenizer, weights, and sidecars; for example its weight ETag `1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477` equals the independently computed weight SHA-256. The runtime fingerprint covers the loaded config, tokenizer JSON, weights, pooling config, sentence BERT config, special-token map, and tokenizer config. The local directory report intentionally shows unknown repository revision because file bytes alone do not prove Git provenance. The standalone SentencePiece file was inspected but is not used by the runtime.

## Validation

The six language fixture covers English, German, Spanish, Greek, Japanese, and Hebrew. Reference token IDs and attention masks were checked against Transformers. The optional Python reference script uses Transformers 5.8.0 and PyTorch 2.11.0 CPU with the same local artifacts, prefix, attention mask, masked mean pooling, and normalization. For six query examples, the maximum observed absolute difference in final embedding components was `1.639e-7`; the ignored Rust parity test accepts `1e-6`, comfortably above the observed difference while still sensitive to architecture or masking errors. Cosines were effectively 1.0; the test requires at least 0.999999. Single and batch embeddings were checked within `1e-4` because batch padding can change floating point operation order. Output dimension is 384 and norm tolerance is `1e-5`.

The small semantic diagnostic has six queries and three labeled passages. It produced Recall@1 1.000 and MRR 1.000. This is a wiring check, not a model-quality benchmark.

## Release-mode CPU observation

This is one short-sequence characterization run, not a controlled batching conclusion. Dataset: `tests/fixtures/e5_multilingual.txt`, SHA-256 `a0029a8245051fcb4e0d7d7059db063b31dc974e1eeb651300d652f5575dc2e5`; 24 measured documents and 308 actual tokens per configuration, token lengths 11–14. Two warm-up batches and one measured trial were used. Model load took 2370.34 ms. The run used Windows x86-64, Intel Core i5-12450H, 12 logical processors, 16 GB RAM, Rust 1.100.0, and release profile. The model fingerprint above identifies the bytes used.

| Batch | Average batch latency | P50 | P95 | Documents/s | Tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.32 ms | 38.45 ms | 40.89 ms | 26.79 | 343.86 |
| 2 | 55.05 ms | 53.91 ms | 66.53 ms | 36.33 | 466.26 |
| 4 | 103.59 ms | 102.89 ms | 105.40 ms | 38.61 | 495.54 |

The measurements used a local directory and do not establish a stable throughput ranking. They do show higher batch latency as batch size increases in this run. Peak process memory was not captured reliably. The 470.6 MB F32 weights, tokenizer, and temporary tensors require substantially more memory than the model file alone; measure peak working set in a later controlled study.

## Repeat procedure and limits

Acquire the pinned model artifacts, then set `VECTRA_E5_MODEL_DIR` to their directory. Run `cargo test --test e5_smoke -- --ignored --nocapture`; the cache-specific offline test also needs a populated Rust Hugging Face cache. Generate reference JSONL with `python tools/reference_e5.py --model-dir <directory> --input-file tests/fixtures/e5_multilingual.txt --output <file>`, set `VECTRA_E5_REFERENCE_JSONL`, then run `cargo test --test e5_reference -- --ignored --nocapture`. To characterize release inference, run `cargo build --release` and `target/release/vectra bench --model multilingual-e5-small --model-dir <directory> --offline --role query --input-file tests/fixtures/e5_multilingual.txt --batch-sizes 1,2,4 --warmup 2 --iterations 5 --trials 1 --output <file>.jsonl`.

At the time of Milestone 2, the Rust Hub acquisition path had stalled at an empty `.part` file for the large Safetensors download. Milestone 2.1 subsequently completed a fresh Rust acquisition, verified CPU inference from that cache, fixed exact-commit resolution for Python-acquired caches, and verified both offline paths. See [the acquisition and characterization report](MILESTONE_2_1.md). No inference optimization was introduced.

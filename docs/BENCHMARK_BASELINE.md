# Milestone 1.1 CPU baseline

Recorded 2026-12-17 on Windows x86-64, Intel Core i5-12450H (12 logical processors), 16,896,745,472 bytes RAM. Rust `rustc 1.100.0 (0ef1bc386 2026-11-09)`; Cargo release profile; Candle core, nn, and transformers 0.11.1; tokenizers 0.22.2; hf-hub 0.5.0. No power settings were changed.

## Model and dataset

Model: `sentence-transformers/all-MiniLM-L6-v2`, immutable commit `0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8`. The three files were acquired into a fresh local directory with Hugging Face Hub. Its download metadata records this commit for each file. VECTRA loaded that directory offline and passed CPU inference. At the time of this baseline, native Rust `hf-hub` acquisition was not yet verified. A subsequent investigation found that `Api::new()` and `Cache::default()` ignored `HF_HOME`; after switching to their environment-aware constructors, native Rust acquisition and cache-only offline inference succeeded. See [the length and order study](BENCHMARK_LENGTH_ORDER_STUDY.md). Local-directory benchmark metadata records unknown Git provenance and separately records byte equivalence to the pinned artifacts.

SHA-256 of loaded files:

| File | SHA-256 |
| --- | --- |
| `config.json` | `953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41` |
| `tokenizer.json` | `be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037` |
| `model.safetensors` | `53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db` |
| Aggregate | `4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a` |

The aggregate is SHA-256 over `vectra-model-artifacts-v1\0`, followed for each file in the displayed order by its filename length as a big-endian `u32`, filename bytes, and 32 raw digest bytes. Paths are excluded. This model has one unsharded Safetensors file; the runtime does not load tokenizer sidecar files or sharded weights.

Dataset: `benchmarks/fixtures/sentences.txt`, SHA-256 `be0e403cca676d22911a0944556d45f943008344042be6dd3cd900bf8687cd3b`. Eight lines were repeated in the same order to make 160 documents per trial for every batch size. Token lengths range from 11 to 14, including special tokens.

## Method and measurements

Release command: `vectra --model-dir .hf-home/pinned --offline bench --input-file benchmarks/fixtures/sentences.txt --batch-sizes 1,2,4,8 --warmup 5 --iterations 20 --trials 3 --output benchmark-study.jsonl`. `--iterations` is the minimum measured batches per trial; 160 documents gives 160, 80, 40, and 20 batches respectively. Five warm-up batches per configuration are excluded. One model is loaded before all measurements. Each trial processes the same 160 documents, and throughput divides the actual trial wall time into actual document and token counts. Batch latencies include tokenization, tensor creation, forward pass, pooling, and normalization. Aggregate percentiles combine all measured batch latencies. No records were discarded.

| Batch | Trial | Elapsed ms | Mean batch ms | Documents/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 2583.16 | 16.14 | 61.94 |
| 1 | 2 | 2737.27 | 17.11 | 58.45 |
| 1 | 3 | 2596.73 | 16.23 | 61.62 |
| 2 | 1 | 1897.06 | 23.71 | 84.34 |
| 2 | 2 | 1871.09 | 23.39 | 85.51 |
| 2 | 3 | 1900.08 | 23.75 | 84.21 |
| 4 | 1 | 1996.66 | 49.92 | 80.13 |
| 4 | 2 | 1987.62 | 49.69 | 80.50 |
| 4 | 3 | 1986.80 | 49.67 | 80.53 |
| 8 | 1 | 1529.57 | 76.48 | 104.60 |
| 8 | 2 | 1497.00 | 74.85 | 106.88 |
| 8 | 3 | 1482.76 | 74.14 | 107.91 |

| Batch | Mean batch ms | P50 ms | P95 ms | Mean document ms | Documents/s | Tokens/s | Trial throughput range, documents/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 16.49 | 16.42 | 19.36 | 16.49 | 60.63 | 757.85 | 58.45–61.94 |
| 2 | 23.62 | 23.46 | 25.86 | 11.81 | 84.68 | 1058.53 | 84.21–85.51 |
| 4 | 49.76 | 49.65 | 52.08 | 12.44 | 80.39 | 1004.84 | 80.13–80.53 |
| 8 | 75.16 | 74.54 | 78.66 | 9.39 | 106.45 | 1330.57 | 104.60–107.91 |

Each configuration measured 480 documents. Model loading, including artifact hashing before and after initialization, took 317.48 ms. Batch 8 had the highest throughput in these trials, and larger batches increased batch latency. Batch 2 throughput exceeded batch 4 in this run; neither result establishes a general ranking. Short, similar-length inputs limit conclusions about sequence-length effects. CPU power state, thermals, background processes, and configuration order were not controlled; the Milestone 1 measurements used a different workload and are not directly comparable.

## Repeat

From the repository root in PowerShell, run:

```powershell
cargo build --release
$env:HF_HOME = Join-Path (Get-Location) '.hf-home'
python -c "from huggingface_hub import hf_hub_download; import os; r='0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8'; [hf_hub_download('sentence-transformers/all-MiniLM-L6-v2', filename=f, revision=r, local_dir=os.path.join(os.getcwd(),'.hf-home','pinned')) for f in ('config.json','tokenizer.json','model.safetensors')]"
$env:VECTRA_PINNED_MODEL_DIR = Join-Path (Get-Location) '.hf-home/pinned'
cargo test --test smoke pinned_artifact_local_smoke -- --ignored
.\target\release\vectra.exe --model-dir $env:VECTRA_PINNED_MODEL_DIR --offline bench --input-file benchmarks\fixtures\sentences.txt --batch-sizes 1,2,4,8 --warmup 5 --iterations 20 --trials 3 --output benchmark-study.jsonl
```

Check Hub download metadata under `.hf-home/pinned/.cache/huggingface/download` and the fingerprints above. The ignored JSONL output contains all individual latencies and trials. Ordinary inference after acquisition requires no network access.

# Short and long sequence order study

Recorded on 2026-12-17, Windows x86-64, Intel Core i5-12450H, 12 logical processors, 16,896,745,472 bytes RAM. Rust 1.100.0, Cargo release profile, Candle 0.11.1. The model was `sentence-transformers/all-MiniLM-L6-v2` at immutable commit `0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8`, acquired by VECTRA's Rust `hf-hub` path into an isolated `HF_HOME`. Offline inference from that cache passed. The loaded artifact fingerprint was `4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a` in every run.

## Workloads and procedure

- Short: `benchmarks/fixtures/sentences.txt`, SHA-256 `be0e403cca676d22911a0944556d45f943008344042be6dd3cd900bf8687cd3b`; 11–14 tokens per document.
- Long: `benchmarks/fixtures/long_sentences.txt`, SHA-256 `37c6ef02f0dfa5e3edca933a6677e614cd5d59fbb4c039134e754c9f16213eb5`; 170–256 tokens after truncation. The fixture contains repeated phrases to control length; some inputs reach the model's 256-token limit.
- Each workload repeated its eight lines to 160 documents per configuration per run. Short runs processed 2,000 tokens; long runs processed 32,280. Each configuration received 5 warm-up batches and at least 20 measured batches. Loading, fingerprinting, and hardware queries occurred outside the measured trial.
- Three independent release processes used orders A=`1,2,4,8`, B=`4,8,1,2`, and C=`8,4,2,1`. Each process loaded the same pinned model from the isolated Rust cache and wrote all individual batch latencies to JSONL. Throughput uses the actual measured trial wall time. No observations were removed.

## Short sequences

| Order | Batch | Documents/s | Mean batch ms | P95 batch ms |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 56.66 | 17.65 | 20.78 |
| A | 2 | 81.11 | 24.66 | 27.90 |
| A | 4 | 80.10 | 49.94 | 53.65 |
| A | 8 | 104.83 | 76.31 | 80.70 |
| B | 4 | 100.41 | 39.84 | 50.57 |
| B | 8 | 105.90 | 75.54 | 77.52 |
| B | 1 | 63.46 | 15.76 | 17.57 |
| B | 2 | 84.32 | 23.72 | 28.42 |
| C | 8 | 126.42 | 63.28 | 80.42 |
| C | 4 | 79.69 | 50.19 | 51.91 |
| C | 2 | 80.13 | 24.96 | 26.39 |
| C | 1 | 56.61 | 17.66 | 20.12 |

Median throughput by batch was 56.66, 81.11, 80.10, and 105.90 documents/s for 1, 2, 4, and 8. The respective ranges were 56.61–63.46, 80.13–84.32, 79.69–100.41, and 104.83–126.42. In each order, batch 8 exceeded batch 1. Batch 2 and 4 cannot be reliably ranked from these runs. The raw latency series for B/4 and C/8 contain an early fast period followed by slower batches, which explains part of their elevated throughputs.

## Long sequences

| Order | Batch | Documents/s | Mean batch ms | P95 batch ms |
| --- | ---: | ---: | ---: | ---: |
| A | 1 | 3.81 | 262.12 | 319.28 |
| A | 2 | 4.78 | 418.57 | 498.70 |
| A | 4 | 5.15 | 777.43 | 881.77 |
| A | 8 | 5.43 | 1472.88 | 1522.81 |
| B | 4 | 4.88 | 819.63 | 959.76 |
| B | 8 | 4.80 | 1667.30 | 1916.27 |
| B | 1 | 3.46 | 288.94 | 362.78 |
| B | 2 | 4.49 | 445.70 | 533.13 |
| C | 8 | 5.06 | 1582.34 | 1617.74 |
| C | 4 | 9.48 | 422.04 | 572.38 |
| C | 2 | 10.97 | 182.39 | 234.28 |
| C | 1 | 11.01 | 90.81 | 125.53 |

Median throughput by batch was 3.81, 4.78, 5.15, and 5.06 documents/s. The respective ranges were 3.46–11.01, 4.49–10.97, 4.88–9.48, and 4.80–5.43. The third run entered a much faster timing regime for batches 4, 2, and 1 after batch 8. This was not explained by a different dataset or model: both fingerprints and document counts match. It could reflect CPU scheduling, clock behavior, background work, or library execution state; none was measured closely enough to attribute a cause. Batch 8 does not consistently lead the long workload, and no batch-size ranking for long inputs is justified from these measurements.

## Interpretation and repeat

Batch latency rises with batch size in the short and long groups. Longer sequences greatly increase latency and reduce document throughput. The long workload also reaches the truncation limit, so the study measures the configured 256-token behavior rather than arbitrarily long text. Windows power state, per-core placement, processor clocks, thermals, and background processes were not controlled. The three orders vary both order and process startup, so they expose variability but do not isolate its cause.

From the repository root, run `cargo build --release`; set `$env:HF_HOME=(Join-Path (Get-Location) '.hf-diagnostic')` after acquiring the pinned model into that cache. Check `cargo test --test smoke pinned_revision_offline_smoke -- --ignored`. For each workload, run the release `bench` command three times with `--warmup 5 --iterations 20 --trials 1`, changing `--batch-sizes` through the A/B/C orders and writing distinct `benchmark-<group>-order<N>.jsonl` files. The ignored JSONL files preserve the complete per-batch latency series and configuration position.

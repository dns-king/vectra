# Milestone 2.2: medium E5 stability and CPU telemetry

Recorded 2026-12-19. This is a characterization study; inference implementation, thread settings, precision, padding, and power configuration were not changed.

## Identity and method

The model was loaded offline from `.hf-e5/artifacts`, whose loaded-artifact SHA-256 is `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`. These files are artifact-equivalent to the pinned `intfloat/multilingual-e5-small` commit `614241f622f53c4eeff9890bdc4f31cfecc418b3`; a local directory has no independently established repository provenance. Candle 0.11.1 executed the BERT checkpoint in F32 on CPU with the E5 passage prefix and original XLM-R Unigram tokenizer. The exact Milestone 2.1 medium fixture, `benchmarks/fixtures/e5_medium.txt`, has SHA-256 `8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080`. It contains two examples each in English, German, Spanish, Greek, Japanese, and Hebrew. Twelve tokenizer-derived passage lengths range from 100 to 119 tokens, mean 109.42. The existing benchmark repeats these texts to exactly 36 measured documents and 3,939 tokens for every configuration. No fixture was regenerated.

The machine has an Intel Core i5-12450H, 12 logical processors, 16,896,745,472 bytes RAM, and Windows 11 Home 10.0.26300. Rust was 1.100.0; the release profile and existing benchmark executable were used. WMI reported the AC adapter online; the active Windows plan was Balanced (`381b4222-f694-41f0-9685-ff5bb260df2e`) before and after every block. Neither setting was changed. A 120-second pre-run baseline and 60-second cooldown bracketed eight blocks, with 15 seconds between blocks. Each configuration warmed up five batches, then measured the unchanged 36-document workload. Block orders were fixed before the study:

| Block | Execution order |
| ---: | :--- |
| 1 | 1, 2, 4, 8 |
| 2 | 2, 4, 8, 1 |
| 3 | 4, 8, 1, 2 |
| 4 | 8, 1, 2, 4 |
| 5 | 8, 4, 2, 1 |
| 6 | 4, 2, 1, 8 |
| 7 | 2, 1, 8, 4 |
| 8 | 1, 8, 4, 2 |

Batch 8 has only five measured batch observations per block for 36 documents; obtaining 20 would have changed the previous workload. Across eight blocks it has 40 observations. The other batch sizes have 36, 18, and 9 observations per block. Warm-up is excluded. Model loading occurs once per block and is excluded from batch latency. Existing batch latency includes tokenization and forward inference. Throughput divides actual document or token totals by monotonic measured workload elapsed time. Global P50/P95 use all individual batch observations; block P95 values are never averaged into global P95.

## Monitoring and sensor availability

An independent `typeperf.exe` process sampled Windows Performance Counters at one second. Counter paths were discovered from the installed `Processor Information` counter set. Its CSV timestamps, the runner's UTC events, and new benchmark measurement-start/end Unix-millisecond timestamps align all 32 measured intervals with 2–10 telemetry samples each. The benchmark still uses `Instant` for durations. A separate monitor recorded 642 timestamped rows from 11:21:14 to 11:32:05 UTC. The monitor used 1.90625 CPU seconds over approximately 652 wall seconds, approximately 0.29% of one logical processor; that is low overhead, not passive observation. WMI power checks occur between blocks. The local LibreHardwareMonitor 0.9.6 installation was inspected but not launched because its CPU sensors may require a kernel driver or elevation; neither was authorized. No HWiNFO installation or LibreHardwareMonitor WMI service was found.

| Sensor or metric | Source / exact counter suffix | Unit | Availability and limitation |
| :--- | :--- | :--- | :--- |
| Processor clock | `Processor Information(_Total)\Actual Frequency`; twelve `Processor Information(0,n)\Actual Frequency` counters | MHz | Available at 1 Hz. This is the Windows **Actual Frequency counter**, not a verified effective or per-core clock. P/E identities were not assigned. |
| Processor utilization | `Processor Information(_Total)\% Processor Utility` and `\% Processor Time` | % | Available at 1 Hz. Utility exceeded 100 in some intervals; it is a Windows performance utility metric, not a fraction of the twelve logical processors. |
| Performance limit | `Processor Information(_Total)\Performance Limit Flags` and `\% Performance Limit` | raw flag / % | Available at 1 Hz; values were 0 and 100 respectively throughout measured intervals. They do not establish absence of thermal or power throttling. |
| ACPI thermal zone | `Thermal Zone Information(\_TZ.TZ00)\Temperature` | raw counter value | Available, constant 301. The zone is not identified as the CPU package and is **not** interpreted as CPU temperature. |
| CPU package and core temperatures | LibreHardwareMonitor / WMI | °C | Unavailable without launching privileged hardware monitoring. Starting, mean, maximum, ending temperature, and temperature rise are unknown. |
| CPU package power | Hardware monitor / Power Meter | W | Unavailable. The unassigned Windows Power Meter returned zero; zero is not a CPU power measurement. |
| Direct thermal or power throttling indicator | Hardware monitor | event | Unavailable. |

The two-minute pre-run baseline had 119 valid clock samples: mean 1,622 MHz, median 1,570 MHz, range 1,072–2,801 MHz. Mean Processor Utility was 11.67%, with maximum 51.27%; mean `% Processor Time` was 21.85%. Thus background activity was present. Cooldown had 58 samples: mean frequency 2,122 MHz and mean utility 12.43%. The unexplained cooldown frequency spread (1,209–3,614 MHz) cautions against treating a one-second total counter as a stable hardware state.

## Individual block results

Each cell reports **documents/s / mean batch latency in ms**. The JSONL records in ignored `.hf-e5-2-2/medium-block{1..8}.jsonl` preserve all 544 individual batch latencies, batch composition, sequence lengths, padding ratios, and exact measurement intervals. The validated derived file `.hf-e5-2-2/analysis.json` contains per-configuration telemetry summaries.

| Block | Order | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 1,2,4,8 | 4.13 / 241.8 | 3.86 / 518.5 | 13.52 / 295.8 | 13.53 / 532.1 |
| 2 | 2,4,8,1 | 4.27 / 233.9 | 13.31 / 150.3 | 5.37 / 745.3 | 6.03 / 1194.6 |
| 3 | 4,8,1,2 | 3.45 / 289.6 | 3.66 / 546.3 | 5.21 / 767.3 | 5.40 / 1333.0 |
| 4 | 8,1,2,4 | 4.23 / 236.2 | 3.86 / 517.9 | 5.40 / 740.5 | 5.87 / 1227.0 |
| 5 | 8,4,2,1 | 4.31 / 231.9 | 3.84 / 521.0 | 5.35 / 747.1 | 15.32 / 470.0 |
| 6 | 4,2,1,8 | 4.31 / 231.9 | 3.83 / 521.5 | 5.40 / 741.0 | 6.17 / 1166.2 |
| 7 | 2,1,8,4 | 16.17 / 61.8 | 14.24 / 140.4 | 5.24 / 763.5 | 5.90 / 1220.7 |
| 8 | 1,8,4,2 | 4.29 / 232.9 | 4.00 / 500.4 | 6.24 / 640.8 | 6.16 / 1168.4 |

| Batch | Pooled docs/s | Median block docs/s | Block range docs/s | Block CV | Global mean / P50 / P95 batch ms | Mean document ms | Padding ratio |
| ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| 1 | 4.55 | 4.28 | 3.45–16.17 | 75.5% | 220.0 / 233.5 / 291.0 | 220.0 | 0% |
| 2 | 4.68 | 3.86 | 3.66–14.24 | 72.8% | 427.0 / 515.4 / 558.3 | 213.5 | 3.60% |
| 4 | 5.88 | 5.38 | 5.21–13.52 | 44.4% | 680.2 / 740.6 / 793.5 | 170.0 | 5.40% |
| 8 | 6.93 | 6.09 | 5.40–15.32 | 49.4% | 1039.0 / 1259.8 / 1424.5 | 144.3 | 7.01% |

Each batch size processed 288 documents and 31,512 tokens across the eight blocks. Corresponding pooled tokens/s are pooled documents/s multiplied by 109.4167, the fixed mean sequence length. Mean per-document latency is batch latency divided by the number of documents in that batch; incomplete final batch 8 is retained. Peak process working set, sampled during each block, was approximately 1,212 MB in all blocks; this may miss a shorter memory peak. Model loading took 2,111–2,465 ms across the eight processes and was excluded from inference latency. Exact per-batch padding/composition remains in the raw JSONL files.

![Mean batch latency and throughput by block](figures/e5_medium_block_results.png)

![Aligned Windows frequency and processor utility telemetry](figures/e5_medium_telemetry.png)

The frequency/utility pairs below are interval means from the aligned one-second counter samples. The machine-readable analysis also records interval median, minimum, maximum, and standard deviation for frequency, and mean/maximum utilization. Blank package-temperature and package-power metrics mean unavailable, never zero.

| Block | Batch 1 MHz / utility % | Batch 2 MHz / utility % | Batch 4 MHz / utility % | Batch 8 MHz / utility % |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2659 / 50 | 2629 / 59 | 3064 / 126 | 3076 / 105 |
| 2 | 2682 / 67 | 3074 / 133 | 2661 / 51 | 2629 / 48 |
| 3 | 2509 / 64 | 2458 / 60 | 2686 / 51 | 2859 / 66 |
| 4 | 2592 / 54 | 2561 / 54 | 2602 / 55 | 2566 / 61 |
| 5 | 2628 / 56 | 2608 / 58 | 2667 / 53 | 3123 / 107 |
| 6 | 2637 / 49 | 2654 / 48 | 2730 / 47 | 2775 / 46 |
| 7 | 3159 / 140 | 3113 / 131 | 2661 / 55 | 2703 / 55 |
| 8 | 2536 / 56 | 2723 / 57 | 3247 / 65 | 2631 / 54 |

## Stability and comparison with Milestone 2.1

The prior medium study showed a fast regime only in its fourth order: batch 1 at 8.58 docs/s, batch 2 at 12.74, batch 4 at 13.97, while the first three orders were roughly 4.0–4.2, 3.7–3.8, and 5.1–5.4 respectively. This study **reproduced fast intervals**, but not at the same order or position. Six of 32 configuration intervals exceeded 8 docs/s: block 1 batches 4 and 8, block 2 batch 2, block 5 batch 8, and block 7 batches 2 and 1. The other 26 intervals were at or below 8 docs/s. In block 4, the exact prior order `8,1,2,4` remained in the slower regime. Thus order alone does not explain the earlier shift.

Across the six fast intervals, the mean of interval-mean `Actual Frequency` was 3,102 MHz and mean of interval-mean Processor Utility was 124%. For the other 26, these were 2,665 MHz and 55%. Frequency and utility were elevated **at the same time** as faster inference. The counter and benchmark share a wall-clock alignment but have only 2–10 one-second sensor samples per interval. The higher utility may reflect changed processor accounting, scheduling, or CPU state; it is not evidence of a particular cause. The Windows `Performance Limit Flags` counter stayed zero and `% Performance Limit` stayed 100, but direct thermal/power throttle sensors were unavailable. Temperature and package power could not be correlated. Background workload was not controlled beyond recording idle utilization and keeping the AC source and power plan constant.

The pooled throughput ranking is batch 8 > 4 > 2 > 1, but the large block CVs make a general ranking unsound. The median block ranking is 8 > 4 > 1 > 2. Batch 2 was slower than batch 1 in six of eight blocks, faster in blocks 3 and 2; block 7 had both in the fast regime. Larger batches raised mean request/batch latency. The distribution is visibly bimodal for some configurations, so a confidence interval from only eight dependent-in-time blocks would imply more certainty than the design warrants. Descriptive ranges and CV are reported instead. The fast regime is real in measured timings, while its mechanism remains unresolved.

## Reproduction and validation

With the same pinned local artifacts and existing fixture, build the release binary, choose a fresh ignored output directory, then run:

```powershell
cargo build --release
.\tools\run_e5_medium_telemetry.ps1 -OutputDir .hf-e5-2-2-repeat
python tools/analyze_e5_medium_telemetry.py .hf-e5-2-2-repeat
```

The runner refuses to overwrite existing telemetry, verifies the fixture hash and loaded artifact hash, records the environment and AC/power plan, and preserves exact events and raw counters. The experiment outputs are intentionally ignored by Git because they are machine-specific. The report figures are rendered by `tools/plot_e5_medium_telemetry.py` using an optional, isolated Matplotlib installation; plotting is not a runtime dependency.

The analyzer verified all eight exact orders, 32 model/dataset fingerprints, 36 documents and 3,939 tokens per configuration, per-batch count arithmetic, and nonempty telemetry overlap for every measurement interval. The benchmark executable successfully loaded the local E5 model offline in every block and performed CPU inference. No numerical kernel, pooling, tokenizer, or transformer code was changed. Standard Rust quality checks are reported separately in the completion summary.

Remaining unknowns are CPU package temperature and power, direct throttle events, actual P/E core placement, whether the Windows frequency counter represents instantaneous or interval behavior during transitions, and the source of the fast regime. A next experiment should obtain **read-only, user-approved** CPU package telemetry from a trusted hardware monitor and repeat a shorter pre-registered medium schedule while logging per-process CPU time and background processes. Do not optimize inference until that state change is explained or controlled.

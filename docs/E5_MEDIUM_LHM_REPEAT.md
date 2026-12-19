# Medium E5 repeat with LibreHardwareMonitor and PawnIO

Recorded 2026-12-19. This is the follow-up experiment to [Milestone 2.2](MILESTONE_2_2.md). The purpose was to test whether the medium-workload fast timing regime recurs while attempting to collect CPU package temperature, power, and core-clock data. No inference code, power plan, thread configuration, fixture, or model artifacts changed.

## Pre-registered procedure and identity

The release `vectra bench` executable loaded `intfloat/multilingual-e5-small` locally and offline. Pinned commit: `614241f622f53c4eeff9890bdc4f31cfecc418b3`; loaded-artifact SHA-256: `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`. The exact medium fixture SHA-256 was `8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080`. Passage role, F32, tokenizer, 36 documents, 3,939 tokens, five warm-up batches, and existing batch composition were preserved. The four fixed blocks used `1,2,4,8`, `2,4,8,1`, `4,8,1,2`, and `8,1,2,4`, with a 30-second baseline, 10-second pauses, and a 30-second cooldown. Each configuration retained all observations. This is a **shorter repeat** of the earlier eight-block design, not a replacement for it.

The machine remained on AC with the Balanced Windows plan at every block check. CPU: Intel Core i5-12450H, 12 logical processors; RAM 16,896,745,472 bytes; Windows 11 Home build 26300. LibreHardwareMonitor 0.9.6 was run through its installed library in an independent Windows PowerShell 5.1 process. PawnIO 2.2.0 was already installed, with its driver service running; no installation, elevation, or power-setting change was made. The library DLLs were copied and unblocked only inside an ignored VECTRA experiment directory because Windows marked the downloaded originals as Internet-zone files; the originals were not modified. Windows `typeperf` independently recorded `Processor Information` counters at one second. Both monitors recorded UTC timestamps; the benchmark recorded Unix-millisecond interval bounds while using monotonic timing for durations.

## Sensor audit and monitoring cost

LibreHardwareMonitor enumerated the CPU and 19 temperature sensors, including `CPU Package`, P-core, E-core, and distance-to-TjMax entries, plus eight named core-clock sensors. Across **317** one-second samples, every temperature and every LHM core-clock value was **null**. The LHM CPU-package, core, memory, and platform power entries remained zero; with temperature and clock access failing, these zeros are **not accepted as measured CPU power**. Its diagnostic report showed TjMax of zero. CPU load sensors did return values. The cause of the missing low-level readings is unestablished; a possible LHM 0.9.6/PawnIO 2.2.0 compatibility problem remains a hypothesis, not a finding. No direct thermal or power-limit event sensor was exposed. Temperature, package power, and true P/E-core clocks therefore remain unavailable despite the installed utilities.

The LHM collector consumed 8.5 CPU seconds over approximately 320 wall seconds, roughly 2.7% of one logical processor. `typeperf` consumed 0.984 CPU seconds, roughly 0.3% of one logical processor. Monitoring was therefore not passive and may contribute to a modest shift in latency. The experiment retains the raw sensor names, values, process working sets, and process CPU-time samples in ignored `.hf-e5-2-3/lhm-telemetry.jsonl`. The Windows counter CSV has 301 timestamped rows. The analyzer confirmed overlap between every one of the 16 measured configuration intervals and both telemetry streams; the final fast interval had only two one-second LHM samples, limiting fine-grained alignment. Idle baseline Windows frequency averaged 1,408 MHz and Processor Utility averaged 7.23%.

## Measured results

Each cell gives **documents/s / mean batch latency ms**. The raw JSONL files preserve individual batch latencies, padding, and model-loading time.

| Block | Order | Batch 1 | Batch 2 | Batch 4 | Batch 8 |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 1 | 1,2,4,8 | 3.83 / 260.9 | 3.35 / 596.8 | 4.77 / 837.8 | 5.43 / 1326.1 |
| 2 | 2,4,8,1 | 3.99 / 250.8 | 3.54 / 565.8 | 4.83 / 827.3 | 5.39 / 1334.8 |
| 3 | 4,8,1,2 | 3.87 / 258.6 | 3.56 / 562.0 | 4.95 / 808.3 | 5.53 / 1302.3 |
| 4 | 8,1,2,4 | 4.12 / 242.9 | 3.85 / 519.8 | **14.74 / 271.5** | 5.87 / 1227.4 |

| Batch | Pooled docs/s | Median block docs/s | Block CV | Mean Windows frequency by block, MHz | Mean Windows Processor Utility by block, % |
| ---: | ---: | ---: | ---: | :--- | :--- |
| 1 | 3.95 | 3.93 | 3% | 2625, 2625, 2613, 2633 | 54, 52, 54, 52 |
| 2 | 3.56 | 3.55 | 6% | 2599, 2607, 2613, 2607 | 54, 52, 52, 54 |
| 4 | 5.83 | 4.89 | 67% | 2688, 2670, 2623, **3141** | 52, 51, 51, **122** |
| 8 | 5.55 | 5.48 | 4% | 2717, 2710, 2698, 2660 | 50, 51, 52, 53 |

![Block throughput and latency](figures/e5_medium_lhm_repeat_block_results.png)

![Aligned Windows frequency and utilization](figures/e5_medium_lhm_repeat_telemetry.png)

The previous eight-block study observed fast intervals in six of 32 configurations. This four-block repeat observed one in 16, at batch 4 in block 4. It reached 14.74 documents/s versus 4.77–4.95 for batch 4 in the first three blocks. During that fast interval, the Windows `Actual Frequency` counter averaged 3,141 MHz versus 2,623–2,688 MHz earlier, and Processor Utility averaged 122% versus 51–52%. The earlier study also found elevated frequency and utility in fast intervals. This supports a reproducible **association**, not a thermal, power, or scheduler cause. The fast interval appeared in the same order as the earlier Milestone 2.1 anomaly but a different position/configuration from the eight-block Milestone 2.2 study. Order and position alone still do not predict it.

The slow-regime batches in this monitored run were somewhat slower than in the earlier Windows-counter-only run. Different monitoring overhead, background work, and starting state could contribute; the study cannot isolate them. Four blocks and one short fast interval do not justify a batch-size ranking or a confidence interval for a causal hardware effect. The LHM readings in **this non-elevated run** did **not** resolve temperature, package power, or direct throttling. A subsequent [elevated idle pilot](E5_SENSOR_PILOT.md) did obtain valid package temperature and power readings, establishing the access condition for a future repeat. These later idle readings do not supply missing telemetry for this benchmark. Do not infer throttling from frequency alone.

## Artifacts and repeat command

Ignored `.hf-e5-2-3/` contains `environment.json`, `events.jsonl`, `telemetry.csv`, `lhm-telemetry.jsonl`, four `medium-block*.jsonl` files, `analysis.json`, and monitor CPU-time records. The checked-in scripts are `tools/log_lhm_cpu.ps1`, `tools/run_e5_lhm_repeat.ps1`, and `tools/analyze_e5_medium_telemetry.py`.

```powershell
cargo build --release
.\tools\run_e5_lhm_repeat.ps1 -OutputDir .hf-e5-2-3-repeat
python tools/analyze_e5_medium_telemetry.py .hf-e5-2-3-repeat
```

The repeat requires the local LHM library DLLs in the ignored `.hf-e5-2-3/lhm-libs` directory; the scripts do not install or start PawnIO. The analyzer succeeded on this run and verified the exact model/dataset fingerprints, four orders, 16 configurations, and 36 documents/3,939 tokens each. Release CPU inference succeeded in all four blocks. No Rust inference code was changed.

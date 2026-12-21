# VECTRA results

These are measurements from release-mode F32 CPU inference on one local system. Throughput is measured documents divided by elapsed inference-workload time; model loading is excluded. Sequence groups use different texts and lengths, so compare batch configurations **within** a group. Values are observations, not general performance guarantees.

## MiniLM

The initial eight-text short fixture was repeated to 160 documents per trial, with three trials and five warm-up batches. Its tokenized lengths were 11–14.

| Batch size | Documents/s | P95 batch latency, ms |
| ---: | ---: | ---: |
| 1 | 60.63 | 19.36 |
| 2 | 84.68 | 25.86 |
| 4 | 80.39 | 52.08 |
| 8 | 106.45 | 78.66 |

A separate three-order study used 160 documents per configuration. The long fixture reached 170–256 tokens; its timing shifted substantially in one order. The values below are **median trial** throughput, not pooled throughput.

| Sequence group | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Unit |
| --- | ---: | ---: | ---: | ---: | --- |
| Short, 11–14 tokens | 56.66 | 81.11 | 80.10 | 105.90 | documents/s |
| Long, 170–256 tokens | 3.81 | 4.78 | 5.15 | 5.06 | documents/s |

## Multilingual E5

The original passage-role characterization used three fixture groups, four independent execution orders, and sequential batching. Each fixture has two examples each in English, German, Spanish, Greek, Japanese, and Hebrew. Medium and long texts contain repeated prose to obtain controlled lengths. The entries are **pooled throughput** across the four orders.

| Group | Token lengths | Batch 1 | Batch 2 | Batch 4 | Batch 8 | Unit |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Short | 19–31 | 20.37 | 19.48 | 27.47 | 16.36 | documents/s |
| Medium | 100–119 | 4.75 | 4.58 | 6.23 | 5.91 | documents/s |
| Long | 382–396 | 1.16 | 1.28 | 1.41 | 1.57 | documents/s |

The short batch-8 configuration had 23.06% padding. The medium group exhibited a fast timing regime in one order, making its batch ranking uncertain. A later eight-block medium repeat produced pooled rates of 4.55, 4.68, 5.88, and 6.93 documents/s for batches 1, 2, 4, and 8 respectively, again with fast intervals. A four-block monitored repeat produced 3.95, 3.56, 5.83, and 5.55 documents/s. Its fastest batch-4 interval reached 14.74 documents/s while other batch-4 blocks ran at 4.77–4.95; this coincided with higher Windows frequency and processor-utility counters. It did not establish a thermal or power cause.

## Matched-window batching comparison

Both strategies tokenized the same bounded input windows. Three independent trials rotated strategy and batch-size order. The short group processed 168 documents per configuration; medium and long processed 48 each. The table uses pooled throughput and actual padded-token counts. Warm-up batches are excluded.

| Group | Batch | Sequential docs/s | Length-bucketed docs/s | Padding: sequential → bucketed |
| --- | ---: | ---: | ---: | ---: |
| Short | 1 | 18.47 | 16.56 | 0 → 0% |
| Short | 2 | 21.39 | 20.67 | 7.05 → 0.51% |
| Short | 4 | 24.46 | 27.51 | 15.55 → 1.37% |
| Short | 8 | 20.45 | 22.58 | 23.06 → 3.05% |
| Medium | 1 | 4.12 | 4.16 | 0 → 0% |
| Medium | 2 | 3.75 | 3.82 | 3.60 → 0% |
| Medium | 4 | 5.09 | 5.46 | 5.40 → 0% |
| Medium | 8 | 5.72 | 6.02 | 7.27 → 0.68% |
| Long | 1 | 1.07 | 1.06 | 0 → 0% |
| Long | 2 | 1.28 | 1.25 | 0.92 → 0% |
| Long | 4 | 1.46 | 1.41 | 1.88 → 0% |
| Long | 8 | 1.50 | 1.55 | 2.29 → 0.15% |

For batch 8, padded positions fell from 5,040 to 4,000 short, 5,664 to 5,288 medium, and 19,008 to 18,600 long. Reduced padding is verified for these fixtures. Throughput was less consistent: short batch-8 sequential trials ran at 16.05, **50.95**, and 15.45 documents/s, versus 23.70, 21.68, and 22.44 bucketed. The fast sequential interval coincided with higher Windows total-frequency and processor-utility readings, but only three one-second counter samples fell inside it. Medium batch 8 was near tied in one trial and favored bucketing in two; long batch 8 favored bucketing by a small margin in all three. These results do not justify a general batching speedup claim.

## Correctness and measurement limits

Both models returned normalized 384-dimensional vectors in CPU smoke tests. Six E5 outputs matched a CPU reference with maximum absolute difference `1.639e-7`. Saved pre-change and final JSONL output matched exactly for six E5 and eight MiniLM inputs, including input order; bucketed E5 output also matched exactly for those six inputs.

Windows frequency and processor-utility counters were logged during the matched-window study. CPU package temperature and power were unavailable in that non-elevated run. The results use a small number of independent trials, contain transient fast regimes, and come from one machine. No comparison with another inference engine or claim of optimized hardware behavior is made.

## Matched-window repeat

This repeat used the same E5 passage fixtures, F32 CPU model, 64-input tokenizer window, and artifact fingerprint `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`. The dataset fingerprints were `488ce338cc825ae83c938162b55a5aba75d54bb34384147cb3d4b062b5849421` (short), `8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080` (medium), and `e2432e25a4f113322071156f03902c29749f081e4d9a0e9aa01d6710254f4390` (long). Each strategy used the same tokenizer-call boundaries and processed the same texts. Three independent processes rotated batch-size order `1,2,4,8`, `4,8,1,2`, and `8,1,2,4`, alternating which strategy ran first. Each configuration had three warm-up batches. The primary short repeat measured 168 documents per trial; medium and long measured 48 each. Model loading and warm-up were excluded from measured throughput.

The table gives each trial's **end-to-end documents/s**, including tokenization and scheduling. Padding is the share of padded token positions per measured pass. Short results use the longer repeat because the initial 48-document short intervals were often too brief for useful one-second telemetry.

| Group | Batch | Sequential trials | Bucketed trials | Padding, sequential → bucketed |
| --- | ---: | --- | --- | ---: |
| Short | 1 | 21.12, 21.44, 21.06 | 21.54, 21.47, 20.88 | 0 → 0% |
| Short | 2 | 20.92, 20.99, 19.21 | 23.43, 23.47, 22.53 | 7.05 → 0.51% |
| Short | 4 | 28.34, 28.59, 27.75 | 28.86, 31.46, 30.57 | 15.55 → 1.37% |
| Short | 8 | 16.68, 16.57, 16.49 | 25.26, 25.50, 24.17 | 23.06 → 3.05% |
| Medium | 1 | 17.04, 4.34, 18.12 | 17.64, 4.45, 4.30 | 0 → 0% |
| Medium | 2 | 13.94, 3.78, 5.98 | 15.17, 3.99, 3.94 | 3.60 → 0% |
| Medium | 4 | 14.66, 5.48, 5.05 | 16.10, 5.63, 5.48 | 5.40 → 0% |
| Medium | 8 | 14.72, 6.12, 9.97 | 6.59, 6.94, 6.65 | 7.27 → 0.68% |
| Long | 1 | 1.11, 1.17, 1.12 | 1.14, 1.38, 1.12 | 0 → 0% |
| Long | 2 | 1.33, 1.34, 1.33 | 1.91, 1.30, 1.36 | 0.92 → 0% |
| Long | 4 | 1.51, 1.52, 1.52 | 1.53, 1.58, 1.55 | 1.88 → 0% |
| Long | 8 | 1.69, 1.79, 1.70 | 1.72, 1.75, 1.72 | 2.29 → 0.15% |

The extended short batch-8 repeat yielded pooled throughput of 16.58 sequential and 24.96 bucketed documents/s, with 5,040 versus 4,000 padded-token positions. Its pooled batch-8 P95 latencies were 501.4 and 495.2 ms. Medium batch-8 pooled throughput was 9.04 sequential and 6.72 bucketed documents/s, but the sequential trials span 6.12–14.72; this regime change prevents a stable strategy ranking. Long batch-8 pooled throughput was 1.72 versus 1.73 documents/s, a negligible difference at this sample size. Bucketing reduced padding in all three groups; its throughput benefit was repeatable for short batch 8, mixed for medium, and small or absent for long.

Windows counters were sampled at one-second intervals through a 30-second idle baseline, execution, and 30-second cooldown. The full run collected 1,332 valid samples; the extended short repeat collected 259. Fast medium intervals coincided with higher reported `Actual Frequency` and `% Processor Utility`. Those counters do not establish effective clock speed or the cause of the timing shift. The current process could not read the PawnIO device, so CPU package temperature and power were **unavailable**; neither is treated as zero. No thermal or power cause is established.

## Medium repeat with package sensors

An elevated, read-only sensor pilot first obtained 45 valid CPU package temperature and power samples. The subsequent medium-only repeat kept the same model artifact and dataset fingerprints above, passage role, F32 inference, 64-input window, and three rotated orders. Each configuration processed 168 documents and 18,382 actual tokens per trial after three warm-up batches. Both strategies used three tokenizer windows per trial. Results below are **individual end-to-end trial rates**, in documents/s; the three orders are the same as in the preceding repeat.

| Batch | Sequential trials | Bucketed trials | Padding, sequential → bucketed |
| ---: | --- | --- | ---: |
| 1 | 8.57, 15.40, 14.41 | 15.10, 15.35, 12.46 | 0 → 0% |
| 2 | 11.14, 11.45, 11.93 | 13.38, 13.79, 5.00 | 3.60 → 0.17% |
| 4 | 13.95, 13.64, 13.00 | 13.20, 14.76, 12.79 | 5.40 → 0.57% |
| 8 | 11.73, 13.20, 12.05 | 14.25, 13.41, 13.60 | 7.27 → 1.22% |

The batch-8 bucketed configuration was faster in all three trials of this monitored repeat. Other batch rankings remained mixed. The unusually slow bucketed batch-2 third trial is retained; its 84 measured batch latencies had a median of 471.9 ms, versus 151.3 and 150.2 ms in the first two trials.

The monitor recorded 431 one-second LibreHardwareMonitor samples and 430 Windows counter samples across idle baseline, benchmark, and cooldown. All 24 configuration intervals had valid package temperature and power readings. Across the full capture, package temperature ranged from 48 to 87 °C and power from 1.5 to 29.0 W; AC power and the Balanced plan were recorded. During the slow batch-2 interval, package power averaged 12.3 W and package temperature 73.9 °C, versus 23.5–23.6 W and 79.6–82.8 °C in the first two bucketed batch-2 trials. In the first five seconds of the slow interval, the four hyperthreaded-core load sensors averaged 83.8% and the four single-threaded-core load sensors 94.0%; during the following 12 seconds they averaged 8.1% and 99.5%, respectively. Their associated P-core clock readings also fell. VECTRA's sampled process CPU time accumulated more slowly during that interval. These readings are consistent with work becoming concentrated on the single-threaded cores, but they do not identify the scheduler decision or establish causation. The falling temperature and power do not support a simple rising-temperature explanation for this particular slowdown. No direct thermal or power throttling event sensor was available.

The monitoring processes used 10.75 CPU seconds for LibreHardwareMonitor and 1.125 CPU seconds for Windows counters over roughly seven minutes. The monitoring load is small but not passive. The elevated run cannot be treated as identical to the earlier non-elevated runs: its medium configurations often occupied a faster operating regime. Further controlled core-placement experiments would be needed before attributing that difference to elevation, monitoring, power policy, or scheduling.

## CPU kernel screening

A release-mode profile separated pooling from L2 normalization without changing inference math. Each row below is one batch-4 screening run; the percentages use measured end-to-end workload time and exclude model loading. These short runs establish the approximate cost distribution, not a throughput ranking.

| Model and input group | Documents | Transformer | Pooling and output conversion | Normalization |
| --- | ---: | ---: | ---: | ---: |
| MiniLM short | 24 | 99.28% | 0.361% | 0.019% |
| MiniLM long | 24 | 99.13% | 0.679% | 0.001% |
| E5 short | 24 | 99.62% | 0.245% | 0.006% |
| E5 medium | 24 | 99.56% | 0.378% | 0.001% |
| E5 long | 24 | 99.72% | 0.238% | <0.001% |

The locked CPU stack is Candle 0.11.1 with `gemm` 0.19.0 and Rayon enabled. The host reports AVX2 and FMA support; this alone does not prove which instructions were executed. An isolated, counterbalanced synthetic probe compared the current F64-accumulating normalization with an AVX2 implementation that retains F64 accumulation. Across two probe processes, median time for 384 values was 625–922 ns for the current path and 297–393 ns for the AVX2 path. The tested vectors had zero maximum absolute output difference. A direct binary-mask pooling loop over a contiguous synthetic CPU tensor took 15–17 µs for batch 4 × 128 × 384, versus 0.89–0.96 ms for the current Candle pooling and output conversion. These are **operation-level** results; they do not include model execution or establish a production speedup. The probe also found AVX2 normalization slower for seven values.

Even eliminating pooling and normalization entirely would have saved at most about 0.7% of the measured workload time in these screening runs. No experimental kernel was connected to production inference, and no end-to-end optimized-versus-reference speedup is claimed. CPU operating-regime variation observed above is larger than this theoretical benefit. The isolated probe remains available for follow-up numerical and layout tests.

In separate long-fixture process runs, sampled peak working set was 183 MiB for MiniLM and 988 MiB for E5; sampled peak private memory was 186 and 899 MiB. These figures include model loading and are not per-kernel allocation measurements.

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

Even eliminating pooling and normalization entirely would have saved at most about 0.7% of the measured workload time in these screening runs. At the time of screening, no experimental kernel was connected to inference. The later opt-in end-to-end comparison is reported below. CPU operating-regime variation observed above is larger than this theoretical benefit.

In separate long-fixture process runs, sampled peak working set was 183 MiB for MiniLM and 988 MiB for E5; sampled peak private memory was 186 and 899 MiB. These figures include model loading and are not per-kernel allocation measurements.

## Opt-in pooling kernel end-to-end comparison

The experimental fused CPU mean-pooling path now runs behind a hidden opt-in CLI switch; Candle masked mean remains the default. The path reads actual BERT hidden states and binary attention masks, then uses the same L2 normalization as the default path. On eight E5 medium inputs, the two release-mode CLI paths produced exactly matching 384-dimensional embeddings: maximum absolute difference 0 across 3,072 values. A separate release-mode model test on 16 medium inputs also passed with maximum absolute difference 0. This validates the tested inputs and layouts, not all possible model inputs.

The paired study used pinned multilingual E5 artifacts (`bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`), the unchanged `e5_medium.txt` fixture (SHA-256 `8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080`), passage role, F32, sequential batching, batch size 4, five warm-up batches, and one measured trial per process. Each process measured 21 batches, 84 documents, and 9,191 actual input tokens (100–119 per input). Model loading was timed separately. Four blocks alternated execution order: Candle/fused, fused/Candle, Candle/fused, fused/Candle. These runs had no synchronized CPU telemetry.

| Block | Order | Candle docs/s | Fused docs/s | Candle transformer ms | Fused transformer ms | Candle pooling ms | Fused pooling ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Candle, fused | 1.620 | 11.800 | 51,574.7 | 7,110.4 | 236.10 | 2.66 |
| 2 | Fused, Candle | 2.036 | 1.805 | 41,093.8 | 46,507.1 | 151.00 | 4.54 |
| 3 | Candle, fused | 1.692 | 7.248 | 49,433.7 | 11,576.5 | 200.11 | 4.09 |
| 4 | Fused, Candle | 6.900 | 6.975 | 12,125.9 | 12,031.5 | 39.42 | 3.78 |

The fused path reduced recorded pooling time in every run. Paired end-to-end throughput ratios were 7.28, 0.89, 4.28, and 1.01. The transformer stage itself changed by several-fold across processes, so these data do **not** establish an end-to-end speedup or justify making the fused kernel the default. The medium fixture also covers only the lower end of the medium length group. The next comparison needs synchronized scheduler/core-placement and hardware-counter observations under a consistent CPU regime.

Windows Performance Toolkit 10.0.26100 listed `InstructionRetired`, `CacheMisses`, and `LLCMisses` PMU sources and last-branch-record support. Non-elevated attempts stopped at `xperf: error: Failed to configure counters`. The first elevated run captured a Candle PMU trace but lost 113 events; its report step failed before the fused and last-branch captures began. In that incomplete trace, a read of the measured interval found 2,913,305 retired-instruction *sample events* and 7,125 cache-miss *sample events* attributed to `vectra.exe`. These are not exact hardware counts or a valid cache-miss rate, and this first capture is excluded from the comparison below.

A corrected elevated capture then completed all three traces with **zero lost events or buffers**. The PMU runs used a 10,000,000 retired-instruction sampling interval, the same pinned E5 artifacts and dataset, passage role, batch size 4, five warm-up batches, and 84 measured documents / 9,191 tokens per run. Counts below are PMU *sample events attributed to `vectra.exe` within each measured interval*, not exact hardware-event totals. The generic `CacheMisses` source is not identified as a specific cache level here.

| Trace | Throughput (docs/s) | Transformer (ms) | Pooling (ms) | Retired-instruction samples | Cache-miss samples | Lost events |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Candle PMU | 6.419 | 13,039.8 | 37.98 | 11,870 | 5,003 | 0 |
| Fused PMU | 6.268 | 13,386.4 | 5.41 | 11,818 | 4,839 | 0 |

The fused run's pooling stage was 85.8% shorter, while its measured throughput was 2.4% lower and transformer time was 2.7% higher. This single sequential pair does not establish either an end-to-end improvement or a regression caused by pooling. Sampling intervals differ between PMU sources; dividing their sample counts is **not** a cache-miss rate. There is no per-kernel cache attribution from these traces.

The separate fused last-branch-record capture also had zero lost events and 916 `BranchInstructions` PMU samples attributed to VECTRA during measurement. A text dump contained about 35,083 branch records in that interval, but nearly all were attributed to kernel modules and none to the VECTRA module; the dump also reported an invalid event. It therefore does not establish the executed instruction or branch path of the fused pooling function. The capture is a sampled branch history, not a complete instruction trace. Further instruction-level analysis remains outstanding.

## CPU placement and quantization screening

The i5-12450H reported 12 logical CPUs: four two-thread higher-efficiency-class core pairs and four single-thread lower-class cores. On the unchanged pinned E5 medium fixture (SHA-256 `8b39a88cd5876bd76faa469b2444b5097a2898c78329f9002cdf6c824b4bf080`) with the same local artifact fingerprint `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`, a three-block release-mode placement pilot used passage role, F32, batch 4, three warm-up batches, and nine measured batches / 36 documents / 3,939 tokens per run. Four Rayon threads were requested; process affinity masks were verified. The per-block throughput values were:

| Block | Unrestricted | P cores | E cores | One thread per P core |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6.411 | 11.844 | 7.263 | 10.958 |
| 2 | 7.303 | 12.489 | 6.996 | 10.088 |
| 3 | 7.420 | 12.312 | 6.595 | 10.132 |

Units are documents/s. Median P-core throughput was 12.312 versus 7.303 unrestricted. The study did not trace individual worker placement or synchronize clock, temperature and power; it does not establish that affinity caused the earlier timing anomaly. The process sampled peak working set was about 1,155 MiB including model loading.

An isolated Candle 0.11.1 Q8_0 projection probe confirmed execution through `QMatMul::QTensor`. Median-of-three-process median latencies (ms) were:

| Matrix M×K×N | F32 | True Q8_0 | Reconstructed F32 |
| --- | ---: | ---: | ---: |
| 64×384×384 | .210 | .889 | .174 |
| 64×384×1536 | .462 | 1.880 | .480 |
| 64×1536×384 | .453 | .287 | .394 |

The first two batched shapes were roughly four times slower with true Q8_0; the contraction shape was faster. Single-row screens were mixed. This is an operator probe, not an end-to-end inference benchmark. Candle's public BERT API does not expose its internal projection layers for targeted replacement, so no quantized inference path was added.

A separate Q8_0 weight-reconstruction diagnostic ran the unchanged F32 BERT after selected weights were quantized and restored to F32. On 16 MiniLM texts, reconstructing all 36 projection matrices yielded maximum embedding coordinate error .004679, minimum corresponding-vector cosine .999749 and maximum pairwise-cosine error .005106. On 24 E5 texts across six languages, reconstructing all 72 projection matrices yielded .001893, .999936 and .001314 respectively. Top-1 and top-5 neighbor overlap were 100% on these small fixtures. The six-query E5 retrieval diagnostic had Recall@1 and MRR of 1.0 for both F32 and reconstructed weights. These data characterize sensitivity only; they do not validate true quantized end-to-end inference, speed, resident-memory savings or general semantic equivalence.

### E5 placement repeat with hardware telemetry

A four-block, order-balanced repeat used the same E5 medium fixture, model artifact fingerprint, passage role, F32 precision, batch size 4, three warm-up batches, and nine measured batches per process (36 documents / 3,939 tokens). Process affinity was verified for unrestricted, P-core, E-core and one-thread-per-P-core configurations. LibreHardwareMonitor sampled package temperature, package power, core clocks and host CPU load at about one-second intervals. A Windows scheduler trace recorded **zero lost events or buffers** and was aligned with the benchmark intervals.

| Block | Unrestricted | P cores | E cores | One thread per P core |
| --- | ---: | ---: | ---: | ---: |
| 1 | 5.675 | 10.104 | 5.861 | 9.495 |
| 2 | 5.790 | 10.634 | 6.246 | 8.815 |
| 3 | 5.767 | 9.034 | 6.210 | 7.325 |
| 4 | 6.375 | 10.681 | 6.139 | 8.943 |

Units are documents/s. Medians were 5.779, 10.369, 6.174 and 8.879 respectively. In all four unrestricted runs, scheduler context switches attributed the measured VECTRA CPU time to logical CPUs 8–11, the E-core group identified by Windows CPU Sets. P-only runs used logical CPUs 0–7. P-only/unrestricted throughput ratios ranged from 1.57 to 1.84. Median per-run mean package temperature was about 63.4 °C unrestricted versus 66.3 °C P-only; package power was about 10.0 versus 14.9 W. These observations support CPU placement as a contributor to the timing difference. They do not establish why Windows chose E cores, isolate affinity from other hardware-state changes, or show a thermal or power-throttling event. Sensor coverage was only 3–7 samples per measured interval, and monitor overhead was not measured in this repeat. No default scheduling policy was changed.

## Experimental transformer backends and selective Q8_0

The Candle F32 BERT path remains the default. A controlled Candle BERT path matched Candle hidden states exactly in local release tests on padded and truncated MiniLM (294,912 values) and multilingual E5 (589,824 values) batches; controlled F32 normalized embeddings also matched exactly across single, sequential batch-4 and length-bucketed batch-4 tests. The tested pinned-artifact fingerprints were MiniLM `4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a` and E5 `bff56fde738162918daebbd4c1f40c15c806db4b007026e0032b23c3e0746133`. These checks do not establish parity for every input.

An opt-in controlled variant quantizes only the feed-forward contraction weights once during model loading and executes those projections via Candle's genuine Q8_0 matrix multiplication. The MiniLM test observed maximum embedding coordinate error 0.003645, minimum corresponding cosine 0.999750 and maximum relative L2 error 0.02238; E5 observed 0.001626, 0.999960 and 0.00891. A separate 12-query, 12-passage, six-language diagnostic kept Recall@1 at 0.8333 and MRR at 0.8869 under Q8, while five complete query rankings changed. Its maximum pairwise cosine distortion was 0.002184. This small hand-written fixture is a numerical and retrieval sanity check, not evidence of broad semantic equivalence.

An independent MiniLM ONNX Runtime CPU control used a dynamic opset-18 export from the same pinned weights, with a CPU execution provider, four intra-op threads, one inter-op thread and BASIC graph optimization. On four short and four long inputs, normalized ONNX/Candle embeddings differed by at most 1.284e-7 and 1.160e-7 respectively, with corresponding cosines above 0.9999999999996. The ONNX graph and external tensor-data SHA-256 fingerprints were `f9a59043f0efef79039b9f8a1f4e78c91f6ade09a27382abc13122a45a623e5c` and `f372a00abd71937fe1ea11920f16b062458437e9118d502a4012c8f83c23c3ad`. ONNX is an isolated Python research control; it is not a Rust production dependency or selectable runtime backend.

A release-mode P-core-affinity screen on the i5-12450H used the same eight MiniLM inputs per sequence group, batch sizes 1/4, three counterbalanced process blocks, three warm-up batches and eight measured batches per run. Short inputs contained 11–14 actual tokens; long inputs 170–256. Median documents/s across the blocks were:

| Sequence group | Batch | Candle F32 | Controlled F32 | Q8 contraction | ONNX transformer only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1 | 97.94 | 109.32 | 105.71 | 266.41 |
| Short | 4 | 204.44 | 241.00 | 240.31 | 367.44 |
| Long | 1 | 9.17 | 8.91 | 9.93 | 27.05 |
| Long | 4 | 7.54 | 7.67 | 7.92 | 16.65 |

The ONNX column times pretokenized transformer execution only, while the Rust columns time VECTRA's embedding pipeline; these are **not equivalent end-to-end throughput measures**. Short controlled-F32 batch-1 results ranged from 72.75 to 139.45 documents/s across blocks. Long batch-4 Q8 was slightly ahead of controlled F32 in each block, but only eight batches were measured per run. Q8 MiniLM stored 3,760,128 bytes for six contraction matrices and added roughly 22–26 ms weight conversion at load. Sampled process peak working set was about 179.2 MiB with Q8 versus 186.8 MiB with F32 in this screen. No synchronized CPU clock, temperature, power or worker-placement trace was captured, and no experimental backend was promoted. A longer paired long-sequence trial with synchronized hardware and scheduler telemetry is needed before a performance conclusion.

## Paired MiniLM contraction study

The primary question was whether replacing the six feed-forward contraction projections with Candle Q8_0 improves long-input batch-4 throughput. The comparison uses the same controlled encoder on both sides. The original Candle BERT remains the default.

### Workload and controls

Windows 11, Core i5-12450H, 16 GB RAM, Rust 1.100.0 release, Candle 0.11.1, Tokenizers 0.22.2. Windows CPU Sets reported four higher-efficiency-class physical cores with SMT (logical processors 0–7 on this host) and four lower-class cores (8–11). The experiment explicitly restricted process affinity to the former and requested four Rayon threads. Process thread counts include non-Rayon threads. No scheduling or power policy changed globally.

MiniLM local files matched revision `0b6dc4ef7c29dba0d2e99a5db0c855c3102310d8` by artifact SHA-256 `4e97e813da90749eeb1fa71df3bb8da6d989c01e015d9187c2ee68e6b324437a`. This establishes content equivalence. Fixture SHA-256 values refer to the original bytes including line endings.

| Fixture | SHA-256 | Token lengths in file order |
| --- | --- | --- |
| long_sentences.txt | `37c6ef02f0dfa5e3edca933a6677e614cd5d59fbb4c039134e754c9f16213eb5` | 194, 194, 218, 206, 182, 256, 170, 194 |
| sentences.txt | `be0e403cca676d22911a0944556d45f943008344042be6dd3cd900bf8687cd3b` | 12, 12, 13, 14, 11, 13, 12, 13 |

The [runner](tools/paired.py) saves the order before launching children. Python random seed 7341 shuffles equal counts of F32-first and Q8-first pairs independently within each workload. Each process loads one backend offline, runs five warm-up batches and then one measured trial. There is no deliberate cooldown. Sequential batches use the same input order, truncation, 64-document tokenizer windows, Candle masked mean and L2 normalization. MiniLM ignores the passage role. Every measured trial cycles the entire fixture to reach 32 batches.

| Group | Batch | Pairs | Documents/process | Actual tokens | Positions including padding |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long | 4 | 12 | 128 | 25,824 | 30,336 |
| Long | 1 | 6 | 32 | 6,456 | 6,456 |
| Short | 4 | 6 | 128 | 1,600 | 1,728 |
| Short | 1 | 6 | 32 | 400 | 400 |

Throughput divides documents by monotonic elapsed embedding time, including tokenization and output restoration. Per-batch latencies cover scheduled batch execution. Loading, hardware discovery, warm-up, JSON serialization and shutdown are outside the measured trial. The [analysis](tools/analyze_paired.py) uses Q8/F32 within each paired block. The primary estimate is the median paired throughput ratio. The 95% percentile interval uses sorted bootstrap draws 250 and 9,750 of 10,000 (one-based), sampling whole paired blocks with replacement and seed 7341. Secondary configurations are exploratory. Few blocks and possible temporal dependence limit interval precision.

The prespecified practical target was at least 5% median improvement, interval entirely above one, passing numerical gates and no unexplained substantial tail regression. An interval spanning one or material unresolved confounding leaves the result inconclusive.

### Reproduction

Use a stable Rust toolchain, Python 3.10+ and psutil (capture used 7.2.2). Choose logical CPUs from the local topology. The runner requires an explicit list. The following list is specific to the measured host. Supply the local model directory in `VECTRA_MODEL_DIR`. Keep output under an ignored folder. Rerunning the same command resumes completed records after validation. Use one writer per directory and a new directory for a different binary or schedule.

```powershell
cargo build --release --bin vectra --example quant_matmul_probe
python tools/paired.py $env:VECTRA_MODEL_DIR outputs/smoke --cpus 0,1,2,3,4,5,6,7 --smoke
python tools/paired.py $env:VECTRA_MODEL_DIR outputs/study --cpus 0,1,2,3,4,5,6,7
python tools/analyze_paired.py outputs/study
python -m unittest discover -s tools
cargo test --release --test profile -- --ignored --nocapture
```

The schedule separates uninstrumented pairs, detailed component profiles, matching eight-batch controls and a secondary Candle reference. For a single detailed record add `--profile-transformer` to `bench` with `--experimental-backend controlled-f32` or `controlled-q8-contraction`. Each trial's optional `traces` array follows batch order. For each layer the parent record supplies the backend. With M = batch × padded sequence, H = hidden and I = intermediate, Q/K/V and attention output use M×H×H, expansion M×H×I and contraction M×I×H (M×K×N notation). The analyzer reports totals, means, medians, percentages and residuals. Inclusive layer and transformer times overlap their children and are never added to them.

### Paired results

F = controlled F32, Q = controlled Q8 contraction. Slash-separated values use F/Q order. Throughput columns are medians of process rates. P50 and P95 are milliseconds over pooled batch observations per backend (median and nearest-rank P95). The independent units for uncertainty are pairs.

| Group and batch | Docs/s | Tokens/s | P50 | P95 | Q wins/losses | Median Q/F | 95% interval | Change | Median P95 ratio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long × 4 | 10.69/10.70 | 2156.94/2157.87 | 397.94/394.76 | 448.03/444.54 | 8/4 | 1.0039 | 0.9546–1.0179 | +0.39% | 0.990 |
| long × 1 | 12.08/12.32 | 2436.15/2485.48 | 79.73/78.33 | 111.56/111.53 | 5/1 | 1.0287 | 0.9894–1.0413 | +2.87% | 0.990 |
| short × 4 | 244.51/271.89 | 3056.43/3398.62 | 15.97/14.57 | 19.14/17.07 | 6/0 | 1.0996 | 1.0733–1.1716 | +9.96% | 0.921 |
| short × 1 | 140.11/129.34 | 1751.41/1616.71 | 7.25/7.76 | 8.87/15.83 | 1/5 | 0.9259 | 0.7318–0.9844 | -7.41% | 1.158 |


| Group | Geometric mean | MAD | IQR | Min | Max | F first | Q first | First half | Last half |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long × 4 | 0.9976 | 0.0268 | 0.0539 | 0.9317 | 1.0890 | 1.0075 | 0.9874 | 1.0039 | 1.0070 |
| long × 1 | 1.0193 | 0.0072 | 0.0137 | 0.9580 | 1.0473 | 1.0208 | 1.0352 | 1.0345 | 1.0228 |
| short × 4 | 1.1139 | 0.0263 | 0.0563 | 1.0631 | 1.1949 | 1.0842 | 1.1151 | 1.1151 | 1.0835 |
| short × 1 | 0.8641 | 0.0108 | 0.0166 | 0.5489 | 1.0325 | 0.9148 | 0.9269 | 0.9148 | 0.9269 |

Order and half columns are subgroup medians of paired throughput ratios. MAD is unscaled and IQR uses inclusive quartiles.

<details><summary>Individual blocks, including all slow runs</summary>

| Group | Block | First | F docs/s | Q docs/s | Q/F rate | Q/F mean batch time | Q/F P95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| long × 4 | 1 | F | 9.1285 | 9.6671 | 1.0590 | 0.9444 | 0.8913 |
| long × 4 | 2 | Q | 10.7681 | 10.0321 | 0.9317 | 1.0738 | 1.0529 |
| long × 4 | 3 | Q | 10.7901 | 10.8561 | 1.0061 | 0.9941 | 1.0087 |
| long × 4 | 4 | Q | 10.7310 | 10.0584 | 0.9373 | 1.0672 | 1.2215 |
| long × 4 | 5 | F | 10.8102 | 10.8277 | 1.0016 | 0.9982 | 0.9802 |
| long × 4 | 6 | Q | 10.0183 | 10.9095 | 1.0890 | 0.9182 | 0.6789 |
| long × 4 | 7 | F | 10.7321 | 10.0937 | 0.9405 | 1.0633 | 1.1657 |
| long × 4 | 8 | Q | 10.4586 | 10.5980 | 1.0133 | 0.9867 | 0.9503 |
| long × 4 | 9 | F | 10.8159 | 10.8238 | 1.0007 | 0.9993 | 0.9996 |
| long × 4 | 10 | Q | 10.5687 | 10.2384 | 0.9688 | 1.0324 | 1.2297 |
| long × 4 | 11 | F | 10.5845 | 10.8218 | 1.0224 | 0.9781 | 0.9383 |
| long × 4 | 12 | F | 10.6513 | 10.7935 | 1.0134 | 0.9869 | 0.9640 |
| long × 1 | 1 | F | 12.0839 | 11.5769 | 0.9580 | 1.0435 | 1.0715 |
| long × 1 | 2 | F | 12.1141 | 12.5321 | 1.0345 | 0.9664 | 0.9750 |
| long × 1 | 3 | Q | 11.8361 | 12.2525 | 1.0352 | 0.9656 | 0.9730 |
| long × 1 | 4 | F | 11.9373 | 12.1850 | 1.0208 | 0.9796 | 0.9986 |
| long × 1 | 5 | Q | 12.1104 | 12.3867 | 1.0228 | 0.9781 | 0.9807 |
| long × 1 | 6 | Q | 12.0663 | 12.6375 | 1.0473 | 0.9546 | 1.0014 |
| short × 4 | 1 | Q | 243.0671 | 279.1079 | 1.1483 | 0.8705 | 0.9583 |
| short × 4 | 2 | F | 246.8501 | 267.6305 | 1.0842 | 0.9230 | 1.0037 |
| short × 4 | 3 | Q | 251.9806 | 280.9821 | 1.1151 | 0.8970 | 0.9232 |
| short × 4 | 4 | F | 245.9622 | 261.4920 | 1.0631 | 0.9419 | 0.8850 |
| short × 4 | 5 | F | 231.1086 | 276.1495 | 1.1949 | 0.8380 | 0.5840 |
| short × 4 | 6 | Q | 241.2366 | 261.3701 | 1.0835 | 0.9230 | 0.9190 |
| short × 1 | 1 | F | 142.5032 | 130.3618 | 0.9148 | 1.0917 | 1.1247 |
| short × 1 | 2 | F | 126.9987 | 69.7073 | 0.5489 | 1.8158 | 3.8082 |
| short × 1 | 3 | Q | 121.1508 | 125.0940 | 1.0325 | 0.9660 | 0.8412 |
| short × 1 | 4 | Q | 138.4378 | 128.3114 | 0.9269 | 1.0783 | 1.0509 |
| short × 1 | 5 | Q | 144.5750 | 133.7259 | 0.9250 | 1.0803 | 1.1915 |
| short × 1 | 6 | F | 141.7882 | 132.7563 | 0.9363 | 1.0681 | 1.2082 |

</details>

### Component attribution and Amdahl estimates

![Softmax led long batch 4, followed by expansion and contraction.](assets/components.svg)

Two eight-batch profiles per backend and workload, separate from the primary timing runs. Each layer component has 96 observations per backend for long batch 4. Embedding preparation includes mask construction (16 observations). Q/K/V include head transforms, and norm rows include residual additions. The disjoint timers use monotonic wall time. Timer bookkeeping, cleanup and layer checks enter the residual. No extra tensor materialization is requested. Percentages use sums over the corresponding profiled runs.

| Long batch 4 | F total ms | Q total ms | F mean ms | F median ms | F % transformer | F % pipeline | Q % pipeline |
| --- | --- | --- | --- | --- | --- | --- | --- |
| softmax | 1246.736 | 1309.825 | 12.987 | 13.455 | 21.780 | 21.609 | 21.716 |
| expansion | 909.288 | 944.430 | 9.472 | 9.458 | 15.885 | 15.761 | 15.658 |
| contraction | 583.132 | 624.110 | 6.074 | 6.028 | 10.187 | 10.107 | 10.347 |
| scale_mask | 537.791 | 551.937 | 5.602 | 5.794 | 9.395 | 9.321 | 9.151 |
| scores | 425.357 | 452.522 | 4.431 | 4.392 | 7.431 | 7.373 | 7.503 |
| activation | 423.929 | 442.104 | 4.416 | 4.488 | 7.406 | 7.348 | 7.330 |
| query_head | 268.509 | 264.993 | 2.797 | 2.756 | 4.691 | 4.654 | 4.393 |
| value_head | 259.229 | 271.514 | 2.700 | 2.722 | 4.529 | 4.493 | 4.502 |
| value_matmul | 258.890 | 265.796 | 2.697 | 2.604 | 4.523 | 4.487 | 4.407 |
| key_head | 253.950 | 264.579 | 2.645 | 2.692 | 4.436 | 4.402 | 4.387 |
| attention_output | 163.112 | 172.093 | 1.699 | 1.595 | 2.849 | 2.827 | 2.853 |
| ffn_norm | 101.159 | 104.118 | 1.054 | 0.997 | 1.767 | 1.753 | 1.726 |
| attention_norm | 96.669 | 102.936 | 1.007 | 0.990 | 1.689 | 1.676 | 1.707 |
| merge_heads | 38.505 | 41.076 | 0.401 | 0.394 | 0.673 | 0.667 | 0.681 |
| embedding_mask | 32.957 | 36.271 | 2.060 | 1.942 | 0.576 | 0.571 | 0.601 |

Inclusive F/Q totals in milliseconds are elapsed 5769.40/6031.53, transformer 5724.28/5983.92, inclusive_layer_ms 5685.50/5941.51, residual 125.07/135.62.

For each workload p is baseline contraction time divided by total profiled embedding time. The measured contraction factor s is F/Q contraction time. Prediction = 1/(1−p+p/s), ceiling = 1/(1−p). Residual is observed minus predicted. The observed ratio is from the independent uninstrumented pairs. Last columns show median elapsed-time ratios with profiling enabled versus disabled on equal eight-batch workloads.

| Group | p | s | Prediction | Ceiling | Observed | Residual | Profile F | Profile Q |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long × 4 | 0.1011 | 0.9343 | 0.9929 | 1.1124 | 1.0039 | 0.0109 | 0.9774 | 0.9765 |
| long × 1 | 0.1292 | 1.2747 | 1.0286 | 1.1483 | 1.0287 | 0.0000 | 0.9930 | 1.0094 |
| short × 4 | 0.2456 | 1.7438 | 1.1170 | 1.3255 | 1.0996 | -0.0174 | 0.9927 | 1.0765 |
| short × 1 | 0.2443 | 2.2665 | 1.1581 | 1.3233 | 0.9259 | -0.2322 | 1.0060 | 1.0939 |

### Startup and memory

Median milliseconds per process. First batch sums load and first warm-up execution, excluding CLI hardware discovery. At batch 1 this estimates time to first embedding. Q8 conversion is included in load. Sampled peak covers process lifetime and steady working set uses the median of samples within each trial, then the median across processes. Short trials can fall between polls.

| Group | Load F/Q | Q conversion | First batch F/Q | Peak MiB F/Q | Steady MiB F/Q | Extra load ms | Saved ms/doc | Break-even docs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| long × 4 | 300.51/308.55 | 22.05 | 660.54/666.05 | 173.7/163.1 | 128.6/121.2 | 7.8 | 0.3563 | 22 |
| long × 1 | 305.12/295.68 | 19.4 | 401.08/402.33 | 117.6/113.7 | 111.4/105.5 | 14.22 | 2.2976 | 7 |
| short × 4 | 287.24/312.06 | 20.49 | 316.59/337.76 | 107.6/100.5 | 107.3/100.4 | 8.81 | 0.3645 | 25 |
| short × 1 | 292.75/333.25 | 22.5 | 304.46/348.27 | 105.5/103.7 | 105.6/98.4 | 43.41 | -0.5656 | unresolved |

Break-even divides median paired extra load by median paired time saved per document, rounded up, only when both are positive. These estimates are conditional on noisy point estimates. No positive saving means no established crossing. A negative startup difference cannot establish faster loading.

The six contraction tensors occupy 14,155,776 bytes in F32 and 3,760,128 bytes in Q8_0 (32 signed bytes and an FP16 scale per block). Other projections and biases remain F32. The original checkpoint is still required. Peak samples can miss temporary conversion buffers. At short batch 1, steady-state coverage was only 5 F and 7 Q samples across six processes per backend, with one F process entirely missed. The two medians can therefore describe different process subsets. The 25-document short batch-4 estimate merits replication. Neither long workload established reliable payback.

### Telemetry and measurement limits

The runner checked the inherited CPU set on launch and while polling. During primary measurement the process had 11 OS threads observed, including support threads. Four Rayon workers were requested through the environment. No elevated scheduler trace was available to identify individual worker residency. The existing LibreHardwareMonitor reader returned null clocks and temperatures and zero package power without elevation. These hardware readings are unavailable. There is no evidence here about thermal or power throttling.

Primary measurement windows contained 548 F and 546 Q process samples (median spacing 267 ms). The median run used 3.76/3.75 CPU-seconds per wall second. Median run-average host utilization was 45.2/46.6%. Host percentages cover polling intervals and can cross a trial boundary. A separate eight-batch F32 check, ordered polling off/on/on/off, measured 3058/2940/3004/2959 ms. Polling changed elapsed time by −3.8% and +1.5% in the two pairs. Its cost remains unresolved.

A Windows Processor Frequency counter sidecar began after the first process. It recorded 131/133 time-aligned primary samples at a median 1.03 s cadence, with zero and three samples for the first two runs. Means of available run-level means across P logical processors were 1995/1994 MHz, and E processors 1808/1797 MHz. These generic readings often repeated a nominal value. They cannot establish effective clocks or explain outliers. To capture equivalent group-zero counters in a separate shell, run `powershell -NoProfile -File tools/sample_frequency.ps1 -OutputPath outputs/clocks.jsonl` after creating the output folder. Pass `--clocks outputs/clocks.jsonl` to the analyzer. Add `--chart` to regenerate the component figure.

The instrumentation controls ran in a separate phase after the detailed profiles. Long batch-4 median enabled/disabled ratios were 0.977 F and 0.977 Q. Individual short batch-1 Q ratios ranged from 0.998 to 1.190. Two controls per backend cannot separate timer overhead from temporal drift. No timing correction was applied. Two additional eight-batch default Candle runs returned 10.791 and 10.745 docs/s. They are excluded from paired estimates.

### Isolated matrix measurements

The existing [probe](examples/quant_matmul_probe.rs) accepts optional M values. M is batch × padded length. The controlled Q8 path explicitly reshapes to two dimensions and Candle 0.11.1 linear flattens contiguous inputs. These are synthetic dense products, excluding bias, model loading, one-time weight conversion and residual work. M = 12 and 56 represent short batches of one and four, 194 represents long batch one and 872 and 1024 cover both long batch-four shapes.

For each shape one process used four requested Rayon threads and the same explicit P-core affinity. Each path used three warm-ups and 12 measured calls in fixed F32, reconstructed F32, genuine Q8 order. Each latency cell is median/P95 in milliseconds (nearest-rank P95 is the maximum with 12 calls). Factor = F32 median divided by Q8 median. Error = maximum absolute output error versus F32 for Q8/reconstruction. The [summary tool](tools/projection_summary.py) also reports corresponding cosines and bytes. The reconstructed control runs floating-point matmul after dequantizing once. The genuine path requires `QMatMul::QTensor`. Any internal activation packing is included in that operator and was not separately measurable.

With CPU affinity already set for the experiment shell, run

```powershell
$env:RAYON_NUM_THREADS = '4'
.\target\release\examples\quant_matmul_probe.exe 12 56 194 872 1024 | python tools/projection_summary.py
```

| M | K | N | F32 | Q8 | Reconstructed | Factor | Max errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 | 1536 | 384 | 0.618/0.759 | 0.071/0.079 | 0.369/0.616 | 8.69 | 0.0224/0.0141 |
| 12 | 384 | 384 | 0.157/0.186 | 0.100/0.128 | 0.093/0.309 | 1.57 | 0.0077/0.0055 |
| 12 | 384 | 1536 | 0.178/0.233 | 0.263/0.274 | 0.193/0.274 | 0.68 | 0.0107/0.0077 |
| 56 | 1536 | 384 | 0.440/0.624 | 0.395/0.514 | 0.414/0.482 | 1.11 | 0.0224/0.0141 |
| 56 | 384 | 384 | 0.165/0.271 | 0.380/0.580 | 0.126/0.179 | 0.43 | 0.0089/0.0057 |
| 56 | 384 | 1536 | 0.336/0.572 | 1.199/1.535 | 0.312/0.411 | 0.28 | 0.0109/0.0080 |
| 194 | 1536 | 384 | 0.825/1.387 | 1.064/1.621 | 0.878/0.950 | 0.78 | 0.0232/0.0143 |
| 194 | 384 | 384 | 0.393/0.549 | 1.467/1.747 | 0.370/0.392 | 0.27 | 0.0093/0.0058 |
| 194 | 384 | 1536 | 0.976/1.008 | 5.437/5.661 | 0.980/1.040 | 0.18 | 0.0116/0.0080 |
| 872 | 1536 | 384 | 3.168/4.737 | 5.654/6.083 | 3.642/5.675 | 0.56 | 0.0232/0.0146 |
| 872 | 384 | 384 | 1.016/1.885 | 6.180/6.999 | 0.968/1.800 | 0.16 | 0.0096/0.0058 |
| 872 | 384 | 1536 | 4.042/6.350 | 21.526/26.406 | 4.082/6.623 | 0.19 | 0.0122/0.0081 |
| 1024 | 1536 | 384 | 4.795/8.083 | 6.471/7.171 | 4.072/7.104 | 0.74 | 0.0232/0.0146 |
| 1024 | 384 | 384 | 1.086/1.368 | 7.408/9.370 | 1.084/2.264 | 0.15 | 0.0103/0.0058 |
| 1024 | 384 | 1536 | 4.711/7.900 | 26.049/30.326 | 4.698/7.410 | 0.18 | 0.0122/0.0081 |

On the sampled contraction shapes Q8 beat F32 at 12 and 56 rows and lost at 194, 872 and 1,024. There is no measured crossover between the sampled points. The 12-row result is particularly sensitive to fixed path order and cold CPU state. Expansion lost at every shape. For square projections the storage comparison was 589,824 versus 156,672 bytes, and for each feed-forward projection 2,359,296 versus 626,688 bytes.

### Numerical checks

The [fixture regression](tests/profile.rs) used all 16 benchmark texts, a duplicate and an over-limit input, with both batching strategies at sizes 1 and 4. Both controlled paths produced identical traced and untraced embeddings. Against original Candle single-input outputs, maximum coordinate error, minimum cosine and maximum relative L2 were 1.12e−7, >0.999999999999 and 6.72e−7 for controlled F32 and 0.002987, 0.999844 and 0.01768 for Q8. The existing Q8 limits of 0.01, 0.9997 and 0.03 held. Tests also checked dimensions, normalization, ordering, truncation and all six layer traces. Loading rejects fallback from the quantized operator.

The existing [E5 diagnostic](tests/fixtures/backend_geometry.json) was rerun with query and passage roles. All three backends scored Recall@1 of 10/12, Recall@5 of 11/12 and MRR 0.8869. Controlled F32 preserved all rankings. Q8 preserved top-1 and top-3 membership, with 96.67% top-five overlap, five changed full rankings and 0.002184 maximum pairwise cosine distortion. These 12 synthetic pairs provide limited regression coverage.

### Interpretation

**Long batch 4 was inconclusive.** Eight Q8 wins yielded a median +0.39%, well below the 5% target, with an interval spanning zero. F-first pairs favored Q8 by 0.75% while Q-first pairs favored F32 by 1.26%. The two halves had similar medians. One Q8 tail ratio reached 1.23. The long batch-1 estimate also crossed parity. All observations were retained.

Short batch 4 showed a promising exploratory +9.96% in six wins. The measured in-model contraction factor of 1.744 predicted +11.70%. Short batch 1 instead regressed by 7.41% despite a projected +15.81%. That case includes a 0.549 throughput ratio and higher tail latency. Different process states and short profiling windows can violate the fixed-other-cost assumption. Layout, activation packing, cache behavior and worker placement remain possible explanations without direct attribution.

Keep selective Q8 experimental. At long batch 4, even eliminating contraction entirely would yield only 1.112× under fixed other costs. Softmax accounted for 21.61% of the F32 pipeline, suggesting a 1.276× ideal bound if it alone became free. The next experiment should isolate masked attention softmax at 218 and 256 positions with 12 heads, preserving masks and F32 numerical checks, then measure any candidate end to end in a longer paired repeat.

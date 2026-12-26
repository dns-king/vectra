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

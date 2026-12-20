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

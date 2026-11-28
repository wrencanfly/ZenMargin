# Accuracy

Autoregressive generation with each attention method in place of the model's own. RULER: 20
prompts per task at 8K to 32K (15 per task on Phi-4-mini and Qwen2.5-3B), 180 prompts at 48K on
Llama-3.1-8B. LongBench: the official 10 English tasks, 300 prompts (6 tasks, 180 prompts on
Phi-4-mini). No method is retrained or calibrated except where noted.

| Method | Llama-3.1-8B R-8K | R-16K | R-32K | R-48K | LB-10 | Qwen2.5-7B R-8K | R-16K | R-32K | LB-10 | Phi-4-mini R-16K | R-32K | LB-6 | Qwen2.5-3B R-16K | R-32K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bf16 | 93.50 | 94.38 | 99.79 | 99.86 | 49.14 | 90.17 | 89.62 | 82.21 | 45.37 | 98.06 | 98.33 | 33.86 | 73.94 | 70.39 |
| SageAttention2++ (8-bit) | 94.54 | 95.00 | 99.79 | 100.00 | 49.22 | 90.33 | 89.96 | 80.62 | 45.19 | 97.50 | 97.83 | 34.37 | 77.78 | 70.33 |
| K8V4-wide (8-bit keys) | 96.04 | 95.83 | 99.79 | 99.72 | 49.05 | 90.33 | 89.33 | 82.46 | 45.64 | 96.11 | 95.00 | 33.17 | 75.83 | 66.67 |
| ThriftAttention 5%, as released | | 96.67 | 98.54 | 98.36 | 49.50 | 0.62 | 0.00 | 1.67 | 3.78 | 96.11 | 95.61 | 32.55 | 43.11 | 11.39 |
| ThriftAttention 5% + our centring and transform | | | | 99.44 | | 89.00 | 88.17 | 72.67 | 45.17 | 96.67 | 96.94 | 31.20 | 70.00 | 67.33 |
| One limb, centring only | 94.50 | 92.12 | 93.92 | 90.83 | 47.53 | 89.58 | 82.04 | 46.79 | 44.18 | 87.78 | 84.72 | 24.68 | 57.17 | 60.56 |
| One limb, centring + transform | | | | 95.50 | 48.10 | 89.96 | 85.62 | 67.12 | 45.60 | 91.06 | 89.22 | 29.68 | 69.11 | 64.72 |
| **ZenMargin-FWHT, delta = 1** | 94.21 | 95.83 | 99.38 | **100.00** | 49.80 | 90.00 | 88.79 | **81.71** | 45.36 | 96.94 | 96.72 | 33.42 | 76.61 | **70.44** |
| **ZenMargin-FWHT, delta = 2** | 94.50 | 95.83 | 99.38 | **100.00** | **49.82** | 89.83 | **90.00** | 80.08 | **45.39** | 97.22 | **97.28** | **35.30** | **77.28** | 68.72 |
| ZenMargin-Band, delta = 1, band window 4 | 94.67 | 95.62 | 99.38 | 100.00 | 48.95 | 89.96 | 88.25 | 64.12 | 44.91 | 97.78 | 96.17 | 31.81 | 75.22 | 69.39 |

Notes on the table: at R-48K on Llama-3.1-8B, K8V4-wide, one limb with centring only, delta = 2
and the band variant were run on 90 prompts instead of 180. The Qwen2.5-7B "R-32K" prompts
average 38.7K tokens, beyond the length the band rotation was calibrated at (6K); that is the
reason for its 64.12.

## Reading it

- **Conditioning alone is not enough.** One limb with centring and the transform is significantly
  below bf16 on Llama-3.1-8B at 48K (95.50% against 99.86%; paired difference -4.36 points, 95%
  interval -7.33 to -1.83), and loses 7 to 9 points on Phi-4-mini and 15 on Qwen2.5-7B at 32K.
- **With the margin gate the difference to bf16 is not significant.** Llama-3.1-8B at 48K: 100.00%
  against 99.86% (p = 0.73). LongBench, 300 prompts: 49.80 against 49.14 (difference +0.66, 95%
  interval -1.40 to +2.74).
- **All 13 RULER tasks**, including diffuse aggregation and multi-document questions, on
  Llama-3.1-8B: 83.63% against 83.23% bf16 at 16K (260 prompts) and 86.50% against 86.85% at 32K
  (195 prompts); neither difference is significant.
- **ThriftAttention as released collapses on the Qwen models** (large key offset). With our
  centring and transform in front it recovers, but stays 9.5 points below bf16 on Qwen2.5-7B at
  32K.

## Which part does what

Qwen2.5-3B, RULER at 19.6K, 60 prompts, average of four tasks:

| Conditioning | Which blocks are refined | Refined with | Score |
|---|---|---|---:|
| (bf16) | | | 74.67% |
| centring | none | | 52.42% |
| centring + transform | none | | 66.58% |
| none | block-mean proxy, 5% (ThriftAttention as released) | FP16 copy | 40.08% |
| centring + transform | block-mean proxy, 5% (ThriftAttention kernel) | FP16 copy | 68.75% |
| centring + transform | block-mean proxy | second limb | 77.17% |
| centring + transform | margin gate | FP16 copy | 76.50% |
| **centring + transform** | **margin gate** | **second limb** | **78.67%** |

A second 4-bit limb refines as well as a 16-bit copy does. With 60 prompts, differences of a few
points between the last three rows are within noise.

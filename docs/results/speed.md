# Speed

One RTX 5090 (compute capability 12.0, 32 GB, 575 W). ZenMargin and K8V4-wide timings are end to
end: key centring, Hadamard transform or rotation, quantisation, packing and attention. Error is
the relative L2 distance of the layer's attention output to exact attention.

## One layer of causal prefill attention on real activations

Qwen2.5-7B (31.2K tokens), Nanbeige4.2-3B (31.3K) and Llama-3.1-8B (65.5K, mean of 8 layers on
`gov_report` text).

| Method | Qwen2.5-7B ms | x FA2 | error | Nanbeige ms | x FA2 | error | Llama-3.1-8B ms | TFLOPS | x FA2 | error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch SDPA, FlashAttention-2 (bf16) | 32.98 | 1.00 | 0 | 55.73 | 1.00 | 0 | 162.92 | 216 | 1.00 | 0 |
| PyTorch SDPA, cuDNN (bf16) | 30.71 | 1.07 | 0 | 52.21 | 1.07 | 0 | 152.21 | 231 | 1.07 | 0 |
| ThriftAttention, 5% FP16 | | | | 20.48 | 2.72 | 0.182 | 66.44 | 530 | 2.45 | 0.089 |
| ThriftAttention, 10% FP16 | | | | 24.05 | 2.32 | 0.164 | 72.37 | 486 | 2.25 | 0.073 |
| SageAttention2++ (8-bit) | 12.49 | 2.64 | 0.032 | 20.93 | 2.66 | 0.025 | 60.67 | 580 | 2.69 | 0.034 |
| FlashInfer 0.7.6 NVFP4, with / without block mean | | | | | | | 52.32 / 42.05 | 673 / 837 | 3.02 / 3.76 | 0.140 / 0.185 |
| K8V4-wide (8-bit keys, same kernel design) | 9.34 | 3.53 | 0.080 | 16.04 | 3.47 | 0.064 | 46.55 | 756 | 3.50 | 0.093 |
| ZenMargin, one limb + transform (nothing refined) | 6.99 | 4.72 | 0.207 | 11.75 | 4.74 | 0.245 | 33.83 | 1040 | 4.82 | 0.224 |
| **ZenMargin-FWHT, delta = 1** | **7.90** | **4.17** | **0.045** | **13.89** | **4.01** | **0.056** | **37.16** | **947** | **4.38** | **0.063** |
| **ZenMargin-FWHT, delta = 2** | 8.17 | 4.04 | 0.042 | 14.81 | 3.76 | 0.046 | 37.86 | 929 | 4.30 | 0.057 |
| ZenMargin-Band, delta = 1, band window 4 | 9.14 | 3.61 | 0.042 | 16.64 | 3.35 | 0.045 | 40.42 (one layer) | 870 | 4.04 | |

Baselines: official SageAttention2++ v2.2.0 with native GQA; official ThriftAttention CUDA kernels;
FlashInfer 0.7.6 `nvfp4_attention_sm120` (causal, native GQA, including `quantize_qkv`; kernel
alone 40.1 to 40.8 ms).

The share of flagged tile-stages over all 32 layers of Llama-3.1-8B at 64K averages 1.28% at
delta = 1 (maximum 2.50%, layer 0) and 2.16% at delta = 2 (maximum 9.29%, layer 0). The slowest
layer (38.3 / 41.5 ms) is still faster than K8V4-wide (47.1 ms) and SageAttention2++ (62.1 ms).

## Different workloads

Because refinement depends on the data, we timed six workloads on Llama-3.1-8B at 64K: peaked
retrieval, diffuse word aggregation (two kinds), multi-document question answering, dense prose
and repetitive code. End-to-end time stays within 0.9% (36.99 to 37.32 ms, 943 to 951 TFLOPS);
flagged tile-stages 1.06% to 1.74%.

## Context length

Llama-3.1-8B, one layer, 4K to 128K: the flagged share falls from 18.3% at 4K to 1.2% at 64K and
0.7% at 128K. Packing takes 17% to 19% of the time at 4K to 8K, 3.7% at 64K and 1.8% at 128K; the
Hadamard transform adds at most 0.01 ms. At 128K the kernel reaches 967 TFLOPS, 4.44x
FlashAttention-2 and 1.62x SageAttention2++.

## Time to first token, whole model, 64K prompt

| Model | bf16 | ZenMargin | speed-up |
|---|---:|---:|---:|
| Llama-3.1-8B | 9.95 s | 5.97 s | 1.67x |
| Qwen2.5-7B | | | 1.57x |
| Qwen2.5-3B | | | 1.82x |
| Phi-4-mini | | | 1.91x |

On Llama-3.1-8B the same prompt takes 6.90 s with ThriftAttention 5%, 6.78 s with SageAttention2++
and 6.31 s with K8V4-wide.

## Sustained load

The 4-bit kernels draw enough power to reach the 575 W limit of the RTX 5090, where the clock
drops; the 8-bit-key kernel stays far below it. The timings above are medians of short runs. After
warm-up under sustained load, the advantage of ZenMargin over K8V4-wide is 1.11x to 1.22x. When
comparing kernels, say which of the two regimes was measured.

## Reproducing with `examples/bench.py`

`python examples/bench.py --decode` on synthetic tensors in the geometry of Llama-3.1-8B (8 key/value
heads, 4 query heads each), RTX 5090, prebuilt binary; milliseconds per layer, end to end:

| Tokens | SDPA bf16 | K8V4-wide | One limb + transform | ZenMargin-FWHT, delta = 1 | refined | TFLOPS |
|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 2.79 | 0.72 (3.90x) | 0.62 (4.51x) | 0.80 (3.49x) | 23.4% | 689 |
| 16,384 | 10.58 | 2.81 (3.77x) | 2.35 (4.51x) | 2.66 (3.98x) | 12.1% | 827 |
| 32,768 | 41.05 | 11.01 (3.73x) | 8.20 (5.01x) | 9.27 (4.43x) | 6.1% | 949 |
| 65,536 | 161.64 | 45.00 (3.59x) | 31.95 (5.06x) | 35.08 (4.61x) | 3.1% | 1003 |

One decoding step at 65,536 keys takes 66 microseconds against 180 for bf16 SDPA (1143 GB/s). The
synthetic tensors are a little faster than real activations at the same length (35.1 against 37.2
ms at 64K); the tables above are the ones to quote.

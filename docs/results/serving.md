# Serving: decoding on the packed cache

ZenMargin-Cache keeps what prefill wrote: `rec1` and `rec2` per layer, the scales and the key
mean. The decoding kernel reads them as they are.

## Memory and traffic

| Cache | bytes per key and head, stored | read per decoding step |
|---|---:|---:|
| bf16 | 512 | 512 |
| FP8 | 256 | 256 |
| NVFP4, one limb | 144 | 144 |
| ZenMargin-Cache | 288 | about 146 (`rec1`, and `rec2` for 0.3% to 2% of stages) |

ZenMargin-Cache stores 12.5% more than an FP8 cache and reads 1.75x less per step. Tokens
generated after the prompt are held in bf16 until they are packed.

## One decoding step of one layer

The decoding kernel reaches 1131 to 1560 GB/s of effective bandwidth, and is 1.31x to 1.48x faster
than FlashInfer 0.7.6's XQA FP8 kernel at 64K.

## 32 layers of Llama-3.1-8B on one 32 GB RTX 5090

All 32 layers in the same decoding loop without framework overhead, on key/value caches of real
`gov_report` prompts; baselines are FlashInfer 0.7.6's SM120 XQA kernels. Tokens per second:

| Context | ZenMargin-Cache, delta = 1 | XQA bf16 | XQA FP8 | XQA NVFP4 (one limb) |
|---|---:|---:|---:|---:|
| 32K, largest batch that fits | 369.5 (batch 7) | 156.6 (batch 3) | 321.7 (batch 7) | 387.8 at batch 7 |
| 64K, batch 3 | 176.9 | 61.6 | 156.5 | 187.3 |

- Against XQA bf16: 2.36x (32K) and 2.87x (64K) at peak, 1.30x at the same batch size (32K, 3).
- Against XQA FP8: 1.05x to 1.15x at every batch size from 3 to 7 at 32K, 1.13x at 64K.
- Against XQA NVFP4, which stores one limb: 94% to 95% of its throughput at equal batch size, with
  9x to 13x lower decoding error per layer (0.019 to 0.022 against 0.176 to 0.289). XQA NVFP4 fits
  larger batches (10 at 32K, 5 at 64K) and needs the cache re-packed after prefill.

Through the standard `transformers` cache interface (with its overhead), ZenMargin-Cache decodes
298.5 and 161.0 tokens/s at 32K and 64K, 3.55x and 4.38x the bf16 `DynamicCache`.

## Accuracy of prefill and decoding together

Llama-3.1-8B, everything through ZenMargin-Cache:

- RULER 16K and 32K: 100.0%.
- RULER at 67.6K (48 prompts): 100.0% in 28.0 GB, in 317 s. bf16 does not fit in 32 GB; exact bf16
  with the cache offloaded to host memory also scores 100.0% and takes 970 s. One limb with the
  same conditioning: 95.4%.
- LongBench, 300 prompts: 49.74 against 49.14 for bf16 (p = 0.50); one limb 47.28.

## Long outputs

With fixed, offline-calibrated scales, generated tokens can be packed into the records 64 at a
time (`pack_kv_chunk`: 0.011 ms per layer at batch 16) without touching what is stored, which
keeps the bf16 tail below 64 tokens. On DeepSeek-R1-Distill-Llama-8B with long reasoning outputs
this serves 1384.6 tokens/s at 8K (batch 26) and 684.8 at 16K (batch 13): 2.15x and 2.10x the peak
of XQA bf16 and 1.05x and 1.06x the peak of XQA FP8. The cache class used for that experiment is
not in this repository yet (see [Known issues](../known_issues.md)).

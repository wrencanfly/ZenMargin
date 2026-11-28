# ZenMargin

**4-bit attention for long-context language models, with no 16-bit backup.** Prefill and decoding
kernels for NVIDIA Blackwell GPUs that compute attention on FP4 tensor cores, keep the key/value
cache in 4-bit records, and match bf16 accuracy on long-context retrieval.

- **Fast.** 947 TFLOPS end to end on the activations of Llama-3.1-8B at 64K tokens on one RTX 5090:
  4.38x PyTorch's FlashAttention-2, 1.63x SageAttention2++, 1.79x ThriftAttention at a 5% budget,
  and 1.13x to 1.41x FlashInfer's NVFP4 prefill kernel at less than half its output error.
- **Faithful.** Matches bf16 on RULER (all 13 tasks, up to 67.6K tokens) and LongBench on four
  models, within paired bootstrap confidence intervals. One-limb 4-bit attention loses 4 to 15
  points on the same hard-retrieval settings.
- **Compact.** 288 bytes per key and head instead of 512 for bf16 (44% less), and no bf16 copy of
  the cache. A decoding step reads about 146 bytes per key.
- **One layout for prefill and decoding.** The decoding kernel reads the records that prefill
  wrote: nothing is re-quantised or re-packed. A 32-layer Llama-3.1-8B on one 32 GB GPU serves
  2.36x (32K) and 2.87x (64K) the peak throughput of FlashInfer's bf16 decode kernel, and 1.15x
  and 1.13x that of its FP8 kernel.
- **No retraining, no calibration.** The default variant (ZenMargin-FWHT) needs the model's
  weights and nothing else.

Uniform 4-bit attention damages long-range retrieval, for two reasons: the quantisation error
concentrates along a few dominant key directions, and retrieval heads decide between keys whose
scores differ by less than the 4-bit noise. Methods that repair this with a selective 16-bit
fallback have to keep a full-precision copy of the cache. ZenMargin stays in 4 bits: every query,
key and value is stored as two NVFP4 limbs (a code, and the code of what the first one left over)
under one shared scale. Attention reads the first limb for 95% to 99% of the blocks, and adds the
second one only where a score comes close to the running maximum of its row.

> Pre-release: interfaces may change before the public release.

## Measured advantages

<img src="assets/overview_results.png" alt="Three panels. (a) End-to-end attention throughput on real activations, RTX 5090: on Qwen2.5-7B at 31K, Nanbeige-3B at 31K and Llama-3.1-8B at 64K, bf16 FlashAttention-2 reaches 211 to 216 TFLOPS, SageAttention2++ about 560 to 580, the 8-bit-key kernel K8V4-wide about 750, ZenMargin 881, 867 and 947. (b) End-to-end speed-up over bf16 on Llama-3.1-8B from 8K to 128K tokens: ZenMargin rises from 3.5x to 4.44x, K8V4-wide stays at 3.5x, SageAttention2++ at 2.5x to 2.74x, ThriftAttention 5% at 2.1x to 2.45x. (c) Share of the bf16 score retained on RULER and LongBench: one-limb FP4 with centring about 72% to 92%, one-limb with the Hadamard transform 88% to 96%, SageAttention2++ and ZenMargin 98% to 100%." width="920">

| Measure | Setting | ZenMargin | Compared with |
|---|---|---|---|
| One layer of prefill attention, end to end | Llama-3.1-8B, 64K, real activations | 37.2 ms (947 TFLOPS) | 162.9 ms bf16 FlashAttention-2 (4.38x); 60.7 ms SageAttention2++ (1.63x); 66.4 ms ThriftAttention 5% (1.79x); 46.6 ms K8V4-wide (1.25x) |
| Same, against FlashInfer 0.7.6 | `nvfp4_attention_sm120`, end to end | 37.2 ms, error 0.063 | 42.1 to 52.3 ms, error 0.140 to 0.185 |
| Time to first token, whole model | 64K prompt | 5.97 s on Llama-3.1-8B | 9.95 s bf16 (1.67x); 1.57x to 1.91x on Qwen2.5-7B, Qwen2.5-3B, Phi-4-mini |
| RULER, 48K, 180 prompts | Llama-3.1-8B | 100.00% | 99.86% bf16; 95.50% one-limb FP4 with the same conditioning |
| RULER, 13 tasks, 32K | Llama-3.1-8B | 86.50% | 86.85% bf16 (difference not significant, p = 0.51) |
| LongBench, 10 tasks, 300 prompts | Llama-3.1-8B | 49.80 | 49.14 bf16; 47.53 one-limb FP4 with centring only |
| Key/value cache | per key and head | 288 B | 512 B bf16; 256 B FP8 |
| Decoding throughput, 32 layers | Llama-3.1-8B, 32K, one 32 GB GPU | 369.5 tokens/s at batch 7 | 156.6 FlashInfer XQA bf16 (peak, batch 3); 321.7 XQA FP8 (peak, batch 7) |
| Unified prefill and decoding | RULER at 67.6K, Llama-3.1-8B | 100.0% in 28.0 GB | bf16 does not fit in 32 GB; one-limb FP4 95.4% |

One RTX 5090 (32 GB, 575 W). Attention timings are end to end: key centring, the Hadamard
transform, quantisation and packing are inside the timed call. Error is the relative L2 distance of
a layer's attention output to exact attention. Tables, settings and caveats:
[Speed](docs/results/speed.md), [Accuracy](docs/results/accuracy.md),
[Serving](docs/results/serving.md).

## How it works

<img src="assets/overview_architecture.png" alt="Overview in four panels. (a) Two-limb NVFP4 records: rec1 holds limb 1 of keys and values (E2M1 codes with one E4M3 scale per 16), rec2 the NVFP4 code of the residual; one scale per head, so products of limbs add in fp32; 144 + 144 bytes per key and head, no bf16 copy. (b) The kernel: every stage runs an FP4 product of limb 1 of Q and K, a margin gate (is the stage maximum within Delta of the running cheap maximum), the online softmax with weights rounded to E2M1, and an FP4 product with limb 1 of V; a flagged stage adds the two limb-2 score terms and the product with both limbs of V. (c) What hurts one-limb scores and what removes it: key offset removed by the prefix mean, error concentrated in 16 of 128 directions removed by the Hadamard transform or by PCA with a top-16 band, sub-logit margins handled by limb 2 within Delta. (d) One thread block per SM with 12 warps and a paired ring of record slots filled by bulk copies; prefill visits the 16 newest stages first and then the history from the first token; decoding reads the same records." width="920">

1. **Two limbs, one scale.** `X1 = NVFP4(X)` and `X2 = NVFP4(X - X1)` with the same scale per
   head, for queries, keys and values. Products of any two limbs are in the same units, so they
   accumulate in the tensor-core accumulator without rescaling. Keys and values of 64 consecutive
   tokens (a *stage*) form two records, `rec1` and `rec2`, of 144 bytes per key each.
2. **A margin gate inside one sweep.** Each tile of 16 query rows scores every stage with the first
   limbs. It keeps a running maximum of these cheap scores per row. When the best cheap score of a
   stage lies within `delta` logits of that maximum for some row, the tile adds the limb-2 score
   terms and the limb-2 values for that stage, in place. Stages far below the maximum cannot carry
   much attention mass, so their 4-bit error does not matter. No key is ever dropped.
3. **Conditioning.** Keys are centred with the mean of the first 2048 keys, and queries and keys go
   through a fixed 128-point randomized Hadamard transform, both inside the packing kernel. Inner
   products are unchanged; the quantisation error stops piling up in a few directions.
4. **The same records for decoding.** The decoding kernel scans `rec1`, fetches `rec2` for the
   0.3% to 2% of stages its gate flags, and returns the log-sum-exp of its scores so that tokens
   generated since can be merged in exactly.

More in [Method](docs/method.md) and [Comparison with related kernels](docs/comparison.md).

## Requirements

- GPU with FP4 tensor-core support (compute capability 12.0: RTX 50 series, RTX PRO Blackwell).
  Developed and measured on an RTX 5090.
- Linux x86-64. The prebuilt binary needs Python 3.10 and the PyTorch and CUDA runtime versions
  listed in `zen_margin/_bin/BUILD_INFO.txt`; for any other version, [build from source](#build-from-source).
- Limits of the kernels: head dimension 128; prompts up to 262,144 tokens; decoding for models
  with 4, 6, 7 or 8 query heads per key/value head. Prefill has no such restriction.

## Quick start

With the PyTorch build of the prebuilt binary there is no build step. From the repository root:

```bash
sha256sum zen_margin/_bin/_zen_margin.cpython-310-x86_64-linux-gnu.so   # compare with BUILD_INFO.txt
python examples/quickstart.py        # install check: kernel vs. PyTorch reference vs. exact attention
python examples/bench.py --decode    # one layer of prefill and one decoding step, 8K to 64K
```

The kernels on their own:

```python
from zen_margin import pack, attend, decode

# q [H, G, T, 128], K, V [H, T, 128]: H key/value heads, G query heads per key/value head, T tokens
mu = K[:, :2048].float().mean(1)                 # key mean of the prefix
ops = pack(q, K, V, mu_k=mu, hadamard=True)      # quantise, centre, transform and pack: once per prompt and layer
out, stats = attend(ops, delta=1.0)              # causal prefill attention, [H, G, T, 128]
out, stats = decode(q_new, ops, delta=1.0)       # one decoding step over the same records, q_new [H, G, 128]
```

In a Hugging Face `transformers` model, with this repository on `PYTHONPATH`:

```python
from integrations.hf import greedy_generate
tokens = greedy_generate(model, input_ids, max_new_tokens=64, eos_token_ids={tokenizer.eos_token_id})
```

```bash
python examples/generate.py --model meta-llama/Llama-3.1-8B-Instruct --tokens 32000
```

Tensors and limits are documented in `zen_margin/kernel.py`, the scope of the integration in
`integrations/hf.py`.

## Build from source

The kernel sources are in [`csrc/`](csrc). `build.sh` compiles them for the Python and PyTorch of
the current environment and writes the module to `zen_margin/_bin/`:

```bash
PYTHON=python CUDA_HOME=/usr/local/cuda bash build.sh   # nvcc with sm_120a (CUDA 13.2 here); a GPU is not needed to build
python examples/quickstart.py
```

The module uses PyTorch's C++ interface, so it has to be built against the PyTorch it will run
with. The prebuilt binary is this source built with CUDA 13.2; the build takes about a minute and
a half.

| File | Content |
|---|---|
| `csrc/attention.cu` | the prefill kernel (margin gate, both limbs, optional top band) and the 8-bit-key baseline kernel |
| `csrc/decode.cu` | the decoding kernel over the same records |
| `csrc/pack.cu` | quantisation and packing: two-limb operands and records, key centring, Hadamard transform, chunk append |
| `csrc/zen_margin.h` | record layouts and kernel arguments |
| `csrc/bindings.cpp` | the functions exposed to Python |

Compile-time switches are listed at the top of `build.sh`.

## Models

Measured in the paper, with the kernels unchanged: Llama-3.1-8B-Instruct,
DeepSeek-R1-Distill-Llama-8B, Qwen2.5-7B-Instruct, Qwen2.5-3B-Instruct, Phi-4-mini-instruct and
Nanbeige4.2-3B. All have head dimension 128. `integrations/hf.py` covers models whose attention
goes through `torch.nn.functional.scaled_dot_product_attention`.

## Results

- [Speed](docs/results/speed.md): attention on real activations, scaling from 4K to 128K, time to first token.
- [Accuracy](docs/results/accuracy.md): RULER and LongBench on four models, and what each part of the method contributes.
- [Serving](docs/results/serving.md): decoding against FlashInfer's bf16, FP8 and NVFP4 kernels, cache memory.
- [Comparison with related kernels](docs/comparison.md).
- [Known issues and scope](docs/known_issues.md).

## What is in this repository

| Path | Content |
|---|---|
| `zen_margin/kernel.py` | Python interface to the CUDA kernels |
| `zen_margin/_bin/` | Prebuilt kernel binary (see *Requirements*) |
| `csrc/`, `build.sh` | Kernel sources (CUDA, inline PTX) and the build script |
| `zen_margin/reference.py` | Readable PyTorch reference of the number format, the packing and the operator (slow; for study and for checking outputs) |
| `integrations/hf.py` | ZenMargin-Cache for Hugging Face `transformers` models |
| `examples/` | Install check, micro-benchmark and a long-context generation example |
| `docs/` | Method, results, comparison and known issues |

Not in this repository yet: the offline calibration of the spectral variant
(ZenMargin-Band; the kernel side is included), the cache variant that flushes generated tokens into
the packed records with calibrated scales (the kernel side, `pack_kv_chunk`, is included), and the
evaluation scripts for RULER and LongBench.

## Citation

If you find this work useful, please cite:

```bibtex
@article{song2026zenmargin,
  title={ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models},
  author={Song, Yingwei and Zhu, Tony and Peng, Kelly and Gao, Yuan and Yang, Huanrui},
  year={2026}
}
```

## License

ZenMargin, kernel sources and prebuilt binary included, is released under the [Apache License 2.0](LICENSE).
Third-party attributions are in [`NOTICE`](NOTICE).

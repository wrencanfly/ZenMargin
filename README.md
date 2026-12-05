# ZenMargin

[![arXiv](https://img.shields.io/badge/arXiv-2611.39144-b31b1b.svg)](https://arxiv.org/abs/2611.39144)
[![Project Page](https://img.shields.io/badge/Project-Page-0064E0.svg)](https://wrencanfly.github.io/ZenMargin/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![GPU](https://img.shields.io/badge/GPU-Blackwell_SM120-76B900.svg)](#requirements)
[![CUDA](https://img.shields.io/badge/CUDA-12.8%2B-76B900.svg)](#build-from-source)

**A fast 4-bit (NVFP4) attention kernel and KV cache for long-context LLMs on NVIDIA Blackwell GPUs.**

Long-context LLM serving faces a hard trade-off on 4-bit tensor cores: uniform 4-bit attention degrades long-range retrieval because quantization error concentrates along dominant key directions and disrupts thin-margin retrieval heads, while selective FP16 fallback forces systems to retain a full-precision KV cache and leaves decoding unaccelerated. **ZenMargin** resolves both directly in 4-bit precision: every key and value is stored as two shared-scale NVFP4 limbs, an online margin gate refines only the critical 1–5% of blocks natively on FP4 tensor cores, and decoding reuses the exact same 4-bit cache that prefill writes with zero repacking.

- **Fast prefill:** **947 TFLOPS** end-to-end on real Llama-3.1-8B 64K activations on an RTX 5090 (**967 TFLOPS** at 128K)—**4.38×** FlashAttention-2, **1.63×** SageAttention2++, **1.79×** ThriftAttention (5%), and **1.13–1.41×** faster than FlashInfer NVFP4 at less than half its output error. Speeds up full-model 64K time-to-first-token by **1.57–1.91×**.
- **BF16 accuracy:** Matches BF16 on **RULER** (all 13 tasks, up to 67.6K tokens; **100.00%** vs. **99.86%** BF16 at 48K on Llama-3.1-8B) and **LongBench** across four LLMs within paired bootstrap confidence intervals. Uniform 1-limb FP4 drops **4–15 points** on the same hard-retrieval settings.
- **44% smaller KV cache:** **288 B per key and head** vs. **512 B** for BF16, with no 16-bit backup copy. A decoding step reads the primary limb plus ~1% of the residual limb (**~146 B/key**).
- **Unified prefill & decoding:** Decoding reads the exact 4-bit records written by prefill with zero repacking. Full 32-layer serving on a single 32 GB RTX 5090 reaches **2.36×** (32K) and **2.87×** (64K) FlashInfer BF16 peak throughput, and **1.13–1.15×** FlashInfer FP8.
- **Zero retraining, zero calibration:** Drop-in prefill, decoding, and Hugging Face generation APIs—the default variant (ZenMargin-FWHT) needs only the model's existing weights.

## Measured performance

<img src="assets/overview_results.png" alt="Three panels. (a) End-to-end attention throughput on real activations, RTX 5090: on Qwen2.5-7B at 31K, Nanbeige-3B at 31K, and Llama-3.1-8B at 64K, BF16 FlashAttention-2 reaches 211–216 TFLOPS, SageAttention2++ ~560–580, K8V4-wide ~750, and ZenMargin 881, 867, and 947. (b) End-to-end speedup over BF16 on Llama-3.1-8B from 8K to 128K tokens: ZenMargin rises from 3.5× to 4.44×, K8V4-wide stays at 3.5×, SageAttention2++ at 2.5–2.74×, ThriftAttention 5% at 2.1–2.45×. (c) Share of BF16 score retained on RULER and LongBench: 1-limb FP4 with centering ~72–92%, 1-limb with Hadamard ~88–96%, SageAttention2++ and ZenMargin 98–100%." width="920">

<img src="assets/overview_serving.png" alt="Three panels. (a) Full-model 64K prefill time-to-first-token speedup over BF16: ZenMargin reaches 1.67× on Llama-3.1-8B, 1.57× on Qwen2.5-7B, 1.82× on Qwen2.5-3B, and 1.91× on Phi-4-mini. (b) 32-layer serving decode throughput vs. batch size on one 32 GB RTX 5090 against FlashInfer XQA: ZenMargin reaches 369.5 tok/s at 32K (1.15× XQA FP8, 2.36× XQA BF16) and 176.9 tok/s at 64K (1.13× XQA FP8, 2.87× XQA BF16). (c) Unified prefill+decode RULER at 67.6K on Llama-3.1-8B: BF16 OOMs on one 32 GB GPU while ZenMargin reaches 100% recall in 28.0 GB." width="920">

| Metric | Setting | ZenMargin | Baselines |
|---|---|---|---|
| Prefill attention (1 layer, E2E) | Llama-3.1-8B, 64K, real activations | **37.2 ms (947 TFLOPS)** | 162.9 ms FlashAttention-2 (4.38×); 60.7 ms SageAttention2++ (1.63×); 66.4 ms ThriftAttention 5% (1.79×); 46.6 ms K8V4-wide (1.25×) |
| Same, vs. FlashInfer 0.7.6 | `nvfp4_attention_sm120`, E2E | **37.2 ms, rel. L2 0.063** | 42.1–52.3 ms, rel. L2 0.140–0.185 |
| Prefill attention (1 layer, E2E) | Llama-3.1-8B, 128K, real activations | **145.5 ms (967 TFLOPS)** | 646.4 ms FlashAttention-2 (4.44×); 235.5 ms SageAttention2++ (1.62×) |
| Full-model time to first token | 64K prompt (4 LLMs) | **5.97 s on Llama-3.1-8B** | 9.95 s BF16 (1.67×); **1.57–1.91×** across Qwen2.5-7B, Qwen2.5-3B, Phi-4-mini |
| RULER 48K (180 prompts) | Llama-3.1-8B | **100.00%** | 99.86% BF16; 95.50% 1-limb FP4 with the same conditioning |
| RULER 13 tasks, 32K | Llama-3.1-8B | **86.50%** | 86.85% BF16 (statistically indistinguishable, *p* = 0.51) |
| LongBench (10 tasks, 300 prompts) | Llama-3.1-8B | **49.80** | 49.14 BF16; 47.53 1-limb FP4 (centered only) |
| KV-cache footprint | Per key and head (`d = 128`) | **288 B** (~146 B read/step) | 512 B BF16 (44% smaller); 256 B FP8 |
| 32-layer serving throughput | Llama-3.1-8B, 32K, 32 GB RTX 5090 | **369.5 tok/s (batch 7)** | 156.6 tok/s FlashInfer XQA BF16 (batch 3, **2.36×**); 321.7 tok/s XQA FP8 (batch 7, **1.15×**) |
| Unified prefill + decoding | RULER 67.6K, Llama-3.1-8B | **100.0% in 28.0 GB** | BF16 OOMs on 32 GB; 1-limb FP4 95.4% |

All measurements run on a single NVIDIA RTX 5090 (32 GB, 575 W). Prefill timings are end-to-end (key centering, Hadamard rotation, quantization, and packing included), and error is the relative L2 distance to exact attention. See [Speed](docs/results/speed.md), [Accuracy](docs/results/accuracy.md), [Serving](docs/results/serving.md), and [Comparison](docs/comparison.md) for full tables and settings.

## How it works

<img src="assets/overview_architecture.png" alt="Overview in four panels. (a) Two-limb NVFP4 records: rec1 holds limb 1 of keys and values (E2M1 codes with one E4M3 scale per 16), rec2 the NVFP4 code of the residual; one scale per head so products of limbs add in FP32; 144 + 144 bytes per key and head, no BF16 copy. (b) The kernel: every 64-token block runs an FP4 product of limb 1 of Q and K, a margin gate (block max within Delta of the running cheap maximum), online softmax with weights rounded to E2M1, and an FP4 product with limb 1 of V; flagged blocks add the two limb-2 score terms and limb-2 V. (c) Key centering removes DC offset, 128-point Hadamard spreads error across all 128 directions, and limb 2 protects sub-logit retrieval margins. (d) One 12-warp thread block per SM with a paired ring of record slots filled by async bulk copies; decoding reads the exact same records." width="920">

1. **Condition the keys:** Keys are centered by subtracting the mean of the first 2,048 keys (leaving softmax invariant), and queries and keys pass through a fixed 128-point randomized Hadamard transform in registers inside the packing kernel. Inner products stay unchanged while 4-bit quantization error stops piling up in the top 16 key directions.
2. **Two 4-bit limbs, one shared scale:** Each query, key, and value tensor is split into `X1 = NVFP4(X)` and `X2 = NVFP4(X - X1)` under one shared per-head scale, so products of any two limbs accumulate directly in FP32 on FP4 tensor cores with no rescaling. Every 64-token KV block forms two records (`rec1` and `rec2`, 144 B/key each) with no BF16 backup.
3. **Single-sweep margin gate:** Each tile of 16 query rows scores every 64-token block using limb 1 while tracking the running row maximum. Whenever a block's best limb-1 score falls within `delta` logits of that maximum, the tile fetches `rec2` asynchronously and adds the limb-2 score and value refinements in place. Blocks far below the peak carry negligible attention mass, and no tokens are ever dropped.
4. **Unified prefill & decoding:** The FlashDecoding kernel scans `rec1` directly from prefill's cache, fetches `rec2` only for the 0.3–2% of blocks flagged by the gate, and returns exact log-sum-exp statistics so newly generated tail tokens merge cleanly.

See [Method](docs/method.md) and [Comparison with related kernels](docs/comparison.md) for details.

## Requirements

- **GPU:** NVIDIA Blackwell with FP4 tensor-core support (compute capability 12.0, e.g., RTX 50 series / RTX PRO Blackwell). Developed and benchmarked on **RTX 5090**.
- **OS & runtime:** Linux x86-64. The prebuilt binary targets Python 3.10 and the exact PyTorch/CUDA runtime listed in [`zen_margin/_bin/BUILD_INFO.txt`](zen_margin/_bin/BUILD_INFO.txt). For any other Python or PyTorch version, [build from source](#build-from-source).
- **Kernel limits:** `head_dim = 128`, prompts up to `262,144` tokens, arbitrary GQA ratios for prefill, and GQA ratios `{4, 6, 7, 8}` for decoding.

## Quick start

```bash
git clone --depth 1 https://github.com/wrencanfly/ZenMargin.git
cd ZenMargin
```

If your environment matches [`BUILD_INFO.txt`](zen_margin/_bin/BUILD_INFO.txt), no CUDA build step is needed:

```bash
sha256sum zen_margin/_bin/_zen_margin.cpython-310-x86_64-linux-gnu.so   # verify against BUILD_INFO.txt
python examples/quickstart.py        # correctness check: CUDA kernel vs. PyTorch reference vs. exact attention
python examples/bench.py --decode    # single-layer prefill and decode benchmark (8K–64K)
```

### Drop-in Hugging Face integration

Run with the repository root on `PYTHONPATH`:

```python
from integrations.hf import greedy_generate

tokens = greedy_generate(
    model, input_ids, max_new_tokens=64, eos_token_ids={tokenizer.eos_token_id}
)
```

Or try the end-to-end long-context generation example:

```bash
python examples/generate.py --model meta-llama/Llama-3.1-8B-Instruct --tokens 32000
```

See [`integrations/hf.py`](integrations/hf.py) for integration details and supported models.

### Standalone kernel API

```python
from zen_margin import pack, attend, decode

# q [H, G, T, 128], K, V [H, T, 128]: H KV heads, G query heads per KV head, T tokens
mu = K[:, :2048].float().mean(1)                 # prefix key mean
ops = pack(q, K, V, mu_k=mu, hadamard=True)      # center, rotate, quantize, pack once per layer
out, stats = attend(ops, delta=1.0)              # causal prefill attention, [H, G, T, 128]
out, stats = decode(q_new, ops, delta=1.0)       # single decode step on the same records, q_new [H, G, 128]
```

Tensor layouts, arguments, and kernel constraints are documented in [`zen_margin/kernel.py`](zen_margin/kernel.py).

## Build from source

Kernel sources live in [`csrc/`](csrc). `build.sh` compiles the extension for the active Python/PyTorch environment and writes it into `zen_margin/_bin/` (no GPU is required at build time; takes ~90 s):

```bash
PYTHON=python CUDA_HOME=/usr/local/cuda bash build.sh   # requires CUDA 12.8+ (sm_120a)
python examples/quickstart.py
```

The prebuilt binary was compiled from this source using CUDA 13.2 `nvcc` against the PyTorch build listed in [`BUILD_INFO.txt`](zen_margin/_bin/BUILD_INFO.txt). Compile-time switches (`ZM_DEFS`) are documented at the top of [`build.sh`](build.sh).

To install ZenMargin as a package into an existing environment (for example the one SGLang runs in), build it against that environment's PyTorch:

```bash
pip install --no-build-isolation git+https://github.com/wrencanfly/ZenMargin   # or: pip install --no-build-isolation .
```

`CUDA_HOME` selects the toolkit; otherwise `/usr/local/cuda` or the pip-installed `nvcc` that PyTorch finds is used. The wheel carries the module built for its Python and a `BUILD_INFO.txt` naming the PyTorch build it links against.

| File | Description |
|---|---|
| `csrc/attention.cu` | Single-sweep prefill kernel (margin gate, two-limb NVFP4, optional top band) and 8-bit-key baseline (`K8V4-wide`) |
| `csrc/decode.cu` | Split-KV FlashDecoding kernel operating directly on prefill's `(rec1, rec2)` records |
| `csrc/pack.cu` | Fused key centering, 128-point Hadamard rotation, two-limb NVFP4 packing, 64-token chunk append, and in-place paged writes (`append_kv`) |
| `csrc/zen_margin.h` | Record layouts and kernel launch parameters |
| `csrc/bindings.cpp` | PyBind11 extension bindings for Python |

## Supported models

Evaluated in the paper with the exact same kernels unchanged (all `head_dim = 128`):

- **Llama-3.1-8B-Instruct** (`G = 4`)
- **DeepSeek-R1-Distill-Llama-8B** (`G = 4`)
- **Qwen2.5-7B-Instruct** (`G = 7`) and **Qwen2.5-3B-Instruct** (`G = 8`)
- **Phi-4-mini-instruct** (`G = 3`, prefill)
- **Nanbeige4.2-3B** (`G = 6`)

[`integrations/hf.py`](integrations/hf.py) supports Hugging Face `transformers` models routing attention through `torch.nn.functional.scaled_dot_product_attention`.

## Results & documentation

- [Comparison with related kernels](docs/comparison.md) — head-to-head comparison against FlashAttention-2, SageAttention2++, FlashInfer NVFP4, ThriftAttention, and K8V4-wide.
- [Speed](docs/results/speed.md) · [Accuracy](docs/results/accuracy.md) · [Serving](docs/results/serving.md) — real-activation latency, 4K–128K scaling, full RULER/LongBench tables, and 32-layer decoding throughput.
- [Method](docs/method.md) — mathematical derivation of key conditioning, shared-scale two-limb NVFP4, and online margin gating.
- [Known issues and scope](docs/known_issues.md) — constraints, caveats, and scope boundaries.

## Repository layout

| Path | Description |
|---|---|
| `zen_margin/kernel.py` | Python wrapper for the CUDA kernels (`pack`, `attend`, `decode`) |
| `zen_margin/_bin/` | Prebuilt SM120 extension binary and `BUILD_INFO.txt` |
| `zen_margin/reference.py` | Pure-PyTorch reference implementation of the format, packing, and operator (for study and verification) |
| `csrc/`, `build.sh` | CUDA/PTX kernel sources and build script |
| `integrations/hf.py` | Drop-in `ZenMargin-Cache` and generation wrapper for Hugging Face `transformers` |
| `examples/` | Correctness check (`quickstart.py`), micro-benchmark (`bench.py`), and long-context generation (`generate.py`) |
| `docs/` | Method overview, benchmark reports, related-kernel comparison, and known issues |
| `assets/` | Overview figures used in this README |

Not yet included in this release: offline calibration scripts for the spectral variant (`ZenMargin-Band`, kernel support included), calibrated static-scale incremental flushing wrapper (`pack_kv_chunk` kernel included), and the RULER/LongBench evaluation harness.

## Citation

If you find ZenMargin useful in your research, please cite:

```bibtex
@article{song2026zenmargin,
  title={ZenMargin: Margin-Refined Two-Limb FP4 Attention for Long-Context Language Models},
  author={Song, Yingwei and Zhu, Tony and Peng, Kelly and Gao, Yuan and Yang, Huanrui},
  journal={arXiv preprint arXiv:2611.39144},
  year={2026}
}
```

## License

ZenMargin (including kernel sources and prebuilt binary) is released under the [Apache License 2.0](LICENSE). Third-party attributions are listed in [`NOTICE`](NOTICE).

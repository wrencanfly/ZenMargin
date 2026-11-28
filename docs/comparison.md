# Comparison with related kernels

What each kernel computes, what it stores, and how it was run for the numbers in
[Speed](results/speed.md) and [Accuracy](results/accuracy.md). All on the same RTX 5090.

| Kernel | Scores | Cache it needs | Prefill | Decoding | Note |
|---|---|---|---|---|---|
| FlashAttention-2 / cuDNN (PyTorch SDPA) | bf16 | bf16, 512 B per key | yes | yes | the exact baseline |
| SageAttention2++ | INT8 | bf16 (quantised per call) | yes | no | near-lossless, about 2.7x FlashAttention-2 |
| SageAttention3 | NVFP4, one limb | bf16 (quantised per call) | yes | no | see below |
| FlashInfer 0.7.6 `nvfp4_attention_sm120` | NVFP4, one limb | bf16 (quantised per call) | yes | | error 0.14 to 0.19 at 64K |
| FlashInfer 0.7.6 XQA (bf16 / FP8 / NVFP4) | as stored | 512 / 256 / 144 B per key | | yes | NVFP4 cache is re-packed after prefill |
| ThriftAttention | NVFP4, plus FP16 for a budget of blocks chosen by a block-mean proxy | NVFP4 and an FP16 copy | yes | yes | no key conditioning |
| K8V4-wide (this repository) | INT8 scores, NVFP4 values | 204 B per key | yes | no | the 8-bit yardstick in our kernel design |
| **ZenMargin** | NVFP4, second NVFP4 limb where the margin is small | two NVFP4 limbs, 288 B per key | yes | yes, same records | |

## Selective refinement: ThriftAttention

ThriftAttention is the closest method: 4-bit attention with a higher-precision path for a small
share of blocks, and no block dropped. The differences:

- **What selects.** ThriftAttention picks a fixed budget of blocks from a product of block means,
  before scoring. ZenMargin scores every key with the first limb and refines where that score is
  within a window of the row's running maximum, so the share adapts to the data.
- **What refines.** ThriftAttention recomputes the selected blocks from a stored FP16 copy.
  ZenMargin adds a second 4-bit limb, on the same tensor cores, and stores no 16-bit copy.
- **Conditioning.** Without key centring ThriftAttention collapses on models with a large key
  offset (Qwen2.5). With our centring and transform in front of its kernels it recovers most of
  the way.

At a 5% budget its released kernels take 66.4 ms per layer on Llama-3.1-8B at 64K, against 37.2 ms
for ZenMargin and 60.7 ms for 8-bit SageAttention2++.

## Dense 8-bit attention

An 8-bit kernel is the bar a selective 4-bit method has to clear on speed and accuracy together.
K8V4-wide is our own 8-bit-key kernel in the same 12-warp design as the ZenMargin kernel (INT8
`Q.K`, NVFP4 `P.V`); on Llama-3.1-8B at 64K it is 1.3x faster than SageAttention2++, and ZenMargin
is 1.25x faster again with lower output error (0.063 against 0.093). The source of the baseline is
in `csrc/attention.cu`.

## SageAttention3 in causal mode

In our runs the official `sageattn3_blackwell` v1.0.0 behaves as expected without a causal mask
(relative error 0.145 on unit Gaussian inputs at 8192 tokens) and gives 0.61 to 0.63 with
`is_causal=True` on the same inputs, with and without `per_block_mean`, key centring or the
Hadamard transform. On Llama-3.1-8B this leaves 0% to 3.7% on RULER. We therefore do not use it as
the uniform-4-bit accuracy baseline; that role is taken by our one-limb kernel, whose causal
output is checked against a reference (`examples/quickstart.py`).

## Other 4-bit attention work

Kernels that we could not run on an RTX 5090, or that address another setting, are discussed in
the paper: MpFA, BitDecoding and BitDecoding-FP4, DeCo-Attention (video diffusion), ResQ,
Attn-QAT (needs quantisation-aware training), TriAttention.

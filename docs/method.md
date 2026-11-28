# Method

ZenMargin is causal softmax attention in which every tensor-core product runs on 4-bit operands
(NVFP4), and in which the key/value cache is stored in 4 bits only. This page describes the
operator; the paper has the analysis behind it.

## Why uniform 4-bit attention fails at long context

Two effects, both measurable on real models:

1. **Correlated score error.** The NVFP4 rounding error of keys is not spread evenly: a few
   dominant directions of the key distribution (and the common offset of all keys) carry most of
   it. Scores of different keys then err together, and the error does not average out over a row.
2. **Narrow margins.** Heads that retrieve a specific token decide between keys whose scores
   differ by a fraction of a logit. Score noise of 0.6 to 0.85 logits, which is what one NVFP4 limb
   gives, flips the winner.

The first is removed by conditioning, the second by refining only the scores that can matter.

## Two limbs under one scale

For X in {Q, K, V}, with one scale `g` per head:

    X1 = NVFP4(X; g)          X2 = NVFP4(X - X1; g)

NVFP4 is an E2M1 code per element with one E4M3 scale per block of 16. Because both limbs use the
same `g`, every product of two limbs has the same output scale, and the four products of a refined
score accumulate in the tensor-core accumulator without rescaling. Two limbs cut the score noise
by more than 12x (to 0.05 to 0.07 logits).

Keys and values of a *stage* (64 consecutive tokens) are stored as two records, `rec1` and `rec2`,
of 9216 bytes each: 144 bytes per key and head per limb, 288 in total, against 512 for bf16.
There is no bf16 copy.

Refined scores use three terms,

    S = Q1.K1 + Q2.K1 + Q1.K2

The fourth, Q2.K2, is second order: leaving it out changes the output by 0.0004 to 0.0006
(relative) and saves a quarter of the refinement work. `-DZM_Q2K2=1` builds the kernel with it.

## The margin gate

Each warp holds a tile of 16 query rows and sweeps the visible stages once:

- score the stage with the first limbs (`Q1.K1`);
- per row, compare the best of these cheap scores in the stage with `m_ref`, the running maximum
  of cheap scores of that row;
- if for some row the stage is within `delta` logits of `m_ref`, the stage is *flagged* for the
  tile: the limb-2 score terms are added in place and the stage contributes `P.(V1 + V2)`;
  otherwise it contributes `P.V1`.

A stage whose best score is more than `delta` below the maximum holds keys with attention weight
below `exp(-delta)` of the largest one, so its score error moves little mass. `m_ref` is tracked on
cheap scores only: comparing cheap stage maxima against a maximum that already contains refined
scores biases the gate.

The stages are visited newest first for the 16 newest (1024 keys), then from the first token
forward. The first token and the recent context usually hold the largest scores, so the running
maximum is tight before the long tail is scanned and few stages are flagged by accident. On real
activations 1% to 5% of tile-stages are flagged at 32K to 64K, fewer at longer context.

## Conditioning

Both steps happen inside the packing kernel and change no inner product:

- **Centring.** The mean of the first min(T, 2048) keys of a head is subtracted from every key.
  Each query's scores shift by a constant, which softmax ignores.
- **Hadamard transform (ZenMargin-FWHT, the default).** Queries and centred keys are multiplied by
  a fixed orthogonal 128-point randomized Walsh-Hadamard matrix. No calibration.
- **Spectral band (ZenMargin-Band).** Alternatively, a per-head rotation calibrated offline puts
  the 16 leading principal directions into the last block of 16 channels, and the cheap pass adds
  the limb-2 products of that block when a stage is within `band_delta` of the maximum. It is
  slightly more accurate per layer and slower, and a rotation calibrated at one context length
  transfers poorly beyond it; the transform variant is the recommended one.

Removing the centring breaks models with a large key offset (Qwen2.5-7B loses 8 nats of answer
log-probability); the transform cuts the remaining loss by 2.6x to 5x.

## What is quantised with which statistics

The scales `g` and the key mean are computed from the prompt, so quantisation parameters of a
token depend on other tokens of the same prompt (the attention mask itself is exactly causal). In
prefill-then-decode serving the whole prompt is known when it is packed. For settings that need
token-by-token invariance, such as appending to a cache, fixed per-head scales and means can be
used instead (`pack_kv_chunk`); calibrated on four prompts with a 2x headroom, they clipped no block
scale on held-out prompts and one value block in 32 million on long generated outputs.

## Kernels

- **Prefill** (`csrc/attention.cu`): one thread block per SM, 12 warps of 16 query rows. Records
  arrive by asynchronous bulk copies into a ring of slots; each slot has room for `rec1` and
  `rec2`. The first warp that flags a stage starts the copy of its `rec2`, and flagged warps
  compute `Q2.K1` on the resident `rec1` while it arrives. The loop has no thread-block barrier and
  no register spill at 168 registers per thread.
- **Decoding** (`csrc/decode.cu`): 4 warps per thread block, each scanning stages independently;
  the running maximum is anchored on the first and the newest stage; `rec2` is read for flagged
  stages only. Returns the log-sum-exp of the scores for an exact merge with tokens held elsewhere.
- **Packing** (`csrc/pack.cu`): centring, transform, two-limb quantisation and the swizzled record
  layout in one pass over the bf16 tensors.
- **8-bit-key baseline** (`K8V4-wide`, in `csrc/attention.cu`): INT8 `Q.K`, NVFP4 `P.V`, in the
  same 12-warp design, so that 4-bit and 8-bit scores are compared like for like.

`zen_margin/reference.py` implements the number format and the packing in PyTorch.

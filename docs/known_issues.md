# Known issues and scope

## Scope of the kernels

- **Head dimension 128 only.**
- **Decoding: 4, 6, 7 or 8 query heads per key/value head.** The decoding kernel is instantiated
  for these group sizes. `zen_margin.decode` raises an error for any other. Do not call the binary
  module directly with another group size: it would run the 4-head instantiation on your tensors.
  Prefill has no such restriction.
- **One GPU generation.** Compute capability 12.0 (`sm_120a`), measured on an RTX 5090 only.
- **Prompt-level statistics.** Scales and the key mean come from the whole prompt (see
  [Method](method.md)). The attention mask is exactly causal, but the 4-bit code of a token
  depends on the other tokens of the prompt, so a prefix packed alone is not bit-identical to the
  same prefix packed inside a longer prompt. Use fixed scales (`pack_kv_chunk`) where that matters.

## Scope of the `transformers` integration

- The prompt must be prefilled in one forward pass; chunked prefill and multi-turn reuse of a
  cache raise an error.
- Batches must be unpadded sequences of equal length.
- Generated tokens stay in a bf16 tail that grows by one token per step. The variant of the cache
  that packs them into the records 64 at a time with calibrated scales, used for the long-output
  results, is not in this repository yet.
- Greedy decoding through `integrations.hf.greedy_generate` is the tested path (`transformers`
  5.20.2).
- Decoding one sequence through `transformers` is bounded by framework overhead, not by attention:
  on Qwen2.5-3B with a 30K-token prompt we measure 19 tokens/s with ZenMargin-Cache against 22
  with the bf16 cache (the merge with the bf16 tail is PyTorch code), while the first token
  arrives in 1.09 s instead of 1.88 s and the cache takes 0.58 GiB instead of 1.02 GiB. The decoding throughput in [Serving](results/serving.md) is
  measured with batches, in a loop without that overhead.

## Accuracy on synthetic inputs

- The kernels round the attention weights of a stage to NVFP4 before the product with the values.
  On real activations this sets an error floor of about 0.045 with every stage refined. On inputs
  with flat attention over uncorrelated values (for example independent Gaussian Q, K and V) the
  rounding does not average out and the output differs from exact attention by about 0.08
  (relative L2), with any number of limbs. Check kernels on inputs with some structure
  (`examples/quickstart.py`).

## Timing

- The 4-bit kernels reach the 575 W power limit of an RTX 5090 under sustained load and the clock
  drops; short runs are faster than sustained ones. See [Speed](results/speed.md).
- Speed-ups depend on context length: at 4K, 18% of the tile-stages are refined and packing is 17%
  of the time; the kernel is built for 16K and beyond.

## Not included yet

- The offline calibration of ZenMargin-Band (per-head rotation and scales). The kernels accept
  rotated operands (`pack(..., band=True)`, `attend(..., band_delta=...)`).
- The evaluation scripts (RULER, LongBench, serving loops) and the scripts that run the baselines.

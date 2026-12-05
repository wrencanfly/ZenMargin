/*
 * Copyright (c) 2026 by ZenMargin team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// ZenMargin: shared declarations (record layouts, kernel arguments, launch entry points).
//
// Margin-refined two-limb NVFP4 attention for LLM prefill and decoding (NVIDIA Blackwell, sm_120a).
//
// One prefill launch = causal attention of the query rows of one block of tokens over every stored key.
// Everything is NVFP4 (E2M1 codes, one E4M3 scale per block of 16), each tensor as TWO limbs (code of x, code of
// the residual) that share one tensor scale, so the products of any pair of limbs accumulate in the same units
// inside the tensor-core accumulator.  The operands are written by the packing kernels of pack.cu; a readable
// PyTorch version of the same packing is in zen_margin/reference.py.
//
//   q1, q2   [H][lq_pad][64]   query codes (row = query head g * period + token t; 128 nibbles, natural order)
//   q1s, q2s [H][lq_pad][8]    their block scales
//   rec1     [H][nst][9216]    stage record of limb 1: K tile 4096 | V tile 4096 | K scales 512 | V scales 512
//   rec2     [H][nst][9216]    the same for limb 2 (read only for refined stages)
//   ss       [H]               score scale: sm * log2(e) * gq * gk   (scores in log2 units)
//   U        [H]               output scale: gv
// A stage = 64 consecutive keys.  Row r of a head is token (r % period) of the block and sees the keys with
// index <= base + r % period (base, period multiples of 64).
//
// Single sweep: every visible stage is scored with limb 1 of Q and K (2 mma per 16x8 tile).  Per 16-row tile
// (a warp) and stage: if the best cheap score of any row is within `delta` of that row's running maximum of cheap
// scores, the stage is FLAGGED for the tile.  A flagged tile adds the limb-2 score terms in place (q2.k1 + q1.k2;
// also q2.k2 when built with -DZM_Q2K2=1) and accumulates P . (V1 + V2); every other tile accumulates
// P (NVFP4) . V limb 1.  rec2 of a stage is fetched only when some tile of the thread block flags the stage.
// Visiting order: the `recent` newest stages first (newest first), then the others oldest first.
#pragma once
#include <cstdint>

#include <cuda_runtime.h>

namespace zm {

constexpr int kRec = 9216;         // limb record: K tile 4096 | V tile 4096 | K scales 512 | V scales 512
constexpr int kRecBand = 10496;    // limb-1 record with the top band of limb 2: ... | kx 1024 | kxs4 256 (packed uint32 sb)
constexpr int kMaxStages = 4096;   // flag bitmap size (262144 keys)

struct AttnArgs {
  const uint8_t *q1, *q1s, *q2, *q2s;
  const uint8_t *rec1, *rec2;
  // top band (band kernels): the cheap sweep adds, for the last 16 channels (block 7), the three products that
  // involve limb 2 (q2.k1 + q1.k2 + q2.k2) with ONE more mma per tile:
  //   A = [ 0 | q2 b7 | q1 b7 | q2 b7 ]  (qx [H][lq_pad][32], scales qxs [H][lq_pad][4])
  //   B = [ k1 b6 | k1 b7 | k2 b7 | k2 b7 ]  (first unit = unit 3 of the K tile; second = kx [64 rows][16] of the record,
  //                                         scales kxs [64 rows][2])
  const uint8_t *qx, *qxs;
  uint32_t rec1_stride;   // kRec or kRecBand
  const float *ss, *U;
  void* out;              // [H][lq_pad][128]
  float* lse;             // optional [H][lq_pad]: log2-sum-exp of the scores (log2 units, sm_scale included)
  const int* page_table;  // optional [nst] page ids: rec1/rec2 are then pools [num_pages][heads][record]
  uint32_t* stats;        // [4]: tile-stages visited, tile-stages flagged, CTA-stages with a limb-2 fetch,
                          //      tile-stages that received the top band
  uint32_t heads, lq_pad, nst, period, base, tlen, recent;
  float delta_log2;       // margin window in log2 units; < 0: nothing flagged
  float band_log2;        // band kernels: the top band is added only within this window of the running maximum
};

uint32_t rows_per_cta();
uint32_t cta_warps();
constexpr int kRecK8 = 13056;   // 8-bit-key baseline record: K8 tile 8192 | V tile 4096 | V scales 512 | key scales 256
void launch_k8(const AttnArgs& a, bool out_bf16, cudaStream_t stream);
void launch_attn(const AttnArgs& a, bool refine, bool band, bool out_bf16, cudaStream_t stream);

struct PackArgs {
  const void *q, *K, *V;
  const float *mu_k;        // optional [H, 128] key mean to subtract on load (nullptr = no centering)
  uint8_t *q1, *q1s, *q2, *q2s, *rec1, *rec2, *qx, *qxs;
  float *gq, *gk, *gv, *ss;
  int heads, groups, tlen, tp;
  float sm_scale;
  uint64_t had_lo, had_hi;  // 128 sign bits for fused randomized FWHT (when hadamard=true)
};

struct PackK8Args {
  const void *q, *K, *V;
  const float *mu_k;        // optional [H, 128]
  int8_t *q8;
  float *q8s, *U;
  uint8_t *rec8;
  int heads, groups, tlen, tp;
  float sm_scale;
};

struct PackKVChunkArgs {
  const void *K, *V;          // [H, T_chunk, 128] bf16 or float32
  const float *mu_k;          // optional [H, 128] float32 (nullptr = no centering)
  const float *gk, *gv;       // static per-head scales [H] float32
  uint8_t *rec1, *rec2;       // preallocated [H, nst_cap, kRec]
  int heads, tlen, nst_cap, stage_off;
  uint64_t had_lo, had_hi;
};

void launch_pack(const PackArgs& a, bool band, bool hadamard, bool is_bf16, cudaStream_t stream);
void launch_pack_kv_chunk(const PackKVChunkArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream);

struct AppendKVArgs {
  const void *K, *V;          // [N, H, 128] new tokens, bf16 or float32
  const int* jobs;            // [num_jobs, 6]: page, grp, gpos, P, end, in0 (see pack.cu)
  const float *mu_k, *gk, *gv;  // fixed per-head key mean [H, 128] (or nullptr) and scales [H]
  uint8_t *rec1, *rec2;       // pools [num_pages, H, kRec]
  int heads, num_jobs;
  uint64_t had_lo, had_hi;
};
void launch_append_kv(const AppendKVArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream);
void launch_pack_k8(const PackK8Args& a, bool is_bf16, cudaStream_t stream);
// queries only, against fixed key scales: reads a.q, a.gk (final per-head key scales), writes a.q1..a.q2s, a.gq, a.ss
void launch_pack_q(const PackArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream);

struct DecodeArgs {
  const void *q;              // [H, G, 128] bf16 or float32
  const uint8_t *rec1, *rec2; // [H, nst_stride, rec1_stride], [H, nst_stride, kRec]
  const float *gk, *gv;       // [H]
  const int *t_start;         // optional [H] first valid key index (left-pad support; nullptr = 0)
  // paged mode (page_table != nullptr): q [batch, H, G, 128], rec1/rec2 pools [num_pages, H, rec stride],
  // page_table [batch, max_pages] page ids, kv_lens [batch] keys per request; out [batch, H, G, 128]
  const int *page_table, *kv_lens;
  int batch, max_pages;
  int use_tc;                 // paged mode: tensor-core kernel (1) or the per-lane fp16 kernel (0)
  float *part_o, *part_m, *part_l;
  void *out;                  // [H, G, 128]
  float *lse;                 // optional [H, G] log2-sum-exp for exact prefix+tail merge
  uint32_t *stats;            // [2]: stages_visited, stages_refined
  int heads, groups, t_kv, nst, nst_stride, rec1_stride, num_splits, recent;
  float sm_scale, delta_log2;
  uint64_t had_lo, had_hi;
};

void launch_decode(const DecodeArgs& a, bool refine, bool hadamard, bool q_bf16, bool out_bf16, cudaStream_t stream);

}  // namespace zm

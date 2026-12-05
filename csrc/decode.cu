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

// ZenMargin, decoding kernel (NVIDIA Blackwell, sm_120a): warp-per-stage two-limb NVFP4 FlashDecoding.
//
// Directly reuses prefill's packed (rec1, rec2, gk, U) KV-cache buffers:
//   - Templated on G (4, 6, 7, 8) + streaming V-accumulation (zero vv[32] reg bloat) -> low regs, high SM occupancy.
//   - Zero __syncthreads() in the KV scan loop (4 independent warps per CTA).
//   - CTA-shared L2 anchor seeding (stage 0 + stage nst-1 computed once per CTA, broadcast via SMEM).
//   - 128-bit uint4 loads for K and V, single E2M1->half2 decode reused across all G heads via __hfma2.
//   - Reads ONLY rec1 (144 B/tok = 3.56x less HBM than BF16, 1.78x less than FP8) for ~95-99% of stages;
//     fetches rec2 ONLY when any GQA head's cheap stage-max is within `delta` of m_ref.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

#include "zen_margin.h"

namespace zm {
namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr int kWarpsPerCta = 4;

__device__ __forceinline__ float dec_e4m3_d(uint8_t b) {
  uint32_t in = static_cast<uint32_t>(b);
  uint32_t h2 = 0;
  asm volatile(
      "{ .reg .b16 tmp;\n"
      "  mov.b32 {tmp, _}, %1;\n"
      "  cvt.rn.f16x2.e4m3x2 %0, tmp; }\n"
      : "=r"(h2)
      : "r"(in));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  return __half2float(__low2half(hh));
}

__device__ __forceinline__ __half2 dec_e2m1x2_h2(uint8_t byte) {
  uint32_t in = static_cast<uint32_t>(byte);
  uint32_t h2 = 0;
  asm volatile(
      "{ .reg .b8 b0;\n"
      "  mov.b32 {b0, _, _, _}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2)
      : "r"(in));
  return *reinterpret_cast<__half2*>(&h2);
}

__device__ __forceinline__ int natn64_d(int r) {
  int l = r & 31;
  return (r & ~31) + ((l >> 3) << 1) + (((l & 7) >> 1) << 3) + (l & 1);
}

__device__ __forceinline__ void fwht128_smem(float* s, int tid, uint64_t had_lo, uint64_t had_hi) {
  constexpr float kInvSqrt128 = 0.08838834764831844f;
  bool neg = (tid < 64) ? ((had_lo >> tid) & 1ull) : ((had_hi >> (tid - 64)) & 1ull);
  s[tid] *= (neg ? -kInvSqrt128 : kInvSqrt128);
  __syncthreads();
#pragma unroll
  for (int stride = 1; stride < 128; stride <<= 1) {
    int partner = tid ^ stride;
    float a = s[tid];
    float b = s[partner];
    float val = ((tid & stride) == 0) ? (a + b) : (b - a);
    __syncthreads();
    s[tid] = val;
    __syncthreads();
  }
}

template <int kG>
__device__ __forceinline__ void score_key_g(
    const uint8_t* __restrict__ rec, int r, float score_scale,
    const __half2 (&q_h2)[kG][64], float (&out_s)[kG]) {
  const uint64_t ks64 = *reinterpret_cast<const uint64_t*>(rec + 8192 + r * 8);
  const uint8_t* ks = reinterpret_cast<const uint8_t*>(&ks64);

#pragma unroll
  for (int bp = 0; bp < 4; ++bp) {
    const int k_off = ((r * 4 + bp) ^ (r & 7)) * 16;
    uint4 u = *reinterpret_cast<const uint4*>(rec + k_off);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&u);
    float s0 = dec_e4m3_d(ks[2 * bp]) * score_scale;
    float s1 = dec_e4m3_d(ks[2 * bp + 1]) * score_scale;
    __half2 k0[8], k1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      k0[i] = dec_e2m1x2_h2(bytes[i]);
      k1[i] = dec_e2m1x2_h2(bytes[8 + i]);
    }
    const int qb0 = (2 * bp) * 8;
    const int qb1 = qb0 + 8;
#pragma unroll
    for (int g = 0; g < kG; ++g) {
      __half2 a0 = __float2half2_rn(0.0f);
      __half2 a1 = __float2half2_rn(0.0f);
      const __half2* qp0 = q_h2[g] + qb0;
      const __half2* qp1 = q_h2[g] + qb1;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        a0 = __hfma2(k0[i], qp0[i], a0);
        a1 = __hfma2(k1[i], qp1[i], a1);
      }
      float d0 = __half2float(__low2half(a0)) + __half2float(__high2half(a0));
      float d1 = __half2float(__low2half(a1)) + __half2float(__high2half(a1));
      out_s[g] = fmaf(d0, s0, fmaf(d1, s1, out_s[g]));
    }
  }
}

// Streaming V accumulation for 1 limb of 1 channel (4 groups of 16 keys = 32 half2).
// Uses only 8 half2 temp regs instead of 32.
template <int kG>
__device__ __forceinline__ void accum_v_limb_ch(
    const uint8_t* __restrict__ rec, int v_off_lo, int v_off_hi, int vs_off_base, float v_scale,
    const __half2 (*pw)[32], float (&o_acc_ch)[kG]) {
  uint4 v_lo = *reinterpret_cast<const uint4*>(rec + v_off_lo);
  uint4 v_hi = *reinterpret_cast<const uint4*>(rec + v_off_hi);
  uint32_t vs4 = *reinterpret_cast<const uint32_t*>(rec + vs_off_base);
  const uint8_t* vsb = reinterpret_cast<const uint8_t*>(&vs4);
  const uint8_t* ptrs[4] = {
      reinterpret_cast<const uint8_t*>(&v_lo),
      reinterpret_cast<const uint8_t*>(&v_lo) + 8,
      reinterpret_cast<const uint8_t*>(&v_hi),
      reinterpret_cast<const uint8_t*>(&v_hi) + 8,
  };
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    float sc = dec_e4m3_d(vsb[grp]) * v_scale;
    if (sc == 0.0f) continue;
    __half2 vv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) vv[i] = dec_e2m1x2_h2(ptrs[grp][i]);
    const int pbase = grp * 8;
#pragma unroll
    for (int g = 0; g < kG; ++g) {
      __half2 a = __float2half2_rn(0.0f);
      const __half2* pp = pw[g] + pbase;
#pragma unroll
      for (int i = 0; i < 8; ++i) a = __hfma2(pp[i], vv[i], a);
      o_acc_ch[g] = fmaf(__half2float(__low2half(a)) + __half2float(__high2half(a)), sc, o_acc_ch[g]);
    }
  }
}

__device__ __forceinline__ float warp_max64(float a, float b) {
  float mx = fmaxf(a, b);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  return mx;
}

__device__ __forceinline__ float warp_sum64(float a, float b) {
  float sm = a + b;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, off);
  return sm;
}

template <typename T, int kG, bool kRefine, bool kHad>
__global__ void __launch_bounds__(128, 4) zm_decode_warp_kernel(
    const T* __restrict__ Q,
    const uint8_t* __restrict__ rec1,
    const uint8_t* __restrict__ rec2,
    const float* __restrict__ gk_arr,
    const float* __restrict__ gv_arr,
    const int* __restrict__ t_start_arr,
    const int* __restrict__ page_table,
    const int* __restrict__ kv_lens,
    int max_pages,
    float* __restrict__ part_o,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    uint32_t* __restrict__ stats,
    int H, int T_kv_arg, int nst_arg, int nst_stride, int rec1_stride, int num_splits,
    int recent, float sm_scale, float delta_log2, uint64_t had_lo, uint64_t had_hi) {
  __shared__ float q_f32_tmp[128];
  __shared__ __half2 q_h2[kG][64];
  __shared__ __half2 p_h2[kWarpsPerCta][kG][32];
  __shared__ float m_anc_smem[kG];

  // blockIdx.y = request * H + head; without a page table there is one request with contiguous records [H, nst_stride]
  const int bh = blockIdx.y;
  const int h = bh % H;
  const int b = bh / H;
  const int T_kv = (kv_lens != nullptr) ? kv_lens[b] : T_kv_arg;
  const int nst = (kv_lens != nullptr) ? ((T_kv + 63) >> 6) : nst_arg;
  const int* const pt = (page_table != nullptr) ? page_table + static_cast<int64_t>(b) * max_pages : nullptr;
  const auto rec_row = [&](int st) -> int64_t {
    return pt != nullptr ? static_cast<int64_t>(pt[st]) * H + h : static_cast<int64_t>(h) * nst_stride + st;
  };
  const int tid = threadIdx.x;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int sp = blockIdx.x * kWarpsPerCta + wid;
  const int t_lo = (t_start_arr != nullptr) ? t_start_arr[h] : 0;
  const int st_first = min(nst - 1, t_lo >> 6);

  // Cooperatively load & transform Q[h, 0..kG-1, 0..127] ONCE per CTA
#pragma unroll
  for (int g = 0; g < kG; ++g) {
    const int64_t idx = (static_cast<int64_t>(bh) * kG + g) * 128 + tid;
    float val;
    if constexpr (sizeof(T) == 2) val = __bfloat162float(Q[idx]);
    else val = Q[idx];
    q_f32_tmp[tid] = val;
    __syncthreads();
    if constexpr (kHad) fwht128_smem(q_f32_tmp, tid, had_lo, had_hi);
    if (tid < 64) {
      q_h2[g][tid] = __floats2half2_rn(q_f32_tmp[2 * tid], q_f32_tmp[2 * tid + 1]);
    }
    __syncthreads();
  }

  const float score_scale = sm_scale * kLog2E * gk_arr[h];
  const float v_scale = gv_arr[h];
  const int r0 = lane;
  const int r1 = lane + 32;
  const int n0 = natn64_d(r0);
  const int n1 = natn64_d(r1);

  // Anchor m_ref ONCE per CTA using warp 0 (first valid BOS stage) and warp 1 (stage nst-1) in parallel.
  if constexpr (kRefine) {
    if (tid < kG) m_anc_smem[tid] = -INFINITY;
    __syncthreads();
    if (wid == 0 || (wid == 1 && nst - 1 > st_first)) {
      int ast = (wid == 0) ? st_first : (nst - 1);
      const uint8_t* ra = rec1 + rec_row(ast) * rec1_stride;
      float s0[kG], s1[kG];
#pragma unroll
      for (int g = 0; g < kG; ++g) { s0[g] = 0.0f; s1[g] = 0.0f; }
      const int k0 = ast * 64 + n0;
      const int k1 = ast * 64 + n1;
      bool v0 = (k0 >= t_lo && k0 < T_kv);
      bool v1 = (k1 >= t_lo && k1 < T_kv);
      if (v0) score_key_g<kG>(ra, r0, score_scale, q_h2, s0);
      if (v1) score_key_g<kG>(ra, r1, score_scale, q_h2, s1);
#pragma unroll
      for (int g = 0; g < kG; ++g) {
        float mx = warp_max64(v0 ? s0[g] : -INFINITY, v1 ? s1[g] : -INFINITY);
        if (lane == 0) {
          if (wid == 0) m_anc_smem[g] = mx;
          else q_f32_tmp[g] = mx;
        }
      }
    }
    __syncthreads();
    if (nst - 1 > st_first && tid < kG) m_anc_smem[tid] = fmaxf(m_anc_smem[tid], q_f32_tmp[tid]);
    __syncthreads();
  }

  if (sp >= num_splits) return;

  const int st_per_sp = (nst + num_splits - 1) / num_splits;
  const int st_lo = max(st_first, sp * st_per_sp);
  const int st_hi = min(nst, (sp + 1) * st_per_sp);
  if (st_lo >= st_hi) {
    if (lane < kG) {
      part_m[(bh * num_splits + sp) * kG + lane] = -INFINITY;
      part_l[(bh * num_splits + sp) * kG + lane] = 0.0f;
    }
    return;
  }

  float m_run[kG], l_run[kG], m_ref[kG];
  float o_acc[4][kG];
#pragma unroll
  for (int g = 0; g < kG; ++g) {
    m_run[g] = -INFINITY;
    l_run[g] = 0.0f;
    m_ref[g] = kRefine ? m_anc_smem[g] : -INFINITY;
#pragma unroll
    for (int c = 0; c < 4; ++c) o_acc[c][g] = 0.0f;
  }

  int v_off_lo[4], v_off_hi[4], vs_off_base[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    int ch = lane + 32 * c;
    int sw = (ch & 7) >> 2;
    v_off_lo[c] = 4096 + (((ch * 2 + 0) ^ sw) * 16);
    v_off_hi[c] = 4096 + (((ch * 2 + 1) ^ sw) * 16);
    vs_off_base[c] = 8704 + ((((ch >> 4) * 8 + (ch & 7)) * 2 + ((ch >> 3) & 1)) * 4);
  }

  uint32_t loc_vis = 0, loc_ref = 0;
  __half2 (*pw)[32] = p_h2[wid];

  // Main KV scan loop — ZERO __syncthreads().
  for (int st = st_hi - 1; st >= st_lo; --st) {
    const uint8_t* rp1 = rec1 + rec_row(st) * rec1_stride;
    const int k0 = st * 64 + n0;
    const int k1 = st * 64 + n1;
    const bool v0 = (k0 >= t_lo && k0 < T_kv);
    const bool v1 = (k1 >= t_lo && k1 < T_kv);
    if (__ballot_sync(0xffffffffu, v0 || v1) == 0u) continue;

    float s0[kG], s1[kG];
#pragma unroll
    for (int g = 0; g < kG; ++g) { s0[g] = 0.0f; s1[g] = 0.0f; }
    if (v0) score_key_g<kG>(rp1, r0, score_scale, q_h2, s0);
    if (v1) score_key_g<kG>(rp1, r1, score_scale, q_h2, s1);

    float smax[kG];
    bool do_ref = false;
#pragma unroll
    for (int g = 0; g < kG; ++g) {
      if (!v0) s0[g] = -INFINITY;
      if (!v1) s1[g] = -INFINITY;
      float mx = warp_max64(s0[g], s1[g]);
      smax[g] = mx;
      if constexpr (kRefine) {
        if ((mx >= m_ref[g] - delta_log2) || (st >= nst - recent)) do_ref = true;
      }
      m_ref[g] = fmaxf(m_ref[g], mx);
    }
    loc_vis++;
    if (do_ref) loc_ref++;

    const uint8_t* rp2 = nullptr;
    if (do_ref) {
      rp2 = rec2 + rec_row(st) * kRec;
      if (v0) score_key_g<kG>(rp2, r0, score_scale, q_h2, s0);
      if (v1) score_key_g<kG>(rp2, r1, score_scale, q_h2, s1);
#pragma unroll
      for (int g = 0; g < kG; ++g) smax[g] = warp_max64(s0[g], s1[g]);
    }

#pragma unroll
    for (int g = 0; g < kG; ++g) {
      float ms = smax[g];
      float m_new = fmaxf(m_run[g], ms);
      float alpha = (m_run[g] == -INFINITY) ? 0.0f : exp2f(m_run[g] - m_new);
#pragma unroll
      for (int c = 0; c < 4; ++c) o_acc[c][g] *= alpha;
      m_run[g] = m_new;

      float p0 = (s0[g] == -INFINITY) ? 0.0f : exp2f(s0[g] - m_new);
      float p1 = (s1[g] == -INFINITY) ? 0.0f : exp2f(s1[g] - m_new);
      l_run[g] = l_run[g] * alpha + warp_sum64(p0, p1);

      float p0_odd = __shfl_xor_sync(0xffffffffu, p0, 1);
      float p1_odd = __shfl_xor_sync(0xffffffffu, p1, 1);
      if ((lane & 1) == 0) {
        pw[g][n0 >> 1] = __floats2half2_rn(p0, p0_odd);
        pw[g][n1 >> 1] = __floats2half2_rn(p1, p1_odd);
      }
    }
    __syncwarp();

    // Streaming V1 (and conditional V2) — low register footprint.
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      accum_v_limb_ch<kG>(rp1, v_off_lo[c], v_off_hi[c], vs_off_base[c], v_scale, pw, o_acc[c]);
      if (do_ref) {
        accum_v_limb_ch<kG>(rp2, v_off_lo[c], v_off_hi[c], vs_off_base[c], v_scale, pw, o_acc[c]);
      }
    }
    __syncwarp();
  }

#pragma unroll
  for (int g = 0; g < kG; ++g) {
    float* dst = part_o + ((static_cast<int64_t>(bh) * num_splits + sp) * kG + g) * 128;
#pragma unroll
    for (int c = 0; c < 4; ++c) dst[lane + 32 * c] = o_acc[c][g];
  }
  if (lane < kG) {
    part_m[(bh * num_splits + sp) * kG + lane] = m_run[lane];
    part_l[(bh * num_splits + sp) * kG + lane] = l_run[lane];
  }
  if (lane == 0 && stats != nullptr) {
    atomicAdd(stats + 0, loc_vis);
    atomicAdd(stats + 1, loc_ref);
  }
}

template <typename OutT>
__global__ void zm_decode_combine_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    OutT* __restrict__ out,
    float* __restrict__ lse,
    int H, int G, int num_splits) {
  const int g = blockIdx.x;
  const int h = blockIdx.y;
  const int ch = threadIdx.x;

  float m_max = -INFINITY;
  for (int sp = 0; sp < num_splits; ++sp) {
    m_max = fmaxf(m_max, part_m[(h * num_splits + sp) * G + g]);
  }
  float l_tot = 0.0f;
  float o_tot = 0.0f;
  for (int sp = 0; sp < num_splits; ++sp) {
    float ms = part_m[(h * num_splits + sp) * G + g];
    if (ms == -INFINITY) continue;
    float w = exp2f(ms - m_max);
    l_tot += part_l[(h * num_splits + sp) * G + g] * w;
    o_tot += part_o[((static_cast<int64_t>(h) * num_splits + sp) * G + g) * 128 + ch] * w;
  }
  float val = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
  const int64_t out_idx = (static_cast<int64_t>(h) * G + g) * 128 + ch;
  if constexpr (sizeof(OutT) == 2) out[out_idx] = __float2bfloat16(val);
  else out[out_idx] = val;
  if (ch == 0 && lse != nullptr) {
    lse[h * G + g] = (l_tot > 0.0f) ? (m_max + log2f(l_tot)) : -INFINITY;
  }
}

template <typename T, int kG>
void launch_decode_g(const DecodeArgs& a, bool refine, bool hadamard, bool out_bf16, cudaStream_t stream) {
  const int cta_splits = (a.num_splits + kWarpsPerCta - 1) / kWarpsPerCta;
  const int batch = a.batch > 0 ? a.batch : 1;
  const dim3 grid(cta_splits, a.heads * batch);
  const int threads = kWarpsPerCta * 32;
  const int nst_stride = (a.nst_stride > 0) ? a.nst_stride : a.nst;
  if (refine && hadamard) {
    zm_decode_warp_kernel<T, kG, true, true><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), a.rec1, a.rec2, a.gk, a.gv, a.t_start, a.page_table, a.kv_lens, a.max_pages, a.part_o, a.part_m, a.part_l, a.stats,
        a.heads, a.t_kv, a.nst, nst_stride, a.rec1_stride, a.num_splits, a.recent, a.sm_scale, a.delta_log2, a.had_lo, a.had_hi);
  } else if (refine) {
    zm_decode_warp_kernel<T, kG, true, false><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), a.rec1, a.rec2, a.gk, a.gv, a.t_start, a.page_table, a.kv_lens, a.max_pages, a.part_o, a.part_m, a.part_l, a.stats,
        a.heads, a.t_kv, a.nst, nst_stride, a.rec1_stride, a.num_splits, a.recent, a.sm_scale, a.delta_log2, a.had_lo, a.had_hi);
  } else if (hadamard) {
    zm_decode_warp_kernel<T, kG, false, true><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), a.rec1, a.rec2, a.gk, a.gv, a.t_start, a.page_table, a.kv_lens, a.max_pages, a.part_o, a.part_m, a.part_l, a.stats,
        a.heads, a.t_kv, a.nst, nst_stride, a.rec1_stride, a.num_splits, a.recent, a.sm_scale, a.delta_log2, a.had_lo, a.had_hi);
  } else {
    zm_decode_warp_kernel<T, kG, false, false><<<grid, threads, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), a.rec1, a.rec2, a.gk, a.gv, a.t_start, a.page_table, a.kv_lens, a.max_pages, a.part_o, a.part_m, a.part_l, a.stats,
        a.heads, a.t_kv, a.nst, nst_stride, a.rec1_stride, a.num_splits, a.recent, a.sm_scale, a.delta_log2, a.had_lo, a.had_hi);
  }
  const dim3 cgrid(kG, a.heads * batch);
  if (out_bf16) {
    zm_decode_combine_kernel<__nv_bfloat16><<<cgrid, 128, 0, stream>>>(
        a.part_o, a.part_m, a.part_l, reinterpret_cast<__nv_bfloat16*>(a.out), a.lse, a.heads * batch, kG, a.num_splits);
  } else {
    zm_decode_combine_kernel<float><<<cgrid, 128, 0, stream>>>(
        a.part_o, a.part_m, a.part_l, reinterpret_cast<float*>(a.out), a.lse, a.heads * batch, kG, a.num_splits);
  }
}

template <typename T>
void launch_decode_typed(const DecodeArgs& a, bool refine, bool hadamard, bool out_bf16, cudaStream_t stream) {
  switch (a.groups) {
    case 4: launch_decode_g<T, 4>(a, refine, hadamard, out_bf16, stream); break;
    case 6: launch_decode_g<T, 6>(a, refine, hadamard, out_bf16, stream); break;
    case 7: launch_decode_g<T, 7>(a, refine, hadamard, out_bf16, stream); break;
    case 8: launch_decode_g<T, 8>(a, refine, hadamard, out_bf16, stream); break;
    default: launch_decode_g<T, 4>(a, refine, hadamard, out_bf16, stream); break;
  }
}

}  // namespace

void launch_decode(const DecodeArgs& a, bool refine, bool hadamard, bool q_bf16, bool out_bf16, cudaStream_t stream) {
  if (q_bf16) launch_decode_typed<__nv_bfloat16>(a, refine, hadamard, out_bf16, stream);
  else launch_decode_typed<float>(a, refine, hadamard, out_bf16, stream);
}

}  // namespace zm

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

// ZenMargin, prefill attention kernel (NVIDIA Blackwell, sm_120a): 12 self-producing warps and a paired ring buffer
// in which the first tile that flags a stage fetches its limb-2 record ("first flagger fetches").
//
// SM120 architecture:
//   1. 12 balanced consumer warps (3,3,3,3 across all 4 SM sub-cores, 384 threads/CTA -> 168 regs/thr).
//   2. Zero dedicated producer warp: warp (ntl-1) lane 0 self-produces rec1 TMA into a 5..10-slot async ring buffer
//      using CTA-scoped bulk copy (`cp.async.bulk.shared::cta.global` -> zero cluster fallback CALL overhead).
//   3. First-Flagger-Fetches paired ring buffer: zero __syncthreads() in loop, zero Sweep 2, zero rec1 re-fetch.
//      The first warp to flag slot `b` fires rec2 TMA via atomicCAS while all flagging warps overlap q2.k1 on
//      resident rec1, then wait on `full2[b]` and accumulate q1.k2 (+ optional q2.k2) and p.v2.
//   4. Zero-recompute q1.k1 on kBand (masking block 7 scale byte via & 0x00ffffffu when band ran) and zero diagonal
//      q1.k1 recompute (exploiting IEEE -inf + finite = -inf in SM120 mma_fp4).
//   5. Conflict-free V-swizzle (`row >> 2` -> 0 bank conflicts on all V ldmatrix.x4).
//   6. Fast 4 x ldsm_x4 + 4 x LDS.64 (packed uint2 kxs4) band_acce4_fast with precomputed band_a0.
//   7. Exact cheap-vs-cheap running max `mref[2]` for margin gating (the gate never compares against refined scores).
//   8. Hides initial V ldsm_x4 latency behind the dsum MMA (`accumulate_pv4e_dsum`).
//   9. Reverse causal grid (longest token blocks first, GQA heads co-scheduled in blockIdx.x for L2 locality).
//  10. Default ZM_Q2K2=0 (3-term QK refine: q1.k1 + q2.k1 + q1.k2, plus full 4-term q2.k2 on top spectral band 7)
//      achieves 0 hot-loop register spills across all 4 kernel specializations (STL<=2, CALL=0).
//
// The mma, ldmatrix and packing primitives follow the SageAttention3 Blackwell kernel and Anemoi (Apache-2.0); see
// NOTICE at the repository root.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <type_traits>

#include "zen_margin.h"
#include "third_party/math.cuh"

#ifndef ZM_WC
#define ZM_WC 12
#endif
#ifndef ZM_WC_REF
#define ZM_WC_REF ZM_WC
#endif
#ifndef ZM_LEAD_SLACK
#define ZM_LEAD_SLACK 1
#endif
#ifndef ZM_WHINT
#define ZM_WHINT 64
#endif
#ifndef ZM_REVERSE_GRID
#define ZM_REVERSE_GRID 1
#endif
#ifndef ZM_Q2K2
#define ZM_Q2K2 0
#endif
#ifndef ZM_REFINE_V2
#define ZM_REFINE_V2 1
#endif
#ifndef ZM_WIDE_K8
#define ZM_WIDE_K8 1
#endif
#ifndef ZM_K8_WC
#define ZM_K8_WC 12
#endif

namespace zm {
namespace {

constexpr uint32_t kD = 128;
constexpr uint32_t kCtaK = 64;
constexpr uint32_t kWarpQ = 16;
constexpr uint32_t kTilesV = kD / 16;
constexpr float kPGlobal = 6.0f * 448.0f;
constexpr float kLog2PGlobal = 11.392317422778762f;
constexpr float kMaskValue = -1.0e30f;

__device__ __forceinline__ uint32_t lane_id() { return threadIdx.x; }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(m)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(m)) : "memory");
}
__device__ __forceinline__ void mbar_wait_h(uint64_t* m, uint32_t parity, uint32_t hint) {
  const uint32_t addr = smem_u32(m);
  if (hint == 0) {
    asm volatile(
        "{\n\t.reg .pred p;\n\tWAIT_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra WAIT_%=;\n\t}" ::"r"(addr),
        "r"(parity)
        : "memory");
  } else {
    asm volatile(
        "{\n\t.reg .pred p;\n\tWAITH_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t"
        "@!p bra WAITH_%=;\n\t}" ::"r"(addr),
        "r"(parity), "r"(hint)
        : "memory");
  }
}
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(smem_u32(dst)),
      "l"(src), "r"(bytes), "r"(smem_u32(bar))
      : "memory");
}

__device__ __forceinline__ void mma_fp4(const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa,
                                        uint32_t sb, float c0, float c1, float c2, float c3,
                                        float (&d)[4]) {
  const uint16_t zero = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X"
      ".f32.e2m1.e2m1.f32.ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%15, %16};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c0), "f"(c1),
        "f"(c2), "f"(c3), "r"(sa), "h"(zero), "h"(zero), "r"(sb));
}
__device__ __forceinline__ void mma_s8(const uint32_t (&a)[4], uint32_t b0, uint32_t b1, int32_t* c) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
      "{%0, %1, %2, %3};"
      : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t (&r)[4]) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

template <uint32_t StrideBytes>
__device__ __forceinline__ uint32_t nvfp4_swizzle(uint32_t address) {
  const uint32_t row = (address / StrideBytes) % 8;
  const uint32_t xor_bits = row / max(64U / StrideBytes, 1U);
  return address ^ (xor_bits << 4);
}
__device__ __forceinline__ uint32_t nvfp4_v_swizzle(uint32_t address) {
  const uint32_t row = (address / 32U) % 8;
  const uint32_t xor_bits = row >> 2;
  return address ^ (xor_bits << 4);
}

__device__ __forceinline__ void load_query4w(const uint8_t* q, const uint8_t* q_scale,
                                             uint32_t (&q_data)[2][4], uint32_t (&scale_data)[2]) {
  const uint32_t lane = lane_id();
  const uint32_t upper = lane >> 2, tq = lane & 3, lower = upper + 8;
#pragma unroll
  for (uint32_t d64 = 0; d64 < 2; ++d64) {
    const uint32_t byte_col = d64 * 32 + tq * 4;
    q_data[d64][0] = *reinterpret_cast<const uint32_t*>(q + upper * 64 + byte_col);
    q_data[d64][1] = *reinterpret_cast<const uint32_t*>(q + lower * 64 + byte_col);
    q_data[d64][2] = *reinterpret_cast<const uint32_t*>(q + upper * 64 + byte_col + 16);
    q_data[d64][3] = *reinterpret_cast<const uint32_t*>(q + lower * 64 + byte_col + 16);
    scale_data[d64] = tq == 0 ? *reinterpret_cast<const uint32_t*>(q_scale + upper * 8 + d64 * 4)
                    : tq == 1 ? *reinterpret_cast<const uint32_t*>(q_scale + lower * 8 + d64 * 4)
                              : 0U;
  }
}

__device__ __forceinline__ void load_query_xw(const uint8_t* qx, const uint8_t* qxs,
                                              uint32_t (&xa)[4], uint32_t& xs) {
  const uint32_t lane = lane_id();
  const uint32_t upper = lane >> 2, tq = lane & 3, lower = upper + 8;
  xa[0] = *reinterpret_cast<const uint32_t*>(qx + upper * 32 + tq * 4);
  xa[1] = *reinterpret_cast<const uint32_t*>(qx + lower * 32 + tq * 4);
  xa[2] = *reinterpret_cast<const uint32_t*>(qx + upper * 32 + tq * 4 + 16);
  xa[3] = *reinterpret_cast<const uint32_t*>(qx + lower * 32 + tq * 4 + 16);
  xs = tq == 0 ? *reinterpret_cast<const uint32_t*>(qxs + upper * 4)
     : tq == 1 ? *reinterpret_cast<const uint32_t*>(qxs + lower * 4)
               : 0U;
}

__device__ __forceinline__ uint32_t tile_nat(uint32_t tile, uint32_t t) {
  return 32 * (tile / 4) + 4 * ((tile / 2) % 2) + 2 * (tile % 2) + 8 * t;
}

__device__ __forceinline__ uint32_t pack_e2m1x8(float f0, float f1, float f2, float f3, float f4,
                                                float f5, float f6, float f7) {
  uint32_t packed;
  asm volatile(
      "{\n\t.reg .b8 a0, a1, a2, a3;\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a0, %1, %2;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a1, %3, %4;\n\t"
      "mov.b16 lo, {a0, a1};\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a2, %5, %6;\n\t"
      "cvt.rn.satfinite.e2m1x2.f32 a3, %7, %8;\n\t"
      "mov.b16 hi, {a2, a3};\n\t"
      "mov.b32 %0, {lo, hi};\n\t}"
      : "=r"(packed)
      : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
  return packed;
}

template <uint32_t TileBase, uint32_t Component>
__device__ __forceinline__ uint32_t pack_p(float (&s)[8][4]) {
  return pack_e2m1x8(s[TileBase + 0][Component + 1], s[TileBase + 0][Component + 0],
                     s[TileBase + 1][Component + 1], s[TileBase + 1][Component + 0],
                     s[TileBase + 2][Component + 1], s[TileBase + 2][Component + 0],
                     s[TileBase + 3][Component + 1], s[TileBase + 3][Component + 0]);
}

struct ProbFragment {
  uint32_t data[4];
  uint32_t scale;
};

struct StageMax {
  float g[2][2];
  float r[2];
};

__device__ __forceinline__ void stage_max(const float (&scores)[8][4], StageMax& sm) {
#pragma unroll
  for (uint32_t row = 0; row < 2; ++row) {
    const uint32_t r0 = row * 2, r1 = r0 + 1;
#pragma unroll
    for (uint32_t half = 0; half < 2; ++half) {
      const uint32_t b = half * 4;
      const float m0 = fmaxf(scores[b + 0][r0], scores[b + 0][r1]);
      const float m1 = fmaxf(scores[b + 1][r0], scores[b + 1][r1]);
      const float m2 = fmaxf(scores[b + 2][r0], scores[b + 2][r1]);
      const float m3 = fmaxf(scores[b + 3][r0], scores[b + 3][r1]);
      const float mx = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
      sm.g[row][half] = fmaxf(mx, __shfl_xor_sync(0xffffffffU, mx, 1));
    }
    const float rm = fmaxf(sm.g[row][0], sm.g[row][1]);
    sm.r[row] = fmaxf(rm, __shfl_xor_sync(0xffffffffU, rm, 2));
  }
}

__device__ __forceinline__ ProbFragment prepare_probability4(float (&scores)[8][4], const StageMax& sm,
                                                             float (&ro)[kTilesV][8],
                                                             float (&m)[2], float (&dsum)[4],
                                                             const float (&ss)[2]) {
  ProbFragment result;
  uint32_t scales[2];
#pragma unroll
  for (uint32_t row = 0; row < 2; ++row) {
    const float group_max[2] = {sm.g[row][0], sm.g[row][1]};
    const float row_max = sm.r[row];
    const float previous = m[row];
    const float cur = row_max * ss[row];
    if (__any_sync(0xffffffffU, cur > previous)) {
      m[row] = fmaxf(previous, cur);
      const float rescale = math::ptx_exp2(previous - m[row]);
      dsum[row * 2] *= rescale;
      dsum[row * 2 + 1] *= rescale;
#pragma unroll
      for (uint32_t fv = 0; fv < kTilesV; ++fv) {
        ro[fv][row * 2] *= rescale;
        ro[fv][row * 2 + 1] *= rescale;
        ro[fv][row * 2 + 4] *= rescale;
        ro[fv][row * 2 + 5] *= rescale;
      }
    }
    const float neg = -m[row];
    __nv_fp8x2_e4m3 encoded;
    encoded.__x = __nv_cvt_float2_to_fp8x2(
        make_float2(math::ptx_exp2(fmaf(group_max[0], ss[row], neg)) * 448.0f,
                    math::ptx_exp2(fmaf(group_max[1], ss[row], neg)) * 448.0f),
        __NV_SATFINITE, __NV_E4M3);
    const float2 decoded = static_cast<float2>(encoded);
    const uint32_t bits = encoded.__x;
    scales[row] = __byte_perm(bits, __shfl_xor_sync(0xffffffffU, bits, 2), 0x5140);
#pragma unroll
    for (uint32_t half = 0; half < 2; ++half) {
      const float sc = half == 0 ? decoded.x : decoded.y;
      const float arg_off = sc == 0.0f ? -INFINITY : neg + (kLog2PGlobal - math::ptx_log2(sc));
#pragma unroll
      for (uint32_t tile = half * 4; tile < half * 4 + 4; ++tile) {
        scores[tile][row * 2] = math::ptx_exp2(fmaf(scores[tile][row * 2], ss[row], arg_off));
        scores[tile][row * 2 + 1] = math::ptx_exp2(fmaf(scores[tile][row * 2 + 1], ss[row], arg_off));
      }
      if (half == 0) {
        if (row == 0) result.data[0] = pack_p<0, 0>(scores);
        else result.data[1] = pack_p<0, 2>(scores);
      } else {
        if (row == 0) result.data[2] = pack_p<4, 0>(scores);
        else result.data[3] = pack_p<4, 2>(scores);
      }
    }
  }
  result.scale = (lane_id() & 3U) == 0 ? scales[0] : scales[1];
  return result;
}

template <bool kZero>
__device__ __forceinline__ void qk_acce(const uint32_t (&q_data)[2][4], const uint32_t (&q_scale)[2],
                                        uint32_t kaddr, const uint8_t* k_scale, float (&scores)[8][4]) {
  const uint32_t group = lane_id() >> 2;
  uint32_t kf[4];
  ldsm_x4(kaddr, kf);
  uint2 sk = *reinterpret_cast<const uint2*>(k_scale + group * (kD / 16));
#pragma unroll
  for (uint32_t tile = 0; tile < 8; ++tile) {
    const uint32_t b0[2] = {kf[0], kf[1]}, b1[2] = {kf[2], kf[3]};
    const uint2 s0 = sk;
    if constexpr (kZero) {
      mma_fp4(q_data[0], b0, q_scale[0], s0.x, 0.f, 0.f, 0.f, 0.f, scores[tile]);
    } else {
      mma_fp4(q_data[0], b0, q_scale[0], s0.x, scores[tile][0], scores[tile][1], scores[tile][2],
              scores[tile][3], scores[tile]);
    }
    if (tile < 7) {
      ldsm_x4(kaddr + (tile + 1) * 512, kf);
      sk = *reinterpret_cast<const uint2*>(k_scale + ((tile + 1) * 8 + group) * (kD / 16));
    }
    mma_fp4(q_data[1], b1, q_scale[1], s0.y, scores[tile][0], scores[tile][1], scores[tile][2],
            scores[tile][3], scores[tile]);
  }
}

__device__ __forceinline__ void accumulate_pv4e_dsum(float (&current_ro)[kTilesV][8], const ProbFragment& p,
                                                     uint32_t vaddr, const uint8_t* v_scale, float (&dsum)[4]) {
  float(&ro)[kD / 8][4] = *reinterpret_cast<float(*)[kD / 8][4]>(current_ro);
  const uint32_t group = lane_id() >> 2;
  uint32_t vf[4];
  ldsm_x4(vaddr, vf);
  uint2 sv = *reinterpret_cast<const uint2*>(v_scale + group * 8);
  // Hide initial V ldsm_x4 + LDS.64 latency behind the dsum MMA.
  const uint32_t ones[2] = {0x22222222U, 0x22222222U};
  mma_fp4(p.data, ones, p.scale, 0x38383838U, dsum[0], dsum[1], dsum[2], dsum[3], dsum);
#pragma unroll
  for (uint32_t d = 0; d < kD / 8; d += 2) {
    const uint32_t vd0[2] = {vf[0], vf[1]}, vd1[2] = {vf[2], vf[3]};
    const uint2 s0 = sv;
    mma_fp4(p.data, vd0, p.scale, s0.x, ro[d][0], ro[d][1], ro[d][2], ro[d][3], ro[d]);
    if (d + 2 < kD / 8) {
      ldsm_x4(vaddr + (d + 2) * 256, vf);
      sv = *reinterpret_cast<const uint2*>(v_scale + ((d / 2 + 1) * 8 + group) * 8);
    }
    mma_fp4(p.data, vd1, p.scale, s0.y, ro[d + 1][0], ro[d + 1][1], ro[d + 1][2], ro[d + 1][3], ro[d + 1]);
  }
}

__device__ __forceinline__ void accumulate_pv4e(float (&current_ro)[kTilesV][8], const ProbFragment& p,
                                                uint32_t vaddr, const uint8_t* v_scale) {
  float(&ro)[kD / 8][4] = *reinterpret_cast<float(*)[kD / 8][4]>(current_ro);
  const uint32_t group = lane_id() >> 2;
  uint32_t vf[4];
  ldsm_x4(vaddr, vf);
  uint2 sv = *reinterpret_cast<const uint2*>(v_scale + group * 8);
#pragma unroll
  for (uint32_t d = 0; d < kD / 8; d += 2) {
    const uint32_t vd0[2] = {vf[0], vf[1]}, vd1[2] = {vf[2], vf[3]};
    const uint2 s0 = sv;
    mma_fp4(p.data, vd0, p.scale, s0.x, ro[d][0], ro[d][1], ro[d][2], ro[d][3], ro[d]);
    if (d + 2 < kD / 8) {
      ldsm_x4(vaddr + (d + 2) * 256, vf);
      sv = *reinterpret_cast<const uint2*>(v_scale + ((d / 2 + 1) * 8 + group) * 8);
    }
    mma_fp4(p.data, vd1, p.scale, s0.y, ro[d + 1][0], ro[d + 1][1], ro[d + 1][2], ro[d + 1][3], ro[d + 1]);
  }
}

// Fast 4 x ldsm_x4 + 4 x LDS.64 (packed uint2 sb) top-band accumulate with precomputed band_a0.
__device__ __forceinline__ void band_acce4_fast(const uint32_t (&xa)[4], uint32_t xs, uint32_t a0,
                                                const uint8_t* kxs4, float (&scores)[8][4]) {
  const uint32_t lane = lane_id();
  const uint32_t group = lane >> 2;
  const uint32_t step = (lane & 8) ? 256u : 1024u;

  uint32_t kf[4];
  ldsm_x4(a0, kf);
  uint2 sb = *reinterpret_cast<const uint2*>(kxs4 + group * 8);
#pragma unroll
  for (uint32_t p = 0; p < 4; ++p) {
    const uint32_t b0[2] = {kf[0], kf[1]}, b1[2] = {kf[2], kf[3]};
    const uint2 s0 = sb;
    mma_fp4(xa, b0, xs, s0.x, scores[2 * p][0], scores[2 * p][1], scores[2 * p][2], scores[2 * p][3], scores[2 * p]);
    if (p < 3) {
      ldsm_x4(a0 + (p + 1) * step, kf);
      sb = *reinterpret_cast<const uint2*>(kxs4 + ((p + 1) * 8 + group) * 8);
    }
    mma_fp4(xa, b1, xs, s0.y, scores[2 * p + 1][0], scores[2 * p + 1][1], scores[2 * p + 1][2], scores[2 * p + 1][3],
            scores[2 * p + 1]);
  }
}

template <typename OutT>
__device__ __forceinline__ void store2(OutT* p, float x, float y);
template <>
__device__ __forceinline__ void store2<float>(float* p, float x, float y) {
  *reinterpret_cast<float2*>(p) = make_float2(x, y);
}
template <>
__device__ __forceinline__ void store2<__nv_bfloat16>(__nv_bfloat16* p, float x, float y) {
  *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(x, y);
}

constexpr uint32_t kVt = 4096, kKs = 8192, kVs = 8704, kKx = 9216, kKxs4 = 10240;
constexpr uint32_t kBufBandOff = 10752;  // 21 * 512 (>= kRecBand = 10496)

template <bool kRefine, bool kBand>
struct Layout {
  static constexpr uint32_t kWc = kRefine ? ZM_WC_REF : ZM_WC;
  static constexpr uint32_t kRec1 = kBand ? kRecBand : kRec;
  static constexpr uint32_t kBuf1Off = kBand ? kBufBandOff : kRec;
  static constexpr uint32_t kRec2Bytes = kRefine ? (ZM_REFINE_V2 ? kRec : 4608u) : 0u;
  static constexpr uint32_t kK2sOff = ZM_REFINE_V2 ? kKs : 4096u;
  static constexpr uint32_t kRec2Off = kBuf1Off;
  static constexpr uint32_t kSlotOff = kBuf1Off + kRec2Bytes;
  static constexpr uint32_t kNB = kRefine ? (100864u / kSlotOff) : (kBand ? 9u : 10u);
  static constexpr uint32_t kLead = kNB > (ZM_LEAD_SLACK + 1u) ? (kNB - ZM_LEAD_SLACK) : (kNB - 1u);
  static constexpr uint32_t kDataBytes = kNB * kSlotOff;
  static constexpr uint32_t kBarOff = kDataBytes;
  static constexpr uint32_t kBarBytes = (kRefine ? 3u : 2u) * kNB * 8u;
  static constexpr uint32_t kFlagOff = kBarOff + kBarBytes;
  static constexpr uint32_t kRefPhOff = kFlagOff + (kRefine ? kNB * 4u : 0u);
  static constexpr uint32_t kArenaBytes = kRefPhOff + (kRefine ? kNB * 4u : 0u);
  static_assert(kNB >= 4u && kLead >= 2u && kLead < kNB);
  static_assert(kArenaBytes <= 100352u, "Layout exceeds SM120 dynamic SMEM");
};

template <bool kRefine, bool kBand, typename OutT>
__global__ __launch_bounds__((kRefine ? ZM_WC_REF : ZM_WC) * 32, 1) void zm_attn_kernel(const AttnArgs p) {
  using L = Layout<kRefine, kBand>;
  constexpr uint32_t kWc = L::kWc;
  constexpr uint32_t kCtaQW = kWc * kWarpQ;
  extern __shared__ __align__(1024) uint8_t arena[];

  const uint32_t lane = lane_id(), warp = threadIdx.y, tid = warp * 32 + lane;
  const uint32_t g = lane >> 2, t = lane & 3;
  const uint32_t G = p.lq_pad / p.period;
  const uint32_t head = blockIdx.x / G;
  const uint32_t g_idx = blockIdx.x % G;
  const uint32_t tb = ZM_REVERSE_GRID ? (gridDim.y - 1 - blockIdx.y) : blockIdx.y;
  const uint32_t tok0 = tb * kCtaQW;
  if (tok0 >= p.tlen) return;

  const uint32_t ntl_tlen = (p.tlen - tok0 + kWarpQ - 1) / kWarpQ;
  const uint32_t ntl_per = (p.period - tok0) / kWarpQ;
  const uint32_t ntl = min(kWc, min(ntl_tlen, ntl_per));
  const uint32_t S = (p.base + tok0 + (ntl - 1) * kWarpQ) / kCtaK;
  const uint32_t nvis = S + 1;
  const uint32_t nrec = p.recent < nvis ? p.recent : nvis;

  uint64_t* const full1 = reinterpret_cast<uint64_t*>(arena + L::kBarOff);
  uint64_t* const empty1 = full1 + L::kNB;
  uint64_t* const full2 = empty1 + L::kNB;
  uint32_t* const stage_flag = reinterpret_cast<uint32_t*>(arena + L::kFlagOff);
  volatile uint32_t* const ref_ph = reinterpret_cast<volatile uint32_t*>(arena + L::kRefPhOff);

  const uint8_t* const rec1 = p.rec1 + static_cast<uint64_t>(head) * p.nst * L::kRec1;
  const uint8_t* const rec2 = kRefine ? (p.rec2 + static_cast<uint64_t>(head) * p.nst * kRec) : nullptr;
  // paged mode: rec1/rec2 are pools [num_pages, heads, record] and page_table maps stage -> page
  const auto rec1_at = [&](uint32_t stage) -> const uint8_t* {
    return p.page_table != nullptr
               ? p.rec1 + (static_cast<uint64_t>(p.page_table[stage]) * p.heads + head) * L::kRec1
               : rec1 + static_cast<uint64_t>(stage) * L::kRec1;
  };
  const auto rec2_at = [&](uint32_t stage) -> const uint8_t* {
    return p.page_table != nullptr ? p.rec2 + (static_cast<uint64_t>(p.page_table[stage]) * p.heads + head) * kRec
                                   : rec2 + static_cast<uint64_t>(stage) * kRec;
  };
  const auto stage_of = [&](uint32_t i) { return i < nrec ? S - i : i - nrec; };

  if (tid == 0) {
#pragma unroll
    for (uint32_t i = 0; i < L::kNB; ++i) {
      mbar_init(&full1[i], 1);
      mbar_init(&empty1[i], ntl * 32);
      if constexpr (kRefine) {
        mbar_init(&full2[i], 1);
        stage_flag[i] = 0u;
        ref_ph[i] = 0u;
      }
    }
    fence_proxy_async();
    const uint32_t pre = min(L::kLead, nvis);
    for (uint32_t i = 0; i < pre; ++i) {
      mbar_expect_tx(&full1[i], L::kRec1);
      bulk_g2s(arena + i * L::kSlotOff, rec1_at(stage_of(i)), L::kRec1, &full1[i]);
    }
  }
  __syncthreads();
  if (warp >= ntl) return;

  const bool is_prod = (warp == ntl - 1) && (lane == 0);
  const uint32_t tokw = tok0 + warp * kWarpQ;
  const uint32_t Sw = (p.base + tokw) / kCtaK;
  const uint32_t offw = (p.base + tokw) % kCtaK;
  const uint64_t qrow_w = static_cast<uint64_t>(head) * p.lq_pad + static_cast<uint64_t>(g_idx) * p.period + tokw;
  const bool row_valid[2] = {tokw + g < p.tlen, tokw + g + 8 < p.tlen};

  float ro[kTilesV][8];
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv)
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) ro[fv][e] = 0.0f;
  float m[2] = {kMaskValue, kMaskValue};
  float mref[2] = {kMaskValue, kMaskValue};
  float dsum[4] = {0.f, 0.f, 0.f, 0.f};
  // Pack n_flag (low 16) + n_ref (high 16) into 1 reg; n_band in 1 reg (supports up to 65535 stages = 4.19M tokens).
  uint32_t n_flag_ref = 0u;
  uint32_t n_band = 0u;

  uint32_t q1d[2][4], q1s[2];
  load_query4w(p.q1 + qrow_w * (kD / 2), p.q1s + qrow_w * (kD / 16), q1d, q1s);
  uint32_t xa[4] = {0u, 0u, 0u, 0u}, xs = 0u;
  if constexpr (kBand) load_query_xw(p.qx + qrow_w * 32, p.qxs + qrow_w * 4, xa, xs);

  const float ssh = p.ss[head];
  const float ss[2] = {ssh, ssh};
  const float dlt = p.delta_log2;
  const float dband = p.band_log2;
  const bool band_always = dband >= 1.0e6f;

  const uint32_t arena_u32 = smem_u32(arena);
  const uint32_t k_addr0 = nvfp4_swizzle<kD / 2>(arena_u32 + (lane % 8) * (kD / 2) + ((lane / 8) % 4) * 16);
  const uint32_t v_addr0 = nvfp4_v_swizzle(
      arena_u32 + kVt + ((lane / 16) * 8 + (lane % 8)) * (kCtaK / 2) + ((lane % 16) / 8) * 16);
  const uint32_t band_a0 = ((lane & 8) != 0)
      ? (arena_u32 + kKx + (lane % 8) * 16 + (lane >> 4) * 128u)
      : (nvfp4_swizzle<kD / 2>(arena_u32 + (lane % 8) * (kD / 2) + 48) + (lane >> 4) * 512u);

  const auto mask_diag = [&](float (&scores)[8][4]) {
    const uint32_t r0 = offw + g;
#pragma unroll
    for (uint32_t tile = 0; tile < 8; ++tile) {
      const uint32_t n0 = tile_nat(tile, t);
      if (n0 > r0) scores[tile][0] = -INFINITY;
      if (n0 + 1 > r0) scores[tile][1] = -INFINITY;
      if (n0 > r0 + 8) scores[tile][2] = -INFINITY;
      if (n0 + 1 > r0 + 8) scores[tile][3] = -INFINITY;
    }
  };

  uint32_t b = 0, ph = 0;
  uint32_t bp = L::kLead, ph_ep = 1;
  for (uint32_t i = 0; i < nvis; ++i) {
    if (is_prod && i + L::kLead < nvis) {
      const uint32_t next_i = i + L::kLead;
      if (next_i >= L::kNB) {
        mbar_wait_h(&empty1[bp], ph_ep, ZM_WHINT);
        if constexpr (kRefine) {
          if (stage_flag[bp] != 0u) {
            ref_ph[bp] ^= 1u;
            stage_flag[bp] = 0u;
          }
        }
      }
      fence_proxy_async();
      mbar_expect_tx(&full1[bp], L::kRec1);
      bulk_g2s(arena + bp * L::kSlotOff, rec1_at(stage_of(next_i)), L::kRec1, &full1[bp]);
      if (++bp == L::kNB) { bp = 0; ph_ep ^= 1; }
    }

    mbar_wait_h(&full1[b], ph, ZM_WHINT);
    const uint32_t stage = stage_of(i);
    if (stage <= Sw) {
      const uint32_t boff = b * L::kSlotOff;
      const uint8_t* const buf = arena + boff;
      float scores[8][4];
      qk_acce<true>(q1d, q1s, k_addr0 + boff, buf + kKs, scores);
      StageMax smx;
      bool did_band = false;
      if constexpr (kBand) {
        bool run_band = band_always;
        if (!run_band) {
          if (stage == Sw) mask_diag(scores);
          stage_max(scores, smx);
          bool nb = false;
#pragma unroll
          for (uint32_t row = 0; row < 2; ++row) {
            const float c = smx.r[row] * ssh;
            nb = nb || (row_valid[row] && c >= fmaxf(mref[row], c) - dband);
          }
          run_band = (__any_sync(0xffffffffU, nb) != 0);
        }
        if (run_band) {
          band_acce4_fast(xa, xs, band_a0 + boff, buf + kKxs4, scores);
          if (stage == Sw) mask_diag(scores);
          stage_max(scores, smx);
          did_band = true;
          if (!band_always && lane == 0) ++n_band;
        }
      } else {
        if (stage == Sw) mask_diag(scores);
        stage_max(scores, smx);
      }

      bool flagged = false;
      if constexpr (kRefine) {
        // When band gating already proved all rows are > dband below mref[row] and dband >= dlt,
        // mref[row] cannot grow and flagged is guaranteed false.
        if (!(kBand && !did_band && dband >= dlt)) {
          bool near = false;
#pragma unroll
          for (uint32_t row = 0; row < 2; ++row) {
            const float c = smx.r[row] * ssh;
            const float mr = fmaxf(mref[row], c);
            mref[row] = mr;
            near = near || (row_valid[row] && c >= mr - dlt);
          }
          flagged = __any_sync(0xffffffffU, near) != 0;
        }
      } else if constexpr (kBand) {
        if (!band_always) {
#pragma unroll
          for (uint32_t row = 0; row < 2; ++row) {
            mref[row] = fmaxf(mref[row], smx.r[row] * ssh);
          }
        }
      }

      if constexpr (kRefine) {
        if (flagged) {
          const uint32_t off2 = boff + L::kRec2Off;
          uint8_t* const r2 = arena + off2;
          if (lane == 0) {
            n_flag_ref += 1u;
            if (atomicCAS(&stage_flag[b], 0u, 1u) == 0u) {
              fence_proxy_async();
#if ZM_REFINE_V2
              mbar_expect_tx(&full2[b], kRec);
              bulk_g2s(r2, rec2_at(stage), kRec, &full2[b]);
#else
              mbar_expect_tx(&full2[b], 4096u + 512u);
              bulk_g2s(r2, rec2_at(stage), 4096u, &full2[b]);
              bulk_g2s(r2 + 4096u, rec2_at(stage) + kKs, 512u, &full2[b]);
#endif
              n_flag_ref += (1u << 16);
            }
          }
          uint32_t q2d[2][4], q2s[2];
          load_query4w(p.q2 + qrow_w * (kD / 2), p.q2s + qrow_w * (kD / 16), q2d, q2s);
          // Zero-recompute q1.k1: on kBand when band ran, block 7 already has full 2-limb residual in `scores`;
          // mask block 7 scale byte on q2.k1 / q1.k2 / q2.k2. On stage==Sw, IEEE -inf + finite = -inf preserves mask.
          if constexpr (kBand) {
            if (did_band) q2s[1] &= 0x00ffffffu;
          }
          qk_acce<false>(q2d, q2s, k_addr0 + boff, buf + kKs, scores);
          const uint32_t rph = ref_ph[b];
          mbar_wait_h(&full2[b], rph, ZM_WHINT);
          {
            uint32_t q1s_r[2] = {q1s[0], q1s[1]};
            if constexpr (kBand) {
              if (did_band) q1s_r[1] &= 0x00ffffffu;
            }
            qk_acce<false>(q1d, q1s_r, k_addr0 + off2, r2 + L::kK2sOff, scores);
          }
#if ZM_Q2K2
          qk_acce<false>(q2d, q2s, k_addr0 + off2, r2 + L::kK2sOff, scores);
#endif
          stage_max(scores, smx);
        }
      }

      const ProbFragment prob = prepare_probability4(scores, smx, ro, m, dsum, ss);
      accumulate_pv4e_dsum(ro, prob, v_addr0 + boff, buf + kVs, dsum);
#if ZM_REFINE_V2
      if constexpr (kRefine) {
        if (flagged) {
          const uint32_t off2 = boff + L::kRec2Off;
          accumulate_pv4e(ro, prob, v_addr0 + off2, arena + off2 + kVs);
        }
      }
#endif
    }
    mbar_arrive(&empty1[b]);
    if (++b == L::kNB) { b = 0; ph ^= 1; }
  }

  if (lane == 0) {
    atomicAdd(p.stats + 0, Sw + 1u);
    if constexpr (kRefine) {
      const uint32_t nf = n_flag_ref & 0xffffu;
      const uint32_t nr = n_flag_ref >> 16;
      if (nf > 0) atomicAdd(p.stats + 1, nf);
      if (nr > 0) atomicAdd(p.stats + 2, nr);
    }
    if constexpr (kBand) {
      const uint32_t nb = band_always ? (Sw + 1u) : n_band;
      if (nb > 0) atomicAdd(p.stats + 3, nb);
    }
  }

  const float u = p.U[head];
  float row_scale[2];
#pragma unroll
  for (uint32_t rh = 0; rh < 2; ++rh) row_scale[rh] = math::ptx_rcp(dsum[rh * 2]) * u;
  if (p.lse != nullptr && t == 0) {
#pragma unroll
    for (uint32_t rh = 0; rh < 2; ++rh)
      if (row_valid[rh]) p.lse[qrow_w + g + rh * 8] = m[rh] + math::ptx_log2(dsum[rh * 2]) - kLog2PGlobal;
  }
  OutT* out = reinterpret_cast<OutT*>(p.out) + qrow_w * kD;
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t col = fv * 16 + 8 * h + 2 * t;
#pragma unroll
      for (uint32_t rh = 0; rh < 2; ++rh) {
        if (!row_valid[rh]) continue;
        const uint32_t e = h * 4 + rh * 2;
        store2<OutT>(out + static_cast<uint64_t>(g + rh * 8) * kD + col, ro[fv][e] * row_scale[rh],
                     ro[fv][e + 1] * row_scale[rh]);
      }
    }
  }
}

// ============================================================================================
// Baseline tier: 8-bit keys and queries (INT8 mma), 4-bit values (conflict-free V swizzle).
constexpr uint32_t kRec8 = 13056, kBuf8Off = 13312, kV8 = 8192, kVs8 = 12288, kKs8 = 12800;

template <typename OutT>
__global__ __launch_bounds__(128, 3) void zm_k8_kernel(const AttnArgs p) {
  __shared__ __align__(1024) uint8_t arena[2 * kBuf8Off];
  __shared__ __align__(8) uint64_t bars[2];
  const uint32_t lane = lane_id(), warp = threadIdx.y, tid = warp * 32 + lane;
  const uint32_t g = lane >> 2, t = lane & 3;
  const uint32_t qblk = blockIdx.x, head = blockIdx.y;
  const uint64_t qrow0 = static_cast<uint64_t>(head) * p.lq_pad + qblk * 64;
  const uint32_t tokw = (qblk * 64 + warp * kWarpQ) % p.period;
  const uint32_t Sw = (p.base + tokw) / kCtaK, offw = (p.base + tokw) % kCtaK;
  uint32_t S = 0;
#pragma unroll
  for (uint32_t w = 0; w < 4; ++w) {
    const uint32_t sw = (p.base + (qblk * 64 + w * kWarpQ) % p.period) / kCtaK;
    S = sw > S ? sw : S;
  }
  const uint32_t nvis = S + 1;
  const uint32_t nrec = p.recent < nvis ? p.recent : nvis;
  const bool row_valid[2] = {tokw + g < p.tlen, tokw + g + 8 < p.tlen};

  float ro[kTilesV][8];
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv)
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) ro[fv][e] = 0.0f;
  float m[2] = {kMaskValue, kMaskValue};
  float dsum[4] = {0.f, 0.f, 0.f, 0.f};
  if (tid == 0) {
    mbar_init(&bars[0], 1);
    mbar_init(&bars[1], 1);
    fence_proxy_async();
  }
  __syncthreads();

  uint32_t qa[4][4];
  {
    const int8_t* q8 = reinterpret_cast<const int8_t*>(p.q1) + (qrow0 + warp * kWarpQ) * kD;
#pragma unroll
    for (uint32_t kc = 0; kc < 4; ++kc) {
      qa[kc][0] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 4 * t);
      qa[kc][1] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 4 * t);
      qa[kc][2] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 16 + 4 * t);
    }
  }
  const float* qs = reinterpret_cast<const float*>(p.q1s) + qrow0 + warp * kWarpQ;
  const float ss[2] = {qs[g], qs[g + 8]};
  const uint8_t* rec = p.rec1 + static_cast<uint64_t>(head) * p.nst * kRec8;
  const uint32_t k_row = lane % 8 + (lane / 16) * 8, k_col = (lane / 8) % 2;
  const uint32_t arena_u32 = smem_u32(arena);
  const uint32_t v_addr0 = nvfp4_v_swizzle(
      arena_u32 + kV8 + ((lane / 16) * 8 + (lane % 8)) * (kCtaK / 2) + ((lane % 16) / 8) * 16);

  const auto stage_of = [&](uint32_t i) { return i < nrec ? S - i : i - nrec; };
  const auto issue = [&](uint32_t i) {
    fence_proxy_async();
    mbar_expect_tx(&bars[i & 1], kRec8);
    bulk_g2s(arena + (i & 1) * kBuf8Off, rec + static_cast<uint64_t>(stage_of(i)) * kRec8, kRec8, &bars[i & 1]);
  };
  if (tid == 0) issue(0);
  for (uint32_t i = 0; i < nvis; ++i) {
    __syncthreads();
    if (tid == 0 && i + 1 < nvis) issue(i + 1);
    mbar_wait_h(&bars[i & 1], (i >> 1) & 1, 0);
    const uint32_t stage = stage_of(i);
    const bool vis = stage <= Sw;
    const uint32_t boff = (i & 1) * kBuf8Off;
    const uint8_t* buf = arena + boff;
    const uint32_t kbase = arena_u32 + boff;
    int32_t acc[4][8];
#pragma unroll
    for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
      for (uint32_t e = 0; e < 8; ++e) acc[fk][e] = 0;
#pragma unroll
    for (uint32_t fk = 0; fk < 4; ++fk) {
      const uint32_t r = fk * 16 + k_row;
#pragma unroll
      for (uint32_t kc = 0; kc < 4; ++kc) {
        uint32_t rk[4];
        ldsm_x4(kbase + (r * 8 + ((kc * 2 + k_col) ^ (r % 8))) * 16, rk);
        mma_s8(qa[kc], rk[0], rk[1], &acc[fk][0]);
        mma_s8(qa[kc], rk[2], rk[3], &acc[fk][4]);
      }
    }
    float scores[8][4];
#pragma unroll
    for (uint32_t x = 0; x < 8; ++x) {
      const float2 w = *reinterpret_cast<const float2*>(buf + kKs8 + tile_nat(x, t) * 4);
      const int32_t* a = &acc[x / 2][(x % 2) * 4];
      scores[x][0] = static_cast<float>(a[0]) * w.x;
      scores[x][1] = static_cast<float>(a[1]) * w.y;
      scores[x][2] = static_cast<float>(a[2]) * w.x;
      scores[x][3] = static_cast<float>(a[3]) * w.y;
    }
    if (stage == Sw) {
      const uint32_t r0 = offw + g;
#pragma unroll
      for (uint32_t tile = 0; tile < 8; ++tile) {
        const uint32_t n0 = tile_nat(tile, t);
        if (n0 > r0) scores[tile][0] = -INFINITY;
        if (n0 + 1 > r0) scores[tile][1] = -INFINITY;
        if (n0 > r0 + 8) scores[tile][2] = -INFINITY;
        if (n0 + 1 > r0 + 8) scores[tile][3] = -INFINITY;
      }
    }
    if (!vis) {
#pragma unroll
      for (uint32_t tile = 0; tile < 8; ++tile)
#pragma unroll
        for (uint32_t e = 0; e < 4; ++e) scores[tile][e] = -INFINITY;
    }
    StageMax smx;
    stage_max(scores, smx);
    const ProbFragment prob = prepare_probability4(scores, smx, ro, m, dsum, ss);
    accumulate_pv4e_dsum(ro, prob, v_addr0 + boff, buf + kVs8, dsum);
  }

  const float u = p.U[head];
  float row_scale[2];
#pragma unroll
  for (uint32_t rh = 0; rh < 2; ++rh) row_scale[rh] = math::ptx_rcp(dsum[rh * 2]) * u;
  OutT* out = reinterpret_cast<OutT*>(p.out) + qrow0 * kD;
  const uint32_t r0 = warp * kWarpQ + g;
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t col = fv * 16 + 8 * h + 2 * t;
#pragma unroll
      for (uint32_t rh = 0; rh < 2; ++rh) {
        if (!row_valid[rh]) continue;
        const uint32_t e = h * 4 + rh * 2;
        store2<OutT>(out + static_cast<uint64_t>(r0 + rh * 8) * kD + col, ro[fv][e] * row_scale[rh],
                     ro[fv][e + 1] * row_scale[rh]);
      }
    }
  }
}

// Wide 12-warp self-producing 7-slot async ring-buffer K8V4 baseline (same SM120 machinery as zm_attn_kernel).
template <typename OutT>
__global__ __launch_bounds__(ZM_K8_WC * 32, 1) void zm_k8_wide_kernel(const AttnArgs p) {
  constexpr uint32_t kWc8 = ZM_K8_WC;
  constexpr uint32_t kCtaQW8 = kWc8 * kWarpQ;
  constexpr uint32_t kNB8 = 7u;  // 7 * 13312 = 93184 B
  constexpr uint32_t kLead8 = 6u;
  constexpr uint32_t kBarOff8 = kNB8 * kBuf8Off;
  extern __shared__ __align__(1024) uint8_t arena[];

  const uint32_t lane = lane_id(), warp = threadIdx.y, tid = warp * 32 + lane;
  const uint32_t g = lane >> 2, t = lane & 3;
  const uint32_t G = p.lq_pad / p.period;
  const uint32_t head = blockIdx.x / G;
  const uint32_t g_idx = blockIdx.x % G;
  const uint32_t tb = ZM_REVERSE_GRID ? (gridDim.y - 1 - blockIdx.y) : blockIdx.y;
  const uint32_t tok0 = tb * kCtaQW8;
  if (tok0 >= p.tlen) return;

  const uint32_t ntl_tlen = (p.tlen - tok0 + kWarpQ - 1) / kWarpQ;
  const uint32_t ntl_per = (p.period - tok0) / kWarpQ;
  const uint32_t ntl = min(kWc8, min(ntl_tlen, ntl_per));
  const uint32_t S = (p.base + tok0 + (ntl - 1) * kWarpQ) / kCtaK;
  const uint32_t nvis = S + 1;
  const uint32_t nrec = p.recent < nvis ? p.recent : nvis;

  uint64_t* const full1 = reinterpret_cast<uint64_t*>(arena + kBarOff8);
  uint64_t* const empty1 = full1 + kNB8;
  const uint8_t* const rec = p.rec1 + static_cast<uint64_t>(head) * p.nst * kRec8;
  const auto stage_of = [&](uint32_t i) { return i < nrec ? S - i : i - nrec; };

  if (tid == 0) {
#pragma unroll
    for (uint32_t i = 0; i < kNB8; ++i) {
      mbar_init(&full1[i], 1);
      mbar_init(&empty1[i], ntl * 32);
    }
    fence_proxy_async();
    const uint32_t pre = min(kLead8, nvis);
    for (uint32_t i = 0; i < pre; ++i) {
      mbar_expect_tx(&full1[i], kRec8);
      bulk_g2s(arena + i * kBuf8Off, rec + static_cast<uint64_t>(stage_of(i)) * kRec8, kRec8, &full1[i]);
    }
  }
  __syncthreads();
  if (warp >= ntl) return;

  const bool is_prod = (warp == ntl - 1) && (lane == 0);
  const uint32_t tokw = tok0 + warp * kWarpQ;
  const uint32_t Sw = (p.base + tokw) / kCtaK, offw = (p.base + tokw) % kCtaK;
  const uint64_t qrow_w = static_cast<uint64_t>(head) * p.lq_pad + static_cast<uint64_t>(g_idx) * p.period + tokw;
  const bool row_valid[2] = {tokw + g < p.tlen, tokw + g + 8 < p.tlen};

  float ro[kTilesV][8];
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv)
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) ro[fv][e] = 0.0f;
  float m[2] = {kMaskValue, kMaskValue};
  float dsum[4] = {0.f, 0.f, 0.f, 0.f};

  uint32_t qa[4][4];
  {
    const int8_t* q8 = reinterpret_cast<const int8_t*>(p.q1) + qrow_w * kD;
#pragma unroll
    for (uint32_t kc = 0; kc < 4; ++kc) {
      qa[kc][0] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 4 * t);
      qa[kc][1] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 4 * t);
      qa[kc][2] = *reinterpret_cast<const uint32_t*>(q8 + g * kD + kc * 32 + 16 + 4 * t);
      qa[kc][3] = *reinterpret_cast<const uint32_t*>(q8 + (g + 8) * kD + kc * 32 + 16 + 4 * t);
    }
  }
  const float* qs = reinterpret_cast<const float*>(p.q1s) + qrow_w;
  const float ss[2] = {qs[g], qs[g + 8]};
  const uint32_t k_row = lane % 8 + (lane / 16) * 8, k_col = (lane / 8) % 2;
  const uint32_t arena_u32 = smem_u32(arena);
  const uint32_t v_addr0 = nvfp4_v_swizzle(
      arena_u32 + kV8 + ((lane / 16) * 8 + (lane % 8)) * (kCtaK / 2) + ((lane % 16) / 8) * 16);

  uint32_t b = 0, ph = 0;
  uint32_t bp = kLead8, ph_ep = 1;
  for (uint32_t i = 0; i < nvis; ++i) {
    if (is_prod && i + kLead8 < nvis) {
      const uint32_t next_i = i + kLead8;
      if (next_i >= kNB8) mbar_wait_h(&empty1[bp], ph_ep, ZM_WHINT);
      fence_proxy_async();
      mbar_expect_tx(&full1[bp], kRec8);
      bulk_g2s(arena + bp * kBuf8Off, rec + static_cast<uint64_t>(stage_of(next_i)) * kRec8, kRec8, &full1[bp]);
      if (++bp == kNB8) { bp = 0; ph_ep ^= 1; }
    }
    mbar_wait_h(&full1[b], ph, ZM_WHINT);
    const uint32_t stage = stage_of(i);
    if (stage <= Sw) {
      const uint32_t boff = b * kBuf8Off;
      const uint8_t* buf = arena + boff;
      const uint32_t kbase = arena_u32 + boff;
      int32_t acc[4][8];
#pragma unroll
      for (uint32_t fk = 0; fk < 4; ++fk)
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) acc[fk][e] = 0;
#pragma unroll
      for (uint32_t fk = 0; fk < 4; ++fk) {
        const uint32_t r = fk * 16 + k_row;
#pragma unroll
        for (uint32_t kc = 0; kc < 4; ++kc) {
          uint32_t rk[4];
          ldsm_x4(kbase + (r * 8 + ((kc * 2 + k_col) ^ (r % 8))) * 16, rk);
          mma_s8(qa[kc], rk[0], rk[1], &acc[fk][0]);
          mma_s8(qa[kc], rk[2], rk[3], &acc[fk][4]);
        }
      }
      float scores[8][4];
#pragma unroll
      for (uint32_t x = 0; x < 8; ++x) {
        const float2 w = *reinterpret_cast<const float2*>(buf + kKs8 + tile_nat(x, t) * 4);
        const int32_t* a = &acc[x / 2][(x % 2) * 4];
        scores[x][0] = static_cast<float>(a[0]) * w.x;
        scores[x][1] = static_cast<float>(a[1]) * w.y;
        scores[x][2] = static_cast<float>(a[2]) * w.x;
        scores[x][3] = static_cast<float>(a[3]) * w.y;
      }
      if (stage == Sw) {
        const uint32_t r0 = offw + g;
#pragma unroll
        for (uint32_t tile = 0; tile < 8; ++tile) {
          const uint32_t n0 = tile_nat(tile, t);
          if (n0 > r0) scores[tile][0] = -INFINITY;
          if (n0 + 1 > r0) scores[tile][1] = -INFINITY;
          if (n0 > r0 + 8) scores[tile][2] = -INFINITY;
          if (n0 + 1 > r0 + 8) scores[tile][3] = -INFINITY;
        }
      }
      StageMax smx;
      stage_max(scores, smx);
      const ProbFragment prob = prepare_probability4(scores, smx, ro, m, dsum, ss);
      accumulate_pv4e_dsum(ro, prob, v_addr0 + boff, buf + kVs8, dsum);
    }
    mbar_arrive(&empty1[b]);
    if (++b == kNB8) { b = 0; ph ^= 1; }
  }

  const float u = p.U[head];
  float row_scale[2];
#pragma unroll
  for (uint32_t rh = 0; rh < 2; ++rh) row_scale[rh] = math::ptx_rcp(dsum[rh * 2]) * u;
  OutT* out = reinterpret_cast<OutT*>(p.out) + qrow_w * kD;
#pragma unroll
  for (uint32_t fv = 0; fv < kTilesV; ++fv) {
#pragma unroll
    for (uint32_t h = 0; h < 2; ++h) {
      const uint32_t col = fv * 16 + 8 * h + 2 * t;
#pragma unroll
      for (uint32_t rh = 0; rh < 2; ++rh) {
        if (!row_valid[rh]) continue;
        const uint32_t e = h * 4 + rh * 2;
        store2<OutT>(out + static_cast<uint64_t>(g + rh * 8) * kD + col, ro[fv][e] * row_scale[rh],
                     ro[fv][e + 1] * row_scale[rh]);
      }
    }
  }
}

template <bool kRefine, bool kBand, typename OutT>
void launch(const AttnArgs& a, cudaStream_t stream) {
  using L = Layout<kRefine, kBand>;
  constexpr uint32_t kCtaQW = L::kWc * kWarpQ;
  const uint32_t G = a.lq_pad / a.period;
  const uint32_t n_ctas_per_g = (a.period + kCtaQW - 1) / kCtaQW;
  const dim3 grid(a.heads * G, n_ctas_per_g), block(32, L::kWc);
  void (*fn)(const AttnArgs) = &zm_attn_kernel<kRefine, kBand, OutT>;
  static bool attr_set = false;
  if (!attr_set) {
    cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(L::kArenaBytes));
    attr_set = true;
  }
  fn<<<grid, block, L::kArenaBytes, stream>>>(a);
}

}  // namespace

void launch_attn(const AttnArgs& a, bool refine, bool band, bool out_bf16, cudaStream_t stream) {
  if (out_bf16) {
    if (refine) { if (band) launch<true, true, __nv_bfloat16>(a, stream); else launch<true, false, __nv_bfloat16>(a, stream); }
    else        { if (band) launch<false, true, __nv_bfloat16>(a, stream); else launch<false, false, __nv_bfloat16>(a, stream); }
  } else {
    if (refine) { if (band) launch<true, true, float>(a, stream); else launch<true, false, float>(a, stream); }
    else        { if (band) launch<false, true, float>(a, stream); else launch<false, false, float>(a, stream); }
  }
}

uint32_t rows_per_cta() { return 64u; }
uint32_t cta_warps() { return ZM_WC_REF; }

void launch_k8(const AttnArgs& a, bool out_bf16, cudaStream_t stream) {
#if ZM_WIDE_K8
  constexpr uint32_t kCtaQW8 = ZM_K8_WC * kWarpQ;
  constexpr uint32_t kArena8 = 7u * kBuf8Off + 14u * 8u;
  const uint32_t G = a.lq_pad / a.period;
  const dim3 grid(a.heads * G, (a.period + kCtaQW8 - 1) / kCtaQW8), block(32, ZM_K8_WC);
  if (out_bf16) {
    static bool attr_bf16 = false;
    if (!attr_bf16) {
      cudaFuncSetAttribute(&zm_k8_wide_kernel<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, kArena8);
      attr_bf16 = true;
    }
    zm_k8_wide_kernel<__nv_bfloat16><<<grid, block, kArena8, stream>>>(a);
  } else {
    static bool attr_fp32 = false;
    if (!attr_fp32) {
      cudaFuncSetAttribute(&zm_k8_wide_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, kArena8);
      attr_fp32 = true;
    }
    zm_k8_wide_kernel<float><<<grid, block, kArena8, stream>>>(a);
  }
#else
  const dim3 grid(a.lq_pad / 64, a.heads), block(32, 4);
  if (out_bf16) zm_k8_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(a);
  else zm_k8_kernel<float><<<grid, block, 0, stream>>>(a);
#endif
}

}  // namespace zm

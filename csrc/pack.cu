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

// ZenMargin, packing kernels (NVIDIA Blackwell, sm_120a): fused quantisation and swizzle-packing of the two-limb
// NVFP4 operands and records, and of the operands of the 8-bit-key baseline kernel (K8V4-wide).
//
// Uses native SM120 PTX instructions:
//   - cvt.rn.satfinite.e4m3x2.f32 / cvt.rn.f16x2.e4m3x2 for exact E4M3FN block scales
//   - cvt.rn.satfinite.e2m1x2.f32 / cvt.rn.f16x2.e2m1x2 for exact two-limb NVFP4 residual codes
// Zero host synchronization, zero lookup tables, 100% coalesced 128-bit loads & 64-bit swizzled stores.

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
constexpr float kInvMaxScale = 1.0f / (6.0f * 448.0f);

// Convert non-negative float x to IEEE E4M3FN byte (saturating at 448.0 -> 0x7e).
__device__ __forceinline__ uint8_t enc_e4m3(float x) {
  x = fminf(fmaxf(x, 0.0f), 448.0f);
  uint32_t out = 0;
  asm volatile(
      "{ .reg .b16 tmp;\n"
      "  cvt.rn.satfinite.e4m3x2.f32 tmp, %1, %2;\n"
      "  mov.b32 %0, {tmp, 0}; }\n"
      : "=r"(out)
      : "f"(0.0f), "f"(x));
  return static_cast<uint8_t>(out & 0xffu);
}

// Decode positive E4M3FN byte to exact float32 (every E4M3FN value is exact in FP16).
__device__ __forceinline__ float dec_e4m3(uint8_t b) {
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

// Pack two floats (lo -> bits [3:0], hi -> bits [7:4]) to E2M1x2 byte via SM120 hardware cvt.
__device__ __forceinline__ uint8_t enc_e2m1x2(float lo, float hi) {
  uint32_t out = 0;
  asm volatile(
      "{ .reg .b8 tmp;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 tmp, %1, %2;\n"
      "  mov.b32 %0, {tmp, 0, 0, 0}; }\n"
      : "=r"(out)
      : "f"(hi), "f"(lo));
  return static_cast<uint8_t>(out & 0xffu);
}

// Decode E2M1x2 byte back to two floats (lo from bits [3:0], hi from bits [7:4]).
__device__ __forceinline__ void dec_e2m1x2(uint8_t byte, float& lo, float& hi) {
  uint32_t in = static_cast<uint32_t>(byte);
  uint32_t h2 = 0;
  asm volatile(
      "{ .reg .b8 b0;\n"
      "  mov.b32 {b0, _, _, _}, %1;\n"
      "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
      : "=r"(h2)
      : "r"(in));
  __half2 hh = *reinterpret_cast<__half2*>(&h2);
  lo = __half2float(__low2half(hh));
  hi = __half2float(__high2half(hh));
}

// Quantize 16 floats into one NVFP4 block (8 bytes packed uint64 + E4M3 scale byte) and optionally update residual.
template <bool kWriteResidual>
__device__ __forceinline__ void quant16_block(float (&v)[16], float g, float inv_6g, uint64_t& packed_out, uint8_t& scale_out) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
  uint8_t sb = enc_e4m3(amax * inv_6g);
  scale_out = sb;
  float dq = dec_e4m3(sb) * g;
  float inv_dq = (dq > 0.0f) ? (1.0f / dq) : 0.0f;
  uint8_t bytes[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float a = v[2 * i] * inv_dq;
    float b = v[2 * i + 1] * inv_dq;
    uint8_t c = enc_e2m1x2(a, b);
    bytes[i] = c;
    if constexpr (kWriteResidual) {
      float da, db;
      dec_e2m1x2(c, da, db);
      v[2 * i] -= da * dq;
      v[2 * i + 1] -= db * dq;
    }
  }
  packed_out = *reinterpret_cast<const uint64_t*>(bytes);
}

// Quantize 16 floats into TWO limbs sharing tensor scale g.
__device__ __forceinline__ void quant16_two_limbs(float (&v)[16], float g, float inv_6g,
                                                  uint64_t& c1, uint8_t& s1, uint64_t& c2, uint8_t& s2) {
  quant16_block<true>(v, g, inv_6g, c1, s1);
  quant16_block<false>(v, g, inv_6g, c2, s2);
}

// Load 16 elements of type T (bf16 or float) into float[16] using 128-bit vectorized loads.
template <typename T>
__device__ __forceinline__ void load16(const T* ptr, float (&v)[16]);

template <>
__device__ __forceinline__ void load16<__nv_bfloat16>(const __nv_bfloat16* ptr, float (&v)[16]) {
  uint4 a = *reinterpret_cast<const uint4*>(ptr);
  uint4 b = *reinterpret_cast<const uint4*>(ptr + 8);
  const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float2 f0 = __bfloat1622float2(ha[i]);
    v[2 * i] = f0.x;
    v[2 * i + 1] = f0.y;
    float2 f1 = __bfloat1622float2(hb[i]);
    v[8 + 2 * i] = f1.x;
    v[8 + 2 * i + 1] = f1.y;
  }
}

template <>
__device__ __forceinline__ void load16<float>(const float* ptr, float (&v)[16]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 f = *reinterpret_cast<const float4*>(ptr + 4 * i);
    v[4 * i + 0] = f.x;
    v[4 * i + 1] = f.y;
    v[4 * i + 2] = f.z;
    v[4 * i + 3] = f.w;
  }
}

// Natural-to-record-row involution for 64-key stages (matches zen_margin/reference.py _NATN).
__device__ __forceinline__ int natn64(int r) {
  int l = r & 31;
  return (r & ~31) + ((l >> 3) << 1) + (((l & 7) >> 1) << 3) + (l & 1);
}

// Atomic max for non-negative float32 (IEEE bit order matches value order for x >= 0).
__device__ __forceinline__ void atomicMaxNonNeg(float* addr, float val) {
  atomicMax(reinterpret_cast<uint32_t*>(addr), __float_as_uint(val));
}

// In-register + warp-shuffle 128-point Randomized Fast Walsh-Hadamard Transform (FWHT).
// 8 adjacent lanes (blk = 0..7) hold 16 elements each of one 128-dim vector.
// Matches x @ ((H_128 * sign[:, None]) / sqrt(128)) with zero shared memory and zero extra HBM traffic.
__device__ __forceinline__ void fwht128_in_warp(float (&v)[16], int blk, uint64_t had_lo, uint64_t had_hi) {
  constexpr float kInvSqrt128 = 0.08838834764831844f;  // 1 / sqrt(128)
  uint32_t sbits = (blk < 4) ? static_cast<uint32_t>(had_lo >> (blk * 16))
                             : static_cast<uint32_t>(had_hi >> ((blk - 4) * 16));
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float s = ((sbits >> i) & 1u) ? -kInvSqrt128 : kInvSqrt128;
    v[i] *= s;
  }
  // Local 16-point FWHT in registers (4 butterfly stages: strides 1, 2, 4, 8)
#pragma unroll
  for (int i = 0; i < 16; i += 2) { float a = v[i], b = v[i + 1]; v[i] = a + b; v[i + 1] = a - b; }
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    float a0 = v[i], b0 = v[i + 2]; v[i] = a0 + b0; v[i + 2] = a0 - b0;
    float a1 = v[i + 1], b1 = v[i + 3]; v[i + 1] = a1 + b1; v[i + 3] = a1 - b1;
  }
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
#pragma unroll
    for (int j = 0; j < 4; ++j) { float a = v[i + j], b = v[i + j + 4]; v[i + j] = a + b; v[i + j + 4] = a - b; }
  }
#pragma unroll
  for (int j = 0; j < 8; ++j) { float a = v[j], b = v[j + 8]; v[j] = a + b; v[j + 8] = a - b; }

  // Cross-lane 8-point FWHT across the 8 lanes blk = 0..7 (3 butterfly stages: lane strides 1, 2, 4).
  // Use exact 8-lane row mask so divergent rows in the same warp (when T % 4 != 0) never deadlock.
  const uint32_t row_mask = 0xffu << (threadIdx.x & 24);
#pragma unroll
  for (int ls = 1; ls <= 4; ls <<= 1) {
    const bool hi_half = (blk & ls) != 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float p = __shfl_xor_sync(row_mask, v[i], ls);
      v[i] = hi_half ? (p - v[i]) : (v[i] + p);
    }
  }
}

// Subtract optional per-head key mean mu_k [H, 128] (16 floats for block blk).
__device__ __forceinline__ void sub_mu16(float (&v)[16], const float* mu_k, int h, int blk) {
  if (mu_k != nullptr) {
    const float* mp = mu_k + static_cast<int64_t>(h) * 128 + blk * 16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float4 m = *reinterpret_cast<const float4*>(mp + 4 * i);
      v[4 * i + 0] -= m.x; v[4 * i + 1] -= m.y; v[4 * i + 2] -= m.z; v[4 * i + 3] -= m.w;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 1: Per-head global amax reduction -> gq, gk, gv, ss, U (zero host sync)
// Supports fused optional mu_k subtraction and fused in-register 128-pt FWHT.
// ---------------------------------------------------------------------------
template <typename T, bool kHad>
__global__ void head_amax_rows_kernel(const T* __restrict__ ptr, const float* __restrict__ mu_k,
                                      float* __restrict__ out_amax, int64_t rows_per_head,
                                      uint64_t had_lo, uint64_t had_hi) {
  // 8 lanes = 1 row (16 elems/lane); 256 threads = 32 rows/step.
  const int h = blockIdx.y;
  const int blk = threadIdx.x & 7;
  const int64_t row_base = static_cast<int64_t>(h) * rows_per_head;
  const int64_t stride_rows = static_cast<int64_t>(gridDim.x) * 32;
  float mx = 0.0f;

  for (int64_t r = static_cast<int64_t>(blockIdx.x) * 32 + (threadIdx.x >> 3); r < rows_per_head; r += stride_rows) {
    float v[16];
    load16<T>(ptr + (row_base + r) * 128 + blk * 16, v);
    sub_mu16(v, mu_k, h, blk);
    if constexpr (kHad) fwht128_in_warp(v, blk, had_lo, had_hi);
#pragma unroll
    for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(v[i]));
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) atomicMaxNonNeg(out_amax + h, v);
  }
}
template <typename T>
__global__ void head_amax_kernel(const T* __restrict__ ptr, float* __restrict__ out_amax, int64_t elems_per_head) {
  const int h = blockIdx.y;
  const int64_t base = static_cast<int64_t>(h) * elems_per_head;
  const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
  float mx = 0.0f;

  if constexpr (sizeof(T) == 2) {
    // Vectorized 8x bf16 (uint4) per step; elems_per_head is always a multiple of 128.
    const int64_t nvec = elems_per_head >> 3;
    const uint4* vptr = reinterpret_cast<const uint4*>(ptr + base);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride) {
      uint4 u = vptr[i];
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(h2[k]);
        mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
      }
    }
  } else {
    const int64_t nvec = elems_per_head >> 2;
    const float4* vptr = reinterpret_cast<const float4*>(ptr + base);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < nvec; i += stride) {
      float4 f = vptr[i];
      mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
    }
  }

  // Warp reduce
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
  __shared__ float smem[8];
  const int lane = threadIdx.x & 31;
  const int wid = threadIdx.x >> 5;
  if (lane == 0) smem[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    if (lane == 0) atomicMaxNonNeg(out_amax + h, v);
  }
}

__global__ void finalize_scales_kernel(float* __restrict__ gq, float* __restrict__ gk, float* __restrict__ gv,
                                       float* __restrict__ ss, float sm_scale, int H) {
  int h = threadIdx.x;
  if (h < H) {
    float qg = fmaxf(gq[h] * kInvMaxScale, 1e-30f);
    float kg = fmaxf(gk[h] * kInvMaxScale, 1e-30f);
    float vg = fmaxf(gv[h] * kInvMaxScale, 1e-30f);
    gq[h] = qg;
    gk[h] = kg;
    gv[h] = vg;
    ss[h] = sm_scale * kLog2E * qg * kg;
  }
}

__global__ void finalize_v_scale_kernel(float* __restrict__ gv, int H) {
  int h = threadIdx.x;
  if (h < H) gv[h] = fmaxf(gv[h] * kInvMaxScale, 1e-30f);
}

// ---------------------------------------------------------------------------
// Kernel 2: Pack Q [H, G, T, 128] -> q1, q1s, q2, q2s (+ qx, qxs if kBand)
// 1 thread = 1 block of 16 channels; 8 threads = 1 row; 256 threads = 32 rows.
// ---------------------------------------------------------------------------
template <typename T, bool kBand, bool kHad>
__global__ void pack_q_kernel(const T* __restrict__ Q, const float* __restrict__ gq_arr,
                              uint8_t* __restrict__ q1, uint8_t* __restrict__ q1s,
                              uint8_t* __restrict__ q2, uint8_t* __restrict__ q2s,
                              uint8_t* __restrict__ qx, uint8_t* __restrict__ qxs,
                              int H, int G, int T_len, int Tp, uint64_t had_lo, uint64_t had_hi) {
  const int h = blockIdx.y;
  const int rows_per_head = G * Tp;
  const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
  const int blk = threadIdx.x & 7;
  if (row >= rows_per_head) return;

  const int g = row / Tp;
  const int t = row - g * Tp;
  const int64_t out_row = static_cast<int64_t>(h) * rows_per_head + row;

  uint64_t c1 = 0, c2 = 0;
  uint8_t s1 = 0, s2 = 0;
  if (t < T_len) {
    float gv = gq_arr[h];
    float inv_6g = 1.0f / (6.0f * gv);
    const int64_t in_off = ((static_cast<int64_t>(h) * G + g) * T_len + t) * 128 + blk * 16;
    float v[16];
    load16<T>(Q + in_off, v);
    if constexpr (kHad) fwht128_in_warp(v, blk, had_lo, had_hi);
    quant16_two_limbs(v, gv, inv_6g, c1, s1, c2, s2);
  }

  *reinterpret_cast<uint64_t*>(q1 + out_row * 64 + blk * 8) = c1;
  *reinterpret_cast<uint64_t*>(q2 + out_row * 64 + blk * 8) = c2;
  q1s[out_row * 8 + blk] = s1;
  q2s[out_row * 8 + blk] = s2;

  if constexpr (kBand) {
    if (blk == 7) {
      uint64_t* qx64 = reinterpret_cast<uint64_t*>(qx + out_row * 32);
      qx64[0] = 0ull;
      qx64[1] = c2;
      qx64[2] = c1;
      qx64[3] = c2;
      uint32_t qs4 = (static_cast<uint32_t>(s2) << 8) | (static_cast<uint32_t>(s1) << 16) | (static_cast<uint32_t>(s2) << 24);
      *reinterpret_cast<uint32_t*>(qxs + out_row * 4) = qs4;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Pack K [H, T, 128] -> rec1 & rec2 (K tile, K scales, + kx/kxs4 if kBand)
// Grid: (nst, H), Block: 512 threads (64 record rows x 8 blocks).
// ---------------------------------------------------------------------------
template <typename T, bool kBand, bool kHad>
__global__ void pack_k_kernel(const T* __restrict__ K, const float* __restrict__ mu_k,
                              const float* __restrict__ gk_arr,
                              uint8_t* __restrict__ rec1, uint8_t* __restrict__ rec2,
                              int H, int T_len, int nst, uint64_t had_lo, uint64_t had_hi) {
  const int st = blockIdx.x;
  const int h = blockIdx.y;
  const int r = threadIdx.x >> 3;    // 0..63 record row
  const int blk = threadIdx.x & 7;   // 0..7
  const int n = natn64(r);
  const int t = st * 64 + n;

  uint64_t c1 = 0, c2 = 0;
  uint8_t s1 = 0, s2 = 0;
  if (t < T_len) {
    float gv = gk_arr[h];
    float inv_6g = 1.0f / (6.0f * gv);
    const int64_t in_off = (static_cast<int64_t>(h) * T_len + t) * 128 + blk * 16;
    float v[16];
    load16<T>(K + in_off, v);
    sub_mu16(v, mu_k, h, blk);
    if constexpr (kHad) fwht128_in_warp(v, blk, had_lo, had_hi);
    quant16_two_limbs(v, gv, inv_6g, c1, s1, c2, s2);
  }

  constexpr int64_t kStride1 = kBand ? kRecBand : kRec;
  uint8_t* r1 = rec1 + (static_cast<int64_t>(h) * nst + st) * kStride1;
  uint8_t* r2 = rec2 + (static_cast<int64_t>(h) * nst + st) * kRec;

  const int k_off = (((r * 4 + (blk >> 1)) ^ (r & 7)) * 16) + ((blk & 1) * 8);
  *reinterpret_cast<uint64_t*>(r1 + k_off) = c1;
  *reinterpret_cast<uint64_t*>(r2 + k_off) = c2;
  r1[8192 + r * 8 + blk] = s1;
  r2[8192 + r * 8 + blk] = s2;

  if constexpr (kBand) {
    // blk 6 and blk 7 are adjacent lanes in the same warp.
    uint32_t s1_prev = __shfl_up_sync(0xffffffffu, static_cast<uint32_t>(s1), 1);
    if (blk == 7) {
      uint64_t* kx64 = reinterpret_cast<uint64_t*>(r1 + 9216 + r * 16);
      kx64[0] = c2;
      kx64[1] = c2;
      const int tp = r >> 4;
      const int tile = (r >> 3) & 1;
      const int grp = r & 7;
      const int sb4_off = ((tp * 8 + grp) * 2 + tile) * 4;
      uint32_t sb4 = (s1_prev & 0xffu) | (static_cast<uint32_t>(s1) << 8) |
                     (static_cast<uint32_t>(s2) << 16) | (static_cast<uint32_t>(s2) << 24);
      *reinterpret_cast<uint32_t*>(r1 + 10240 + sb4_off) = sb4;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 4: Pack V [H, T, 128] -> V tile + V scales inside rec1 (& rec2 if kTwoLimb)
// Grid: (nst, H), Block: 512 threads (128 channels x 4 key-groups of 16).
// Uses padded SMEM [64][136] for conflict-free 64x128 transpose.
// ---------------------------------------------------------------------------
template <typename T, bool kTwoLimb>
__global__ void pack_v_kernel(const T* __restrict__ V, const float* __restrict__ gv_arr,
                              uint8_t* __restrict__ rec1, uint8_t* __restrict__ rec2,
                              int H, int T_len, int nst,
                              int64_t rec1_stride, int v_byte_off, int v_scale_off) {
  __shared__ float smem[64][136];
  const int st = blockIdx.x;
  const int h = blockIdx.y;

  // Phase 1: 512 threads load 64 keys x 128 channels (16 elems/thread = 8 rows per 64 threads)
  // Thread tid -> row = tid >> 3 (0..63), blk = tid & 7 (0..7 -> 16 channels)
  const int ld_row = threadIdx.x >> 3;
  const int ld_blk = threadIdx.x & 7;
  const int t = st * 64 + ld_row;
  float tmp[16];
  if (t < T_len) {
    load16<T>(V + (static_cast<int64_t>(h) * T_len + t) * 128 + ld_blk * 16, tmp);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) tmp[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) smem[ld_row][ld_blk * 16 + i] = tmp[i];
  __syncthreads();

  // Phase 2: Thread tid -> ch = tid >> 2 (0..127), grp = tid & 3 (0..3)
  const int ch = threadIdx.x >> 2;
  const int grp = threadIdx.x & 3;
  float v[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] = smem[grp * 16 + k][ch];

  float gv = gv_arr[h];
  float inv_6g = 1.0f / (6.0f * gv);
  uint64_t c1 = 0, c2 = 0;
  uint8_t s1 = 0, s2 = 0;
  if constexpr (kTwoLimb) {
    quant16_two_limbs(v, gv, inv_6g, c1, s1, c2, s2);
  } else {
    quant16_block<false>(v, gv, inv_6g, c1, s1);
  }

  uint8_t* r1 = rec1 + (static_cast<int64_t>(h) * nst + st) * rec1_stride;
  const int v_off = (((ch * 2 + (grp >> 1)) ^ ((ch & 7) >> 2)) * 16) + ((grp & 1) * 8);
  const int vs_off = ((((ch >> 4) * 8 + (ch & 7)) * 2 + ((ch >> 3) & 1)) * 4) + grp;
  *reinterpret_cast<uint64_t*>(r1 + v_byte_off + v_off) = c1;
  r1[v_scale_off + vs_off] = s1;

  if constexpr (kTwoLimb) {
    uint8_t* r2 = rec2 + (static_cast<int64_t>(h) * nst + st) * kRec;
    *reinterpret_cast<uint64_t*>(r2 + 4096 + v_off) = c2;
    r2[8704 + vs_off] = s2;
  }
}

// ---------------------------------------------------------------------------
// Kernel 4b: Incremental static-scale KV chunk packer (64-token flush into preallocated rec1/rec2)
// Writes stages [stage_off .. stage_off + nst_chunk - 1] in-place with zero history re-pack.
// ---------------------------------------------------------------------------
template <typename T, bool kHad>
__global__ void pack_k_chunk_kernel(const T* __restrict__ K, const float* __restrict__ mu_k,
                                    const float* __restrict__ gk_arr,
                                    uint8_t* __restrict__ rec1, uint8_t* __restrict__ rec2,
                                    int H, int T_chunk, int nst_cap, int stage_off,
                                    uint64_t had_lo, uint64_t had_hi) {
  const int st = blockIdx.x;
  const int h = blockIdx.y;
  const int r = threadIdx.x >> 3;
  const int blk = threadIdx.x & 7;
  const int n = natn64(r);
  const int t = st * 64 + n;

  uint64_t c1 = 0, c2 = 0;
  uint8_t s1 = 0, s2 = 0;
  if (t < T_chunk) {
    float gv = gk_arr[h];
    float inv_6g = 1.0f / (6.0f * gv);
    const int64_t in_off = (static_cast<int64_t>(h) * T_chunk + t) * 128 + blk * 16;
    float v[16];
    load16<T>(K + in_off, v);
    sub_mu16(v, mu_k, h, blk);
    if constexpr (kHad) fwht128_in_warp(v, blk, had_lo, had_hi);
    quant16_two_limbs(v, gv, inv_6g, c1, s1, c2, s2);
  }

  const int64_t dst_stage = static_cast<int64_t>(h) * nst_cap + (stage_off + st);
  uint8_t* r1 = rec1 + dst_stage * kRec;
  uint8_t* r2 = rec2 + dst_stage * kRec;
  const int k_off = (((r * 4 + (blk >> 1)) ^ (r & 7)) * 16) + ((blk & 1) * 8);
  *reinterpret_cast<uint64_t*>(r1 + k_off) = c1;
  *reinterpret_cast<uint64_t*>(r2 + k_off) = c2;
  r1[8192 + r * 8 + blk] = s1;
  r2[8192 + r * 8 + blk] = s2;
}

template <typename T>
__global__ void pack_v_chunk_kernel(const T* __restrict__ V, const float* __restrict__ gv_arr,
                                    uint8_t* __restrict__ rec1, uint8_t* __restrict__ rec2,
                                    int H, int T_chunk, int nst_cap, int stage_off) {
  __shared__ float smem[64][136];
  const int st = blockIdx.x;
  const int h = blockIdx.y;

  const int ld_row = threadIdx.x >> 3;
  const int ld_blk = threadIdx.x & 7;
  const int t = st * 64 + ld_row;
  float tmp[16];
  if (t < T_chunk) {
    load16<T>(V + (static_cast<int64_t>(h) * T_chunk + t) * 128 + ld_blk * 16, tmp);
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) tmp[i] = 0.0f;
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) smem[ld_row][ld_blk * 16 + i] = tmp[i];
  __syncthreads();

  const int ch = threadIdx.x >> 2;
  const int grp = threadIdx.x & 3;
  float v[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) v[k] = smem[grp * 16 + k][ch];

  float gv = gv_arr[h];
  float inv_6g = 1.0f / (6.0f * gv);
  uint64_t c1 = 0, c2 = 0;
  uint8_t s1 = 0, s2 = 0;
  quant16_two_limbs(v, gv, inv_6g, c1, s1, c2, s2);

  const int64_t dst_stage = static_cast<int64_t>(h) * nst_cap + (stage_off + st);
  uint8_t* r1 = rec1 + dst_stage * kRec;
  uint8_t* r2 = rec2 + dst_stage * kRec;
  const int v_off = (((ch * 2 + (grp >> 1)) ^ ((ch & 7) >> 2)) * 16) + ((grp & 1) * 8);
  const int vs_off = ((((ch >> 4) * 8 + (ch & 7)) * 2 + ((ch >> 3) & 1)) * 4) + grp;
  *reinterpret_cast<uint64_t*>(r1 + 4096 + v_off) = c1;
  r1[8704 + vs_off] = s1;
  *reinterpret_cast<uint64_t*>(r2 + 4096 + v_off) = c2;
  r2[8704 + vs_off] = s2;
}

template <typename T>
void launch_pack_kv_chunk_impl(const PackKVChunkArgs& a, bool hadamard, cudaStream_t stream) {
  const int nst_chunk = (a.tlen + 63) / 64;
  if (nst_chunk <= 0) return;
  const dim3 kv_grid(nst_chunk, a.heads);
  if (hadamard) {
    pack_k_chunk_kernel<T, true><<<kv_grid, 512, 0, stream>>>(
        reinterpret_cast<const T*>(a.K), a.mu_k, a.gk, a.rec1, a.rec2,
        a.heads, a.tlen, a.nst_cap, a.stage_off, a.had_lo, a.had_hi);
  } else {
    pack_k_chunk_kernel<T, false><<<kv_grid, 512, 0, stream>>>(
        reinterpret_cast<const T*>(a.K), a.mu_k, a.gk, a.rec1, a.rec2,
        a.heads, a.tlen, a.nst_cap, a.stage_off, 0ull, 0ull);
  }
  pack_v_chunk_kernel<T><<<kv_grid, 512, 0, stream>>>(
      reinterpret_cast<const T*>(a.V), a.gv, a.rec1, a.rec2,
      a.heads, a.tlen, a.nst_cap, a.stage_off);
}

// ---------------------------------------------------------------------------
// Kernel 5: Fused K8V4-wide operand packing (pack_k8)
// ---------------------------------------------------------------------------
template <typename T>
__global__ void pack_k8_q_kernel(const T* __restrict__ Q, int8_t* __restrict__ q8, float* __restrict__ q8s,
                                 float sm_log2e, int H, int G, int T_len, int Tp) {
  // 8 threads = 1 row (16 elements per thread), reduced over the 8 threads of the row.
  const int h = blockIdx.y;
  const int rows_per_head = G * Tp;
  const int row = blockIdx.x * 32 + (threadIdx.x >> 3);
  const int blk = threadIdx.x & 7;
  if (row >= rows_per_head) return;

  const int g = row / Tp;
  const int t = row - g * Tp;
  const int64_t out_row = static_cast<int64_t>(h) * rows_per_head + row;

  float v[16];
  float mx = 0.0f;
  if (t < T_len) {
    load16<T>(Q + ((static_cast<int64_t>(h) * G + g) * T_len + t) * 128 + blk * 16, v);
#pragma unroll
    for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(v[i]));
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
  }
  // Reduce across 8 lanes of the same row (xor 4, 2, 1)
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  float qs = fmaxf(mx, 1e-30f) / 127.0f;
  float inv_qs = 1.0f / qs;

  int8_t out16[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float r = rintf(v[i] * inv_qs);
    r = fminf(fmaxf(r, -127.0f), 127.0f);
    out16[i] = static_cast<int8_t>(static_cast<int>(r));
  }
  *reinterpret_cast<uint4*>(q8 + out_row * 128 + blk * 16) = *reinterpret_cast<const uint4*>(out16);
  if (blk == 0) q8s[out_row] = qs * sm_log2e;
}

template <typename T>
__global__ void pack_k8_k_kernel(const T* __restrict__ K, const float* __restrict__ mu_k,
                                 uint8_t* __restrict__ rec8, int H, int T_len, int nst) {
  // Grid: (nst, H), Block: 512 threads (64 record rows x 8 u-blocks of 16 bytes)
  const int st = blockIdx.x;
  const int h = blockIdx.y;
  const int r = threadIdx.x >> 3;   // 0..63
  const int u = threadIdx.x & 7;    // 0..7
  const int x = r >> 3;
  const int tt = (r & 7) >> 1;
  const int j = r & 1;
  const int n = 32 * (x >> 2) + 4 * ((x >> 1) & 1) + 2 * (x & 1) + 8 * tt + j;
  const int t = st * 64 + n;

  float v[16];
  float mx = 0.0f;
  if (t < T_len) {
    load16<T>(K + (static_cast<int64_t>(h) * T_len + t) * 128 + u * 16, v);
    sub_mu16(v, mu_k, h, u);
#pragma unroll
    for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(v[i]));
  } else {
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = 0.0f;
  }
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
  float ks = fmaxf(mx, 1e-30f) / 127.0f;
  float inv_ks = 1.0f / ks;

  int8_t out16[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float rv = rintf(v[i] * inv_ks);
    rv = fminf(fmaxf(rv, -127.0f), 127.0f);
    out16[i] = static_cast<int8_t>(static_cast<int>(rv));
  }

  uint8_t* dst = rec8 + (static_cast<int64_t>(h) * nst + st) * kRecK8;
  const int k_off = (r * 8 + (u ^ (r & 7))) * 16;
  *reinterpret_cast<uint4*>(dst + k_off) = *reinterpret_cast<const uint4*>(out16);
  if (u == 0) {
    reinterpret_cast<float*>(dst + 12800)[n] = ks;
  }
}

template <typename T, bool kBand, bool kHad>
void launch_pack_dispatch(const PackArgs& a, cudaStream_t stream) {
  const int H = a.heads;
  const int G = a.groups;
  const int T_len = a.tlen;
  const int Tp = a.tp;
  const int nst = Tp / 64;

  cudaMemsetAsync(a.gq, 0, sizeof(float) * H, stream);
  cudaMemsetAsync(a.gk, 0, sizeof(float) * H, stream);
  cudaMemsetAsync(a.gv, 0, sizeof(float) * H, stream);

  const int64_t q_rows = static_cast<int64_t>(G) * T_len;
  const int64_t k_rows = static_cast<int64_t>(T_len);
  const int64_t kv_elems = k_rows * 128;
  const int q_blks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, q_rows / 64)));
  const int k_blks = static_cast<int>(std::min<int64_t>(128, std::max<int64_t>(1, k_rows / 64)));
  const int v_blks = static_cast<int>(std::min<int64_t>(128, std::max<int64_t>(1, kv_elems / 2048)));

  if constexpr (kHad) {
    head_amax_rows_kernel<T, true><<<dim3(q_blks, H), 256, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), nullptr, a.gq, q_rows, a.had_lo, a.had_hi);
    head_amax_rows_kernel<T, true><<<dim3(k_blks, H), 256, 0, stream>>>(
        reinterpret_cast<const T*>(a.K), a.mu_k, a.gk, k_rows, a.had_lo, a.had_hi);
  } else {
    head_amax_kernel<T><<<dim3(q_blks, H), 256, 0, stream>>>(reinterpret_cast<const T*>(a.q), a.gq, q_rows * 128);
    if (a.mu_k != nullptr) {
      head_amax_rows_kernel<T, false><<<dim3(k_blks, H), 256, 0, stream>>>(
          reinterpret_cast<const T*>(a.K), a.mu_k, a.gk, k_rows, 0ull, 0ull);
    } else {
      head_amax_kernel<T><<<dim3(v_blks, H), 256, 0, stream>>>(reinterpret_cast<const T*>(a.K), a.gk, kv_elems);
    }
  }
  head_amax_kernel<T><<<dim3(v_blks, H), 256, 0, stream>>>(reinterpret_cast<const T*>(a.V), a.gv, kv_elems);
  finalize_scales_kernel<<<1, ((H + 31) & ~31), 0, stream>>>(a.gq, a.gk, a.gv, a.ss, a.sm_scale, H);

  const int rows_per_head = G * Tp;
  const dim3 q_grid((rows_per_head + 31) / 32, H);
  const dim3 kv_grid(nst, H);
  const int64_t r1_stride = kBand ? kRecBand : kRec;

  pack_q_kernel<T, kBand, kHad><<<q_grid, 256, 0, stream>>>(
      reinterpret_cast<const T*>(a.q), a.gq, a.q1, a.q1s, a.q2, a.q2s,
      a.qx, a.qxs, H, G, T_len, Tp, a.had_lo, a.had_hi);
  pack_k_kernel<T, kBand, kHad><<<kv_grid, 512, 0, stream>>>(
      reinterpret_cast<const T*>(a.K), a.mu_k, a.gk, a.rec1, a.rec2, H, T_len, nst, a.had_lo, a.had_hi);
  pack_v_kernel<T, true><<<kv_grid, 512, 0, stream>>>(
      reinterpret_cast<const T*>(a.V), a.gv, a.rec1, a.rec2, H, T_len, nst, r1_stride, 4096, 8704);
}

template <typename T>
void launch_pack_impl(const PackArgs& a, bool band, bool hadamard, cudaStream_t stream) {
  if (band && hadamard) launch_pack_dispatch<T, true, true>(a, stream);
  else if (band) launch_pack_dispatch<T, true, false>(a, stream);
  else if (hadamard) launch_pack_dispatch<T, false, true>(a, stream);
  else launch_pack_dispatch<T, false, false>(a, stream);
}

template <typename T>
void launch_pack_k8_impl(const PackK8Args& a, cudaStream_t stream) {
  const int H = a.heads;
  const int G = a.groups;
  const int T_len = a.tlen;
  const int Tp = a.tp;
  const int nst = Tp / 64;

  cudaMemsetAsync(a.U, 0, sizeof(float) * H, stream);
  const int64_t kv_elems = static_cast<int64_t>(T_len) * 128;
  const int kv_blks = static_cast<int>(std::min<int64_t>(128, std::max<int64_t>(1, (kv_elems / 2048))));
  head_amax_kernel<T><<<dim3(kv_blks, H), 256, 0, stream>>>(reinterpret_cast<const T*>(a.V), a.U, kv_elems);
  finalize_v_scale_kernel<<<1, ((H + 31) & ~31), 0, stream>>>(a.U, H);

  const int rows_per_head = G * Tp;
  const dim3 q_grid((rows_per_head + 31) / 32, H);
  const dim3 kv_grid(nst, H);
  pack_k8_q_kernel<T><<<q_grid, 256, 0, stream>>>(reinterpret_cast<const T*>(a.q), a.q8, a.q8s,
                                                  a.sm_scale * kLog2E, H, G, T_len, Tp);
  pack_k8_k_kernel<T><<<kv_grid, 512, 0, stream>>>(reinterpret_cast<const T*>(a.K), a.mu_k, a.rec8, H, T_len, nst);
  pack_v_kernel<T, false><<<kv_grid, 512, 0, stream>>>(reinterpret_cast<const T*>(a.V), a.U, a.rec8, nullptr,
                                                       H, T_len, nst, kRecK8, 8192, 12288);
}

}  // namespace

void launch_pack(const PackArgs& a, bool band, bool hadamard, bool is_bf16, cudaStream_t stream) {
  if (is_bf16) launch_pack_impl<__nv_bfloat16>(a, band, hadamard, stream);
  else launch_pack_impl<float>(a, band, hadamard, stream);
}

// ---------------------------------------------------------------------------
// Append tokens to a paged cache in place: one CTA per (job, head), 128 threads.
// A job is one 16-token group of one page: jobs[j] = {page, grp, gpos, P, end, in0}:
//   page   page id;  grp  group 0..3 inside the page;  gpos  position of the group's first token
//   P      first new position of the request;  end  one past its last position
//   in0    row of the request's token P in K, V [N, H, 128]
// K rows of new tokens are encoded on their own (a key's codes depend on that key only). The group's
// V block is re-quantised from the tokens already stored (decoded from both limbs) plus the new
// ones, padding with zeros. The job that holds `end` also zeroes the K scales of the page's rows past
// `end` and the V scales of later groups, so reused page bytes never decode to NaN.
// ---------------------------------------------------------------------------
__device__ __forceinline__ int inv_natn64(int n) {
  const int l = n & 31;
  return (n & ~31) | (((l >> 1) & 3) << 3) | (((l >> 3) & 3) << 1) | (l & 1);
}

__device__ __forceinline__ int v_code_off(int ch, int grp) {
  return (((ch * 2 + (grp >> 1)) ^ ((ch & 7) >> 2)) * 16) + ((grp & 1) * 8);
}

__device__ __forceinline__ int v_scale_off(int ch, int grp) {
  return ((((ch >> 4) * 8 + (ch & 7)) * 2 + ((ch >> 3) & 1)) * 4) + grp;
}

template <typename T, bool kHad>
__global__ void append_kv_kernel(const T* __restrict__ K, const T* __restrict__ V, const int* __restrict__ jobs,
                                 const float* __restrict__ mu_k, const float* __restrict__ gk_arr,
                                 const float* __restrict__ gv_arr, uint8_t* __restrict__ rec1,
                                 uint8_t* __restrict__ rec2, int H, uint64_t had_lo, uint64_t had_hi) {
  const int h = blockIdx.y;
  const int* jb = jobs + blockIdx.x * 6;
  const int page = jb[0], grp = jb[1], gpos = jb[2], P = jb[3], end = jb[4], in0 = jb[5];
  if (page < 0) return;
  uint8_t* r1 = rec1 + (static_cast<int64_t>(page) * H + h) * kRec;
  uint8_t* r2 = rec2 + (static_cast<int64_t>(page) * H + h) * kRec;
  const int tid = threadIdx.x;

  // K: thread (token k of the group, 16-channel block blk); the 8 lanes of a token stay together
  {
    const int k = tid >> 3, blk = tid & 7;
    const int pos = gpos + k;
    if (pos >= P && pos < end) {
      const float g = gk_arr[h];
      float v[16];
      load16<T>(K + (static_cast<int64_t>(in0 + pos - P) * H + h) * 128 + blk * 16, v);
      sub_mu16(v, mu_k, h, blk);
      if constexpr (kHad) fwht128_in_warp(v, blk, had_lo, had_hi);
      uint64_t c1, c2;
      uint8_t s1, s2;
      quant16_two_limbs(v, g, 1.0f / (6.0f * g), c1, s1, c2, s2);
      const int r = inv_natn64(pos & 63);
      const int k_off = (((r * 4 + (blk >> 1)) ^ (r & 7)) * 16) + ((blk & 1) * 8);
      *reinterpret_cast<uint64_t*>(r1 + k_off) = c1;
      *reinterpret_cast<uint64_t*>(r2 + k_off) = c2;
      r1[8192 + r * 8 + blk] = s1;
      r2[8192 + r * 8 + blk] = s2;
    }
  }

  // V: thread = channel; re-quantise the group's 16 tokens
  {
    const int ch = tid;
    const float g = gv_arr[h];
    const int co = v_code_off(ch, grp), so = v_scale_off(ch, grp);
    float v[16];
    if (gpos < P) {   // the group holds stored tokens: decode both limbs
      const uint64_t c1 = *reinterpret_cast<const uint64_t*>(r1 + 4096 + co);
      const uint64_t c2 = *reinterpret_cast<const uint64_t*>(r2 + 4096 + co);
      const float d1 = dec_e4m3(r1[8704 + so]) * g, d2 = dec_e4m3(r2[8704 + so]) * g;
      const uint8_t* b1 = reinterpret_cast<const uint8_t*>(&c1);
      const uint8_t* b2 = reinterpret_cast<const uint8_t*>(&c2);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float a1, h1, a2, h2;
        dec_e2m1x2(b1[i], a1, h1);
        dec_e2m1x2(b2[i], a2, h2);
        v[2 * i] = a1 * d1 + a2 * d2;
        v[2 * i + 1] = h1 * d1 + h2 * d2;
      }
    }
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const int pos = gpos + k;
      if (pos >= end) v[k] = 0.0f;
      else if (pos >= P) {
        const T x = V[(static_cast<int64_t>(in0 + pos - P) * H + h) * 128 + ch];
        if constexpr (sizeof(T) == 2) v[k] = __bfloat162float(x);
        else v[k] = x;
      }
    }
    uint64_t c1, c2;
    uint8_t s1, s2;
    quant16_two_limbs(v, g, 1.0f / (6.0f * g), c1, s1, c2, s2);
    *reinterpret_cast<uint64_t*>(r1 + 4096 + co) = c1;
    *reinterpret_cast<uint64_t*>(r2 + 4096 + co) = c2;
    r1[8704 + so] = s1;
    r2[8704 + so] = s2;
    if (end > gpos && end <= gpos + 16) {
      for (int g2 = grp + 1; g2 < 4; ++g2) {
        r1[8704 + v_scale_off(ch, g2)] = 0;
        r2[8704 + v_scale_off(ch, g2)] = 0;
      }
    }
  }
  if (end > gpos && end <= gpos + 16) {
    const int page_pos = gpos - grp * 16;
    for (int i = tid; i < 64 * 8; i += 128) {
      const int n = i >> 3, b = i & 7;
      if (page_pos + n >= end) {
        const int r = inv_natn64(n);
        r1[8192 + r * 8 + b] = 0;
        r2[8192 + r * 8 + b] = 0;
      }
    }
  }
}

void launch_append_kv_dispatch(const AppendKVArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream) {
  if (a.num_jobs == 0) return;
  const dim3 grid(a.num_jobs, a.heads);
  if (is_bf16) {
    if (hadamard)
      append_kv_kernel<__nv_bfloat16, true><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(a.K), reinterpret_cast<const __nv_bfloat16*>(a.V), a.jobs, a.mu_k,
          a.gk, a.gv, a.rec1, a.rec2, a.heads, a.had_lo, a.had_hi);
    else
      append_kv_kernel<__nv_bfloat16, false><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16*>(a.K), reinterpret_cast<const __nv_bfloat16*>(a.V), a.jobs, a.mu_k,
          a.gk, a.gv, a.rec1, a.rec2, a.heads, a.had_lo, a.had_hi);
  } else {
    if (hadamard)
      append_kv_kernel<float, true><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const float*>(a.K), reinterpret_cast<const float*>(a.V), a.jobs, a.mu_k, a.gk, a.gv,
          a.rec1, a.rec2, a.heads, a.had_lo, a.had_hi);
    else
      append_kv_kernel<float, false><<<grid, 128, 0, stream>>>(
          reinterpret_cast<const float*>(a.K), reinterpret_cast<const float*>(a.V), a.jobs, a.mu_k, a.gk, a.gv,
          a.rec1, a.rec2, a.heads, a.had_lo, a.had_hi);
  }
}

__global__ void finalize_q_scale_kernel(float* __restrict__ gq, const float* __restrict__ gk,
                                        float* __restrict__ ss, float sm_scale, int H) {
  int h = threadIdx.x;
  if (h < H) {
    float qg = fmaxf(gq[h] * kInvMaxScale, 1e-30f);
    gq[h] = qg;
    ss[h] = sm_scale * kLog2E * qg * gk[h];
  }
}

template <typename T, bool kHad>
void launch_pack_q_impl(const PackArgs& a, cudaStream_t stream) {
  const int H = a.heads, G = a.groups, T_len = a.tlen, Tp = a.tp;
  cudaMemsetAsync(a.gq, 0, sizeof(float) * H, stream);
  const int64_t q_rows = static_cast<int64_t>(G) * T_len;
  const int q_blks = static_cast<int>(std::min<int64_t>(256, std::max<int64_t>(1, q_rows / 64)));
  if constexpr (kHad) {
    head_amax_rows_kernel<T, true><<<dim3(q_blks, H), 256, 0, stream>>>(
        reinterpret_cast<const T*>(a.q), nullptr, a.gq, q_rows, a.had_lo, a.had_hi);
  } else {
    head_amax_kernel<T><<<dim3(q_blks, H), 256, 0, stream>>>(reinterpret_cast<const T*>(a.q), a.gq, q_rows * 128);
  }
  finalize_q_scale_kernel<<<1, ((H + 31) & ~31), 0, stream>>>(a.gq, a.gk, a.ss, a.sm_scale, H);
  const dim3 q_grid((G * Tp + 31) / 32, H);
  pack_q_kernel<T, false, kHad><<<q_grid, 256, 0, stream>>>(
      reinterpret_cast<const T*>(a.q), a.gq, a.q1, a.q1s, a.q2, a.q2s, nullptr, nullptr, H, G, T_len, Tp, a.had_lo,
      a.had_hi);
}

void launch_append_kv(const AppendKVArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream) {
  launch_append_kv_dispatch(a, hadamard, is_bf16, stream);
}

void launch_pack_q(const PackArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream) {
  if (is_bf16) {
    if (hadamard) launch_pack_q_impl<__nv_bfloat16, true>(a, stream);
    else launch_pack_q_impl<__nv_bfloat16, false>(a, stream);
  } else {
    if (hadamard) launch_pack_q_impl<float, true>(a, stream);
    else launch_pack_q_impl<float, false>(a, stream);
  }
}

void launch_pack_kv_chunk(const PackKVChunkArgs& a, bool hadamard, bool is_bf16, cudaStream_t stream) {
  if (is_bf16) launch_pack_kv_chunk_impl<__nv_bfloat16>(a, hadamard, stream);
  else launch_pack_kv_chunk_impl<float>(a, hadamard, stream);
}

void launch_pack_k8(const PackK8Args& a, bool is_bf16, cudaStream_t stream) {
  if (is_bf16) launch_pack_k8_impl<__nv_bfloat16>(a, stream);
  else launch_pack_k8_impl<float>(a, stream);
}

}  // namespace zm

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

// ZenMargin: Python binding of the packing, prefill-attention and decoding kernels.
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <tuple>

#include "zen_margin.h"

namespace {

void check_u8(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kByte, name, ": contiguous uint8 CUDA tensor expected");
}

// q1, q2 [H, lq_pad, 64]; q1s, q2s [H, lq_pad, 8]; rec1, rec2 [H, nst, 9216]; ss, U [H] float.
// Returns (out [H, lq_pad, 128], stats [4] int32: tile-stages visited, tile-stages flagged, CTA-stages refined, 0).
std::tuple<torch::Tensor, torch::Tensor> attend(torch::Tensor q1, torch::Tensor q1s, torch::Tensor q2, torch::Tensor q2s,
                                                torch::Tensor rec1, torch::Tensor rec2, torch::Tensor qx, torch::Tensor qxs,
                                                torch::Tensor ss, torch::Tensor U, double delta, int64_t tlen, int64_t period, int64_t base, int64_t recent,
                                                bool refine, bool out_bf16, double band_delta, torch::Tensor lse,
                                                torch::Tensor page_table) {
  check_u8(q1, "q1"); check_u8(q1s, "q1s"); check_u8(rec1, "rec1");
  if (refine) { check_u8(q2, "q2"); check_u8(q2s, "q2s"); check_u8(rec2, "rec2"); }
  const bool band = qx.numel() > 0;
  TORCH_CHECK(q1.dim() == 3 && q1.size(2) == 64 && rec1.dim() == 3 && rec1.size(2) == (band ? zm::kRecBand : zm::kRec), "bad operand shapes");
  if (band) {
    check_u8(qx, "qx"); check_u8(qxs, "qxs");
    TORCH_CHECK(qx.dim() == 3 && qx.size(0) == q1.size(0) && qx.size(1) == q1.size(1) && qx.size(2) == 32 && qxs.size(1) == q1.size(1) && qxs.size(2) == 4, "band operand shapes");
  }
  const bool paged = page_table.numel() > 0;
  const int64_t H = q1.size(0), lq = q1.size(1), nst = paged ? page_table.numel() : rec1.size(1);
  if (paged) {
    TORCH_CHECK(!band && page_table.is_cuda() && page_table.is_contiguous() && page_table.scalar_type() == at::kInt,
                "page_table [nst] int32 (not with band operands)");
    TORCH_CHECK(rec1.size(1) == H && (!refine || rec2.sizes() == rec1.sizes()), "paged rec1/rec2 [num_pages, H, 9216]");
  }
  TORCH_CHECK((paged || rec1.size(0) == H) && q1s.size(0) == H && q1s.size(1) == lq && q1s.size(2) == 8, "bad operand shapes");
  if (refine) TORCH_CHECK(q2.sizes() == q1.sizes() && q2s.sizes() == q1s.sizes() && rec2.dim() == 3 &&
                         (paged || (rec2.size(0) == H && rec2.size(1) == nst)) && rec2.size(2) == zm::kRec, "limb 2 shapes");
  TORCH_CHECK(period > 0 && period % 64 == 0 && base >= 0 && base % 64 == 0 && lq % period == 0, "period / base must be multiples of 64");
  TORCH_CHECK(lq % zm::rows_per_cta() == 0, "the number of query rows must be a multiple of ROWS_PER_CTA");
  TORCH_CHECK(tlen > 0 && tlen <= period && (base + period) / 64 <= nst && nst <= zm::kMaxStages, "stage count");
  TORCH_CHECK(ss.is_cuda() && ss.scalar_type() == at::kFloat && ss.numel() == H && U.is_cuda() && U.scalar_type() == at::kFloat && U.numel() == H, "ss / U");
  auto out = torch::empty({H, lq, 128}, q1.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  auto stats = torch::zeros({4}, q1.options().dtype(at::kInt));
  zm::AttnArgs a{};
  a.q1 = q1.data_ptr<uint8_t>(); a.q1s = q1s.data_ptr<uint8_t>();
  a.q2 = refine ? q2.data_ptr<uint8_t>() : nullptr; a.q2s = refine ? q2s.data_ptr<uint8_t>() : nullptr;
  a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = refine ? rec2.data_ptr<uint8_t>() : nullptr;
  a.qx = band ? qx.data_ptr<uint8_t>() : nullptr; a.qxs = band ? qxs.data_ptr<uint8_t>() : nullptr;
  a.rec1_stride = static_cast<uint32_t>(rec1.size(2));
  a.ss = ss.data_ptr<float>(); a.U = U.data_ptr<float>();
  a.out = out.data_ptr(); a.stats = reinterpret_cast<uint32_t*>(stats.data_ptr<int32_t>());
  a.lse = nullptr;
  a.page_table = paged ? page_table.data_ptr<int>() : nullptr;
  if (lse.numel() > 0) {
    TORCH_CHECK(lse.is_cuda() && lse.is_contiguous() && lse.scalar_type() == at::kFloat && lse.numel() == H * lq,
                "lse [H, lq_pad] float32");
    a.lse = lse.data_ptr<float>();
  }
  a.heads = static_cast<uint32_t>(H); a.lq_pad = static_cast<uint32_t>(lq); a.nst = static_cast<uint32_t>(nst);
  a.period = static_cast<uint32_t>(period); a.base = static_cast<uint32_t>(base); a.tlen = static_cast<uint32_t>(tlen);
  a.recent = static_cast<uint32_t>(recent < 1 ? 1 : recent);
  a.delta_log2 = static_cast<float>(delta * 1.4426950408889634);
  a.band_log2 = static_cast<float>(band_delta * 1.4426950408889634);
  zm::launch_attn(a, refine, band, out_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, stats};
}

// 8-bit-key baseline in the same geometry. q8 [H, lq_pad, 128] int8; q8s [H, lq_pad] float (row scale * sm * log2 e);
// rec8 [H, nst, 13056] uint8; U [H] float.
torch::Tensor attend_k8(torch::Tensor q8, torch::Tensor q8s, torch::Tensor rec8, torch::Tensor U, int64_t tlen, int64_t period,
                        int64_t base, int64_t recent, bool out_bf16) {
  TORCH_CHECK(q8.is_cuda() && q8.is_contiguous() && q8.scalar_type() == at::kChar && q8.dim() == 3 && q8.size(2) == 128, "q8");
  check_u8(rec8, "rec8");
  const int64_t H = q8.size(0), lq = q8.size(1), nst = rec8.size(1);
  TORCH_CHECK(rec8.dim() == 3 && rec8.size(0) == H && rec8.size(2) == zm::kRecK8, "rec8 shape");
  TORCH_CHECK(q8s.is_cuda() && q8s.is_contiguous() && q8s.scalar_type() == at::kFloat && q8s.numel() == H * lq, "q8s");
  TORCH_CHECK(period > 0 && period % 64 == 0 && base >= 0 && base % 64 == 0 && lq % period == 0 && lq % zm::rows_per_cta() == 0, "period / base / rows");
  TORCH_CHECK(tlen > 0 && tlen <= period && (base + period) / 64 <= nst, "stage count");
  TORCH_CHECK(U.is_cuda() && U.scalar_type() == at::kFloat && U.numel() == H, "U");
  auto out = torch::empty({H, lq, 128}, q8.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  zm::AttnArgs a{};
  a.q1 = reinterpret_cast<const uint8_t*>(q8.data_ptr<int8_t>());
  a.q1s = reinterpret_cast<const uint8_t*>(q8s.data_ptr<float>());
  a.rec1 = rec8.data_ptr<uint8_t>(); a.U = U.data_ptr<float>(); a.out = out.data_ptr();
  a.heads = static_cast<uint32_t>(H); a.lq_pad = static_cast<uint32_t>(lq); a.nst = static_cast<uint32_t>(nst);
  a.period = static_cast<uint32_t>(period); a.base = static_cast<uint32_t>(base); a.tlen = static_cast<uint32_t>(tlen);
  a.recent = static_cast<uint32_t>(recent < 1 ? 1 : recent);
  zm::launch_k8(a, out_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

// Fused CUDA two-limb NVFP4 operand packer: q [H, G, T, 128], K [H, T, 128], V [H, T, 128] (bf16 or float32).
// Optional mu_k [H, 128] float32 (or empty) for fused key-centering, and optional fused in-register 128-pt FWHT.
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
           torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_cuda(torch::Tensor q, torch::Tensor K, torch::Tensor V, double sm_scale, bool band, int64_t tp,
          torch::Tensor mu_k, bool hadamard, uint64_t had_lo, uint64_t had_hi) {
  TORCH_CHECK(q.is_cuda() && K.is_cuda() && V.is_cuda(), "q, K, V must be CUDA tensors");
  TORCH_CHECK(q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "q, K, V must be contiguous");
  TORCH_CHECK(q.scalar_type() == K.scalar_type() && q.scalar_type() == V.scalar_type(), "q, K, V dtypes must match");
  const bool is_bf16 = q.scalar_type() == at::kBFloat16;
  TORCH_CHECK(is_bf16 || q.scalar_type() == at::kFloat, "bf16 or float32 expected");
  TORCH_CHECK(q.dim() == 4 && K.dim() == 3 && V.dim() == 3 && q.size(3) == 128, "shapes: q[H,G,T,128], K/V[H,T,128]");
  const int64_t H = q.size(0), G = q.size(1), T = q.size(2);
  TORCH_CHECK(K.size(0) == H && K.size(1) == T && K.size(2) == 128 && V.sizes() == K.sizes(), "K/V shape mismatch");
  TORCH_CHECK(tp >= T && tp % 64 == 0 && (G * tp) % zm::rows_per_cta() == 0, "invalid tp alignment");
  const float* mu_ptr = nullptr;
  if (mu_k.numel() > 0) {
    TORCH_CHECK(mu_k.is_cuda() && mu_k.is_contiguous() && mu_k.scalar_type() == at::kFloat && mu_k.numel() == H * 128, "mu_k [H,128] f32");
    mu_ptr = mu_k.data_ptr<float>();
  }
  const int64_t lq = G * tp, nst = tp / 64;
  auto u8 = q.options().dtype(at::kByte);
  auto f32 = q.options().dtype(at::kFloat);
  auto q1 = torch::empty({H, lq, 64}, u8);
  auto q1s = torch::empty({H, lq, 8}, u8);
  auto q2 = torch::empty({H, lq, 64}, u8);
  auto q2s = torch::empty({H, lq, 8}, u8);
  auto rec1 = torch::empty({H, nst, band ? zm::kRecBand : zm::kRec}, u8);
  auto rec2 = torch::empty({H, nst, zm::kRec}, u8);
  auto qx = band ? torch::empty({H, lq, 32}, u8) : torch::empty({0}, u8);
  auto qxs = band ? torch::empty({H, lq, 4}, u8) : torch::empty({0}, u8);
  auto gq = torch::empty({H}, f32);
  auto gk = torch::empty({H}, f32);
  auto gv = torch::empty({H}, f32);
  auto ss = torch::empty({H}, f32);
  zm::PackArgs a{};
  a.q = q.data_ptr(); a.K = K.data_ptr(); a.V = V.data_ptr(); a.mu_k = mu_ptr;
  a.q1 = q1.data_ptr<uint8_t>(); a.q1s = q1s.data_ptr<uint8_t>();
  a.q2 = q2.data_ptr<uint8_t>(); a.q2s = q2s.data_ptr<uint8_t>();
  a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = rec2.data_ptr<uint8_t>();
  a.qx = band ? qx.data_ptr<uint8_t>() : nullptr;
  a.qxs = band ? qxs.data_ptr<uint8_t>() : nullptr;
  a.gq = gq.data_ptr<float>(); a.gk = gk.data_ptr<float>();
  a.gv = gv.data_ptr<float>(); a.ss = ss.data_ptr<float>();
  a.heads = static_cast<int>(H); a.groups = static_cast<int>(G);
  a.tlen = static_cast<int>(T); a.tp = static_cast<int>(tp);
  a.sm_scale = static_cast<float>(sm_scale);
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_pack(a, band, hadamard, is_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q1, q1s, q2, q2s, rec1, rec2, qx, qxs, ss, gv, gk};
}

// Queries only, against fixed per-head key scales gk [H] (the final scales returned by `pack`, or calibrated ones).
// q [H, G, T, 128] -> q1, q1s, q2, q2s, ss (score scale per head, sm_scale * log2(e) * gq * gk)
std::vector<torch::Tensor> pack_q_cuda(torch::Tensor q, torch::Tensor gk, double sm_scale, int64_t tp, bool hadamard,
                                       uint64_t had_lo, uint64_t had_hi) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous(), "q must be a contiguous CUDA tensor");
  const bool is_bf16 = q.scalar_type() == at::kBFloat16;
  TORCH_CHECK(is_bf16 || q.scalar_type() == at::kFloat, "bf16 or float32 expected");
  TORCH_CHECK(q.dim() == 4 && q.size(3) == 128, "q [H, G, T, 128]");
  const int64_t H = q.size(0), G = q.size(1), T = q.size(2);
  TORCH_CHECK(tp >= T && tp % 64 == 0 && (G * tp) % zm::rows_per_cta() == 0, "invalid tp alignment");
  TORCH_CHECK(gk.is_cuda() && gk.is_contiguous() && gk.scalar_type() == at::kFloat && gk.numel() == H, "gk [H] f32");
  const int64_t lq = G * tp;
  auto u8 = q.options().dtype(at::kByte);
  auto f32 = q.options().dtype(at::kFloat);
  auto q1 = torch::empty({H, lq, 64}, u8), q1s = torch::empty({H, lq, 8}, u8);
  auto q2 = torch::empty({H, lq, 64}, u8), q2s = torch::empty({H, lq, 8}, u8);
  auto gq = torch::empty({H}, f32), ss = torch::empty({H}, f32);
  zm::PackArgs a{};
  a.q = q.data_ptr(); a.gk = gk.data_ptr<float>();
  a.q1 = q1.data_ptr<uint8_t>(); a.q1s = q1s.data_ptr<uint8_t>();
  a.q2 = q2.data_ptr<uint8_t>(); a.q2s = q2s.data_ptr<uint8_t>();
  a.gq = gq.data_ptr<float>(); a.ss = ss.data_ptr<float>();
  a.heads = static_cast<int>(H); a.groups = static_cast<int>(G);
  a.tlen = static_cast<int>(T); a.tp = static_cast<int>(tp);
  a.sm_scale = static_cast<float>(sm_scale);
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_pack_q(a, hadamard, is_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q1, q1s, q2, q2s, ss};
}

// Append tokens to a paged cache in place (see launch_append_kv). K, V [N, H, 128]; jobs [J, 6] int32;
// rec1, rec2 [num_pages, H, 9216] uint8; gk, gv [H] f32; mu_k [H, 128] f32 or empty.
void append_kv_cuda(torch::Tensor K, torch::Tensor V, torch::Tensor jobs, torch::Tensor rec1, torch::Tensor rec2,
                    torch::Tensor gk, torch::Tensor gv, torch::Tensor mu_k, bool hadamard, uint64_t had_lo,
                    uint64_t had_hi) {
  TORCH_CHECK(K.is_cuda() && V.is_cuda() && K.is_contiguous() && V.is_contiguous() && K.dim() == 3 &&
              V.sizes() == K.sizes() && K.size(2) == 128 && K.scalar_type() == V.scalar_type(), "K, V [N, H, 128]");
  const bool is_bf16 = K.scalar_type() == at::kBFloat16;
  TORCH_CHECK(is_bf16 || K.scalar_type() == at::kFloat, "bf16 or float32 expected");
  const int64_t H = K.size(1);
  check_u8(rec1, "rec1"); check_u8(rec2, "rec2");
  TORCH_CHECK(rec1.dim() == 3 && rec1.size(1) == H && rec1.size(2) == zm::kRec && rec2.sizes() == rec1.sizes(),
              "rec1, rec2 [num_pages, H, 9216]");
  TORCH_CHECK(jobs.is_cuda() && jobs.is_contiguous() && jobs.scalar_type() == at::kInt && jobs.dim() == 2 &&
              jobs.size(1) == 6, "jobs [J, 6] int32");
  TORCH_CHECK(gk.is_cuda() && gk.scalar_type() == at::kFloat && gk.numel() == H && gv.is_cuda() &&
              gv.scalar_type() == at::kFloat && gv.numel() == H, "gk, gv [H] f32");
  const float* mu_ptr = nullptr;
  if (mu_k.numel() > 0) {
    TORCH_CHECK(mu_k.is_cuda() && mu_k.is_contiguous() && mu_k.scalar_type() == at::kFloat && mu_k.numel() == H * 128,
                "mu_k [H, 128] f32");
    mu_ptr = mu_k.data_ptr<float>();
  }
  zm::AppendKVArgs a{};
  a.K = K.data_ptr(); a.V = V.data_ptr(); a.jobs = jobs.data_ptr<int>();
  a.mu_k = mu_ptr; a.gk = gk.data_ptr<float>(); a.gv = gv.data_ptr<float>();
  a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = rec2.data_ptr<uint8_t>();
  a.heads = static_cast<int>(H); a.num_jobs = static_cast<int>(jobs.size(0));
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_append_kv(a, hadamard, is_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Incremental static-scale KV chunk packer: writes K, V [H, T_chunk, 128] into preallocated rec1/rec2 [H, nst_cap, 9216]
// starting at stage `stage_off` using fixed static per-head scales (gk, gv) and optional mu_k. Zero history repack.
void pack_kv_chunk_cuda(torch::Tensor K, torch::Tensor V, torch::Tensor rec1, torch::Tensor rec2,
                        torch::Tensor gk, torch::Tensor gv, int64_t stage_off,
                        torch::Tensor mu_k, bool hadamard, uint64_t had_lo, uint64_t had_hi) {
  TORCH_CHECK(K.is_cuda() && V.is_cuda() && K.is_contiguous() && V.is_contiguous(), "K, V contiguous CUDA expected");
  TORCH_CHECK(K.scalar_type() == V.scalar_type(), "K, V dtypes must match");
  const bool is_bf16 = K.scalar_type() == at::kBFloat16;
  TORCH_CHECK(is_bf16 || K.scalar_type() == at::kFloat, "bf16 or float32 expected");
  TORCH_CHECK(K.dim() == 3 && V.sizes() == K.sizes() && K.size(2) == 128, "K/V [H, T_chunk, 128]");
  check_u8(rec1, "rec1"); check_u8(rec2, "rec2");
  const int64_t H = K.size(0), T_chunk = K.size(1), nst_cap = rec1.size(1);
  const int64_t nst_chunk = (T_chunk + 63) / 64;
  TORCH_CHECK(rec1.dim() == 3 && rec1.size(0) == H && rec1.size(2) == zm::kRec, "rec1 [H, nst_cap, 9216]");
  TORCH_CHECK(rec2.sizes() == rec1.sizes(), "rec2 shape mismatch");
  TORCH_CHECK(stage_off >= 0 && stage_off + nst_chunk <= nst_cap, "stage_off out of rec1/rec2 capacity");
  TORCH_CHECK(gk.is_cuda() && gk.is_contiguous() && gk.scalar_type() == at::kFloat && gk.numel() == H, "gk [H] f32");
  TORCH_CHECK(gv.is_cuda() && gv.is_contiguous() && gv.scalar_type() == at::kFloat && gv.numel() == H, "gv [H] f32");
  const float* mu_ptr = nullptr;
  if (mu_k.numel() > 0) {
    TORCH_CHECK(mu_k.is_cuda() && mu_k.is_contiguous() && mu_k.scalar_type() == at::kFloat && mu_k.numel() == H * 128, "mu_k [H,128] f32");
    mu_ptr = mu_k.data_ptr<float>();
  }
  zm::PackKVChunkArgs a{};
  a.K = K.data_ptr(); a.V = V.data_ptr(); a.mu_k = mu_ptr;
  a.gk = gk.data_ptr<float>(); a.gv = gv.data_ptr<float>();
  a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = rec2.data_ptr<uint8_t>();
  a.heads = static_cast<int>(H); a.tlen = static_cast<int>(T_chunk);
  a.nst_cap = static_cast<int>(nst_cap); a.stage_off = static_cast<int>(stage_off);
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_pack_kv_chunk(a, hadamard, is_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Two-limb NVFP4 FlashDecoding reusing prefill's packed (rec1, rec2, gk, U).
// Supports preallocated capacity rec1.size(1) >= ceil(t_kv/64) and optional left-pad t_start [H] int32.
// Returns (out [H, G, 128], stats [2], lse [H, G] in log2 units).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
decode_cuda(torch::Tensor q, torch::Tensor rec1, torch::Tensor rec2, torch::Tensor gk, torch::Tensor U,
            int64_t t_kv, double sm_scale, double delta, int64_t recent, int64_t num_splits,
            bool refine, bool hadamard, uint64_t had_lo, uint64_t had_hi, bool out_bf16,
            torch::Tensor t_start) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 3 && q.size(2) == 128, "q [H, G, 128] CUDA expected");
  const bool q_bf16 = q.scalar_type() == at::kBFloat16;
  TORCH_CHECK(q_bf16 || q.scalar_type() == at::kFloat, "q must be bf16 or float32");
  check_u8(rec1, "rec1");
  if (refine) check_u8(rec2, "rec2");
  const int64_t H = q.size(0), G = q.size(1), nst_stride = rec1.size(1);
  const int64_t nst = (t_kv + 63) / 64;
  TORCH_CHECK(G >= 1 && G <= 8 && rec1.size(0) == H && nst >= 1 && nst <= nst_stride &&
              (rec1.size(2) == zm::kRec || rec1.size(2) == zm::kRecBand), "decode shapes");
  TORCH_CHECK(gk.is_cuda() && gk.numel() == H && U.is_cuda() && U.numel() == H, "gk/U");
  const int* ts_ptr = nullptr;
  if (t_start.numel() > 0) {
    TORCH_CHECK(t_start.is_cuda() && t_start.is_contiguous() && t_start.scalar_type() == at::kInt && t_start.numel() == H, "t_start [H] int32");
    ts_ptr = t_start.data_ptr<int>();
  }
  if (num_splits <= 0) {
    // 4 warps/CTA; target ~340 CTAs (2 CTAs/SM across 170 SMs) with >= 8 stages/split to keep combine tiny.
    int64_t target_warps = (2 * 170 * 4 + H - 1) / H;
    num_splits = std::max<int64_t>(4, std::min<int64_t>((nst / 8) & ~3LL, (target_warps + 3) & ~3LL));
    if (num_splits < 4) num_splits = std::max<int64_t>(1, nst);
  }
  auto f32 = q.options().dtype(at::kFloat);
  auto part_o = torch::empty({H, num_splits, G, 128}, f32);
  auto part_m = torch::empty({H, num_splits, G}, f32);
  auto part_l = torch::empty({H, num_splits, G}, f32);
  auto out = torch::empty({H, G, 128}, q.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  auto lse = torch::empty({H, G}, f32);
  auto stats = torch::zeros({2}, q.options().dtype(at::kInt));
  zm::DecodeArgs a{};
  a.q = q.data_ptr(); a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = refine ? rec2.data_ptr<uint8_t>() : nullptr;
  a.gk = gk.data_ptr<float>(); a.gv = U.data_ptr<float>(); a.t_start = ts_ptr;
  a.part_o = part_o.data_ptr<float>(); a.part_m = part_m.data_ptr<float>(); a.part_l = part_l.data_ptr<float>();
  a.out = out.data_ptr(); a.lse = lse.data_ptr<float>();
  a.stats = reinterpret_cast<uint32_t*>(stats.data_ptr<int32_t>());
  a.heads = static_cast<int>(H); a.groups = static_cast<int>(G);
  a.t_kv = static_cast<int>(t_kv); a.nst = static_cast<int>(nst); a.nst_stride = static_cast<int>(nst_stride);
  a.rec1_stride = static_cast<int>(rec1.size(2));
  a.num_splits = static_cast<int>(num_splits);
  a.recent = static_cast<int>(recent < 1 ? 1 : recent);
  a.sm_scale = static_cast<float>(sm_scale);
  a.delta_log2 = static_cast<float>(delta * 1.4426950408889634);
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_decode(a, refine, hadamard, q_bf16, out_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, stats, lse};
}

// Paged, batched decoding step: q [B, H, G, 128]; rec1, rec2 pools [num_pages, H, 9216] uint8;
// page_table [B, max_pages] int32 page ids; kv_lens [B] int32 keys per request (>= 1).
// num_splits > 0 fixes the split count (CUDA-graph capture); <= 0 derives it from max_kv.
// Returns out [B, H, G, 128], lse [B, H, G] (log2 units), stats [2].
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor>
decode_paged_cuda(torch::Tensor q, torch::Tensor rec1, torch::Tensor rec2, torch::Tensor gk, torch::Tensor U,
                  torch::Tensor page_table, torch::Tensor kv_lens, int64_t max_kv, double sm_scale, double delta,
                  int64_t recent, int64_t num_splits, bool refine, bool hadamard, uint64_t had_lo, uint64_t had_hi,
                  bool out_bf16, bool use_tc) {
  TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 4 && q.size(3) == 128, "q [B, H, G, 128] CUDA expected");
  const bool q_bf16 = q.scalar_type() == at::kBFloat16;
  TORCH_CHECK(q_bf16 || q.scalar_type() == at::kFloat, "q must be bf16 or float32");
  check_u8(rec1, "rec1");
  if (refine) check_u8(rec2, "rec2");
  const int64_t B = q.size(0), H = q.size(1), G = q.size(2);
  TORCH_CHECK(G == 4 || G == 6 || G == 7 || G == 8, "decode is instantiated for G in {4, 6, 7, 8}");
  TORCH_CHECK(rec1.dim() == 3 && rec1.size(1) == H && rec1.size(2) == zm::kRec, "rec1 [num_pages, H, 9216]");
  if (refine) TORCH_CHECK(rec2.sizes() == rec1.sizes(), "rec2 shape mismatch");
  TORCH_CHECK(page_table.is_cuda() && page_table.is_contiguous() && page_table.scalar_type() == at::kInt &&
              page_table.dim() == 2 && page_table.size(0) == B, "page_table [B, max_pages] int32");
  TORCH_CHECK(kv_lens.is_cuda() && kv_lens.is_contiguous() && kv_lens.scalar_type() == at::kInt && kv_lens.numel() == B,
              "kv_lens [B] int32");
  TORCH_CHECK(gk.is_cuda() && gk.numel() == H && U.is_cuda() && U.numel() == H, "gk/U [H]");
  const int64_t nst_max = std::max<int64_t>(1, (max_kv + 63) / 64);
  TORCH_CHECK(nst_max <= page_table.size(1), "max_kv exceeds the page table");
  if (num_splits <= 0) {
    // >= 5 stages per split, at most 128 splits, and all CTAs in one wave of 2 per SM (the kernel's launch
    // bound) on the 170 SMs of an RTX 5090; measured best at B=1, 32K (128) and B=4, 16K (32-40)
    int64_t one_wave = (2 * 170 * 4) / (B * H);
    num_splits = std::max<int64_t>(4, std::min<int64_t>(std::min<int64_t>((nst_max / 5) & ~3LL, 128), one_wave & ~3LL));
    if (num_splits < 4) num_splits = std::max<int64_t>(1, nst_max);
  }
  auto f32 = q.options().dtype(at::kFloat);
  auto part_o = torch::empty({B * H, num_splits, G, 128}, f32);
  auto part_m = torch::empty({B * H, num_splits, G}, f32);
  auto part_l = torch::empty({B * H, num_splits, G}, f32);
  auto out = torch::empty({B, H, G, 128}, q.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  auto lse = torch::empty({B, H, G}, f32);
  auto stats = torch::zeros({2}, q.options().dtype(at::kInt));
  zm::DecodeArgs a{};
  a.q = q.data_ptr(); a.rec1 = rec1.data_ptr<uint8_t>(); a.rec2 = refine ? rec2.data_ptr<uint8_t>() : nullptr;
  a.gk = gk.data_ptr<float>(); a.gv = U.data_ptr<float>(); a.t_start = nullptr;
  a.page_table = page_table.data_ptr<int>(); a.kv_lens = kv_lens.data_ptr<int>();
  a.batch = static_cast<int>(B); a.max_pages = static_cast<int>(page_table.size(1));
  a.use_tc = use_tc ? 1 : 0;
  a.part_o = part_o.data_ptr<float>(); a.part_m = part_m.data_ptr<float>(); a.part_l = part_l.data_ptr<float>();
  a.out = out.data_ptr(); a.lse = lse.data_ptr<float>();
  a.stats = reinterpret_cast<uint32_t*>(stats.data_ptr<int32_t>());
  a.heads = static_cast<int>(H); a.groups = static_cast<int>(G);
  a.t_kv = 0; a.nst = 0; a.nst_stride = 0;
  a.rec1_stride = zm::kRec;
  a.num_splits = static_cast<int>(num_splits);
  a.recent = static_cast<int>(recent < 1 ? 1 : recent);
  a.sm_scale = static_cast<float>(sm_scale);
  a.delta_log2 = static_cast<float>(delta * 1.4426950408889634);
  a.had_lo = had_lo; a.had_hi = had_hi;
  zm::launch_decode(a, refine, hadamard, q_bf16, out_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {out, lse, stats};
}

// Fused CUDA K8V4-wide operand packer: q [H, G, T, 128], K [H, T, 128], V [H, T, 128] (bf16 or float32).
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
pack_k8_cuda(torch::Tensor q, torch::Tensor K, torch::Tensor V, double sm_scale, int64_t tp, torch::Tensor mu_k) {
  TORCH_CHECK(q.is_cuda() && K.is_cuda() && V.is_cuda() && q.is_contiguous() && K.is_contiguous() && V.is_contiguous(), "contiguous CUDA expected");
  TORCH_CHECK(q.scalar_type() == K.scalar_type() && q.scalar_type() == V.scalar_type(), "dtypes must match");
  const bool is_bf16 = q.scalar_type() == at::kBFloat16;
  TORCH_CHECK(is_bf16 || q.scalar_type() == at::kFloat, "bf16 or float32 expected");
  const int64_t H = q.size(0), G = q.size(1), T = q.size(2);
  const float* mu_ptr = nullptr;
  if (mu_k.numel() > 0) {
    TORCH_CHECK(mu_k.is_cuda() && mu_k.is_contiguous() && mu_k.scalar_type() == at::kFloat && mu_k.numel() == H * 128, "mu_k [H,128] f32");
    mu_ptr = mu_k.data_ptr<float>();
  }
  const int64_t lq = G * tp, nst = tp / 64;
  auto q8 = torch::empty({H, lq, 128}, q.options().dtype(at::kChar));
  auto q8s = torch::empty({H, lq}, q.options().dtype(at::kFloat));
  auto rec8 = torch::empty({H, nst, zm::kRecK8}, q.options().dtype(at::kByte));
  auto U = torch::empty({H}, q.options().dtype(at::kFloat));
  zm::PackK8Args a{};
  a.q = q.data_ptr(); a.K = K.data_ptr(); a.V = V.data_ptr(); a.mu_k = mu_ptr;
  a.q8 = q8.data_ptr<int8_t>(); a.q8s = q8s.data_ptr<float>();
  a.rec8 = rec8.data_ptr<uint8_t>(); a.U = U.data_ptr<float>();
  a.heads = static_cast<int>(H); a.groups = static_cast<int>(G);
  a.tlen = static_cast<int>(T); a.tp = static_cast<int>(tp);
  a.sm_scale = static_cast<float>(sm_scale);
  zm::launch_pack_k8(a, is_bf16, at::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {q8, q8s, rec8, U};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("attend", &attend, py::arg("q1"), py::arg("q1s"), py::arg("q2"), py::arg("q2s"), py::arg("rec1"), py::arg("rec2"),
        py::arg("qx"), py::arg("qxs"), py::arg("ss"), py::arg("U"), py::arg("delta"), py::arg("tlen"), py::arg("period"), py::arg("base"),
        py::arg("recent") = 16, py::arg("refine") = true, py::arg("out_bf16") = false, py::arg("band_delta") = 1e9,
        py::arg("lse") = torch::empty({0}), py::arg("page_table") = torch::empty({0}));
  m.def("append_kv", &append_kv_cuda, py::arg("K"), py::arg("V"), py::arg("jobs"), py::arg("rec1"), py::arg("rec2"),
        py::arg("gk"), py::arg("gv"), py::arg("mu_k") = torch::empty({0}), py::arg("hadamard") = false,
        py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull);
  m.def("pack_q", &pack_q_cuda, py::arg("q"), py::arg("gk"), py::arg("sm_scale"), py::arg("tp"), py::arg("hadamard") = false,
        py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull);
  m.def("attend_k8", &attend_k8, py::arg("q8"), py::arg("q8s"), py::arg("rec8"), py::arg("U"), py::arg("tlen"), py::arg("period"),
        py::arg("base"), py::arg("recent") = 16, py::arg("out_bf16") = false);
  m.def("pack", &pack_cuda, py::arg("q"), py::arg("K"), py::arg("V"), py::arg("sm_scale"), py::arg("band"), py::arg("tp"),
        py::arg("mu_k") = torch::empty({0}), py::arg("hadamard") = false, py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull);
  m.def("pack_kv_chunk", &pack_kv_chunk_cuda, py::arg("K"), py::arg("V"), py::arg("rec1"), py::arg("rec2"),
        py::arg("gk"), py::arg("gv"), py::arg("stage_off"), py::arg("mu_k") = torch::empty({0}),
        py::arg("hadamard") = false, py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull);
  m.def("pack_k8", &pack_k8_cuda, py::arg("q"), py::arg("K"), py::arg("V"), py::arg("sm_scale"), py::arg("tp"),
        py::arg("mu_k") = torch::empty({0}));
  m.def("decode", &decode_cuda, py::arg("q"), py::arg("rec1"), py::arg("rec2"), py::arg("gk"), py::arg("U"),
        py::arg("t_kv"), py::arg("sm_scale"), py::arg("delta") = 2.0, py::arg("recent") = 4, py::arg("num_splits") = 0,
        py::arg("refine") = true, py::arg("hadamard") = false, py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull,
        py::arg("out_bf16") = true, py::arg("t_start") = torch::empty({0}));
  m.def("decode_paged", &decode_paged_cuda, py::arg("q"), py::arg("rec1"), py::arg("rec2"), py::arg("gk"), py::arg("U"),
        py::arg("page_table"), py::arg("kv_lens"), py::arg("max_kv"), py::arg("sm_scale"), py::arg("delta") = 1.0,
        py::arg("recent") = 4, py::arg("num_splits") = 0, py::arg("refine") = true, py::arg("hadamard") = false,
        py::arg("had_lo") = 0ull, py::arg("had_hi") = 0ull, py::arg("out_bf16") = true, py::arg("use_tc") = false);
  m.attr("REC") = static_cast<int64_t>(zm::kRec);
  m.attr("ROWS_PER_CTA") = static_cast<int64_t>(zm::rows_per_cta());
  m.attr("CTA_WARPS") = static_cast<int64_t>(zm::cta_warps());
}

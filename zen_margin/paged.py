# Copyright (c) 2026 by ZenMargin team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Paged ZenMargin cache for serving engines (page = one 64-token stage).

Layout of one layer of the cache, shared by every request:

    rec1, rec2   [num_pages, H, 9216] uint8   limb-1 and limb-2 records of each page
    gk, gv       [H] float32                  fixed per-head key and value scales (calibrated)
    mu_k         [H, 128] float32             fixed per-head key mean (calibrated), or None

A page is packed from its 64 tokens at once.  The engine keeps the tokens of a request's last,
partly filled page in 16-bit form and re-packs that page whenever it grows (padding with zeros;
causality masks the padding).  Every page a request can see is therefore always packed.

The functions below are the interface the serving backend calls.  This first implementation
gathers each request's pages into a contiguous view and calls the single-sequence kernels; the
paged kernels replace it without changing the interface.
"""
import math

import torch

from .kernel import (_HAD_HI, _HAD_LO, _padded_len, attend, decode, load_binary, pack, pack_q)
from .reference import HEAD_DIM, REC, STAGE, hadamard

_HAD_MATRIX = {}


def _had_matrix(device):
    """[128, 128] float32 matrix of the packing kernel's randomized Hadamard transform: hadamard(x) = x @ M."""
    if device not in _HAD_MATRIX:
        _HAD_MATRIX[device] = hadamard(torch.eye(HEAD_DIM, device=device)).contiguous()
    return _HAD_MATRIX[device]

PAGE = STAGE


def calibrate(K, V, mu_k=None, hadamard=True):
    """Per-head scales of one prompt's keys and values K, V [H, T, 128] (after RoPE), as `pack` computes them.
    Returns (gk [H], gv [H], mu_k [H, 128]).  Take the maximum over a few prompts and multiply by a headroom
    (2 in the paper) before using them as fixed scales."""
    H, T, D = K.shape
    if mu_k is None:
        mu_k = K[:, : min(T, 2048)].float().mean(1)
    ops = pack(K[:, None].contiguous(), K.contiguous(), V.contiguous(), mu_k=mu_k, hadamard=hadamard)
    return ops["gk"].clone(), ops["U"].clone(), mu_k.float().contiguous()


def pack_pages(k_blocks, v_blocks, page_ids, rec1, rec2, gk, gv, mu_k=None, hadamard=True):
    """Pack whole pages.  k_blocks, v_blocks [n, 64, H, 128] (bf16, token-major as engines store them);
    page_ids [n] int; rec1, rec2 [num_pages, H, 9216] uint8 are written at page_ids."""
    n, P, H, D = k_blocks.shape
    assert P == PAGE and D == HEAD_DIM and v_blocks.shape == k_blocks.shape
    if n == 0:
        return
    K = k_blocks.permute(2, 0, 1, 3).reshape(H, n * PAGE, D).contiguous()
    V = v_blocks.permute(2, 0, 1, 3).reshape(H, n * PAGE, D).contiguous().to(K.dtype)
    t1 = torch.empty(H, n, REC, device=K.device, dtype=torch.uint8)
    t2 = torch.empty_like(t1)
    mu = torch.empty(0, device=K.device, dtype=torch.float32) if mu_k is None else mu_k.float().contiguous()
    load_binary().pack_kv_chunk(K, V, t1, t2, gk.float().contiguous(), gv.float().contiguous(), 0, mu,
                                bool(hadamard), _HAD_LO, _HAD_HI)
    page_ids = page_ids.to(device=K.device, dtype=torch.long)
    rec1[page_ids] = t1.transpose(0, 1)
    rec2[page_ids] = t2.transpose(0, 1)


def append_kv(k, v, jobs, rec1, rec2, gk, gv, mu_k=None, hadamard=True):
    """Write new tokens into the paged cache in place, one launch for the whole batch.

    k, v     [N, H, 128] bf16, the new tokens of all requests, request after request
    jobs     [J, 6] int32 (device), one per 16-token group the new tokens touch:
             (page, group 0..3 in the page, position of the group's first token,
              first new position P of the request, one past its last position, row of token P in k, v)
    Keys are encoded token by token; a group's values are re-quantised from the stored tokens and the new
    ones. Build jobs with `decode_jobs` (one new token per request) or `extend_jobs`.
    """
    mu = torch.empty(0, device=k.device, dtype=torch.float32) if mu_k is None else mu_k.float().contiguous()
    load_binary().append_kv(k.contiguous(), v.contiguous(), jobs, rec1, rec2, gk.float().contiguous(),
                            gv.float().contiguous(), mu, bool(hadamard), _HAD_LO, _HAD_HI)


def decode_jobs(kv_lens, page_table):
    """Jobs of one decoding step (device ops only, CUDA-graph safe): kv_lens [B] int32 includes the new token."""
    pos = kv_lens.long() - 1
    page = page_table.gather(1, (pos // PAGE)[:, None])[:, 0].long()
    gpos = pos - pos % 16
    rows = torch.arange(pos.numel(), device=pos.device)
    return torch.stack([page, (pos // 16) % 4, gpos, pos, pos + 1, rows], 1).to(torch.int32)


def extend_jobs(prefix_lens, new_lens, page_table):
    """Jobs of an extend batch: prefix_lens, new_lens host lists; page_table [B, max_pages] int32 (device)."""
    b_idx, cols, rows = [], [], []
    in0 = 0
    for b, (P, n) in enumerate(zip(prefix_lens, new_lens)):
        for g in range(P // 16, (P + n - 1) // 16 + 1) if n else ():
            b_idx.append(b)
            cols.append(g // 4)
            rows.append((g % 4, g * 16, P, P + n, in0))
        in0 += n
    if not rows:
        return torch.empty(0, 6, device=page_table.device, dtype=torch.int32)
    dev = page_table.device
    page = page_table[torch.tensor(b_idx, device=dev), torch.tensor(cols, device=dev)]
    rest = torch.tensor(rows, device=dev, dtype=torch.int32)
    return torch.cat([page[:, None].to(torch.int32), rest], 1).contiguous()


def _gather(rec, pages, nst):
    """[num_pages, H, 9216] at `pages` -> contiguous [H, nst, 9216], zero stages past len(pages)."""
    g = rec[pages].transpose(0, 1)
    if nst > pages.numel():
        g = torch.cat([g, g.new_zeros(g.shape[0], nst - pages.numel(), g.shape[2])], 1)
    return g.contiguous()


def prefill_paged(q, qo_indptr, prefix_lens, page_tables, rec1, rec2, gk, gv, sm_scale=None, delta=1.0,
                  hadamard=True, recent=16, native=True):
    """Causal attention of new tokens over the paged cache (which already holds them).

    q            [N, Hq, 128] bf16, the new tokens of all requests, request after request
    qo_indptr    list of B+1 ints: request b owns rows qo_indptr[b] .. qo_indptr[b+1]
    prefix_lens  list of B ints: tokens of request b in the cache before its new tokens
    page_tables  list of B int tensors: the pages of request b, in order (at least ceil(kv_len / 64))
    Returns out [N, Hq, 128] bf16.
    """
    N, Hq, D = q.shape
    H = gk.numel()
    G = Hq // H
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    out = torch.empty(N, Hq, D, device=q.device, dtype=torch.bfloat16)
    for b in range(len(prefix_lens)):
        s, e = qo_indptr[b], qo_indptr[b + 1]
        n_new = e - s
        if n_new == 0:
            continue
        P = prefix_lens[b]
        base = (P // PAGE) * PAGE
        pad = P - base
        T = pad + n_new
        qb = q[s:e].view(n_new, H, G, D).permute(1, 2, 0, 3)          # [H, G, n_new, D]
        if pad:
            qb = torch.cat([qb.new_zeros(H, G, pad, D), qb], 2)
        qo = pack_q(qb.contiguous(), gk, sm_scale=sm, hadamard=hadamard)
        Tp = qo["Tp"]
        kv_pages = -(-(P + n_new) // PAGE)
        nst = max(kv_pages, (base + Tp) // PAGE)
        ops = {"q1": qo["q1"], "q1s": qo["q1s"], "q2": qo["q2"], "q2s": qo["q2s"], "ss": qo["ss"], "U": gv,
               "qx": torch.empty(0, device=q.device, dtype=torch.uint8),
               "qxs": torch.empty(0, device=q.device, dtype=torch.uint8),
               "H": H, "G": G, "T": T, "Tp": Tp}
        if native:
            # stages past the request's last page are seen only by padding rows; point them at a real page
            pt = page_tables[b][:kv_pages].to(torch.int32)
            if nst > kv_pages:
                pt = torch.cat([pt, pt[-1:].expand(nst - kv_pages)])
            ops["rec1"], ops["rec2"] = rec1, rec2
            o, _ = attend(ops, delta=delta, recent=recent, out_bf16=True, base=base, page_table=pt.contiguous())
        else:
            pages = page_tables[b][:kv_pages].to(torch.long)
            ops["rec1"], ops["rec2"] = _gather(rec1, pages, nst), _gather(rec2, pages, nst)
            o, _ = attend(ops, delta=delta, recent=recent, out_bf16=True, base=base)   # [H, G, T, D]
        out[s:e] = o[:, :, pad:].permute(2, 0, 1, 3).reshape(n_new, Hq, D)
    return out


def decode_paged(q, kv_lens, page_table, max_kv, rec1, rec2, gk, gv, sm_scale=None, delta=1.0, hadamard=True,
                 recent=4, num_splits=0, return_lse=False, q_transform_in_kernel=True, tensor_cores=False):
    """One decoding step per request over the paged cache (which already holds the new token), one kernel launch.

    q            [B, Hq, 128] bf16
    kv_lens      [B] int32 (device): keys of each request, the new token included
    page_table   [B, max_pages] int32 (device): pages of each request, in order
    max_kv       an upper bound of kv_lens (sets the split count when num_splits <= 0)
    num_splits   fixed split count (needed for CUDA-graph capture), or 0
    Returns out [B, Hq, 128] bf16 (and lse [B, Hq] in natural-log units if return_lse).
    """
    B, Hq, D = q.shape
    H = gk.numel()
    G = Hq // H
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    qk = q.reshape(B, H, G, D)
    had_in_kernel = bool(hadamard) and q_transform_in_kernel
    if hadamard and not had_in_kernel:
        # one small GEMM instead of a shared-memory transform in every CTA of the split-K grid
        qk = qk.float() @ _had_matrix(q.device)
    out, lse, _ = load_binary().decode_paged(
        qk.contiguous(), rec1, rec2, gk.float().contiguous(), gv.float().contiguous(),
        page_table, kv_lens, int(max_kv), sm, float(delta), int(recent), int(num_splits), True, had_in_kernel,
        _HAD_LO, _HAD_HI, True, bool(tensor_cores))
    out = out.view(B, Hq, D)
    return (out, lse.view(B, Hq) * math.log(2.0)) if return_lse else out


def decode_paged_ref(q, kv_lens, page_tables, rec1, rec2, gk, gv, sm_scale=None, delta=1.0, hadamard=True, recent=4,
                     num_splits=0):
    """`decode_paged` through the single-sequence kernel, one request at a time (for tests).

    q            [B, Hq, 128] bf16;  kv_lens: list of B ints;  page_tables: list of B int tensors
    Returns out [B, Hq, 128] bf16.
    """
    B, Hq, D = q.shape
    H = gk.numel()
    G = Hq // H
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    out = torch.empty(B, Hq, D, device=q.device, dtype=torch.bfloat16)
    for b in range(B):
        L = kv_lens[b]
        nst = -(-L // PAGE)
        pages = page_tables[b][:nst].to(torch.long)
        ops = {"rec1": _gather(rec1, pages, nst), "rec2": _gather(rec2, pages, nst), "gk": gk, "U": gv,
               "T": L, "sm": sm, "hadamard": hadamard}
        o, _ = decode(q[b].view(H, G, D), ops, delta=delta, recent=recent, num_splits=num_splits, out_bf16=True)
        out[b] = o.reshape(Hq, D)
    return out

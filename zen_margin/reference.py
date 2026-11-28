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

"""Readable PyTorch reference of ZenMargin's number format, operand packing and attention operator.

Needs PyTorch only (CPU or GPU); slow, meant for study and for checking the kernel.

Number format
-------------
NVFP4 = E2M1 codes (magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6; bit 3 = sign) with one E4M3 scale per block of 16
and one tensor scale g per head:  value = code * e4m3(scale) * g.

Every tensor is coded as TWO limbs with the SAME g (limb 2 = code of the residual x - decode(limb 1)), so the
products of any pair of limbs share units and can be added inside one tensor-core accumulator.

Block direction: queries and keys along the 128 channels of a token; values along 16 consecutive KEYS of a
channel (the direction on which the P.V tensor-core product puts its block scale).

Functions
---------
    ops = pack(q, K, V)                 q [H, G, T, 128], K, V [H, T, 128] float (any T; padded to 64 inside)
    out = attention(ops, limbs=1 or 2)  exact causal softmax on the decoded operands
    out = exact_attention(q, K, V)      exact causal softmax on the given tensors
    y   = hadamard(x)                   the 128-point randomized Walsh-Hadamard transform of the packing kernel

`pack` emits byte-for-byte the operands and stage records the CUDA packer writes (`zen_margin.kernel.pack`
without centering and transform), plus the decoded tensors `qd1, qd2, Kd1, Kd2, Vd1, Vd2` that `attention` reads.

What the reference does and does not define
-------------------------------------------
`attention(ops, 1)` and `attention(ops, 2)` are the two end points of the kernel's operator: nothing refined, and
every stage refined.  The kernel additionally rounds the attention weights of a stage to NVFP4 before the P.V
product, and by default drops the second-order score term q2.k2, so it agrees with these references to about
1e-2 (relative L2) where attention is peaked, and to about 8e-2 on flat attention over uncorrelated values, not
to machine precision.  Which stages are refined in between (the margin gate and its
visiting order) is defined by `csrc/attention.cu` and described in `docs/method.md`.
"""
import math

import torch

HEAD_DIM = 128
STAGE = 64                    # keys per stage
ROWS_PER_CTA = 64             # row alignment the kernel asks for (zen_margin.kernel checks it against the binary)
REC = 9216                    # bytes of one limb record of a stage: K tile 4096 | V tile 4096 | K scales 512 | V scales 512

GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
MIDS = (GRID[1:] + GRID[:-1]) / 2


def e4m3_bits(x):
    """Nearest E4M3 code (positive values, saturating at 448) of a non-negative float tensor -> uint8."""
    x = x.double().clamp(min=0.0, max=448.0)
    e = torch.floor(torch.log2(x.clamp(min=2.0 ** -20))).clamp(min=-6, max=8)
    mant = torch.round((x / 2.0 ** e - 1.0) * 8.0)
    up = mant >= 8
    e = torch.where(up, e + 1, e)
    mant = torch.where(up, torch.zeros_like(mant), mant)
    over = (e > 8) | ((e == 8) & (mant > 6))
    e = torch.where(over, torch.full_like(e, 8.0), e)
    mant = torch.where(over, torch.full_like(mant, 6.0), mant)
    normal = ((e + 7) * 8 + mant)
    sub = torch.round(x / 2.0 ** -9)                    # below 2^-6: exponent field 0, value = mant / 8 * 2^-6
    bits = torch.where(x >= 2.0 ** -6, normal, torch.where(sub >= 8, torch.full_like(sub, 8.0), sub))
    return bits.to(torch.uint8)


def e4m3_val(bits):
    b = bits.to(torch.int64)
    e, mant = b >> 3, (b & 7).double()
    return torch.where(e == 0, mant / 8.0 * 2.0 ** -6, (1.0 + mant / 8.0) * 2.0 ** (e.double() - 7)).float()


def quant(x, g):
    """x [..., nblk, 16], g broadcastable to x[..., 0, 0] -> (codes uint8 [..., nblk, 16], scale bits [..., nblk], decoded)."""
    amax = x.abs().amax(-1)
    sb = e4m3_bits(amax / 6.0 / g)
    dq = (e4m3_val(sb) * g)[..., None]
    y = torch.where(dq > 0, x / dq.clamp(min=1e-30), torch.zeros_like(x))
    idx = torch.bucketize(y.abs().clamp(max=6.0), MIDS.to(x.device))
    neg = (y < 0) & (idx > 0)
    code = (idx | (neg.to(idx.dtype) << 3)).to(torch.uint8)
    dec = GRID.to(x.device)[idx] * torch.where(neg, -1.0, 1.0) * dq
    return code, sb, dec


def two_limbs(x, g):
    """-> ((codes, scales, decoded) of x, (codes, scales, decoded) of the residual), both with tensor scale g."""
    c1, s1, d1 = quant(x, g)
    c2, s2, d2 = quant(x - d1, g)
    return (c1, s1, d1), (c2, s2, d2)


def hadamard(x, seed=0):
    """Orthogonal 128-point randomized Walsh-Hadamard transform  x @ (diag(sign) H_128) / sqrt(128)  along the last
    dimension, with the sign vector of the packing kernel (seed 0).  Applied to queries and (centred) keys alike it
    leaves every inner product q.k unchanged."""
    g = torch.Generator().manual_seed(seed)
    sg = (torch.randint(0, 2, (HEAD_DIM,), generator=g).to(x.device).float() * 2.0 - 1.0)
    y = x.float() * sg
    n = HEAD_DIM
    h = 1
    while h < n:
        y = y.view(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack([a + b, a - b], dim=-2).reshape(*x.shape)
        h <<= 1
    return (y / math.sqrt(n)).to(x.dtype)


def hadamard_sign_bits(seed=0):
    """The sign vector of `hadamard` as two 64-bit masks (bit i set = channel i negated), as the kernel takes it."""
    g = torch.Generator().manual_seed(seed)
    sg = torch.randint(0, 2, (HEAD_DIM,), generator=g).tolist()  # 0 -> -1, 1 -> +1
    lo = hi = 0
    for i in range(64):
        if sg[i] == 0:
            lo |= (1 << i)
        if sg[64 + i] == 0:
            hi |= (1 << i)
    return lo, hi


def _nib(code):
    """codes [..., 2n] -> bytes [..., n]: element 2i in the low nibble, 2i + 1 in the high one."""
    return code[..., 0::2] | (code[..., 1::2] << 4)


def _maps():
    """Byte permutations of a stage record (the swizzled shared-memory layouts the kernel's ldmatrix loads expect)."""
    kn, kb = [0] * 4096, [0] * 4096
    ksn = [0] * 512
    for r in range(64):
        l = r & 31
        n = r - l + (l // 8) * 2 + ((l % 8) // 2) * 8 + l % 2
        for blk in range(8):
            ksn[r * 8 + blk] = n * 8 + blk
            for i in range(8):
                o = ((r * 4 + blk // 2) ^ (r & 7)) * 16 + (blk & 1) * 8 + i
                kn[o], kb[o] = n, blk * 8 + i
    vsrc, vss = [0] * 4096, [0] * 512
    for ch in range(128):
        for grp in range(4):
            vss[(((ch // 16) * 8 + ch % 8) * 2 + (ch // 8) % 2) * 4 + grp] = ch * 4 + grp
            for i in range(8):
                o = ((ch * 2 + grp // 2) ^ ((ch % 8) // 4)) * 16 + (grp & 1) * 8 + i
                vsrc[o] = ch * 32 + grp * 8 + i
    natn = [r - (r & 31) + ((r & 31) // 8) * 2 + (((r & 31) % 8) // 2) * 8 + (r & 31) % 2 for r in range(64)]
    t = lambda a: torch.tensor(a, dtype=torch.long)  # noqa: E731
    return t(kn) * 64 + t(kb), t(ksn), t(vsrc), t(vss), t(natn)


_KSRC, _KSS, _VSRC, _VSS, _NATN = _maps()


def _key_record(kc, ks, vc, vs):
    """kc [H, nst, 64, 8, 16] codes, ks [H, nst, 64, 8]; vc [H, nst, 128, 4, 16] codes (keys), vs [H, nst, 128, 4]."""
    H, nst = kc.shape[:2]
    dev = kc.device
    kby = _nib(kc.flatten(-2)).reshape(H, nst, 4096)[..., _KSRC.to(dev)]
    ksc = ks.reshape(H, nst, 512)[..., _KSS.to(dev)]
    vby = _nib(vc.flatten(-2)).reshape(H, nst, 4096)[..., _VSRC.to(dev)]
    vsc = vs.reshape(H, nst, 512)[..., _VSS.to(dev)]
    return torch.cat([kby, vby, ksc, vsc], -1).contiguous()


def _padded_len(T):
    al = math.lcm(STAGE, ROWS_PER_CTA)
    return -(-T // al) * al


def pack(q, K, V, sm_scale=None, band=False):
    """q [H, G, T, 128], K, V [H, T, 128] (any float dtype).  Rows of the kernel = g * Tpad + t.
    band: also emit the top-band operands (limb 2 of channels 112..127 joins the cheap pass)."""
    H, G, T, D = q.shape
    assert D == HEAD_DIM and K.shape == (H, T, D) and V.shape == (H, T, D)
    Tp = _padded_len(T)
    pad = lambda x: torch.nn.functional.pad(x.float(), (0, 0, 0, Tp - T))  # noqa: E731
    qf, Kf, Vf = pad(q), pad(K), pad(V)
    sm = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    gq = (qf.abs().amax((1, 2, 3)) / (6.0 * 448.0)).clamp(min=1e-30)
    gk = (Kf.abs().amax((1, 2)) / (6.0 * 448.0)).clamp(min=1e-30)
    gv = (Vf.abs().amax((1, 2)) / (6.0 * 448.0)).clamp(min=1e-30)
    ql = two_limbs(qf.reshape(H, G * Tp, 8, 16), gq[:, None, None])
    kl = two_limbs(Kf.reshape(H, Tp // 64, 64, 8, 16), gk[:, None, None, None])
    vl = two_limbs(Vf.reshape(H, Tp // 64, 4, 16, 128).permute(0, 1, 4, 2, 3), gv[:, None, None, None])   # [H, nst, ch, grp, 16 keys]
    ops = {"H": H, "G": G, "T": T, "Tp": Tp, "band": band, "hadamard": False,
           "ss": (sm * math.log2(math.e) * gq * gk).float().contiguous(),
           "U": gv.float().contiguous(), "gk": gk.float().contiguous(), "sm": sm}
    for i, (qq, kk, vv) in enumerate(zip(ql, kl, vl), 1):
        ops[f"q{i}"] = _nib(qq[0].flatten(-2)).contiguous()
        ops[f"q{i}s"] = qq[1].contiguous()
        ops[f"rec{i}"] = _key_record(kk[0], kk[1], vv[0], vv[1])
        ops[f"qd{i}"] = qq[2].reshape(H, G, Tp, D)
        ops[f"Kd{i}"] = kk[2].reshape(H, Tp, D)
        ops[f"Vd{i}"] = vv[2].permute(0, 1, 3, 4, 2).reshape(H, Tp, D)
    ops["qx"] = ops["qxs"] = torch.empty(0, dtype=torch.uint8, device=q.device)
    if band:
        b1, b2 = ops["q1"][..., 56:64], ops["q2"][..., 56:64]
        ops["qx"] = torch.cat([torch.zeros_like(b1), b2, b1, b2], -1).contiguous()
        s1, s2 = ops["q1s"][..., 7:8], ops["q2s"][..., 7:8]
        ops["qxs"] = torch.cat([torch.zeros_like(s1), s2, s1, s2], -1).contiguous()
        nat = _NATN.to(q.device)
        k2b = _nib(kl[1][0].flatten(-2))[:, :, nat, 56:64]                  # [H, nst, 64 record rows, 8]: k2 block 7
        k1s67 = kl[0][1][:, :, nat, 6:8]                                    # [H, nst, 64, 2]: k1 scales blocks 6,7
        k2s7 = kl[1][1][:, :, nat, 7:8]                                     # [H, nst, 64, 1]: k2 scale block 7
        # Packed uint32 scales per tile row, interleaved as [4 tile-pairs, 8 groups, 2 tiles (even/odd), 4 bytes] = 256 B
        nst = Tp // 64
        sb4 = torch.cat([k1s67, k2s7, k2s7], -1).view(H, nst, 4, 2, 8, 4).permute(0, 1, 2, 4, 3, 5).reshape(H, nst, 256)
        ops["rec1"] = torch.cat([ops["rec1"], torch.cat([k2b, k2b], -1).flatten(-2), sb4], -1).contiguous()
    return ops


def _k8_map():
    src = [0] * 8192
    for r in range(64):
        x, t, j = r // 8, (r % 8) // 2, r % 2
        n = 32 * (x // 4) + 4 * ((x // 2) % 2) + 2 * (x % 2) + 8 * t + j        # tile_nat(x, t) + j
        for u in range(8):
            for b in range(16):
                src[(r * 8 + (u ^ (r % 8))) * 16 + b] = n * 128 + u * 16 + b
    return torch.tensor(src, dtype=torch.long)


_K8SRC = _k8_map()


def pack_k8(q, K, V, sm_scale=None):
    """Operands of the 8-bit-key baseline kernel (K8V4-wide): INT8 queries (one scale per row) and keys (one scale
    per key), NVFP4 values (one limb, as limb 1 of `pack`)."""
    H, G, T, D = q.shape
    Tp = _padded_len(T)
    pad = lambda x: torch.nn.functional.pad(x.float(), (0, 0, 0, Tp - T))  # noqa: E731
    qf, Kf, Vf = pad(q), pad(K), pad(V)
    sm = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    nst = Tp // 64
    qs = qf.abs().amax(-1).clamp(min=1e-30) / 127.0
    q8 = torch.round(qf / qs[..., None]).clamp(-127, 127).to(torch.int8)
    ks = Kf.abs().amax(-1).clamp(min=1e-30) / 127.0
    k8 = torch.round(Kf / ks[..., None]).clamp(-127, 127).to(torch.int8)
    gv = (Vf.abs().amax((1, 2)) / (6.0 * 448.0)).clamp(min=1e-30)
    vc, vs, vd = quant(Vf.reshape(H, nst, 4, 16, 128).permute(0, 1, 4, 2, 3), gv[:, None, None, None])
    dev = q.device
    ktile = k8.reshape(H, nst, 64 * 128).view(torch.uint8)[..., _K8SRC.to(dev)]
    vby = _nib(vc.flatten(-2)).reshape(H, nst, 4096)[..., _VSRC.to(dev)]
    vsc = vs.reshape(H, nst, 512)[..., _VSS.to(dev)]
    ksb = ks.reshape(H, nst, 64).float().contiguous().view(torch.uint8)
    return {"H": H, "G": G, "T": T, "Tp": Tp, "sm": sm,
            "q8": q8.reshape(H, G * Tp, D).contiguous(), "q8s": (qs * sm * math.log2(math.e)).reshape(H, G * Tp).float().contiguous(),
            "rec8": torch.cat([ktile, vby, vsc, ksb], -1).contiguous(), "U": gv.float().contiguous(),
            "qd": q8.float() * qs[..., None], "Kd": k8.float() * ks[..., None], "Vd": vd.permute(0, 1, 3, 4, 2).reshape(H, Tp, D)}


def exact_attention(q, K, V, sm_scale=None, rows=1024):
    """Exact causal softmax attention in float64: q [H, G, T, 128], K, V [H, T, 128] -> [H, G, T, 128] float32."""
    H, G, T, D = q.shape
    sm = 1.0 / math.sqrt(D) if sm_scale is None else sm_scale
    q, K, V = q.double(), K.double(), V.double()
    out = torch.empty(H, G, T, D, dtype=torch.float32, device=q.device)
    for a in range(0, T, rows):
        b = min(T, a + rows)
        s = torch.einsum("hgrd,htd->hgrt", q[:, :, a:b], K) * sm
        keep = torch.arange(T, device=q.device)[None, :] <= torch.arange(a, b, device=q.device)[:, None]
        out[:, :, a:b] = torch.einsum("hgrt,htd->hgrd", torch.softmax(s.masked_fill(~keep, float("-inf")), -1), V).float()
    return out


def attention(ops, limbs=1, rows=1024):
    """Exact causal softmax attention on the decoded operands of `pack` (or `pack_k8`).

    limbs = 1       limb 1 of Q, K and V: the kernel with nothing refined
    limbs = 2       both limbs of Q, K and V: the kernel with every stage refined
    limbs = "band"  the cheap pass of the band kernel: limb 2 only on channels 112..127, values limb 1
    """
    T = ops["T"]
    if "qd" in ops:                 # 8-bit-key baseline operands
        q, K, V = ops["qd"].reshape(ops["H"], ops["G"], ops["Tp"], HEAD_DIM), ops["Kd"], ops["Vd"]
    elif limbs == "band":
        mk = torch.zeros(HEAD_DIM, device=ops["qd1"].device)
        mk[112:] = 1.0
        q, K, V = ops["qd1"] + ops["qd2"] * mk, ops["Kd1"] + ops["Kd2"] * mk, ops["Vd1"]
    else:
        q = ops["qd1"] + (ops["qd2"] if limbs == 2 else 0)
        K = ops["Kd1"] + (ops["Kd2"] if limbs == 2 else 0)
        V = ops["Vd1"] + (ops["Vd2"] if limbs == 2 else 0)
    return exact_attention(q[:, :, :T], K[:, :T], V[:, :T], sm_scale=ops["sm"], rows=rows)

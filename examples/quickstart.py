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

"""Install check: pack, prefill attention and decoding, compared with the PyTorch reference and exact attention.

    python examples/quickstart.py

Synthetic tensors, 2 key/value heads with 4 query heads each, head_dim 128.  The script prints

    1. packing        the CUDA packer against the PyTorch packer, byte by byte (1000 tokens)
    2. end points     kernel with nothing refined against the one-limb reference, and with everything refined
                      against the two-limb reference (relative L2; about 1e-2, see zen_margin/reference.py)
    3. margin gate    8192 tokens with a dominant first key, a common key offset and planted keys: error against
                      exact attention and share of tile-stages refined, for several windows and with and without
                      the conditioning of the packer (key centring, Hadamard transform)
    4. decoding       one decoding step over the packed records of 3. against exact attention
    5. baseline       the 8-bit-key kernel (K8V4-wide) against its own reference

and fails with an assertion if the kernel and the reference disagree.  At 8192 tokens a quarter of the tile-stages
is refined at the smallest window: the 16 newest stages are visited first, before the running maximum is known.
The share falls with the context length (see docs/results/speed.md).
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import zen_margin  # noqa: E402
from zen_margin import reference  # noqa: E402

HEADS, GROUPS, TOKENS, DIM = 2, 4, 1000, 128
LONG = 8192


def rel(x, ref):
    return ((x.float() - ref.float()).norm() / ref.float().norm()).item()


def synthetic(device, band=False):
    """Keys and values with a different scale per channel; queries = a diffuse part plus, for half of the rows, a
    planted earlier key.  band: give the last 16 channels most of the energy, as a spectral basis would."""
    K = torch.randn(HEADS, TOKENS, DIM, device=device) * (1.0 + 2.0 * torch.rand(HEADS, 1, DIM, device=device))
    V = torch.randn(HEADS, TOKENS, DIM, device=device) * (0.5 + torch.rand(HEADS, 1, DIM, device=device))
    q = 0.6 * torch.randn(HEADS, GROUPS, TOKENS, DIM, device=device)
    target = (torch.rand(HEADS, GROUPS, TOKENS, device=device) * torch.arange(TOKENS, device=device)).long()
    planted = torch.rand(HEADS, GROUPS, TOKENS, device=device) < 0.5
    keys = K[:, None].expand(HEADS, GROUPS, TOKENS, DIM)
    q = q + planted[..., None] * 0.35 * torch.gather(keys, 2, target[..., None].expand(HEADS, GROUPS, TOKENS, DIM))
    if band:
        scale = torch.ones(DIM, device=device)
        scale[112:] = 4.0
        K, q = K * scale, q * scale
    return q, K, V


def peaked(device, T=LONG):
    """A long prompt in the style of language-model activations: the first key attracts every query (as the first
    token of real prompts does), half of the queries are also correlated with one earlier key, and all keys share
    an offset."""
    K = 0.5 * torch.randn(HEADS, T, DIM, device=device) * (1.0 + 2.0 * torch.rand(HEADS, 1, DIM, device=device))
    V = torch.randn(HEADS, T, DIM, device=device) * (0.5 + torch.rand(HEADS, 1, DIM, device=device))
    q = 0.5 * torch.randn(HEADS, GROUPS, T, DIM, device=device)
    sink = torch.randn(HEADS, 1, DIM, device=device)
    K[:, 0] = 1.5 * sink[:, 0]
    q = q + 0.3 * sink[:, None]
    target = (torch.rand(HEADS, GROUPS, T, device=device) * torch.arange(T, device=device)).long()
    planted = torch.rand(HEADS, GROUPS, T, device=device) < 0.5
    keys = K[:, None].expand(HEADS, GROUPS, T, DIM)
    q = q + planted[..., None] * 0.3 * torch.gather(keys, 2, target[..., None].expand(HEADS, GROUPS, T, DIM))
    return q, K + 3.0 * torch.randn(HEADS, 1, DIM, device=device), V


def same_nibbles(a, b):
    """E2M1 codes 0 and 8 are +0 and -0: compare with both mapped to +0."""
    def norm(x):
        lo, hi = x & 0x0F, (x >> 4) & 0x0F
        lo = torch.where((lo & 7) == 0, torch.zeros_like(lo), lo)
        hi = torch.where((hi & 7) == 0, torch.zeros_like(hi), hi)
        return lo | (hi << 4)
    return (norm(a) != norm(b)).float().mean().item()


def check_packing(q, K, V, band):
    ref_ops = reference.pack(q, K, V, band=band)
    ops = zen_margin.pack(q, K, V, band=band)
    worst = 0.0
    for name in ("ss", "U"):
        worst = max(worst, (ref_ops[name] - ops[name]).abs().max().item() / ref_ops[name].abs().max().item())
    codes = max(same_nibbles(ref_ops[n], ops[n]) for n in ("q1", "q2") + (("qx",) if band else ()))
    scales = max((ref_ops[n] != ops[n]).float().mean().item() for n in ("q1s", "q2s") + (("qxs",) if band else ()))
    out_ref, _ = zen_margin.attend(ref_ops, delta=1.0)
    out_cuda, _ = zen_margin.attend(ops, delta=1.0)
    agree = rel(out_cuda, out_ref)
    print(f"  band={int(band)}: scales rel {worst:.1e}, query codes differing {codes:.6f}, query block scales differing "
          f"{scales:.6f}, attention on both packings rel {agree:.6f}")
    assert worst < 1e-5 and agree < 2e-3, "CUDA packer and PyTorch packer disagree"
    return ref_ops


def main():
    device = torch.device("cuda")
    print(f"ZenMargin quickstart on {torch.cuda.get_device_name(device)}, PyTorch {torch.__version__}")
    torch.manual_seed(0)
    q, K, V = synthetic(device)
    exact = reference.exact_attention(q, K, V)

    print("1. packing: CUDA packer vs PyTorch packer")
    ops = check_packing(q, K, V, band=False)
    check_packing(*synthetic(device, band=True), band=True)

    print("2. end points of the operator: kernel vs reference on the decoded operands")
    ref1, ref2 = reference.attention(ops, 1), reference.attention(ops, 2)
    out, _ = zen_margin.attend(ops, refine=False)
    one = rel(out, ref1)
    print(f"  nothing refined     vs one-limb reference: {one:.4f}   (vs exact {rel(out, exact):.4f}; reference vs exact {rel(ref1, exact):.4f})")
    out, stats = zen_margin.attend(ops, delta=1e9)
    two = rel(out, ref2)
    print(f"  everything refined  vs two-limb reference: {two:.4f}   (vs exact {rel(out, exact):.4f}; reference vs exact {rel(ref2, exact):.4f})")
    assert torch.isfinite(out).all() and one < 0.05 and two < 0.05, "kernel and reference disagree"

    print(f"3. margin gate, {LONG} tokens: error vs exact attention (share of tile-stages refined)")
    ql, Kl, Vl = peaked(device)
    exact_long = reference.exact_attention(ql, Kl, Vl)
    mu = Kl[:, :min(2048, LONG)].float().mean(1).contiguous()
    windows = (("one limb", -1.0, False), ("delta 0.5", 0.5, True), ("delta 1", 1.0, True), ("delta 2", 2.0, True),
               ("everything", 1e9, True))
    print(f"  {'':<19}" + "".join(f"{name:>17}" for name, _, _ in windows))
    errors = {}
    for name, kwargs in (("plain", {}), ("centred", {"mu_k": mu}), ("centred + Hadamard", {"mu_k": mu, "hadamard": True})):
        conditioned = zen_margin.pack(ql, Kl, Vl, **kwargs)
        cells = []
        for label, delta, refine in windows:
            out, stats = zen_margin.attend(conditioned, delta=delta, refine=refine)
            assert torch.isfinite(out).all()
            errors[name, label] = rel(out, exact_long)
            cells.append(f"{errors[name, label]:.4f} ({stats[1].item() / max(1, stats[0].item()):4.0%})")
        print(f"  {name:<19}" + "".join(f"{c:>17}" for c in cells))
    assert errors["centred + Hadamard", "delta 1"] < 0.6 * errors["centred + Hadamard", "one limb"], "refinement had no effect"
    assert errors["centred", "delta 1"] < errors["plain", "delta 1"], "key centring had no effect"

    print("4. decoding: one step over the packed records of 3. (centred + Hadamard)")
    q_new = ql[:, :, -1].contiguous()                                       # [H, G, 128]: a query that sees every key
    scores = torch.einsum("hgd,htd->hgt", q_new.double(), Kl.double()) / DIM ** 0.5
    exact_new = torch.einsum("hgt,htd->hgd", torch.softmax(scores, -1), Vl.double()).float()
    for delta, refine in ((-1.0, False), (1.0, True), (2.0, True)):
        out, stats = zen_margin.decode(q_new, conditioned, delta=delta, refine=refine, out_bf16=False)
        visited, refined = stats.tolist()
        label = "one limb" if not refine else f"delta {delta:3.1f}"
        print(f"  {label:<9}: vs exact {rel(out, exact_new):.4f}   ({refined / max(1, visited):.1%} of stages refined)")
        assert torch.isfinite(out).all()

    print("5. 8-bit-key baseline kernel (K8V4-wide)")
    ref_k8 = reference.pack_k8(q, K, V)
    out_k8 = zen_margin.attend_k8(zen_margin.pack_k8(q, K, V))
    base = rel(out_k8, reference.attention(ref_k8))
    print(f"  vs its reference: {base:.4f}   (vs exact {rel(out_k8, exact):.4f})")
    assert base < 0.05, "baseline kernel and its reference disagree"
    print("all checks passed")


if __name__ == "__main__":
    main()

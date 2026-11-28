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

"""Micro-benchmark: one layer of causal prefill attention, and one decoding step, against the context length.

    python examples/bench.py [--heads 8] [--groups 4] [--lengths 8192,16384,32768,65536] [--decode]

Synthetic bf16 tensors in the geometry of a language model layer (default Llama-3.1-8B: 8 key/value heads, 4 query
heads each, head_dim 128), with one dominant first key (the "BOS sink" of real models) so that the share of
refined stages is of the order seen on real activations.  Times are medians measured with CUDA events and are
END TO END: key centring, Hadamard transform, quantisation and packing are inside the timed call.

    SDPA        torch.nn.functional.scaled_dot_product_attention in bf16 (is_causal, enable_gqa)
    K8V4-wide   8-bit keys and queries, 4-bit values, in the same kernel design
    1-limb      one-limb NVFP4 attention with centring and the Hadamard transform (nothing refined)
    d=1, d=2    ZenMargin-FWHT with margin window 1 and 2 logits

The numbers of the paper are measured on activations of real models, which this script does not need; synthetic
tensors give the same kernel throughput when the refined share is similar.  Run it on an otherwise idle GPU; the
4-bit kernels draw enough power to reach the power limit of an RTX 5090, so sustained and burst timings differ.
"""
import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import zen_margin  # noqa: E402

DIM = 128


def median_ms(fn, warmup=5, calls=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = [torch.cuda.Event(enable_timing=True) for _ in range(calls)]
    stop = [torch.cuda.Event(enable_timing=True) for _ in range(calls)]
    for i in range(calls):
        start[i].record()
        fn()
        stop[i].record()
    torch.cuda.synchronize()
    times = sorted(a.elapsed_time(b) for a, b in zip(start, stop))
    return times[len(times) // 2]


def synthetic(H, G, T, device):
    torch.manual_seed(0)
    K = (torch.randn(H, T, DIM, device=device) * 0.9).bfloat16().contiguous()
    V = (torch.randn(H, T, DIM, device=device) * 0.8).bfloat16().contiguous()
    q = (0.7 * torch.randn(H, G, T, DIM, device=device)).bfloat16().contiguous()
    K[:, 0, :] = (K[:, 0, :].float() + 3.5).bfloat16()               # first key attracts every query
    q[..., :16] = (q[..., :16].float() + 2.2).bfloat16()
    K[:, 0, :16] = (K[:, 0, :16].float() + 2.5).bfloat16()
    return q, K, V


def bench_prefill(H, G, lengths, device, calls):
    print(f"prefill, one layer: {H} key/value heads x {G} query heads, head_dim {DIM}; ms end to end (speed-up over SDPA)")
    print(f"{'tokens':>7} {'SDPA':>9} {'K8V4-wide':>16} {'1-limb':>16} {'d=1':>16} {'d=2':>16} {'refined d=1':>12} {'TFLOPS d=1':>11}")
    for T in lengths:
        q, K, V = synthetic(H, G, T, device)
        mu = K[:, :min(2048, T)].float().mean(1).contiguous()
        sdpa = median_ms(lambda: F.scaled_dot_product_attention(q.reshape(1, H * G, T, DIM), K[None], V[None],
                                                                is_causal=True, enable_gqa=True), calls=max(5, calls // 2))
        k8 = median_ms(lambda: zen_margin.attend_k8(zen_margin.pack_k8(q, K, V, mu_k=mu), out_bf16=True), calls=calls)

        def zen(delta, refine):
            ops = zen_margin.pack(q, K, V, mu_k=mu, hadamard=True)
            return zen_margin.attend(ops, delta=delta, refine=refine, out_bf16=True)

        one = median_ms(lambda: zen(-1.0, False), calls=calls)
        d1 = median_ms(lambda: zen(1.0, True), calls=calls)
        d2 = median_ms(lambda: zen(2.0, True), calls=calls)
        stats = zen(1.0, True)[1].tolist()
        # causal attention: 2 products (Q.K and P.V) of 2 * 128 flops over T^2 / 2 query-key pairs per query head
        tflops = 4 * DIM * (T * T / 2) * H * G / (d1 * 1e-3) / 1e12
        cell = lambda ms: f"{ms:8.2f} ({sdpa / ms:4.2f}x)"  # noqa: E731
        print(f"{T:>7} {sdpa:>9.2f} {cell(k8):>16} {cell(one):>16} {cell(d1):>16} {cell(d2):>16} "
              f"{stats[1] / max(1, stats[0]):>12.1%} {tflops:>11.0f}")
        del q, K, V
        torch.cuda.empty_cache()


def bench_decode(H, G, lengths, device, calls):
    print(f"decoding, one step of one layer: {H} key/value heads x {G} query heads; microseconds (speed-up over SDPA)")
    print(f"{'keys':>7} {'SDPA':>9} {'1-limb':>18} {'d=1':>18} {'refined d=1':>12} {'GB/s d=1':>9}")
    for T in lengths:
        q, K, V = synthetic(H, G, T, device)
        mu = K[:, :min(2048, T)].float().mean(1).contiguous()
        ops = zen_margin.pack(q, K, V, mu_k=mu, hadamard=True)
        q_new = q[:, :, -1].contiguous()
        del q
        sdpa = 1e3 * median_ms(lambda: F.scaled_dot_product_attention(q_new.reshape(1, H * G, 1, DIM), K[None], V[None],
                                                                      enable_gqa=True), warmup=10, calls=calls)
        one = 1e3 * median_ms(lambda: zen_margin.decode(q_new, ops, delta=-1.0, refine=False), warmup=10, calls=calls)
        d1 = 1e3 * median_ms(lambda: zen_margin.decode(q_new, ops, delta=1.0), warmup=10, calls=calls)
        visited, refined = zen_margin.decode(q_new, ops, delta=1.0)[1].tolist()
        share = refined / max(1, visited)
        gbs = H * T * 144.0 * (1.0 + share) / (d1 * 1e-6) / 1e9          # bytes of rec1 and of the fetched part of rec2
        cell = lambda us: f"{us:9.1f} ({sdpa / us:4.2f}x)"  # noqa: E731
        print(f"{T:>7} {sdpa:>9.1f} {cell(one):>18} {cell(d1):>18} {share:>12.1%} {gbs:>9.0f}")
        del K, V, ops
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--heads", type=int, default=8, help="key/value heads")
    parser.add_argument("--groups", type=int, default=4, help="query heads per key/value head")
    parser.add_argument("--lengths", default="8192,16384,32768,65536")
    parser.add_argument("--calls", type=int, default=20)
    parser.add_argument("--decode", action="store_true", help="also time one decoding step")
    args = parser.parse_args()
    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    print(f"ZenMargin bench on {torch.cuda.get_device_name(device)}, PyTorch {torch.__version__}")
    bench_prefill(args.heads, args.groups, lengths, device, args.calls)
    if args.decode:
        bench_decode(args.heads, args.groups, lengths, device, max(args.calls, 30))


if __name__ == "__main__":
    main()

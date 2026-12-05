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

"""Python interface to the ZenMargin kernels (sources in `csrc/`, binary in `_bin/`).

    from zen_margin import pack, attend, decode

    ops = pack(q, K, V, mu_k=mu, hadamard=True)     # once per prompt and layer: quantise, centre, transform, pack
    out, stats = attend(ops, delta=1.0)             # causal prefill attention of the whole prompt
    out, stats = decode(q_new, ops, delta=1.0)      # one decoding step over the same packed records

What the calls compute
----------------------
`pack` writes every query, key and value as two NVFP4 limbs that share one scale per head (limb 2 is the code of
what limb 1 left over), and lays keys and values out as two records per stage of 64 keys: `rec1` (limb 1) and
`rec2` (limb 2), 144 bytes per key each.  With `mu_k` the keys are centred first, with `hadamard=True` queries
and keys go through a fixed orthogonal 128-point randomized Walsh-Hadamard transform; both happen inside the
packing kernel and leave the attention scores unchanged (up to a per-query constant that softmax removes).

`attend` is causal softmax attention of all tokens of the prompt.  Every stage is scored with limb 1 only.  A
16-row query tile refines a stage, adding the limb-2 score terms and the limb-2 values, when some row's best
limb-1 score in that stage lies within `delta` logits of that row's running maximum of limb-1 scores.  No key is
dropped and nothing is stored in 16 bits.  `refine=False` (or `delta < 0`) is plain one-limb NVFP4 attention.

`decode` is one decoding step (one query token per head) over the records `pack` produced: no re-quantisation and
no re-packing between prefill and decoding.  It reads `rec1`, and `rec2` only for the stages its gate flags.

`pack_kv_chunk` appends newly generated tokens to preallocated records with fixed (calibrated) scales, so a
cache can grow during generation without touching what is already stored.

`pack_k8` / `attend_k8` are the 8-bit-key baseline in the same kernel design (K8V4-wide: INT8 Q.K, NVFP4 P.V).

Tensors
-------
    q            [H, G, T, 128]   H key/value heads, G query heads per key/value head (GQA), T tokens
    K, V         [H, T, 128]
    mu_k         [H, 128] float32, optional key mean (the paper uses the mean of the first min(T, 2048) keys)
    attend ->    out [H, G, T, 128] (bf16 with out_bf16=True, else float32), stats int32 [4]
    decode: q    [H, G, 128];  ->  out [H, G, 128], stats int32 [2] (stages visited, stages refined)

bf16 and float32 inputs are read as they are; other dtypes are converted to float32.  A batch of B sequences of
equal length is B * H heads.  T is padded to a multiple of 64 inside.  `stats` of `attend` counts tile-stages
visited, tile-stages flagged, thread-block stages with a limb-2 fetch, and tile-stages that received the top band.

Limits
------
    head_dim   128
    prompt     at most 262,144 tokens per call (4096 stages)
    decode     G in {4, 6, 7, 8} (the group sizes the decoding kernel is instantiated for)
    device     compute capability 12.0; versions in `_bin/BUILD_INFO.txt`
"""
import importlib.util
import math
import os
import sys
import sysconfig

import torch

from .reference import HEAD_DIM, REC, ROWS_PER_CTA, STAGE, hadamard_sign_bits

_NAME = "_zen_margin"
DECODE_GROUPS = (4, 6, 7, 8)     # query heads per key/value head the decoding kernel is instantiated for
_BIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_bin")
_binary = None
_HAD_LO, _HAD_HI = hadamard_sign_bits(0)


def load_binary():
    """Import the extension module (once): the one built for this Python by `build.sh`, else the prebuilt one.
    For the prebuilt module PyTorch must be the build listed in `_bin/BUILD_INFO.txt`; `import torch` has
    already loaded the libraries it links against."""
    global _binary
    if _binary is None:
        names = sorted(n for n in os.listdir(_BIN_DIR) if n.startswith(_NAME + ".") and n.endswith(".so"))
        if not names:
            raise ImportError(f"no kernel module in {_BIN_DIR}; build it with build.sh")
        own = _NAME + sysconfig.get_config_var("EXT_SUFFIX")
        if own in names:
            names = [own]
        spec = importlib.util.spec_from_file_location(_NAME, os.path.join(_BIN_DIR, names[0]))
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ImportError as error:
            raise ImportError(
                f"the ZenMargin kernel module could not be loaded with Python {sys.version.split()[0]} and "
                f"PyTorch {torch.__version__}; the prebuilt one needs the versions listed in "
                f"{_BIN_DIR}/BUILD_INFO.txt, for other versions run build.sh"
            ) from error
        assert (module.REC, module.ROWS_PER_CTA) == (REC, ROWS_PER_CTA)
        _binary = module
    return _binary


def _padded_len(T):
    al = math.lcm(STAGE, ROWS_PER_CTA)
    return -(-T // al) * al


def _same_dtype(*tensors):
    first = tensors[0].contiguous()
    if first.dtype not in (torch.bfloat16, torch.float32):
        first = first.float()
    return [first] + [t.contiguous().to(first.dtype) for t in tensors[1:]]


def _mu(mu_k, H, device):
    if mu_k is None:
        return torch.empty(0, device=device, dtype=torch.float32)
    return mu_k.float().reshape(H, HEAD_DIM).contiguous()


def pack(q, K, V, sm_scale=None, band=False, mu_k=None, hadamard=False):
    """Quantise and pack the operands of one prompt: q [H, G, T, 128], K, V [H, T, 128] (bf16 or float32, CUDA).

    mu_k      [H, 128] key mean subtracted from every key before quantisation (None: no centring)
    hadamard  apply the fixed 128-point randomized Walsh-Hadamard transform to queries and keys
    band      also emit the top-band operands (ZenMargin-Band; expects queries and keys rotated so that the
              channels 112..127 carry the leading principal directions)
    sm_scale  score scale, default 1 / sqrt(128)

    Returns a dict: the query operands (`q1, q1s, q2, q2s, qx, qxs, ss`, only `attend` needs them), the key/value
    cache (`rec1, rec2` [H, T/64, 9216] uint8 and the scales `gk, U` [H]) and the geometry.
    """
    H, G, T, D = q.shape
    assert D == HEAD_DIM and K.shape == (H, T, D) and V.shape == (H, T, D)
    Tp = _padded_len(T)
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    q, K, V = _same_dtype(q, K, V)
    q1, q1s, q2, q2s, rec1, rec2, qx, qxs, ss, gv, gk = load_binary().pack(
        q, K, V, sm, bool(band), Tp, _mu(mu_k, H, q.device), bool(hadamard), _HAD_LO, _HAD_HI)
    return {"H": H, "G": G, "T": T, "Tp": Tp, "band": band, "hadamard": hadamard, "sm": sm,
            "q1": q1, "q1s": q1s, "q2": q2, "q2s": q2s, "rec1": rec1, "rec2": rec2,
            "qx": qx, "qxs": qxs, "ss": ss, "U": gv, "gk": gk}


def pack_q(q, gk, sm_scale=None, hadamard=False, tp=None):
    """Quantise queries q [H, G, T, 128] into two limbs against fixed per-head key scales gk [H] (the `gk` that
    `pack` returns, or calibrated scales used with `pack_kv_chunk`).  Returns the query operands of `attend`
    (`q1, q1s, q2, q2s, ss`) and the padded length `Tp`."""
    H, G, T, D = q.shape
    assert D == HEAD_DIM
    Tp = _padded_len(T) if tp is None else int(tp)
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    q1, q1s, q2, q2s, ss = load_binary().pack_q(q.contiguous(), gk.float().reshape(H).contiguous(), sm, Tp,
                                                bool(hadamard), _HAD_LO, _HAD_HI)
    return {"q1": q1, "q1s": q1s, "q2": q2, "q2s": q2s, "ss": ss, "Tp": Tp, "T": T, "G": G, "sm": sm}


def attend(ops, delta=1.0, refine=True, recent=16, out_bf16=False, base=0, band_delta=1e9, return_lse=False,
           page_table=None):
    """Causal prefill attention of the packed prompt.  Returns (out [H, G, T, 128], stats).

    delta       margin window in logits: a stage is refined for a 16-row tile when some row's best limb-1 score in
                the stage is within `delta` of the row's running limb-1 maximum (delta < 0: nothing is refined)
    refine      False: one-limb NVFP4 attention, `rec2` is not read
    recent      number of newest stages visited first (then the others, oldest first)
    band_delta  band operands only: add the top band where the plain score is within this many logits of the row's
                running maximum (default: everywhere)
    """
    lse = torch.empty(ops["H"], ops["G"] * ops["Tp"], device=ops["q1"].device, dtype=torch.float32) if return_lse \
        else torch.empty(0, device=ops["q1"].device, dtype=torch.float32)
    out, stats = load_binary().attend(ops["q1"], ops["q1s"], ops["q2"], ops["q2s"], ops["rec1"], ops["rec2"],
                                      ops["qx"], ops["qxs"], ops["ss"], ops["U"],
                                      float(delta), ops["T"], ops["Tp"], base, recent, refine, out_bf16, float(band_delta),
                                      lse, page_table if page_table is not None else lse.new_empty(0, dtype=torch.int32))
    out = out.view(ops["H"], ops["G"], ops["Tp"], HEAD_DIM)[:, :, :ops["T"]]
    if return_lse:   # natural-log units, sm_scale included, over the centred keys
        return out, stats, (lse.view(ops["H"], ops["G"], ops["Tp"])[:, :, :ops["T"]] * math.log(2.0))
    return out, stats


def decode(q, ops, delta=1.0, recent=4, num_splits=0, refine=True, out_bf16=True, return_lse=False, t_start=None):
    """One decoding step over the packed cache of `pack` (keys `rec1, rec2, gk, U, T, sm, hadamard` of `ops`).

    q           [H, G, 128] bf16 or float32, the untransformed query (centring needs nothing on the query side; the
                Hadamard transform is applied inside when the cache was packed with it)
    delta       margin window in logits, as in `attend`
    recent      the newest `recent` stages are always read with both limbs (the running maximum is anchored on
                stage 0 and the newest stage before the scan)
    num_splits  splits of the key range per head (0: chosen from the cache length)
    return_lse  also return log2-sum-exp of the scores [H, G], for an exact merge with keys held elsewhere (those
                keys must have the same mu_k subtracted, and are scored with the untransformed query)
    t_start     optional int32 [H]: first valid key of each head (left padding)

    Returns (out [H, G, 128], stats) or (out, stats, lse).
    """
    if q.dim() != 3 or q.shape[1] not in DECODE_GROUPS or q.shape[2] != HEAD_DIM:
        raise ValueError(f"decode: q must be [H, G, {HEAD_DIM}] with G in {DECODE_GROUPS}, got {tuple(q.shape)}")
    q = q.contiguous()
    ts = torch.empty(0, device=q.device, dtype=torch.int32) if t_start is None else t_start.int().reshape(q.shape[0]).contiguous()
    out, stats, lse = load_binary().decode(q, ops["rec1"], ops["rec2"], ops["gk"], ops["U"], ops["T"], float(ops["sm"]),
                                           float(delta), int(recent), int(num_splits), bool(refine),
                                           bool(ops.get("hadamard", False)), _HAD_LO, _HAD_HI, bool(out_bf16), ts)
    return (out, stats, lse) if return_lse else (out, stats)


def pack_kv_chunk(K, V, rec1, rec2, gk, gv, stage_off, mu_k=None, hadamard=False):
    """Pack K, V [H, T_chunk, 128] into preallocated rec1, rec2 [H, capacity, 9216] from stage `stage_off` on, with
    fixed per-head scales gk, gv [H] (and optional mu_k).  Records already stored are not touched."""
    H, T_chunk, D = K.shape
    assert D == HEAD_DIM and V.shape == (H, T_chunk, D)
    K, V = _same_dtype(K, V)
    load_binary().pack_kv_chunk(K, V, rec1, rec2, gk.float().reshape(H).contiguous(), gv.float().reshape(H).contiguous(),
                                int(stage_off), _mu(mu_k, H, K.device), bool(hadamard), _HAD_LO, _HAD_HI)


def pack_k8(q, K, V, sm_scale=None, mu_k=None):
    """Operands of the 8-bit-key baseline kernel (K8V4-wide): same arguments as `pack`."""
    H, G, T, D = q.shape
    assert D == HEAD_DIM and K.shape == (H, T, D) and V.shape == (H, T, D)
    Tp = _padded_len(T)
    sm = 1.0 / math.sqrt(D) if sm_scale is None else float(sm_scale)
    q, K, V = _same_dtype(q, K, V)
    q8, q8s, rec8, U = load_binary().pack_k8(q, K, V, sm, Tp, _mu(mu_k, H, q.device))
    return {"H": H, "G": G, "T": T, "Tp": Tp, "sm": sm, "q8": q8, "q8s": q8s, "rec8": rec8, "U": U}


def attend_k8(ops, recent=16, out_bf16=False, base=0):
    """Causal prefill attention of the 8-bit-key baseline.  Returns out [H, G, T, 128]."""
    out = load_binary().attend_k8(ops["q8"], ops["q8s"], ops["rec8"], ops["U"], ops["T"], ops["Tp"], base, recent, out_bf16)
    return out.view(ops["H"], ops["G"], ops["Tp"], HEAD_DIM)[:, :, :ops["T"]]

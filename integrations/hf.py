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

"""ZenMargin-Cache for Hugging Face `transformers` causal language models.

    from integrations.hf import ZenMarginCache, ZenMargin, greedy_generate

    tokens = greedy_generate(model, input_ids, max_new_tokens=64, eos_token_ids={tok.eos_token_id})

or, with the pieces in the open:

    cache = ZenMarginCache(model.config.num_hidden_layers)
    with ZenMargin(model, cache, delta=1.0):
        hidden = model.model(input_ids=input_ids, past_key_values=cache, use_cache=True).last_hidden_state
        ...decoding steps with past_key_values=cache...

What it does
------------
Inside the `with` block every call of `torch.nn.functional.scaled_dot_product_attention` made by the model's
decoder layers is replaced:

  * prefill (the whole prompt in one forward pass): the layer's keys are centred with the mean of the first
    min(T, 2048) keys, queries and keys go through the fixed Hadamard transform, everything is packed into two-limb
    NVFP4 records and the prefill kernel computes the attention.  The layer keeps the packed records and the
    scales; the bf16 keys and values of the prompt are not stored.
  * decoding (one new token per forward pass): the decoding kernel attends to the packed prompt.  The keys and
    values of the tokens generated so far are kept in bf16 in a small tail, attended exactly, and merged with the
    prompt part through the log-sum-exp of both parts.

Scope
-----
  * Models whose attention goes through `F.scaled_dot_product_attention` once per decoder layer and forward pass,
    with head dimension 128 (for example Llama-3.1-8B, Qwen2.5-3B/7B, Phi-4-mini).  Decoding additionally needs
    4, 6, 7 or 8 query heads per key/value head.
  * The prompt is prefilled in ONE forward pass of at least 2 tokens; chunked prefill and a second prompt on top
    of an existing cache are not supported and raise an error.
  * Batches: sequences of equal length without padding (the attention mask is not consulted).
  * The bf16 tail grows by one token per decoding step and is never flushed into the packed records in this
    integration; it is meant for answers of up to a few hundred tokens.  (The kernel-side building block for
    flushing, `zen_margin.pack_kv_chunk`, is included.)
  * The patch is process-wide while the `with` block is active: do not run other attention modules inside it.

Uses the cache-layer interface of `transformers` (`Cache`, `CacheLayerMixin`); tested with 5.20.2.
"""
import math
import os
import sys

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import zen_margin  # noqa: E402

_LOG2E = 1.4426950408889634
_QUERY_KEYS = ("q1", "q1s", "q2", "q2s", "qx", "qxs", "ss")


class ZenMarginCacheLayer(CacheLayerMixin):
    """Key/value cache of one layer: the packed prompt, and the bf16 keys and values of generated tokens."""

    is_sliding = False
    is_croppable = False

    def __init__(self):
        super().__init__()
        self.prefill_len = 0
        self.ops = None       # packed prompt: rec1, rec2, gk, U and geometry (see zen_margin.pack)
        self.mu = None        # [B * Hkv, 128] float32, key mean subtracted before packing
        self.k_tail = None    # [B, Hkv, generated, D] bf16
        self.v_tail = None

    def lazy_initialization(self, key_states, value_states):
        self.dtype, self.device = key_states.dtype, key_states.device
        self.is_initialized = True

    def update(self, key_states, value_states, *args, **kwargs):
        if not self.is_initialized:
            # prefill: hand the prompt's keys and values to the attention call, which packs them; keep nothing here
            self.lazy_initialization(key_states, value_states)
            self.prefill_len = key_states.shape[-2]
            B, Hkv, _, D = key_states.shape
            self.k_tail = torch.empty((B, Hkv, 0, D), dtype=key_states.dtype, device=key_states.device)
            self.v_tail = torch.empty((B, Hkv, 0, D), dtype=value_states.dtype, device=value_states.device)
            return key_states, value_states
        self.k_tail = torch.cat([self.k_tail, key_states], dim=-2)
        self.v_tail = torch.cat([self.v_tail, value_states], dim=-2)
        return self.k_tail, self.v_tail

    def get_mask_sizes(self, query_length):
        return self.get_seq_length() + query_length, 0

    def get_seq_length(self):
        if not self.is_initialized:
            return 0
        return self.prefill_len + (0 if self.k_tail is None else self.k_tail.shape[-2])

    def get_max_length(self):
        return -1

    def reset(self):
        self.prefill_len = 0
        self.ops = None
        self.mu = None
        self.k_tail = None
        self.v_tail = None
        self.is_initialized = False
        super().reset()


class ZenMarginCache(Cache):
    """Drop-in `transformers` cache that holds the prompt as packed two-limb NVFP4 records."""

    def __init__(self, num_layers):
        super().__init__(layers=[ZenMarginCacheLayer() for _ in range(num_layers)])

    def kv_bytes(self):
        """Bytes held for keys and values: packed records, scales, key means and the bf16 tail."""
        total = 0
        for layer in self.layers:
            tensors = [layer.mu, layer.k_tail, layer.v_tail]
            if layer.ops is not None:
                tensors += [layer.ops["rec1"], layer.ops["gk"], layer.ops["U"]]
                if layer.ops["rec2"] is not layer.ops["rec1"]:
                    tensors.append(layer.ops["rec2"])
            total += sum(t.numel() * t.element_size() for t in tensors if torch.is_tensor(t))
        return total


class ZenMargin:
    """Context manager that routes the model's attention through the ZenMargin kernels and `cache`.

    delta     margin window in logits (1.0 and 2.0 are the settings of the paper)
    refine    False: one-limb NVFP4 attention; limb 2 is then not kept in the cache
    hadamard  apply the fixed Hadamard transform to queries and keys (ZenMargin-FWHT)
    """

    def __init__(self, model, cache, delta=1.0, refine=True, hadamard=True):
        config = model.config
        self.cache = cache
        self.layers = config.num_hidden_layers
        self.kv_heads = config.num_key_value_heads
        self.groups = config.num_attention_heads // self.kv_heads
        head_dim = config.hidden_size // config.num_attention_heads
        if head_dim != 128:
            raise ValueError(f"the kernels need head dimension 128, this model has {head_dim}")
        self.delta, self.refine, self.hadamard = float(delta), bool(refine), bool(hadamard)
        self.original = F.scaled_dot_product_attention
        self.slot = 0
        self.busy = False
        self.decode_stages = [0, 0]      # stages visited, stages refined, summed over decoding steps and layers

    def _kv(self, x, B, T, D):
        """[B, Hkv or Hq, T, D] -> [B * Hkv, T, D] (models that repeat keys and values per query head: take one)."""
        H, G = self.kv_heads, self.groups
        if x.shape[1] == H * G and G > 1:
            x = x.reshape(B, H, G, T, D)[:, :, 0]
        return x.reshape(B * H, T, D)

    def _prefill(self, query, key, value, layer):
        B, Hq, T, D = query.shape
        H, G = self.kv_heads, self.groups
        q = query.reshape(B * H, G, T, D).bfloat16().contiguous()
        K = self._kv(key, B, T, D).bfloat16().contiguous()
        V = self._kv(value, B, T, D).bfloat16().contiguous()
        mu = K[:, :min(2048, T), :].float().mean(1).contiguous()
        ops = zen_margin.pack(q, K, V, mu_k=mu, hadamard=self.hadamard)
        out, _ = zen_margin.attend(ops, delta=self.delta if self.refine else -1.0, refine=self.refine, out_bf16=True)
        for name in _QUERY_KEYS:
            ops.pop(name, None)
        if not self.refine:
            ops["rec2"] = ops["rec1"]            # limb 2 is never read
        layer.ops, layer.mu = ops, mu
        return out.reshape(B, Hq, T, D).to(query.dtype)

    def _decode(self, query, k_tail, v_tail, layer):
        B, Hq, _, D = query.shape
        H, G = self.kv_heads, self.groups
        q = query.reshape(B * H, G, D).bfloat16().contiguous()
        out_pre, stats, lse_pre = zen_margin.decode(q, layer.ops, delta=self.delta if self.refine else -1.0, recent=4, refine=self.refine,
                                                   out_bf16=False, return_lse=True)
        visited, refined = stats.tolist()
        self.decode_stages[0] += visited
        self.decode_stages[1] += refined
        tail = k_tail.shape[2]
        if tail <= 0:
            return out_pre.reshape(B, Hq, 1, D).to(query.dtype)
        # generated tokens: exact attention on the bf16 tail, with the same key mean subtracted, in log2 units
        kt = self._kv(k_tail, B, tail, D).float() - layer.mu[:, None, :]
        vt = self._kv(v_tail, B, tail, D).float()
        s_tail = torch.einsum("hgd,htd->hgt", q.float(), kt) * (_LOG2E / math.sqrt(D))
        m_tail = s_tail.amax(-1)
        p_tail = torch.exp2(s_tail - m_tail[..., None])
        l_tail = p_tail.sum(-1)
        lse_tail = m_tail + torch.log2(l_tail.clamp(min=1e-30))
        out_tail = torch.einsum("hgt,htd->hgd", p_tail / l_tail[..., None].clamp(min=1e-30), vt)
        # merge the two parts with their softmax masses
        m_both = torch.maximum(lse_pre, lse_tail)
        w_pre, w_tail = torch.exp2(lse_pre - m_both), torch.exp2(lse_tail - m_both)
        out = (w_pre[..., None] * out_pre + w_tail[..., None] * out_tail) / (w_pre + w_tail)[..., None].clamp(min=1e-30)
        return out.reshape(B, Hq, 1, D).to(query.dtype)

    def __enter__(self):
        def patched(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
            if self.busy:
                return self.original(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, **kwargs)
            self.busy = True
            try:
                layer = self.cache.layers[self.slot % self.layers]
                self.slot += 1
                if query.shape[2] > 1:
                    if layer.ops is not None or query.shape[2] != key.shape[2]:
                        raise NotImplementedError("ZenMargin-Cache: the prompt must be prefilled in one forward pass")
                    return self._prefill(query, key, value, layer)
                if layer.ops is None:
                    raise NotImplementedError("ZenMargin-Cache: the prompt must have at least 2 tokens")
                return self._decode(query, key, value, layer)
            finally:
                self.busy = False

        F.scaled_dot_product_attention = patched
        return self

    def __exit__(self, *exc):
        F.scaled_dot_product_attention = self.original

    def decode_refined_share(self):
        """Share of (stage, head) visits of the decoding kernel that read the limb-2 record."""
        return self.decode_stages[1] / max(1, self.decode_stages[0])


@torch.no_grad()
def greedy_generate(model, input_ids, max_new_tokens, eos_token_ids=(), delta=1.0, refine=True, hadamard=True,
                    return_cache=False):
    """Greedy decoding of one sequence with a ZenMargin-Cache: input_ids [1, T] on the model's device.

    Runs the decoder stack (`model.model`) and applies `model.lm_head` to the last position only, so the logits of
    the whole prompt are never materialised.  Returns the list of generated token ids (and the cache)."""
    T = input_ids.shape[1]
    cache = ZenMarginCache(model.config.num_hidden_layers)
    with ZenMargin(model, cache, delta=delta, refine=refine, hadamard=hadamard):
        hidden = model.model(input_ids=input_ids, past_key_values=cache, use_cache=True).last_hidden_state
        token = model.lm_head(hidden[:, -1:, :]).argmax(-1)
        generated = [token.item()]
        for step in range(1, max_new_tokens):
            if generated[-1] in eos_token_ids:
                break
            position = torch.tensor([[T + step - 1]], device=input_ids.device, dtype=torch.long)
            hidden = model.model(input_ids=token, position_ids=position, past_key_values=cache, use_cache=True).last_hidden_state
            token = model.lm_head(hidden[:, -1:, :]).argmax(-1)
            generated.append(token.item())
    return (generated, cache) if return_cache else generated

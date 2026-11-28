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

"""Long-context generation with a ZenMargin-Cache, next to the model's own bf16 attention.

    python examples/generate.py --model meta-llama/Llama-3.1-8B-Instruct [--tokens 32000] [--delta 1.0]

Builds a retrieval prompt of about `--tokens` tokens (numbered filler sentences with one "magic number" sentence
hidden in the middle, then a question for it), runs greedy decoding once with the model as it is and once with
`integrations.hf.greedy_generate`, and prints both answers, the time to the first token, the decoding speed and
the size of the key/value cache.  Needs `transformers` and a model with head dimension 128 and 4, 6, 7 or 8 query
heads per key/value head (see integrations/hf.py).

What to expect: the time to the first token and the cache size fall; the decoding speed of ONE sequence does
not rise, because a step through `transformers` is dominated by framework overhead (see docs/known_issues.md).
Qwen2.5-3B-Instruct, 30K-token prompt, RTX 5090: first token 1.88 s -> 1.09 s, cache 1.02 GiB -> 0.58 GiB,
decoding 22 -> 19 tokens/s, both answers correct.
"""
import argparse
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from integrations.hf import ZenMargin, ZenMarginCache  # noqa: E402

MAGIC = "7 4 1 9 3 6"


def build_prompt(tokenizer, tokens):
    filler = "The grass is green. The sky is blue. The sun is yellow. Here we go. There and back again. "
    needle = f"The special magic number for the lighthouse is {MAGIC}. "
    per_block = len(tokenizer(filler, add_special_tokens=False).input_ids)
    blocks = max(2, tokens // per_block)
    text = filler * (blocks // 2) + needle + filler * (blocks - blocks // 2)
    question = "What is the special magic number for the lighthouse mentioned in the text above? Answer with the number only."
    messages = [{"role": "user", "content": text + "\n\n" + question}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt", return_dict=True).input_ids


@torch.no_grad()
def greedy(model, input_ids, max_new_tokens, eos, cache):
    """Greedy decoding through `model.model` and `model.lm_head`; returns (tokens, seconds to first token, tokens/s)."""
    T = input_ids.shape[1]
    torch.cuda.synchronize()
    start = time.perf_counter()
    hidden = model.model(input_ids=input_ids, past_key_values=cache, use_cache=True).last_hidden_state
    token = model.lm_head(hidden[:, -1:, :]).argmax(-1)
    torch.cuda.synchronize()
    first = time.perf_counter() - start
    generated = [token.item()]
    start = time.perf_counter()
    for step in range(1, max_new_tokens):
        if generated[-1] in eos:
            break
        position = torch.tensor([[T + step - 1]], device=input_ids.device, dtype=torch.long)
        hidden = model.model(input_ids=token, position_ids=position, past_key_values=cache, use_cache=True).last_hidden_state
        token = model.lm_head(hidden[:, -1:, :]).argmax(-1)
        generated.append(token.item())
    torch.cuda.synchronize()
    speed = (len(generated) - 1) / max(1e-9, time.perf_counter() - start)
    return generated, first, speed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Hugging Face model id or local directory")
    parser.add_argument("--tokens", type=int, default=32000, help="approximate prompt length")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--delta", type=float, default=1.0, help="margin window in logits")
    parser.add_argument("--skip-bf16", action="store_true", help="do not run the bf16 baseline (it may not fit at 64K)")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    input_ids = build_prompt(tokenizer, args.tokens).to("cuda")
    vocab = tokenizer.get_vocab()
    eos = {tokenizer.eos_token_id} | {vocab[t] for t in ("<|eot_id|>", "<|im_end|>", "<|end|>") if t in vocab}
    layers = model.config.num_hidden_layers
    print(f"{args.model}: prompt of {input_ids.shape[1]} tokens on {torch.cuda.get_device_name(0)}; expected answer: {MAGIC}")

    if not args.skip_bf16:
        cache = DynamicCache()
        tokens, first, speed = greedy(model, input_ids, args.max_new_tokens, eos, cache)
        kv = sum(layer.keys.numel() * layer.keys.element_size() + layer.values.numel() * layer.values.element_size() for layer in cache.layers)
        print(f"bf16       first token {first:6.2f} s, {speed:6.1f} tokens/s, key/value cache {kv / 2 ** 30:5.2f} GiB: "
              f"{tokenizer.decode(tokens, skip_special_tokens=True)!r}")
        del cache
        torch.cuda.empty_cache()

    warm = ZenMarginCache(layers)                                                  # first-call set-up of the kernels
    with ZenMargin(model, warm, delta=args.delta):
        greedy(model, input_ids[:, :256], 2, eos, warm)
    del warm
    cache = ZenMarginCache(layers)
    with ZenMargin(model, cache, delta=args.delta) as context:
        tokens, first, speed = greedy(model, input_ids, args.max_new_tokens, eos, cache)
    print(f"ZenMargin  first token {first:6.2f} s, {speed:6.1f} tokens/s, key/value cache {cache.kv_bytes() / 2 ** 30:5.2f} GiB: "
          f"{tokenizer.decode(tokens, skip_special_tokens=True)!r}   ({context.decode_refined_share():.1%} of decoding stages refined)")


if __name__ == "__main__":
    main()

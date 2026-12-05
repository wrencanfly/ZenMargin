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
"""Write the fixed quantisation scales SGLang's `--attention-backend zenmargin` needs for a model.

    python -m zen_margin.sglang_calibrate --model Qwen/Qwen3-8B --text a.txt b.txt --out qwen3-8b.pt
    SGLANG_ZENMARGIN_CALIB=qwen3-8b.pt python -m sglang.launch_server --model Qwen/Qwen3-8B --attention-backend zenmargin

It starts SGLang in calibration mode (attention computed exactly, SGLANG_ZENMARGIN_CALIBRATE=<out>), prefills
`--prompts` prompts of `--tokens` tokens cut from the given text files, and stops the server. Per layer and key/value
head the file holds the largest key and value scale seen, times `--headroom`, and the mean key. Use long prompts of
ordinary text, as long as the contexts you will serve: on Qwen3-8B, scales from 32K-token prompts are up to 1.6x those
from 8K-token prompts.
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request


def _wait_ready(port, proc, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"the SGLang server exited with code {proc.returncode}")
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("the SGLang server did not become ready")


def _prompts(model, files, n, tokens):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    ids = []
    for f in files:
        ids += tok(open(f, errors="ignore").read(), add_special_tokens=False)["input_ids"]
    if len(ids) < n * tokens:
        raise ValueError(f"the text has {len(ids)} tokens; {n} prompts of {tokens} need {n * tokens}")
    step = len(ids) // n
    return [ids[i * step:i * step + tokens] for i in range(n)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", nargs="+", required=True, help="text files to cut the prompts from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=32768)
    ap.add_argument("--headroom", type=float, default=2.0)
    ap.add_argument("--port", type=int, default=30777)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("server_args", nargs=argparse.REMAINDER, help="extra launch_server arguments after --")
    a = ap.parse_args(argv)

    prompts = _prompts(a.model, a.text, a.prompts, a.tokens)
    env = dict(os.environ, SGLANG_ZENMARGIN_CALIBRATE=os.path.abspath(a.out), SGLANG_ZENMARGIN_HEADROOM=str(a.headroom))
    extra = [x for x in a.server_args if x != "--"]
    cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", a.model, "--port", str(a.port),
           "--attention-backend", "zenmargin", "--disable-radix-cache",
           # one chunk per prompt; SGLang wants a multiple of the page size (64)
           "--chunked-prefill-size", str(-(-a.tokens // 64) * 64),
           "--max-running-requests", "1", "--skip-server-warmup",
           # a few prefills only: no CUDA graphs (a prefill graph sized for a whole long prompt does not fit)
           "--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"] + extra
    if "--mem-fraction-static" not in extra:
        # one whole long prompt per forward needs activation memory beyond the usual chunk
        cmd += ["--mem-fraction-static", "0.7"]
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    try:
        _wait_ready(a.port, proc, a.timeout)
        for i, ids in enumerate(prompts):
            body = json.dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 1}}).encode()
            req = urllib.request.Request(f"http://127.0.0.1:{a.port}/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=a.timeout).read()
            print(f"calibration prompt {i + 1}/{len(prompts)}: {len(ids)} tokens", flush=True)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=120)
    if not os.path.exists(a.out):
        raise RuntimeError(f"{a.out} was not written")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

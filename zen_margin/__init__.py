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

"""ZenMargin: margin-refined two-limb FP4 attention for long-context language models.

    pack, attend, decode, pack_kv_chunk     the CUDA kernels (zen_margin.kernel; sources in csrc/)
    pack_k8, attend_k8                      the 8-bit-key baseline in the same kernel design (K8V4-wide)
    reference                               readable PyTorch reference of the format and the operator
    exact_attention                         float64 causal softmax attention, for comparisons

`zen_margin.reference` needs PyTorch only.  The kernel functions load the binary in `zen_margin/_bin` on first
use; see `_bin/BUILD_INFO.txt` for the versions it requires.
"""
from . import reference
from .kernel import attend, attend_k8, decode, load_binary, pack, pack_k8, pack_kv_chunk
from .reference import exact_attention

__all__ = ["pack", "attend", "decode", "pack_kv_chunk", "pack_k8", "attend_k8", "load_binary", "reference", "exact_attention"]

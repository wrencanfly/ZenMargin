#!/bin/bash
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

# Build the kernel module zen_margin/_bin/_zen_margin<suffix>.so from csrc/.
#
#   bash build.sh
#
#   PYTHON     interpreter with the PyTorch build to link against                     (default: python)
#   CUDA_HOME  CUDA toolkit whose nvcc targets sm_120a and knows the FP4 instructions  (default: /usr/local/cuda)
#   ZM_DEFS    extra compiler definitions for the kernels, for example "-DZM_Q2K2=1"   (default: none)
#
# Compile-time switches (ZM_DEFS):
#   -DZM_Q2K2=1      refined stages also add the second-order score term q2.k2 (default 0: three-term refinement)
#   -DZM_WIDE_K8=0   build the 8-bit-key baseline as the 4-warp kernel instead of the 12-warp one
#
# The prebuilt binary in this repository was built by this script with the nvcc of CUDA 13.2, against the PyTorch
# build named in zen_margin/_bin/BUILD_INFO.txt.  The module uses PyTorch's C++ interface and has to be rebuilt for
# every other PyTorch or Python version.  A GPU is not needed to build.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY=${PYTHON:-python}
CUDA=${CUDA_HOME:-/usr/local/cuda}
DEFS=${ZM_DEFS:-}
SRC="$HERE/csrc"
B="$HERE/build"
OUT="$HERE/zen_margin/_bin"
NAME=_zen_margin

SITE=$($PY -c "import torch, os; print(os.path.dirname(os.path.dirname(torch.__file__)))")
PYINC=$($PY -c "import sysconfig; print(sysconfig.get_paths()['include'])")
PYLIB=$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")
SUFFIX=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
ABI=$($PY -c "import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))")
# the CUDA runtime PyTorch itself loads (pip wheels ship it in nvidia/cuda_runtime); else the toolkit's
RT="$SITE/nvidia/cuda_runtime/lib"
CUDART=$(ls "$RT"/libcudart.so.* 2>/dev/null | head -n 1 || true)
if [ -z "$CUDART" ]; then CUDART=$(ls "$CUDA"/lib64/libcudart.so | head -n 1); fi

rm -rf "$B"; mkdir -p "$B" "$OUT"
cd "$SRC"
# keep absolute paths of this machine out of the module
MAPS="-ffile-prefix-map=$HERE/= -ffile-prefix-map=$SITE/= -ffile-prefix-map=$CUDA/=cuda/ -ffile-prefix-map=$PYINC/=python/"
XMAPS=""; for m in $MAPS; do XMAPS="$XMAPS -Xcompiler $m"; done
HALF="-U__CUDA_NO_HALF_OPERATORS__ -U__CUDA_NO_HALF_CONVERSIONS__ -U__CUDA_NO_BFLOAT16_CONVERSIONS__"
NVFLAGS="-O3 -std=c++17 --use_fast_math -Xcompiler -fPIC -Xcompiler -fvisibility=hidden -Xcompiler -g0 --threads=4 -diag-suppress=174,177,550 -gencode arch=compute_120a,code=sm_120a"

# prefill attention kernel (and the 8-bit-key baseline), packing kernels, decoding kernel
for unit in attention pack decode; do
  "$CUDA/bin/nvcc" $NVFLAGS $XMAPS $HALF $DEFS -I. -I"$CUDA/include" \
    -c $unit.cu -o "$B/$unit.o" > "$B/nvcc_$unit.log" 2>&1 || { grep -n -E "rror" "$B/nvcc_$unit.log" | head -30; exit 1; }
done

# Python binding
c++ -pthread -DNDEBUG -g0 -O3 -fPIC -fvisibility=hidden -Wno-attributes -std=c++17 $MAPS \
  -I. -I"$SITE/torch/include" -I"$SITE/torch/include/torch/csrc/api/include" -I"$CUDA/include" -I"$PYINC" \
  -D_GLIBCXX_USE_CXX11_ABI=$ABI -DTORCH_API_INCLUDE_EXTENSION_H -DTORCH_EXTENSION_NAME=$NAME \
  -c bindings.cpp -o "$B/bindings.o" > "$B/cxx_bindings.log" 2>&1 || { grep -n -E "rror" "$B/cxx_bindings.log" | head -30; exit 1; }

cd "$B"
c++ -pthread -shared -Wl,--as-needed -Wl,--exclude-libs,ALL bindings.o attention.o pack.o decode.o \
  -L"$SITE/torch/lib" -L"$PYLIB" -lc10 -ltorch -ltorch_cpu -ltorch_python "$CUDART" -lc10_cuda -ltorch_cuda \
  -o "$NAME$SUFFIX"
strip --strip-unneeded -R .comment "$NAME$SUFFIX"
cp "$NAME$SUFFIX" "$OUT/"
ls -la "$OUT/$NAME$SUFFIX"
sha256sum "$OUT/$NAME$SUFFIX"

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
"""Build the kernel module with build.sh against the installed PyTorch, then package it.

    pip install --no-build-isolation .          (needs PyTorch and an nvcc that targets sm_120a)

CUDA_HOME selects the toolkit; without it /usr/local/cuda, then PyTorch's notion of CUDA_HOME
(which finds the pip `nvidia-cuda-nvcc` toolkit SGLang installs).
"""
import os
import subprocess
import sys
import sysconfig

from setuptools import setup
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "_zen_margin" + sysconfig.get_config_var("EXT_SUFFIX")


def _cuda_home():
    if os.environ.get("CUDA_HOME"):
        return os.environ["CUDA_HOME"]
    if os.path.exists("/usr/local/cuda/bin/nvcc"):
        return "/usr/local/cuda"
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        raise RuntimeError("no CUDA toolkit found: set CUDA_HOME to a toolkit whose nvcc targets sm_120a")
    return CUDA_HOME


class BuildWithKernels(build_py):
    def run(self):
        env = dict(os.environ, PYTHON=sys.executable, CUDA_HOME=_cuda_home())
        subprocess.check_call(["bash", os.path.join(HERE, "build.sh")], env=env, cwd=HERE)
        super().run()
        # ship only the module built for this interpreter, described by its own BUILD_INFO.txt
        out = os.path.join(self.build_lib, "zen_margin", "_bin")
        for f in os.listdir(out):
            if f.endswith(".so") and f != NAME:
                os.remove(os.path.join(out, f))
        import hashlib
        import platform

        import torch
        so = os.path.join(out, NAME)
        digest = hashlib.sha256(open(so, "rb").read()).hexdigest()
        with open(os.path.join(out, "BUILD_INFO.txt"), "w") as f:
            f.write(
                "ZenMargin kernel module, built from csrc/ by build.sh at package build time\n\n"
                f"file        {NAME}\nsize        {os.path.getsize(so)} bytes\nsha256      {digest}\n"
                f"python      CPython {platform.python_version()}\n"
                f"pytorch     {torch.__version__} (CUDA {torch.version.cuda}); the module links against this build\n"
                f"nvcc        {_cuda_home()}/bin/nvcc, target sm_120a\n"
            )


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


setup(
    cmdclass={"build_py": BuildWithKernels},
    distclass=BinaryDistribution,
    package_data={"zen_margin": ["_bin/*.so", "_bin/BUILD_INFO.txt"]},
)

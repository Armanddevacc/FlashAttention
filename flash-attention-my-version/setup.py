"""
Build the CUDA extension next to attn.py:

    python setup.py build_ext --inplace

BuildExtension stops the build if nvcc and PyTorch have different major CUDA versions.
It also picks the C++ standard this PyTorch needs, so we don't set -std ourselves.
"""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="attn_cuda",
    ext_modules=[
        CUDAExtension(
            name="attn_cuda",  # must match PYBIND11_MODULE in attn_api.cpp
            sources=["csrc/attn_api.cpp", "csrc/attn.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

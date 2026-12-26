"""
Build the CUDA extension next to attn.py:

    python setup.py build_ext --inplace

Same sources and options as the authors' setup.py, for the T4 (sm_75) and the A100 (sm_80).
"""

import subprocess
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"

# Nvidia's library of tensor core building blocks, at the version the authors used
if not (CSRC / "cutlass" / "include").exists():
    subprocess.run(
        ["git", "submodule", "update", "--init", "csrc/cutlass"], cwd=HERE, check=True
    )

# This header moved in later versions of PyTorch
old_generator = (
    Path(torch.__path__[0]) / "include" / "ATen" / "CUDAGeneratorImpl.h"
).exists()
generator_flag = ["-DOLD_GENERATOR_PATH"] if old_generator else []

setup(
    name="flash_attn_cuda",
    ext_modules=[
        CUDAExtension(
            name="flash_attn_cuda",  # the name flash_attn_interface.py imports
            sources=[
                "csrc/fmha_api.cpp",
                "csrc/src/fmha_fprop_fp16_kernel.sm80.cu",
                "csrc/src/fmha_dgrad_fp16_kernel_loop.sm80.cu",
                # block-sparse: unused, but fmha_api.cpp refers to it
                "csrc/src/fmha_block_fprop_fp16_kernel.sm80.cu",
                "csrc/src/fmha_block_dgrad_fp16_kernel_loop.sm80.cu",
            ],
            # absolute paths, or ninja does not find them
            include_dirs=[
                str(CSRC),
                str(CSRC / "src"),
                str(CSRC / "cutlass" / "include"),
            ],
            extra_compile_args={
                "cxx": ["-O3", *generator_flag],
                "nvcc": [
                    "-O3",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "--use_fast_math",
                    "-lineinfo",
                    "--threads",
                    "4",
                    "-gencode",
                    "arch=compute_75,code=sm_75",
                    "-gencode",
                    "arch=compute_80,code=sm_80",
                    *generator_flag,
                ],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

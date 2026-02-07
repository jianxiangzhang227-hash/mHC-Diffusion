import os
import torch
from torch.utils.cpp_extension import load

MHC_ROOT = "/home/aiscuser/hwq/mHC.cu"
SRC_PATH = os.path.join(MHC_ROOT, "src/python/bindings.cu")
INCLUDE_DIR = os.path.join(MHC_ROOT, "src/csrc/include")
KERNELS_DIR = os.path.join(MHC_ROOT, "src/csrc/kernels")

major, minor = torch.cuda.get_device_capability()
arch_flag = f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"

# === H100 专属优化标志 ===
extra_defines = []
if major >= 9:
    # 启用 Hopper 架构的持久化数据加载优化
    extra_defines.append("-DMHC_ENABLE_PDL")

print(f"JIT Compiling mHC.cu for sm_{major}{minor} (H100 Optimized: {major >= 9})...")

mhc_cuda = load(
    name="mhc_cuda",
    sources=[SRC_PATH],
    extra_include_paths=[INCLUDE_DIR, KERNELS_DIR],
    extra_cflags=['-O3', '-D_GLIBCXX_USE_CXX11_ABI=0'] + extra_defines, # 注意：你之前的输出显示 ABI=0
    extra_cuda_cflags=[
        '-O3', '--use_fast_math', '--expt-relaxed-constexpr', arch_flag,
        '-U__CUDA_NO_HALF_OPERATORS__', '-U__CUDA_NO_HALF_CONVERSIONS__', '-U__CUDA_NO_BFLOAT16_CONVERSIONS__'
    ] + extra_defines,
    extra_ldflags=['-lcublas', '-lcublasLt'],
    verbose=False # 调试成功后建议设为 False
)
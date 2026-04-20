import os
import pathlib
import sys

from setuptools import setup

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "scripts"))
from build_cuda_shadow import build_shadow  # noqa: E402

# Override the toolkit discovery if glibc 2.42+ with CUDA <= 13.1.x is in
# play. See scripts/build_cuda_shadow.py for the rationale.
def _need_header_patch() -> bool:
    if sys.platform != "linux":
        return False
    try:
        libc_ver = os.confstr("CS_GNU_LIBC_VERSION").split()[-1]
    except (OSError, AttributeError, IndexError):
        return False
    parts = libc_ver.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (ValueError, IndexError):
        return False
    return (major, minor) >= (2, 42)


def _resolve_cuda_home() -> pathlib.Path | None:
    candidates: list[str] = []
    for env in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(env)
        if value:
            candidates.append(value)
    candidates.extend(["/usr/local/cuda", "/opt/cuda"])
    for path in candidates:
        candidate = pathlib.Path(path)
        if (candidate / "bin" / "nvcc").exists():
            return candidate.resolve()
    return None


if _need_header_patch():
    real_cuda = _resolve_cuda_home()
    if real_cuda is None:
        raise RuntimeError(
            "Could not locate a CUDA toolkit. Set CUDA_HOME to the install "
            "root (the directory containing bin/nvcc)."
        )
    shadow = HERE / "build" / "cuda_shadow"
    if not (shadow / "bin" / "nvcc").exists():
        build_shadow(real_cuda, shadow)
    os.environ["CUDA_HOME"] = str(shadow)
    os.environ["CUDA_PATH"] = str(shadow)
    os.environ["PATH"] = f"{shadow / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"

# Import torch machinery after CUDA_HOME is pinned so it picks up the shadow.
from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402

# The kernel requires sm_80+ (cp.async, bf16/fp16 m16n8k16 mma, libcu++
# annotated_ptr). TORCH_CUDA_ARCH_LIST honored if the caller set it.
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0;8.6;8.9;9.0;9.0+PTX"

setup(
    ext_modules=[
        CUDAExtension(
            name="faster_hadamard_transform",
            sources=[
                "hadamard_transform.cpp",
                "hadamard_transform_cuda.cu",
            ],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": [
                    "-O3",
                    "-lineinfo",
                    "--ptxas-options=--warn-on-local-memory-usage",
                    "--ptxas-options=--warn-on-spills",
                ],
            },
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)

"""Build a symlink-farm shadow of the system CUDA toolkit that patches
`crt/math_functions.h` for glibc >= 2.42 compatibility.

Background
----------
glibc 2.42 declares `rsqrt`/`rsqrtf` in `<bits/mathcalls.h>` with
`noexcept(true)` when `__GLIBC_USE(IEC_60559_FUNCS_EXT_C23)` is on
(effectively always in C++ with `_GNU_SOURCE`). CUDA 13.1's
`crt/math_functions.h` declares the same functions without an exception
specifier, and nvcc's EDG frontend rejects the mismatch as a hard error.

NVIDIA already provides `__NV_IEC_60559_FUNCS_EXCEPTION_SPECIFIER` and uses
it to reconcile `sinpi`/`cospi`, but they missed `rsqrt`/`rsqrtf` in CUDA
13.1. Upstream CUDA 13.2 is expected to fix this. This script works around
the bug without touching system headers: it rebuilds the CUDA toolkit as a
tree of symlinks, then replaces the single problematic header with a patched
copy that adds `noexcept(true)` to the four rsqrt-related declarations.

The shadow is an argument-triggered build step used by setup.py.
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import subprocess
import sys


PATCHES = [
    (
        re.compile(r"(rsqrt\(double x\));"),
        r"\1 noexcept(true);",
    ),
    (
        re.compile(r"(rsqrtf\(float x\));"),
        r"\1 noexcept(true);",
    ),
    (
        re.compile(r"^__func__\(double rsqrt\(double a\)\);", re.MULTILINE),
        "__func__(double rsqrt(double a) noexcept(true));",
    ),
    (
        re.compile(r"^__func__\(float rsqrtf\(float a\)\);", re.MULTILINE),
        "__func__(float rsqrtf(float a) noexcept(true));",
    ),
]


def apply_patches(src: pathlib.Path, dest: pathlib.Path) -> int:
    text = src.read_text()
    applied = 0
    for pattern, replacement in PATCHES:
        text, n = pattern.subn(replacement, text)
        applied += n
    dest.write_text(text)
    return applied


def _mirror_tree(src: pathlib.Path, dst: pathlib.Path) -> None:
    """Replicate `src` into `dst`, directory-for-directory, creating relative
    symlinks for regular files and preserving intra-tree symlinks. External
    (absolute or escaping-relative) symlinks are reproduced verbatim.

    Unlike `cp -as`, intra-tree relative symlinks resolve within `dst` rather
    than back through `src`, so patches applied inside `dst` are visible no
    matter which alias the consumer follows.
    """
    src = src.resolve()
    for src_root, dirs, files in os.walk(src, followlinks=False):
        src_root_path = pathlib.Path(src_root)
        rel = src_root_path.relative_to(src)
        dst_root = dst / rel
        dst_root.mkdir(parents=True, exist_ok=True)

        # Handle symlinked subdirectories: os.walk yields them if followlinks
        # is True; with False they land in `dirs` only if they point at a
        # directory and will not be recursed into. Filter them out of `dirs`
        # and handle them as symlinks in the `files` loop below.
        symlink_dirs = [d for d in dirs if (src_root_path / d).is_symlink()]
        for d in symlink_dirs:
            dirs.remove(d)
        files = list(files) + symlink_dirs

        for name in files:
            src_entry = src_root_path / name
            dst_entry = dst_root / name
            if src_entry.is_symlink():
                link = os.readlink(src_entry)
                os.symlink(link, dst_entry)
            else:
                dst_entry.symlink_to(src_entry)


def build_shadow(real_cuda: pathlib.Path, shadow: pathlib.Path) -> pathlib.Path:
    real_cuda = real_cuda.resolve()
    if shadow.exists():
        shutil.rmtree(shadow)
    shadow.mkdir(parents=True)

    _mirror_tree(real_cuda, shadow)

    # `include` is usually a symlink to `targets/<arch>/include` inside the
    # toolkit. Because the mirror preserves it verbatim, it already resolves
    # to the shadow's own copy via the relative link.
    header_rel = pathlib.Path("targets/x86_64-linux/include/crt/math_functions.h")
    real_header = real_cuda / header_rel
    shadow_header = shadow / header_rel
    if not real_header.exists():
        header_rel = pathlib.Path("include/crt/math_functions.h")
        real_header = real_cuda / header_rel
        shadow_header = shadow / header_rel

    if shadow_header.is_symlink() or shadow_header.exists():
        shadow_header.unlink()
    applied = apply_patches(real_header, shadow_header)
    if applied != len(PATCHES):
        raise RuntimeError(
            f"Expected to apply {len(PATCHES)} rsqrt patches, applied {applied}. "
            "CUDA toolkit header format may have changed."
        )

    return shadow


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: build_cuda_shadow.py <real_cuda_home> <shadow_dir>", file=sys.stderr)
        return 2
    build_shadow(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

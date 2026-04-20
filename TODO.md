# TODO

## Extend to fp32 (tf32 MMA)

The existing kernel is hard-wired to `mma.sync.aligned.m16n8k16.*.f16/bf16`
with 2 × b16 values packed per 32-bit register. An fp32 path would use the
tf32 MMA, which changes enough things that it's effectively a separate
kernel rather than an edit.

What has to change:

- **MMA instruction**: `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`.
  Half the `k` dimension of the current kernel, so twice as many MMA calls
  per 16×16 Hadamard block, or a redesign of the block layout.
- **Register packing**: tf32 is 1 value per 32-bit register (the input is
  fp32 whose low 13 mantissa bits are discarded), not 2. Every `b_frag_all`
  layout, coalesced load shape, `__shfl_xor_sync` pattern, and the
  `int4`-based smem flush assume 2×b16 per register.
- **Hadamard constants**: `fp16_1p`, `bf16_1p`, the `p_p`/`p_n`/`n_p`/`n_n`
  packings, and the `had_16_p1` / `had_16_p2` / `had_16_mask` bit-plane
  tables all encode packed-b16 values. Regenerate for single-fp32-per-register.
- **Transpose**: `movmatrix.sync.aligned.m8n8.trans.b16` is b16-only. The
  fp32 fragment layout after an `m16n8k8` tf32 MMA is different anyway;
  the "free transpose via output-as-next-input" trick needs re-derivation.
- **`cp.async` chunk size**: currently 16 B = 8 × b16 = one full `b_frag`
  per thread. At fp32 that's 4 values, so either shrink the per-thread
  working set or chain two `cp.async` per chunk.
- **Shared memory footprint**: doubles per element; re-tune
  `launch_configs_big` for the new occupancy limits.

Correctness is straightforward once the plumbing works — tf32 has enough
mantissa (10 bits) for H_32768 without meaningful error growth. fp32
inputs would be accepted as-is and quietly truncated to tf32 inside the
tensor core. That behavior should be documented or gated behind an
explicit `tf32=True` flag.

Cost estimate: comparable to the existing fp16/bf16 kernel. A couple of
days of focused work plus correctness sweep plus launch-config retune.

## Extend to fp8 (e4m3 / e5m2)

Uses `mma.sync.aligned.m16n8k32.row.col.f32.{e4m3,e5m2}.{e4m3,e5m2}.f32`
with fp32 accumulation. Bigger changes than the fp32 port, and with a
real open question about whether it's useful.

What has to change:

- **MMA instruction / shape**: `m16n8k32`, so `k` doubles relative to the
  current kernel. Every load path, smem layout, and shuffle pattern is
  keyed off `k=16` right now.
- **Register packing**: 4 × fp8 per 32-bit register.
- **Accumulator dtype**: fp32 out of the tensor core, not fp8. So between
  successive recursive Hadamard stages the result has to be downcast
  fp32 → fp8 before feeding the next MMA. Each downcast loses precision.
- **Hadamard constant tables**: regenerate for fp8 bit patterns. Both
  e4m3 and e5m2 can represent the `±1 · 2^(-n/2)` values the kernel uses
  for the small range the recursion actually exercises, but each format
  needs its own table.
- **Operand range**: the per-stage output of `H_16` grows by √16 = 4 in
  worst case. Fine for e4m3 (max ≈ 448) and e5m2 (max ≈ 57344), but the
  accumulated-precision issue below is the real concern.

**Open question: is fp8 actually usable at large sizes?** H_32768 stacks
~15 recursive MMA steps. Each one does fp32 accumulate, then downcast
back to 8-bit operands for the next step. Relative error from the
downcast is ~2^-3 for e4m3 (3 explicit mantissa bits) and ~2^-2 for e5m2.
Even if rounding is unbiased, after 15 stages the signal is probably
drowned. Plausibly useful for H ≤ 256 (two tiers of 16×16) where only
one downcast is in the critical path, unclear above that.

Suggested scoping if we do this:

1. Build the path to support H_16–H_256 first (single-tier and two-tier).
2. Measure error vs. an fp32 reference at each size.
3. Only extend past 256 if the error envelope is still acceptable; else
   cap the dtype at whatever size actually behaves, and error out above.

Cost: larger than fp32. The precision-measurement loop is most of the
work, not the kernel itself.

## Smaller items

- Verify on a wider spread of SM versions (A100 sm_80, sm_89 Ada,
  sm_90 Hopper). Current hardware-tested table only has RTX 3080 sm_86.
- `test.py` OOMs the H_32768 case on ~2 GiB-free GPUs because the scipy
  reference matrix is 4 GiB of fp32 on-device. Either skip when free
  memory is insufficient, or materialize the reference on CPU and stream
  comparisons.

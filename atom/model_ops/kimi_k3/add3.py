# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""A row tail's two residual adds in one kernel (ATOM_KIMI_K3_ROW_TAIL_ADD3)."""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    _HAS_TRITON = False

if _HAS_TRITON:

    @triton.jit
    def _bf16_rne(x):
        """fp32 ``x`` rounded to BF16 to nearest even, as c10::BFloat16 rounds
        it (NaN -> 0x7FC0), returned as the fp32 value it now holds."""
        bits = x.to(tl.uint32, bitcast=True)
        u = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        u = tl.where((bits & 0x7FFFFFFF) > 0x7F800000, 0x7FC00000, u)
        return u.to(tl.float32, bitcast=True)

    @triton.jit
    def _add3_kernel(a_ptr, b_ptr, c_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(a_ptr + offs, mask=m).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=m).to(tl.float32)
        c = tl.load(c_ptr + offs, mask=m).to(tl.float32)
        # (a + b) rounded to BF16 first, as the first torch add rounds it; the
        # stored value already is a BF16 one, so its final cast is exact.
        y = _bf16_rne(_bf16_rne(a + b) + c)
        tl.store(o_ptr + offs, y.to(tl.bfloat16), mask=m)


_BLOCK = 4096


def add3_(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = (a + b) + c`` with both sums rounded to BF16: the bits of
    ``torch.add(a + b, c, out=out)`` (a NaN comes out as 0x7FC0), reading each input once and writing
    ``out`` once. Same-shape contiguous BF16 tensors; elsewhere (or without
    Triton / on CPU) it runs those two torch adds."""
    same = all(
        t.shape == out.shape and t.dtype == torch.bfloat16 and t.is_contiguous()
        for t in (a, b, c, out)
    )
    if not (_HAS_TRITON and out.is_cuda and same):
        return torch.add(a + b, c, out=out)
    n = out.numel()
    if n:
        _add3_kernel[(triton.cdiv(n, _BLOCK),)](
            a, b, c, out, n, BLOCK=_BLOCK, num_warps=8
        )
    return out

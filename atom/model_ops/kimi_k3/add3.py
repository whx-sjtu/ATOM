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
    def _add3_kernel(a_ptr, b_ptr, c_ptr, o_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        m = offs < n
        a = tl.load(a_ptr + offs, mask=m).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=m).to(tl.float32)
        c = tl.load(c_ptr + offs, mask=m).to(tl.float32)
        # Round a + b to the output dtype first, as the first torch add does.
        ab = (a + b).to(o_ptr.dtype.element_ty).to(tl.float32)
        tl.store(o_ptr + offs, (ab + c).to(o_ptr.dtype.element_ty), mask=m)


_BLOCK = 4096


def add3_(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out = (a + b) + c`` with both sums rounded to ``out``'s dtype: the bits
    of ``torch.add(a + b, c, out=out)``, reading each input once and writing
    ``out`` once. Same-shape, same-dtype, contiguous tensors; elsewhere (or
    without Triton / on CPU) it runs those two torch adds."""
    same = all(
        t.shape == out.shape and t.dtype == out.dtype and t.is_contiguous()
        for t in (a, b, c)
    )
    if not (_HAS_TRITON and out.is_cuda and same and out.is_contiguous()):
        return torch.add(a + b, c, out=out)
    n = out.numel()
    if n:
        _add3_kernel[(triton.cdiv(n, _BLOCK),)](
            a, b, c, out, n, BLOCK=_BLOCK, num_warps=8
        )
    return out

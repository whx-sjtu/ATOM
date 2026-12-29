# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_K3_MOE_KCONCAT's launches at K3.1's widths: SiTU (Triton and situ.hip)
and AITER's HIP RMSNorm write their columns of the [T, 6144 + 3584] buffer with the
bits of their own outputs; the one GEMM over both is the FP64 sum rounded once."""

import pytest
import torch
from aiter.ops.rmsnorm import rmsnorm, rmsnorm2d_fwd
from aiter.tuned_gemm import tgemm

from atom.model_ops import k31_small
from atom.model_ops.kimi_k3.activations import situ_and_mul

T, SHARED, LATENT, HIDDEN = 2048, 6144, 3584, 7168
BF = {"dtype": torch.bfloat16, "device": "cuda"}


def _buffer():
    return torch.full((T, SHARED + LATENT), float("nan"), **BF)


@pytest.mark.arch("gfx950")
@pytest.mark.parametrize("small", ["", "situ"])
def test_situ_into_its_columns_is_bit_identical(small):
    k31_small.install(torch.device("cuda"), small)
    try:
        x = torch.randn(T, 2 * SHARED, **BF)
        want = situ_and_mul(x, 4.0, 25.0)
        buf = _buffer()
        assert (
            situ_and_mul(x, 4.0, 25.0, out=buf[:, :SHARED]).data_ptr() == buf.data_ptr()
        )
        assert torch.equal(buf[:, :SHARED], want)
        assert buf[:, SHARED:].isnan().all()
    finally:
        k31_small.install(torch.device("cuda"), "")


def test_rmsnorm_into_its_columns_is_bit_identical():
    x, w = torch.randn(T, LATENT, **BF), torch.randn(LATENT, **BF)
    buf = _buffer()
    rmsnorm(buf[:, SHARED:], x, w, 1e-6)
    assert torch.equal(buf[:, SHARED:], rmsnorm2d_fwd(x, w, 1e-6))
    assert buf[:, :SHARED].isnan().all()


# the passes' sizes the PP prefill runs, each on its own tuned row when the table is in
@pytest.mark.parametrize("m", [1024, 2048, 4096, 5120, 8192, 10240, 15360, 16384])
def test_one_gemm_is_the_fp64_sum_rounded_once(m):
    buf = torch.randn(m, SHARED + LATENT, **BF)
    w = torch.randn(HIDDEN, SHARED + LATENT, **BF) * 0.02
    got = tgemm.mm(buf, w, otype=torch.bfloat16).float()
    ref = buf.double() @ w.double().T
    assert ((got - ref).norm() / ref.norm()).item() <= 2**-8  # one BF16 rounding

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FUS-B C48 ATOM_FUSB_A2A_GATE on a GPU: the gated all-to-all combine equals
the combine followed by aiter's fused_sigmoid_mul, bit for bit (empty ranks,
NaN partials, a row-strided gate included)."""

import pytest
import torch

if not torch.version.hip or not torch.cuda.is_available():
    pytest.skip("requires a ROCm GPU", allow_module_level=True)

import triton
from aiter.ops.triton.fusions.fused_sigmoid_mul import fused_sigmoid_mul

from atom.model_ops import dcp_ops

N_RANKS, H_LOCAL, D = 8, 12, 128


def _recv(rows, gen):
    """An all-to-all receive buffer: [source rank, row, head, D + 2] bf16, each
    record a partial output and its fp32 LSE in two raw bf16 halves. Some
    (rank, row) pairs are empty (LSE -inf, output NaN), one row on every rank."""
    vals = torch.randn(N_RANKS, rows, H_LOCAL, D, generator=gen, device="cuda")
    lse = 4 * torch.randn(N_RANKS, rows, H_LOCAL, generator=gen, device="cuda")
    empty = torch.rand(N_RANKS, rows, 1, generator=gen, device="cuda") < 0.2
    empty[:, 0] = True  # a row no rank holds keys for
    lse = torch.where(empty, torch.full_like(lse, float("-inf")), lse)
    vals = torch.where(empty[..., None], torch.full_like(vals, float("nan")), vals)
    bits = lse.contiguous().view(torch.int32)
    hi = ((bits >> 16) & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    lo = (bits & 0xFFFF).to(torch.int16).view(torch.bfloat16)
    recv = torch.empty(
        N_RANKS, rows, H_LOCAL, D + 2, dtype=torch.bfloat16, device="cuda"
    )
    recv[..., :D] = vals.to(torch.bfloat16)
    recv[..., D] = hi
    recv[..., D + 1] = lo
    return recv


@pytest.mark.parametrize("rows", [1, 174, 252])
@pytest.mark.parametrize("strided_gate", [False, True])
def test_the_gated_combine_is_the_combine_then_the_gate_kernel(rows, strided_gate):
    gen = torch.Generator(device="cuda").manual_seed(rows)
    recv = _recv(rows, gen)
    width = H_LOCAL * D
    if strided_gate:  # a column slice of a wider projection, as QKVG leaves it
        wide = torch.randn(rows, width + 2272, generator=gen, device="cuda")
        gate = wide.to(torch.bfloat16)[:, 2272:]
    else:
        gate = 3 * torch.randn(rows, width, generator=gen, device="cuda")
        gate = gate.to(torch.bfloat16)
    n_rounded = triton.next_power_of_2(N_RANKS)

    ref = torch.empty(rows, H_LOCAL, D, dtype=torch.bfloat16, device="cuda")
    dcp_ops._dcp_a2a_unpack_combine_kernel[(rows, H_LOCAL)](
        recv, ref, recv, recv.stride(0), recv.stride(1), recv.stride(2),
        ref.stride(0), ref.stride(1), 0, 0, N_RANKS,
        HEAD_DIM=D, LSE_PACK=2, N_ROUNDED=n_rounded, WRITE_LSE=False,
    )  # fmt: skip
    ref_gated = torch.empty(rows, width, dtype=torch.bfloat16, device="cuda")
    fused_sigmoid_mul(ref.view(rows, width), gate, out=ref_gated)

    got = torch.empty(rows, H_LOCAL, D, dtype=torch.bfloat16, device="cuda")
    dcp_ops._dcp_a2a_unpack_combine_gate_kernel[(rows, H_LOCAL)](
        recv, got, gate, recv.stride(0), recv.stride(1), recv.stride(2),
        got.stride(0), got.stride(1), gate.stride(0), N_RANKS,
        HEAD_DIM=D, LSE_PACK=2, N_ROUNDED=n_rounded,
    )  # fmt: skip
    torch.cuda.synchronize()
    assert not ref_gated.isnan().any()
    assert torch.equal(
        got.view(rows, width).view(torch.int16), ref_gated.view(torch.int16)
    )

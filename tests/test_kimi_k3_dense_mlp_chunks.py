# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""KimiMLP.forward runs past-2^31-element gate_up outputs in row chunks.

A 32K-token PP pass on the dense layer (2 x 33792 gate_up columns) faulted on
stage 0: the gate_up output passes 2^31 elements. Rows are independent, so
the chunked result must equal the unchunked one, with the scale sliced alike.
"""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn


@pytest.fixture(scope="module")
def KimiMLP():
    with atom_without_aiter() as load:
        yield load("atom.models.kimi_k3.model").KimiMLP


def _mlp(KimiMLP, cols):
    m = KimiMLP.__new__(KimiMLP)
    nn.Module.__init__(m)
    m.gate_up_proj = SimpleNamespace(weight=SimpleNamespace(shape=(cols, 7168)))
    calls = []

    def fwd(x, x_scale):
        calls.append((x.shape[0], None if x_scale is None else x_scale.shape[0]))
        return x * 2 + (0 if x_scale is None else x_scale)

    m._forward = fwd
    return m, calls


def test_rows_past_int32_elements_run_in_chunks(KimiMLP):
    m, calls = _mlp(KimiMLP, cols=2**29)  # step = (2^31 - 1) // 2^29 = 3 rows
    x = torch.arange(8.0).reshape(8, 1)
    s = torch.ones(8, 1)
    out = m.forward((x, s))
    assert calls == [(3, 3), (3, 3), (2, 2)]
    assert torch.equal(out, x * 2 + s)


def test_small_passes_take_one_call(KimiMLP):
    m, calls = _mlp(KimiMLP, cols=2 * 33792)  # 31775 rows fit
    x = torch.zeros(16384, 1)
    assert torch.equal(m.forward(x), x)
    assert calls == [(16384, None)]

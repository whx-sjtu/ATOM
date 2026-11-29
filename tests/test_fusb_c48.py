# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""FUS-B C48 ATOM_FUSB_A2A_GATE (on by default): a bf16 mailbox merge that
falls back to all-to-all (a wide step past the mailbox's rows) hands the
layer's output gate to the all-to-all, whose combine kernel applies it; off,
the gate stays with the caller (the separate gate kernel).

CPU only: kernels are recorders. tests/model_ops/test_fusb_c48_gpu.py holds the
bitwise and numerics checks on a GPU."""

import sys
from types import SimpleNamespace

import pytest
import torch

try:
    from atom.model_ops import dcp_ops
except ImportError as _e:  # triton absent on the CPU-only runner
    dcp_ops = None
    _ERR = _e
else:
    _ERR = None
needs_ops = pytest.mark.skipif(_ERR is not None, reason=f"needs triton: {_ERR}")


def test_the_gate_switch_is_on_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_FUSB_A2A_GATE", raising=False)
    assert envs.ATOM_FUSB_A2A_GATE is True
    monkeypatch.setenv("ATOM_FUSB_A2A_GATE", "0")
    assert envs.ATOM_FUSB_A2A_GATE is False


def test_the_qkvg_wide_rows_default_to_c48s_window(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_FUSB_QKVG_WIDE_ROWS", raising=False)
    assert envs.ATOM_FUSB_QKVG_WIDE_ROWS == "129-256"
    monkeypatch.setenv("ATOM_FUSB_QKVG_WIDE_ROWS", "")
    assert envs.ATOM_FUSB_QKVG_WIDE_ROWS == ""


class _Gate:
    """The gate callable a DCP decode hands its merge."""

    def __init__(self, rows=9, width=512):
        self.tensor, self.calls = torch.ones(rows, width, dtype=torch.bfloat16), 0

    def __call__(self):
        self.calls += 1
        return self.tensor


@pytest.fixture
def a2a(monkeypatch):
    """cp_lse_a2a as a recorder of the gate it was handed (absent: None)."""
    handed = []

    def fake(out, lse, group, owned_counts=None, quant_dtype=None, **kw):
        handed.append(kw.get("gate"))
        return "a2a"

    monkeypatch.setattr(dcp_ops, "cp_lse_a2a", fake)
    return handed


def _too_wide_for_the_mailbox(monkeypatch):
    group = SimpleNamespace(world_size=4, rank_in_group=0)
    key = dcp_ops._mailbox_key(group, 4, 128)
    monkeypatch.setitem(dcp_ops._MAILBOX_WORKSPACES, key, SimpleNamespace(max_tokens=8))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    return group


@needs_ops
@pytest.mark.parametrize("on", [False, True])
def test_a_wide_step_hands_the_gate_to_the_all_to_all_only_when_on(
    monkeypatch, a2a, on
):
    monkeypatch.setenv("ATOM_FUSB_A2A_GATE", "1" if on else "0")
    group = _too_wide_for_the_mailbox(monkeypatch)
    gate = _Gate()
    out = torch.zeros(9, 16, 128, dtype=torch.bfloat16)  # 9 rows > the 8 it takes
    lse = torch.zeros(9, 16)
    assert dcp_ops.dcp_lse_merge(out, lse, group, "mailbox", gate=gate) == "a2a"
    assert gate.calls == (1 if on else 0)
    assert a2a == [gate.tensor if on else None]


@needs_ops
@pytest.mark.parametrize("case", ["fp32", "fused quant", "no gate"])
def test_the_all_to_all_takes_no_gate_it_cannot_apply(monkeypatch, a2a, case):
    monkeypatch.setenv("ATOM_FUSB_A2A_GATE", "1")
    group = _too_wide_for_the_mailbox(monkeypatch)
    gate = None if case == "no gate" else _Gate()
    dtype = torch.float32 if case == "fp32" else torch.bfloat16
    quant = torch.float8_e4m3fn if case == "fused quant" else None
    out = torch.zeros(9, 16, 128, dtype=dtype)
    lse = torch.zeros(9, 16)
    dcp_ops.dcp_lse_merge(out, lse, group, "mailbox", quant_dtype=quant, gate=gate)
    assert gate is None or gate.calls == 0
    assert a2a == [None]


@needs_ops
def test_a_mailbox_merge_keeps_its_own_gate_with_the_switch_on(monkeypatch, a2a):
    """A step the mailbox takes is unchanged: its combine gates, no all-to-all."""
    monkeypatch.setenv("ATOM_FUSB_A2A_GATE", "1")
    group = _too_wide_for_the_mailbox(monkeypatch)
    handed = []

    def combine(ws, o, l, base_e, row_counts=None, gate=None):
        handed.append(gate)
        return "combined"

    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dcp_mailbox",
        SimpleNamespace(dcp_lse_combine=combine),
    )
    gate = _Gate(rows=2)
    out = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    lse = torch.zeros(2, 16)
    assert dcp_ops.dcp_lse_merge(out, lse, group, "mailbox", gate=gate) == "combined"
    assert handed == [gate.tensor] and a2a == []


@needs_ops
def test_a_single_rank_merge_gates_with_the_gate_kernel(monkeypatch):
    calls = []

    def sigmoid_mul(x, g):
        calls.append((tuple(x.shape), tuple(g.shape)))
        return x + 1

    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.triton_fused_sigmoid_mul_quant",
        SimpleNamespace(sigmoid_mul=sigmoid_mul),
    )
    group = SimpleNamespace(world_size=1, rank_in_group=0)
    out = torch.zeros(3, 4, 128, dtype=torch.bfloat16)
    lse = torch.zeros(3, 4)
    gate = torch.ones(5, 512, dtype=torch.bfloat16)  # more rows than the merge
    got = dcp_ops.cp_lse_a2a(out, lse, group, gate=gate)
    assert calls == [((3, 512), (3, 512))]
    assert got.shape == (3, 4, 128) and torch.equal(got, out + 1)


@needs_ops
def test_the_gated_combine_refuses_an_lse_or_a_quant():
    group = SimpleNamespace(world_size=8, rank_in_group=0)
    out = torch.zeros(2, 16, 128, dtype=torch.bfloat16)
    lse = torch.zeros(2, 16)
    gate = torch.ones(2, 256, dtype=torch.bfloat16)
    with pytest.raises(AssertionError):
        dcp_ops.cp_lse_a2a(out, lse, group, return_lse=True, gate=gate)
    with pytest.raises(AssertionError):
        dcp_ops.cp_lse_a2a(out, lse, group, quant_dtype=torch.float8_e4m3fn, gate=gate)


@needs_ops
@pytest.mark.parametrize(
    "gate,ok",
    [
        (torch.ones(4, 256, dtype=torch.bfloat16), True),
        (torch.ones(6, 512, dtype=torch.bfloat16)[:, :256], True),  # row-strided
        (torch.ones(3, 256, dtype=torch.bfloat16), False),  # too few rows
        (torch.ones(4, 128, dtype=torch.bfloat16), False),  # wrong width
        (torch.ones(4, 256, dtype=torch.float32), False),
        (torch.ones(256, 4, dtype=torch.bfloat16).t(), False),  # column stride 4
    ],
)
def test_which_gates_the_combine_reads(gate, ok):
    assert dcp_ops._a2a_gate_fits(gate, 4, 256, torch.bfloat16) is ok

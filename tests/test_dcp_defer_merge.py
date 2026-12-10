# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""``dcp_ops.defer_mailbox_merge``: inside it, the one decode merge Kimi-K3
mono K2's ``dcp_merge`` takes over is recorded instead of launched, its gate
taken; any other merge runs as it would have; outside it nothing changes."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("triton")

from atom.model_ops import dcp_ops

T, H, D = 8, 96, 128
GROUP = SimpleNamespace(world_size=8)


@pytest.fixture(autouse=True)
def _not_capturing(monkeypatch):
    # a CPU-only torch has no capture to ask about
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)


def _inputs(tokens=T, heads=H, dim=D):
    out = torch.randn(tokens, heads, dim).to(torch.bfloat16)
    lse = torch.randn(tokens, heads)
    rows = torch.arange(tokens, dtype=torch.int32)
    gate = torch.randn(tokens, 12 * dim).to(torch.bfloat16)
    return out, lse, rows, gate


def _merge(out, lse, rows, gate, quant=None):
    taken = []

    def take():
        taken.append(True)
        return gate

    got = dcp_ops._dcp_mailbox_merge(out, lse, GROUP, rows, quant, take)
    return got, taken


def test_records_the_merge_and_takes_the_gate():
    out, lse, rows, gate = _inputs()
    with dcp_ops.defer_mailbox_merge() as rec:
        got, taken = _merge(out, lse.double(), rows, gate)
    assert taken == [True]
    assert got.shape == (T, 12, D) and got.dtype == torch.bfloat16
    ((o, l, r, g),) = rec
    assert o is out and r.data_ptr() == rows.data_ptr() and g is gate
    assert l.dtype == torch.float32 and l.is_contiguous() and torch.equal(l, lse)
    assert dcp_ops._DEFERRED is None


@pytest.mark.parametrize(
    "case", ["quant", "no gate", "no counts", "heads", "strided", "second"]
)
def test_a_merge_that_does_not_fit_runs_as_before(case):
    out, lse, rows, gate = _inputs(heads=64 if case == "heads" else H)
    if case == "strided":
        out = torch.randn(T, H, 2 * D).to(torch.bfloat16)[..., :D]
    with dcp_ops.defer_mailbox_merge() as rec:
        if case == "second":
            _merge(out, lse, rows, gate)
            assert len(rec) == 1
        gate_fn = None if case == "no gate" else (lambda: gate)
        got = dcp_ops._dcp_mailbox_merge(
            out,
            lse,
            GROUP,
            None if case == "no counts" else rows,
            torch.float8_e4m3fn if case == "quant" else None,
            gate_fn,
        )
    # not capturing: the mailbox declines, as it did without the context
    assert got is None
    assert len(rec) == (1 if case == "second" else 0)


def test_a_gate_it_cannot_read_raises():
    out, lse, rows, _ = _inputs()
    gate = torch.randn(12 * D, T).to(torch.bfloat16).t()
    with dcp_ops.defer_mailbox_merge(), pytest.raises(RuntimeError, match="gate"):
        _merge(out, lse, rows, gate)
    assert dcp_ops._DEFERRED is None


def test_outside_nothing_is_deferred():
    out, lse, rows, gate = _inputs()
    got, taken = _merge(out, lse, rows, gate)
    assert got is None and taken == []


def test_uv_records_the_latent_and_w_uv():
    _, lse, rows, gate = _inputs()
    lat = torch.randn(T, H, 512).to(torch.bfloat16)
    w_v = torch.randn(H, D, 512).to(torch.bfloat16)
    taken = []
    with dcp_ops.defer_mailbox_merge(uv=True) as rec:
        # a projected merge is not deferred in this mode
        out = torch.randn(T, H, D).to(torch.bfloat16)
        assert _merge(out, lse, rows, gate)[0] is None and rec == []
        got = dcp_ops.defer_uv_merge(
            lat, lse, w_v, None, GROUP, rows, None, lambda: taken.append(1) or gate
        )
    assert got.shape == (T, 12, D) and taken == [1]
    ((o, l, r, g, w),) = rec
    assert r.data_ptr() == rows.data_ptr()
    assert o is lat and w is w_v and g is gate and torch.equal(l, lse)


@pytest.mark.parametrize("case", ["fp8 scale", "w shape", "outside", "not uv"])
def test_uv_declines(case):
    _, lse, rows, gate = _inputs()
    lat = torch.randn(T, H, 512).to(torch.bfloat16)
    w_v = torch.randn(H, D, 256 if case == "w shape" else 512).to(torch.bfloat16)
    scale = torch.ones(1) if case == "fp8 scale" else None
    args = (lat, lse, w_v, scale, GROUP, rows, None, lambda: gate)
    if case == "outside":
        assert dcp_ops.defer_uv_merge(*args) is None
        return
    with dcp_ops.defer_mailbox_merge(uv=case != "not uv") as rec:
        assert dcp_ops.defer_uv_merge(*args) is None
    assert rec == []

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_MOE_ROUTE_SORT_MIN_TOKENS: which passes and layers the one-launch
route + sort takes, what it hands aiter, and how the sort reaches fused_moe
(only for the ids the launch wrote, once). aiter's side is faked here; its
bit-for-bit contract is aiter's op test."""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

ROWS = 132


@pytest.fixture
def rs(atom_modules):
    return sys.modules[atom_modules.moe.route_and_sort.__module__]


def _layer(**kw):
    base = {
        "use_grouped_topk": True,
        "scoring_func": "sigmoid",
        "num_expert_group": 1,
        "topk_group": 1,
        "renormalize": True,
        "top_k": 16,
        "custom_routing_function": None,
        "num_fused_shared_experts": 0,
        "e_score_correction_bias": torch.zeros(896),
        "routed_scaling_factor": 1.0,
    }
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.fixture
def fake_aiter(monkeypatch):
    seen = {"serves": True, "launch": [], "registered": []}
    mod = types.ModuleType("aiter.ops.flydsl.moe_route_sort")

    def alloc(m, device, moe_buf_cols=3584):
        seen["alloc"] = (m, moe_buf_cols)
        return {
            "topk_weights": torch.zeros(m, 16),
            "topk_ids": torch.zeros(m, 16, dtype=torch.int32),
            "moe_buf": torch.zeros(m, moe_buf_cols, dtype=torch.bfloat16),
        }

    def serves(logits, bias, w, ids):
        seen["serves_args"] = (logits, bias, w, ids)
        return seen["serves"]

    def launch(logits, bias, out, routed_scaling_factor=1.0, num_valid_rows=None):
        seen["launch"].append((logits, bias, routed_scaling_factor, num_valid_rows))
        out["topk_ids"].fill_(3)

    def presort(out, num_valid_rows=None):
        return {"topk_ids_ptr": out["topk_ids"].data_ptr(), "nv": num_valid_rows}

    mod.alloc_route_sort_outputs = alloc
    mod.route_sort_serves = serves
    mod.kimik3_route_sort = launch
    mod.route_sort_presort = presort
    fm = types.ModuleType("aiter.fused_moe")
    fm.register_presorted_moe = lambda aux: seen["registered"].append(aux)
    monkeypatch.setitem(sys.modules, "aiter.ops.flydsl.moe_route_sort", mod)
    monkeypatch.setitem(sys.modules, "aiter.fused_moe", fm)
    return seen


def _logits(rows=ROWS, dtype=torch.bfloat16):
    return torch.randn(rows, 896).to(dtype)


def test_off_by_default(rs, fake_aiter, monkeypatch):
    monkeypatch.delenv("ATOM_MOE_ROUTE_SORT_MIN_TOKENS", raising=False)
    x = torch.zeros(ROWS, 3584, dtype=torch.bfloat16)
    assert rs.route_and_sort(_layer(), x, _logits(), None) is None
    assert not fake_aiter["launch"] and "alloc" not in fake_aiter


def test_narrower_pass_keeps_the_two_step_path(rs, fake_aiter, monkeypatch):
    monkeypatch.setenv("ATOM_MOE_ROUTE_SORT_MIN_TOKENS", "129")
    x = torch.zeros(128, 3584, dtype=torch.bfloat16)
    assert rs.route_and_sort(_layer(), x, _logits(128), None) is None
    assert not fake_aiter["launch"]


@pytest.mark.parametrize(
    "change",
    [
        {"scoring_func": "softmax"},
        {"use_grouped_topk": False},
        {"num_expert_group": 8},
        {"topk_group": 4},
        {"renormalize": False},
        {"top_k": 8},
        {"custom_routing_function": object()},
        {"num_fused_shared_experts": 1},
        {"e_score_correction_bias": None},
        {"e_score_correction_bias": torch.zeros(896, dtype=torch.bfloat16)},
    ],
)
def test_other_routings_keep_the_two_step_path(rs, fake_aiter, monkeypatch, change):
    monkeypatch.setenv("ATOM_MOE_ROUTE_SORT_MIN_TOKENS", "129")
    x = torch.zeros(ROWS, 3584, dtype=torch.bfloat16)
    assert rs.route_and_sort(_layer(**change), x, _logits(), None) is None
    assert "alloc" not in fake_aiter


def test_aiter_decline_keeps_the_two_step_path(rs, fake_aiter, monkeypatch):
    monkeypatch.setenv("ATOM_MOE_ROUTE_SORT_MIN_TOKENS", "129")
    fake_aiter["serves"] = False
    x = torch.zeros(ROWS, 3584, dtype=torch.bfloat16)
    assert rs.route_and_sort(_layer(), x, _logits(), None) is None
    assert not fake_aiter["launch"]


@pytest.mark.parametrize("x_dtype, cols", [(torch.bfloat16, 3584), (torch.float32, 0)])
def test_served_pass(rs, fake_aiter, monkeypatch, x_dtype, cols):
    monkeypatch.setenv("ATOM_MOE_ROUTE_SORT_MIN_TOKENS", "129")
    layer = _layer(routed_scaling_factor=2.5)
    x = torch.zeros(ROWS, 3584, dtype=x_dtype)
    nv = torch.tensor([100], dtype=torch.int32)
    logits = _logits()
    w, ids, presort = rs.route_and_sort(layer, x, logits, nv)
    assert fake_aiter["alloc"] == (ROWS, cols)
    ((got_logits, bias, scale, got_nv),) = fake_aiter["launch"]
    assert torch.equal(got_logits, logits) and bias is layer.e_score_correction_bias
    assert scale == 2.5 and got_nv is nv
    assert bool((ids == 3).all()) and w.shape == (ROWS, 16)
    assert presort["topk_ids_ptr"] == ids.data_ptr() and presort["nv"] is nv


def test_sort_reaches_only_the_launchs_ids(rs, fake_aiter):
    ids = torch.zeros(ROWS, 16, dtype=torch.int32)
    rs.register_for(None, ids)
    rs.register_for({"topk_ids_ptr": ids.data_ptr() + 4}, ids)
    assert not fake_aiter["registered"]
    aux = {"topk_ids_ptr": ids.data_ptr()}
    rs.register_for(aux, ids)
    assert fake_aiter["registered"] == [aux]


def _method_and_layer(moe, monkeypatch, routed):
    layer = SimpleNamespace(
        expert_layout=SimpleNamespace(
            uses_all2all_fusion=False, shared_is_routed=False, num_routed=896
        ),
        num_fused_shared_experts=0,
        _route_sort_presort="stale",
    )
    method = SimpleNamespace(_flydsl_herd_step=lambda layer, logits: False)
    calls = {}
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: ("nv", rows))

    def fake_route(layer_, x, logits, nv):
        calls["route"] = nv
        return routed

    monkeypatch.setattr(moe, "route_and_sort", fake_route)
    monkeypatch.setattr(
        moe, "_select_logical", lambda *a: calls.setdefault("logical", ("w", "ids"))
    )
    return method, layer, calls


def test_select_experts_takes_the_launch_when_it_serves(atom_modules, monkeypatch):
    moe = atom_modules.moe
    method, layer, calls = _method_and_layer(moe, monkeypatch, ("W", "IDS", "SORT"))
    x = torch.zeros(ROWS, 8)
    got = moe.Mxfp4MoEMethod.select_experts(method, layer, x, _logits())
    assert got == ("W", "IDS") and layer._route_sort_presort == "SORT"
    assert calls["route"] == ("nv", ROWS) and "logical" not in calls


def test_select_experts_otherwise_routes_as_before(atom_modules, monkeypatch):
    moe = atom_modules.moe
    method, layer, _ = _method_and_layer(moe, monkeypatch, None)
    got = moe.Mxfp4MoEMethod.select_experts(
        method, layer, torch.zeros(ROWS, 8), _logits()
    )
    assert got == ("w", "ids") and layer._route_sort_presort is None


def test_select_experts_skips_fused_shared_layouts(atom_modules, monkeypatch):
    moe = atom_modules.moe
    method, layer, calls = _method_and_layer(moe, monkeypatch, ("W", "IDS", "SORT"))
    layer.expert_layout.shared_is_routed = True
    got = moe.Mxfp4MoEMethod.select_experts(
        method, layer, torch.zeros(ROWS, 8), _logits()
    )
    assert got == ("w", "ids") and "route" not in calls
    assert layer._route_sort_presort is None

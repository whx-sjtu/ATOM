# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_ATTN_RES_DECODE_ONE_TILE: a decode step's BF16 attention-residual mix
takes the layer's candidates in one tile; prefill keeps two a tile. The
kernel's outputs on the GPU are checked in
tests/gpu/model_ops/test_kimi_k3_norm_batch_invariance.py."""

import inspect
from types import SimpleNamespace

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def ops():
    with atom_without_aiter() as load:
        yield load("atom.model_ops.kimi_k3.attention_residual")


def _step(monkeypatch, ops, *, flag, is_prefill=False, context=True):
    if flag is None:
        monkeypatch.delenv("ATOM_ATTN_RES_DECODE_ONE_TILE", raising=False)
    else:
        monkeypatch.setenv("ATOM_ATTN_RES_DECODE_ONE_TILE", flag)
    step = SimpleNamespace(is_prefill=is_prefill) if context else None
    monkeypatch.setattr(
        ops, "get_forward_context", lambda: SimpleNamespace(context=step)
    )


CANDIDATES = (2, 3, 5, 9, 17, 40)


@pytest.mark.parametrize(
    "flag,is_prefill,context,tiles",
    [
        (None, False, True, [2, 4, 8, 16, 16, 16]),  # on by default
        ("1", False, True, [2, 4, 8, 16, 16, 16]),
        ("0", False, True, [2] * 6),
        ("1", True, True, [2] * 6),  # prefill
        ("1", False, False, [2] * 6),  # outside a forward
    ],
)
def test_a_decode_step_takes_the_layers_candidates_in_one_tile(
    monkeypatch, ops, flag, is_prefill, context, tiles
):
    _step(monkeypatch, ops, flag=flag, is_prefill=is_prefill, context=context)
    configs = [ops._attn_res_bf16_config(c) for c in CANDIDATES]
    assert all(c[:2] == ops._ATTN_RES_BF16_CONFIG[:2] for c in configs)
    assert [c[2] for c in configs] == tiles


def test_the_bf16_mix_launches_with_the_step_config(ops):
    """The BF16 launch reads its tile from `_attn_res_bf16_config` of the
    layer's candidates (B + 1), not from the fixed config."""
    src = inspect.getsource(ops._apply_attn_res_impl)
    assert "_attn_res_bf16_config(Bp)" in src
    assert "_ATTN_RES_BF16_CONFIG" not in src

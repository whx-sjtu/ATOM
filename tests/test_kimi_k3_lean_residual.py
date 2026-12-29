# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_KIMI_K3_LEAN_RESIDUAL: a Kimi-K3 layer handed its residual stream in
`carry` returns what it returns without it, and has let go of every tensor it
folded before its FFN runs; a later PP stage empties the received container."""

import weakref
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

H, T = 8, 5
kimi = None


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global kimi
    with atom_without_aiter() as load:
        kimi = load("atom.models.kimi_k3.model")
        yield
    kimi = None


class _Site:
    """AttnRes's contract without the mix: (normed, prefix + addends); a None
    prefix starts from the first addend."""

    def __init__(self, scale, seen=None):
        self.scale, self.seen = scale, seen

    def __call__(self, prefix, bank, add=None, add2=None, close_block=False):
        if self.seen is not None:
            self.seen += [weakref.ref(t) for t in (prefix, add) if t is not None]
        if prefix is None:
            prefix, add, add2 = add, add2, None
        for a in (add, add2):
            if a is not None:
                prefix = prefix + a
        return prefix * self.scale, prefix


def _layer(seen, alive_at_ffn):
    layer = kimi.KimiDecoderLayer.__new__(kimi.KimiDecoderLayer)
    torch.nn.Module.__init__(layer)
    layer.self_attention_attn_res = _Site(2.0)
    layer.mlp_attn_res = _Site(3.0, seen)
    layer.is_linear_attn, layer.post_attention_op = True, False
    layer.self_attn = lambda x: x + 1

    def ffn(x):
        alive_at_ffn.append(sum(r() is not None for r in seen))
        return x * 5, x * 7

    layer._ffn = ffn
    return layer


def _stream(seed):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(T, H, generator=g) for _ in range(3)]


def test_carry_returns_the_same_and_frees_before_the_ffn():
    want = _layer([], []).forward(
        None,
        *_stream(0)[:1],
        None,
        pending_add=_stream(0)[1],
        pending_add2=_stream(0)[2],
    )
    seen, alive = [], []
    carry = _stream(0)
    seen += [weakref.ref(t) for t in carry]
    got = _layer(seen, alive).forward(None, None, None, carry=carry)
    assert carry == []
    for a, b in zip(want, got, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)
    # the previous prefix, both pendings, the attention site's prefix and the
    # attention output: nothing holds any of them once the FFN runs
    assert len(seen) == 5 and alive == [0]


def test_without_carry_the_caller_keeps_them():
    seen, alive = [], []
    h, p, p2 = _stream(1)
    seen += [weakref.ref(t) for t in (h, p, p2)]
    _layer(seen, alive).forward(None, h, None, pending_add=p, pending_add2=p2)
    assert alive == [5]


def _mlp_half():
    """The MLP half a stage border inside a layer puts first on a stage
    (ATOM_PP_MLP_SHIFT): its forward takes no carry."""
    half = kimi.KimiMLPHalf.__new__(kimi.KimiMLPHalf)
    torch.nn.Module.__init__(half)
    half.mlp_attn_res, half.post_attention_op = _Site(3.0), False
    half._ffn = lambda x: (x * 5, x * 7)
    return half


@pytest.mark.parametrize("half_first", [False, True])
def test_a_later_stage_empties_the_received_container(monkeypatch, half_first):
    model = kimi.KimiLinearModel.__new__(kimi.KimiLinearModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(
        attn_res_block_size=12, num_hidden_layers=24, hidden_size=H
    )
    model.start_layer = model.first_layer = 13
    model.end_layer = 15
    model._bank_block_major = False
    first = _mlp_half() if half_first else _layer([], [])
    model.layers = [None] * 13 + [first, _layer([], [])]
    pp = SimpleNamespace(is_first_rank=False, is_last_rank=False)
    monkeypatch.setattr(kimi, "get_pp_group", lambda: pp)
    outs = {}
    for lean in ("0", "1"):
        monkeypatch.setenv("ATOM_KIMI_K3_LEAN_RESIDUAL", lean)
        h, _, _ = _stream(2)
        received = kimi.IntermediateTensors(
            {"hidden_states": h, "block_residual": torch.ones(T, 2, H)}
        )
        del h
        outs[lean] = model.forward(None, None, intermediate_tensors=received)
        assert (len(received.tensors) == 0) == (lean == "1")
    for key in ("hidden_states", "block_residual"):
        assert torch.equal(outs["0"].tensors[key], outs["1"].tensors[key])


@pytest.mark.parametrize("half", [False, True])
def test_a_row_sharded_or_attention_half_layer_keeps_post_attention(half):
    """A row-sharded MoE layer reduces o_proj's partial in `_post_attention`, and an
    attention half builds no MLP site: the carry path must leave both to it."""
    layer, calls = _layer([], []), []
    if half:
        layer.has_mlp = False
        del layer.mlp_attn_res
    else:
        layer.post_attention_op = True

    def post(attn_out, prefix, bank):
        calls.append(attn_out)
        return prefix, attn_out, None

    layer._post_attention = post
    layer.forward(None, None, None, carry=_stream(3))
    assert len(calls) == 1

# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""`dspark_kv_store`: which pools the one-launch K/V store serves
(`cache_layout`), and its values against the formula it implements (RMSNorm,
NeoX RoPE, fp8 saturation, the slot scatter). The values part needs a GPU, or
a CPU run under ``TRITON_INTERPRET=1`` (set before import); the bits against
the aiter chain it replaces are the GPU check's (run/r1bc/check.py)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from atom.spec_decode.dspark_kv_store import cache_layout, norm_rope_store

L, NKV, HD, PAGE, PAGES = 3, 2, 64, 64, 4
FP8 = torch.float8_e4m3fn


def _ring(device="cpu", dtype=FP8):
    kv = torch.zeros(2 * L, PAGES * PAGE, NKV, HD, dtype=dtype, device=device)
    one = torch.ones(1, dtype=torch.float32, device=device)
    return kv, [
        SimpleNamespace(
            k_cache=kv[2 * i].view(PAGES, PAGE, NKV, HD),
            v_cache=kv[2 * i + 1].view(PAGES, PAGE, NKV, HD),
            k_scale=one,
            v_scale=one,
        )
        for i in range(L)
    ]


def test_cache_layout_ring_and_refusals():
    kv, b = _ring()
    layout, why = cache_layout(b, NKV, HD)
    assert why is None
    assert (layout.c_layer, layout.c_v) == (2 * kv.stride(0), kv.stride(0))
    # layers not one stride apart
    _, why = cache_layout([b[0], b[2], b[1]], NKV, HD)
    assert why is not None
    # a per-layer scale tensor of its own
    b[1].k_scale = torch.ones(1)
    assert cache_layout(b, NKV, HD)[0] is None
    # wrong head count
    assert cache_layout(_ring()[1], NKV * 2, HD)[0] is None


def _reference(x, pos, slots, kw, eps, cos, sin, caches, qw, nq):
    """The formula, in torch."""
    half = HD // 2

    def norm_rope(h, w):
        hf = h.float()
        r = torch.rsqrt(hf.pow(2).sum(-1, keepdim=True) / HD + eps)
        n = (hf * r * w.float()).to(x.dtype).float()
        c = cos[pos].view(-1, 1, half).float().repeat(1, 1, 2)
        s = sin[pos].view(-1, 1, half).float().repeat(1, 1, 2)
        rot = torch.cat([-n[..., half:], n[..., :half]], dim=-1)
        return (n * c + rot * s).to(x.dtype)

    q = norm_rope(x[:, : nq * HD].view(-1, nq, HD), qw) if nq else None
    fmax = torch.finfo(FP8).max
    for i, b in enumerate(caches):
        off = nq * HD + i * 2 * NKV * HD
        k = norm_rope(x[:, off : off + NKV * HD].view(-1, NKV, HD), kw[i])
        v = x[:, off + NKV * HD : off + 2 * NKV * HD].view(-1, NKV, HD)
        for t, s in enumerate(slots.tolist()):
            if s < 0:
                continue
            b.k_cache[s // PAGE, s % PAGE] = k[t].float().clamp(-fmax, fmax).to(FP8)
            b.v_cache[s // PAGE, s % PAGE] = v[t].float().clamp(-fmax, fmax).to(FP8)
    return q


@pytest.mark.skipif(
    not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1",
    reason="needs a GPU or TRITON_INTERPRET=1",
)
@pytest.mark.parametrize("nq", [0, 12])
def test_norm_rope_store_values(nq):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    g = torch.Generator().manual_seed(nq)
    layers = 1 if nq else L
    n = 9
    x = (torch.randn(n, (nq + 2 * layers * NKV) * HD, generator=g) * 3).to(
        torch.bfloat16
    )
    x[0, -NKV * HD :] *= 1000  # V past the fp8 max
    kw = (1 + 0.1 * torch.randn(layers, HD, generator=g)).to(torch.bfloat16)
    qw = (1 + 0.1 * torch.randn(HD, generator=g)).to(torch.bfloat16)
    pos = torch.arange(100, 100 + n)
    slots = torch.arange(3, 3 + n)
    slots[-1] = -1
    freqs = pos.new_tensor(range(512)).float()[:, None] * (
        10000 ** (-torch.arange(0, HD, 2).float() / HD)
    )
    cos, sin = freqs.cos().to(torch.bfloat16), freqs.sin().to(torch.bfloat16)

    _, ref = _ring()
    q_ref = _reference(x, pos, slots, kw, 1e-5, cos, sin, ref[:layers], qw, nq)
    kv, got = _ring(dev)
    to = {"device": dev}
    layout, why = cache_layout(got[:layers], NKV, HD)
    assert why is None
    q = norm_rope_store(
        x.to(**to),
        pos.to(**to),
        slots.to(**to),
        kw.to(**to),
        1e-5,
        cos.to(**to),
        sin.to(**to),
        layout,
        layers,
        NKV,
        HD,
        q_weight=qw.to(**to) if nq else None,
        num_q_heads=nq,
    )
    # One bf16 / fp8 step apart at most: the reference's reduction order is torch's.
    for b, r in zip(got[:layers], ref[:layers]):
        for a, e in ((b.k_cache, r.k_cache), (b.v_cache, r.v_cache)):
            torch.testing.assert_close(a.cpu().float(), e.float(), atol=2e-3, rtol=0.13)
    if nq:
        torch.testing.assert_close(
            q.cpu().float().view(n, nq, HD), q_ref.float(), atol=1e-2, rtol=0.01
        )

# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K2's ``group0_first`` (``ATOM_MONO_K2_GROUP0_FIRST``): past one token group
the router's and latent's group 0 is multiplied and sent once its x is out,
the other groups after theirs; at three groups their CTAs start past the
AttnRes CTAs. The same tasks, each group's MFMA chain in the same order."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.config import groups
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.attention.kda import NA
from atom.models.kimi_k3.mono.kernels.stages import moe
from atom.mono.device import gemv
from atom.mono.plan.execution import BLOCKS
from atom.mono.runtime.compile import _code_object, kernel_resources, trace


@pytest.mark.parametrize("on", [False, True])
@pytest.mark.parametrize("rows", [1, 16, 17, 32, 33, 48, 49, 64])
def test_router_and_latent_ctas(rows, on):
    """Every router and latent task on its own CTA, past the shared gate/up's;
    clear of the AttnRes CTAs wherever ``group0_first`` takes them."""
    e0 = k2.early_cta0(k2.K2Build(tokens=rows, nblocks=3, group0_first=on))
    early = range(e0, e0 + moe.R_TASKS + moe.L_TASKS)
    assert e0 >= k2.O0 + moe.G_TASKS and early[-1] < BLOCKS
    attnres = set(range(NA * groups(rows)))
    clear = groups(rows) <= 2 or (on and groups(rows) == 3)
    assert (not attnres & set(early)) == clear
    assert e0 == (k2.E0_PAST if on and groups(rows) == 3 else k2.E0)


@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("rows", [24, 42])
def test_each_group_keeps_its_mfma_chain(monkeypatch, rows, kind):
    """``early_units`` run a group at a time: each group's accumulator takes
    the column groups 0 .. n - 1 in order, as in the default order, and is
    handed on before any later group's first unit."""
    events = []

    def mfmas_unit(lane, wave, buf, xrow, i, klen, s, op, acc):
        events.append(i)
        return acc + (i,)

    def staged_units(n, ahead, bufs, load, store, compute):
        for u in range(n):
            compute(u, bufs[u % 2])

    fake = SimpleNamespace(
        KGROUP=gemv.KGROUP,
        LDS_PAD=gemv.LDS_PAD,
        mfmas_unit=mfmas_unit,
        staged_units=staged_units,
    )
    monkeypatch.setattr(moe, "gemv", fake)
    monkeypatch.setattr(moe.fx.Vector, "filled", staticmethod(lambda *a: ()))
    c = {"tid": 0, "lane": 0, "wave": 0, "S": rows, "xl": 0, "xbuf": 0, "xflags": NA}
    klen = moe.early_shape(kind)[0]
    n = -(-klen // gemv.KGROUP)
    G = groups(rows)
    chain = tuple(range(n))
    assert moe.early_units(c, 0, klen, [None] * n, 3) == [chain] * G

    def after(g, acc):
        events.append(("out", g, acc))

    events.clear()
    moe.early_units(c, 0, klen, [None] * n, 3, (0,), after)
    moe.early_units(c, 0, klen, [None] * n, 3, tuple(range(1, G)), after)
    assert events == [e for g in range(G) for e in (*chain, ("out", g, chain))]


def _resources(launcher):
    (artifact,) = launcher._mem_cache.values()
    return kernel_resources(_code_object(artifact._ir_text))


def _split(accesses):
    """The k2.early accesses between XRDY polls."""
    out = [[]]
    for a in accesses:
        if a.stage != "k2.early":
            continue
        if (a.region, a.kind) == ("xrdy", "poll"):
            out.append([])
        else:
            out[-1].append((a.region, a.kind))
    return out


@pytest.mark.parametrize("rows", [24, 42, 48])
def test_compile_sends_group0_first(rows, tmp_path, monkeypatch):
    """The serving front at two and three groups, off and on: no spill, the
    same LDS and hand-offs; on, the router and latent each poll XRDY twice,
    group 0's puts between the polls."""
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    cuda_was_initialized = torch.cuda.is_initialized()
    on = dict.fromkeys(("early_ahead", "latq_batch", "early_yield"), True)
    base = {"batch_polls": True, "route_parts": True, "ln_sq": True}
    seen = {}
    for gf in (False, True):
        front = k2.front_at(rows, {**on, "group0_first": gf})
        assert front["group0_first"] == gf
        key = k2.K2Build(tokens=rows, nblocks=7, qlen=6, **base, **front)
        launcher = k2.build(key)
        rec = trace(launcher, k2.ABI)
        assert not rec.unnamed
        r = _resources(launcher)
        assert r["scratch"] == r["vgpr_spill"] == 0, (gf, r)
        seen[gf] = (rec, r)
    (off, r_off), (gf, r_gf) = seen[False], seen[True]
    assert r_gf["lds"] == r_off["lds"]
    as_set = lambda rec: {(a.stage, a.region, a.space, a.kind) for a in rec.accesses}
    assert as_set(gf) == as_set(off)
    # off: [], router, latent, sgu; on: [], router g0, router rest, latent g0, ..
    o, g = _split(off.accesses), _split(gf.accesses)
    assert len(o) == 4 and len(g) == 6
    G = groups(rows)
    assert g[1] + g[2] == o[1] and len(g[1]) * G == len(o[1])
    assert g[3] + g[4] == o[2] and len(g[3]) * G == len(o[2])
    assert g[5] == o[3] and g[0] == o[0] == []
    assert cuda_was_initialized or not torch.cuda.is_initialized()

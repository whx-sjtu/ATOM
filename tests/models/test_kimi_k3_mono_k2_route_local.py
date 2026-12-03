# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K2's ``route_local``: every CTA computes the route table itself, a token a
wave, with ``stage_route``'s sums and select; the ROUTE hop between CTAs is
gone. Off by default (``ATOM_MONO_K2_ROUTE_LOCAL``)."""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from flydsl.compiler.protocol import dsl_size_of

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.config import MAX_ROWS
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.stages import moe
from atom.mono.plan.trace import Space
from atom.mono.runtime.compile import _code_object, kernel_resources, trace
from atom.utils import envs


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("ATOM_MONO_K2_ROUTE_LOCAL", raising=False)
    assert not envs.ATOM_MONO_K2_ROUTE_LOCAL
    monkeypatch.setenv("ATOM_MONO_K2_ROUTE_LOCAL", "1")
    assert envs.ATOM_MONO_K2_ROUTE_LOCAL


def test_symbol_names_it_only_when_on():
    key = k2.K2Build(tokens=8, nblocks=3)
    assert "_rl" not in k2.symbol(key)
    assert "_rl1_" in k2.symbol(replace(key, route_local=True))
    obj = object.__new__(runner.K3MonoDecodeRunner)
    assert obj.route_local is False


@pytest.mark.parametrize("s", range(1, MAX_ROWS + 1))
def test_the_candidates_keep_the_latent_gathered_first(s):
    """Past the ug member's words (``latq_first``), like the bitmaps."""
    ug = 4 * moe.ug_words(s)
    plain = dsl_size_of(moe.route_local_lds(s))
    assert dsl_size_of(moe.route_local_lds(s, True)) == ug + plain
    assert plain == moe.WAVES * dsl_size_of(moe.RouteSelLds)


@pytest.mark.parametrize("rows", [8, 16])
def test_compile_drops_the_route_hop(rows, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    cuda_was_initialized = torch.cuda.is_initialized()
    on = dict.fromkeys(k2.HANDOFFS, True)
    seen = {}
    for local in (False, True):
        key = k2.K2Build(
            tokens=rows,
            nblocks=4,
            qlen=8,
            **k2.handoffs_at(rows, on),
            route_local=local,
        )
        launcher = k2.build(key)
        rec = trace(launcher, k2.ABI)
        assert not rec.unnamed
        access = {(a.stage, a.region, a.space, a.kind) for a in rec.accesses}
        (artifact,) = launcher._mem_cache.values()
        r = kernel_resources(_code_object(artifact._ir_text))
        assert r["scratch"] == r["vgpr_spill"] == 0, (local, r)
        assert r["lds"] <= 163840, (local, r)
        seen[local] = (access, r)
    (off, r_off), (loc, r_on) = seen[False], seen[True]
    assert {a for a in off if a[1] == "route"} == {
        ("k2.route", "route", Space.SCRATCH, "put"),
        ("k2.ug", "route", Space.SCRATCH, "poll"),
    }
    assert not any(a[1] == "route" for a in loc)
    assert ("k2.ug", "rlogp", Space.PEER, "poll") in loc
    assert cuda_was_initialized or not torch.cuda.is_initialized()
    print({"rows": rows, "off": r_off, "on": r_on})

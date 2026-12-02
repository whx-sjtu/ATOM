# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K1's one-group weight loads as whole lines (``ATOM_MONO_K1_W_LINES``,
``kda.w_line_at``: ``KdaPreBuild.w_cached`` on a single-slab build,
``w_paired`` on one of more slabs): the same operands into the same MFMAs.
Off by default, one token group only. Compile-only (no GPU)."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.compile import _code_object, kernel_resources, trace
from atom.utils import envs


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("ATOM_MONO_K1_W_LINES", raising=False)
    assert envs.ATOM_MONO_K1_W_LINES is False
    monkeypatch.setenv("ATOM_MONO_K1_W_LINES", "1")
    assert envs.ATOM_MONO_K1_W_LINES is True


def _runner(on):
    obj = object.__new__(runner.K3MonoDecodeRunner)
    obj.k1_tail = {}
    obj.k1_spread = 0
    obj.k1_w_lines = on
    obj.state_len = 10
    obj.replay_cap = 0
    seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
    kda = SimpleNamespace(
        blocks=3, write_idx=-1, seam=seam, onorm_eps=1e-5, lower_bound=-5.0
    )
    obj.plans = [SimpleNamespace(layer_id=7, mono=True, kda=kda)]
    return obj


@pytest.mark.parametrize("rows", [1, 2, 8, 10, 11, 16, 24, 64])
def test_only_one_group_builds_take_them(rows):
    qlen = 8 if rows % 8 == 0 else 1
    key = _runner(True)._k1_keys(rows, qlen)[7]
    base = _runner(False)._k1_keys(rows, qlen)[7]
    assert not base.w_paired and not base.w_cached
    # off, the symbol (so LLVM's register choice) is the one before the fields
    assert "_wp" not in k1.symbol(base) and "_wc" not in k1.symbol(base)
    if rows > k1.TG:
        assert key == base
        return
    one_slab = len(k1.slab_plan(rows)) == 1
    assert (key.w_cached, key.w_paired) == (one_slab, not one_slab)
    assert replace(key, w_cached=False, w_paired=False) == base
    assert k1.scratch_bytes(key) == k1.scratch_bytes(base)


def test_a_spilled_paired_build_loads_a_slab_a_load():
    key = _runner(True)._k1_keys(16, 8)[7]
    assert key.w_paired
    assert runner._lean_k1(key) == _runner(False)._k1_keys(16, 8)[7]


def _built(key):
    launcher = k1.build(key)
    rec = trace(launcher, k1.ABI)
    (artifact,) = launcher._mem_cache.values()
    res = kernel_resources(_code_object(artifact._ir_text))
    return {(a.region, a.kind) for a in rec.accesses}, res


@pytest.mark.parametrize("rows", [1, 2, 8, 16])
def test_builds_compile_with_the_same_handoffs(rows, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    qlen = 8 if rows % 8 == 0 else 1
    kw = {"tokens": rows, "qlen": qlen, "nblocks": 4, "delta": True}
    kw.update(state_len=10, replay_cap=16, replay_window=qlen)
    kw.update(own_qk=True, early_in=True)
    base, rb = _built(k1.KdaPreBuild(**kw))
    got, r = _built(k1.KdaPreBuild(**kw, **k1.w_line_at(rows, True)))
    assert r["lds"] <= k1.LDS_LIMIT, r
    assert got == base
    # the runner's build fits (a spill would send it to the lean build)
    assert r["scratch"] == r["vgpr_spill"] == 0, r
    print({"rows": rows, "off": rb, "on": r})


def test_more_than_one_group_refuses_them():
    key = k1.KdaPreBuild(tokens=24, qlen=8, nblocks=4, delta=True, state_len=10)
    with pytest.raises(AssertionError):
        k1.build(replace(key, w_cached=True))

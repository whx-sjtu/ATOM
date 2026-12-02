# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K1's spread GEMV (``kda.KdaPreBuild.spread``, ``ATOM_MONO_K1_SPREAD``): at
one token group the last m waves' share of each GEMV CTA's second row group is
streamed by the spare and AttnRes CTAs and handed back as unreduced
accumulators, so every unit is computed once, by the same MFMA chain, and
summed in the same wave order. Compile-only (no GPU)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.compile import _code_object, kernel_resources, trace
from atom.utils import envs

MS = (1, 2, 3)


@pytest.mark.parametrize("m", MS)
def test_every_unit_is_streamed_once_by_one_wave(m):
    units, spare, seam = k1.spread_plan(m)
    assert units == k1.SPREAD_OWNERS * m
    made = {}  # unit -> (bid, wave, slot)
    executors = [(b, True) for b in range(k1.NA + k1.GEMV_CTAS, k1.BLOCKS)]
    executors += [(b, False) for b in range(k1.NA)]
    for bid, is_spare in executors:
        first, end = k1.spread_span(m, bid, is_spare)
        assert end - first <= k1.spread_slots(m, is_spare) * k1.WAVES
        for k in range(k1.spread_slots(m, is_spare)):
            for wave in range(k1.WAVES):
                q = first + k1.WAVES * k + wave
                if q < end:
                    assert q not in made
                    made[q] = (bid, wave, k)
    assert sorted(made) == list(range(units))
    # each owner's streamed-elsewhere wave finds its unit: row group and phase
    own = k1.WAVES - m
    for gi in range(k1.SPREAD_OWNERS):
        for wave in range(own, k1.WAVES):
            q = gi * m + wave - own
            assert 2 * (q // m) + 1 == 2 * gi + 1
            assert k1.WAVES - m + q % m == wave
    # the spare CTAs take what a GEMV CTA keeps, the AttnRes ones no more
    assert spare == 2 * k1.WAVES - m
    assert -(-seam // k1.NA) <= spare


@pytest.mark.parametrize("ni", [7, 4, 3])
@pytest.mark.parametrize("ph0", [0, 5, 6, 7])
def test_an_executor_stages_its_phases_x_once(ni, ph0):
    s = 16
    got = []
    for e in range(k1.x_words(s, ni, ph0)):
        t, col = k1.x_at(e, ni, ph0)
        got += [(t, col + i) for i in range(8)]
    want = [
        (t, col)
        for t in range(s)
        for col in range(ni * k1.KGROUP)
        if col % k1.KGROUP // k1.KCH >= ph0
    ]
    assert sorted(got) == want


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("ATOM_MONO_K1_SPREAD", raising=False)
    assert envs.ATOM_MONO_K1_SPREAD == 0
    monkeypatch.setenv("ATOM_MONO_K1_SPREAD", "2")
    assert envs.ATOM_MONO_K1_SPREAD == 2


def _runner(spread):
    obj = object.__new__(runner.K3MonoDecodeRunner)
    obj.k1_tail = {}
    obj.k1_spread = spread
    obj.state_len = 10
    obj.replay_cap = 0
    seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
    kda = SimpleNamespace(
        blocks=3, write_idx=-1, seam=seam, onorm_eps=1e-5, lower_bound=-5.0
    )
    obj.plans = [SimpleNamespace(layer_id=7, mono=True, kda=kda)]
    return obj


@pytest.mark.parametrize("rows", [1, 8, 16, 24, 64])
def test_only_one_group_builds_spread(rows):
    key = _runner(2)._k1_keys(rows, 8 if rows % 8 == 0 else 1)[7]
    base = _runner(0)._k1_keys(rows, 8 if rows % 8 == 0 else 1)[7]
    assert key.spread == (2 if rows <= k1.TG else 0)
    assert base.spread == 0
    assert "_sp" not in k1.symbol(base)
    if rows > k1.TG:
        assert key == base
    else:
        assert k1.scratch_bytes(key) > k1.scratch_bytes(base)
        # the runner's scratch, sized at MAX_ROWS and one group, holds it
        assert k1.scratch_bytes(key) <= max(
            k1.scratch_bytes(k)
            for r in (runner.MAX_ROWS, runner.TOKEN_GROUP)
            for k in _runner(2)._k1_keys(r, 1).values()
        )


def test_a_spilled_spread_build_drops_the_spread_first():
    key = _runner(2)._k1_keys(8, 8)[7]
    assert runner._lean_k1(key) == _runner(0)._k1_keys(8, 8)[7]


def _built(key):
    launcher = k1.build(key)
    rec = trace(launcher, k1.ABI)
    (artifact,) = launcher._mem_cache.values()
    res = kernel_resources(_code_object(artifact._ir_text))
    return {(a.region, a.kind) for a in rec.accesses}, res


@pytest.mark.parametrize("rows", [8, 16])
@pytest.mark.parametrize("m", MS)
def test_spread_builds_compile_without_spills(rows, m, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    kw = {"tokens": rows, "qlen": 8, "nblocks": 4, "delta": True, "state_len": 10}
    kw.update(replay_cap=16, replay_window=8, own_qk=True, early_in=True)
    base, rb = _built(k1.KdaPreBuild(**kw))
    got, r = _built(k1.KdaPreBuild(**kw, spread=m))
    assert r["scratch"] == r["vgpr_spill"] == 0, r
    assert r["lds"] <= k1.LDS_LIMIT, r
    # the same hand-offs plus the units' accumulators
    assert got - base == {("pacc", "put"), ("pacc", "poll")}
    assert base <= got
    print({"rows": rows, "m": m, "off": rb, "on": r})

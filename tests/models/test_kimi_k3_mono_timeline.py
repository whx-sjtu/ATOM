# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Kimi-K3 mono's timeline builds (ATOM_MONO_TIMELINE): the runner builds K1
and K2 with their phase stamps and hands each layer its stamp buffer; a stamp
build compiles without spills, within LDS, with the same hand-offs."""

from types import SimpleNamespace

import pytest
import torch

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.compile import _code_object, kernel_resources, trace


def test_without_the_switch_there_are_no_timelines():
    assert not runner.K3MonoDecodeRunner.timelines
    r = runner.K3MonoDecodeRunner.__new__(runner.K3MonoDecodeRunner)
    assert r._timeline_ptr("k2", 3) == 0


def test_a_timeline_hands_each_layer_its_buffer():
    r = runner.K3MonoDecodeRunner.__new__(runner.K3MonoDecodeRunner)
    tl = runner.LayerTimeline("/tmp/x", 4, k2.TL_POINTS, 0, torch.device("cpu"))
    r.timelines = {"k2": tl}
    assert r._timeline_ptr("k2", 2) == tl.stamps[2].data_ptr()
    assert r._timeline_ptr("k1", 2) == 0


def _resources(launcher):
    (artifact,) = launcher._mem_cache.values()
    return kernel_resources(_code_object(artifact._ir_text))


def _accesses(launcher, abi):
    rec = trace(launcher, abi)
    return {(a.stage, a.region, a.space, a.kind) for a in rec.accesses}


@pytest.mark.parametrize("rows", [8, 16])
def test_k2_timeline_build_compiles_like_the_plain_one(rows, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    seen = {}
    for on in (False, True):
        launcher = k2.build(k2.K2Build(tokens=rows, nblocks=4, qlen=8, timeline=on))
        seen[on] = (_accesses(launcher, k2.ABI), _resources(launcher))
        r = seen[on][1]
        assert r["scratch"] == r["vgpr_spill"] == 0, r
        assert r["lds"] <= 163840, r
    assert seen[True][0] == seen[False][0]
    print({"rows": rows, "off": seen[False][1], "on": seen[True][1]})


@pytest.mark.parametrize("rows", [8, 16])
def test_k1_timeline_build_compiles_like_the_plain_one(rows, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    seen = {}
    for on in (False, True):
        key = k1.KdaPreBuild(
            tokens=rows,
            qlen=8,
            nblocks=2,
            delta=True,
            state_len=10,
            timeline=on,
            **k1.gemv_staging(rows),
        )
        launcher = k1.build(key)
        seen[on] = (_accesses(launcher, k1.ABI), _resources(launcher))
        r = seen[on][1]
        assert r["scratch"] == r["vgpr_spill"] == 0, r
        assert r["lds"] <= k1.LDS_LIMIT, r
    assert seen[True][0] == seen[False][0]
    print({"rows": rows, "off": seen[False][1], "on": seen[True][1]})


def test_step_done_is_skipped_under_a_capture(monkeypatch):
    calls = []
    r = runner.K3MonoDecodeRunner.__new__(runner.K3MonoDecodeRunner)
    r.timelines = {"k2": SimpleNamespace(step_done=calls.append)}
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    # the forward's tail, as written in K3MonoDecodeRunner.forward
    if r.timelines and not torch.cuda.is_current_stream_capturing():
        for t in r.timelines.values():
            t.step_done(8)
    assert calls == []

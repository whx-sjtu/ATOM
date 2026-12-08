# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K1's block-write store indexed off the launch's layer (``ATOM_MONO_K1_WI_RT``,
``KdaPreBuild.wi_rt``): a block-write layer shares its blocks' plain build. Off by
default; off, every key and symbol is the one before. Compile-only (no GPU)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.config import ATTN_RES_BLOCK, layer_block
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.compile import _code_object, kernel_resources, trace
from atom.utils import envs

# a block's plain layers and its block-write layer (blocks 0, 1 before; 24 writes 2)
LAYERS = (13, 14, 22, 24)


def test_default_is_off(monkeypatch):
    monkeypatch.delenv("ATOM_MONO_K1_WI_RT", raising=False)
    assert envs.ATOM_MONO_K1_WI_RT is False
    monkeypatch.setenv("ATOM_MONO_K1_WI_RT", "1")
    assert envs.ATOM_MONO_K1_WI_RT is True


def _runner(on):
    obj = object.__new__(runner.K3MonoDecodeRunner)
    obj.k1_tail = {}
    obj.k1_spread = 0
    obj.k1_w_lines = False
    obj.k1_wi_rt = on
    obj.state_len = 8
    obj.replay_cap = 0
    seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)

    def kda(lid):
        blocks, write_idx = layer_block(lid)
        return SimpleNamespace(
            blocks=blocks,
            write_idx=write_idx,
            seam=seam,
            onorm_eps=1e-5,
            lower_bound=-5.0,
        )

    obj.plans = [SimpleNamespace(layer_id=i, mono=True, kda=kda(i)) for i in LAYERS]
    return obj


@pytest.mark.parametrize("rows,qlen", [(8, 8), (24, 6), (42, 6)])
def test_the_block_write_layer_shares_the_plain_build(rows, qlen):
    off = _runner(False)._k1_keys(rows, qlen)
    on = _runner(True)._k1_keys(rows, qlen)
    assert off[24].write_idx == 2 and off[24] != off[22]
    assert len(set(off.values())) == 2
    # on: one build for the block, its block-write layer included
    assert len(set(on.values())) == 1
    assert on[24].wi_rt and on[24].write_idx == -1
    # off, the symbol (and LLVM's register choice) is the one before the field
    assert all("_wr" not in k1.symbol(k) for k in off.values())
    assert all(k.wi_rt is False for k in off.values())


def test_the_layer_names_the_block_it_writes():
    # the kernel writes block layer // ATTN_RES_BLOCK where layer % it == 0
    for lid in range(1, 93):
        writes = layer_block(lid)[1]
        rt = lid // ATTN_RES_BLOCK if lid % ATTN_RES_BLOCK == 0 else -1
        assert writes == rt, lid


def test_a_build_with_both_refuses():
    key = k1.KdaPreBuild(
        tokens=8, qlen=8, nblocks=2, delta=True, state_len=10, write_idx=2, wi_rt=True
    )
    with pytest.raises(AssertionError):
        k1.build(key)


def _built(key):
    launcher = k1.build(key)
    rec = trace(launcher, k1.ABI)
    (artifact,) = launcher._mem_cache.values()
    res = kernel_resources(_code_object(artifact._ir_text))
    return {(a.region, a.kind) for a in rec.accesses}, res


@pytest.mark.parametrize("rows,qlen", [(8, 8), (24, 6), (42, 6)])
def test_builds_compile_with_the_same_handoffs(rows, qlen, tmp_path, monkeypatch):
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    kw = {"tokens": rows, "qlen": qlen, "nblocks": 2, "delta": True}
    kw.update(state_len=qlen + 2, replay_cap=16, replay_window=qlen)
    kw.update(k1.gemv_staging(rows, True))
    kw.update(k1.kda_tail_at(rows, qlen, 16, dict.fromkeys(k1.KDA_TAIL, True)))
    base, rb = _built(k1.KdaPreBuild(**kw, write_idx=2))
    got, r = _built(k1.KdaPreBuild(**kw, wi_rt=True))
    assert got == base
    assert r["lds"] == rb["lds"], (rb, r)
    # a spill would send the runner to the lean build: not worse than the wi build
    assert r["scratch"] <= rb["scratch"], (rb, r)
    assert r["vgpr_spill"] <= rb["vgpr_spill"], (rb, r)
    print({"rows": rows, "wi": rb, "wi_rt": r})

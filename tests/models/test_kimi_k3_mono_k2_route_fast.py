# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's route up to ``moe.LATQ_FIRST_ROWS`` rows selects on every wave
(``moe.stage_route_fast``): the same floor, candidates and ranks as wave 0's
select (``moe.stage_route``), and those builds compile without scratch or
VGPR spill."""

import random

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.stages import moe
from atom.mono.device.select import BATCH
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_kernels, trace


def test_route_fast_words_fit_the_slot_array():
    """``stage_route_fast``'s Int32 words sit in the route table's ``slot``
    array (E words), its regions apart; two experts a thread cover E; one
    16-candidate block a wave and candidates lane, lane + 64 cover
    ``ROUTE_CAP``."""
    assert moe.RF_FLOOR + WAVES * moe.TOPK + 1 <= moe.RF_WAVE
    assert moe.RF_WAVE + 2 * WAVES <= moe.RF_PART
    assert moe.RF_WORDS == moe.RF_PART + WAVES * 64 <= moe.E
    assert 2 * THREADS >= moe.E > THREADS
    assert moe.ROUTE_CAP == WAVES * BATCH == 2 * 64
    assert moe.ROUTE_CAP + BATCH <= moe.ROUTE_SLOTS


def _wave0(keys):
    """``stage_route``'s select (wave 0: expert lane + 64 i): its floor and
    candidates."""
    groups = [max(keys[e] for e in range(j, moe.E, 16)) for j in range(16)]
    floor = min(groups)
    return floor, [e for e in range(moe.E) if keys[e] >= floor]


def _fast(keys):
    """``stage_route_fast``: thread tid experts tid, tid + 512; the floor's
    groups by lane % 16; slots wave by wave, entry k = 0, 1, then lanes."""
    groups = {}
    for tid in range(THREADS):
        for e in (tid, tid + THREADS):
            if e < moe.E:
                g = (tid % 64) % 16
                groups[g] = max(groups.get(g, -(2**31)), keys[e])
    floor = min(groups.values())
    slots = []
    for w in range(WAVES):
        for k in range(2):
            for lane in range(64):
                e = w * 64 + lane + THREADS * k
                if e < moe.E and keys[e] >= floor:
                    slots.append(e)
    return floor, slots


def _ranked(keys, cand):
    """Every candidate's rank: how many candidates beat it (key, then id)."""
    sk = {e: (keys[e], moe.E - 1 - e) for e in cand}
    ranks = {e: sum(sk[o] > sk[e] for o in cand) for e in cand}
    return sorted((r, e) for e, r in ranks.items() if r < moe.TOPK)


@pytest.mark.parametrize("seed", range(40))
def test_route_fast_same_floor_candidates_and_ranks(seed):
    """The eight-wave layout gives wave 0's floor and candidate set, and by
    counting the same top 16 in the same order, ties included (keys drawn
    from a few values, so many are equal)."""
    rng = random.Random(seed)
    spread = rng.choice([4, 50, 2**31 - 1])
    keys = [rng.randrange(-spread, spread) for _ in range(moe.E)]
    f0, c0 = _wave0(keys)
    f1, c1 = _fast(keys)
    assert f0 == f1 and sorted(c0) == sorted(c1)
    assert len(c1) >= moe.TOPK
    top = _ranked(keys, c1)
    assert [r for r, _ in top] == list(range(moe.TOPK))
    want = sorted(range(moe.E), key=lambda e: (keys[e], -e), reverse=True)
    assert [e for _, e in top] == want[: moe.TOPK]


@pytest.mark.parametrize("w8", [False, True])
@pytest.mark.parametrize("rows", [6, 8, 12, 15, 16])
def test_compile_route_fast_widths(rows, w8, tmp_path, monkeypatch):
    """Up to 15 rows the build takes ``stage_route_fast``, past them wave 0's
    select; either way no scratch or VGPR spill."""
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    cuda_was_initialized = torch.cuda.is_initialized()
    launcher = k2.build(k2.K2Build(tokens=rows, nblocks=4, w8=w8))
    rec = trace(launcher, k2.ABI)
    assert not rec.unnamed
    compile_kernels([(launcher, k2.ABI)])
    (r,) = launcher_resources(launcher)
    assert r["scratch"] == r["vgpr_spill"] == 0, r
    assert cuda_was_initialized or not torch.cuda.is_initialized()
    print({"rows": rows, "w8": w8, "vgpr": r["vgpr"], "sgpr": r["sgpr"]})

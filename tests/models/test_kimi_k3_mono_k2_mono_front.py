# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K2's mono-front switches, each off by default, each the same sums:
``ug_early`` (past 15 rows the first ug task's w13 issued under the latent's
gather), ``sgu_ahead`` (past one token group the shared gate/up's x two units
ahead), ``route_fast`` (up to 15 rows the route's select on every wave, the
same floor, candidates and ranks), ``early_dma`` (past one token group the
early GEMVs' x staged by LDS DMA, the same LDS rows); and
ATOM_MONO_K2_FRONT_AB, which turns named front switches on at every other
block of 4 layers (an A/B inside one run)."""

import random
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.stages import moe
from atom.mono.device.select import BATCH
from atom.mono.plan.execution import THREADS, WAVES
from atom.mono.runtime.compile import _code_object, kernel_resources, trace

NEW = ("ug_early", "sgu_ahead", "route_fast", "early_dma")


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
    the top 16 (key, then id = E - 1 - e, descending)."""
    groups = [max(keys[e] for e in range(j, moe.E, 16)) for j in range(16)]
    floor = min(groups)
    cand = [
        e
        for i in range(moe.E // 64)
        for e in range(i * 64, i * 64 + 64)
        if keys[e] >= floor
    ]
    return floor, cand


def _fast(keys):
    """``stage_route_fast``: thread tid experts tid, tid + 512; the floor's
    groups by lane % 16; slots wave by wave, entry k = 0, 1, then lanes."""
    entries = lambda tid: [e for e in (tid, tid + THREADS) if e < moe.E]
    groups = {}
    for tid in range(THREADS):
        for e in entries(tid):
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


def _runner(front, odd=()):
    obj = object.__new__(runner.K3MonoDecodeRunner)
    obj.skip_padding = obj.debug = obj.down_peek = obj.ug_place = False
    obj.front = front
    obj.front_ab = dict.fromkeys(odd, True)
    seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
    moe_plan = SimpleNamespace(blocks=3, write_idx=-1, seam=seam, ln_eps=1e-5)
    obj.plans = [SimpleNamespace(layer_id=l, moe=moe_plan) for l in (3, 7)]
    return obj


@pytest.mark.parametrize("rows", [6, 8, 12, 24, 42])
def test_front_ab_turns_switches_on_at_its_blocks_only(rows):
    base = {"group0_first": True, "early_ahead": True}
    plain = _runner(base)._k2_keys(rows, 6)
    keys = _runner(base, ("ug_early", "route_fast"))._k2_keys(rows, 6)
    assert keys[3] == plain[3] == plain[7]
    want = {**base, "ug_early": True, "route_fast": True}
    assert keys[7] == _runner(want)._k2_keys(rows, 6)[7]
    assert keys[7] != keys[3]


def test_front_ab_blocks():
    """Blocks of 4 alternate, starting off: an on layer has off layers of its
    position in the (KDA, KDA, KDA, DSA) block 4 before and 4 after."""
    on = [runner.front_ab_on(l) for l in range(92)]
    assert on[:12] == [False] * 4 + [True] * 4 + [False] * 4
    for l in range(4, 88):
        if on[l]:
            assert not on[l - 4] and not on[l + 4]


def test_front_ab_names_front_switches(monkeypatch):
    monkeypatch.setattr(runner, "group_agree", lambda v, group: v)
    monkeypatch.setenv("ATOM_MONO_K2_FRONT_AB", "")
    assert runner._agree_front_ab(None) == {}
    monkeypatch.setenv("ATOM_MONO_K2_FRONT_AB", "ug_early,route_fast")
    assert runner._agree_front_ab(None) == {"ug_early": True, "route_fast": True}
    monkeypatch.setenv("ATOM_MONO_K2_FRONT_AB", "ug_early,down_peek")
    with pytest.raises(RuntimeError, match="down_peek"):
        runner._agree_front_ab(None)


def test_route_fast_needs_route_parts():
    with pytest.raises(AssertionError):
        k2.build(k2.K2Build(tokens=8, nblocks=2, route_fast=True))


def k2b_dma_growth(rows):
    """``early_dma``'s LDS past the default build's: its buffers past ``xl``."""
    xl = 16 * (moe.gemv.slab_width(moe.HIDDEN, 16) + moe.gemv.LDS_PAD) * 2
    return max(0, moe.dma_words() * 4 - xl)


def test_dma_rows_cover_each_unit_once():
    """``gemv.rows_dma``: instruction j = wave + WAVES it of a wave moves (row
    j / halves, half j % halves) into LDS rows below 16 (the unit buffer's);
    together they cover every (row, half) of the unit, a row past ``rows``
    taking the last row's copy; a wave's LDS address advances by a fixed step
    (``dma_base`` + an immediate); a lane's 16 B stay in its row's KGROUP
    columns."""
    g = moe.gemv
    xrow = g.KGROUP + g.LDS_PAD
    for rows in range(1, 17):
        for k in (1024, 768, 512):
            halves = g.dma_halves(k)
            step = (WAVES // halves) * xrow * 2
            seen = set()
            for w in range(WAVES):
                base = ((w // halves) * xrow + (w % halves) * g.DMA_COLS) * 2
                for it in range(g.dma_count(rows, k)):
                    j = w + WAVES * it
                    lds_row, h = j // halves, j % halves
                    assert lds_row < 16
                    assert base + it * step == (lds_row * xrow + h * g.DMA_COLS) * 2
                    seen.add((min(lds_row, rows - 1), h))
            assert seen == {(t, h) for t in range(rows) for h in range(halves)}
            for h in range(halves):
                for lane in range(64):
                    col = min(h * g.DMA_COLS + lane * 8, k - 8)
                    assert 0 <= col <= k - 8
                    assert h * g.DMA_COLS + lane * 8 + 8 <= g.KGROUP
    # a wait counts the units in flight past it: within vmcnt's 6 bits
    assert (moe.DMA_DEPTH - 1) * g.dma_count(16, g.KGROUP) <= 63


def _compiled(key):
    launcher = k2.build(key)
    rec = trace(launcher, k2.ABI)
    assert not rec.unnamed
    (artifact,) = launcher._mem_cache.values()
    r = kernel_resources(_code_object(artifact._ir_text))
    return {(a.stage, a.region, a.space, a.kind) for a in rec.accesses}, r


@pytest.mark.parametrize(
    ("rows", "qlen", "name"),
    [
        (6, 6, "route_fast"),
        (8, 8, "route_fast"),
        (12, 6, "route_fast"),
        (24, 6, "ug_early"),
        (42, 6, "ug_early"),
        (18, 6, "sgu_ahead"),
        (42, 6, "sgu_ahead"),
        (24, 6, "early_dma"),
        (42, 6, "early_dma"),
    ],
)
def test_compile_serving_builds(rows, qlen, name, tmp_path, monkeypatch):
    """A serving build (the default hand-offs and front, ``group0_first``)
    with the switch, off and on: the same hand-offs and LDS, no scratch or
    VGPR spill after the runner's lean fallback (``runner._lean_k2``,
    unpaired sgu weights), which ``ug_early`` and ``route_fast`` never need;
    ``sgu_ahead`` at 18 rows fits paired where its off build does not, past
    that it needs the fallback."""
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    cuda_was_initialized = torch.cuda.is_initialized()
    hand = {"latq_first": True, "batch_polls": True, "route_parts": True, "ln_sq": True}
    on = dict.fromkeys(k2.FRONT[:4], True)
    seen, lean = {}, {}
    for arm in (False, True):
        front = k2.front_at(rows, {**on, name: arm})
        assert front[name] == arm
        key = k2.K2Build(
            tokens=rows, nblocks=7, qlen=qlen, **k2.handoffs_at(rows, hand), **front
        )
        acc, r = _compiled(key)
        lean[arm] = bool(r["scratch"] or r["vgpr_spill"])
        if lean[arm]:
            acc, r = _compiled(runner._lean_k2(key))
        assert r["scratch"] == r["vgpr_spill"] == 0, (arm, r)
        seen[arm] = (acc, r)
    expect = {(18, "sgu_ahead"): (True, False), (42, "sgu_ahead"): (False, True)}
    assert (lean[False], lean[True]) == expect.get((rows, name), (False, False))
    assert seen[True][0] == seen[False][0]
    # ``early_dma``'s four unit buffers may outgrow the early LDS by a little
    grow = k2b_dma_growth(rows) if name == "early_dma" else 0
    assert seen[True][1]["lds"] - seen[False][1]["lds"] == grow
    assert cuda_was_initialized or not torch.cuda.is_initialized()
    print(
        {"rows": rows, name: {a: (r["vgpr"], r["sgpr"]) for a, (_, r) in seen.items()}}
    )

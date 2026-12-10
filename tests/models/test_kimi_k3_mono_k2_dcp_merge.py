# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""K2's ``dcp_merge`` (ATOM_MONO_K2_DCP_MERGE, off by default): a DSA layer's
DCP8 LSE merge inside its K2 launch, up to one token group. Off, every build
is the one it was; on, only the DSA layers' narrow builds change, every other
region keeps its offset, and the push, the combine and the core rows each
cover their items once. Whether the merged rows carry aiter's bits needs a
GPU (GSM8K, a step A/B)."""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.config import MAX_ROWS, layer_block
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.attention import dcp_merge as dm
from atom.mono.plan.execution import BLOCKS, WAVES
from atom.mono.plan.trace import Space
from atom.mono.runtime.compile import _code_object, kernel_resources, trace
from atom.utils import envs

DSA = {i for i in range(93) if i % 4 == 3}


def test_off_by_default_and_named_only_when_on(monkeypatch):
    monkeypatch.delenv("ATOM_MONO_K2_DCP_MERGE", raising=False)
    assert envs.ATOM_MONO_K2_DCP_MERGE is False
    assert runner.K3MonoDecodeRunner.dcp_merge is False
    key = k2.K2Build(tokens=8, nblocks=3, qlen=8)
    assert key.dcp_merge is False and "_dm" not in k2.symbol(key)
    on = k2.K2Build(tokens=8, nblocks=3, qlen=8, dcp_merge=True)
    assert "_dm1_" in k2.symbol(on)


def _stub(on):
    o = object.__new__(runner.K3MonoDecodeRunner)
    o.dcp_merge, o.debug, o.timelines, o.front_ab = on, False, {}, {}
    o.dcp_uv = False
    o.handoffs = {n: True for n in k2.HANDOFFS}
    o.front = {}
    seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
    o.plans = [
        SimpleNamespace(
            layer_id=layer,
            ffn_only=layer in DSA,
            moe=SimpleNamespace(
                blocks=layer_block(layer)[0],
                write_idx=layer_block(layer)[1],
                seam=seam,
                ln_eps=1e-5,
            ),
        )
        for layer in range(1, 93)
    ]
    return o


@pytest.mark.parametrize("rows", [1, 8, 16, 17, 64])
def test_only_the_dsa_layers_narrow_builds_take_it(rows):
    off, on = _stub(False)._k2_keys(rows), _stub(True)._k2_keys(rows)
    for layer, key in on.items():
        expect = layer in DSA and rows <= dm.MAX_ROWS
        assert key.dcp_merge == expect and not key.dcp_uv, (rows, layer)
        assert key == (
            off[layer]
            if not expect
            else off[layer].__class__(**{**off[layer].__dict__, "dcp_merge": True})
        )


@pytest.mark.parametrize("s", [1, 8, 16, MAX_ROWS])
def test_every_other_region_keeps_its_offset(s):
    extra = ("rlogp", "lsq")
    base, more = k2.peer_layout(s, extra), k2.peer_layout(s, extra + ("cmb",))
    assert {r: more[r] for r in base} == base
    end = max(o + n for o, n in base.values())
    assert more["cmb"][0] >= end
    assert more["cmb"][1] == dm.cmb_pairs(min(s, dm.MAX_ROWS)) * 8
    if s <= dm.MAX_ROWS:
        key = k2.K2Build(tokens=s, nblocks=3)
        on = k2.K2Build(tokens=s, nblocks=3, dcp_merge=True)
        for layout in (k2.scratch_layout, k2.plain_layout):
            a, b = layout(key), layout(on)
            assert {r: b[r] for r in a} == a
            end = max(o + n for o, n in a.values())
            new = set(b) - set(a)
            assert new == ({"crdy"} if layout is k2.scratch_layout else {"core"})
            assert all(b[r][0] >= end for r in new)
        assert k2.plain_layout(on)["core"][1] == s * 1536 * 2
    assert k2.peer_extra(k2.K2Build(tokens=1, nblocks=1, dcp_merge=True)) == ("cmb",)


@pytest.mark.parametrize("s", range(1, dm.MAX_ROWS + 1))
def test_push_combine_and_core_cover_each_item_once(s):
    # push: wave w of CTA b past the combine's, pass i -> item (t, h) of this
    # rank's 8 owners; the W_UV push likewise, an item (head, 16 v rows)
    for nr in (s * dm.NH, dm.NG * dm.VC):
        slots = dm.push_slots(s)
        pushed = [
            (w + WAVES * i) * slots + b - dm.ctas(s)
            for i in range(-(-nr // (slots * WAVES)))
            for w in range(WAVES)
            for b in range(dm.ctas(s), BLOCKS)
        ]
        assert sorted(g for g in pushed if g < nr) == list(range(nr))
    nr = s * dm.NH
    # o_proj: every task once; the combine CTAs none, their tasks on the
    # AttnRes CTAs past them (``layer.merged_tasks``)
    tasks = []
    for b in range(BLOCKS):
        if b >= k2.O0:
            tasks += [k2.o_slot(b), k2.o_slot(b) + BLOCKS]
        elif b >= dm.ctas(s):
            n = dm.ctas(s)
            tasks += [
                k2.o_slot(b),
                k2.o_slot(b - n) if b < 2 * n else k2.o_slot(b) + BLOCKS,
            ]
    assert sorted(t for t in tasks if t < k2.OTASKS) == list(range(k2.OTASKS))
    # combine: CTA b < ctas(s), wave w -> item WAVES b + w (past the last
    # one: no store)
    items = [b * WAVES + w for b in range(dm.ctas(s)) for w in range(WAVES)]
    assert sorted(i for i in items if i < nr) == list(range(nr))
    assert len(items) - nr < WAVES and 2 * dm.ctas(s) <= k2.O0
    # CMB slots: disjoint, inside the region, 16 B aligned
    slots = {
        dm.cmb_pair(s, src, t, h)
        for src in range(dm.TP)
        for t in range(s)
        for h in range(dm.NH)
    }
    assert len(slots) == dm.TP * s * dm.NH
    assert max(slots) + dm.CW <= dm.cmb_pairs(s)
    assert all(p % 2 == 0 for p in slots) and dm.LSE_AT + 1 <= dm.CW
    # core words: lanes 0 .. 31 two each of (t, h)'s 64
    words = [
        (t * dm.NH + h) * dm.VW + 2 * ln + k
        for t in range(s)
        for h in range(dm.NH)
        for ln in range(32)
        for k in (0, 1)
    ]
    assert sorted(words) == list(range(dm.core_bytes(s) // 4))


def _compiled(key):
    launcher = k2.build(key)
    rec = trace(launcher, k2.ABI)
    (art,) = launcher._mem_cache.values()
    r = kernel_resources(_code_object(art._ir_text))
    return rec, r


@pytest.mark.parametrize(
    ("rows", "qlen", "uv"), [(8, 8, False), (16, 8, False), (8, 8, True)]
)
def test_compile_serving_builds(rows, qlen, uv, tmp_path, monkeypatch):
    """A serving build, off and on: on adds exactly the merge's hand-offs, the
    same LDS, no spill after the runner's lean fallback (16 rows takes it, and
    ``dcp_uv`` at 8)."""
    monkeypatch.setenv("ARCH", "gfx950")
    monkeypatch.setenv("FLYDSL_RUNTIME_CACHE_DIR", str(tmp_path))
    cuda_was_initialized = torch.cuda.is_initialized()
    hand = {n: True for n in k2.HANDOFFS}
    front = k2.front_at(rows, dict.fromkeys(k2.FRONT[:5], True))
    seen = {}
    for arm in (False, True):
        key = k2.K2Build(
            tokens=rows,
            nblocks=7,
            qlen=qlen,
            down_peek=True,
            ug_place=True,
            dcp_merge=arm,
            dcp_uv=arm and uv,
            **k2.handoffs_at(rows, hand),
            **front,
        )
        rec, r = _compiled(key)
        if r["scratch"] or r["vgpr_spill"]:
            rec, r = _compiled(runner._lean_k2(key))
        assert r["scratch"] == r["vgpr_spill"] == 0, (arm, r)
        assert not rec.unnamed
        seen[arm] = ({(a.stage, a.region, a.space, a.kind) for a in rec.accesses}, r)
    (off, r_off), (on, r_on) = seen[False], seen[True]
    assert on - off == {
        ("k2.cmb", "cmb", Space.PEER, "put"),
        ("k2.cmb", "cmb", Space.PEER, "poll"),
        ("k2.cmb", "crdy", Space.SCRATCH, "put"),
        ("k2.o", "crdy", Space.SCRATCH, "poll"),
    }
    assert off <= on
    assert r_on["lds"] == r_off["lds"]
    assert cuda_was_initialized or not torch.cuda.is_initialized()


def test_k2_takes_merge_inputs_exactly_when_built_for_them():
    off = k2.K2Build(tokens=8, nblocks=3)
    on = k2.K2Build(tokens=8, nblocks=3, dcp_merge=True)
    names = ("dcp_o", "dcp_lse", "dcp_gate", "dcp_gate_sb", "dcp_rows", "dcp_wv")
    assert runner._merge_args(off, None) == dict.fromkeys(names, 0)
    o, lse = torch.zeros(8, 96, 128), torch.zeros(8, 96)
    rows = torch.zeros(8, dtype=torch.int32)
    gate = torch.zeros(8, 2048)[:, :1536]
    got = runner._merge_args(on, (o, lse, rows, gate))
    assert got == {
        "dcp_o": o.data_ptr(),
        "dcp_lse": lse.data_ptr(),
        "dcp_gate": gate.data_ptr(),
        "dcp_gate_sb": 2048,
        "dcp_rows": rows.data_ptr(),
        "dcp_wv": 0,
    }
    uv = k2.K2Build(tokens=8, nblocks=3, dcp_merge=True, dcp_uv=True)
    w_v = torch.zeros(96, 128, 512)
    assert runner._merge_args(uv, (o, lse, rows, gate, w_v))["dcp_wv"] == w_v.data_ptr()
    with pytest.raises(RuntimeError):
        runner._merge_args(uv, (o, lse, rows, gate))
    assert set(names) <= set(k2.ABI.names)
    with pytest.raises(RuntimeError):
        runner._merge_args(on, None)
    with pytest.raises(RuntimeError):
        runner._merge_args(off, (o, lse, rows, gate))

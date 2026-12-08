# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""ATOM_DSPARK_FUSED_DRAFT_PREP writes what the torch chains it replaces
write, bit for bit (`dspark_fused_prep`): the ring block metadata against
`_build_paged_block_metadata`'s ring branch with the FlyDSL read, the context
tag write against its `index_copy_`, the K/V saturation against two clamps.
Needs a GPU, or a CPU run under ``TRITON_INTERPRET=1`` (set before import)."""

from __future__ import annotations

import os

import pytest
import torch

if torch.cuda.is_available():
    DEV = "cuda"
elif os.environ.get("TRITON_INTERPRET") == "1":
    DEV = "cpu"
else:
    pytest.skip("needs a GPU or TRITON_INTERPRET=1", allow_module_level=True)

from atom.model_ops.attentions import dspark_swa_flydsl as fly
from atom.spec_decode.dspark_fused_prep import (
    fill_ring_block_fused,
    saturate_kv,
    write_ring_tags,
)
from atom.spec_decode.dspark_window_ring import (
    ring_block_slots,
    ring_window_avail,
)

W, E = 2048, 64


def _ring(T, slots_total, row_slots, anchors, seed, holes):
    R = -(-(W + T + 1 + E) // E) * E
    g = torch.Generator().manual_seed(seed)
    # other slots hold other requests' tags; -1 is "never written"
    tags = torch.randint(-1, 400_000, (slots_total, R), generator=g, dtype=torch.int32)
    for j, (s, a) in enumerate(zip(row_slots.tolist(), anchors.tolist())):
        if s < 0:
            continue
        p = torch.arange(max(0, a + 1 - R), a + 1)
        tags[s, p % R] = p.to(torch.int32)
        if holes and j % 2 == 0:
            h = torch.arange(max(0, a + 2 - W) + 5, max(0, a + 2 - W) + 40)
            tags[s, h % R] = -1
        if holes and j % 3 == 1:
            tags[s, a % R] = -1  # the anchor's own key
    store = torch.cat([tags.view(-1), torch.tensor([-5], dtype=torch.int32)])
    return R, store


def _torch_chain(row_slots, anchors, T, sched, tags, store, sl, km, tb, bp, slots, ctx):
    """The proposer's ring branch and `KimiK3DSparkGQASWA.prepare_ring_block`
    with the FlyDSL read's `prepare_ring`, as they run unfused."""
    bs = anchors.shape[0]
    torch.add(
        anchors.view(bs, 1), torch.arange(1, T + 1, device=DEV).view(1, T), out=bp
    )
    ctx.copy_(anchors + (1 + T))
    R = tags.shape[1]
    ring_block_slots(row_slots, bp, sched, R, slots)
    dump = store.shape[0] - 1
    store.index_fill_(0, torch.where(slots >= 0, slots, dump).view(-1), -1)
    avail = ring_window_avail(tags, row_slots, anchors, W)
    fly.fill_ring_shifted(row_slots, bp, avail, sched, W, R, E, sl, km, tb)


@pytest.mark.parametrize("T", [5, 8])
@pytest.mark.parametrize("mode", ["long", "short", "hole", "pads"])
def test_ring_block_meta_matches_the_torch_chain(T, mode):
    seed = T * 10 + len(mode)
    g = torch.Generator().manual_seed(seed)
    slots_total, bs = 9, 6
    row_slots = torch.randperm(slots_total, generator=g)[:bs].to(torch.int32)
    if mode == "short":
        anchors = torch.randint(0, 3 * W // 2, (bs,), generator=g)
        anchors[0] = 0
    else:
        anchors = torch.randint(4 * W, 300_000, (bs,), generator=g)
    sched = bs
    if mode == "pads":
        sched = 3
        row_slots[1] = -1  # a real row without a slot
        row_slots[3:] = -1  # pad rows, as `_stage_ring_slots` stages them
        row_slots[5] = row_slots[0]  # a pad row that reads a live ring
        anchors[3:] = 0  # `_stage_anchors`
    R, store0 = _ring(T, slots_total, row_slots, anchors, seed, mode == "hole")
    ncol = fly.ring_table_cols(R, W, T, E)
    anchors = anchors.to(DEV)
    row_slots = row_slots.to(DEV)

    def bufs():
        store = store0.clone().to(DEV)
        tags = store[: slots_total * R].view(slots_total, R)
        i32 = {"dtype": torch.int32, "device": DEV}
        i64 = {"dtype": torch.int64, "device": DEV}
        return (
            store,
            tags,
            torch.full((bs + 2,), 77, **i32),  # seq_lens past bs untouched
            torch.full((bs + 2,), 77, **i32),
            torch.full((bs + 2, ncol), 77, **i32),
            torch.full((bs, T), 77, **i64),
            torch.full((bs, T), 77, **i64),
            torch.full((bs,), 77, **i32),
        )

    want = bufs()
    store, tags, sl, km, tb, bp, slots, ctx = want
    _torch_chain(row_slots, anchors, T, sched, tags, store, sl, km, tb, bp, slots, ctx)
    got = bufs()
    store, tags, sl, km, tb, bp, slots, ctx = got
    fill_ring_block_fused(
        row_slots, anchors, bp, slots, ctx, sched, tags, store, W, E, sl, km, tb
    )
    names = (
        "tag_store",
        "tags",
        "seq_lens",
        "kmin",
        "tables",
        "positions",
        "slots",
        "ctx",
    )
    for name, w, x in zip(names, want, got):
        if name == "tag_store":  # the dump element is write-only
            w, x = w[:-1], x[:-1]
        assert torch.equal(w.cpu(), x.cpu()), name
    if mode == "hole":  # the holes reach the read: kmin is not the window start
        assert (want[3][:bs:2] > 0).any()


def test_tag_write_matches_index_copy():
    g = torch.Generator().manual_seed(7)
    n, size = 300, 5000
    slots = torch.randperm(size - 1, generator=g)[:n].to(torch.int64)
    slots[::7] = -1
    positions = torch.randint(0, 2**31 - 1, (n,), generator=g, dtype=torch.int64)
    store0 = torch.randint(-1, 1000, (size,), generator=g, dtype=torch.int32)
    want = store0.clone()
    dump = size - 1
    want.index_copy_(0, torch.where(slots >= 0, slots, dump), positions.to(torch.int32))
    got = store0.clone().to(DEV)
    write_ring_tags(got, slots.to(DEV), positions.to(DEV))
    assert torch.equal(want[:-1], got[:-1].cpu())
    write_ring_tags(got, slots[:0].to(DEV), positions[:0].to(DEV))  # no rows


@pytest.mark.parametrize("fmax", [448.0, 240.0])
def test_saturate_kv_matches_two_clamps(fmax):
    g = torch.Generator().manual_seed(int(fmax))
    n, q, kv = 13, 96, 128
    qkv = (torch.randn(n, q + 2 * kv, generator=g) * 400).to(torch.bfloat16)
    qkv[0, q] = 0.0
    qkv[1, q + 1] = -0.0
    qkv[2, q + kv + 2] = fmax
    qkv[3, q + kv + 3] = float("-inf")
    qkv[4, q + 4] = float("nan")
    qkv = qkv.to(DEV)
    _, k, v = qkv.split([q, kv, kv], dim=-1)
    k = k.contiguous().view(n, 2, kv // 2)  # [N, H, D], as a rope may leave it
    wk, wv = k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)
    gk, gv = saturate_kv(k, v, fmax)
    assert gk.shape == wk.shape and gv.shape == wv.shape
    assert gk.is_contiguous() and gv.is_contiguous()
    assert torch.equal(torch.isnan(gk), torch.isnan(wk))
    for w, x in ((wk, gk), (wv, gv)):
        w, x = w.cpu(), x.cpu()
        ok = ~torch.isnan(w)
        assert torch.equal(w[ok].view(torch.int16), x[ok].view(torch.int16))


def test_switch_is_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_DSPARK_FUSED_DRAFT_PREP", raising=False)
    assert not envs.ATOM_DSPARK_FUSED_DRAFT_PREP
    monkeypatch.setenv("ATOM_DSPARK_FUSED_DRAFT_PREP", "1")
    assert envs.ATOM_DSPARK_FUSED_DRAFT_PREP

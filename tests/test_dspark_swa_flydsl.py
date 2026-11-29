# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""The released DSpark draft's window read on the FlyDSL SWA GQA kernel over the
window ring (`dspark_swa_flydsl`, ``ATOM_DSPARK_SWA_FLYDSL``).

CPU: the shifted metadata against the ring's addressing, key by key, as the
kernel walks it (wrap, short contexts, holes, pad rows), the tile plan, the
config gate and the switch's default. GPU (gfx950): the read against an fp32
reference over a real ring, bf16 and fp8, and a CUDA-graph replay."""

from __future__ import annotations

import pytest
import torch

from atom.model_ops.attentions import dspark_swa_flydsl as fly
from atom.spec_decode.dspark_window_ring import ring_window_avail

W, E, HKV, HQ, D = 2048, 64, 2, 12, 64


def _ring_tokens(T):
    return -(-(W + T + 1 + E) // E) * E


def _batch(reqs, T, slots_total, mode, seed):
    R = _ring_tokens(T)
    g = torch.Generator().manual_seed(seed)
    slots = torch.randperm(slots_total, generator=g)[:reqs].to(torch.int32)
    if mode == "short":
        anchors = torch.randint(0, 3 * W // 2, (reqs,), generator=g)
        anchors[0] = 0
    else:
        anchors = torch.randint(4 * R, 200_000, (reqs,), generator=g)
        anchors[-1] = 40 * R - 7  # row 0's window wraps the ring end
    tags = torch.full((slots_total, R), -1, dtype=torch.int32)
    for s, a in zip(slots.tolist(), anchors.tolist()):
        p = torch.arange(max(0, a + 1 - R), a + 1)
        tags[s, p % R] = p.to(torch.int32)
    if mode == "hole":
        for j, (s, a) in enumerate(zip(slots.tolist(), anchors.tolist())):
            if j % 2 == 0:
                first = max(0, a + 2 - W)
                p = torch.arange(first, first + 37)
                tags[s, p % R] = -1
    bp = anchors.view(-1, 1) + torch.arange(1, T + 1).view(1, -1)
    return slots, anchors, bp, tags, R


def _walk(sl, km, tb, T, b):
    """The keys the kernel reads for request b's rows: (shifted position, page entry)."""
    seq = int(sl[b])
    out = []
    for i in range(T):
        P = seq - T + i
        lo = max(P - W + 1, 0, int(km[b]))
        out.append([(k, int(tb[b, k // E]) * E + k % E) for k in range(lo, P + 1)])
    return out


@pytest.mark.parametrize("T", [5, 6])
@pytest.mark.parametrize("mode", ["normal", "short", "hole"])
def test_shifted_metadata_reads_each_rows_window_from_the_ring(T, mode):
    reqs, slots_total = 6, 9
    slots, anchors, bp, tags, R = _batch(
        reqs, T, slots_total, mode, seed=T * 10 + len(mode)
    )
    avail = ring_window_avail(tags, slots, anchors, W)
    ncol = fly.ring_table_cols(R, W, T, E)
    sl = torch.zeros(reqs, dtype=torch.int32)
    km = torch.zeros(reqs, dtype=torch.int32)
    tb = torch.full((reqs, ncol), -7, dtype=torch.int32)
    fly.fill_ring_shifted(slots, bp, avail, reqs, W, R, E, sl, km, tb)
    for b in range(reqs):
        shift = int(bp[b, -1]) + 1 - int(sl[b])
        assert shift >= 0 and shift % R == 0
        # the kernel's last tile stays inside the table
        assert (int(sl[b]) - 1) // E < ncol
        for i, keys in enumerate(_walk(sl, km, tb, T, b)):
            P = int(bp[b, i])
            want_lo = max(P - W + 1, 0, int(avail[b]))
            assert [k + shift for k, _ in keys] == list(range(want_lo, P + 1))
            for k, row in keys:
                assert row == int(slots[b]) * R + (k + shift) % R
                pos = k + shift
                # every read key is the ring's: a tagged context key or one of the block's rows
                assert pos > int(anchors[b]) or int(tags[slots[b], pos % R]) == pos


def test_pad_rows_and_slotless_requests_get_no_work():
    T = 5
    slots, anchors, bp, tags, R = _batch(6, T, 9, "normal", seed=3)
    slots[1] = -1
    avail = ring_window_avail(tags, slots, anchors, W)
    ncol = fly.ring_table_cols(R, W, T, E)
    sl = torch.full((8,), 99, dtype=torch.int32)
    km = torch.full((8,), 99, dtype=torch.int32)
    tb = torch.full((8, ncol), 99, dtype=torch.int32)
    fly.fill_ring_shifted(slots, bp, avail, 4, W, R, E, sl, km, tb)
    assert sl[[1, 4, 5]].tolist() == [0, 0, 0]
    assert int(tb[[1, 4, 5]].abs().sum()) == 0
    assert (sl[[0, 2, 3]] > 0).all()
    # rows past the batch are not touched
    assert sl[6:].tolist() == [99, 99]


def test_tile_plan_matches_vllm():
    # vLLM flydsl_swa_gqa._config / _num_splits at window 2048
    assert fly.tile_config(5, 1) == (2, 4)
    assert fly.tile_config(5, 5) == (2, 8)
    assert fly.tile_config(6, 8) == (3, 4)
    assert fly.tile_config(16, 3) == (6, 2)
    assert fly.num_splits(W, 5, 4) == 33
    assert fly.num_splits(W, 5, 8) == 17
    assert fly.num_splits(W, 6, 2) == 65


def test_config_gate():
    ok = {
        "num_heads": 12,
        "num_kv_heads": 2,
        "head_size": 64,
        "block_rows": 5,
        "window": W,
        "kv_dtype": torch.float8_e4m3fn,
        "page_tokens": E,
        "check_device": False,
    }
    assert fly.flydsl_swa_config_reason(**ok) is None
    for k, v in (
        ("head_size", 128),
        ("num_heads", 16),
        ("block_rows", 17),
        ("kv_dtype", torch.float16),
        ("page_tokens", 40),
        ("window", 0),
    ):
        assert fly.flydsl_swa_config_reason(**{**ok, k: v}) is not None, k


def test_switch_is_off_by_default(monkeypatch):
    from atom.utils import envs

    monkeypatch.delenv("ATOM_DSPARK_SWA_FLYDSL", raising=False)
    assert not envs.ATOM_DSPARK_SWA_FLYDSL
    monkeypatch.setenv("ATOM_DSPARK_SWA_FLYDSL", "1")
    assert envs.ATOM_DSPARK_SWA_FLYDSL


# ---- GPU --------------------------------------------------------------------------------


def _gfx950():
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"


gpu = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")


def _reference(q, k_all, v_all, slots, bp, avail, R, scale):
    reqs, T = bp.shape
    out = torch.zeros(reqs * T, HQ, D, dtype=torch.float32, device=q.device)
    qf = q.float().view(reqs, T, HKV, HQ // HKV, D)
    for b in range(reqs):
        for i in range(T):
            P = int(bp[b, i])
            pos = torch.arange(max(P - W + 1, 0, int(avail[b])), P + 1, device=q.device)
            k = k_all[int(slots[b]), pos % R].float()
            v = v_all[int(slots[b]), pos % R].float()
            p = torch.softmax(torch.einsum("hgd,nhd->hgn", qf[b, i], k) * scale, -1)
            out[b * T + i] = torch.einsum("hgn,nhd->hgd", p, v).reshape(HQ, D)
    return out


@gpu
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("T", [5, 6])
@pytest.mark.parametrize("mode", ["normal", "short", "hole"])
def test_read_matches_fp32_reference(dtype, T, mode):
    dev = torch.device("cuda")
    slots_total, reqs = 9, 6
    slots, anchors, bp, tags, R = _batch(reqs, T, slots_total, mode, seed=17 + T)
    slots, anchors, bp, tags = (x.to(dev) for x in (slots, anchors, bp, tags))
    kv = torch.randn(2, slots_total, R, HKV, D, device=dev).to(dtype)
    pages = R // E
    kc = kv[0].view(slots_total * pages, E, HKV, D)
    vc = kv[1].view(slots_total * pages, E, HKV, D)
    read = fly.DSparkGQAWindowFlyDSLRingRead(
        dev,
        max_bs=8,
        num_heads=HQ,
        num_kv_heads=HKV,
        block_rows=T,
        head_size=D,
        page_tokens=E,
        ring_tokens=R,
        kv_dtype=dtype,
        softmax_scale=D**-0.5,
        window=W,
    )
    read.check_cache(kc, vc)
    avail = ring_window_avail(tags, slots, anchors, W)
    read.prepare_ring(slots, bp, avail, reqs, pages)
    q = torch.randn(reqs * T, HQ, D, device=dev, dtype=torch.bfloat16)
    one = torch.ones(1, device=dev)
    out = read(q, kc, vc, one, one)
    ref = _reference(q, kv[0], kv[1], slots, bp, avail, R, D**-0.5)
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 1e-2, rel
    assert (out.float() - ref).abs().max() < 3e-2


@gpu
def test_graph_replay_reads_the_new_metadata():
    dev = torch.device("cuda")
    T, reqs, slots_total = 5, 8, 12
    dtype = torch.float8_e4m3fn
    R = _ring_tokens(T)
    pages = R // E
    kv = torch.randn(2, slots_total, R, HKV, D, device=dev).to(dtype)
    kc = kv[0].view(slots_total * pages, E, HKV, D)
    vc = kv[1].view(slots_total * pages, E, HKV, D)
    read = fly.DSparkGQAWindowFlyDSLRingRead(
        dev,
        max_bs=reqs,
        num_heads=HQ,
        num_kv_heads=HKV,
        block_rows=T,
        head_size=D,
        page_tokens=E,
        ring_tokens=R,
        kv_dtype=dtype,
        softmax_scale=D**-0.5,
        window=W,
    )
    read.check_cache(kc, vc)
    one = torch.ones(1, device=dev)
    q = torch.randn(reqs * T, HQ, D, device=dev, dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = read(q, kc, vc, one, one)
    for seed in (1, 2):
        slots, anchors, bp, tags, _ = _batch(reqs, T, slots_total, "normal", seed=seed)
        slots, anchors, bp, tags = (x.to(dev) for x in (slots, anchors, bp, tags))
        avail = ring_window_avail(tags, slots, anchors, W)
        read.prepare_ring(slots, bp, avail, reqs - 2, pages)
        g.replay()
        eager = read(q, kc, vc, one, one)
        torch.cuda.synchronize()
        n = (reqs - 2) * T
        assert torch.equal(out[:n], eager[:n])
        assert torch.isfinite(out.float()).all()
        assert not out[n:].any(), "pad requests' rows are zeros"
        ref = _reference(
            q[:n], kv[0], kv[1], slots[: reqs - 2], bp[: reqs - 2], avail, R, D**-0.5
        )
        assert (out[:n].float() - ref).norm() / ref.norm() < 1e-2

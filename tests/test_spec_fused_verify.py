# SPDX-License-Identifier: MIT
"""ATOM_SPEC_FUSED_VERIFY (`fused_verify`) against the stock verify
(`rejection_sample` on `topk_select` / `Sampler` draws): greedy rows' ids,
verdict and next ids bit for bit, ties to the lowest id; the synthetic walk
against its own uniforms replayed on the host; sampled rows from the
temperature softmax; and the same ids on two devices. Needs a GPU."""

import math

import pytest
import torch
import triton
import triton.language as tl

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from aiter import topk_select  # noqa: E402

from atom.model_ops import fused_verify as fv  # noqa: E402
from atom.model_ops.rejection_sampler import (  # noqa: E402
    _get_synthetic_cond_rates,
    rejection_sample,
)
from atom.model_ops.sampler import SAMPLER_EPS  # noqa: E402

V = 163840
K = 7


def _step(spans, dev, ties=False, match=0.7, seed=0):
    """A verify batch: request b holds spans[b] drafts and its bonus row, rows
    packed one request after another; draft r is input_ids[row r + 1]."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows = sum(n + 1 for n in spans)
    if ties:  # small integers: many equal maxima
        logits = torch.randint(0, 4, (rows, V), generator=g).to(torch.bfloat16)
    else:
        logits = torch.randn((rows, V), generator=g).to(torch.bfloat16)
    logits = logits.to(dev)
    argmax = topk_select(logits, 1, tie="low")[1].view(-1).cpu()
    target, bonus, row = [], [], 0
    input_ids = torch.randint(0, V, (rows + 1,), generator=g, dtype=torch.int32)
    for n in spans:
        for j in range(n):
            target.append(row + j)
            if torch.rand((), generator=g) < match:
                input_ids[row + j + 1] = argmax[row + j]
        bonus.append(row + n)
        row += n + 1
    cu = torch.tensor(spans, dtype=torch.int32).cumsum(0).to(torch.int32)
    return dict(
        logits=logits,
        input_ids=input_ids.to(dev),
        cu=cu.to(dev),
        target=torch.tensor(target, dtype=torch.int32, device=dev),
        bonus=torch.tensor(bonus, dtype=torch.int32, device=dev),
    )


def _fused(f, s, temps, cond=None):
    return f(
        s["logits"],
        s["input_ids"],
        s["cu"],
        s["target"],
        s["bonus"],
        K,
        temps,
        SAMPLER_EPS,
        cond,
    )


SPANS = ([7], [7, 7], [7, 0, 3, 7], [0], [2, 7, 7, 1, 7, 7, 5, 7])


def test_greedy_exact_match_is_the_stock_verify():
    for i, spans in enumerate(SPANS):
        if not sum(spans):  # the stock argmax takes no empty batch
            continue
        for ties in (False, True):
            s = _step(spans, "cuda", ties=ties, seed=i)
            bs = len(spans)
            temps = torch.full((bs,), SAMPLER_EPS, device="cuda")
            out, verdict, nxt = _fused(fv.FusedVerify(), s, temps)
            tl_rows = s["logits"].index_select(0, s["target"].long())
            bonus_ids = topk_select(
                s["logits"].index_select(0, s["bonus"].long()), 1, tie="low"
            )[1].view(-1)
            ref_out, ref_verdict = rejection_sample(
                s["input_ids"], s["target"], K, s["cu"], None,
                tl_rows.contiguous(), bonus_ids.contiguous(), s["bonus"],
            )  # fmt: skip
            ref_next = torch.gather(ref_out, 1, ref_verdict[0].view(-1, 1).long())
            assert torch.equal(out, ref_out), (spans, ties)
            assert torch.equal(verdict, ref_verdict), (spans, ties)
            assert torch.equal(nxt, ref_next.view(-1)), (spans, ties)


@triton.jit
def _rand_kernel(out_ptr, seed, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    tl.store(out_ptr + offs, tl.rand(seed, offs), mask=offs < n)


def test_synthetic_walk_replays_on_the_host():
    rates = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3)
    cond = _get_synthetic_cond_rates(rates, torch.device("cuda"))
    f = fv.FusedVerify()
    for i, spans in enumerate(SPANS * 4):
        s = _step(spans, "cuda", seed=100 + i)
        bs = len(spans)
        temps = torch.full((bs,), SAMPLER_EPS, device="cuda")
        seed = (fv._SEED_BASE + 2 * f.step) & 0x3FFFFFFF
        out, verdict, nxt = _fused(f, s, temps, cond)
        n = int(s["cu"][-1])
        u = torch.empty(max(n, 1), device="cuda")
        _rand_kernel[(1,)](u, seed + 1, n, BLOCK=64)
        argmax = topk_select(s["logits"], 1, tie="low")[1].view(-1).tolist()
        ids, tgt, bon = s["input_ids"].tolist(), s["target"].tolist(), s["bonus"]
        u, rate = u.tolist(), cond.tolist()  # fp32 values, compared exactly
        start = 0
        for b, nd in enumerate(spans):
            row, ok = [-1] * (K + 1), True
            acc = 0
            for p in range(nd):
                r = tgt[start + p]
                if u[start + p] < rate[p]:
                    row[p], acc = ids[r + 1], acc + 1
                else:
                    row[p], ok = argmax[r], False
                    break
            if ok:
                row[nd] = argmax[int(bon[b])]
            assert out[b].tolist() == row, (spans, b)
            assert verdict[:, b].tolist() == [
                acc, K - acc, int(bon[b]) - nd + acc
            ], (spans, b)  # fmt: skip
            assert int(nxt[b]) == row[acc], (spans, b)
            start += nd


def test_sampled_rows_follow_the_temperature_softmax():
    # 4 live tokens, the rest -inf: every row a bonus (no drafts), or under
    # exact match a target row.
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4])
    live = torch.tensor([5, 4100, 90000, V - 1])
    for temp, exact_rows in ((1.0, False), (0.5, False), (1.0, True)):
        bs = 512
        spans = [1] * bs if exact_rows else [0] * bs
        s = _step(spans, "cuda")
        s["logits"].fill_(float("-inf"))
        s["logits"][:, live] = probs.log().to(torch.bfloat16).cuda()
        temps = torch.full((bs,), temp, device="cuda")
        f, counts = fv.FusedVerify(), torch.zeros(4)
        for _ in range(16):
            out, _, _ = _fused(f, s, temps)
            picks = out[:, 0].cpu()
            counts += torch.stack([(picks == t).sum() for t in live]).float()
        n = counts.sum()
        assert n == 16 * bs  # every pick is a live token
        q = probs.log().to(torch.bfloat16).float().div(temp).softmax(0)
        sigma = (n * q * (1 - q)).sqrt()
        assert ((counts - n * q).abs() < 5 * sigma).all(), (temp, counts, n * q)


def test_two_devices_draw_the_same_ids():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    outs = []
    for dev in ("cuda:0", "cuda:1"):
        with torch.cuda.device(dev):
            s = _step([7, 7, 3, 0], dev, match=0.0, seed=7)
            temps = torch.tensor([1.0, 0.7, SAMPLER_EPS, 1.0], device=dev)
            f = fv.FusedVerify()
            outs.append([[t.cpu() for t in _fused(f, s, temps)] for _ in range(8)])
    for a, b in zip(*outs):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


def test_offsets_stay_int32():
    assert 512 * (K + 1) * V < 2**31
    assert math.ceil(V / fv._BLOCK_V) <= 64

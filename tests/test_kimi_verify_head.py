# SPDX-License-Identifier: MIT
"""Kimi-K3's verify inside the decode graph (ATOM_KIMI_VERIFY_IN_GRAPH,
`atom/models/kimi_k3/verify_head.py`) gives the eager verify's ids and verdict:
the forced-acceptance draw is seeded from the sampler's device step counter,
which the head reads and the runner advances once per served step. The
Triton kernels run under TRITON_INTERPRET=1 on CPU; skipped elsewhere."""

import importlib
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import _ExternalModuleFinder

if os.environ.get("TRITON_INTERPRET") != "1" and not torch.cuda.is_available():
    pytest.skip("needs a GPU or TRITON_INTERPRET=1", allow_module_level=True)

mods = SimpleNamespace()
K = 7


def _argmax(x, k, tie="low", **_):
    # the lowest-id argmax `topk_select(..., tie="low")` gives
    idx = x.float().argmax(-1, keepdim=True).to(torch.int32)
    return x.gather(-1, idx.long()), idx


@pytest.fixture(scope="module", autouse=True)
def _modules():
    # real Triton (interpreted on CPU), AITER's stand-ins: AITER cannot import without a GPU driver
    pytest.importorskip("triton")
    atom = {n for n in sys.modules if n == "atom" or n.startswith("atom.")}
    saved = {
        n: sys.modules.pop(n) for n in list(sys.modules) if n.split(".")[0] == "aiter"
    }
    finder = _AiterOnly()
    sys.meta_path.insert(0, finder)
    try:
        mods.rs = importlib.import_module("atom.model_ops.rejection_sampler")
        mods.vh = importlib.import_module("atom.models.kimi_k3.verify_head")
        mods.rs.topk_select = _argmax
        yield
    finally:
        sys.meta_path.remove(finder)
        for n in list(sys.modules):
            if n.split(".")[0] == "aiter" or (
                n.split(".")[0] == "atom" and n not in atom
            ):
                sys.modules.pop(n)
        sys.modules.update(saved)


class _AiterOnly(_ExternalModuleFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "aiter":
            return super().find_spec(fullname, path, target)
        return None


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _step(bs, vocab, gen, dev):
    rows = bs * (K + 1)
    logits = torch.randn(rows, vocab, generator=gen).to(dev)
    input_ids = torch.randint(0, vocab, (rows + 1,), generator=gen).to(dev)
    return logits, input_ids


def _eager(sampler, logits, input_ids, bs):
    """`ModelRunner.postprocess`'s all-greedy verify."""
    target, bonus_rows, cu = (
        torch.as_tensor(a, dtype=torch.int32, device=logits.device)
        for a in mods.vh.full_span_indices(bs, K)
    )
    meta = SimpleNamespace(
        input_ids=input_ids,
        target_logits_indices=target,
        num_spec_steps=K,
        cu_num_draft_tokens=cu,
        bonus_logits_indices=bonus_rows,
    )
    bonus = _argmax(torch.index_select(logits, 0, bonus_rows), 1)[1].view(-1)
    return sampler.forward(meta, torch.index_select(logits, 0, target), bonus)


def _head(sampler, logits, input_ids, bs, monkeypatch):
    runner = SimpleNamespace(
        drafter=SimpleNamespace(mtp_k=K),
        rejection_sampler=sampler,
        sampler=SimpleNamespace(
            _independent_noise_sample=lambda lg, t: _argmax(lg, 1)[1].view(-1)
        ),
        forward_vars={
            "input_ids": SimpleNamespace(gpu=input_ids),
            "temperatures": SimpleNamespace(gpu=torch.zeros(bs, device=logits.device)),
        },
    )
    head = mods.vh.VerifyHead(lambda h: logits, runner)
    context = SimpleNamespace(
        context=SimpleNamespace(is_prefill=False),
        attn_metadata=SimpleNamespace(max_seqlen_q=K + 1),
    )
    monkeypatch.setattr(mods.vh, "get_forward_context", lambda: context)
    return head(torch.empty(logits.shape[0], 1, device=logits.device))


@pytest.mark.parametrize("rates", [None, "forced"])
def test_head_matches_eager_step_after_step(rates, monkeypatch):
    dev = _device()
    curve = None if rates is None else mods.rs.acceptance_length_to_rates(3.69, K)
    eager, graph = mods.rs.RejectionSampler(curve), mods.rs.RejectionSampler(curve)
    gen = torch.Generator().manual_seed(0)
    for step, bs in enumerate([1, 2, 2, 1, 2, 1, 1, 2]):
        logits, input_ids = _step(bs, 64, gen, dev)
        if rates is not None:
            # the forced verdicts must not follow the target's argmax
            logits[:, :] = 0
            logits[:, 63] = 1
        want = _eager(eager, logits, input_ids, bs)
        got = _head(graph, logits, input_ids, bs, monkeypatch)
        # a capture's warm-up and a replay that is not served read the counter only
        again = _head(graph, logits, input_ids, bs, monkeypatch)
        graph.advance_synthetic()  # the runner, serving the head's ids
        for w, g, a in zip(want, got, again):
            assert torch.equal(w, g) and torch.equal(g, a), step
        if rates is not None:
            assert int(eager.synthetic_step(dev)) == int(graph.synthetic_step(dev))


def test_forced_draw_varies_and_is_batch_independent(monkeypatch):
    dev = _device()
    curve = mods.rs.acceptance_length_to_rates(3.69, K)
    gen = torch.Generator().manual_seed(1)
    logits, input_ids = _step(2, 64, gen, dev)
    logits[:, :] = 0
    a = mods.rs.RejectionSampler(curve)
    verdicts = [_eager(a, logits, input_ids, 2)[1][0].tolist() for _ in range(16)]
    assert len({tuple(v) for v in verdicts}) > 1  # the counter moves the seed
    # request 0's draw at B1 is its draw at B2: offsets are flat draft rows
    b = mods.rs.RejectionSampler(curve)
    one = _eager(b, logits[: K + 1], input_ids[: K + 2], 1)
    two = _eager(mods.rs.RejectionSampler(curve), logits, input_ids, 2)
    assert torch.equal(one[0][0], two[0][0])


def test_full_span_layout_is_the_drafters():
    target, bonus, cu = mods.vh.full_span_indices(2, 3)
    assert target.tolist() == [0, 1, 2, 4, 5, 6]
    assert bonus.tolist() == [3, 7] and cu.tolist() == [3, 6]
    assert np.all(np.diff(cu) == 3)

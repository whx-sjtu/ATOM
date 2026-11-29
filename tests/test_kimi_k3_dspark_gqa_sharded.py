# SPDX-License-Identifier: MIT
"""The Kimi-K3 DSpark GQA drafts (the RadixArk one and the released sliding-window
one) take the MLA draft's TP sharding (`KimiK3DSparkShardedHead`):
ATOM_DSPARK_SHARDED_CONTEXT_PROJ splits the aux fusion ``fc`` by output column
and gathers it before ``hidden_norm``; ATOM_DSPARK_SHARDED_MARKOV samples the
greedy block off this rank's vocab shard. The MLA draft's own tests cover the
shared code; these check the GQA classes reach it and keep their own names."""

from types import SimpleNamespace

import pytest
import torch

try:
    from atom.models import kimi_k3_dspark
    from atom.models.kimi_k3_dspark import KimiK3DSpark, KimiK3DSparkShardedHead
    from atom.models.kimi_k3_dspark_gqa import KimiK3DSparkGQA, KimiK3DSparkGQASWA
except ImportError as _e:  # pragma: no cover - environment, not the code
    from import_guard import skip_if_dependency_missing

    skip_if_dependency_missing(_e, "the DSpark drafts import AITER")

import test_kimi_k3_dspark_sharded_markov as mla_tests

# The MLA draft's fixtures and sizes, so both flavors run the same checks.
ops, base = mla_tests.ops, mla_tests.base
B, H, RANK, SHARD, T, TP = (
    mla_tests.B,
    mla_tests.H,
    mla_tests.RANK,
    mla_tests.SHARD,
    mla_tests.T,
    mla_tests.TP,
)
_reference, _whole_vocab = mla_tests._reference, mla_tests._whole_vocab

GQA = [KimiK3DSparkGQA, KimiK3DSparkGQASWA]
HIDDEN, TAPS, N = 8, 3, 5


@pytest.mark.parametrize("cls", GQA + [KimiK3DSpark])
def test_every_kimi_draft_runs_the_one_sharded_head(cls):
    assert issubclass(cls, KimiK3DSparkShardedHead)
    for name in (
        "head_and_sample",
        "_sharded_markov_greedy",
        "_sample_block_sharded",
        "_can_shard_context_proj",
        "_gather_context",
    ):
        assert getattr(cls, name) is getattr(KimiK3DSparkShardedHead, name), name
    # a draft built without __init__ keeps the replicated projection and the whole-logits gather
    assert cls.sharded_markov is False and cls.context_proj_sharded is False


class _Group:
    def __init__(self, weight):
        self.weight, self.calls, self.x, self.world_size = weight, [], None, TP

    def all_gather(self, t, use_custom, dim):
        self.calls.append((tuple(t.shape), use_custom, dim))
        cols = HIDDEN // TP
        return torch.cat(
            [self.x @ self.weight[r * cols : (r + 1) * cols].t() for r in range(TP)],
            dim=dim,
        )


@pytest.mark.parametrize("cls", GQA)
@pytest.mark.parametrize("sharded", [True, False], ids=["sharded", "replicated"])
def test_the_gqa_context_is_the_whole_fc(monkeypatch, cls, sharded):
    weight = torch.randn(
        HIDDEN, TAPS * HIDDEN, generator=torch.Generator().manual_seed(0)
    )
    group = _Group(weight)
    monkeypatch.setattr(kimi_k3_dspark, "get_tp_group", lambda: group)
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.context_proj_sharded = sharded
    cols = HIDDEN // TP if sharded else HIDDEN
    w = weight[RANK * cols : (RANK + 1) * cols] if sharded else weight

    def fc(x):
        group.x = x
        return x @ w.t()

    model.fc = fc
    model.hidden_norm = lambda x: x * 2
    taps = [torch.randn(N, HIDDEN) for _ in range(TAPS)]
    torch.testing.assert_close(
        model.project_context(taps), (torch.cat(taps, -1) @ weight.t()) * 2
    )
    from atom.utils import envs

    want = [((N, HIDDEN // TP), envs.ATOM_USE_CUSTOM_ALL_GATHER, -1)] if sharded else []
    assert group.calls == want


@pytest.mark.parametrize("cls", GQA)
@pytest.mark.parametrize(
    "flag, tp, sp, on",
    [
        (None, 8, False, True),
        ("0", 8, False, False),
        ("1", 1, False, False),
        ("1", 8, True, False),
    ],
    ids=["default on", "off", "tp 1", "ulysses sp"],
)
def test_when_the_gqa_fc_is_sharded(monkeypatch, cls, flag, tp, sp, on):
    if flag is None:
        monkeypatch.delenv("ATOM_DSPARK_SHARDED_CONTEXT_PROJ", raising=False)
    else:
        monkeypatch.setenv("ATOM_DSPARK_SHARDED_CONTEXT_PROJ", flag)
    monkeypatch.setattr(
        kimi_k3_dspark, "get_tp_group", lambda: SimpleNamespace(world_size=tp)
    )
    monkeypatch.setattr(kimi_k3_dspark, "sp_is_enabled", lambda: sp)
    model = cls.__new__(cls)
    model.hidden_size = 7168
    assert bool(model._can_shard_context_proj()) is on


def _gqa_model(cls, sharded=True, sampling=None):
    head_w, w1, w2 = _whole_vocab()
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.sharded_markov = sharded
    model.draft_sampling = sampling
    model.lm_head = SimpleNamespace(
        tp_size=TP,
        bias=None,
        weight=head_w[RANK * SHARD : (RANK + 1) * SHARD],
        vocab_start_idx=RANK * SHARD,
        full=head_w,
    )
    model.markov_head = SimpleNamespace(
        fused_sample=True,
        markov_w1=SimpleNamespace(weight=w1),
        markov_w2=SimpleNamespace(weight=w2),
    )
    return model


@pytest.mark.parametrize("cls", GQA)
def test_the_gqa_greedy_block_samples_off_this_ranks_shard(ops, base, cls):
    calls, _ = ops
    model = _gqa_model(cls)
    out = torch.randn(B * T, H)
    anchor = torch.tensor([1, 7, 30])
    drafts, confidence = model.head_and_sample(out, anchor, T)
    assert confidence is None and base == []
    assert torch.equal(drafts, _reference(model, out, anchor))
    assert len(calls) == T and all(c["vocab_start"] == RANK * SHARD for c in calls)


@pytest.mark.parametrize("cls", GQA)
def test_the_gqa_switch_off_keeps_the_base_head(ops, base, cls):
    calls, _ = ops
    model = _gqa_model(cls, sharded=False)
    assert model.head_and_sample(torch.randn(B * T, H), torch.zeros(B), T) == (
        "base",
        None,
    )
    assert calls == [] and base == [False]

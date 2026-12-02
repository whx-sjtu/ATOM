# SPDX-License-Identifier: MIT
"""K-split latent up: the ranks' partials sum to the replicated tail; gates."""

from types import SimpleNamespace

import pytest
import test_kimi_k3_moe_front_merge as front_tests
import torch

make_block = front_tests.make_block
modules = front_tests.modules


@pytest.fixture
def ksplit(make_block, modules, monkeypatch):
    kimi = modules.kimi
    step = SimpleNamespace(is_prefill=False)
    monkeypatch.setattr(
        kimi,
        "get_forward_context",
        lambda: SimpleNamespace(context=step, in_hipgraph=True),
    )
    monkeypatch.delenv("ATOM_KIMI_K3_LATENT_KSPLIT_MIN_TOKENS", raising=False)

    def make(tp):
        block = make_block(tp=tp)
        block.load()
        block.step = step
        # Row-wise and nonlinear: a slice-local norm would not sum to the tail.
        block.moe.routed_expert_norm.fn = lambda x: (
            x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1)
        ).bfloat16()
        return block

    return make


def _x(tokens):
    return torch.arange(tokens * 16).reshape(tokens, 16).remainder(5).sub(2).bfloat16()


def _ranks(block, modules, monkeypatch, tokens, tp):
    """Every simulated rank's second all-reduce input, and the reductions seen.
    The ranks' partials are identical, so the latent all-reduce is tp * x."""
    kimi, sent, calls = modules.kimi, [], []

    def reduce(x):
        calls.append(tuple(x.shape))
        if len(calls) % 2 == 1:
            return x * tp
        sent.append(x.clone())
        return x

    monkeypatch.setattr(kimi, "tensor_model_parallel_all_reduce", reduce)
    for rank in range(tp):
        monkeypatch.setattr(kimi, "get_tensor_model_parallel_rank", lambda r=rank: r)
        _, shared = block.moe.split_moe_forward(_x(tokens))
        assert shared is None
    return sent, calls


@pytest.mark.parametrize("tp", [2, 8])
@pytest.mark.parametrize("tokens", [160, 256])
def test_rank_partials_sum_to_replicated_tail(ksplit, modules, monkeypatch, tp, tokens):
    block = ksplit(tp)
    sent, calls = _ranks(block, modules, monkeypatch, tokens, tp)
    assert calls == [(tokens, 8), (tokens, 16)] * tp
    monkeypatch.setenv("ATOM_KIMI_K3_LATENT_KSPLIT_MIN_TOKENS", "0")
    monkeypatch.setattr(
        modules.kimi, "tensor_model_parallel_all_reduce", lambda x: x * tp
    )
    routed, shared = block.moe.split_moe_forward(_x(tokens))
    want = routed.double() + shared.double()
    got = torch.stack([s.double() for s in sent]).sum(0)
    # BF16 rounding of the replicated product vs of each rank's partial
    torch.testing.assert_close(got, want, rtol=2**-7, atol=2**-7 * want.abs().max())


@pytest.mark.parametrize("reason", ["off", "rows", "prefill", "context", "quant"])
def test_gate_keeps_replicated_tail(ksplit, modules, monkeypatch, reason):
    block = ksplit(8)
    tokens = 256
    if reason == "off":
        monkeypatch.setenv("ATOM_KIMI_K3_LATENT_KSPLIT_MIN_TOKENS", "0")
    elif reason == "rows":
        tokens = 159  # the default floor is 160
    elif reason == "prefill":
        block.step.is_prefill = True
    elif reason == "context":
        monkeypatch.setattr(
            modules.kimi,
            "get_forward_context",
            lambda: SimpleNamespace(context=None, in_hipgraph=True),
        )
    else:
        block.moe.fuse_routed_norm_quant = True
    calls = []
    monkeypatch.setattr(
        modules.kimi,
        "tensor_model_parallel_all_reduce",
        lambda x: calls.append(x.shape) or x * 8,
    )
    _, shared = block.moe.split_moe_forward(_x(tokens))
    assert shared is not None and calls == [(tokens * (8 + 16),)]


def test_split_op_hands_back_sum_and_zeros(ksplit, modules, monkeypatch):
    block = ksplit(8)
    monkeypatch.setattr(modules.kimi, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(modules.kimi, "tensor_model_parallel_all_reduce", lambda x: x)
    first, second = block.moe.single_stream_split_moe_forward(_x(256))
    want, none = block.moe.split_moe_forward(_x(256))
    assert none is None and not second.any()
    torch.testing.assert_close(first, want, rtol=0, atol=0)


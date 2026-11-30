# SPDX-License-Identifier: MIT
"""Kimi-K3 MegaMoE prefill gate (atom/model_ops/fused_moe/tp_mega_moe.py) on CPU."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

mega = None


@pytest.fixture(scope="module", autouse=True)
def imported():
    global mega
    with atom_without_aiter() as load:
        mega = load("atom.model_ops.fused_moe.tp_mega_moe")
        yield
    mega = None


class _Runtime:
    def __init__(self, big_from=4):
        self.big_from = big_from
        self.calls = []
        self.errors = 0

    def launch_config(self, local):
        return None if local >= self.big_from else object()

    def poll_errors(self):
        return self.errors

    def set_weights(self, **w):
        self.calls.append(("set_weights", w["w1"]))

    def forward(self, x, w, ids, out):
        self.calls.append(
            ("forward", x.shape[0], w.dtype, ids.dtype, x.is_contiguous())
        )
        out.copy_(x)
        return out


def _experts():
    return SimpleNamespace(
        w13_weight=SimpleNamespace(device="cpu:0"),
        w13_weight_scale=1,
        w2_weight=2,
        w2_weight_scale=3,
        expert_layout=SimpleNamespace(num_routed=4),
        quant_method=SimpleNamespace(place_experts=lambda layer, w, ids: (w, ids)),
    )


def _rows(tokens, chunk=None, side_rs=False):
    return SimpleNamespace(
        num_tokens=tokens, chunk=chunk or -(-tokens // 8), side_rs=side_rs
    )


@pytest.fixture
def ready(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(mega, "_RUNTIME", {"cpu:0": mega.TPMegaMoE(runtime)})
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ctx = SimpleNamespace(in_hipgraph=False)
    import atom.utils.forward_context as fc

    monkeypatch.setattr(fc, "get_forward_context", lambda: ctx)
    monkeypatch.setenv("ATOM_KIMI_K3_MEGA_MOE_PREFILL", "1")
    monkeypatch.setenv("ATOM_KIMI_K3_MEGA_MOE_PREFILL_MIN_TOKENS", "64")
    return runtime, ctx


def test_gate_takes_eager_big_steps(ready):
    assert mega.get(_experts(), _rows(64)) is not None


@pytest.mark.parametrize(
    "case", ["off", "below-min", "capturing", "graph", "small-engine"]
)
def test_gate_refuses(ready, monkeypatch, case):
    runtime, ctx = ready
    rows = _rows(64)
    if case == "off":
        monkeypatch.setenv("ATOM_KIMI_K3_MEGA_MOE_PREFILL", "0")
    elif case == "below-min":
        rows = _rows(63)
    elif case == "capturing":
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    elif case == "graph":
        ctx.in_hipgraph = True
    else:
        runtime.big_from = 9
    assert mega.get(_experts(), rows) is None


def test_refused_layer_is_not_asked_again(monkeypatch, ready):
    monkeypatch.setattr(mega, "_RUNTIME", {})
    asked = []

    def unsupported(experts):
        asked.append(1)
        return "no"

    monkeypatch.setattr(mega, "unsupported_layer", unsupported)
    assert mega.get(_experts(), _rows(64)) is None
    assert mega.get(_experts(), _rows(64)) is None
    assert asked == [1]


def test_routed_rows_routes_on_own_rows_and_launches_once(monkeypatch, ready):
    runtime, _ = ready
    seen = {}

    def select(layer, x, logits, num_routed, num_shared):
        seen["rows"], seen["routed"], seen["shared"] = (
            x.shape[0],
            num_routed,
            num_shared,
        )
        n = x.shape[0]
        return torch.full((n, 2), 0.5, dtype=torch.bfloat16), torch.zeros(
            (n, 2), dtype=torch.int64
        )

    import sys

    monkeypatch.setitem(
        sys.modules, "atom.model_ops.moe", SimpleNamespace(_select_logical=select)
    )
    front = torch.randn(5, 6 + 4)
    logits, latent = front.split([4, 6], dim=-1)
    out = mega._RUNTIME["cpu:0"].routed_rows(_experts(), latent, logits)
    assert seen == {"rows": 5, "routed": 4, "shared": 0}
    assert runtime.calls[0] == ("set_weights", runtime.calls[0][1])
    assert runtime.calls[1] == ("forward", 5, torch.float32, torch.int32, True)
    torch.testing.assert_close(out, latent)


def test_timeout_bits_raise(ready):
    runtime, _ = ready
    runtime.errors = 2
    with pytest.raises(RuntimeError, match="timed out"):
        mega._RUNTIME["cpu:0"].check()

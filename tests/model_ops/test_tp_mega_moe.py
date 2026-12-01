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
        self.calls.append(("poll_errors",))
        return self.errors

    def error_flag(self):
        return torch.tensor([self.errors], dtype=torch.int32)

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


class _Event:
    """torch.cuda.Event stand-in: query() is what the test sets"""

    done = True

    def record(self):
        pass

    def query(self):
        return _Event.done


@pytest.fixture
def ready(monkeypatch):
    runtime = _Runtime()
    monkeypatch.setattr(
        mega, "_pinned_int64", lambda n: torch.zeros(n, dtype=torch.int64)
    )
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    _Event.done = True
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


def test_a_refused_layer_raises_with_the_switch_on(monkeypatch, ready):
    """The switch asks for MegaMoE: a refusal fails the step (the warmup's)
    instead of silently measuring the native path."""
    monkeypatch.setattr(mega, "_RUNTIME", {})
    monkeypatch.setattr(mega, "unsupported_layer", lambda experts: "no")
    with pytest.raises(RuntimeError, match="ATOM_KIMI_K3_MEGA_MOE_PREFILL=1: no"):
        mega.get(_experts(), _rows(64))


def _k3_tp8_experts(w2_scale_cols=16):
    """Kimi-K3.1's FusedMoE at TP8 as Mxfp4MoEMethod.process_weights leaves it
    (meta tensors of the real shapes): 896 experts, latent 3584, inter 384,
    shuffled weights, shuffle_scale'd scales (w2's 12 scale columns padded to 16)."""
    n, h, i = 896, 3584, 384

    def t(*shape, shuffled=False):
        x = torch.empty(*shape, dtype=torch.uint8, device="meta")
        if shuffled:
            x.is_shuffled = True
        return x

    return SimpleNamespace(
        hidden_size=h,
        intermediate_size_per_partition=i,
        local_num_experts=n,
        w13_weight=t(n, 2 * i, h // 2, shuffled=True),
        w2_weight=t(n, h, i // 2, shuffled=True),
        w13_weight_scale=t(n * 2 * i, h // 32),
        w2_weight_scale=t(n * h, w2_scale_cols),
    )


def test_k3_tp8_weight_layout_is_accepted():
    """MEGAMOE-SB (g34, 11-30) refused this layer: the check wanted the raw
    [E*H, 12] w2 scale, ATOM holds shuffle_scale's [E*H, 16] (the layout the
    micro-benchmark fed MegaMoeTP through fp4_utils.e8m0_shuffle)."""
    assert mega.shuffled_scale_shape(896 * 3584, 12) == (896 * 3584, 16)
    assert mega.shuffled_scale_shape(896 * 768, 112) == (896 * 768, 112)
    assert mega.weight_layout_mismatch(_k3_tp8_experts()) is None
    why = mega.weight_layout_mismatch(_k3_tp8_experts(w2_scale_cols=12))
    assert why is not None and why.startswith("w2_weight_scale")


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
    # (the default timeout check is the async copy: no poll_errors host sync)
    assert runtime.calls[0] == ("set_weights", runtime.calls[0][1])
    assert runtime.calls[1] == ("forward", 5, torch.float32, torch.int32, True)
    assert ("poll_errors",) not in runtime.calls
    torch.testing.assert_close(out, latent)


def test_timeout_bits_raise(ready):
    runtime, _ = ready
    runtime.errors = 2
    with pytest.raises(RuntimeError, match="timed out"):
        mega._RUNTIME["cpu:0"].check()


def test_memory_options_shrink_the_unused_parts():
    from dataclasses import dataclass

    @dataclass
    class New:
        bigm_min_tokens: int | None = None
        bigm_rows_gather: bool = True

    @dataclass
    class Old:
        bigm_min_tokens: int | None = None

    assert mega._memory_options(New, 8) == {
        "bigm_min_tokens": 512,
        "bigm_rows_gather": False,
    }
    # (an AITER build without the field: only the small engine's size)
    assert mega._memory_options(Old, 8) == {"bigm_min_tokens": 512}
    # every step the gate takes is big-M at the default threshold already
    assert 4096 // 8 >= mega.BIGM_PAD


def test_async_check_raises_one_check_later_without_a_sync(ready):
    runtime, _ = ready
    m = mega._RUNTIME["cpu:0"]
    m.check_async()  # first: posts a copy of clean bits
    assert m._bits_pending
    runtime.errors = 4
    _Event.done = False
    m.check_async()  # copy not landed yet: nothing read, nothing posted
    assert m._bits_pending and int(m._bits_host[0]) == 0
    _Event.done = True
    m.check_async()  # reads the clean copy, posts a new one (bits 4 now)
    assert int(m._bits_host[0]) == 4
    with pytest.raises(RuntimeError, match="error bits 0x4"):
        m.check_async()
    assert ("poll_errors",) not in runtime.calls


def test_async_check_reads_the_sdma_bit_too(ready):
    m = mega._RUNTIME["cpu:0"]
    m.shared_rs = SimpleNamespace(err=torch.tensor([1], dtype=torch.int32))
    m.check_async()
    with pytest.raises(RuntimeError, match="SDMA reduce-scatter 1"):
        m.check_async()


def test_sync_check_switch_restores_the_host_read(monkeypatch, ready):
    runtime, _ = ready
    monkeypatch.setenv("ATOM_KIMI_K3_MEGA_MOE_SYNC_CHECK", "1")
    import sys

    monkeypatch.setitem(
        sys.modules,
        "atom.model_ops.moe",
        SimpleNamespace(
            _select_logical=lambda layer, x, logits, r, s: (
                torch.full((x.shape[0], 2), 0.5),
                torch.zeros((x.shape[0], 2), dtype=torch.int64),
            )
        ),
    )
    front = torch.randn(3, 10)
    logits, latent = front.split([4, 6], dim=-1)
    mega._RUNTIME["cpu:0"].routed_rows(_experts(), latent, logits)
    assert ("poll_errors",) in runtime.calls

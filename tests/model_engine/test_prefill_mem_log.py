"""ATOM_DEBUG_PREFILL_MEM_LOG: ModelRunner._log_prefill_mem logs one line per
real prefill forward (after a synchronize) and nothing for decode or dummy
forwards. CPU only: torch.cuda's calls and the forward context are stand-ins."""

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import atom.model_engine.model_runner as mr
from atom.utils import envs


@pytest.fixture
def runner(monkeypatch):
    calls = []
    fakes = {
        "synchronize": lambda *a, **k: calls.append("sync"),
        "mem_get_info": lambda *a, **k: (3 << 30, 288 << 30),
        "memory_reserved": lambda *a, **k: 200 << 30,
        "memory_allocated": lambda *a, **k: 150 << 30,
        "max_memory_allocated": lambda *a, **k: 199 << 30,
        "reset_peak_memory_stats": lambda *a, **k: calls.append("reset"),
    }
    for name, fake in fakes.items():
        monkeypatch.setattr(torch.cuda, name, fake)
    r = object.__new__(mr.ModelRunner)
    r.rank = 4
    return r, calls


def batch(dummy=False):
    return SimpleNamespace(
        is_dummy_run=dummy,
        num_scheduled_tokens=np.asarray([16384], dtype=np.int32),
        num_cached_tokens=[419328],
    )


def set_prefill(monkeypatch, is_prefill):
    ctx = SimpleNamespace(context=SimpleNamespace(is_prefill=is_prefill))
    monkeypatch.setattr(mr, "get_forward_context", lambda: ctx)


def test_a_prefill_forward_logs_one_line(runner, monkeypatch, caplog):
    r, calls = runner
    set_prefill(monkeypatch, True)
    with caplog.at_level(logging.INFO, logger="atom"):
        r._log_prefill_mem(batch(), mr.time.perf_counter())
    lines = [
        x.getMessage()
        for x in caplog.records
        if x.getMessage().startswith("Prefill mem:")
    ]
    assert len(lines) == 1
    assert "rank 4, 1 reqs, 16384 tokens, longest context 435712" in lines[0]
    assert "torch reserved 200.00 GiB allocated 150.00 GiB peak 199.00 GiB" in lines[0]
    assert "device free 3.00 / 288.00 GiB" in lines[0]
    assert calls == ["sync", "reset"]


@pytest.mark.parametrize("is_prefill,dummy", [(False, False), (True, True)])
def test_decode_and_dummy_forwards_log_nothing(
    runner, monkeypatch, caplog, is_prefill, dummy
):
    r, calls = runner
    set_prefill(monkeypatch, is_prefill)
    with caplog.at_level(logging.INFO, logger="atom"):
        r._log_prefill_mem(batch(dummy), mr.time.perf_counter())
    assert not [x for x in caplog.records if x.getMessage().startswith("Prefill mem:")]
    assert calls == []


def test_the_switch_is_off_by_default(monkeypatch):
    monkeypatch.delenv("ATOM_DEBUG_PREFILL_MEM_LOG", raising=False)
    assert envs.ATOM_DEBUG_PREFILL_MEM_LOG is False
    monkeypatch.setenv("ATOM_DEBUG_PREFILL_MEM_LOG", "1")
    assert envs.ATOM_DEBUG_PREFILL_MEM_LOG is True

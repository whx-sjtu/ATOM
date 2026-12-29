# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_IPC_SLOTS_LAST: the last stage's ring may hold one slot; its sender
then waits for that slot back before every batch after the first."""

from types import SimpleNamespace

import pytest
import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.distributed import pp_ipc
    from atom.utils import envs


@pytest.mark.parametrize("raw, want", [(None, None), ("", None), ("1", 1), ("3", 3)])
def test_env(monkeypatch, raw, want):
    if raw is None:
        monkeypatch.delenv("ATOM_PP_IPC_SLOTS_LAST", raising=False)
    else:
        monkeypatch.setenv("ATOM_PP_IPC_SLOTS_LAST", raw)
    assert envs.ATOM_PP_IPC_SLOTS_LAST == want


@pytest.mark.parametrize("raw", ["0", "-1", "one"])
def test_env_rejects(monkeypatch, raw):
    monkeypatch.setenv("ATOM_PP_IPC_SLOTS_LAST", raw)
    with pytest.raises(ValueError, match="ATOM_PP_IPC_SLOTS_LAST"):
        _ = envs.ATOM_PP_IPC_SLOTS_LAST


def _sender(monkeypatch, slots, log):
    tx = pp_ipc.PPIpcSender.__new__(pp_ipc.PPIpcSender)
    tx.slots, tx.sent, tx.remote, tx.slot_bytes = slots, 0, 0, 1000
    tx.keys, tx.key_offs, tx.key_bytes = ["hidden_states"], [0], [1000]
    tx.dst = tx.group = None
    tx.retired = SimpleNamespace(reap=lambda: None)
    tx.stream = SimpleNamespace(wait_stream=lambda s: None)
    tx.ready = SimpleNamespace(record=lambda k, s: None)
    tx.consumed = SimpleNamespace(wait=lambda k, h, s: log.append(("wait", k)))
    tx._copy = lambda dst, t, limit: log.append(("copy", dst))

    def ack(src, group):
        log.append(("ack",))
        return {"slot": (tx.sent - tx.slots) % tx.slots, "consumed": None}

    monkeypatch.setattr(pp_ipc, "_recv_obj", ack)
    monkeypatch.setattr(pp_ipc, "_send_obj", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: None)
    return tx


@pytest.mark.parametrize("slots", [1, 2])
def test_the_sender_waits_for_a_slot_once_every_slot_is_used(monkeypatch, slots):
    log = []
    tx = _sender(monkeypatch, slots, log)
    batch = pp_ipc.IntermediateTensors({"hidden_states": torch.zeros(2, 3)})
    for n in range(4):
        log.clear()
        tx.send(batch, None)
        k = n % slots
        want = [] if n < slots else [("ack",), ("wait", k)]
        assert log == want + [("copy", k * tx.slot_bytes)]

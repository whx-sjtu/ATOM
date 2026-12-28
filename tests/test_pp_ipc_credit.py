# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_PP_IPC_GPU_CREDIT: over the flags, the sender's ring room is waited for on
the GPU. The streams' work is recorded, not run: in-order streams make the order
of that record the order the GPU keeps."""

import logging
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

pp_ipc = None
N = 11  # sends: several reuses of every slot


@pytest.fixture(scope="module", autouse=True)
def imported_modules():
    global pp_ipc
    with atom_without_aiter() as load:
        pp_ipc = load("atom.distributed.pp_ipc")
        yield
    pp_ipc = None


class _Gpu:
    """Streams, events and the two flag calls of `_Flags`, as a log."""

    def __init__(self, monkeypatch):
        self.log, self.streams, self.events = [], {}, 0
        gpu = self

        class Stream:
            def __init__(self, name):
                self.name, self.cuda_stream = name, 1000 + len(gpu.streams)
                gpu.streams[self.cuda_stream] = name

            def wait_stream(self, other):
                gpu.log.append(("wait_stream", self.name, other.name))

            def wait_event(self, event):
                gpu.log.append(("wait_event", self.name, event.n))

        class Event:
            def __init__(self, *a, **k):
                gpu.events += 1
                self.n = gpu.events

            def record(self, stream):
                gpu.log.append(("record", stream.name, self.n))

            def query(self):
                return True

        self.Stream = Stream
        self.copy, self.compute = Stream("copy"), Stream("compute")
        monkeypatch.setattr(torch.cuda, "Event", Event)
        monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: self.compute)

    def _flag(self, stream, at, value, what):
        k = (at.value // pp_ipc._FLAG_STRIDE) % pp_ipc.SLOTS
        self.log.append((what, self.streams[stream.value], k, value.value))
        return 0

    def hipStreamWaitValue32(self, stream, at, value, flags, mask):
        return self._flag(stream, at, value, "wait_value")

    def hipStreamWriteValue32(self, stream, at, value, flags):
        return self._flag(stream, at, value, "write_value")


def _sender(monkeypatch, gpu, credit=True):
    tx = pp_ipc.PPIpcSender.__new__(pp_ipc.PPIpcSender)
    tx.hip, tx.stream, tx.sent = gpu, gpu.copy, 0
    tx.dst = tx.group = tx.device = None
    tx.remote, tx.slot_bytes, tx.aux_bytes = 0, 100, 0
    tx.keys, tx.key_offs, tx.key_bytes = ["hidden_states"], [0], [100]
    tx.retired = SimpleNamespace(reap=lambda: None)
    tx.ready = SimpleNamespace(record=lambda k, s: gpu.log.append(("ready", s.name, k)))
    tx.aux_ready = None
    tx.consumed = pp_ipc._Flags(gpu, 0, "consumed")
    tx._copy = lambda dst, t, limit: gpu.log.append(("copy", "copy", dst // 100))
    tx._init_credit(credit)
    tx._watchdog = object()  # no thread here; `test_watchdog_logs_a_stuck_wait` runs it
    monkeypatch.setattr(
        pp_ipc, "_send_obj", lambda m, *a, **k: gpu.log.append(("meta", m["slot"]))
    )
    return tx


def _send(tx, n):
    for _ in range(n):
        tx.send(SimpleNamespace(tensors={"hidden_states": torch.zeros(4, 2)}), None)


def test_credit_sends_wait_on_the_gpu_for_the_slot_and_the_send_before(monkeypatch):
    gpu = _Gpu(monkeypatch)
    tx = _sender(monkeypatch, gpu)
    monkeypatch.setattr(pp_ipc, "_recv_obj", lambda *a: pytest.fail("CPU wait"))
    _send(tx, N)
    S, want = pp_ipc.SLOTS, []
    for n in range(N):
        k = n % S
        if n >= S:  # slot k's previous pass (n - S) read out: its (n // S)-th release
            want.append(("wait_value", "copy", k, n // S))
        want += [
            ("record", "copy", n + 1),  # credit n: slot k free, before this forward
            ("wait_stream", "copy", "compute"),
            ("copy", "copy", k),
            ("ready", "copy", k),
            ("meta", k),
        ]
        if n:  # forward n + 1 waits for credit n - 1
            want.append(("wait_event", "compute", n))
    assert gpu.log == want


def test_without_the_switch_the_cpu_waits_for_the_slot_message(monkeypatch):
    gpu = _Gpu(monkeypatch)
    tx = _sender(monkeypatch, gpu, credit=False)
    acks = []
    monkeypatch.setattr(
        pp_ipc,
        "_recv_obj",
        lambda *a: acks.append(tx.sent)
        or {"slot": tx.sent % pp_ipc.SLOTS, "consumed": None},
    )
    _send(tx, N)
    assert acks == list(range(pp_ipc.SLOTS, N))
    assert not [op for op in gpu.log if op[0] in ("record", "wait_event")]


@pytest.mark.parametrize(
    "credit_env, flags, on",
    [("1", True, True), ("1", False, False), ("0", True, False)],
)
def test_credit_needs_the_flags(monkeypatch, caplog, credit_env, flags, on):
    monkeypatch.setenv("ATOM_PP_IPC_GPU_CREDIT", credit_env)
    with caplog.at_level(logging.WARNING, logger="atom"):
        assert pp_ipc._gpu_credit({"handle": b""} if flags else None) is on
    assert ("needs ATOM_PP_IPC_FLAGS" in caplog.text) == (
        credit_env == "1" and not flags
    )


def _receiver(monkeypatch, gpu, credit):
    rx = pp_ipc.PPIpcReceiver.__new__(pp_ipc.PPIpcReceiver)
    rx.gpu_credit, rx.src, rx.group = credit, None, None
    rx.consumed = pp_ipc._Flags(gpu, 0, "consumed")
    sent = []
    monkeypatch.setattr(pp_ipc, "_send_obj", lambda m, *a, **k: sent.append(m))
    return rx, sent


@pytest.mark.parametrize("check", ["0", "1"])
def test_a_credit_receiver_writes_one_number_a_release(monkeypatch, check):
    monkeypatch.setenv("ATOM_PP_IPC_CREDIT_CHECK", check)
    gpu = _Gpu(monkeypatch)
    rx, sent = _receiver(monkeypatch, gpu, credit=True)
    S = pp_ipc.SLOTS
    for j in range(N):
        rx._release(j % S)
    assert gpu.log == [("write_value", "compute", j % S, j // S + 1) for j in range(N)]
    if check == "1":  # the slot messages, with the number each release wrote
        assert [(m["slot"], m["seq"]) for m in sent] == [
            (j % S, j // S + 1) for j in range(N)
        ]
    else:
        assert sent == []


def test_the_check_matches_releases_to_waits_and_fails_on_a_drift(monkeypatch):
    monkeypatch.setenv("ATOM_PP_IPC_CREDIT_CHECK", "1")
    gpu = _Gpu(monkeypatch)
    rx, acks = _receiver(monkeypatch, gpu, credit=True)
    S = pp_ipc.SLOTS
    for j in range(N):  # the receiver releases every pass the sender will wait on
        rx._release(j % S)
    tx = _sender(monkeypatch, gpu)
    monkeypatch.setattr(pp_ipc, "_recv_obj", lambda *a: acks.pop(0))
    _send(tx, N)  # checked _CHECK_LAG late: the releases of passes 0 .. N - S - 3
    assert len(acks) == N - (N - S - pp_ipc._CHECK_LAG)
    # A release counted twice: the next check sees the wrong number.
    tx = _sender(monkeypatch, gpu)
    bad = [{"slot": j % S, "seq": j // S + 1 + (j == 1)} for j in range(N)]
    monkeypatch.setattr(pp_ipc, "_recv_obj", lambda *a: bad.pop(0))
    with pytest.raises(RuntimeError, match="counts differ"):
        _send(tx, N)


def test_watchdog_logs_a_stuck_wait(monkeypatch, caplog):
    gpu = _Gpu(monkeypatch)
    tx = _sender(monkeypatch, gpu)
    stuck = SimpleNamespace(query=lambda: False)
    tx._waits.append((pp_ipc.time.monotonic() - 2 * pp_ipc._WATCHDOG_S, 1, 7, stuck))
    tx.sent = 9
    tx.consumed.at = [0, 1234, 0]
    gpu.hipMemcpyAsync = lambda *a: 0
    monkeypatch.setattr(torch.cuda, "set_device", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda *a, **k: gpu.Stream("watch"))
    real_zeros = torch.zeros
    monkeypatch.setattr(
        torch, "zeros", lambda *a, **k: real_zeros(*a, dtype=k["dtype"])
    )
    monkeypatch.setattr(
        pp_ipc.time, "sleep", lambda s: setattr(tx, "_closed", s >= 1.0)
    )
    with caplog.at_level(logging.WARNING, logger="atom"):
        tx._watch()
    assert (
        "slot 1's consumed flag to reach 7; it holds 0; 9 sends so far" in caplog.text
    )

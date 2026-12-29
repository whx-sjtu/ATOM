# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_LOG_RUNTIME_PEAK (`atom.utils.runtime_peak`): off, a runner's forward is
itself; on, each new activation high-water mark past the KV binding is logged once
it is 256 MiB past the last one."""

from types import SimpleNamespace

import torch

from atom.utils import runtime_peak

MIB = 1 << 20


def test_off_leaves_forward_alone(monkeypatch):
    monkeypatch.delenv("ATOM_LOG_RUNTIME_PEAK", raising=False)

    def forward(runner, batch):
        return batch

    assert runtime_peak.logs(forward) is forward


def test_on_logs_each_mark_256_mib_apart(monkeypatch):
    monkeypatch.setenv("ATOM_LOG_RUNTIME_PEAK", "1")
    monkeypatch.setattr(runtime_peak, "_state", None)
    mem = {"now": 100 << 30, "peak": 100 << 30}
    for name, value in (
        ("reset_peak_memory_stats", None),
        ("memory_allocated", "now"),
        ("max_memory_allocated", "peak"),
        ("memory_reserved", None),
    ):
        monkeypatch.setattr(torch.cuda, name, lambda *a, v=value: mem.get(v, 0))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *a: (1 << 30, 2 << 30))
    logged = []
    monkeypatch.setattr(runtime_peak.logger, "info", lambda *a: logged.append(a[2]))
    forward = runtime_peak.logs(lambda runner, batch: batch)
    runner = SimpleNamespace(label="r", profiled_activation_bytes=1 << 30)
    forward(runner, None)  # before the KV binding: nothing to compare with
    runtime_peak.start()
    for extra in (0, 300, 400, 600):
        mem["peak"] = mem["now"] + extra * MIB
        assert forward(runner, extra) == extra
    assert [round(v * 1024) for v in logged] == [300, 600]  # GiB as logged

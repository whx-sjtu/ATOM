# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ATOM_LOG_RUNTIME_PEAK: the activation high-water mark a serving process reaches
after its KV pool is bound, beside the warm-up peak the pool was sized at. A dummy
warm-up forward skips what needs a KV cache (on Kimi-K3.1 the KDA and MLA kernels)."""

import functools
import logging

from atom.utils import envs

logger = logging.getLogger("atom")
_GIB = 1 << 30
_STEP = 256 << 20  # a new mark is logged this far past the last one
_state: list | None = None  # [allocated at the KV binding, last logged peak]


def start() -> None:
    """At the KV binding: count peaks from here, above what is allocated now."""
    global _state
    if envs.ATOM_LOG_RUNTIME_PEAK:
        import torch

        torch.cuda.reset_peak_memory_stats()
        _state = [torch.cuda.memory_allocated(), 0]


def logs(forward):
    """Wrap a runner's ``forward``: after it, log each new high-water mark. Without
    the switch at import, ``forward`` itself."""
    if not envs.ATOM_LOG_RUNTIME_PEAK:
        return forward

    @functools.wraps(forward)
    def wrapped(runner, batch):
        out = forward(runner, batch)
        if _state is not None:
            import torch

            peak = torch.cuda.max_memory_allocated() - _state[0]
            if peak >= _state[1] + _STEP:
                _state[1] = peak
                free, _ = torch.cuda.mem_get_info()
                logger.info(
                    "%s: runtime activation peak %.2f GiB (profiled %.2f GiB), "
                    "torch reserved %.2f GiB, device free %.2f GiB",
                    runner.label,
                    peak / _GIB,
                    runner.profiled_activation_bytes / _GIB,
                    torch.cuda.memory_reserved() / _GIB,
                    free / _GIB,
                )
        return out

    return wrapped

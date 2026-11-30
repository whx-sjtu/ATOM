# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""--max-num-seqs 1 under a DSpark block drafter: the drafter's warmup runs two
requests (`ModelRunner.warmup_model`), so `Config` sizes every per-request
buffer and graph for two (`max_num_seqs` 2) while the scheduler still runs one
request at a time (`scheduler_max_num_seqs`)."""

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import MockConfig

from atom.config import Config
from atom.model_engine.scheduler import Scheduler


def _spec(dspark):
    return SimpleNamespace(use_dspark=lambda: dspark, num_speculative_tokens=7)


def _floor(max_num_seqs, spec):
    cfg = SimpleNamespace(
        max_num_seqs=max_num_seqs, scheduler_max_num_seqs=None, speculative_config=spec
    )
    Config._floor_block_drafter_seqs(cfg)
    return cfg


def test_dspark_at_one_request_sizes_for_two_and_schedules_one():
    cfg = _floor(1, _spec(True))
    assert cfg.max_num_seqs == 2
    assert cfg.scheduler_max_num_seqs == 1


@pytest.mark.parametrize("max_num_seqs", [2, 3, 16])
def test_dspark_at_two_or_more_is_unchanged(max_num_seqs):
    cfg = _floor(max_num_seqs, _spec(True))
    assert cfg.max_num_seqs == max_num_seqs
    assert cfg.scheduler_max_num_seqs is None


@pytest.mark.parametrize("spec", [None, _spec(False)])
def test_no_block_drafter_is_unchanged(spec):
    cfg = _floor(1, spec)
    assert cfg.max_num_seqs == 1
    assert cfg.scheduler_max_num_seqs is None


def test_the_warmup_batch_fits_the_floored_buffers():
    """The crash this fixes: prepare_sample's np.maximum into a buffer of
    max_num_seqs rows, with the warmup's two requests."""
    cfg = _floor(1, _spec(True))
    warmup_seqs = max(1, 2)  # warmup_model's min_seqs for DSpark
    temp_buffer = np.zeros(cfg.max_num_seqs, dtype=np.float32)
    np.maximum(np.zeros(warmup_seqs, np.float32), 1e-5, out=temp_buffer[:warmup_seqs])


def test_scheduler_takes_the_admission_bound():
    assert (
        Scheduler(MockConfig(max_num_seqs=2, scheduler_max_num_seqs=1)).max_num_seqs
        == 1
    )


def test_scheduler_without_the_bound_takes_max_num_seqs():
    assert Scheduler(MockConfig(max_num_seqs=3)).max_num_seqs == 3

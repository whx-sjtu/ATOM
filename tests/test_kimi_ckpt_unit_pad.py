# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""`ATOM_PP_CKPT_PAGE_UNIT_BYTES`: a Kimi-K3 PP stage's PAGE block padded with a
region only checkpoint images use.

Under PP every stage stores its part of an image in the same unit ids and takes
the largest unit count any stage needs. Kimi-K3.1 PP8's pp0 has 2 MLA layers for
9 KDA layers, so its small block makes every checkpoint 712 units where the
middle stages need 475. The pad brings pp0's unit to the 3-layer block. These
tests pin the unit arithmetic on the real block and image sizes, the joint
agreement, the allocation (KV views untouched, pad after them), and a store /
prefix hit / eviction / restore round trip through the real store, copy plan and
geometry, with the GPU copy kernel replaced by `memmove` over its descriptor.
"""

from __future__ import annotations

import ctypes
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.model_engine.block_pool import BlockPool
from atom.model_engine.kv_block import STATE_SLOT_CLASS
from atom.model_engine.page_unit_checkpoint import (
    PagedStateCheckpointSpec,
    PageUnitCheckpointStore,
    published_page_unit_bytes,
)
from atom.model_ops.attentions.mla_kv_pool import MlaKvPool
from atom.model_ops.attentions.pool_layout.sub_pool_spec import (
    page_entry_bytes,
    state_pool,
)

ENV = "ATOM_PP_CKPT_PAGE_UNIT_BYTES"
# Kimi-K3.1 at TP1: conv (3, 3 * 96 * 128) bf16 + ssm (96, 128, 128) fp32.
K31_KDA_IMAGE = 3 * 36864 * 2 + 96 * 128 * 128 * 4
K31_TARGET = 123648


@pytest.fixture(scope="module")
def load():
    with atom_without_aiter() as importer:
        yield importer


@pytest.fixture(scope="module")
def K3(load):
    return load("atom.model_ops.attentions.kimi_mla_gdn_attn")


@pytest.fixture(scope="module")
def runner_module(load):
    return load("atom.model_engine.model_runner")


# One K3.1 stage's MLA pool as declared (fp8 latent rows, FP4 index), and one
# small enough to copy whole (256 B per MLA layer, no slack between groups).
K31_POOL = dict(  # noqa: C408 - keyword arguments of MlaKvPool
    block_size=64,
    entry_dim=576,
    kv_dtype=torch.uint8,
    index_rows_per_block=64,
    index_dim=144,
    index_dtype=torch.uint8,
    index_head_dim=128,
    index_fp4=True,
)
SMALL_POOL = dict(  # noqa: C408
    block_size=4,
    entry_dim=32,
    kv_dtype=torch.uint8,
    index_rows_per_block=4,
    index_dim=32,
    index_dtype=torch.uint8,
    index_head_dim=32,
    index_fp4=False,
)


def stage(K3, mla, image_bytes, *, pool=K31_POOL, pp=8, rapidserve=False):
    """A K3 builder with `mla` MLA layers and a state slot of `image_bytes`."""
    b = object.__new__(K3.KimiAiterMLAGDNMetadataBuilder)
    b.model_runner = SimpleNamespace(
        config=SimpleNamespace(pipeline_parallel_size=pp, enable_rapidserve=rapidserve),
        has_mla_indexer=True,
        device="cpu",
        block_size=pool["block_size"],
    )
    b.block_ratio = 1
    b.kv_format = None
    b.kv_pool = None
    b._declare_kv_pool = lambda: MlaKvPool(layers=mla, index_layers=mla, **pool)
    b.state_spec = lambda: state_pool(STATE_SLOT_CLASS, image_bytes, entries_per_req=1)
    b._index_cache_layout = lambda: (list(range(mla)), None)
    b._aligned_index_dim = lambda: pool["index_dim"]
    return b


def own_units(b, image_bytes) -> int:
    unit = published_page_unit_bytes(b)
    spec = PagedStateCheckpointSpec(unit, image_bytes, "x", image_bytes=image_bytes)
    return spec.units_per_checkpoint


# Kimi-K3.1 PP8 at the 11,11,12,12,12,12,12,11 split: (KDA, MLA) per stage.
K31_PP8 = [(9, 2), (8, 3)] + [(9, 3)] * 5 + [(7, 4)]


class TestUnitArithmetic:
    def test_the_env_reads_as_bytes_and_defaults_off(self, monkeypatch, K3):
        from atom.utils import envs

        monkeypatch.delenv(ENV, raising=False)
        assert envs.ATOM_PP_CKPT_PAGE_UNIT_BYTES == 0
        monkeypatch.setenv(ENV, str(K31_TARGET))
        assert envs.ATOM_PP_CKPT_PAGE_UNIT_BYTES == K31_TARGET
        monkeypatch.setenv(ENV, "-1")
        with pytest.raises(ValueError, match=ENV):
            _ = envs.ATOM_PP_CKPT_PAGE_UNIT_BYTES

    @pytest.mark.parametrize(
        ("target", "units", "units_bytes"),
        [
            # What QB8's server.log says today.
            (
                None,
                [712, 422] + [475] * 5 + [277],
                [82432, 123648] + [123648] * 5 + [164864],
            ),
            # pp0 padded to the 3-layer block; every other stage unchanged.
            (K31_TARGET, [475, 422] + [475] * 5 + [277], [123648] * 7 + [164864]),
        ],
    )
    def test_k31_pp8_units_per_stage(self, monkeypatch, K3, target, units, units_bytes):
        if target is None:
            monkeypatch.delenv(ENV, raising=False)
        else:
            monkeypatch.setenv(ENV, str(target))
        stages = [stage(K3, mla, kda * K31_KDA_IMAGE) for kda, mla in K31_PP8]
        assert [published_page_unit_bytes(b) for b in stages] == units_bytes
        assert [
            own_units(b, kda * K31_KDA_IMAGE) for b, (kda, _) in zip(stages, K31_PP8)
        ] == units

    def test_the_pad_is_off_outside_pp_and_under_rapidserve(self, monkeypatch, K3):
        monkeypatch.setenv(ENV, str(K31_TARGET))
        assert published_page_unit_bytes(stage(K3, 2, 9 * K31_KDA_IMAGE, pp=1)) == 82432
        assert (
            published_page_unit_bytes(stage(K3, 2, 9 * K31_KDA_IMAGE, rapidserve=True))
            == 82432
        )

    def test_the_runner_charges_what_the_builder_carves(self, monkeypatch, K3):
        """`_carve_paged_pool` refuses a builder whose region differs from its
        PAGE charge; the pad is in both."""
        monkeypatch.setenv(ENV, str(K31_TARGET))
        b = stage(K3, 2, 9 * K31_KDA_IMAGE)
        blocks = 444727
        assert b.paged_pool_bytes(blocks) == blocks * page_entry_bytes(
            b.sub_pool_specs()
        )
        assert b.paged_pool_bytes(blocks) - blocks * 82432 == blocks * 41216
        # 17.07 GiB more on pp0 at QB8's block count.
        assert round(blocks * 41216 / (1 << 30), 2) == 17.07


def _agree(runner_module, monkeypatch, stages):
    """Each stage's `(layout, image, unit, units)` through the real agreement."""
    entries = [
        ("kda-test", image, published_page_unit_bytes(b), own_units(b, image))
        for b, image in stages
    ]

    def gather(out, _mine, group=None):
        out[:] = entries

    monkeypatch.setattr(
        runner_module,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=len(entries), cpu_group=None),
    )
    monkeypatch.setattr(runner_module.torch.distributed, "all_gather_object", gather)
    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    b0, image0 = stages[0]
    runner.attn_metadata_builder = b0
    runner.config = SimpleNamespace(kv_transfer_config=None)
    own = PagedStateCheckpointSpec(
        published_page_unit_bytes(b0), image0, "kda-test", image_bytes=image0
    )
    return runner._agree_pipeline_checkpoint_spec(own)


def test_a_three_stage_joint_layout_takes_the_padded_head(
    monkeypatch, K3, runner_module
):
    """An uneven 3-stage stand-in (9 KDA / 2 MLA, 8 / 3, 7 / 4): the head sets
    the joint units until it is padded, and the joint id moves with it."""
    mix = [(9, 2), (8, 3), (7, 4)]

    def joint():
        stages = [
            (stage(K3, mla, kda * K31_KDA_IMAGE, pp=3), kda * K31_KDA_IMAGE)
            for kda, mla in mix
        ]
        return _agree(runner_module, monkeypatch, stages)

    monkeypatch.delenv(ENV, raising=False)
    before = joint()
    monkeypatch.setenv(ENV, str(K31_TARGET))
    after = joint()
    assert (before.units_per_checkpoint, after.units_per_checkpoint) == (712, 475)
    assert before.page_unit_bytes == 82432 and after.page_unit_bytes == K31_TARGET
    # Same images, so ops name the same bytes; the geometry moved, so the id did.
    assert before.op_bytes == after.op_bytes == 24 * K31_KDA_IMAGE
    assert before.layout_id != after.layout_id
    assert after.layout_id.startswith("pp3-joint:")


# -- allocation, and a store / hit / eviction / restore round trip -------------

MLA, KDA, BLOCKS = 2, 9, 26
CONV, SSM = (3, 16), (2, 8, 8)
LAYER_IMAGE = 3 * 16 * 2 + 2 * 8 * 8 * 4  # 608 B
IMAGE = KDA * LAYER_IMAGE  # 5,472 B: 11 units of 512 B, 8 of 768 B
TARGET = 768
SLOTS = 4


def small_stage(K3, monkeypatch, target):
    if target:
        monkeypatch.setenv(ENV, str(target))
    else:
        monkeypatch.delenv(ENV, raising=False)
    b = stage(K3, MLA, IMAGE, pool=SMALL_POOL, pp=2)
    runner = b.model_runner
    runner.config.num_kvcache_blocks = BLOCKS
    buf = torch.zeros(b.paged_pool_bytes(BLOCKS), dtype=torch.uint8)
    b.allocate_kv_cache_tensors(blocks=BLOCKS, buf=buf)
    gen = torch.Generator().manual_seed(0)
    runner.mamba_k_cache = torch.randint(
        -100, 100, (KDA, SLOTS, *CONV), generator=gen
    ).to(torch.bfloat16)
    runner.mamba_v_cache = torch.randn((KDA, SLOTS, *SSM), generator=gen)
    b.num_state_layers = lambda: KDA
    b._state_shape_for_runner = lambda: (CONV, SSM)
    b._state_dtypes = lambda: (torch.bfloat16, torch.float32)
    b._kpool_tail_plane_shape = lambda: None
    unit = published_page_unit_bytes(b)
    own = PagedStateCheckpointSpec(unit, IMAGE, "kda-test", image_bytes=IMAGE)
    spec = own.for_pipeline("pp2-joint:test", own.units_per_checkpoint, 2 * IMAGE)
    runner.state_runtime = SimpleNamespace(checkpoint_spec=spec)
    return b, buf, spec


def test_allocation_keeps_the_kv_views_and_puts_the_pad_after_them(K3, monkeypatch):
    plain, plain_buf, plain_spec = small_stage(K3, monkeypatch, 0)
    padded, padded_buf, padded_spec = small_stage(K3, monkeypatch, TARGET)
    assert plain.ckpt_pad is None
    assert (plain_spec.page_unit_bytes, padded_spec.page_unit_bytes) == (512, TARGET)
    assert (plain_spec.units_per_checkpoint, padded_spec.units_per_checkpoint) == (
        11,
        8,
    )

    def layout(b, buf):
        return [
            (name, t.data_ptr() - buf.data_ptr(), tuple(t.shape), t.stride())
            for name, t in b.kv_pool.region_tensors()
        ]

    # Every MLA and index view is where, and as wide as, it is without the pad.
    assert layout(padded, padded_buf) == layout(plain, plain_buf)
    kv_bytes = BLOCKS * 512
    pad = padded.ckpt_pad
    assert tuple(pad.shape) == (1, BLOCKS, TARGET - 512)
    assert pad.data_ptr() - padded_buf.data_ptr() == kv_bytes
    assert kv_bytes + pad.numel() == padded_buf.numel()
    # A unit is the MLA rows, the index rows, then the pad.
    _, sizes = padded._page_unit_regions()
    assert sizes.tolist() == [128, 128, 128, 128, TARGET - 512]
    padded.release_kv_pools()
    assert padded.ckpt_pad is None and padded.kv_pool.cache is None


class _HostStaging:
    def __init__(self):
        self.buf = np.zeros((4096, 3), dtype=np.int64)

    def rows(self, slot):
        return self.buf

    def upload(self, slot, total):
        return self.buf[:total]


def _host_copy(descriptor, plan):
    for src, dst, nbytes in np.asarray(descriptor).tolist():
        ctypes.memmove(dst, src, nbytes)


def _slot_bytes(b, slot):
    runner = b.model_runner
    return b"".join(
        bytes(cache[:, slot].contiguous().view(torch.uint8).flatten().tolist())
        for cache in (runner.mamba_k_cache, runner.mamba_v_cache)
    )


@pytest.mark.parametrize(("target", "fits"), [(0, 2), (TARGET, 3)])
def test_store_hit_evict_restore_round_trip(K3, monkeypatch, target, fits):
    """Images go into PAGE units (pad included) and come back byte for byte;
    a padded image takes fewer units, so the same pool keeps more of them,
    and no copy touches a block that live KV holds."""
    b, buf, spec = small_stage(K3, monkeypatch, target)
    gdn = sys.modules[K3.GDNStateMixin.__module__]
    monkeypatch.setattr(gdn, "launch_copy_descriptor", _host_copy)
    staging = _HostStaging()
    b._checkpoint_staging = lambda: staging

    pool = BlockPool(BLOCKS)
    live = [pool.pop(), pool.pop()]  # two blocks of live KV
    store = PageUnitCheckpointStore(pool, spec)
    gen = torch.Generator().manual_seed(1)
    buf.copy_(torch.randint(0, 256, buf.shape, generator=gen, dtype=torch.uint8))

    def live_bytes():
        return [
            bytes(t[i].flatten().tolist())
            for i in live
            for _, t in b.kv_pool.region_tensors()
        ] + [bytes(b.ckpt_pad[0, i].tolist()) for i in live if b.ckpt_pad is not None]

    kept_live = live_bytes()

    def copy(stores=(), restores=()):
        b.execute_paged_state_copies(list(stores), list(restores))
        store.complete_inflight()

    images = {}
    for h in range(fits):
        images[h] = _slot_bytes(b, h)
        copy(stores=[store.begin_store(100 + h, src_slot=h)])
    assert store.evictions == 0
    assert all(store.lookup(100 + h) >= 0 for h in range(fits))

    # A prefix hit on the newest image restores it into a fresh slot.
    newest = fits - 1
    copy(restores=[store.begin_restore(100 + newest, dst_slot=SLOTS - 1)])
    assert _slot_bytes(b, SLOTS - 1) == images[newest]

    # One more image than fits evicts the coldest, image 0.
    b.model_runner.mamba_v_cache[:, 0].neg_()
    copy(stores=[store.begin_store(999, src_slot=0)])
    assert store.evictions == 1 and store.lookup(100) == -1
    # Every survivor still reads back exactly; the new one too.
    for h in range(1, fits):
        copy(restores=[store.begin_restore(100 + h, dst_slot=SLOTS - 1)])
        assert _slot_bytes(b, SLOTS - 1) == images[h]
    copy(restores=[store.begin_restore(999, dst_slot=SLOTS - 1)])
    assert _slot_bytes(b, SLOTS - 1) == _slot_bytes(b, 0)
    assert live_bytes() == kept_live

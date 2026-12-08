# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""CPU tests for the lmcache_mp byte check's pure parts (`offload/mp/kvcheck.py`)."""

import hashlib
import json
from array import array
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import torch
from test_lmcache_mp_native_worker import (  # noqa: F401 - the autouse fixture
    _make_worker,
    fake_lmcache_transfer_spec,
    request,
)

from atom.kv_transfer.offload.metadata import LMCacheOffloadMetadata
from atom.kv_transfer.offload.mp import kvcheck


def test_chunk_keys_name_the_prefix_each_chunk_ends():
    tokens = list(range(5000, 5000 + 40))
    keys = kvcheck.chunk_keys(tokens, 0, 32, 8)
    assert len(keys) == 4
    want = hashlib.blake2b(array("i", tokens[:24]).tobytes(), digest_size=16)
    assert keys[2] == want.hexdigest()
    # A transfer that starts later names the same chunks the same way.
    assert kvcheck.chunk_keys(tokens, 16, 32, 8) == keys[2:]


def test_block_runs_keep_order():
    assert kvcheck.block_runs([5, 6, 7, 2, 3, 9]) == [(5, 8), (2, 4), (9, 10)]


def test_digest_rows_sees_every_byte_and_pads():
    weights = {}
    x = torch.randint(0, 256, (3, 1003), dtype=torch.uint8)
    base = kvcheck.digest_rows(x, weights)
    assert base.shape == (3, 2)
    assert torch.equal(base, kvcheck.digest_rows(x.clone(), weights))
    for row, col in ((0, 0), (1, 517), (2, 1002)):
        y = x.clone()
        y[row, col] ^= 0x01
        d = kvcheck.digest_rows(y, weights)
        # Both 64-bit halves move, and only in the changed row.
        assert (d != base).tolist() == [[r == row] * 2 for r in range(3)]


def test_drop_hbm_trigger_fires_once(tmp_path, monkeypatch):
    monkeypatch.setenv("ATOM_LMCACHE_KVCHECK_DIR", str(tmp_path))
    monkeypatch.setattr(kvcheck, "_last_drop_check", 0.0)
    calls = []
    bm = SimpleNamespace(clear_cache=lambda: calls.append(1))
    kvcheck.maybe_drop_hbm(bm)
    assert calls == []
    (tmp_path / "drop_hbm").touch()
    monkeypatch.setattr(kvcheck, "_last_drop_check", 0.0)
    kvcheck.maybe_drop_hbm(bm)
    assert calls == [1]
    assert (tmp_path / "drop_hbm.done").exists() and not (
        tmp_path / "drop_hbm"
    ).exists()


class _Done:
    """A CPU stand-in for an event the host sees completed."""

    def record(self, *_args):
        pass

    def query(self):
        return True


def _records(path, op):
    lines = (path / "rank0.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["op"] == op]


def test_a_restore_pairs_with_its_save_and_sees_unwritten_and_poisoned_blocks(
    tmp_path, monkeypatch
):
    """Through the worker: digests at the save terminal, scrub before the load's
    fence, digests at the retrieve terminal; a block the server did not write and
    the red control's inverted block both show, nothing else does."""
    monkeypatch.setenv("ATOM_LMCACHE_KVCHECK_DIR", str(tmp_path))
    monkeypatch.setattr(
        kvcheck.torch.cuda, "Stream", lambda: SimpleNamespace(wait_event=id)
    )
    monkeypatch.setattr(kvcheck.torch.cuda, "Event", _Done)
    monkeypatch.setattr(kvcheck.torch.cuda, "stream", lambda _s: nullcontext())
    worker = _make_worker()  # blocks [1, 2, 3, 4], image units (0, 25, 31)
    worker._producer_fence = object
    worker._begin_restore = lambda pending: False
    worker._kvcheck = kvcheck.KVCheck(
        worker._native_layout, 0, worker.block_size, worker.chunk_size
    )
    page = worker._native_layout.tensors[0]
    page.copy_(torch.randint(0, 256, page.shape, dtype=torch.uint8))
    worker.future.ready = True
    worker._submit_save(request(), object())
    worker.get_finished()
    worker.get_finished()
    [save] = _records(tmp_path, "save")

    def restore(generation, units, blocks, written):
        meta = LMCacheOffloadMetadata()
        meta.add_request(
            replace(
                request(loading=True, units=units, generation=generation),
                block_ids=blocks,
            )
        )
        worker.start_load_kv(meta)
        assert int(page[blocks[0]].min()) == kvcheck.SCRUB  # scrubbed before the fence
        for src, dst in zip([1, 2, 3, 4, 0, 25, 31], blocks + list(units)):
            if dst in written:
                page[dst] = page[src]  # what the server stores back
        worker.get_finished()
        worker.get_finished()
        load = _records(tmp_path, "load")[-1]
        assert load["keys"] == save["keys"]
        return [
            (t, c)
            for t, cells in load["page"].items()
            for c, cell in enumerate(cells)
            if cell != save["page"][t][c]
        ] + [t for t, cell in load["image"].items() if cell != save["image"][t]]

    all_dst = {5, 6, 7, 8, 9, 10, 11}
    assert restore(1, (9, 10, 11), [5, 6, 7, 8], all_dst) == []
    assert restore(2, (12, 13, 14), [15, 16, 17, 18], {15, 16, 17, 18, 12, 13}) == [
        "3"
    ]  # the last image unit was not written
    (tmp_path / "poison").touch()
    assert restore(3, (19, 20, 21), [22, 23, 24, 26], {19, 20, 21, 22, 23, 24, 26}) == [
        ("0", 1)
    ]
    assert _records(tmp_path, "load")[-1]["poisoned"] == [0, 1]
    # The inversion lives in the record only: the served KV is restored.
    assert torch.equal(page[24], page[3])  # chunk 1 starts at block 24 (from 3)


def test_an_image_unit_is_one_row_over_its_region_aliases(tmp_path, monkeypatch):
    """Two PAGE regions; image ordinal 1 aliases both regions of its unit,
    ordinal 2 a 4-byte prefix of the first (a partial final ordinal)."""
    monkeypatch.setenv("ATOM_LMCACHE_KVCHECK_DIR", str(tmp_path))
    monkeypatch.setattr(
        kvcheck.torch.cuda, "Stream", lambda: SimpleNamespace(wait_event=id)
    )
    monkeypatch.setattr(kvcheck.torch.cuda, "Event", _Done)
    monkeypatch.setattr(kvcheck.torch.cuda, "stream", lambda _s: nullcontext())
    a = torch.randint(0, 256, (8, 16), dtype=torch.uint8)
    b = torch.randint(0, 256, (8, 8), dtype=torch.uint8)
    tensors = (a, b, a.view(8, 1, 16), b.view(8, 1, 8), a.view(8, 1, 16)[:, :, :4])
    groups = [(0, (0,)), (0, (1,)), (1, (2,)), (1, (3,)), (2, (4,))]
    layout = SimpleNamespace(
        tensors=tensors,
        kernel_groups=[
            SimpleNamespace(engine_group_id=g, tensor_indices=i) for g, i in groups
        ],
    )
    check = kvcheck.KVCheck(layout, 0, block_size=2, chunk=4)
    req = SimpleNamespace(token_ids=list(range(8)))

    def digests(name):
        check.note("save", name, req, 0, 8, [[0, 1, 2, 3], [-1, 5], [-1, 6]])
        check.flush()
        record = _records(tmp_path, "save")[-1]
        assert len(record["page"]["0"]) == 2 and set(record["image"]) == {"1", "2"}
        return record

    base = digests("s0")
    b[5, 7] ^= 1  # ordinal 1's second region
    one = digests("s1")
    a[6, 10] ^= 1  # past ordinal 2's prefix: not transferred, not digested
    two = digests("s2")
    a[6, 2] ^= 1
    three = digests("s3")
    assert one["page"] == base["page"] and one["image"]["2"] == base["image"]["2"]
    assert one["image"]["1"] != base["image"]["1"]
    assert two["image"] == one["image"]
    assert three["image"]["2"] != two["image"]["2"]

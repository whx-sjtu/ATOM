# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Superseded-image demotion in the lmcache server (tools/lmcache_producer_ready).

After a successful STORE the recurrent-group images at interior chunks of the
stored chain move to the cold end of the L1 LRU, and an eviction round takes only
those while any are left; nothing is deleted.
"""

import collections
import dataclasses
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parent.parent / "tools" / "lmcache_producer_ready")
)

import supersede


@dataclasses.dataclass
class _Action:
    destination: str
    keys: list = dataclasses.field(default_factory=list)


class _LRU:
    """LMCache's LRUEvictionPolicy, as far as the hook relies on it."""

    def __init__(self):
        self._lock = threading.Lock()
        self._order = collections.OrderedDict()

    def on_keys_created(self, keys):
        with self._lock:
            for key in reversed(keys):
                self._order[key] = None
                self._order.move_to_end(key)

    def on_keys_touched(self, keys):
        with self._lock:
            for key in reversed(keys):
                if key in self._order:
                    self._order.move_to_end(key)

    def on_keys_removed(self, keys):
        with self._lock:
            for key in keys:
                self._order.pop(key, None)

    def get_eviction_actions(self, ratio, key_eligible_filter=None, cache_salt=None):
        with self._lock:
            n = max(1, int(len(self._order) * ratio))
            ok = key_eligible_filter or (lambda k: True)
            keys = [k for k in self._order if ok(k)]
            return [_Action("discard", keys[:n])] if keys else []


@dataclasses.dataclass(frozen=True)
class _Key:
    token_ids: tuple
    start: int
    end: int
    worker_id: int = 0


class _Module:
    """An LMCacheDrivenTransferModule: object group 0 PAGE KV, 1 recurrent images."""

    def __init__(self, policy, chunk=4, ok=True):
        self.ok = ok
        listener = type("L", (), {"policy": policy})()
        l1 = type("L1", (), {"_registered_listeners": [listener]})()
        groups = [type("G", (), {"recurrent": r})() for r in (False, True)]
        ctx = type("Ctx", (), {})()
        ctx.chunk_size = chunk
        ctx.storage_manager = type("SM", (), {"_l1_manager": l1})()
        ctx.resolve_obj_keys = lambda key, gids: [
            [(g, c) for c in range(key.start // chunk, key.end // chunk)] for g in gids
        ]
        self._ctx = ctx
        cache = type("C", (), {})()
        cache.kv_layer_groups_manager = type("M", (), {"object_groups": groups})()
        self.entry = type("E", (), {"cache_context": cache})()

    def get_and_touch_context_entry(self, instance_id):
        return self.entry

    def store(self, key, instance_id, gpu_block_ids, event_ipc_handle):
        return b"event", self.ok


def _fill(lru, keys):
    """Created one by one: cold -> hot in list order (a batch goes in reversed)."""
    for key in keys:
        lru.on_keys_created([key])


def _store(module, chunks):
    store = supersede._wrap_store(_Module.store)
    return store(module, _Key(tuple(range(4 * chunks)), 0, 4 * chunks), 7, [], b"h")


def test_store_demotes_interior_images_of_the_chain_only():
    lru = _LRU()
    # cold -> hot: PAGE KV, the chain's images at chunks 1 and 2, one past it
    _fill(lru, [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (1, 3)])
    module = _Module(lru)
    assert _store(module, 3) == (b"event", True)  # image at chunk 2; interior 0, 1
    assert list(lru._order) == [(1, 1), (0, 0), (0, 1), (0, 2), (1, 2), (1, 3)]
    assert module._ctx.storage_manager._atom_demoted.keys == {(1, 1)}


def test_store_whose_image_l1_did_not_reserve_demotes_nothing():
    lru = _LRU()
    # the chain's image at chunk 1 is in L1; the store's own image at chunk 2 is not
    _fill(lru, [(0, 0), (1, 1), (0, 1), (0, 2)])
    module = _Module(lru)
    assert _store(module, 3) == (b"event", True)
    assert list(lru._order) == [(0, 0), (1, 1), (0, 1), (0, 2)]
    assert not module._ctx.storage_manager._atom_demoted.keys


def test_end_session_touch_makes_the_chain_ordinary_again():
    lru = _LRU()
    _fill(lru, [("dead", 0), (1, 1), (1, 2)])
    demoted = supersede._Demoted(lru)
    demoted.demote([(1, 1)], deeper=[(1, 2)])
    lru.on_keys_touched([(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)])
    assert not demoted.keys
    (action,) = lru.get_eviction_actions(0.3)
    assert action.keys == [("dead", 0)]


def test_failed_store_demotes_nothing():
    lru = _LRU()
    _fill(lru, [(0, 0), (1, 0)])
    module = _Module(lru, ok=False)
    _store(module, 2)
    assert list(lru._order) == [(0, 0), (1, 0)]


def test_eviction_takes_demoted_images_alone_until_none_left():
    lru = _LRU()
    keys = [(0, c) for c in range(8)] + [(1, 2), (1, 5)]
    _fill(lru, keys)
    demoted = supersede._Demoted(lru)
    assert demoted.demote([(1, 2), (1, 5), (1, 9)]) == 2
    (action,) = lru.get_eviction_actions(0.5)  # 5 keys asked, 2 demoted
    assert set(action.keys) == {(1, 2), (1, 5)}
    lru.on_keys_removed(action.keys)
    assert not demoted.keys
    (action,) = lru.get_eviction_actions(0.5)  # none left: plain LRU again
    assert action.keys == [(0, 0), (0, 1), (0, 2), (0, 3)]


def test_touched_demoted_image_is_ordinary_again():
    lru = _LRU()
    _fill(lru, [(0, 0), (1, 1), (1, 2)])
    demoted = supersede._Demoted(lru)
    demoted.demote([(1, 1), (1, 2)])
    lru.on_keys_touched([(1, 1)])  # a fork resumed at it
    assert demoted.keys == {(1, 2)}
    (action,) = lru.get_eviction_actions(1.0)
    assert action.keys == [(1, 2)]


def test_other_policy_or_failure_never_fails_the_store():
    module = _Module(object())  # no _order: not LRU
    assert _store(module, 3) == (b"event", True)
    assert module._ctx.storage_manager._atom_demoted is None
    module = _Module(_LRU())
    module._ctx.resolve_obj_keys = lambda *a: 1 / 0
    assert _store(module, 3) == (b"event", True)


def test_switch_off(monkeypatch):
    monkeypatch.setenv(supersede.ENABLED_ENV, "0")
    assert supersede.install_from_env() is False


def test_real_lru_policy():
    lru_mod = pytest.importorskip("lmcache.v1.distributed.eviction_policy.lru")
    lru = lru_mod.LRUEvictionPolicy()
    _fill(lru, ["a", "b", "c", "img"])
    demoted = supersede._Demoted(lru)
    assert demoted.demote(["img"]) == 1
    (action,) = lru.get_eviction_actions(0.5)
    assert action.keys == ["img"]

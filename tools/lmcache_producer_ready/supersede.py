# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Superseded state images go first in the ``lmcache server``'s L1 LRU
(on unless ``ATOM_LMCACHE_DEMOTE_SUPERSEDED=0``).

An ATOM native-state save stores the PAGE KV of ``[start, end)`` and one state
image in the recurrent object group at its last chunk. Images an earlier turn
stored at interior chunks of the same prompt chain are then superseded: a
resume along this chain takes the deeper one, and only a request that diverges
inside the chain (a fork, a sibling sub-agent) can still use them. They take
most of L1 (an image is 31 chunks of PAGE KV on Kimi-K3.1).

After a successful STORE whose own image is in L1, this moves the interior
images of the stored chain to the cold end of the L1 LRU (`demote`), and an
eviction round takes only those while any are left (`_wrap_eviction`). Nothing
is deleted here and no key changes: only the order in which LMCache's own
eviction picks victims.

The order holds only until the request ends: LMCache's ``end_session``
(``modules/lookup.py``) touches every key of the request's chain in every object
group, so its interior images become ordinary and most recent again. In effect
an eviction round takes the interior images of the requests between their STORE
and their end first, not every superseded image.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import os
import threading
import time

from producer_ready import _logger

ENABLED_ENV = "ATOM_LMCACHE_DEMOTE_SUPERSEDED"
TRANSFER = "lmcache.v1.multiprocess.modules.lmcache_driven_transfer"
STATS_EVERY_S = 60.0

_STATS = {
    "stores": 0,
    "demoted": 0,
    "image_not_in_l1": 0,
    "evicted_demoted": 0,
    "rounds_trimmed": 0,
}
_stats_lock = threading.Lock()
_stats_logged_at = None


def _count(clock=time.monotonic, **delta):
    """Add to the counts; log them at most every `STATS_EVERY_S`."""
    global _stats_logged_at
    with _stats_lock:
        for key, value in delta.items():
            _STATS[key] += value
        now = clock()
        if _stats_logged_at is not None and now - _stats_logged_at < STATS_EVERY_S:
            return
        _stats_logged_at = now
        snapshot = dict(_STATS)
    _logger().info("superseded images: %s", snapshot)


def stats() -> dict:
    with _stats_lock:
        return dict(_STATS)


class _Demoted:
    """The demoted keys of one LRU policy: exactly the keys at its cold end.

    LMCache's `LRUEvictionPolicy` keeps its order in `_order` (oldest first)
    under `_lock`; a touch, a (re)store or a removal takes a key out of the
    set, so a demoted key that serves a hit is ordinary again."""

    def __init__(self, policy):
        self.policy, self.keys = policy, set()
        for name in ("on_keys_created", "on_keys_touched", "on_keys_removed"):
            setattr(policy, name, self._forget_after(getattr(policy, name)))
        policy.get_eviction_actions = self._wrap_eviction(policy.get_eviction_actions)

    def _forget_after(self, original):
        @functools.wraps(original)
        def method(keys, *args, **kwargs):
            original(keys, *args, **kwargs)
            if self.keys:
                with self.policy._lock:
                    self.keys.difference_update(keys)

        return method

    def _wrap_eviction(self, original):
        @functools.wraps(original)
        def get_eviction_actions(*args, **kwargs):
            actions = original(*args, **kwargs)
            if not actions or not self.keys:
                return actions
            # The demoted keys lead the LRU order, so they lead the action: take
            # them alone. If too few, the next round (1 s) finds none left and
            # evicts as before.
            with self.policy._lock:
                keys = [k for k in actions[0].keys if k in self.keys]
            if not keys:
                return actions
            trimmed = int(keys != actions[0].keys)
            _count(evicted_demoted=len(keys), rounds_trimmed=trimmed)
            return [dataclasses.replace(actions[0], keys=keys)]

        return get_eviction_actions

    def demote(self, keys, deeper=()) -> int:
        """Move `keys` to the cold end, unless an image in `deeper` (the ones
        that supersede them) is not in L1: a STORE whose own image L1 did not
        reserve (out of memory) leaves them the deepest images of the chain."""
        moved = 0
        with self.policy._lock:
            order = self.policy._order
            if not all(key in order for key in deeper):
                return -1
            for key in keys:
                if key in order:
                    order.move_to_end(key, last=False)
                    self.keys.add(key)
                    moved += 1
        return moved


_install_lock = threading.Lock()


def _demoted_for(storage_manager):
    """The `_Demoted` of the L1 LRU policy, or None for any other policy."""
    with _install_lock:  # STOREs arrive on several worker threads
        found = getattr(storage_manager, "_atom_demoted", False)
        if found is False:
            found = None
            l1 = storage_manager._l1_manager
            for listener in getattr(l1, "_registered_listeners", ()):
                policy = getattr(listener, "policy", None)
                if hasattr(policy, "_order") and hasattr(policy, "_lock"):
                    found = _Demoted(policy)
                    break
            if found is None:
                _logger().warning("superseded images: L1 is not LRU; not demoting")
            storage_manager._atom_demoted = found
    return found


def chain_image_keys(module, key, instance_id) -> tuple[list, list]:
    """This worker's recurrent-group keys of `key`'s chain: (those at the chunks
    before its last, those at its last chunk)."""
    entry = module.get_and_touch_context_entry(instance_id)
    if entry is None:
        return [], []
    groups = entry.cache_context.kv_layer_groups_manager.object_groups
    recurrent = [i for i, group in enumerate(groups) if group.recurrent]
    if not recurrent or key.end <= 0:
        return [], []
    rows = module._ctx.resolve_obj_keys(dataclasses.replace(key, start=0), recurrent)
    return [k for row in rows for k in row[:-1]], [row[-1] for row in rows if row]


def _wrap_store(original):
    signature = inspect.signature(original)

    @functools.wraps(original)
    def store(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        try:
            if result[1]:
                bound = signature.bind(self, *args, **kwargs).arguments
                demoted = _demoted_for(self._ctx.storage_manager)
                if demoted is not None:
                    interior, last = chain_image_keys(
                        self, bound["key"], bound["instance_id"]
                    )
                    moved = demoted.demote(interior, deeper=last)
                    if moved < 0:
                        _count(stores=1, image_not_in_l1=1)
                    else:
                        _count(stores=1, demoted=moved)
        except Exception:  # noqa: BLE001 - an ordering hint must never fail a STORE
            _logger().exception("superseded images: demotion failed")
        return result

    return store


def patch(module) -> None:
    """Wrap `LMCacheDrivenTransferModule.store` of an imported `TRANSFER`."""
    cls = module.LMCacheDrivenTransferModule
    if getattr(cls, "_atom_supersede_patched", False):
        return
    cls.store = _wrap_store(cls.store)
    cls._atom_supersede_patched = True
    _logger().info("superseded-image demotion installed (pid %d)", os.getpid())


def install_from_env() -> bool:
    """Patch `TRANSFER` when (or if) it is imported, unless the switch is 0."""
    if os.environ.get(ENABLED_ENV, "1") == "0":
        return False
    import importlib.abc
    import importlib.util
    import sys

    if TRANSFER in sys.modules:
        patch(sys.modules[TRANSFER])
        return True

    class _Loader(importlib.abc.Loader):
        def __init__(self, inner):
            self.inner = inner

        def create_module(self, spec):
            return self.inner.create_module(spec)

        def exec_module(self, module):
            self.inner.exec_module(module)
            patch(module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != TRANSFER:
                return None
            sys.meta_path.remove(self)  # one module, once
            spec = importlib.util.find_spec(name)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
            return spec

    sys.meta_path.insert(0, _Finder())
    return True

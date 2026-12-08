# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""Byte check of lmcache_mp native-state transfers (debug only).

On only with ``ATOM_LMCACHE_KVCHECK_DIR``. A native-state worker then writes,
per TP rank, one JSONL line (``rank<r>.jsonl``) per finished transfer: a
digest of each chunk's bytes in every registered PAGE region (KV and index
rows) and of the state image, enqueued on the compute stream:

- save: when the worker sees the STORE terminal, so behind every forward
  enqueued so far -- the bytes the forwards wrote, while the source is still
  leased;
- load: when the RETRIEVE is terminal, before the image restore reads it.

Load destinations are filled with ``SCRUB`` before the load's fence, so a byte
the server did not write cannot pass as restored. A chunk is named by a hash
of the token prefix it ends (`chunk_keys`), so a checker pairs a restore with
the saves of the same prompt. While ``<dir>/poison`` exists, rank 0 inverts
one restored PAGE block before its digest and back after (the red control,
in the record only). The scheduler
drops the HBM prefix index once when ``<dir>/drop_hbm`` appears
(`maybe_drop_hbm`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from array import array
from typing import Any

import torch

from atom.kv_transfer.offload.mp.token_shipping import token_list
from atom.utils import envs

logger = logging.getLogger("atom")

SCRUB = 0xA5
# Odd multipliers of two wraparound weighted sums (`digest_rows`).
_W = (0x5851F42D4C957F2D, 0x14057B7EF767814F, 0x2545F4914F6CDD1D, 0x369DEA0F31A53F85)
_MASK = (1 << 64) - 1


def chunk_keys(tokens: list[int], start: int, end: int, chunk: int) -> list[str]:
    """blake2b of the token prefix ending at each chunk boundary in (start, end]."""
    data = array("i", tokens[:end]).tobytes()
    h = hashlib.blake2b(data[: start * 4], digest_size=16)
    keys = []
    for pos in range(start, end, chunk):
        h.update(data[pos * 4 : (pos + chunk) * 4])
        keys.append(h.copy().hexdigest())
    return keys


def digest_rows(x: torch.Tensor, weights: dict) -> torch.Tensor:
    """``(rows, 2)`` int64 per row of uint8 ``x``: sum(word_i * w_i) mod 2^64 over
    its 8-byte words, for two sets of odd weights. Changing any one word changes
    both sums."""
    x = x.reshape(x.shape[0], -1)
    if x.shape[1] % 8:
        x = torch.nn.functional.pad(x, (0, -x.shape[1] % 8))
    words = x.contiguous().view(torch.int64)
    key = (words.shape[1], words.device)
    w = weights.get(key)
    if w is None:
        i = torch.arange(words.shape[1], dtype=torch.int64, device=words.device)
        w = weights[key] = torch.stack([i * _W[0] + _W[1], i * _W[2] + _W[3]]) | 1
    return torch.stack([(words * w[0]).sum(1), (words * w[1]).sum(1)], dim=1)


def block_runs(ids: list[int]) -> list[tuple[int, int]]:
    """``ids`` in order as ``[start, end)`` runs of consecutive blocks. Slicing
    by run needs no index tensor, whose host-to-device copy would wait for the
    compute stream and so hide the race this checks for."""
    runs: list[list[int]] = []
    for b in ids:
        if runs and runs[-1][1] == b:
            runs[-1][1] = b + 1
        else:
            runs.append([b, b + 1])
    return [(s, e) for s, e in runs]


class KVCheck:
    """One TP rank's digests over a `NativeStateMPLayout` (forward thread only)."""

    def __init__(self, layout: Any, rank: int, block_size: int, chunk: int) -> None:
        self.dir = envs.ATOM_LMCACHE_KVCHECK_DIR
        os.makedirs(self.dir, exist_ok=True)
        self.tensors = layout.tensors
        group = {
            i: g.engine_group_id for g in layout.kernel_groups for i in g.tensor_indices
        }
        # Engine group per tensor: 0 = PAGE, 1 + j = image ordinal j.
        self.groups = [group[i] for i in range(len(self.tensors))]
        self.page = [i for i, g in enumerate(self.groups) if g == 0]
        # Image ordinal aliases by engine group, digested as one row per unit:
        # one per alias was ~3000 digests (K3.1: 63 units x 48 regions) a note.
        self.images: dict[int, list[int]] = {}
        for i, g in enumerate(self.groups):
            if g:
                self.images.setdefault(g, []).append(i)
        self.rank, self.chunk = rank, chunk
        self.blocks_per_chunk = chunk // block_size
        self.path = os.path.join(self.dir, f"rank{rank}.jsonl")
        self.stream = torch.cuda.Stream()
        self.pending: list[tuple[Any, torch.Tensor, dict]] = []
        self.seen: set[tuple[str, str]] = set()
        self.weights: dict = {}
        self._write(
            {
                "op": "layout",
                "tensors": [
                    [i, g, list(t.shape), t.stride(0)]
                    for i, (t, g) in enumerate(zip(self.tensors, self.groups))
                ],
                "chunk": chunk,
                "block_size": block_size,
            }
        )

    def _write(self, record: dict) -> None:
        record.update(rank=self.rank, t=time.time())
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def scrub(self, groups: list[list[int]]) -> None:
        """Fill a load's destination blocks and units, before its fence."""
        runs = block_runs(sorted({b for g in groups for b in g if b >= 0}))
        for i in self.page:
            for s, e in runs:
                self.tensors[i][s:e].fill_(SCRUB)

    def note(
        self, op: str, operation: str, req: Any, start: int, end: int, groups: list
    ) -> None:
        """Enqueue the digests of one finished transfer; `flush` writes them."""
        if (op, operation) in self.seen:
            return
        self.seen.add((op, operation))
        try:
            count = (end - start) // self.chunk
            poisoned = None
            if op == "load" and self.rank == 0 and os.path.exists(f"{self.dir}/poison"):
                mid = count // 2
                block = groups[0][mid * self.blocks_per_chunk]
                self.tensors[self.page[0]][block].bitwise_not_()
                poisoned = [self.page[0], mid]
            parts, layout = [], []
            runs = block_runs(groups[0])
            for i in self.page:
                t = self.tensors[i]
                x = torch.cat([t[s:e] for s, e in runs]).reshape(count, -1)
                parts.append(digest_rows(x, self.weights))
                layout.append(["page", i, count])
            for g, members in self.images.items():
                units = [b for b in groups[g] if b >= 0] if g < len(groups) else []
                for unit in units:  # one, at the final chunk
                    x = torch.cat([self.tensors[i][unit].reshape(-1) for i in members])
                    parts.append(digest_rows(x.reshape(1, -1), self.weights))
                    layout.append(["image", g, 1])
            if poisoned is not None:
                # Undone once copied into the digest: inverted FP8 KV is NaN, and
                # the request decodes on it next (a NaN MoE route can fault).
                self.tensors[self.page[0]][block].bitwise_not_()
            event = torch.cuda.Event()
            event.record()
            meta = {
                "op": op,
                "operation": operation,
                "start": start,
                "end": end,
                "keys": chunk_keys(token_list(req.token_ids), start, end, self.chunk),
                "layout": layout,
                "poisoned": poisoned,
            }
            self.pending.append((event, torch.cat(parts), meta))
        except Exception as exc:  # a debug aid must not stop serving
            logger.exception("kvcheck: %s %s not digested", op, operation)
            self._write({"op": "error", "what": f"{op} {operation}: {exc!r}"})

    def flush(self) -> None:
        """Write the digests the compute stream has reached; never waits on it."""
        waiting = []
        for event, digests, meta in self.pending:
            if not event.query():
                waiting.append((event, digests, meta))
                continue
            with torch.cuda.stream(self.stream):
                self.stream.wait_event(event)
                values = digests.cpu().tolist()
            page, image, row = {}, {}, 0
            for kind, key, rows in meta.pop("layout"):
                cells = [
                    f"{a & _MASK:016x}{b & _MASK:016x}"
                    for a, b in values[row : row + rows]
                ]
                row += rows
                if kind == "page":
                    page[str(key)] = cells
                else:
                    image[str(key)] = cells[0]
            meta.update(page=page, image=image)
            self._write(meta)
        self.pending = waiting


_last_drop_check = 0.0


def maybe_drop_hbm(block_manager: Any) -> None:
    """Drop the HBM prefix index once ``<dir>/drop_hbm`` appears (scheduler)."""
    global _last_drop_check
    root = envs.ATOM_LMCACHE_KVCHECK_DIR
    now = time.monotonic()
    if not root or block_manager is None or now - _last_drop_check < 0.5:
        return
    _last_drop_check = now
    trigger = os.path.join(root, "drop_hbm")
    if os.path.exists(trigger):
        block_manager.clear_cache()
        os.replace(trigger, trigger + ".done")
        logger.warning("kvcheck: HBM prefix cache dropped (%s)", trigger)

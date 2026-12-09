# SPDX-License-Identifier: MIT
"""Kimi-K3's shared-expert BF16 weights all-gathered on SDMA copy engines
(ATOM_KIMI_K3_SHARED_ROWS_SDMA), for `KimiSparseMoeBlock._shared_on_rows`.

One gather per device, shared by every MoE layer and built (a collective) on
the first step that takes it. Its same-layout hipIpc arena (AITER `SdmaComm`)
holds on every rank

  gate_up [tp][2 I/tp, H]  slot r: rank r's gate_up shard ([gate_r; up_r])
  down_t  [tp][I/tp, H]    slot r: rank r's down_proj shard, transposed

so ``gate_up.view(-1, H)`` is ``all_gather(gate_up, 0)`` and
``down_t.view(-1, H)`` is ``all_gather(down_proj, -1).t()``: exact copies.

`start` copies this rank's shards into its own slots and posts SDMA puts of
them to the same slots of every peer (the copy engines move them, no CU), on
a stream of its own after the work queued so far; `finish` joins that stream
and waits on the device for every peer's puts. One layer is in flight at
a time (one bank). Reuse is safe when a rank starts the next layer only after a
collective that every rank enters after its last `finish` and its last read of
the slots (the caller starts layer L + 1 after layer L's routed
reduce-scatter, which follows both on every rank): then no peer's puts land in
a slot a rank still reads, and no rank rewrites its own slot while its puts
of layer L are in flight. Eager only (the signal targets are host state).
"""

import logging

import torch

logger = logging.getLogger("atom")

# finishes between two (async) reads of the sticky wait-timeout bit
CHECK_EVERY = 64
# largest SDMA put (MORI's copy packets; AITER's sdma_rs stays below it too)
MAX_PIECE = 4 << 20


class _SdmaTransport:
    """AITER's MORI SDMA communicator and arena; the puts kernel of
    `sdma_weight_gather_kernels` and AITER sdma_rs's wait kernel."""

    def __init__(self, group, regions: dict[str, int], device):
        from aiter.ops.communication import SdmaComm
        from aiter.ops.flydsl.kernels.mega_moe_tp.sdma_rs import NPUT, NQ

        self.tp, self.rank, self.nput = group.world_size, group.rank_in_group, NPUT
        self.sd = SdmaComm(group=group.cpu_group, num_queues=NQ, device=device)
        for name, nbytes in regions.items():
            self.sd.reserve(name, nbytes)
        self.sd.commit()
        self.err = torch.zeros(1, dtype=torch.int32, device=self.sd.device)
        self.peers = [int(b) for b in self.sd.arena.base_ptrs] + [0] * (8 - self.tp)
        self.stream = torch.cuda.Stream(device=self.sd.device)

    def side(self):
        """Context: the gather's stream, after the current stream's queued work."""
        self.stream.wait_stream(torch.cuda.current_stream())
        return torch.cuda.stream(self.stream)

    def join(self) -> None:
        torch.cuda.current_stream().wait_stream(self.stream)

    def view(self, name, shape):
        return self.sd.view(name, shape, torch.bfloat16)

    def post(self, name: str, slot_bytes: int) -> int:
        """Puts of this rank's slot of region `name` to every peer; returns
        the puts each peer receives (the same on every rank)."""
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from atom.model_ops.kimi_k3.sdma_weight_gather_kernels import (
            compile_gather_puts,
        )

        piece = -(-slot_bytes // self.nput)
        piece = -(-piece // 256) * 256
        if piece > MAX_PIECE:
            raise ValueError(f"shared weight gather: {slot_bytes} B slots")
        _run_compiled(
            compile_gather_puts(self.tp),
            self.sd.dev_comm.ptr,
            *self.peers,
            self.sd.base,
            self.sd.offset(name) + self.rank * slot_bytes,
            slot_bytes,
            piece,
            self.rank,
            torch.cuda.current_stream(),
        )
        return -(-slot_bytes // piece)

    def wait(self, sent: int) -> None:
        """Until every peer's puts reach `sent` (device side, current stream)."""
        from aiter.ops.flydsl.kernels.mega_moe_tp.sdma_rs import _compile_wait
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        _run_compiled(
            _compile_wait(self.tp),
            self.sd.dev_comm.ptr,
            ((sent + 2**31) % 2**32) - 2**31,
            self.rank,
            self.err.data_ptr(),
            torch.cuda.current_stream(),
        )

    def close(self) -> None:
        self.sd.close()


class SharedWeightGather:
    """See the module docstring. `transport` owns the arena (`view`), the
    puts (`post`) and their stream (`side`, `join`), the wait (`wait`) and the
    sticky timeout bit (`err`)."""

    def __init__(self, transport, tp: int, rank: int, gate_up_shape, down_shape):
        rows, hidden = gate_up_shape
        assert down_shape == (hidden, rows // 2), (gate_up_shape, down_shape)
        self.transport, self.tp, self.rank, self.hidden = transport, tp, rank, hidden
        self.gate_up = transport.view("gate_up", (tp, rows, hidden))
        self.down_t = transport.view("down_t", (tp, rows // 2, hidden))
        self.slot_bytes = {
            "gate_up": rows * hidden * 2,
            "down_t": rows // 2 * hidden * 2,
        }
        self.sent = 0  # puts each peer has posted to this rank (same on every rank)
        self.pending = None  # the owner of the layer in flight
        self.finishes = 0
        self._err_host = self._err_copied = None

    @staticmethod
    def regions(tp: int, gate_up_shape) -> dict[str, int]:
        rows, hidden = gate_up_shape
        return {
            "gate_up": tp * rows * hidden * 2,
            "down_t": tp * rows // 2 * hidden * 2,
        }

    def start(self, owner, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        """Gather `owner`'s shards (its `gate_up` [2 I/tp, H] and `down_proj`
        [H, I/tp] weights). A start of the owner in flight is a no-op; one of
        another owner first drains that (a start nobody finished)."""
        if self.pending is owner:
            return
        assert gate_up.shape == self.gate_up.shape[1:], gate_up.shape
        if self.pending is not None:
            _log_drained()
            self.transport.join()
            self.transport.wait(self.sent)
        # Off the current stream: the copies and the puts kernel overlap the
        # attention; the slot is next read after `finish` joins.
        with self.transport.side():
            self.gate_up[self.rank].copy_(gate_up)
            self.down_t[self.rank].copy_(down.t())
            for name, nbytes in self.slot_bytes.items():
                self.sent += self.transport.post(name, nbytes)
        self.pending = owner

    def finish(self, owner, gate_up: torch.Tensor, down: torch.Tensor):
        """`owner`'s whole (gate_up [2 I, H], down_proj transposed [I, H]),
        rank-ordered; started here unless `start` already posted it."""
        self.start(owner, gate_up, down)
        self.pending = None
        self.transport.join()
        self.transport.wait(self.sent)
        self.finishes += 1
        if self.finishes % CHECK_EVERY == 1:
            self._check_async()
        return self.gate_up.view(-1, self.hidden), self.down_t.view(-1, self.hidden)

    def _check_async(self) -> None:
        """Raise if an earlier wait timed out, without a host sync: the sticky
        bit is copied to pinned memory and read at a later check."""
        if self._err_copied is not None and self._err_copied.query():
            if int(self._err_host[0]):
                raise RuntimeError(
                    "Kimi-K3 shared rows: an SDMA weight-gather wait timed out; "
                    "the output of a recent step is invalid"
                )
            self._err_copied = None
        if self._err_copied is None:
            if self._err_host is None:
                self._err_host = _pinned_int32()
            self._err_host.copy_(self.transport.err, non_blocking=True)
            self._err_copied = torch.cuda.Event()
            self._err_copied.record()

    def close(self) -> None:
        self.transport.close()


def _pinned_int32() -> torch.Tensor:
    return torch.zeros(1, dtype=torch.int32).pin_memory()


_GATHERS: dict = {}


def _log_drained():
    logger.warning(
        "Kimi-K3 shared rows: a prefetched SDMA weight gather was not used; "
        "drained it"
    )


def get(group, gate_up: torch.Tensor, down: torch.Tensor) -> SharedWeightGather:
    """The device's gather, built on first use: a collective over `group` (the
    TP group) that every rank reaches on the same step and layer. Its first
    transfer is checked against AITER's all-gather of the same weights."""
    key = gate_up.device
    gather = _GATHERS.get(key)
    if gather is None:
        shape = tuple(gate_up.shape)
        transport = _SdmaTransport(
            group, SharedWeightGather.regions(group.world_size, shape), gate_up.device
        )
        gather = SharedWeightGather(
            transport, group.world_size, group.rank_in_group, shape, tuple(down.shape)
        )
        _check_first(gather, group, gate_up, down)
        _GATHERS[key] = gather
        logger.info(
            "Kimi-K3 shared rows: shared-expert weights gathered on SDMA "
            "(%d MiB arena)",
            sum(gather.slot_bytes.values()) * gather.tp >> 20,
        )
    return gather


def _check_first(gather, group, gate_up, down) -> None:
    """One gather against AITER's all-gather (exact: both are copies); every
    rank raises if any rank differs."""
    import torch.distributed as dist

    comm = group.device_communicator
    got_gate_up, got_down_t = gather.finish(object(), gate_up, down)
    # both gathers on every rank before any comparison: the same collectives
    want_gate_up, want_down = comm.all_gather(gate_up, 0), comm.all_gather(down, -1)
    same = torch.equal(got_gate_up, want_gate_up) and torch.equal(
        got_down_t, want_down.t()
    )
    results: list = [None] * group.world_size
    dist.all_gather_object(results, same, group=group.cpu_group)
    if not all(results):
        bad = [r for r, ok in enumerate(results) if not ok]
        raise RuntimeError(
            f"ATOM_KIMI_K3_SHARED_ROWS_SDMA: the SDMA weight gather differs from "
            f"the all-gather on ranks {bad}"
        )


def close_all() -> None:
    """Collective over the TP group: free the gathers' queues and arenas."""
    for gather in _GATHERS.values():
        gather.close()
    _GATHERS.clear()

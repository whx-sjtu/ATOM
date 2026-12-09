# SPDX-License-Identifier: MIT
"""TP row sharding shared by residual and model-tail paths."""

import logging
from collections.abc import Callable

import torch
from aiter.dist.parallel_state import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    get_tp_group,
)
from torch import nn

from atom.utils import envs


def _pad_rows(x: torch.Tensor, missing: int) -> torch.Tensor:
    """`x` with `missing` zero rows appended on dim 0, for any rank.

    Under ``ATOM_ROW_SHARD_PAD_IN_PLACE`` only the appended rows are zeroed,
    and the rows of a `SequenceParallel.padded_rows` buffer are that buffer."""
    if not missing:
        return x
    if not envs.ATOM_ROW_SHARD_PAD_IN_PLACE:
        return nn.functional.pad(x, (0, 0) * (x.dim() - 1) + (0, missing))
    padded = getattr(x, "_padded_rows_of", None)
    if padded is not None and padded.shape[0] == x.shape[0] + missing:
        return padded
    out = x.new_empty((x.shape[0] + missing, *x.shape[1:]))
    out[: x.shape[0]].copy_(x)
    out[x.shape[0] :].zero_()
    return out


# The custom kernels' input pool as a tensor, by its address (`SequenceParallel._pool`).
_POOL_VIEWS: dict[int, torch.Tensor] = {}


class _SideStream:
    """A priority -1 stream whose work starts after what the current stream
    has queued so far."""

    def __init__(self, stream: "torch.cuda.Stream | None" = None) -> None:
        self.stream = torch.cuda.Stream(priority=-1) if stream is None else stream

    def run(self, fn: Callable[[], None], *uses: torch.Tensor) -> Callable[[], None]:
        """Queue `fn` here; `uses` are current-stream tensors it reads. The
        returned callable makes the then-current stream wait for `fn`, and
        only then lets go of `uses`: their blocks go back to the current
        stream's pool after that wait, so later work there can reuse them at
        once. (`record_stream` would hold each block until the side event is
        seen complete; with the host layers ahead of the GPU that keeps one
        `[T, H]` block per layer pending and grows the allocator's cache by
        GBs on the first long prefill steps.) Call it before dropping them."""
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            fn()
            done = torch.cuda.Event()
            done.record()
        held = list(uses)

        def wait() -> None:
            torch.cuda.current_stream().wait_event(done)
            held.clear()

        return wait


_SIDE: list = []


def _side_comm():
    """The side reduce's pynccl communicator and its side stream.

    By default the TP group's own pynccl communicator: NCCL runs the
    operations of one communicator in issue order whatever their streams, and
    the side reduce is issued before the routed one that follows it, so the
    order costs nothing and no second set of RCCL buffers is allocated.
    ATOM_KIMI_K3_ROW_SHARD_SIDE_RS_OWN_COMM=1 builds a second communicator
    over the TP group instead (first use, which every TP rank reaches on the
    same step, as `tbo_get_ubatch_tp_comm` does); its RCCL buffers come out
    of the KV budget (2-3 GB per rank in the 11-25 serving run)."""
    if not _SIDE:
        tp = get_tp_group()
        if envs.ATOM_KIMI_K3_ROW_SHARD_SIDE_RS_OWN_COMM:
            from aiter.dist.device_communicators.communicator_pynccl import (
                PyNcclCommunicator,
            )

            nccl = PyNcclCommunicator(group=tp.cpu_group, device=tp.device)
        else:
            nccl = tp.device_communicator.pynccl_comm
            if nccl is None or nccl.disabled:
                raise RuntimeError(
                    "ATOM_KIMI_K3_ROW_SHARD_SIDE_RS needs the TP group's pynccl "
                    "communicator"
                )
        logging.getLogger("atom").info(
            "Side reduce-scatter: %s",
            "a second pynccl communicator over the TP group"
            if envs.ATOM_KIMI_K3_ROW_SHARD_SIDE_RS_OWN_COMM
            else "the TP group's pynccl communicator",
        )
        _SIDE.append((nccl, _SideStream()))
    return _SIDE[0]


_SIDE_ON: dict = {}


def _side_on(stream: torch.cuda.Stream) -> _SideStream:
    """A `_SideStream` over an existing stream (one per stream). Reusing a
    stream that already has a HW queue saves the scratch ROCr backs a new
    queue with when RCCL's first kernel runs there (360 MiB per GPU on MI355X
    for a new priority -1 stream, PF-IRIS mb3)."""
    side = _SIDE_ON.get(stream)
    if side is None:
        side = _SIDE_ON[stream] = _SideStream(stream)
    return side


class SequenceParallel:
    """Shard rows across TP ranks, gather rows, or scatter partial sums.

    Pad to a multiple of the TP size and drop padded rows on gather.
    Per-token work runs locally; consumers needing every row gather first.
    ``custom`` runs both collectives on AITER's custom kernels where they fit
    and on pynccl elsewhere, either of which a graph can capture, instead of
    on RCCL through torch.distributed. With ``custom``, reduce-scatter inputs
    above ``pynccl_rs_bytes`` (0: none) go straight to pynccl, and
    ``group_rs`` lets `scatter_pair` issue two reduce-scatters as one NCCL
    group. ``side_rs`` (eager only) lets `scatter_side` reduce on a side
    stream. ``staged_io`` (eager only) lets a producer write into the custom
    kernels' input pool (`staged`, `staged_rows`), which `gather` and
    `scatter` then read in place.
    """

    def __init__(
        self,
        num_tokens: int,
        tp_size: int,
        tp_rank: int,
        custom: bool = False,
        pynccl_rs_bytes: int = 0,
        group_rs: bool = False,
        side_rs: bool = False,
        staged_io: bool = False,
    ) -> None:
        self.num_tokens = num_tokens
        self.tp_size = tp_size
        self.chunk = -(-num_tokens // tp_size)
        self.pad = self.chunk * tp_size - num_tokens
        self.start = tp_rank * self.chunk
        self.group = get_tp_group()
        self.custom = custom
        self.pynccl_rs_bytes = pynccl_rs_bytes if custom else 0
        self.group_rs = group_rs and custom
        self.side_rs = side_rs and custom
        self.staged_io = staged_io and custom

    def shard(self, x: torch.Tensor) -> torch.Tensor:
        """Replicated `[T, ...]` -> this rank's rows (a view unless padded).

        Only the local rows are padded, never the whole replicated tensor."""
        rows = x[self.start : self.start + self.chunk]
        return _pad_rows(rows, self.chunk - rows.shape[0])

    def owned(self, x: torch.Tensor) -> torch.Tensor:
        """`[T, ...]` -> this rank's real rows, as a view; empty past T."""
        return x[self.start : self.start + self.chunk]

    def gather(self, x: torch.Tensor) -> torch.Tensor:
        """This rank's rows -> all `[T, ...]` rows."""
        ca = self._staged_comm(x)
        if ca is not None and ca.should_custom_ag(x):
            out = ca.all_gather_reg(x, dim=0)
            return out[: self.num_tokens] if self.pad else out
        if self.custom:
            out = self.group.device_communicator.all_gather(x.contiguous(), 0)
        else:
            out = self.group.all_gather(x.contiguous(), use_custom=False, dim=0)
        return out[: self.num_tokens] if self.pad else out

    def scatter(self, x: torch.Tensor) -> torch.Tensor:
        """Per-rank partial sums over all `[T, ...]` rows -> summed local rows."""
        return self._scatter_padded(_pad_rows(x.contiguous(), self.pad))

    def scatter_pair(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`scatter(a), scatter(b)`; under ``group_rs``, when `b` runs on
        pynccl, both as one NCCL group (so `a` runs on pynccl too)."""
        a, b = (_pad_rows(x.contiguous(), self.pad) for x in (a, b))
        if self.group_rs and self._on_pynccl(b):
            out_a, out_b = self._pynccl_scatter(a, b)
            return out_a, out_b
        return self._scatter_padded(a), self._scatter_padded(b)

    def scatter_side(
        self, x: torch.Tensor, stream: "torch.cuda.Stream | None" = None
    ) -> Callable[[], torch.Tensor]:
        """`scatter(x)` on pynccl (`_side_comm`), on a side stream, after the
        work queued so far. Returns a callable that makes the current stream
        wait for the reduce and returns its rows; it holds the input until
        then, so call it before the input's memory may be reused. One side
        reduce at a time: the side stream runs them in issue order. `stream`:
        run on that existing stream instead of the private priority -1 one."""
        x = _pad_rows(x.contiguous(), self.pad)
        nccl, side = _side_comm()
        if stream is not None:
            side = _side_on(stream)
        out = x.new_empty((x.shape[0] // self.tp_size, *x.shape[1:]))
        wait = side.run(lambda: nccl.reduce_scatter(out, x), x)

        def rows() -> torch.Tensor:
            wait()
            return out

        return rows

    def _scatter_padded(self, x: torch.Tensor) -> torch.Tensor:
        if self.pynccl_rs_bytes and self._on_pynccl(x):
            return self._pynccl_scatter(x)[0]
        ca = self._staged_comm(x)
        if ca is not None and self._custom_rs_takes(ca, x):
            out = x.new_empty((x.shape[0] // self.tp_size, *x.shape[1:]))
            ca.reduce_scatter(x, out, 0, registered=True)
            return out
        return self.group.reduce_scatter_tensor(x, use_custom=self.custom, dim=0)

    def _pool(self):
        """``(communicator, input pool as a uint8 tensor)`` of the TP group's
        AITER custom kernels where `staged` may use them, else None."""
        if not self.staged_io or torch.cuda.is_current_stream_capturing():
            return None
        ca = self.group.device_communicator.ca_comm
        if ca is None or ca.disabled or not ca.has_old_arch_fused_kernels:
            return None
        pool = ca._pool["input"]
        view = _POOL_VIEWS.get(pool.data_ptr)
        if view is None:
            from atom.mono.runtime.uncached import DeviceBytes

            device = torch.device("cuda", torch.cuda.current_device())
            view = torch.as_tensor(
                DeviceBytes(pool.data_ptr, pool.max_size), device=device
            )
            _POOL_VIEWS[pool.data_ptr] = view
        return ca, view

    def staged(self, shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor | None:
        """An uninitialized contiguous `shape` tensor at the start of the TP
        group's custom input pool, for a producer whose output the very next
        `gather` / `scatter` takes, with no other custom collective queued in
        between (the pool holds one input at a time). That collective then
        reads it in place: the same kernel without its copy into the pool.
        None (allocate as usual) unless ``staged_io``, eager, and it fits."""
        found = self._pool()
        if found is None:
            return None
        _, view = found
        nbytes = torch.Size(shape).numel() * dtype.itemsize
        if nbytes > view.numel():
            return None
        return view[:nbytes].view(dtype).view(shape)

    def staged_rows(self, like: torch.Tensor) -> torch.Tensor | None:
        """`padded_rows` in the custom input pool (`staged`): the `[T, ...]`
        rows of a `[T + pad, *like.shape[1:]]` pool tensor whose pad rows are
        zero, for a producer whose partials `scatter` reduces next, or None
        where `scatter` would not take them on the custom kernel in place."""
        if self.pad and not envs.ATOM_ROW_SHARD_PAD_IN_PLACE:
            return None
        buffer = self.staged((self.num_tokens + self.pad, *like.shape[1:]), like.dtype)
        if buffer is None or not self._custom_rs_takes(
            self._staged_comm(buffer), buffer
        ):
            return None
        if not self.pad:
            return buffer
        buffer[self.num_tokens :].zero_()
        rows = buffer[: self.num_tokens]
        rows._padded_rows_of = buffer
        return rows

    def _custom_rs_takes(self, ca, x: torch.Tensor) -> bool:
        """Whether `scatter` reduces `x` on the custom kernel, not on pynccl."""
        return not self._on_pynccl(x) and ca.should_custom_rs(x, 0)

    def _staged_comm(self, x: torch.Tensor):
        """The custom communicator when `x` is a `staged` tensor, else None."""
        found = self._pool()
        if found is None:
            return None
        ca, view = found
        if x.data_ptr() != view.data_ptr() or not x.is_contiguous():
            return None
        return ca

    def _on_pynccl(self, x: torch.Tensor) -> bool:
        """Whether reducing `x` belongs on pynccl: above ``pynccl_rs_bytes``,
        or where AITER's custom kernel would hand it to pynccl itself."""
        comm = self.group.device_communicator
        if comm.pynccl_comm is None or comm.pynccl_comm.disabled:
            return False
        if self.pynccl_rs_bytes and x.nbytes > self.pynccl_rs_bytes:
            return True
        ca = comm.ca_comm
        return ca is None or ca.disabled or not ca.should_custom_rs(x, 0)

    def _pynccl_scatter(self, *xs: torch.Tensor) -> list[torch.Tensor]:
        """Reduce-scatter each padded input on pynccl, as one group if several."""
        nccl = self.group.device_communicator.pynccl_comm
        outs = [x.new_empty((x.shape[0] // self.tp_size, *x.shape[1:])) for x in xs]
        if len(xs) == 1:
            nccl.reduce_scatter(outs[0], xs[0])
            return outs
        nccl.group_start()
        try:
            for out, x in zip(outs, xs):
                nccl.reduce_scatter(out, x)
        finally:
            nccl.group_end()
        return outs

    @classmethod
    def maybe(cls, num_tokens: int) -> "SequenceParallel | None":
        """Sharding for a forward of `num_tokens`, or None to stay replicated:
        no TP, below `ATOM_QWEN4_EXP_SP_MIN_TOKENS`, or under graph capture.
        The target model adds its own fused-quant floor
        (`Qwen4ExpModel._sequence_parallel`); the MTP drafter, whose unfused
        hyper-connections never quantize, uses this gate as is."""
        min_tokens = envs.ATOM_QWEN4_EXP_SP_MIN_TOKENS
        if (
            min_tokens <= 0
            or num_tokens < min_tokens
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        tp_size = get_tensor_model_parallel_world_size()
        if tp_size == 1:
            return None
        return cls(num_tokens, tp_size, get_tensor_model_parallel_rank())

    def padded_rows(self, like: torch.Tensor) -> torch.Tensor | None:
        """Under ``ATOM_ROW_SHARD_PAD_IN_PLACE``, on a step with pad rows, an
        uninitialized `[T, *like.shape[1:]]` tensor for a producer to write the
        partials `scatter` reduces into: the leading rows of a buffer whose pad
        rows are zero, which `scatter` reduces without copying. Otherwise None.
        """
        if not self.pad or not envs.ATOM_ROW_SHARD_PAD_IN_PLACE:
            return None
        buffer = like.new_empty((self.num_tokens + self.pad, *like.shape[1:]))
        buffer[self.num_tokens :].zero_()
        rows = buffer[: self.num_tokens]
        rows._padded_rows_of = buffer
        return rows

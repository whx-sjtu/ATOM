"""Per-engine-step timing log (ATOM_STEP_TIMING_LOG=1, off by default).

One CSV row per engine step that ran a forward, from DP rank 0's EngineCore,
to ATOM_STEP_TIMING_PATH or, unset, ``atom_step_timing-<pid>.log`` beside the
file this process's stdout goes to (the server log), else in the temp dir.
``tools/step_timing_summary.py`` summarizes it.

Columns:
  t           time.monotonic() at the step's end, s (the first line, a
              ``#`` comment, pairs time.time() with time.monotonic())
  kind        decode | prefill | mixed (both in one forward) | dummy
  dec_seqs    decode sequences;  dec_rows  their rows (tokens, drafts included)
  pre_seqs    prefill sequences; pre_tokens their new (computed) tokens
  partial     prefill chunks that are not their sequence's last
  ms          the step: schedule() through postprocess, host wall clock
  fwd_ms      its forward call (nothing here syncs the device). With deferred
              output (`defers_output`: on unless PP or a recurrent-state P/D
              producer) the call returns once the PREVIOUS step's ids reach
              the host, so on a GPU-bound loop a row mostly times the previous
              step's GPU work: a prefill's lands largely in the next row.
  save        LMCache saves this step dispatched (KV requests + state stores)
  load        LMCache loads this step dispatched (KV requests + state loads)
  ckpt        HBM state checkpoints the step writes (stores before the
              forward + midstep positions in it)

Rows are buffered and flushed at most once a second, so the engine loop does
no per-step I/O; a killed process loses at most the last second.
"""

from __future__ import annotations

import atexit
import os
import tempfile
import time

from atom.utils import envs

HEADER = "t,kind,dec_seqs,dec_rows,pre_seqs,pre_tokens,partial,ms,fwd_ms,save,load,ckpt"
FLUSH_S = 1.0


def _default_path() -> str:
    """Beside the file stdout is redirected to (the server log), else tmp."""
    name = f"atom_step_timing-{os.getpid()}.log"
    try:
        out = os.path.realpath("/proc/self/fd/1")
        if os.path.isfile(out):
            return os.path.join(os.path.dirname(out), name)
    except OSError:
        pass
    return os.path.join(tempfile.gettempdir(), name)


def _connector_counts(meta) -> tuple[int, int]:
    """(saves, loads) in a step's KV connector metadata; (0, 0) without one."""
    if meta is None:
        return 0, 0
    reqs = getattr(meta, "requests", None) or ()
    saves = sum(1 for r in reqs if getattr(r, "save_spec", None) is not None)
    loads = sum(1 for r in reqs if getattr(r, "load_spec", None) is not None)
    saves += len(getattr(meta, "state_stores", None) or ())
    loads += len(getattr(meta, "state_loads", None) or ())
    return saves, loads


class StepTimingLog:
    __slots__ = ("_f", "_next_flush")

    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        # open for the process lifetime; closed at exit
        self._f = open(path, "a", buffering=1 << 16)  # noqa: SIM115
        self._f.write(f"# wall_s={time.time():.6f} mono_s={time.monotonic():.6f}\n")
        self._f.write(HEADER + "\n")
        self._f.flush()
        self._next_flush = 0.0
        atexit.register(self._f.close)

    @classmethod
    def from_env(cls, dp_rank: int) -> StepTimingLog | None:
        if not envs.ATOM_STEP_TIMING_LOG or dp_rank != 0:
            return None
        return cls(envs.ATOM_STEP_TIMING_PATH or _default_path())

    def record(self, t0: float, t_fwd0: float, t_fwd1: float, batch) -> None:
        """Log one step: it started at `t0`, its forward ran [t_fwd0, t_fwd1]
        (all time.monotonic()), and it ends now."""
        t1 = time.monotonic()
        dec, pre = batch.total_seqs_num_decode, batch.total_seqs_num_prefill
        if batch.is_dummy_run:
            kind, pre = "dummy", 0
        elif pre:
            kind = "mixed" if dec else "prefill"
        else:
            kind = "decode"
        partial = pre - batch.final_prefill_requests() if pre else 0
        saves, loads = _connector_counts(batch.connector_meta_output)
        ops = batch.state_maintenance_ops
        ckpt = len(ops.checkpoint_stores) + sum(map(len, batch.state_save_all))
        self._f.write(
            f"{t1:.6f},{kind},{dec},{batch.total_tokens_num_decode},{pre},"
            f"{batch.total_tokens_num_prefill},{partial},{(t1 - t0) * 1e3:.3f},"
            f"{(t_fwd1 - t_fwd0) * 1e3:.3f},{saves},{loads},{ckpt}\n"
        )
        if t1 >= self._next_flush:
            self._f.flush()
            self._next_flush = t1 + FLUSH_S


class PrefillProfileWindows:
    """ATOM_PROFILE_SMALL_PREFILL's trigger (`envs.py`): a few torch-profiler
    windows of a served run, each around one small prefill forward. Opened by
    the engine core between steps, so every TP rank starts and stops at the
    same step boundary."""

    GAP_S = 60.0

    def __init__(self, spec: str):
        after_s, max_tok, count, tail = spec.split(":")
        self.after_s, self.max_tok = float(after_s), int(max_tok)
        self.left, self.tail = int(count), int(tail)
        self.t_first = None  # first forward
        self.t_next = 0.0  # earliest next window
        self.steps_left = -1  # >= 0 while a window is open

    @classmethod
    def from_env(cls, dp_rank: int) -> PrefillProfileWindows | None:
        spec = envs.ATOM_PROFILE_SMALL_PREFILL
        if not spec or dp_rank != 0 or envs.ATOM_TORCH_PROFILER_DIR is None:
            return None
        return cls(spec)

    def before_forward(self, batch, runner_mgr) -> None:
        now = time.monotonic()
        if self.t_first is None:
            self.t_first = now
        if self.steps_left >= 0 or self.left <= 0 or now < self.t_next:
            return
        tok = batch.total_tokens_num_prefill
        if now - self.t_first < self.after_s or not 0 < tok <= self.max_tok:
            return
        runner_mgr.call_func("start_profiler", wait_out=True)
        self.steps_left = self.tail
        self.left -= 1

    def after_step(self, runner_mgr) -> None:
        if self.steps_left < 0:
            return
        if self.steps_left == 0:
            runner_mgr.call_func("stop_profiler", wait_out=True)
            self.t_next = time.monotonic() + self.GAP_S
        self.steps_left -= 1

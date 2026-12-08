"""ATOM_STEP_TIMING_LOG: the per-step writer and tools/step_timing_summary.py."""

import sys
from pathlib import Path
from types import SimpleNamespace

from atom.model_engine.state_runtime import StateMaintenanceOps
from atom.model_engine.step_timing_log import StepTimingLog

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import step_timing_summary as S


def _batch(dec=0, pre=0, pre_tokens=0, finals=0, meta=None, ckpt=()):
    return SimpleNamespace(
        is_dummy_run=False,
        total_seqs_num_decode=dec,
        total_tokens_num_decode=dec * 6,
        total_seqs_num_prefill=pre,
        total_tokens_num_prefill=pre_tokens,
        final_prefill_requests=lambda: finals,
        connector_meta_output=meta,
        state_maintenance_ops=StateMaintenanceOps(checkpoint_stores=tuple(ckpt)),
        state_save_all=[],
    )


def test_off_by_default_and_rank0_only(monkeypatch, tmp_path):
    monkeypatch.delenv("ATOM_STEP_TIMING_LOG", raising=False)
    assert StepTimingLog.from_env(0) is None
    monkeypatch.setenv("ATOM_STEP_TIMING_LOG", "1")
    monkeypatch.setenv("ATOM_STEP_TIMING_PATH", str(tmp_path / "s.log"))
    assert StepTimingLog.from_env(1) is None
    assert StepTimingLog.from_env(0) is not None


def test_rows_round_trip(tmp_path):
    path = tmp_path / "sub" / "steps.log"
    log = StepTimingLog(str(path))
    save = SimpleNamespace(save_spec=object(), load_spec=None)
    load = SimpleNamespace(save_spec=None, load_spec=object())
    meta = SimpleNamespace(
        requests=[save, load, save], state_stores=[1], state_loads=[]
    )
    log.record(0.0, 0.0, 0.0, _batch(pre=2, pre_tokens=16384, finals=1, meta=meta))
    log.record(0.0, 0.0, 0.0, _batch(dec=30, ckpt=("a", "b")))
    log.record(0.0, 0.0, 0.0, _batch(dec=30, pre=1, pre_tokens=900, finals=1))
    log._f.flush()
    rows = S.load(path)
    assert [r["kind"] for r in rows] == ["prefill", "decode", "mixed"]
    p, d, m = rows
    assert (p["pre_seqs"], p["pre_tokens"], p["partial"]) == (2, 16384, 1)
    assert (p["save"], p["load"], p["ckpt"]) == (3, 1, 0)
    assert (d["dec_seqs"], d["dec_rows"], d["partial"], d["ckpt"]) == (30, 180, 0, 2)
    assert m["partial"] == 0
    assert all(r["ms"] > 0 for r in rows)


def _row(t, kind, ms, rows=180, pre_tokens=0, save=0):
    return {
        "t": t, "kind": kind, "dec_seqs": rows / 6, "dec_rows": rows,
        "pre_seqs": 1 if pre_tokens else 0, "pre_tokens": pre_tokens, "partial": 0,
        "ms": ms, "fwd_ms": ms, "save": save, "load": 0, "ckpt": 0, "gap_ms": 1.0,
    }  # fmt: skip


def test_summary_post_prefill_excess():
    rows = [_row(i, "decode", 48.0) for i in range(10)]
    rows += [_row(10, "prefill", 900.0, rows=0, pre_tokens=16384)]
    rows += [_row(11, "decode", 133.0, save=1), _row(12, "decode", 60.0)]
    rows += [_row(13 + i, "decode", 48.0) for i in range(10)]
    s = S.summarize(rows, rows_bucket=32)
    assert s["far_median_ms"] == {160: 48.0}
    assert s["prefill"][16384][0] == 1
    # the prefill row + the next row's gap and ms (deferred output's GPU tail)
    assert s["prefill_with_next"][16384][1] == 900.0 + 1.0 + 133.0
    one, two = s["after_prefill"][1], s["after_prefill"][2]
    assert (one["n"], one["mean_excess_ms"], one["with_save"]) == (1, 85.0, 1)
    assert two["mean_excess_ms"] == 12.0
    assert (one["save_mean_excess_ms"], two["save_mean_excess_ms"]) == (85.0, 0.0)
    assert s["far_save"]["n"] == 0
    assert abs(one["total_excess_s"] - 0.085) < 1e-12
    assert "+1" in S.report(s, 32)

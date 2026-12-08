#!/usr/bin/env python3
"""Summarize an ATOM_STEP_TIMING_LOG file (atom/model_engine/step_timing_log.py).

  step_timing_summary.py <log> [--rows-bucket 32] [--t0 S] [--t1 S]

Prints, over steps whose end lies in [t0, t1] (monotonic seconds, default all):
  1. decode-only step ms by decode-rows bucket;
  2. prefill / mixed step ms by new-token bucket (powers of two), and +next:
     the step through the end of the step after it (deferred output puts most
     of a prefill's GPU time in that next row, see step_timing_log.py), so
     with deferred output read +next as the prefill's cost, +1 below as its
     GPU tail and +2 as the first decode forward after it;
  3. the decode-only steps 1, 2, 3 steps after a step with prefill: their ms
     minus the median ms of the "far" decode steps (3 or more steps from any
     prefill, either side) with the same rows bucket, and how many of them
     dispatched LMCache saves / loads or wrote state checkpoints. The total
     excess (s) is what the prefill window costs beyond its prefill forwards.
     gap_ex: the same for the engine-loop gap before the step (previous end
     to this start: work outside a step, or idle). save_ex: the mean excess of
     those that dispatched a save, and below the table the same for far decode
     steps: what a save costs the step that submits it, apart from a prefill's
     GPU tail (after a non-final chunk, which returns no output, that tail
     lands in +2).
"""

import argparse
import csv
import statistics
import sys
from collections import defaultdict

FAR = 3


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(line for line in f if not line.startswith("#")))
    prev_end = None
    for r in rows:
        for k, v in r.items():
            if k != "kind":
                r[k] = float(v)
        start = r["t"] - r["ms"] / 1e3
        r["gap_ms"] = 0.0 if prev_end is None else (start - prev_end) * 1e3
        prev_end = r["t"]
    return rows


def _stats(xs):
    xs = sorted(xs)
    p90 = xs[min(len(xs) - 1, int(0.9 * len(xs)))]
    return len(xs), statistics.fmean(xs), statistics.median(xs), p90


def summarize(rows, rows_bucket=32):
    """{decode: {bucket: stats}, prefill: {bucket: stats}, after: {k: {...}}}."""
    dec_b = lambda r: int(r["dec_rows"]) // rows_bucket * rows_bucket
    is_pre = [r["kind"] in ("prefill", "mixed") for r in rows]
    # distance to the nearest step with prefill, before and after
    before = [None] * len(rows)
    after = [None] * len(rows)
    last = None
    for i, p in enumerate(is_pre):
        if p:
            last = i
        before[i] = None if last is None else i - last
    last = None
    for i in range(len(rows) - 1, -1, -1):
        if is_pre[i]:
            last = i
        after[i] = None if last is None else last - i

    decode = defaultdict(list)
    far = defaultdict(list)
    far_gap = defaultdict(list)
    for i, r in enumerate(rows):
        if r["kind"] != "decode":
            continue
        decode[dec_b(r)].append(r["ms"])
        if (before[i] is None or before[i] >= FAR) and (
            after[i] is None or after[i] >= FAR
        ):
            far[dec_b(r)].append(r["ms"])
            far_gap[dec_b(r)].append(r["gap_ms"])
    far_med = {b: statistics.median(v) for b, v in far.items()}
    far_gap_med = {b: statistics.median(v) for b, v in far_gap.items()}

    prefill = defaultdict(list)
    with_next = defaultdict(list)
    for i, (r, p) in enumerate(zip(rows, is_pre)):
        if p:
            b = 1 << max(0, int(r["pre_tokens"]) - 1).bit_length()
            prefill[b].append(r["ms"])
            if i + 1 < len(rows):
                nxt = rows[i + 1]
                with_next[b].append(r["ms"] + nxt["gap_ms"] + nxt["ms"])

    def excess(rs):
        ex = [r["ms"] - far_med[dec_b(r)] for r in rs if dec_b(r) in far_med]
        return {
            "n": len(ex),
            "mean_excess_ms": statistics.fmean(ex) if ex else 0.0,
            "total_excess_s": sum(ex) / 1e3,
        }

    post = {}
    for k in range(1, FAR + 1):
        ex, gap_ex, n_save, n_load, n_ckpt, skipped = [], [], 0, 0, 0, 0
        saving = []
        for i, r in enumerate(rows):
            if r["kind"] != "decode" or before[i] != k:
                continue
            ref = far_med.get(dec_b(r))
            if ref is None:
                skipped += 1
                continue
            ex.append(r["ms"] - ref)
            gap_ex.append(r["gap_ms"] - far_gap_med[dec_b(r)])
            n_save += r["save"] > 0
            if r["save"] > 0:
                saving.append(r)
            n_load += r["load"] > 0
            n_ckpt += r["ckpt"] > 0
        post[k] = {
            "n": len(ex),
            "no_ref": skipped,
            "mean_excess_ms": statistics.fmean(ex) if ex else 0.0,
            "median_excess_ms": statistics.median(ex) if ex else 0.0,
            "total_excess_s": sum(ex) / 1e3,
            "mean_gap_excess_ms": statistics.fmean(gap_ex) if gap_ex else 0.0,
            "with_save": n_save,
            "with_load": n_load,
            "with_ckpt": n_ckpt,
            "save_mean_excess_ms": excess(saving)["mean_excess_ms"],
        }
    far_saving = [
        r
        for i, r in enumerate(rows)
        if r["kind"] == "decode"
        and r["save"] > 0
        and (before[i] is None or before[i] >= FAR)
        and (after[i] is None or after[i] >= FAR)
    ]
    return {
        "decode": {b: _stats(v) for b, v in sorted(decode.items())},
        "far_median_ms": dict(sorted(far_med.items())),
        "prefill": {b: _stats(v) for b, v in sorted(prefill.items())},
        "prefill_with_next": {b: _stats(v) for b, v in sorted(with_next.items())},
        "after_prefill": post,
        "far_save": excess(far_saving),
    }


def report(s, rows_bucket):
    out = [
        "decode-only steps by decode rows",
        "  rows        n    mean_ms  p50_ms  p90_ms  far_p50",
    ]
    for b, (n, mean, p50, p90) in s["decode"].items():
        far = s["far_median_ms"].get(b)
        far_s = f"{far:8.2f}" if far is not None else "       -"
        out.append(
            f"  {b:4d}-{b + rows_bucket - 1:<4d} {n:6d} {mean:9.2f} {p50:7.2f} {p90:7.2f} {far_s}"
        )
    out += [
        "",
        "steps with prefill by new tokens",
        "  tokens<=      n    mean_ms  p50_ms  p90_ms  +next_mean  +next_p50",
    ]
    for b, (n, mean, p50, p90) in s["prefill"].items():
        nx = s["prefill_with_next"].get(b)
        nx_s = f"{nx[1]:10.2f} {nx[2]:9.2f}" if nx else "         -         -"
        out.append(f"  {b:8d} {n:6d} {mean:9.2f} {p50:7.2f} {p90:7.2f} {nx_s}")
    out.append(
        "  deferred output: a row mostly times the previous step's GPU work, so"
        " +next is the prefill's cost, +1 below its GPU tail, +2 the first decode"
    )
    out += [
        "",
        f"decode-only steps k after a prefill step, excess over far (>= {FAR}) decode steps, same rows",
        "  k      n  mean_ex_ms  p50_ex_ms  total_ex_s  gap_ex_ms  save  load  ckpt  no_ref  save_ex_ms",
    ]
    for k, p in s["after_prefill"].items():
        out.append(
            f"  +{k} {p['n']:6d} {p['mean_excess_ms']:11.2f} {p['median_excess_ms']:10.2f} "
            f"{p['total_excess_s']:11.2f} {p['mean_gap_excess_ms']:10.2f} {p['with_save']:5d} {p['with_load']:5d} {p['with_ckpt']:5d} "
            f"{p['no_ref']:7d} {p['save_mean_excess_ms']:11.2f}"
        )
    fs = s["far_save"]
    out.append(
        f"  far decode steps that dispatched a save: n {fs['n']}, mean_ex_ms "
        f"{fs['mean_excess_ms']:.2f}, total_ex_s {fs['total_excess_s']:.2f}"
    )
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("log")
    ap.add_argument("--rows-bucket", type=int, default=32)
    ap.add_argument("--t0", type=float, default=float("-inf"))
    ap.add_argument("--t1", type=float, default=float("inf"))
    a = ap.parse_args(argv)
    rows = [r for r in load(a.log) if a.t0 <= r["t"] <= a.t1]
    if not rows:
        sys.exit("no steps in the window")
    print(report(summarize(rows, a.rows_bucket), a.rows_bucket))


if __name__ == "__main__":
    main()

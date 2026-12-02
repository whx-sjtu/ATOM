# K1 at B <= 2: the in_proj weight stream (k31-opt3/K1)

Branch `k31-opt3/K1` = INT11 ATOM `29004b33` + LOWB `9b97a90f` (timeline builds, cherry-picked as
`1b667906e`) + the spread change (`ffb1f8b8a`, `e5ae97fc9`, off) + the whole-line change (off).
Perf-branch note: this file and the env names are for the perf branch, not for upstream as is.

Result: **`ATOM_MONO_K1_W_LINES=1` saves 197 us a bs1 step (8 rows, -2.9 us a layer) and 36 us a bs2 step
(16 rows), bit-identical**, on one MI355X (k1_bench, K7, 68 layers). The 256-CU wave split the plan asked
for is worth at most about 0.7 us a layer more once the loads read whole lines, so it is not built.

## 1. What streams weights at B <= 2, and why only 197 CUs

K1 (`atom/models/kimi_k3/mono/kernels/attention/kda.py`, one launch a KDA layer, 68 a step, 256 CTAs x
512 threads, one CTA a CU). At one token group (8 rows at B1/K7, 16 at B2) the CTAs have three roles:

| CTAs | role | weight bytes / layer / rank |
|---|---|---:|
| 0..55 | AttnRes seam (slice, gate, mix -> x rows, XRDY); polls only, ~8-10 us | 0 |
| 56..252 (197) | in_proj GEMV, 2 row groups of 16 rows (393 groups, 6284 x 7168 bf16) | 90 MB |
| 253..255 | spare: rerun a clamped group, results dropped | (dup) |
| 0..95 / 0..191 | KDA tail tasks after the above, on the same CTAs | small |

Only GEMV CTAs load weights. The seam CTAs cannot: a wave's loads retire in order (vmcnt), so a poll
issued behind weight loads waits for them. Each GEMV wave owns wave-unit w of both row groups (K
chunks w, w+8, .., w+48 of 128 columns); at 8 rows it issues 11 chunks (176 VGPRs) at kernel start,
then x (behind them), then the last 3 chunks under the first group's MFMAs.

## 2. What actually limits the stream (measured, 1 GPU)

LOWB round 8 read the ~19 GB/s a CU as an in-flight limit of the 197 streaming CUs and planned to add
the 59 idle CUs. A probe of the weight stream alone says the access pattern costs more than the CU count.

`run/k1w/bwprobe.hip`: the same 90 MB, the same chunk layout and issue batches, no x and no MFMA,
68 distinct buffers (none in the MALL), span = first CTA start .. last wave's data, median of 340
launches; two passes in opposite order agree within 0.05 us (`run/results/K1W/probe-1202T0417`).

| stream | span | rate |
|---|---:|---:|
| K1 today: 197 CTAs, 16-row slab a load (half of each 128 B line), nontemporal, 11 + 3 | 21.8 us | 4.13 TB/s |
| same, all 14 chunks at once | 21.4 | 4.22 |
| same, cached (no NT): a line's 2nd half from L2 | 17.8 | 5.06 |
| same, whole lines (`gemv.chunk_ops` paired: 8 rows x 128 B a load) | **16.4** | 5.48 |
| 256 CTAs from t=0, half lines NT | 17.9 | 5.04 |
| 256 CTAs, cached | 17.1 | 5.28 |
| 256 CTAs, whole lines | 15.2 | 5.92 |
| seam CTAs join after 8.5 us (time split), half lines NT | 19.7 | 4.58 |
| seam CTAs: 6 waves from t=0, 2 after 8.5 us (wave split), half lines NT | 18.1 | 4.97 |

- The NT half-line loads fetch each line's halves separately: fixing that on the 197 CTAs (-4.0 to -5.4
  us) beats using all 256 CUs with today's loads (-3.9).
- On top of whole lines, 256 CUs from t=0 is -1.2 us (cached: -0.7): the upper bound of the wave split.
- A wave with nothing in flight sees 0.6 us a dependent load while the CU's other waves stream (0.09 us
  idle): no CU-wide head-of-line blocking, so a wave split would not stall the seam's polls. It is not
  needed now, but it is feasible.

## 3. The changes

**Spread (`ATOM_MONO_K1_SPREAD`, off; `ffb1f8b8a`, `e5ae97fc9`)**, the "time split": the last m waves'
share of each GEMV CTA's second row group goes to the 3 spare CTAs (from t=0) and the 56 seam CTAs (after
their seam), returned as unreduced fp32 accumulators (PACC) and summed in wave order. Bit-identical,
but no faster (12-01 run, 8 rows: m=1 +51 us/step, m=2 -6, m=3 +148). The owners' post-x tail is
latency-bound, and the seam CTAs only start at ~9 us. Kept off as measured; see section 4 for spread
on top of whole lines.

**Whole lines (`ATOM_MONO_K1_W_LINES`, off; this commit).** Two key fields, only at one token group:
- `KdaPreBuild.w_cached`: the weight loads without NT, so a line's second half comes from L2.
- `KdaPreBuild.w_paired`: `gemv.chunk_ops(paired=True)`, two 8-row slabs a load (whole lines) and the
  lane ^ 8 swap and select before the MFMAs, as `gemv_groups` already does past one group.
- `kda.w_line_at(rows, on)` picks per width: cached where x is staged in one slab (<= 10 rows; paired
  spills there: 8 rows 113 VGPRs spilled at the start batch of 11 chunks, still 224 B scratch at 9),
  paired where x takes more slabs (11-16 rows; 213 VGPRs, no spill). Cached at 16 rows measured slower.
- A paired build that spills falls back to a slab a load (`runner._lean_k1`).

Numerics: each wave runs the same MFMA chain on the same operand registers (the paired path restores
the slab layout before the MFMAs), the cross-wave sum and the bf16 rounding are unchanged. Only the
cache policy, or which lanes fetch which bytes, changes.

## 4. Saving per step and per stage (measured, 1 GPU)

k1_bench (`run/k1w/k1_bench.py`, from LOWB k1t0): K7 geometry, the 68 KDA layers, production keys
(tail switches on), each arm one HIP graph, 8 windows alternating the arm order (A-B-B-A), 10 replays a
window; median step, difference vs prod per window, MAD-based SE, [min, max] of the 8 window
differences (not a confidence interval). Run `run/results/K1W/k1-1202T0643`.

| rows | arm | K1 us/step | vs prod | per layer |
|---|---|---:|---:|---:|
| 8 (B1) | prod (INT11 key) | 2456.6 | | |
| 8 | cached (W_LINES' choice) | 2259.0 | **-197.4 +- 1.9** [-205.5, -189.9] | -2.90 |
| 8 | paired, start batch 9 (spills; lean build) | 2449.2 | -6.6 +- 2.3 | -0.10 |
| 16 (B2) | prod | 2779.1 | | |
| 16 | paired (W_LINES' choice) | 2744.4 | **-35.7 +- 0.4** [-36.5, -31.9] | -0.52 |
| 16 | cached | 2806.2 | +26.4 +- 0.9 | +0.39 |
| 16 | paired + cached | 2882.3 | +102.9 +- 0.5 | +1.51 |

Per stage, 8 rows (timeline builds, median CTA, us from kernel start):

| point | prod | cached | change |
|---|---:|---:|---:|
| seam x out (mix) | 8.1 | 9.9 | +1.8 (off the critical path) |
| GEMV x in (first batch landed) | 18.7 | 16.1 | -2.6 |
| GEMV done | 24.6 | 21.2 | -3.4 |
| KDA conv / gates / recur / norm | 28.6 / 29.8 / 33.3 / 35.8 | 25.6 / 26.8 / 30.4 / 32.3 | -3.0 to -3.5 |
| end (last CTA) | 36.5 | 33.0 | -3.5 |

The KDA tail keeps its length and starts earlier with the GEMV. At 16 rows the GEMV runs two x slabs
(x staged twice, 8 chunks in flight at start) and is bound by that schedule more than by the loads.

Expected in the served step: K1 is 2.53 ms of the 13.52 ms bs1 step (LOWB round 7), and the single-GPU
bench matched the served K1 within 2%: about **-0.20 ms a bs1 step (-1.5%)** and -0.04 ms a bs2 step.
Plan estimate was -0.30 to -0.45 ms for "K1 + early PROJ poll"; this is the bit-identical part
available without a seam rewrite.

Not measured yet: 1 and 2 rows (plain decode; the switch takes the cached build there too) and spread
on top of whole lines. Both are in run 3 (`run/results/K1W/k1-1202T0739`, queued on node 004 when this
was written). Not timed at all: the other one-group widths the switch changes, cached at 5 / 6 / 7 / 10
rows and paired at 12 / 14 / 15 (K4-K6 at B1-B3). They compile without scratch (below), but their
speed is unmeasured: time them before the switch goes into a K4-K6 point.

## 5. Bit-exactness evidence

- k1_bench `--check` (run k1-1202T0643): from one snapshot of every mutable buffer, each arm runs 3
  eager steps (cursor pattern rotating); core output of each step, final prefix, blocks, conv,
  recurrent state and ReplaySSM record buffers bitwise equal to base (INT11's key) for every arm at 8
  and 16 rows; plus debug taps of one step: every layer's x rows and PROJ rows (the GEMV output, bf16)
  bitwise equal. base#2 reproduces base; all finite (cursor pattern 0/4/8: the 12-01 run's NaNs
  came from the 4/8/12 pattern, and NaN payloads also differ base against base).
- ISA: with the switch off, the 8- and 16-row production builds disassemble identically to INT11's.
- CPU tests: `tests/models/test_kimi_k3_mono_k1_wline.py` (switch off by default, one group only, the
  runner's builds at 1/2/8/16 rows compile without scratch and with the same hand-offs, lean fallback).
  At c5bdecf9 the K1 test set (wline, spread, tail, timeline) is 70 passed
  (`run/results/K1W/cpu-head-1202T0744`; again at b4650fe7 in `review-1202T0752`, ruff and black
  clean on the changed files). The runner's keys with the switch on (production tail switches,
  ReplaySSM off; 1/2/8/16 rows with it in the test) at every one-group width
  of K4-K7 (1, 2, 5, 6, 7, 8, 10 cached; 12, 14, 15, 16 paired) compile with no scratch and no spill
  (`review-1202T0752/widths.jsonl`).
- Provenance: run k1-1202T0643 ran the pre-amend tree bb5bcc9c, which also had a `w_half` knob (the
  second group's start batch, default 4). c5bdecf9 drops the knob at 4. The arms the switch picks
  (`wc` at 8 rows, `wp` at 16) were `w_half` = 4 builds with the same symbols and resources
  (243 / 213 VGPRs, no scratch) as c5bdecf9's, so their times stand. Run 3 measures c5bdecf9 itself.

## 6. What remains

1. TP8 full-model check (queue, 8 GPUs; not run here): stepbench K7 B1/B2 at 64K, pos mode,
   switch off/on on this tree. Specs: `run/points/sb-k1w-off.spec`, `sb-k1w.spec` (queue them as
   off on on off; both dry-run clean). Expect about -0.2 ms at B1.
2. GSM8K (>= 0.90, within 0.01 of 0.971) and DSpark AL with the switch on, before it is used in a
   sweep point (bit-identical by construction and by the 1-GPU check, but the owner gate applies).
   Specs: `run/points/gsm8k-k1w.spec` and its paired control `gsm8k-k1w-off.spec` (C1 mns-2 engine,
   full set, same node). Judge AL against the control, not the golden K7 4.16: GSM8K's natural AL is
   far above the AgentX golden table (INT11 K5 GSM8K 5.1 against 3.81). The older
   `c1-mns1-k7-k1.spec` (spread m=1, e5ae97fc) is superseded: spread measured no faster.
3. 16 rows: the two-slab GEMV schedule (x staged twice) is the bound now; a 16-row single-slab
   variant or a deeper start batch is the next K1 item for C4 / B2.
4. The 256-CU wave split: at most -0.7 to -1.2 us a layer (-0.05 to -0.08 ms a step) more, a seam
   rewrite for 4-6 waves. Not worth it before the items above.
5. Spread: drop it if run 3 shows no gain with cached loads either.

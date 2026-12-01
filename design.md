# K1 spread: stream K1's in_proj weight on all 256 CUs (bs <= 2 builds)

Branch `k31-opt3/K1` = INT11 ATOM `29004b33` + LOWB `9b97a90f` (timeline builds, cherry-picked) + this change.
Perf-branch note: this file and the env name are for the perf branch, not for upstream as is.

## 1. What streams weights at B <= 2, and why only 197 CUs

K1 (`atom/models/kimi_k3/mono/kernels/attention/kda.py`, one launch a KDA layer, 68 layers a step,
256 CTAs x 512 threads, one CTA a CU) has three roles at one token group (S = 8 rows at B1/K7, 16 at B2):

| CTAs | role | weight bytes / layer / rank |
|---|---|---:|
| 0..55 | AttnRes seam (slice, gate, mix -> x rows, XRDY). Latency-bound, ~9 us; polls only | 0 |
| 56..252 (197) | in_proj GEMV, 2 row groups of 16 rows each (393 groups; 6284 x 7168 bf16) | 90 MB |
| 253..255 (3) | spare: run the GEMV code on a clamped group, results dropped | (dup) |
| 0..95 / 0..191 | KDA tail tasks, after the above on the same CTAs | small |

Only the GEMV CTAs load weights, and they issue them at kernel start. A CTA's 8 waves each own a
"wave-unit" of each row group: chunks u, u+8, .., u+48 of 128 columns (16 x 896 bf16 = 28.7 KB), 16 units
= 459 KB a CTA. The seam CTAs cannot take weights while they poll (a poll's load retires behind every
earlier load of its wave, DK1), so they and the 3 spares stream nothing.

Measured (LOWB rounds 8 and 11, 1-GPU k1_bench T0, 68 layers, graph):
- The GEMV is bound by per-CU in-flight bytes, not by HBM: about 19-20 GB/s a CU (x lands at 18.6 us,
  exactly when the first 360 KB of weights land; GEMV done at 24.4 us). DK1's probe: 197 CUs 4.3-5.0 TB/s,
  256 CUs 5.7-5.8 TB/s, i.e. the same rate a CU.
- No weight traffic at all (`nw`, ablate 2): -11.6 us/layer at 8 rows (-0.79 ms/step), -8.8 at 16 rows.
- No seam (`na`): -0.7 us/layer: the seam is not on the critical path; x is ready at 8 us.

So the critical path is the most bytes any one CU streams: 16 units (459 KB) on each GEMV CTA,
while 59 CUs stream nothing.

## 2. The change (`KdaPreBuild.spread` = m, env `ATOM_MONO_K1_SPREAD`, default 0 = off)

Only at one token group (S <= 16, `groups(S) == 1`); every other build, and m = 0, is unchanged
(m = 0 keeps the symbol, the scratch layout and the code path).

- Owner (GEMV CTA gi with a second row group, gi < 196): its waves `8-m .. 7` do not stream their unit
  of row group 2gi+1 (the loads get num_records 0: zeros, no traffic). Each such wave, once its first
  group's MFMAs are done, polls its unit's accumulator (16x16 fp32, 4 a lane) from the new PACC
  scratch region into LDS `red1`. `gemv_finish` then sums the 8 waves' accumulators in wave order
  0..7 exactly as `row_sum` does, reading waves `8-m..7` from `red1`.
- Executors: the 196 m units (unit q = wave-unit 8-m+q%m of row group 2(q//m)+1) go
  - 16-m to each spare CTA (the same bytes an owner keeps), from kernel start;
  - the rest split evenly over the 56 AttnRes CTAs, after their seam (all 8 waves, no poll conflict).
  An executor wave runs the unit through the same `gemv_rows` code as the owner (same chunk order,
  same 4 MFMAs a chunk, x from LDS staged the same way, slabbed at 16 rows) and puts the accumulator.
- CTA 252 (whose second group does not exist) no longer re-reads group 392 (masked).

Bit-identical by construction: each output element is `bf16(0 + a0 + a1 + .. + a7)` with each `aw`
the same MFMA chain on the same operands; only the CU that runs a chain changes. The hand-off moves
fp32 bits through tagged pairs (no conversion).

Cost: PACC 2 KB a unit (0.8 MB at m=2; the runner's scratch is sized at 64 rows and is larger anyway;
it is zeroed each step with the rest), 1-3 KB more LDS on GEMV CTAs, one tagged-pair round trip per
remote unit, hidden under the owner's second group.

## 3. Expected saving (estimate; m = 2 or 3)

Model, from the 8-row timeline (LOWB round 11): an owner issues its first group plus half its second
(360 KB) at start; x (8 x 7168 bf16 = 115 KB, loaded after the weights: vmcnt order) lands at 18.6 us,
i.e. ~25.5 GB/s a CU for 475 KB. Then the second group's other half (98 KB) is issued under the first
group's MFMAs and lands by ~24 us (bandwidth ~3.9 us + ~1 us latency). An executor stages only the x
columns of its units' phases (`c["xph"]`: m/8 of x).

| | owner start bytes | owner tail | AttnRes executor (from ~9 us) | K1 per layer | per step (68) |
|---|---:|---:|---|---:|---:|
| INT11 | 360 + 115 KB -> 18.6 us | 98 KB | - | 36.5 us | 2.48 ms |
| m = 1 | 344 + 115 | 86 KB | 2.7 units + 14 KB x, done ~13 us | ~-1.1 us | ~-0.07 ms |
| **m = 2** | 327 + 115 -> ~17.3 us | 74 KB | 6.25 units + 29 KB x, done ~19 us | **~-2.2 us** | **~-0.15 ms** |
| m = 3 | 311 + 115 -> ~16.7 us | 61 KB | 9.8 units + 43 KB x, done ~22 us: executor-bound | ~-2.4 us | ~-0.16 ms |

Per stage (8 rows): seam unchanged (0-9 us); GEMV done -2 to -2.5 us; KDA tail unchanged in length and
starts earlier with the GEMV. 16 rows (weights read once for all 16 rows, x twice the bytes): similar.
Range -0.1 to -0.2 ms/step; the plan's -0.27..-0.34 assumed the seam CTAs stream from kernel start.

This is the "time-split" half of the plan's K1. The plan's "wave-split" (2 seam waves streaming from
kernel start; -0.27 to -0.34 ms) needs the seam rewritten for 6 waves and its barriers shared with
streaming waves; it would let the AttnRes CTAs take m = 3. It reuses everything here (units, PACC,
owner side); only when the AttnRes executors start changes. Do it only if the m = 2 timeline shows
the AttnRes executors on the critical path.

Not in this change: the "earlier PROJ poll" (-0.05 to -0.1 ms in the plan).

## 4. Validation

- CPU: `tests/models/test_kimi_k3_mono_k1_spread.py` (every unit streamed once, by the wave and phase
  the owner expects; runner keys; spread builds at 8 / 16 rows, m = 1..3, compile with 0 scratch,
  LDS in limit, hand-offs = base + PACC).
- 1 GPU: k1_bench (handoff `runs/LOWB/k1t0/k1_bench.py`, K7 geometry, 68 layers): `--check` (core out
  of 3 steps + prefix, blocks, conv, recurrent and record buffers bitwise vs base) and graph timing,
  arms prod / sp1 / sp2 / sp3, windows alternating the arm order (A-B-B-A), plus timelines.
- Then (queue, TP8): stepbench B1/B2 64K A-B-B-A with `ATOM_MONO_K1_SPREAD=2`, GSM8K and DSpark AL.

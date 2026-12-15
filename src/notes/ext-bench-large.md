# Extension: larger circuits (the size list, and the run on it)

This goes beyond the paper (arXiv 2608.05819). The open benchmark ([`ext-benchmark.md`](ext-benchmark.md)) showed
that on the release's circuits choosing among the seven generators' plans doesn't pay: planning costs 33 s, a
MinFill contraction 0.1 s. The saving grows with size ([`ext-full-process.md`](ext-full-process.md)), so the next
run should be on networks whose MinFill contraction takes seconds. Stage 1 (sections 1 to 7) finds which
networks those are, without spending the GPU time of the run: a size list for the user. Stage 2 (from "Stage 2:
the run" on) is the run the user chose from that list: every listed network with a plan that fits, timed with
the seven generators' plans, and what plan selection then costs and saves. Stage 1's text is left as it was
written before the run; where the run corrects it, stage 2 says so.

Code: `experiments/bl_core.py` (sizing a plan), `bl_sizes.py` (sweep, selection), `bl_generate.py` (the seven
generators, planning times), `bl_probe.py` (GPU probes), `bl_protocol.py` (repeats), `bl_analyze.py` (tables);
Slurm wrappers `scripts/slurm/bl_run.sbatch`, `bl_generate.sbatch`; checks in `tests/test_bl.py`. Tables:
`results/bl_*.csv`. Raw output: `results/raw/bl/` (gitignored).

All times are for the hyperindex mode, complex64, on a Tesla V100-SXM2-16GB with CuPy 14.2.0. "Predicted" is the
cost model (`qctn.cost`, [`ext-cost-model.md`](ext-cost-model.md)) with the stored calibration `v100_a`;
"corrected" multiplies it by 1.12 (the probes below). Nothing here but the 41 probes was contracted.

## Result in short

- **The regime asked for (a MinFill contraction of 1 to 60 s that fits the card) exists only up to about 7.5 s.**
  Of 5101 distinct networks swept in the catalog's 14 families, 373 have a MinFill plan that fits and is predicted
  at 1 s or more; 328 of them are arithmetic-bound (326 RQC, 2 random), the others are long chains of small steps
  (GHZ, Grover, pricing call, QWalk). The two slowest arithmetic-bound ones that fit are predicted at 6.7 and
  6.6 s and measured at 7.5 and 7.6 s (RQC 4x5 depth 258, 2x11 depth 318; 2^42.9 and 2^43.2 flops). Above that MinFill's plan needs more memory than the card
  has: 1798 networks, of which 1315 would take 1 to 60 s if they could run. Reaching 10 to 60 s needs slicing.
- **What fits is predictable.** Counting the operand copies CuPy's `einsum` makes on top of the executor's live
  tensors, every MinFill plan up to 13.0 GB ran (30 probed) and every one from 13.65 GB up ran out of memory
  (10). The executor's own count doesn't separate them (it has plans of 7 to 9 GB on both sides).
- **The cost model holds beyond its calibration grid to about 10%.** On 35 timed MinFill plans of 0.3 to 7.6 s
  it is 2 to 13% low (median 7%; 12% for arithmetic-bound plans over 2 s). The cause is one price: matrix
  products of 2^38 to 2^42 multiply-adds run at 0.61 ps per multiply-add, the calibration (grid up to 2^36) has
  0.50.
- **By prediction, plan selection pays within tens of contractions here, not hundreds.** On the 49
  candidates with large steps (47 RQC, 2 random) the best of the seven plans that fit is predicted to save 68% of the MinFill time
  at the median, and planning (all seven, 10 s limits) breaks even after 39 contractions at the median, 11 at
  best; with 1 s limits 26 and 3. On the 25 of them with at most 2000 tensors: 88% saved, break-even 31 and 9.
  These are predictions; measuring them is stage 2.
- **Girvan-Newman is three quarters of the planning time and changes nothing in the total.** A limit of 30 s on
  it is proposed (below).

## 1. The sweep: MinFill plans of larger instances

`bl_sizes.py sweep` builds each instance (`qctn.catalog.candidates(name)[0]`), makes its MinFill plan
(`generate(tn, "mf")`), compiles it in hyperindex form and records flops, memory and predicted seconds
(`bl_core.plan_size`). 5765 instances in 80 series (`results/bl_sweep.csv`), 5254 distinct networks:

- RQC: every grid `rows x cols`, 2 <= rows <= cols <= 12, 16 to 144 qubits, depth from 8 up (to 200 for grids
  up to 64 qubits, to 500 for grids up to 24 qubits, to 60 for the larger ones), a series ending after 12
  instances in a row that don't fit.
  Square grids have the final Hadamard layer, as the catalog names them; gate draws are seed 42. On grids with
  two rows some depths add no gate; such instances are one network and counted once.
- QFT n = 20 to 43, QFT_IQFT n = 16 to 37 (each until 12 in a row don't fit), GHZ n = 1000 to 20000.
- Every QASM file of the release (257), under its catalog name.

**The catalog and the builders are unchanged.** `RQC_<rows>_<cols>_<depth>`, `QFT_<n>`, `QFT_IQFT_<n>` and
`GHZ_<n>` are patterns in `qctn.catalog`, and a QASM family resolves any size whose file the release has, so
larger instances need no new entry (`BUILDER_VERSION` stays 2).

**Which families can grow.** Four are generated and grow freely: GHZ, QFT, QFT_IQFT, RQC. The other ten come
from fixed QASM files (MQT Bench output). The release has files that the benchmark doesn't use, because the
release has no seven-generator plans for them: QFT_qasm 36 to 40, random 16 to 20, QNN_26, QWALK_8, pricing call
27, VQE 9 to 15. Beyond those files these families can't grow here: Qiskit 2.6.1 is in the environment (it reads
the QASM files), but the files were made by MQT Bench, which is not installed, and its circuits pass through a
transpiler whose output depends on its version. Nothing was added. Deutsch-Jozsa, ground state and portfolio QAOA
have no unused file. (The release also has files of no catalog family: `graphstate` 128, `grover-noancilla` 10,
`qftentangled` 7 and a few single ones; they are in the sweep, marked `catalog_family = False`, and not in the
list.)

**Per family** (`results/bl_families.csv`; "fits" = at most 13 GB by the count with copies, section 2;
`results/bl_series.csv` has every RQC grid):

| family | grows | networks swept | MinFill plan fits | fits and >= 1 s | of those arithmetic-bound | slowest that fits: predicted s (flops) | first that doesn't fit |
|---|---|---|---|---|---|---|---|
| RQC | generated | 4940 | 2788 | 357 | 326 | 6.7 (2^42.9), RQC_4_5_258 | by grid: depth 15 (11x11) to 306 (4x4); none on 2x8 up to depth 498 |
| QFT | generated | 24 | 10 | 0 | | 0.94 (2^35.2), QFT_29 | QFT_30 |
| QFT_IQFT | generated | 22 | 8 | 0 | | 0.36 (2^32.0), QFT_IQFT_21 | QFT_IQFT_24 |
| GHZ | generated | 11 | 11 | 8 | 0 | 8.7 (2^18.3), GHZ_20000 | none up to 20000 |
| QFT_qasm | 5 unused files | 21 | 15 | 0 | | 0.70 (2^37.3), QFT_qasm_34 | QFT_qasm_35 |
| QNN | 1 unused file | 25 | 25 | 0 | | 0.95 (2^38.6), QNN_26 | none |
| Random | 5 unused files | 11 | 11 | 2 | 2 | 1.10 (2^38.9), RANDOM_19 | none |
| Pricing call | 1 unused file | 12 | 12 | 3 | 0 | 5.5 (2^41.2), 27 qubits | none |
| Grover | no larger file | 8 | 8 | 2 | 0 | 3.3 (2^35.1), GROVER_13 | none |
| QWalk | 1 unused file | 6 | 6 | 1 | 0 | 1.45 (2^23.9), QWALK_8 | none |
| VQE | 7 unused files | 14 | 14 | 0 | | 0.03 | none |
| Deutsch-Jozsa, ground state, portfolio QAOA | no | 7 | 7 | 0 | | 0.06 to 0.28 | none |

- RQC is the one family with many networks in the range. Per grid the MinFill plan's size is uneven in the
  depth (3x8: fits at depth 48 and 52, not at 46, 50 and 54), so a grid has scattered fitting depths, not a
  threshold. Narrow deep grids go furthest in seconds (2x11 depth 318: 6.6 s; 4x5 depth 258: 6.7 s; 3x6 depth
  497: 5.0 s), wide shallow ones stop near 2 s (10x10 depth 17, 8x12 depth 18).
- GHZ, Grover, pricing call and QWalk reach seconds through their number of steps (10^4 to 10^5 tensors, at most
  2^41 flops, device share of the predicted time 3 to 28%). All plans of such a network have the same number of
  steps, so little can be saved there; the full-process analysis found the same on the release's largest
  circuits.
- QFT, QFT_IQFT and QFT_qasm stop below 1 s: the next size up doesn't fit.

**Flops against the range asked for.** The brief aimed at 2^39 to 2^46 flops. The arithmetic-bound plans that
fit and take a second or more are 2^37.2 to 2^43.2. Above 2^43.2 nothing fits.

## 2. Memory: what fits

The executor has no slicing, so a plan runs or it doesn't. `Program.peak_bytes` counts the live tensors while a
step runs. CuPy's `einsum` also gathers an operand into a new array when its axis groups aren't adjacent and in
order in memory, and that copy lives next to the operand until the product is done. The cost model already
knows which steps do this (`copy:el` of `qctn.cost.terms`); `bl_core.step_memory` adds those elements to the
step that makes them ("count with copies").

Outcomes of MinFill plans on the V100 (41 probes here, and the five that ran out of memory in the open
benchmark), `results/bl_probes.csv`:

| | plans | executor's count, GB | count with copies, GB | CuPy pool after a run, GB |
|---|---|---|---|---|
| ran | 30 | up to 9.0 | up to 13.02 | up to 14.9 |
| out of memory | 10 | 8.75 to 12.0 | 13.65 to 17.3 | |

- By the count with copies, 13.0 GB separates the two groups without exception; nothing was run between 13.02
  and 13.65. By the executor's count they overlap (QFT_29 ran at 7.0 GB, RQC_3_7_83 at 9.0; RQC_4_6_35 failed
  at 8.75). The earlier finding "the practical limit is near half the card" is this: a step's largest operand
  is usually copied once.
- A run holds more than the count with copies: the pool had 1.00 to 1.53 times as much after one run (median
  1.11). The pool keeps what it allocated, so this is an upper bound of what was live at once. The rule
  `FIT_GB = 13.0` is empirical, for MinFill plans; other generators' plans were not probed, and a run that
  doesn't fit costs seconds and is recorded as `oom`.

## 3. Probes: predicted against measured seconds

`bl_probe.py`, jobs 256807 (test), 256810, 256811, 256829; DGX103 and DGX104, GPU 0, each empty at the start
(0 MiB, no process), a quick calibration of the session first, then per circuit the MinFill plan with the
benchmark's timer (`time_program`, 1 warm-up, as many repeats as fit in 30 s of measured time, at least 3) and
one more run with a synchronisation after every step. 36 circuits: one or two per family that reaches the range,
the slowest candidates, and plans of 12 to 16 GB to find the memory limit. 0.41 GPU-hours in all.

| | timed plans | predicted / measured - 1: median | range | within 10% | within 15% |
|---|---|---|---|---|---|
| all | 35 | -7.4% | -13.2% to -1.9% | 23 | 35 |
| arithmetic-bound, 2 s and more | 15 | -11.6% | -13.2% to -5.6% | 4 | 15 |
| arithmetic-bound, under 2 s | 16 | -6.2% | -10.7% to -1.9% | 15 | 16 |
| host-bound (GHZ, Grover, QWalk, pricing call) | 4 | -7.3% | -8.9% to -4.2% | 4 | 4 |
| all, with the session's own quick calibration | 35 | -4.8% | -12.8% to +3.3% | | |

("Arithmetic-bound" in this table and in section 4: more than 30% of the plan's predicted time is in steps
beyond the calibration grid. In section 1 it means more predicted device time than host time; the two agree on
all but a few networks near the boundary.)

- No plan is off by more than 13%, so the 20% mark for extending the calibration is not reached. The error has
  one sign and grows with the plan: 2 to 3% at 0.3 to 0.5 s, 3 to 7% around 1 s, 9 to 13% from 2 s up (one plan
  of 5.3 s: 6%).
- A calibration of the same session removes the host part (host-bound plans: -1% at the median) and not the
  rest (arithmetic-bound plans over 2 s: -11%). So the rest is not the session's level.
- Per step (`results/bl_probe_steps.csv`, 300 steps beyond the grid): matrix products of more than 2^38
  multiply-adds are predicted at 0.87 of their measured time (57 steps, 43 s of the 72 s that the steps beyond
  the grid took). Products of 2^38 and more run at 0.61 ps per multiply-add; the calibration's `bgemm:flops` is
  0.50 ps, fitted on steps up to 2^36. Steps dominated by a copy through CuPy's slow kernel are predicted at
  0.95 to 0.98 for arrays up to 2^28 elements and 0.93 at 2^29, the element-wise products at 0.94.
- The same plan in two sessions on two nodes: RQC_3_8_52 1.402, 1.406 (DGX103), 1.397, 1.395 s (DGX104); QFT_29
  1.000 and 0.996; RQC_3_7_82 4.15 and 4.11. In the open benchmark's reference session RQC_3_8_52 took 1.390 s.
- Repeats of a long plan scatter little: the coefficient of variation of the runs is 0.19% at the median for
  the arithmetic-bound plans and 1.0% for the host-bound ones.

**What extending the calibration grid would take** (`src/qctn/cost/` is not this task's to change). The grid's
size lattice ends at 2^26 elements per array and 2^36 multiply-adds, and a step whose single call is over 0.1 s
is skipped. `python -m qctn.cost calibrate` already takes `--max-log2-el`, `--max-log2-flops` and `--max-step`;
what is missing is the lattice itself, a default argument of `calibration.grid` that stops at 26 (it needs 27,
28 and 29, or to follow `--max-log2-el`). With that, a calibration with `--max-log2-el 29 --max-log2-flops 42
--max-step 3` adds some 40 to 60 steps of 0.1 to 2.7 s; at 3 repeats and the 8 queued copies of the device-time
measurement that is 10 to 20 minutes of GPU per calibration instead of 2.5, and the steps with three arrays of
2^29 elements (4 GB each, plus copies) have to be left out or measured with fewer queued copies. If one price
per term can't fit both ranges, a second GEMM term for large products is the alternative. Until then, a factor
of 1.12 on the predicted time of arithmetic-bound plans over 2 s is within 3% on 14 of the 15 probes (5% too
high on the other); the tables below use 1.12 throughout, which overstates the plans around 1 s by about 5%.

## 4. The seven generators on the candidate networks

`bl_sizes.py select` took 117 networks from the sweep (`results/bl_candidates.csv`): **60 candidates** (MinFill
plan fits, predicted 1 s or more; at most 4 per series, evenly spaced in log seconds; 48 RQC on 21 grids, 4 GHZ,
3 pricing call, 2 Grover, 2 random, 1 QWalk; at most 40000 tensors), **15 near** (the two slowest fitting
instances of each family that has no candidate) and **42 frontier** networks whose MinFill plan doesn't fit
(QFT 6, QFT_IQFT 6, QFT_qasm 6, RQC 24 on 12 grids), to see whether another generator's plan fits where
MinFill's doesn't.

`bl_generate.py run`, Slurm array 256812 (16 tasks of 8 CPUs on DGX109 and DGX110, 8 per node, load average
0.3 at the start and 8.6 at the median during the runs, code at `0f1a50b`), the benchmark's procedure and
records: `mf`, `gn`, `minfill_mrs` and `minfillbg_mrs` (10 s), then FlowCutter, Tamaki and Jdrasil at 10 s and
at 1 s, one after another. Girvan-Newman ran in a child process stopped after 300 s. 1170 runs, 967 distinct
plans, no error, 4.9 task-hours. The records validate as a benchmark dataset (`results/raw/bl/gen1/dataset`,
not committed).

**Per generator**, on the 75 networks whose MinFill plan fits (`results/bl_generators.csv`):

| generator | limit | a plan that fits | too large | over 52 labels | MinFill fallback | no plan | planning s: median | max | predicted faster than MinFill's by over 2.7% |
|---|---|---|---|---|---|---|---|---|---|
| `mf` | | 75 | 0 | 0 | | 0 | 0.23 | 3.5 | |
| `gn` | 300 s | 16 | 24 | 16 | | 19 stopped | 41.6 | 300 | 8 |
| `minfill_mrs` | 10 s | 36 | 38 | 1 | 3 | 0 | 0.38 | 18.6 | 12 |
| `minfillbg_mrs` | 10 s | 57 | 18 | 0 | 33 | 0 | 5.6 | 40.4 | 16 |
| `fc` | 10 s | 40 | 35 | 0 | 0 | 0 | 10.0 | 13.3 | 23 |
| `tamaki` | 10 s | 54 | 21 | 0 | 14 | 0 | 10.2 | 16.1 | 26 |
| `jdrasil` | 10 s | 62 | 13 | 0 | 3 | 0 | 10.2 | 42.8 | 43 |
| `fc` | 1 s | 38 | 37 | 0 | 0 | 0 | 1.02 | 4.2 | 23 |
| `tamaki` | 1 s | 40 | 28 | 7 | 0 | 0 | 1.43 | 2.0 | 19 |
| `jdrasil` | 1 s | 32 | 31 | 12 | 0 | 0 | 1.18 | 2.2 | 15 |

- On the 60 candidates, 1 to 7 of the seven generators give a plan that fits (10 s limits; median 4: one
  network has 1, four have 2, nineteen 3, eight 4, twelve 5, twelve 6, four 7). With 1 s limits the median is 3.
  The MinFill fallbacks count as fitting, so the number of *different* plans that fit is lower
  (`own_plans_fit_10s` in the size list).
- Where a generator's plan fits, it is often much faster than MinFill's by prediction: FlowCutter's fitting
  plans take 0.63 of the MinFill time at the median, Jdrasil's 0.68, Girvan-Newman's 0.64.
- All seven at 10 s limits take 36.8 s per network at the median without Girvan-Newman's time and 78.7 s with
  it; MinFill itself 0.23 s (3.5 s at 34507 tensors).

**Beyond MinFill's limit** (`results/bl_frontier.csv`; 42 networks whose MinFill plan doesn't fit):

| family | networks | some generator's plan fits | which |
|---|---|---|---|
| QFT | 6 (n = 31 to 43) | 4: n = 31, 34, 36, 38 | `gn` on all four (predicted 0.15 to 1.15 s), `tamaki` on 31 and 34; none at 41 and 43 |
| QFT_IQFT | 6 (n = 25 to 37) | 0 | |
| QFT_qasm | 6 (n = 35 to 40) | 3: 35, 36, 38 | `jdrasil` on all three, `minfill_mrs` on 38; none on 37, 39, 40 |
| RQC | 24 on 12 grids | 8 | `fc` on 3x9 depth 52, 4x7 depth 42, 5x5 depth 44 and 54, 6x6 depth 34; `tamaki` on 4x5 depth 294 and 480 and 3x7 depth 327 (3.2 to 6.5 s) |

So the families go further than their MinFill plan: QFT to 38 qubits (MinFill: 29), QFT_qasm to 38 (34), RQC by
grid. On these networks plan selection decides whether the contraction runs at all; there is no MinFill time
to compare with.

**Predicted saving and break-even** (`results/bl_size_list.csv`; corrected predictions, best plan that fits
among the seven; break-even = planning seconds of all seven / seconds saved per contraction):

| candidates | networks | MinFill s, sum | best of seven s, sum | saving, median | no plan faster than MinFill's | planning s, median: 10 s / 1 s limits | break-even, median: 10 s / 1 s | break-even at most 30 (10 s) | at most 10 (1 s) |
|---|---|---|---|---|---|---|---|---|---|
| large steps: 47 RQC, 2 random | 49 | 119.7 | 60.7 | 68% | 11 | 71.6 / 44.9 | 39 / 26 | 11 | 12 |
| of those, at most 2000 tensors | 25 | | | 88% | | 41.7 / 14.9 | 31 / 8.8 | | |
| small steps: GHZ 4, Grover 2, pricing call 3, QWalk 1, RQC 4x4 depth 464 | 11 | 30.5 | 28.3 | 5% | 5 | 361 / 330 | 2492 / 11328 | 0 | 0 |

The two groups are split by the share of the MinFill plan's predicted time that lies in steps beyond the
calibration grid (over or under 30%; `beyond_grid_share`). The lowest predicted break-even is 11 contractions at 10 s limits (RQC_5_5_42: 3.45 s against 0.24 s, planning
35.6 s) and 2.7 at 1 s limits. No network is predicted to pay for the full pipeline within one contraction.
The deep narrow grids (3000 to 6000 tensors) pay 280 to 300 s for Girvan-Newman alone.

### Girvan-Newman: a time limit

`results/bl_gn.csv`, `bl_gn_limits.csv`, `bl_gn_limits_bench.csv`. Its time grows as about tensors^1.8: 4 s at
500 to 1000 tensors (median), 10 s at 1000 to 1500, 26 s at 1500 to 2000, 70 s at 2000 to 3000, and it was
stopped at 300 s on 22 of the 44 networks over 3000 tensors (17 of the 19 over 5000).

| limit on `gn` | here, 75 networks: `gn` finishes | its plan fits | its plan is the predicted best | planning s, all seven | predicted best of seven, sum s | open benchmark, 229 circuits, measured: planning s | best of seven, sum s | break-even |
|---|---|---|---|---|---|---|---|---|
| not run | 0 | 0 | 0 | 3044 | 92.47 | 7140 | 37.81 | 586 |
| 10 s | 22 | 14 | 5 | 3659 | 92.46 | 7846 | 37.76 | 641 |
| 30 s | 33 | 14 | 5 | 4570 | 92.46 | 8379 | 37.76 | 684 |
| 60 s | 40 | 15 | 5 | 5688 | 92.46 | 8839 | 37.76 | 722 |
| 120 s | 48 | 16 | 5 | 7547 | 92.46 | 9153 | 37.76 | 747 |
| 300 s (here), none (benchmark) | 56 | 16 | 5 | 11640 | 92.46 | 9808 | 37.76 | 801 |

**Proposal: stop Girvan-Newman after 30 s** (as `bl_generate.py` does, with the stopped run recorded and its
30 s counted as planning time). What it costs: nothing measurable in the contraction time. In the open benchmark
the best-of-seven total is the same from a 10 s limit on (37.76 s; dropping `gn` altogether loses 0.05 s of
50.0 s), while the planning falls from 9808 to 8379 s and the break-even from 801 to 684 repeats. Here the
predicted best-of-seven total doesn't change either, and planning falls from 11640 to 4570 s. The limit keeps
`gn` where it matters: on the four QFT networks where it gives the only or the best plan that fits it takes 7
to 20 s. A size cap does the same less directly (30 s is about 2000 tensors). The stage 1 runs used 300 s and
record every `gn` time, so any limit up to 300 s can be applied to them afterwards.

## 5. Timing protocol for long contractions

The standard protocol (1 warm-up + 50 repeats) costs 51 run times per plan: 6.4 minutes at 7.5 s.
`results/bl_protocol.csv` recomputes, from the open benchmark's timings (50 repeats each), what the first k
repeats would have given: the spread between two timings of the same plan in one block (the MinFill plan's three
timings, pairwise), whose 95th percentile is what the benchmark calls resolved.

| run time | blocks | pairs: 95th pct with k = 50 | k = 20 | k = 10 | k = 5 | k = 3 | standard error of a 5-run mean, median |
|---|---|---|---|---|---|---|---|
| under 0.1 s | 133 | 2.9% | 3.8% | 3.8% | 4.0% | 4.4% | 0.21% |
| 0.1 to 0.3 s | 83 | 2.0% | 3.3% | 3.8% | 4.1% | 4.3% | 0.18% |
| 0.3 to 1 s | 47 | 2.2% | 1.9% | 2.5% | 2.3% | 2.5% | 0.14% |
| 1 s and more | 8 | 2.3% | 2.4% | 3.7% | 1.9% | 1.5% | 0.12% |

For plans of 0.3 s and more, 5 repeats resolve what 50 do (2.3% against 2.2%): the noise is between timings,
not between runs, as the benchmark found. The last row has 8 blocks (24 pairs), so its percentiles are
uncertain; the probes agree (runs of an arithmetic-bound plan scatter by 0.19%, section 3).

**Proposed rule** (`bl_core.repeats_for`): 1 warm-up, then as many repeats as fit in **120 s of measured time,
at least 5, at most 50**; every repeat kept, the mean reported, as before. That is the standard 50 repeats up to
2.4 s per run, 24 at 5 s, 16 at 7.5 s, 5 from 24 s; a plan takes 2 to 2.5 minutes from 2.4 to 24 s per run
(`results/bl_protocol_rule.csv`). The resolution to state stays 2.7% within a block. The block layout stays the
benchmark's (MinFill at the start, middle and end; seeded order; a second session for a sample). Not
established: the spread between two timings for plans over 5 s (the benchmark has none; the probes have single
timings).

## 6. The size list and the options

`results/bl_size_list.csv`, one row per network (117): family, parameters (the catalog label), qubits, tensors,
MinFill flops, memory (executor's count and with copies), predicted and corrected seconds, generators whose
plan fits at 10 s and at 1 s limits, planning seconds at both, the predicted best plan, predicted saving and
break-even, the number of timings and the GPU seconds to time the network (every distinct plan that fits at
either limit, the MinFill plan twice more, the rule of section 5, 15 s of overhead per timing).

A candidate's block is 0.09 to 0.31 GPU-hours (median 0.15); the 60 candidates together 9.4, the 15 near
networks 1.0, the 15 frontier networks with a plan that fits 0.4.

**Options** (`results/bl_options.csv`; second session = a fifth of the reference session; cotengra extension =
three more plans on half of the networks; budget 30 GPU-hours for both stages, 0.41 used):

| option | networks | families | RQC grids | MinFill s: median (max) | timings | reference | second session | cotengra | total GPU-hours |
|---|---|---|---|---|---|---|---|---|---|
| A: every family, shallow (per family 3, per RQC grid 1, one near network per family without a candidate) | 40 | 14 | 21 | 1.3 (6.1) | 293 | 5.6 | 1.1 | 1.4 | 8.1 |
| B: large steps only, deep (the 47 RQC and 2 random candidates above) | 49 | 2 | 21 | 2.0 (7.5) | 295 | 6.9 | 1.4 | 2.2 | 10.5 |
| C: every network of the list with a plan that fits (60 candidates, 15 near, 15 frontier) | 90 | 14 | 23 | 1.6 (7.5) | 516 | 10.8 | 2.2 | 3.4 | 16.4 |

**Recommendation: C.** It fits the budget with 13 GPU-hours to spare, and each part answers a different
question: the arithmetic-bound candidates are where the pipeline is predicted to pay; the host-bound ones (GHZ,
Grover, pricing call, QWalk) are the control where it is predicted not to; the near networks tie the new range
to the benchmark's; the frontier networks are the cases where selection decides whether the contraction runs.
The plans exist already (section 4). The spare hours can go to more RQC depths per grid (the sweep has 357
fitting RQC networks of a second or more, the list 48; about 0.16 GPU-hours and 1 to 6 CPU-minutes each), to
other gate draws, or stay unused. A and B are subsets of C and can be cut from it afterwards.

## 7. What slicing would open, and what it would take

Not built. Slicing fixes the value of s indices, contracts the 2^s smaller networks one after another and
adds the results; each slice needs less memory, the total work is at least the unsliced work.

**What it opens** (`results/bl_slicing.csv`; the time is the unsliced prediction, a lower bound of the sliced
one; the number of indices is the least that halving the memory per index would need):

| family | networks whose MinFill plan is over 13 GB | of those, 1 to 60 s unsliced | over 60 s | indices to slice, at least: median (max) | further networks over 52 einsum labels |
|---|---|---|---|---|---|
| RQC | 1768 | 1301 | 463 | 3 (12) | 384 |
| QFT | 13 | 6 | 7 | 7 (16) | 1 |
| QFT_IQFT | 11 | 2 | 8 | 11 (17) | 3 |
| QFT_qasm | 6 | 6 | 0 | 2.5 (5) | 0 |

So the 10 to 60 s range that stage 1 can't reach is mostly a slicing question: 1315 swept networks have a
MinFill plan that would take 1 to 60 s, most of them with 2 to 4 sliced indices. It would also let every
generator's plan run on every candidate, where now 1 to 7 of seven fit.

**What it takes**, roughly: (1) in the executor, a sliced run: index the leaves along the chosen labels (in
hyperindex form a label stands for a whole group of diagonal indices), run the same compiled program for each of
the 2^s values, add the results; about 150 lines with tests against the unsliced amplitude; (2) a choice of
indices, greedy on the largest intermediate until the peak fits, about 100 lines; (3) the cost model applies as
it is (2^s times the sliced program's prediction); (4) the benchmark's plan record needs the sliced indices
(a format change) and the protocol a decision on what a repeat is. Two or three days of a worker, plus the
question of which slicing choice to compare the generators under, since the choice is itself part of a plan's
quality.

## Limits and what is not established

- Sizes and seconds of unprobed networks are predictions. The probes cover MinFill plans only; other
  generators' plans (different step shapes) were not timed, and their predicted savings are what stage 2 is
  for. The model was 2 to 13% low on the probes; savings of 60 to 90% are far outside that, savings of a few
  percent are not.
- The memory rule (13.0 GB with copies) is empirical, from 40 MinFill plans on one GPU model and CuPy version.
- RQC gate draws are seed 42 only; the hyperindex form, and so sizes and times, depend on the draw.
- The sweep stops a series after 12 misses in a row and RQC depths at 200 (500 for grids up to 24 qubits);
  fitting instances beyond are not excluded.
- Planning times are single runs with 8 of our tasks per node (load about 8.6); the anytime solvers' plans
  depend on the machine and its load. Girvan-Newman was stopped at 300 s.
- The repeat rule's resolution above 1 s rests on 8 benchmark blocks and on the probes' run-to-run scatter.
- One job (256808) was sent without the node exclusion by a mistake in the command line and landed on DGX102,
  whose GPU 0 had two outside processes (1857 MiB, 100% utilisation); the wrapper refused to time there and
  nothing from it is used. Job 256809 failed on the same command-line mistake before touching the GPU.

## Reproduce

    mkdir -p results/raw/bl/slurm
    S="sbatch -p nchc,normal --exclude=DGX102 -t 01:30:00 --cpus-per-task=8 scripts/slurm/bl_run.sbatch"
    $S experiments/bl_sizes.py sweep --out results/raw/bl/sweep_main.csv                                  # 256802
    $S experiments/bl_sizes.py sweep --only RQC --depths 201:500:1 --max-qubits 24 --out results/raw/bl/sweep_deep.csv     # 256804
    $S experiments/bl_sizes.py sweep --only RQC --depths 8:60:1 --min-qubits 65 --max-qubits 144 --out results/raw/bl/sweep_wide.csv  # 256805
    $S experiments/bl_sizes.py sweep --only RQC --depths 8:15:1 --max-qubits 64 --out results/raw/bl/sweep_shallow.csv     # 256806
    PYTHONPATH=src .venv/bin/python experiments/bl_sizes.py merge results/raw/bl/sweep_{main,deep,wide,shallow}.csv
    PYTHONPATH=src .venv/bin/python experiments/bl_sizes.py select
    PYTHONPATH=src .venv/bin/python experiments/bl_generate.py circuits --shards 16
    sbatch --array=0-15%16 -p nchc,normal --exclude=<nodes in use> -t 02:00:00 scripts/slurm/bl_generate.sbatch --gn-limit 300   # 256812
    PYTHONPATH=src .venv/bin/python experiments/bl_generate.py collect --raw results/raw/bl/gen1 --dataset results/raw/bl/gen1/dataset
    G="sbatch -p nchc --exclude=DGX102 -t 00:30:00 --gres=gpu:1 --cpus-per-task=8"
    $G -w <node> scripts/slurm/bl_run.sbatch experiments/bl_probe.py run --calibrate --cap 30 --out results/raw/bl/probe1 --circuits <list>   # 256810, 256811, 256829
    PYTHONPATH=src .venv/bin/python experiments/bl_probe.py collect --raw results/raw/bl/probe_test results/raw/bl/probe{1,2,3}
    PYTHONPATH=src .venv/bin/python experiments/bl_protocol.py --probes results/bl_probes.csv
    PYTHONPATH=src .venv/bin/python experiments/bl_analyze.py --bias 1.12

The probed circuits are the `circuit` column of `results/bl_probes.csv`. The first sweep (256802) ran with the
memory limit at the card's 15.8 GB; the limit of 13.0 GB came from the probes and is applied in `select` and in
the tables.

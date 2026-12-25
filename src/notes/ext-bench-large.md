# Extension: larger circuits (the size list, and the run on it)

This goes beyond the paper (arXiv 2608.05819). The open benchmark ([`ext-benchmark.md`](ext-benchmark.md)) showed
that on the release's circuits choosing among the seven generators' plans doesn't pay: planning costs 33 s, a
MinFill contraction 0.1 s. The saving grows with size ([`ext-full-process.md`](ext-full-process.md)), so the next
run should be on networks whose MinFill contraction takes seconds. Stage 1 (sections 1 to 7) finds which
networks those are, without spending the GPU time of the run: a size list for the user. Stage 2 (from "Stage 2:
the run" on) is the run the user chose from that list: every listed network with a plan that fits, timed with
the seven generators' plans, and what plan selection then costs and saves. Stage 1's text is left as it was
written before the run; where the run corrects it, stage 2 says so. The one exception: four passages of stage 1
that read as if no plan at all fitted were reworded after the gate-order measurement (S11) to say that it is
MinFill's plan that doesn't fit. Each is marked "[reworded after S11]"; no number in stage 1 changed.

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
  has: 1798 networks, of which 1315 would take 1 to 60 s if they could run. Reaching 10 to 60 s with MinFill's
  plan needs slicing. [reworded after S11: "with MinFill's plan" added]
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
fit and take a second or more are 2^37.2 to 2^43.2. Above 2^43.2 no MinFill plan fits. [reworded after S11:
was "nothing fits"]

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
grid. On these networks MinFill's plan doesn't fit, so the choice among the seven generators' plans decides
whether one of them runs at all; there is no MinFill time to compare with. [reworded after S11: was "plan
selection decides whether the contraction runs at all"; a plan outside the seven fits on 17 of the 42]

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
to the benchmark's; the frontier networks are the cases where MinFill's plan doesn't fit and selection among
the seven decides whether one of their plans runs [reworded after S11: was "where selection decides whether
the contraction runs"].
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

# Stage 2: the run

The user chose option C: every listed network with a plan that fits. All 117 networks of the list went into the
reference session (the 27 frontier networks without a fitting plan only produce "not run" records). Decisions
taken with the user before the run: the range stays 1 to 7.5 s, no slicing; stage 1's plans and planning times
are reused; the cost model is used as it is (no grid extension); every plan up to the card's 15.8 GB by the count
with copies is attempted; the long-run rule of section 5. **Girvan-Newman is counted with a limit of 30 s: a
run that took longer gives no plan and costs 30 s. That limit is our choice, not the paper's**; the runs were
given 300 s, and every table has that variant next to it.

Code: `experiments/bl_time.py` (timing), `bl_ext_cotengra.py` (extension: cotengra search), `bl_additions.py`
(networks added later), `bl_results.py` (analysis); `scripts/slurm/bl_time.sbatch`. Data, in the benchmark's
format (`qctn.bench`, [`ext-benchmark.md`](ext-benchmark.md)): `results/bench_large_v1/` (117 networks, 1170
plan records of the seven generators, 967 distinct plans, 1294 timing records), `results/bench_large_v1_ext_cotengra/`
(extension: cotengra search; 98 networks, 196 plans, 226 timing records) and
`results/bench_large_v1_additions/` (section S9). Tables: `results/bl_timings.csv` (one row per timing record),
`results/bl_res_*.csv`; session calibrations `results/bl_cal/`.

## S1. Result in short (reference set)

Read S11 with this section: a plan that needs no generator, contracting in gate order, is faster than every
plan of the seven on 25 of these 49 networks (24 of the 29 with up to 22 qubits, and one of 24 qubits). Every
"saved", "fastest" and break-even below is among the seven generators' plans, against MinFill's; it is not a
comparison with the best plan available. With the gate-order plan added, 74% of the MinFill time is saved
where the seven save 46% (both in session `g1`, S11; the 47% below is the same quantity in the reference
session `s1`).

- **Seven generators, 49 arithmetic-bound candidates** (47 RQC, 2 random; MinFill 1.1 to 7.7 s). The MinFill
  contractions take 118.9 s together, the fastest plans among the seven generators' 63.6 s: 47% saved in the
  sum (reference session `s1`), 66% at the median network, nothing on 12 of the 49 (MinFill's plan is the
  fastest of the seven's that fits). Planning all seven costs 64 s per network at the median.
  **Break-even for the set as one job: 51 contractions of every network; with
  the anytime solvers at 1 s: 29.** Per network it ranges from 11 to over 1000 (median of the 37 with a
  saving: 34; at 1 s limits from 2.6, median 15). No network pays within 10 contractions at the standard
  limits; 12 do at 1 s limits.
- **MinFill plus FlowCutter at 1 s** costs 1.3 s of planning per network (68 s for the 49) and saves 23% in the
  sum: half of the seven's saving for 2% of their planning. **Break-even for the set: 1.85 contractions. On 13
  of the 49 networks it pays within the first contraction, on 18 within ten; on 30 it never pays** (FlowCutter's
  plan doesn't fit or isn't faster). It works on the networks of up to 2000 tensors (25: 62% saved, set
  break-even 0.9) and does nothing on the deep narrow grids (24: 0.1% saved). Those grids are where MinFill
  plus the gate-order plan saves most; on the 49 it saves 54% (session `g1`) for about a millisecond of extra
  planning per network (S11).
- **The cost model picks the plan without timing anything**: its pick among the seven's plans takes 63.61 s in
  the sum against the oracle's 63.60 s (fewest flops: 71.3 s). Stage 1's predicted savings held: median
  difference 0.6 points, the same best generator on 46 of 49 networks.
- **Long chains of small steps (11 candidates: GHZ, Grover, pricing call, QWalk, one RQC): 8% saved, break-even
  448.** As predicted.
- **Where MinFill's plan doesn't fit (42 networks), a plan of the seven ran on 17**, in 0.14 to 9.2 s: QFT up
  to 38 qubits (Girvan-Newman's plan), QFT_qasm 35, 36, 38, ten RQC networks. On the other 25 nothing of the
  seven fits; the gate-order plan ran on 9 of those 25 (S11).
- **The 13 GB memory rule holds for MinFill's plans and not for the others**: between 11 and 13 GB by the count
  with copies, 8 of the 18 plans of other generators (the extension's included) ran out of memory. Below 11 GB
  all 429 ran.
- **The cost model's bias beyond its grid is the same for the other generators' plans as for MinFill's (-7 to
  -11%), except Tamaki's (-36%)** and those of the extension (cotengra search).
- **Extension: cotengra search**, at about the seven's planning time: where its plan fits (28 or 29 of the 49
  candidates per objective) it is faster than the best of seven on 14 to 17 and slower on 7 to 9; on 14
  candidates neither of its plans runs. It runs on 7 frontier networks where none of the seven does.
- **Additions (S9, kept apart from the numbers above).** Twelve of the candidates with two more gate draws: the
  best generator is the same for every draw, the outcome class holds (no saving stays no saving, 85 to 93%
  stays there), and on two networks another draw puts MinFill's plan over the memory limit. Forty more RQC
  depths: 35% saved in the sum among the seven, set break-even 89; with the reference candidates, 89 networks:
  42% saved, break-even 63 (33 at 1 s limits), MinFill plus FlowCutter at 1 s 2.4 for the set, within one
  contraction on 13 networks and never on 53. The additions were not timed with the gate-order plan; 22 of the
  40 added depths are on grids of at most 22 qubits, where it is expected to be the fastest.

## S2. What was timed

Reference session `s1`: jobs 256848 to 256855, 15 December 2026, 22:10 to 23:28, eight tasks at once on DGX106
(GPUs 0 to 2), DGX109 (0 to 2) and DGX110 (0, 1), each GPU empty at the start (3 MiB, no process), a quick
calibration of the session first (26 s). 1313 timing records in 9.74 GPU-hours. Second session `s2`: jobs
256859 to 256861, 16 December, 02:03 to 02:46, 18 networks, each on another node than in `s1` (DGX109,
DGX110), 207 records in 1.64 GPU-hours. Tesla V100-SXM2-16GB, CuPy 14.2.0, code at `831555a` (`s1`) and
`0c8307b` (`s2`; the difference is in the collecting step). Occupancy at the two submissions: 10 and
14 of the 64 GPUs of the eight nodes up were allocated to other users (DGX101, DGX103, DGX104, DGX107, later
DGX106); DGX105 and DGX111 down, DGX108 drained, DGX102 excluded. `results/bl_sessions.csv` has one row per
task.

| `s1` | records | timed | out of memory | not run: memory over 15.8 GB | not run: over 52 labels |
|---|---|---|---|---|---|
| seven generators: distinct plans | 967 | 366 | 5 | 596 (with the next column) | |
| MinFill controls (middle, end) | 150 | 150 | 0 | | |
| extension: cotengra search | 196 | 88 | 5 | 103 (with the next column) | |
| all | 1313 | 604 | 10 | 532 | 167 |

92 of the 117 networks have at least one timed plan of the seven (the 75 whose MinFill plan runs and 17
frontier networks), 99 with the extension's plans. A timed plan takes 0.03 to 17.3 s per run (median 0.57 s).
Under the rule of section 5, 389 of the 454 timed plans got the full 50 repeats and 65 fewer (7 at 17.3 s). No
plan was over the 60 s limit.

**Noise** (`results/bl_res_noise.csv`):

| what is compared | pairs | median | 90th pct | 95th pct | max |
|---|---|---|---|---|---|
| the MinFill plan's three timings in a block, pairwise | 225 | 0.18% | 1.2% | 1.8% | 6.0% |
| ... MinFill under 1 s | 39 | 0.59% | 2.1% | 3.8% | 6.0% |
| ... MinFill 1 to 3 s | 135 | 0.16% | 0.9% | 1.6% | 2.7% |
| ... MinFill 3 s and more | 51 | 0.14% | 0.7% | 0.9% | 1.4% |
| a plan in `s2` against `s1` (another node) | 72 | 1.4% | 7.2% | 8.3% | 9.3% |
| the same, relative to the block's MinFill time | 64 | 0.6% | 3.5% | 4.1% | 5.1% |

Start to end of a block: +0.04% at the median. The rule with fewer repeats loses nothing: plans of 3 s and more
(24 repeats or fewer) agree better within a block than the shorter ones with 50. The open benchmark's 2.7%
(within a block) and 3.8% (relative, across sessions) hold here as 1.8% and 4.1%; 2.7% is used below as the
size from which two plans differ.

## S3. Strategies on the candidates

`results/bl_res_circuits.csv` (per network and strategy), `bl_res_strategies.csv` (sums). Definitions as in
[`ext-full-process.md`](ext-full-process.md): saving = MinFill's time minus the pick's; overhead = the
strategy's planning and selection seconds minus MinFill's planning seconds; break-even N* = overhead / saving
per network; for a set, summed overhead / summed saving (every network contracted N times, as one job). The
generators run one after another; warm-up, network build and transfers are left out for every strategy alike.
Every strategy here chooses among the seven generators' plans, and "saved", "fastest" and "never" are meant
among those; the gate-order plan (S11) is in none of them. The times in this section are the reference
session's (`s1`), except in the two sentences that name session `g1`.

- `minfill`: the MinFill plan.
- `best7`: all seven at the standard limits (10 s), the fastest of their plans that ran. An oracle among the
  seven: it needs the timings.
- `best7_1s`: the same with FlowCutter, Tamaki and Jdrasil at 1 s.
- `flops7`, `model7`: all seven; the plan with the fewest flops, or with the smallest predicted seconds (cost
  model, stored calibration `v100_a`, uncorrected), among the plans that compile and pass the 13 GB rule. No
  timing is used; compiling the plans is counted (0.1 to 0.5 s each). A pick that then doesn't run falls back to
  the MinFill plan.
- `mf_fc1`: MinFill and FlowCutter at 1 s, the faster of the two (an oracle of two); `mf_fc1_model`: the one the
  cost model predicts faster.

**The 49 arithmetic-bound candidates, among the seven generators' plans** (session `s1`; MinFill 118.9 s in
the sum; Girvan-Newman limit 30 s; S11 has `best7` re-timed in session `g1`, 46%, next to the best of eight):

| strategy | contraction, sum s | saved, sum | saved, median network | faster than MinFill's plan on | planning, sum s | median s | break-even of the set | of the median network | pays within 1 / 10 / 30 / 100 contractions | never |
|---|---|---|---|---|---|---|---|---|---|---|
| `minfill` | 118.9 | | | | 17 | 0.24 | | | | |
| `best7` | 63.6 | 47% | 66% | 37 | 2859 | 64.4 | **51** | 45 | 0 / 0 / 14 / 29 | 12 |
| `best7_1s` | 66.8 | 44% | 55% | 37 | 1527 | 37.7 | **29** | 40 | 0 / 12 / 24 / 33 | 12 |
| `model7` | 63.6 | 46% | 66% | 37 | 2859 | 64.4 | 53 | 47 | 0 / 0 / 13 / 29 | 12 |
| `model7_1s` | 68.1 | 43% | 55% | 37 | 1527 | 37.7 | 32 | 43 | 0 / 11 / 24 / 33 | 12 |
| `flops7` | 71.3 | 40% | 66% | 36 | 2859 | 64.4 | 62 | 50 | 0 / 0 / 13 / 29 | 13 |
| `mf_fc1` | 91.5 | 23% | 0% | 19 | 68 | 1.26 | **1.85** | never | 13 / 18 / 19 / 19 | 30 |
| `mf_fc1_model` | 91.5 | 23% | 0% | 19 | 68 | 1.26 | 3.1 | never | 9 / 18 / 18 / 19 | 30 |

With Girvan-Newman as it ran (up to 300 s) the contraction times are the same to 0.01 s (no plan of a run over
30 s is the fastest anywhere) and the planning more than doubles: `best7` 7153 s, break-even of the set 129
(median network 92); `best7_1s` 5821 s, 111.

How to read the two break-even columns. The set's number is what one job that contracts every network N times
needs; it is carried by the networks with the large savings. The per-network numbers are spread widely:

| strategy | networks with a saving | N*: smallest | 10th pct | quartile | median | quartile | 90th pct | largest |
|---|---|---|---|---|---|---|---|---|
| `best7` | 37 of 49 | 10.9 | 20 | 24 | 34 | 63 | 149 | 1036 |
| `best7_1s` | 37 | 2.6 | 5.7 | 8.4 | 15 | 49 | 95 | 205 |
| `mf_fc1` | 19 | 0.31 | 0.5 | 0.5 | 0.8 | 1.0 | 1.2 | 15 |

- With all seven at the standard limits no network pays within 10 contractions: the smallest N* is 10.9
  (RQC_5_5_42: 3.49 s against 0.24 s, 35.6 s of planning). At 1 s limits 12 networks pay within 10.
- The saving is all or nothing more than it is gradual: a quarter of the networks save under 4%, the median 66%,
  a quarter over 87%. The fastest plan among the seven's is FlowCutter's on 13 networks, MinFill's on 12,
  Jdrasil's and Tamaki's on 9 each, `minfillbg_mrs`' on 5, Girvan-Newman's on 1.
- **`mf_fc1` pays within one contraction on 13 networks** (N* 0.31 to 0.95: RQC 5x5 depth 34 and 42, 5x6, 4x6,
  3x8 depth 43 and 52, 3x9, 3x11, 3x12 depth 42, 2x12 depth 70, 7x9, 8x12, 10x10; savings 52 to 94%) and within
  1.25 on five more. FlowCutter's 1 s plan ran on 20 of the 49 networks and is faster than MinFill's on 19; on
  the other 29 it doesn't fit. Against `best7` it keeps 50% of the saving for 1.8% of the planning overhead
  (`best7_1s`: 94% for 53%). The cost model picks the faster of the two on all 49; its break-even is higher
  (3.1) because compiling both plans is counted.
- The other cheap pair, measured later (S11): MinFill plus the gate-order plan saves 54% on the same 49
  networks (session `g1`) for about a millisecond of extra planning per network. It does so mostly on other
  networks than `mf_fc1`: FlowCutter's 1 s plan helps on the wider, shallower grids, gate order on the deep
  narrow ones. The two were timed in different sessions and were not evaluated together.
- By size. Up to 2000 tensors (25 networks): `best7` saves 74% in the sum (87% at the median), set break-even
  34; `best7_1s` 68%, 14; `mf_fc1` 62%, **0.9**. Over 2000 tensors (24 networks, the deep grids of 16 to 24
  qubits): `best7` 30%, 77 (median network 150); `mf_fc1` 0.1%. The 30% and the break-even of 77 are a
  statement about the seven generators, not about what can be saved there: with the gate-order plan added,
  the best of eight saves 69% on these 24 networks (session `g1`, where `best7` saves 30% as well), and the
  plan that does it needs no generator (S11).

**The other candidates and the near networks, among the seven generators' plans** (Girvan-Newman limit 30 s;
the gate-order plan was not timed on the small-step and near networks):

| group | networks | MinFill, sum s | `best7`: saved, sum | break-even of the set | `best7_1s` | `mf_fc1` |
|---|---|---|---|---|---|---|
| long chains of small steps (GHZ 4, Grover 2, pricing call 3, QWalk 1, RQC 4x4 depth 464) | 11 | 30.4 | 8% | 448 | 1%, 1832 | 0%, never |
| near (the slowest fitting networks of the families without a candidate) | 15 | 6.1 | 45% | 238 | 38%, 122 | 25%, 10 |
| all 60 candidates | 60 | 149.3 | 39% | 68 | 35%, 42 | 18%, 2.6 |

- Small steps: Tamaki's plan is 9 to 12% faster than MinFill's on three GHZ networks, Jdrasil's 21% on the
  27-qubit pricing call (the one with a share of large steps); elsewhere under 5%. Planning costs 67 to 129 s
  there with the limit, 330 to 400 s without.
- Near: QFT_28 and QFT_29 save 82 and 87% with Girvan-Newman's plan (N* 69 and 43), QFT_IQFT 60 to 74%,
  QFT_qasm 27 to 50%, QNN 11 to 23%; the small networks of the other families nothing.

**Predicted against measured** (`results/bl_res_predicted.csv`; stage 1's size list against the reference
session, 49 arithmetic-bound candidates): the MinFill time was predicted 9.1% low uncorrected (4.9 to 13.9%),
so the factor 1.12 used for the budget was right to 3%. The predicted saving differs from the measured one by
0.6 points at the median; the predicted best generator is the measured one on 46 of 49. On the 37 networks
with a measured saving the predicted break-even (Girvan-Newman as it ran, 300 s) has median 39.3 against the
measured 39.7; the measured one is within 10% of the predicted on 28 and within 20% on 36 (the other is RQC
3x6 depth 362, a 4% saving: 4723 against 2707). The one large miss is RQC_3_7_99: Jdrasil's plan, predicted to
save 65%, ran out of memory at 12.1 GB (S6).

## S4. Where MinFill's plan doesn't fit

`results/bl_res_frontier.csv`. 42 networks whose MinFill plan doesn't fit; none has a MinFill time, so there is
no saving or break-even: among the seven, selection decides whether one of their plans runs. A plan outside
the seven, the gate-order plan, fits on 17 of the 42 and ran on all 17, on 9 of them where no plan of the
seven ran (S11).

| family | networks | a plan of the seven ran on | fastest plan, s (generator) | planning of the seven, s (Girvan-Newman limit 30 s) |
|---|---|---|---|---|
| QFT | 6 (31 to 43 qubits) | 4: 31, 34, 36, 38 | 0.14, 0.21, 0.49, 1.10 (`gn`) | 40 to 58 |
| QFT_IQFT | 6 (25 to 37) | 0 | | 37 to 72 |
| QFT_qasm | 6 (35 to 40) | 3: 35, 36, 38 | 0.40, 0.75 (`jdrasil`), 0.79 (`minfill_mrs`) | 72 to 73 |
| RQC | 24 on 12 grids | 10 | 0.18 to 0.54 on 3x9 depth 52, 4x7 depth 42, 5x5 depth 44, 7x7 depth 30; 1.2 and 1.5 on 6x6 depth 34 and 5x5 depth 54 (all `fc`); 3.8 to 9.2 on 4x5 depth 294 and 480, 3x7 depth 205 and 327 (`tamaki`) | 36 to 78 |

17 networks ran a plan of the seven (16 at the standard limits; on RQC 3x7 depth 205 only Tamaki's 1 s plan),
as stage 1 predicted for 15, plus RQC 7x7 depth 30 (13.04 GB, over the rule's 13.0) and 3x7 depth 205. One
attempted plan ran out of memory (Jdrasil at 1 s on QFT_qasm_36). The cost model's pick is the plan that ran on
15 of the 16. On the QFT networks Girvan-Newman is the only or the fastest generator that fits and takes 7 to
20 s, inside the 30 s limit.

## S5. The cost model on these plans

`results/bl_res_model.csv`, `bl_res_ranking.csv`. 454 timed plans (the seven's 366 and the extension's 88).
Predicted / measured - 1, median, by calibration: stored `v100_a` (made on 15 December on DGX103, uncorrected),
and the quick calibration made at the start of each session on its own GPU:

| plans | n | stored calibration | 10th to 90th pct | session's quick calibration |
|---|---|---|---|---|
| small steps (under 30% of the predicted time beyond the grid) | 281 | -10.3% | -16.7% to -7.0% | -2.1% |
| large steps | 173 | -10.0% | -36.7% to -5.3% | -7.9% |
| large steps, by generator: `mf` | 56 | -8.9% | -12.3% to -6.0% | -5.3% |
| `fc` | 14 | -10.6% | -15.2% to -4.8% | -7.3% |
| `jdrasil` | 32 | -9.0% | -13.2% to -6.0% | -5.5% |
| `minfill_mrs` | 14 | -10.9% | -15.3% to -8.2% | -8.8% |
| `minfillbg_mrs` | 9 | -8.4% | -11.2% to -4.7% | -7.1% |
| `gn` | 3 | -7.1% | | -2.6% |
| `tamaki` | 22 | **-36.3%** | -38.0% to -10.4% | -42.4% |
| extension: cotengra search, flops objective | 13 | -20.6% | -57.6% to -5.8% | -16.3% |
| extension: cotengra search, seconds objective | 10 | -35.2% | -55.0% to -4.7% | -37.9% |

- The answer to "do other generators' plans show MinFill's bias beyond 2^36 multiply-adds": yes for five of the
  six (-7 to -11%, MinFill's -9%), which is the matrix-product price found in section 3. No for Tamaki's.
- **Tamaki's plans on the deep narrow grids are a kind of plan the probes didn't have.** They contract the
  network along the circuit: hundreds of steps that each combine a tensor of 2^27 or 2^28 elements with one of
  4 or 8 elements (2^28 to 2^29 multiply-adds a step). Their time is in the per-element terms (`copy:el`,
  `bgemm:in_el`, `bgemm:out_el`, `mul:el`), priced on arrays of up to 2^26 elements, and they are predicted 36
  to 38% low, uniformly (eleven plans between -36% and -38%). Two single plans are further off (Tamaki on RQC 4x9
  depth 31: -76%, one step with a 2^28-element operand contracted over 24 labels to 32 elements; on QNN_26:
  -59%). A session calibration doesn't change this; a calibration grid with arrays of 2^27 to 2^29 elements
  would be the test (section 3).
- The stored calibration is 10% low on small-step plans too in these sessions, and the session's own removes
  it (-2%): that part is the host's speed on the day and node (three tasks per node here).
- **Ranking** (networks with at least three timed plans of the seven; regret = time of the pick / time of the
  fastest - 1):

| group | networks | slowest / fastest plan, median | Spearman, model / flops | model's pick is the fastest | mean regret, model / flops |
|---|---|---|---|---|---|
| arithmetic-bound candidates | 37 | 5.3 | 1.00 / 1.00 | 92% | 0.1% (largest 2.4%) / 15% |
| small-step candidates | 11 | 1.27 | 0.83 / 0.50 | 82% | 0.5% / 8.5% |
| near | 15 | 1.38 | 0.93 / 0.20 | 67% | 0.3% / 148% |

  The plans of an arithmetic-bound network differ by a factor of 5, and the model orders them without error at
  the median, Tamaki's bias included (a plan 36% slower than predicted is still far from its neighbours). The
  flop count orders them as well and picks worse: its pick is 15% slower on average. With the session's quick
  calibration the model's regret on the arithmetic-bound networks is 1.6% (largest 52%): the quick grid has few
  large steps.

## S6. Memory: how the 13 GB rule holds

`results/bl_res_memory.csv`; the distinct plans attempted in `s1` (454 ran, 10 ran out of memory), by the
count with copies:

| count with copies | MinFill's plans: ran / out of memory | other generators' (the seven): ran / out of memory | extension: cotengra search |
|---|---|---|---|
| up to 8 GB | 38 / 0 | 247 / 0 | 78 / 0 |
| 8 to 11 GB | 24 / 0 | 38 / 0 | 4 / 0 |
| 11 to 13 GB | 13 / 0 | 4 / 4 | 6 / 4 |
| 13 to 13.65 GB | | 2 / 0 (13.04, 13.13) | |
| 13.65 to 15.8 GB | | 0 / 1 (14.2) | 0 / 1 (14.0) |

- For MinFill's plans the rule holds as in stage 1 (13 more plans between 11 and 13 GB ran).
- For the others it doesn't: between 11 and 13 GB 10 ran and 8 ran out of memory, all eight at 12.0 to 12.15 GB
  (8 to 9.6 GB of live tensors and a counted copy of 2.5 to 4 GB; Jdrasil on QFT_qasm_36 and RQC 3x7 depth 99,
  FlowCutter on GROVER_13, `minfill_mrs` on RQC 4x4 depth 382, four of the extension's). The count misses something these
  steps allocate; which step, was not profiled. **Below 11 GB every one of the 429 attempted plans ran**, so
  11 GB is the limit that held for all generators here, and 13 GB the one for MinFill's plans.
- What it cost the selectors: one failed pick in 49 (`model7` and `flops7` on RQC 3x7 depth 99, falling back to
  MinFill). An out-of-memory attempt takes seconds.

## S7. Extension: cotengra search

Not one of the paper's seven generators; everything in this section is the extension. `bl_ext_cotengra.py`,
Slurm array 256830 (16 tasks of 8 CPUs on DGX109 and DGX110, 5.0 task-hours); plans in
`results/bench_large_v1_ext_cotengra/`, tables `results/bl_ext_cotengra_planning.csv`,
`results/bl_res_cotengra.csv`, `bl_res_cotengra_summary.csv`. The plans were timed in the same blocks as the
seven's.

cotengra 0.8.3's hyper-optimiser with its defaults in this environment (methods `greedy` and `labels`, since
KaHyPar is not installed; subtree reconfiguration on; one process) on the network in hyperindex form, two
searches per network, each given the planning time of the seven on that network (standard limits,
Girvan-Newman up to 30 s; 64 s at the median):

- `cotengra_flops`: cotengra's default objective;
- `cotengra_seconds`: a trial is scored by the run time this project's cost model predicts for its tree as
  the executor would run it, with a penalty if it doesn't pass the 13 GB rule. The subtree reconfiguration
  inside a trial still minimises flops (cotengra's dynamic programming only knows its own costs), so the
  objective chooses between trials and steers the hyper-parameters; `CostModel.pair_cost` is not used.

On 98 networks: the 49 arithmetic-bound candidates, 7 near networks and the 42 frontier networks. **The time
was equal in the request, not in the outcome**: a search ends after the trial that passes its limit, trials
take 5 to 20 s here (cotengra runs in pure Python), so a search made 5 trials at the median (1 to 10) and took
73 s against a budget of 64 s (17% over at the median, 5.7 times on the largest networks). The planning times
in the tables are the measured ones.

| | 49 candidates: plan passes the rule / ran | faster / slower than the best of seven (2.7%) | sum of times where it ran: cotengra / best of seven / MinFill | 42 frontier networks: ran | ran where none of the seven did |
|---|---|---|---|---|---|
| flops objective | 30 / 28 | 14 / 9 | 12.1 / 17.8 / 50.6 s | 12 | 7 |
| seconds objective | 30 / 29 | 17 / 7 | 15.9 / 24.4 / 62.8 s | 7 | 3 |

- Where a cotengra plan runs it is often better than the best of seven: on the 28 and 29 candidates its plans
  take two thirds of the best-of-seven time in the sum. But on 14 of the 49 candidates neither search gives a
  plan that runs (the seven always have MinFill's), and the two searches together cost 8046 s of planning on
  the 49 against the seven's 2859 s.
- Taking the faster of the two cotengra plans: faster than the best of seven on 22 candidates, slower on 7,
  none on 14.
- The seconds objective against the flops objective, on the 22 candidates where both ran: faster on 11, slower
  on 2, median ratio 0.97. With five trials a search the objective chooses among five trees; this is a weak
  test of the objective, and the two searches don't see the same trees.
- On the frontier, cotengra's plans ran on 7 networks where no plan of the seven did: QFT_IQFT_25 and _28
  (0.57 s), QFT_qasm_37, _39, _40 (0.37 to 0.80 s), RQC 3x8 depth 67 (3.9 s), RQC 5x10 depth 33 (0.21 s).
- The cost model is 21 to 35% low on cotengra's large-step plans (S5), so the seconds objective searched with
  a biased price.

## S8. Limits of the reference set

- One GPU model, one executor, one night; the second session is the same night on other nodes. Three tasks
  shared a node in the reference session.
- RQC networks are one gate draw (seed 42); S9 has two more draws for twelve of them.
- The break-even counts planning as it was measured on compute nodes with 8 tasks per node, one generator
  after another; the anytime solvers' plans depend on that machine and load.
- `best7` and `mf_fc1` are oracles (the fastest plan that ran). `model7` and `mf_fc1_model` are what can be
  had without timing; they are within 0.01 s and 0.03 s of the oracles in the sum.
- The memory rule failed for other generators' plans between 11 and 13 GB; the cause is not established.
- The extension's searches had 1 to 10 trials each; with KaHyPar or cotengra's compiled back end the outcome
  would differ.

## S9. Additions after the reference session: other gate draws, more depths

The reference session left hours of the budget unused, and the user approved two additions, kept apart from the
reference numbers above. `experiments/bl_additions.py` chose 64 networks by rules fixed before any of them was
planned or timed (`results/bl_add_circuits.csv`):

- **Other gate draws (24 networks).** Twelve of the reference set's arithmetic-bound RQC candidates, built
  again with seeds 1 and 2 (`<name>[seed=k]`, own network records; the reference set is seed 42). The twelve
  span the measured outcomes: by the `best7` saving in the reference session, four with no faster plan (under
  2.7%), four in the middle (30 to 75%), four with a large saving (85% and more); within each class sorted by
  MinFill time and taken evenly spaced.
- **More depths (40 networks, seed 42)**, from stage 1's sweep by its predictions alone: (a) on each of the
  eight grids of at most 24 qubits with several fitting depths of a second or more (2x9, 2x10, 2x11, 2x12, 3x6,
  3x7, 4x4, 4x5), three more depths, evenly spaced in log predicted seconds (24 networks, 1.0 to 5.0 s
  predicted); (b) of the grids with no network in the reference list, the sixteen whose slowest fitting MinFill
  plan is predicted slowest, that network each (0.6 to 1.0 s predicted; fifteen wider grids from 3x10 to 9x9,
  and 2x8). Two of the (a) networks had their MinFill plan timed in stage 1's probes (RQC 3x7 depth 82, 2x11
  depth 199); no other plan of any of the 64 had been timed.

Same procedure as the reference session. Planning: Slurm array 256862 (16 tasks of 8 CPUs on DGX109 and DGX110,
load 8.4 at the median, Girvan-Newman stopped at 300 s on 12 networks, 5.2 task-hours; 640 runs, 534 distinct
plans). Timing: session `a1`, jobs 256878 to 256885, 16 December, 02:59 to 03:53, four tasks each on DGX109 and
DGX110 (GPUs 0 to 3, empty at the start), 656 timing records (273 plans timed, 2 out of memory, 259 not run,
122 MinFill controls) in 6.75 GPU-hours. Data: `results/bench_large_v1_additions/`; tables
`results/bl_add_planning.csv`, `bl_timings_add.csv`, `bl_res_add_*.csv`, `bl_res_seeds.csv`,
`bl_res_combined.csv`. The extension (cotengra search) was not run on the additions.

**Other gate draws** (`results/bl_res_seeds.csv`; `best7`, Girvan-Newman limit 30 s; saving against MinFill):

| network | seed 42: MinFill s, best, saving | seed 1 | seed 2 | best generator the same | saving within 10 points |
|---|---|---|---|---|---|
| RQC 2x10 depth 481 | 3.18, `mf`, 0% | 3.44, `mf`, 0% | 3.18, `mf`, 0% | yes | yes |
| RQC 2x11 depth 318 | 7.66, `mf`, 0% | MinFill's plan doesn't fit (16.0 GB), no plan of the seven does | 7.07, `mf`, 0% | yes (two draws) | yes |
| RQC 4x5 depth 108 | 2.07, `mf`, 0% | 1.95, `mf`, 0% | 2.26, `mf`, 0% | yes | yes |
| RQC 4x5 depth 133 | 1.10, `mf`, 0% | MinFill's doesn't fit (18.1 GB); `jdrasil` runs, 1.30 s | MinFill's doesn't fit; `jdrasil`, 1.20 s | no MinFill time to compare | |
| RQC 2x9 depth 303 | 1.09, `tamaki`, 35% | 0.91, `tamaki`, 21% | 1.06, `tamaki`, 33% | yes | no |
| RQC 2x9 depth 417 | 3.26, `jdrasil`, 68% | 2.72, `jdrasil`, 43% | 2.71, `jdrasil`, 54% | yes | no |
| RQC 5x11 depth 27 | 1.42, `jdrasil`, 63% | 1.36, `jdrasil`, 58% | 1.39, `jdrasil`, 66% | yes | yes |
| RQC 4x5 depth 258 | 7.49, `tamaki`, 55% | 6.67, `tamaki`, 51% | 8.04, `tamaki`, 59% | yes | yes |
| RQC 5x10 depth 22 | 1.12, `jdrasil`, 87% | 1.03, `jdrasil`, 86% | 0.98, `jdrasil`, 86% | yes | yes |
| RQC 3x8 depth 52 | 1.41, `fc`, 90% | 1.40, `fc`, 89% | 1.39, `fc`, 89% | yes | yes |
| RQC 3x9 depth 51 | 2.21, `fc`, 91% | 1.42, `fc`, 85% | 2.18, `fc`, 91% | yes | yes |
| RQC 5x5 depth 42 | 3.49, `fc`, 93% | 3.33, `fc`, 92% | 3.32, `fc`, 92% | yes | yes |

- **The best generator is the same for every draw** on all eleven networks with a MinFill time in more than one
  draw. The classes hold: no faster plan stays no faster plan, a large saving stays within 6 points (85 to 93%);
  the two middle networks on the 2x9 grid move by 14 and 25 points.
- The MinFill time itself moves with the draw by up to 20% on most networks and by a factor of 1.56 on one (3x9
  depth 51: 2.21, 1.42, 2.18 s), and **on two of the twelve networks another draw puts MinFill's plan over the
  memory limit** (16.0 and 18.1 GB against 10.9 and 10.1 GB with seed 42). So the list of what fits belongs to
  the draw; the outcome class of a grid and depth, on this sample, doesn't.
- Break-even per network (`best7`) stays within a factor of about two across draws (RQC 5x5 depth 42: 10.9, 11.4,
  11.5; 2x9 depth 417: 34, 66, 52). For the 21 networks with a MinFill time: 46% saved in the sum (session
  `a1`, these 21 networks; not the 46% of the reference set in session `g1`), set
  break-even 44 (`best7`), 20 (`best7_1s`), 1.6 (`mf_fc1`, which pays within one contraction on 6).

**More depths** (`results/bl_res_add_strategies.csv`; MinFill ran on all 40; Girvan-Newman limit 30 s):

| | networks | MinFill, sum s | `best7`: saved, sum (median) | no faster plan | break-even of the set (median network) | `best7_1s` | `mf_fc1`: saved, break-even of the set, pays within 1 / 10 |
|---|---|---|---|---|---|---|---|
| (a) narrow grids, 16 to 24 qubits | 24 | 59.0 | 25% (16%) | 11 | 108 (95 of the 13 with a saving) | 30%, 52 | 1.3%, 33, 0 / 1 |
| (b) grids not in the list | 16 | 13.6 | 77% (82%) | 0 | 62 (57) | 76%, 21 | 75%, 1.6, 0 / 16 |
| all 40 | 40 | 72.6 | 35% (47%) | 11 | 89 (89) | 39%, 40 | 15%, 3.8, 0 / 17 |

- The two rules fall on the two sides found in the reference set. On the narrow deep grids MinFill's plan is
  the fastest that fits on 11 of 24 networks, and where there is a saving it is Jdrasil's, Tamaki's or FlowCutter's plan and
  costs 43 to 79 s of planning. On the wider grids every network has a much faster plan (FlowCutter's on 5 at
  10 s and on 9 at 1 s, Jdrasil's on 7), and FlowCutter's 1 s plan alone gets 75% of the MinFill time back; with
  a MinFill time of 0.6 to 1 s it needs 1.6 contractions to pay for its 1.2 s, so it pays within ten on all 16
  and within one on none.
- The cost model's pick takes 47.49 s in the sum, the oracle 47.49 s; no pick failed.
- Memory: all 61 MinFill plans up to 13 GB ran (reference and additions together: 136 of 136). Of the other
  generators' plans, the 6 between 11 and 13 GB ran here (reference and additions together: 16 ran, 8 out of
  memory); the two that ran out of memory were at 15.2 and 15.5 GB.
- The cost model: -10.5% at the median on large-step plans, MinFill's -9.7%, Tamaki's -17% (a tenth of them
  under -37%); as in S5.
- Noise within a block: 0.16% at the median, 0.55% at the 95th percentile, largest 1.2% (183 pairs).

**Combined** (`results/bl_res_combined.csv`): the reference set's 49 arithmetic-bound candidates and the 40
added depths, 89 networks, one gate draw each (seed 42). The networks with other draws are repeats of reference
networks and are not in these sums.

| strategy | contraction, sum s (MinFill 191.5) | saved, sum | median network | planning, median s | break-even of the set | of the median network | pays within 1 / 10 / 30 / 100 | never |
|---|---|---|---|---|---|---|---|---|
| `best7` | 111.1 | 42% | 63% | 58.2 | 63 | 64 | 0 / 0 / 16 / 51 | 23 |
| `best7_1s` | 111.4 | 42% | 55% | 31.4 | 33 | 35 | 0 / 14 / 42 / 58 | 23 |
| `model7` | 111.1 | 42% | 63% | 58.2 | 65 | 66 | 0 / 0 / 15 / 51 | 23 |
| `flops7` | 123.4 | 36% | 63% | 58.2 | 77 | 67 | 0 / 0 / 15 / 51 | 24 |
| `mf_fc1` | 153.1 | 20% | 0% | 1.23 | 2.4 | never | 13 / 35 / 36 / 36 | 53 |

Among the seven generators' plans, the picture of the reference set stands with the additions: about four
tenths of the MinFill time saved in the sum by the seven; a set-level break-even of 63 contractions at the
standard limits and 33 at 1 s limits (51 and 29 on the reference set alone, 89 and 40 on the added depths
alone, which hold more of the narrow grids); a quarter of the networks where no fitting plan of the seven
beats MinFill's; and MinFill plus FlowCutter at 1 s paying within ten contractions on 35 of 89 networks,
within one on 13, and never on 53. With Girvan-Newman as it ran (300 s), the `best7` break-even of the 89 is
154.

That picture is of the seven only. 22 of the 40 added depths are on grids of at most 22 qubits (21 of the 24
of rule (a), and the 2x8 grid of rule (b)), where the gate-order plan is expected to be the fastest, as it
is on 24 of the 29 reference networks of that size (S11). The additions were not timed with it, so these
sums have no best-of-eight counterpart.

## S10. GPU time, and what is not established

| | jobs | GPU-hours |
|---|---|---|
| stage 1 probes | 256807, 256810, 256811, 256829 | 0.41 |
| reference session `s1` | 256848 to 256855 | 9.74 |
| second session `s2` | 256859 to 256861 | 1.64 |
| additions `a1` | 256878 to 256885 | 6.75 |
| all | | **18.54** of 30 |

CPU (compute nodes, 8 CPUs a task): sweeps about 0.3 task-hours, planning of the 117 networks 4.9, of the 64 added
5.2, the extension's searches 5.0.

Not established, beyond the limits in S8: the savings on other GPU models or executors; the 10 to 60 s range
(needs slicing); what the three anytime solvers return under other loads or seeds of their own; why the other
generators' plans run out of memory between 11 and 13 GB by the count; the per-element prices beyond 2^26
elements that Tamaki's plans need; whether the outcome classes hold across gate draws on more than these twelve
networks.

## Reproduce (stage 2)

    P="PYTHONPATH=src .venv/bin/python"
    $P experiments/bl_generate.py collect --raw results/raw/bl/gen1 --dataset results/bench_large_v1
    $P experiments/bl_ext_cotengra.py circuits
    sbatch --array=0-15 -p normal -t 01:30:00 --cpus-per-task=8 scripts/slurm/bl_run.sbatch \
        experiments/bl_ext_cotengra.py run --out results/raw/bl/ext_cotengra                         # 256830
    $P experiments/bl_ext_cotengra.py collect --raw results/raw/bl/ext_cotengra
    $P experiments/bl_time.py inventory
    sbatch -p nchc,normal --exclude=DGX102 -w <node> -t 03:30:00 scripts/slurm/bl_time.sbatch s1 --shard <0..7>   # 256848-256855
    sbatch -p nchc,normal --exclude=DGX102 -w <another node> -t 02:00:00 scripts/slurm/bl_time.sbatch s2 --circuits <list>   # 256859-256861
    $P experiments/bl_time.py collect --raw results/raw/bl/time1
    $P experiments/bl_results.py                       # the reference set; with the additions' tables present, those too
    $P experiments/bl_additions.py select              # needs results/bl_res_circuits.csv of the reference session
    BL_TAG=gen_add sbatch --array=0-15 -p normal -t 02:00:00 scripts/slurm/bl_generate.sbatch --gn-limit 300 \
        --circuits-file results/bl_add_circuits.csv                                                   # 256862
    $P experiments/bl_generate.py collect --raw results/raw/bl/gen_add --out results/bl_add_planning.csv \
        --dataset results/bench_large_v1_additions
    A="--dataset results/bench_large_v1_additions --ext --circuits-file results/bl_add_circuits.csv"
    $P experiments/bl_time.py inventory $A --sizes results/bl_add_planning.csv --sessions a1 --tag _add
    BL_TAG=time_add sbatch -p nchc,normal --exclude=DGX102 -w <node> -t 03:00:00 scripts/slurm/bl_time.sbatch a1 \
        --shard <0..7> $A --shards-file results/bl_time_shards_add.csv                                # 256878-256885
    $P experiments/bl_time.py collect --raw results/raw/bl/time_add $A --tag _add
    $P experiments/bl_results.py

The second session's circuits per job are in `results/bl_sessions.csv` and `bl_timings.csv` (session `s2`): each
network ran on another node than in `s1`. Loading and checking the datasets needs none of this:

    from qctn.bench import Dataset
    for d in ("bench_large_v1", "bench_large_v1_ext_cotengra", "bench_large_v1_additions"):
        assert Dataset.load(f"results/{d}").validate() == []

## S11. Extra baseline: the gate-order plan

Not one of the paper's seven generators, and kept apart from them: "extra baseline: gate-order plan" in every
table and record. The numbers of S1 to S10 are unchanged; they compare the seven generators' plans with each
other and with MinFill's. Their wording was changed after this section's result to say so (S1, S3, S4, the
"Combined" part of S9, and four marked passages of stage 1), and S1, S3, S4 and S9 point here. This section
adds one plan that needs no generator.

**The plan** (`experiments/bl_gate_order.py`, `gate_order_steps`): contract the input vectors into one tensor,
then every gate tensor in circuit order, then the output vectors. The running tensor is the state vector (2^n
elements, with the gate's bond as one more axis between the two halves of a two-qubit gate). It follows from the
circuit; writing its steps down takes 0.4 to 4.2 ms (median 0.9 ms) on the 91 networks here. Three workers on
approximate contraction found by sizes and the cost model that this plan should beat every plan of the seven on
the deep narrow random circuits; this section is the measurement.

Data: `results/bench_large_v1_ext_gate_order/` (its own dataset: 91 networks, a `gate_order` plan record each,
copies of MinFill's and the best-of-seven plan records, 253 timing records), `results/bl_gate_order_plans.csv`
(sizes), `bl_gate_order_timings.csv`, `bl_res_gate_order*.csv`. Code: `bl_gate_order.py`,
`bl_gate_order_analyze.py`; tests in `tests/test_bl.py` (same amplitude as MinFill's plan in both modes on RQC
3x3 depth 12, QFT_6 and GHZ_5).

**What was timed.** The 49 arithmetic-bound candidates of the reference set and the 42 frontier networks. Per
network one block on one GPU, hyperindex mode: MinFill's plan (where it ran in the reference session), the
fastest plan of the seven from the reference session (`best7`, Girvan-Newman limit 30 s; one timing where that
plan is MinFill's), and the gate-order plan. Then, later in the same session on the same GPU, the gate-order
plan in dense mode. Session `g1`: jobs 259761 to 259764, 21 December 2026, 21:08 to 21:48, on DGX103, DGX101
(two tasks) and DGX104, 8 CPUs each, 2.53 GPU-hours, no block left out. Pilot `p1`: job 259739 on DGX110, three
networks, 0.28 GPU-hours. 2.81 GPU-hours in all.

Where this differs from the reference session's procedure, and which numbers it touches:

- **Repeats.** MinFill's plan, timed in full in the reference session, got 30 s of measured time here instead
  of 120 (at least 5 repeats): all 49 MinFill timings have 5 to 27 repeats. The other plans got 60 s instead
  of 120, which changes nothing below 1.2 s a run: 6 of the best-of-seven timings and 11 of the gate-order
  timings in each mode on the reference set have fewer than 50 repeats (columns `*_n` of
  `bl_res_gate_order.csv`; at 27 and 28 qubits 5 or 6).
- **Dense mode only up to 25 qubits**; the one dense number at 28 qubits is the pilot's.
- **The hosts were loaded.** Every node had other users' jobs: load average 18 to 30 on 80 CPUs during `g1`
  (8 CPUs granted, logged at the start, after every block and at the end), 38 during the pilot (2 CPUs). MinFill's
  plans took 2.6% longer than in the reference session at the median, the best-of-seven plans 10.9% longer
  (37 reference networks where that plan is not MinFill's; up to 29%). The gate-order plan is the most
  host-bound of the three (thousands of small calls), so its times here are, if anything, high. No quiet-node
  timing of it exists.
- At the start of each `g1` task `nvidia-smi` showed 70 to 100% utilisation on the GPU with 0 to 3 MiB in use
  and no process; the task's own check seconds later read 0%, a temperature of 48 to 56 C and the full clock
  (1530 MHz). That is a card another job had just released: the utilisation figure is an average over the
  last sample period. The first block of each task is not slower than the rest (MinFill against the reference
  session: +1.9 to +4.5% in the first blocks, +2.6% at the median overall).

**Check.** In every block the gate-order plan gives the amplitude of the other plans to within 8e-5 relative
(complex64), in both modes.

### The reference set, both ways

`results/bl_res_gate_order_summary.csv`, `bl_res_gate_order_strategies.csv`; 49 networks, times of session
`g1` (MinFill 122.3 s in the sum against 118.9 s in the reference session `s1`; the best of seven saves 46%
here and 47% there, the same plans timed twice).

| | contraction, sum s | saved against MinFill | planning, sum s | break-even of the set | of the median network | never pays |
|---|---|---|---|---|---|---|
| MinFill | 122.3 | | 17 | | | |
| best of seven (as in S3, re-timed here) | 66.3 | 46% | 2859 | 51 | 45 | 12 |
| **best of eight: the seven and gate order** | **31.4** | **74%** | 2860 | 31 | 32 | 0 |
| MinFill and gate order, the faster of the two | 56.7 | 54% | 17.2 | under 0.01 | | 13 |
| the same, picked by the cost model | 56.8 | 54% | 17.2 | under 0.01 | | 13 |
| gate order alone, on the 39 networks where it fits (MinFill 105.7 s there) | 50.0 | 53% | 0.07 | | | 3 slower than MinFill |

- **The gate-order plan is the fastest plan on 25 of the 49 networks**, one of the seven's on 22 (on 10 of
  those the state vector doesn't fit), and 2 are ties within 2.7%. It is faster than MinFill's plan on 36 of
  the 39 networks where it runs.
- With it, the best plan per network takes 31.4 s in the sum instead of 66.3 s: the seven generators' best
  plans leave half of the reachable time on the table on this set. With the gate-order plan in the faster of
  its two modes the sum is 24.0 s.
- Adding it to MinFill alone costs a millisecond of planning and saves 54% of the MinFill time in the sum,
  more than the best of seven (46%) for 2859 s of planning. It pays from the first contraction on the 36
  networks where it is faster. The cost model picks the right one of the two on 48 of 49 networks.
- The seven's break-even improves when gate order is in the set (31 instead of 51) only because the savings
  are larger; the planning seconds are the seven's.

**By qubits** (reference set; gate order in hyperindex mode against the fastest of the seven in the same block):

| qubits | networks | gate order fastest / seven fastest / tie | gate order time over best of seven: median (range) | over MinFill, median | MinFill, sum s | best of seven | best of eight | dense over hyperindex, median |
|---|---|---|---|---|---|---|---|---|
| 16 to 18 | 11 | 9 / 0 / 2 | 0.94 (0.48 to 1.00) | 0.46 | 26.7 | 14.3 | 11.5 | 0.55 |
| 19 to 22 | 18 | 15 / 3 / 0 | 0.36 (0.17 to 1.41) | 0.24 | 56.0 | 42.4 | 12.7 | 0.73 |
| 24, 25 | 9 | 1 / 8 / 0 | 6.7 (0.50 to 13.6) | 0.70 | 20.7 | 6.8 | 4.3 | 1.95 |
| 27 | 1 | 0 / 1 / 0 | 49 | 5.1 | 2.3 | 0.24 | 0.24 | |
| 30 to 100 | 10 | state vector doesn't fit | | | 16.6 | 2.7 | 2.7 | |

- **The boundary is between 22 and 24 qubits.** Up to 22 qubits (29 networks: the deep grids 4x4, 2x9, 3x6,
  4x5, 2x10, 3x7, 2x11, and the two random circuits) gate order is the fastest on 24, ties on 2 and loses on
  3 (the two random circuits and RQC 2x11 depth 101, by 8 to 41%). On the 20 to 22 qubit grids it is 1.6 to 6
  times faster than the best of seven (RQC 4x5 depth 258: 0.85 s against Tamaki's 3.37 s and MinFill's 7.63 s).
  At 16 and 18 qubits it is level with the best of seven (0.94 at the median) and twice as fast as MinFill.
- From 24 qubits up the seven win where they have a good plan: FlowCutter's or Jdrasil's plan is 3.7 to 14 times
  faster than gate order on 8 of the 9 networks of 24 and 25 qubits and 49 times at 27. The exception is RQC
  2x12 depth 133, where MinFill's own plan is the best of seven (4.93 s) and gate order takes 2.48 s.
- These are the two regimes of S3 seen from the other side. The networks over 2000 tensors, where the seven
  saved 30% at a break-even of 77, are the deep narrow grids: there the best of eight saves 69%, and the plan
  that does it is free. On the networks of up to 2000 tensors the seven's saving stands (73% against 84% with
  gate order added; gate order is the fastest on 5 of those 25).
- Dense against hyperindex form of the gate-order plan: dense is faster up to 20 qubits (0.5 to 0.75 of the
  hyperindex time on all 21 networks of 16 to 20 qubits) and slower from 21 qubits (1.25 to 1.4 times at 21, 2 times
  at 22 to 25). Taking the faster mode per network, gate order beats the best of seven on 29 networks instead
  of 25.

### The frontier networks

42 networks whose MinFill plan doesn't fit (S4). The state vector fits for 17 of them (20 to 28 qubits; not
QFT_IQFT_28, whose SWAP bonds make the largest tensor 2^30), and all 17 ran:

| | networks | which |
|---|---|---|
| gate order is the only plan that ran | 10 | RQC 3x7 depth 205, 2x11 depth 246 and 386, 4x6 depth 63 and 212, 3x8 depth 67 and 212, 3x9 depth 63, 4x7 depth 52, QFT_IQFT_25; 0.75 to 4.6 s up to 25 qubits, 14 and 32 s at 27 and 28 |
| gate order faster than the best of seven | 3 | RQC 4x5 depth 294 and 480, 3x7 depth 327: 1.0 to 1.5 s against Tamaki's 3.8 to 9.2 s |
| one of the seven faster | 4 | RQC 5x5 depth 44 and 54, 3x9 depth 52, 4x7 depth 42 (FlowCutter, 0.2 to 1.6 s against 2.1 to 26 s) |
| only one of the seven ran (state vector doesn't fit) | 9 | QFT 31 to 38, QFT_qasm 35, 36, 38, RQC 6x6 depth 34, 7x7 depth 30 |
| nothing ran | 16 | |

So with gate order a plan runs on 26 of the 42 frontier networks instead of 16 (standard limits; instead of
the 17 of S4, which counts Tamaki's 1 s plan on RQC 3x7 depth 205). Stage 1's count of networks that don't
fit is a count of MinFill's plans; for every network of at most 27 qubits (and 28 without SWAPs) a plan that
fits exists by construction.

### Memory

`results/bl_res_gate_order_memory.csv`. The count with copies of the gate-order plan is 5 x 2^n x 8 bytes
(three state vectors live by the executor's count, two more as operand copies), in both modes, for every RQC
network: 0.039 GB at 20 qubits, 0.625 GB at 24, 5.0 GB at 27, 10.0 GB at 28. It is larger where a gate's bond
has dimension 4 (QFT_IQFT_25: 2.25 GB instead of 1.25). All 56 hyperindex and 52 dense gate-order plans that
were attempted ran, the five at 27 and 28 qubits included (5 and 10 GB). By the rule, 29 qubits (20 GB) doesn't
fit; it was not tried.

### The cost model on the gate-order plan

`results/bl_res_gate_order_model.csv`; predicted / measured - 1, median, separately from the other generators
(S5):

| mode | qubits | plans | stored calibration `v100_a` | range | the session's quick calibration |
|---|---|---|---|---|---|
| hyperindex | 16 to 18 | 11 | -24% | -26% to -14% | +1% |
| hyperindex | 19 to 22 | 24 | -25% | -34% to -15% | -2% |
| hyperindex | 24, 25 | 16 | -36% | -37% to -29% | -42% |
| hyperindex | 27, 28 | 5 | -45% | -57% to -45% | -51% |
| dense | 16 to 18 | 11 | -17% | -27% to -7% | +12% |
| dense | 19 to 22 | 24 | -50% | -60% to -14% | -37% |
| dense | 24, 25 | 16 | -60% | -62% to -60% | -62% |
| dense | 28 | 1 | -61% | | -64% |

- Up to 22 qubits in hyperindex form the plan is host-bound (1300 to 6100 calls of about 0.2 ms), and the whole
  error is the hosts' speed in this session: the session's own calibration predicts it to 2%. The stored
  calibration, made on a quiet node, is 24% low. That is also the size of what the load may have cost the
  gate-order times here.
- From 24 qubits in hyperindex form, and from 20 qubits in dense form, the model is 36 to 62% low with either
  calibration. The time is in the per-element terms of steps that combine the state vector with a tensor of 4
  or 8 elements (`copy:el`, `mul:el`, `bgemm:in_el` and `gemm:in_el`): the same kind of step as in Tamaki's
  plans on the deep grids (S5, -36%), here also on arrays of 2^24 and 2^25 elements, which are inside the
  calibration grid. The model's terms for CuPy's slow element-wise kernel (20 or more axes) are not among the
  top terms of any of these plans, so the model doesn't expect it there; the step up in the dense form between
  18 and 20 qubits and the factor of 2 to 2.6 are what that kernel would give. Which calls are slow was not
  measured: a per-step profile is written (`bl_gate_order.py profile`) and was not run, since no GPU was free
  within the hour.
- The stated risk (about 8 s at 20 qubits from the slow kernel) did not occur: 0.85 s in hyperindex and 0.58 s
  in dense form on RQC 4x5 depth 258.
- For picking between MinFill's and the gate-order plan the model is good enough (48 of 49). For picking
  between gate order and a fast plan of the seven at 24 qubits and more it would favour gate order by a factor
  of up to 2.6; the measured ratios there are 4 to 49, so the pick would still be right on these networks.

### The pilot against the full run

`results/bl_res_gate_order_pilot.csv`. The two reference networks of the pilot (2 CPUs, load 38, DGX110)
against the full run (8 CPUs, load 18 to 30, DGX101 and DGX103):

| network | plan | pilot s | full run s | pilot / full |
|---|---|---|---|---|
| RQC 4x5 depth 258 (20 qubits) | MinFill | 7.613 | 7.629 | 1.00 |
| | best of seven (Tamaki) | 3.370 | 3.368 | 1.00 |
| | gate order, hyperindex | 0.883 | 0.852 | 1.04 |
| | gate order, dense | 0.576 | 0.577 | 1.00 |
| RQC 3x8 depth 52 (24 qubits) | MinFill | 1.427 | 1.447 | 0.99 |
| | best of seven (FlowCutter) | 0.163 | 0.171 | 0.96 |
| | gate order, hyperindex | 1.141 | 1.141 | 1.00 |
| | gate order, dense | 2.211 | 2.207 | 1.00 |

The two agree to 4%, which is within what two sessions on two nodes differ by (S2). Both ran on loaded hosts,
so this says that 2 against 8 CPUs made no difference to a single-threaded timing loop, not what a quiet host
would give. The 28-qubit network (RQC 4x7 depth 42: gate order 25.9 s in hyperindex and 34.2 s in dense form,
FlowCutter 0.28 s) has the pilot's timing only.

### What this means for S1 to S10

- The measured numbers of S1 to S10 are correct as comparisons among the seven generators' plans and MinFill's,
  and S1, S3, S4 and S9 now say in their text and table captions that this is what they compare.
  What changes is what they are evidence for. On the 29 reference networks of up to 22 qubits, "plan selection
  saves 24 to 46% and pays after 66 to 88 contractions" (session `g1`, the two qubit bins of the table above;
  not the 46% of the whole set) compares plans that are all slower than, or level with, a plan that costs
  nothing to make. On those networks the informative statement is that every one of the
  seven generators misses the contraction along the circuit; MinFill's plan is 1.4 to 9 times slower than it.
- On the networks of 24 qubits and more (20 of the 49), the seven's numbers stand: gate order is slower than
  the best of seven by 4 to 49 times, or doesn't fit. Those are the networks where the width of a good plan is
  below the qubit count, which is what a planner is for.
- MinFill plus FlowCutter at 1 s (S3: 23% saved, break-even 1.85, session `s1`) and MinFill plus gate order
  (54% saved, session `g1`, about a millisecond of extra planning per network) help mostly on different
  networks: FlowCutter's plan on the wider, shallower grids, gate order on the deep narrow ones.
  The three together were not evaluated as one strategy: FlowCutter's 1 s plan
  was timed in the reference session and gate order in this one, on other nodes.
- Stage 1's 1798 swept networks whose MinFill plan is over 13 GB are networks where MinFill's plan doesn't
  fit, not networks where nothing fits; the stage 1 passages that read otherwise are reworded and marked. By
  the idea workers' recount, about 1490 of them have at most 28 qubits; here all 17 such frontier networks
  ran.

### Not established

- Times on a quiet host. Every gate-order timing here is from nodes with a load of 18 to 38. Host-bound plans
  of both kinds would be faster on a quiet node (the best-of-seven plans were about 11% slower here than in the
  reference session; the gate-order plan sits about a quarter above what the quiet-node calibration predicts),
  so the ratio at 16 and 18 qubits, 0.94 here, is not settled to better than about 15%. The factors of 1.6 to
  6 at 20 to 22 qubits and of 3.7 to 49 the other way from 24 qubits are far outside that.
- The cause of the factor of 1.6 to 2.6 between prediction and measurement from 24 qubits (hyperindex) and 20
  qubits (dense): not profiled.
- The lazy variant (each qubit's input vector contracted when its first gate arrives, its output right after
  its last gate), which keeps the running tensor smaller at the start and end, and any reordering of commuting
  gates: not built. The plan timed here is the plainest one.
- 29 qubits and SWAP-heavy circuits at 28 (QFT_IQFT_28): not attempted.
- The other families: on GHZ, Grover, pricing call, QWalk and the near networks the gate-order plan was not
  timed. The 60 candidates of S3 include 11 small-step networks that are not in this section.
- The additions of S9 (other gate draws, more depths) were not re-timed with gate order; by qubit count, 22 of
  the 40 added depths and 7 of the 12 networks with other draws are on grids of at most 22 qubits.
- One gate draw (seed 42), one GPU model, one executor.

### Reproduce (S11)

    P="PYTHONPATH=src .venv/bin/python"
    $P experiments/bl_gate_order.py plans --shards 4 --mf-cap 30
    G="sbatch -p nchc,normal --exclude=DGX102 --gres=gpu:1 --cpus-per-task=8 scripts/slurm/bl_run.sbatch"
    $G experiments/bl_gate_order.py run --shard <0..3> --out results/raw/bl/gate_order --session g1 --calibrate \
        --cap 60 --mf-cap 30 --dense-max-qubits 25 --deadline 3000 --skip RQC_4_7_42            # 259761-259764
    $P experiments/bl_gate_order.py collect --raw results/raw/bl/gate_order results/raw/bl/go_pilot
    $P experiments/bl_gate_order.py analyze

The pilot (job 259739) ran the same `run` command on three networks from a three-network copy of the plan
table, with the default caps (120 s for every plan) and `--cpus-per-task=2`.

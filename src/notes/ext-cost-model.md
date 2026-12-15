# Extension: a calibrated cost function (predicted seconds for a plan)

This goes beyond the paper. The question: given a contraction plan and a backend, how long will the plan run, in
seconds, before running it? The answer here is `qctn.cost`: a description of a plan's steps that doesn't depend
on the machine, and a short calibration on the target backend that prices them.

Code: `src/qctn/cost/` (`steps`, `terms`, `calibration`, `model`, the command `python -m qctn.cost`); checks in
`tests/test_cost.py`. Experiments: `experiments/cm_session.py` (calibrate, then time plans, in one job),
`cm_time.py`, `cm_steps.py` (per-step timing of real plans), `cm_plans.py` (steps of every release plan),
`cm_eval.py`, `cm_ablate.py`; Slurm wrapper `scripts/slurm/cm_run.sbatch`. Numbers: `results/cm_*.csv` and the
calibrations `results/cm_cal_*.json`; raw output in `results/raw/cm/` (gitignored).

## Use

```python
from qctn import cost
from qctn.execute import compile_plan

model = cost.load("results/cm_cal_v100_a.json")     # a calibration of the target backend
program = compile_plan(tn, plan, hyper=True, arrays=arrays)
model.predict(program)                 # seconds for one run of the plan
p = model.steps(program)               # per step: p.host, p.device, p.finish, p.contributions (sums to p.seconds)
model.breakdown(program)               # seconds per term, largest first
model.pair_cost(a_labels, b_labels, dims, kind="einsum")   # one contraction, for a search over trees
```

```
python -m qctn.cost calibrate --backend cupy --out v100.json [--measurement v100.raw.json] [--quick | --tiny]
python -m qctn.cost fit v100.raw.json --out v100.json        # refit a kept measurement
python -m qctn.cost show v100.json                           # the prices
```

A calibration file is a few kilobytes of JSON: the library whose routes it prices (`numpy` or `cupy`), the host
and device price of every term, and the environment (backend, device, CPU, node, NumPy / CuPy / CUDA / BLAS
versions, thread settings, date), the protocol and the fit's residuals per route. A calibration belongs to one
backend, one array library version and one element type (complex64 here).

For a search (cotengra, later): `CostModel.pair_cost(a, b, dims)` is the cost of one pairwise contraction from
the two tensors' index labels, additive over a tree. It assumes contiguous operands and ignores the three things
that depend on the whole plan (below: memory layouts left by earlier steps, the host/device overlap,
`after_blas`). `predict` on the compiled plan has all three. The cotengra side is not written.

## The model

**A step** (`qctn.cost.steps.Step`) is one pairwise contraction as the executor issues it: the call (`tensordot`
in dense mode, `einsum` in hyperindex mode), the labels of A's, B's and C's axes with their dimensions, and the
order in which each operand's axes lie in memory. Nothing in it depends on the machine. Labels are numbered by
first appearance, so equal steps compare equal and a plan is a sequence over a few hundred distinct steps.

**A step's time** has two parts: the *host* time h, until the call returns, and the *device* time w, how long
the device is busy with what the call issued (zero on a CPU backend, where h is the whole step). Each is a sum
over the step's *terms* of amount x price. The amounts come from the step alone (`qctn.cost.terms.terms`); the
prices come from the calibration.

**A plan's time.** The host issues step k when it is done issuing the steps before it; the device runs the steps
in order as it gets them. With H_k = h_1 + ... + h_k, the device finishes step k at

    F_k = max(F_{k-1}, H_k) + w_k,        prediction = F_n = max_k (H_k + w_k + ... + w_n).

When the device keeps up (small steps) this is the sum of the host times; when it doesn't (large steps) it is
the sum of the device times plus the host time before the first large step. On a CPU backend it is the sum of
the steps' times. This is the one place where the prediction is not a plain sum over steps; the plain sum
`sum(h + w)` (`Prediction.additive`) is an upper bound. Measured per step on real plans (`cm_steps.py`, a
device synchronisation after every step), the recursion applied to the measured h and w gives the end-to-end
time to +1% (hyperindex) and +3% (dense) at the median, between -2% and +8% over host-bound and device-bound
plans alike, while the plain sum of synchronised step times is 6% and 12% too high
(`results/raw/cm/steps/explore1`, job 256726, 291 plans of 21 circuits).

**Routes and terms.** A step takes one route through the library, and each route does countable work. Read from
the libraries' sources (NumPy 2.5.3, CuPy 14.2.0) and checked by timing:

| route | when | what it does |
|---|---|---|
| `td.gemm` | `tensordot`, something kept | transpose each operand to (kept, contracted), reshape to a matrix, GEMM |
| `td.inner` | `tensordot`, nothing kept | a dot product (CuPy: a reduction kernel) |
| `td.scalar` | `tensordot`, a 0-d operand | an element-wise product |
| `es.nditer` | `numpy.einsum` | one C loop nest over all labels |
| `es.mul` | `cupy.einsum`, no contracted label | one element-wise product of broadcast views (62% of the hyperindex steps of the release's plans) |
| `es.matmul`, `es.bmatmul` | `cupy.einsum` with contracted labels, without / with batch labels | transpose to (batch, kept, contracted), reshape, `matmul` (batched GEMM), a transposed view of the result |
| `es.scalar` | `cupy.einsum`, a 0-d operand | an element-wise product |

Terms per route: `call` (1 per step), `axes` (axes handled), `copy` and `swap` (operands that have to be copied
before the product). Work terms shared by the routes: elements copied (`copy:el`) or multiplied element-wise
(`mul:el`), multiply-adds and operand / result elements of the matrix product (`gemm:*`, `bgemm:*` for CuPy's
batched one), and for `numpy.einsum` the multiply-adds, inner-loop rows and buffer refills (`nditer:*`). The
full list with definitions is the docstring of `qctn/cost/terms.py`. A V100 calibration prices 38 terms (host
and device), a NumPy one 24.

**What the libraries do that the model has to know.** These are facts about NumPy and CuPy, not about a
machine; each was found as a misfit and then confirmed by a controlled measurement.

1. *`einsum` doesn't return C-contiguous results.* CuPy contracts as `matmul` over (batch, B's kept, A's kept)
   and returns a transposed view; NumPy allocates the result in its iterator's order, which follows the
   operands' strides. The next step that uses such a result may have to copy it. `program_steps` tracks every
   intermediate's memory order (`output_memory`, `nditer_order`); on the plans checked, the predicted order
   equals the arrays' actual strides at every step (`tests/test_cost.py`, `cm_steps.py`'s `layout_ok`). Both
   libraries sort subscripts by character, and the executor's 27th label is `A`, which sorts before `a`.
2. *Whether an operand is copied* depends on whether each group of axes (kept, contracted, batch) is adjacent
   and in order in memory, not on the permutation's size. On the V100 a copy costs about 40 microseconds of host
   time whatever its size.
3. *CuPy's element-wise kernels have a slow mode.* A kernel computes each element's address from d indices,
   d being the number of axes left after merging axes that are adjacent in memory. For d = 18 and d >= 20 a
   copy or product takes 0.049 ns per element and axis (1.0-1.3 ns per element); for d <= 17, and for d = 19,
   0.02-0.05 ns per element, whatever the array's size (jobs 256734, 256744: about 230 copies and 120 products
   of 2^18 to 2^24 elements; the fitted prices are `copy:el_wide` 4.9e-11 and `mul:el_wide` 4.9e-11 s). By the
   fitted device prices (`cm_terms.csv`, `v100_a`: d x the `el_wide` price over the `el` price, 2.5e-11 s for a
   copy and 1.5e-11 s for a product) the slow mode is 35-64 times slower per element at its two smallest d: 35
   and 39 times for a copy at d = 18 and 20, 58 and 64 times for a product; more with more axes. Large dense
   steps whose contracted axes are scattered among 9 or more kept ones hit this: one such step of 2^28 elements
   took 0.34 s where its GEMM takes 0.04 s. Not explained (compiled-kernel behaviour); measured on CuPy 14.2.0,
   CUDA 12.9, V100 only.
4. *After a cuBLAS call, the next element-wise kernel takes about 9-12 microseconds longer to issue.* A step
   that is only element-wise kernels (`es.mul`) pays this when the step before ended with a matrix product, and
   not when it is repeated alone (job 256746). This is the model's one order-dependent term, `after_blas`,
   measured in the calibration by issuing a small BLAS product before each timed call.
5. *`numpy.einsum` has three speeds.* With at most 3 merged axes it runs its own nested loops (about 3.4 ns per
   multiply-add when writing rows, 1.5 ns when accumulating). With more it drives NumPy's buffered iterator: a
   refill costs about 45 ns + 20 ns per axis, and when a summed label lies between kept ones in the iteration
   order, a refill covers as few as 4 elements, which makes the step 20-30 times slower per multiply-add
   (80-130 ns). `nditer_shape` reproduces the iterator's choices.

## Calibration

`python -m qctn.cost calibrate` (`qctn/cost/calibration.py`). It uses no circuit and no plan.

- **Grid.** A fixed list of synthetic steps per call (about 460 `tensordot` and 490 `einsum` steps): small steps
  (at most 2^12 multiply-adds) with random numbers of kept, contracted and batch labels, axis orders as blocks or
  interleaved, shared labels in the same or a different order on the two operands, some dimensions 4, and for
  `einsum` operands that are transposed views; then a lattice in log2 of the kept, contracted and batch sizes up
  to 2^26 elements per array and 2^36 multiply-adds, with zero, one or two operands needing a copy. The grid is
  split between families of steps so that every route gets small and large ones.
- **Timing a step.** On a GPU the memory pool is emptied before each step, as the executor's timing empties it
  before each plan. Operands are made once; one untimed call (kernel compilation, pool), one to size the
  repeats, then up to 50 repeats within 0.3 s; a step whose single call is over 0.1 s is skipped, so a slow
  backend calibrates on smaller steps. *Host time*: device idle, start, call, the call returns. *Device time*
  (GPU): a fixed matrix product of about 4 ms (the blocker) is queued, then n copies of the step while the
  device is still busy, then everything is synchronised; (total - blocker) / n is the step's device time. The
  time from the call's return to an idle device (the tail) would miss the part of the step's kernels that ran
  while the call was still executing.
- **Fit.** Non-negative least squares on relative error, host and device separately; `after_blas` is the
  median difference per route. Mean, median and minimum of the repeats are kept in the measurement file, and
  `fit` can use any of them (the mean by default, as in the timing protocol).

**How long it takes** (`results/cm_calibrations.csv`; "vs full" is the difference in predicted plan time from the
full calibration of the same session, over the plans of the same-session set below):

| calibration | steps timed | V100 | vs full, median (p90, max) | 8 CPU threads | vs full, median (p90, max) |
|---|---|---|---|---|---|
| full (default) | 945 (CPU: 787, 162 too slow) | 146 s | | 334 s | |
| `--quick` | 347 (CPU: 289) | 26 s | 0.4-1.0% (1.4%, 3.3%) | 22 s | 3% (6-9%, 10%) |
| `--tiny` | 157 (CPU: 141) | 6 s | 0.7-4% (2-8%, 14% dense, +340% hyperindex) | 4 s | 4-7% (6-9%, 18%) |

On the V100 the quick calibration predicts and ranks like the full one (same-session error 3.6% / 3.1% against
3.7% / 4.0%, same Spearman). The tiny one has too few large steps: its prices for rare large-step terms are
off, a few hyperindex plans are predicted several times too slow, and on the full run its regret in hyperindex
mode is 3.4% against 0.9%. The fit's own residuals, per route, are in each calibration file: on the V100 the
host time of a grid step is fitted to 1-6% (median), the device time of the steps over 50 microseconds to 1-23%
depending on the route (12% for `td.gemm`, 11% and 22% for `einsum`'s two `matmul` routes, 23% for the
element-wise ones); on the CPU, 11% for `numpy.einsum` and 8% for `tensordot`.

## Evaluation

`experiments/cm_eval.py`; tables in `results/cm_accuracy.csv` (error by set, mode, family, size),
`cm_ranking.csv` and `cm_ranking_summary.csv` (per circuit and summarised), `cm_predictions.csv` (per plan),
`cm_calibrations.csv`, `cm_nodes.csv`, `cm_split_half.csv`, `cm_ablation.csv`.

Three sets of measured plans (complex64, 1 warm-up + 50 runs, the mean; a plan stops repeating after 1.5 s of
measured time on the V100 and 10 s on the CPU, with at least 5 runs):

- **V100, same session** (`v100_same`): 45 circuits of all 14 families (9 RQC, with a recorded gate draw), 302
  dense and 307 hyperindex plans, timed right after calibration `v100_a` in the same job on the same GPU (job
  256786, DGX103).
- **V100, full run** (`v100_full`): the Phase 4 full run, a month earlier on four nodes: 1503 dense plans and
  1009 hyperindex ones. The 614 hyperindex RQC plans are left out: the full run didn't record the gate draw,
  so their steps can't be rebuilt.
- **CPU, same session** (`cpu8_same`): 47 circuits of 10 families whose plans are at most 2^26 multiply-adds
  (the larger families are out), 334 dense and 335 hyperindex plans, NumPy with 8 threads on whole cores, right
  after calibration `cpu8_a` (job 256756, DGX103, Xeon E5-2698 v4).

Compared with: `flops` (the plan's multiply-adds, ranking only); the two-number model a + b·steps + c·flops
fitted on the set's own timings (`two_in`, in-sample) and with the plan's circuit held out (`two_cv`, 5 folds);
and the other machine's calibration (transfer).

**Prediction error per plan** (|predicted / measured - 1|):

| set, mode | plans | cost model: median (bias, p90) | two-number in-sample | held out |
|---|---|---|---|---|
| V100 same session, dense | 302 | 3.7% (-3.6%, 6.1%) | 15.2% | 15.4% |
| V100 same session, hyperindex | 307 | 4.0% (-4.0%, 6.5%) | 5.7% | 5.8% |
| V100 full run, dense | 1503 | 11.7% (-11.7%, 23.6%) | 11.9% | 11.9% |
| V100 full run, hyperindex | 1009 | 11.8% (-11.8%, 25.9%) | 9.0% | 9.2% |
| ... with one factor per node and mode | | 3.2% dense, 2.8% hyperindex | | |
| CPU same session, dense | 334 | 17.4% (-17.4%, 37.8%) | 12.6% | 13.0% |
| CPU same session, hyperindex | 335 | 7.7% (-1.7%, 15.0%) | 14.9% | 15.6% |

- In the same session 99% of the V100 plans are within 10%, in every family (median error 0.5-5.6% per family
  and mode) and at every size from 2^6 to over 2^36 multiply-adds (bias -3.2% to -4.7% dense, -3.4% to -7.0%
  hyperindex). The bias is the same sign everywhere: a step inside a plan takes 3-4% longer than the same step
  repeated alone.
- Against the full run the model is 12% low in both modes, because the nodes were slower then: measured /
  predicted has median 1.11-1.12 on DGX107, DGX109, DGX110 and 1.29-1.33 on DGX108 (`cm_nodes.csv`; 291 of
  the plans, timed again on 15 December on DGX109, took 6-9% less than in the full run on DGX107/109/110,
  and the full run on DGX108 took 28% more, see below). With one factor per node and mode, the error is 3%. That factor is fitted on the
  timings, so it shows where the error is, it isn't a prediction. The two-number model has the nodes' speed
  inside its fit.
- On the CPU the hyperindex mode is predicted to 8%; the dense mode is 17% low at every size. Not explained:
  the same `tensordot` steps repeated alone on the same cores are fitted to 8%.

**Ranking plans within a circuit** (circuits with at least 3 timed plans; regret = time of the plan picked /
time of the best plan - 1):

| set, mode | circuits | Spearman median: model / flops / two-number | same best plan | mean regret |
|---|---|---|---|---|
| V100 same session, dense | 45 | 0.96 / 0.21 / 0.21 | 71% / 22% / 27% | 0.5% / 7.4% / 6.5% |
| V100 same session, hyperindex | 44 | 0.75 / 0.04 / 0.04 | 57% / 11% / 16% | 0.8% / 3.4% / 2.8% |
| V100 full run, dense | 221 | 0.95 / 0.44 / 0.46 | 74% / 25% / 29% | 0.7% / 10.2% / 9.4% |
| V100 full run, hyperindex | 142 | 0.82 / 0.20 / 0.21 | 61% / 15% / 18% | 0.9% / 7.1% / 6.1% |
| CPU same session, dense | 47 | 0.80 / 0.73 / 0.73 | 51% / 30% / 30% | 4.9% / 5.9% / 5.9% |
| CPU same session, hyperindex | 47 | 0.96 / 0.79 / 0.79 | 60% / 43% / 43% | 3.2% / 6.0% / 6.0% |

- The two-number model ranks like flops, in-sample or held out: every plan of a circuit has the same number of
  steps, so its per-step term is the same for all of them.
- In the same-session set the plans of a circuit differ by 16% (dense) and 7% (hyperindex) between fastest and
  slowest at the median (34% and 13% in the full run), and flops don't say which is which. The cost model picks a plan within 1% of the best on average
  in both sets. The full run's ranking doesn't suffer from the nodes' speed, since all plans of a circuit ran
  back to back on one GPU. In seconds, summed over the full run's circuits: the plans picked by the model take
  0.13 s (dense) and 0.17 s (hyperindex) longer per run than the best ones, those picked by flops 2.5 s and
  2.6 s.
- By family (full run, hyperindex, Spearman median): GHZ 0.96, QFT 0.95, QFT_IQFT 0.94, QFT_qasm 0.80, QNN
  0.71, Deutsch-Jozsa 0.68, Grover 0.67, VQE 0.50, Pricing call 0.43, QWalk 0.39, Random 0.37 (4 circuits),
  Portfolio QAOA 0.15 (2), Ground state 0.11 (1). The low ones are families whose plans differ by 4-11%. Dense:
  0.89-1.00 except Pricing call 0.77, Random 0.81, Ground state 0.61. RQC, same session: 0.91 in both modes.
- Ceiling: ranking a circuit's plans by half of the full run's repeats against the other half gives Spearman
  median 1.00 (mean 0.98 dense, 0.97 hyperindex) and the same best plan in 95% and 91% of circuits
  (`cm_split_half.csv`), so the repeats' noise is not what limits the model.
- On the CPU flops already rank well in hyperindex mode (a multiply-add costs the same order everywhere), and
  the model's gain is smaller.

**What each part buys** (`cm_ablation.csv`, V100). Without the device times (host overheads only) the full
run's dense Spearman falls from 0.95 to 0.61 and the regret rises from 0.7% to 83%. Without the slow-kernel
term (fact 3): dense regret 0.7% to 0.8% on the full run and 0.5% to 1.0% in the same session, hyperindex
0.8% to 2.2% in the same session. Without `after_blas` (fact 4): hyperindex same best plan 61% to 51% on the full run and 57% to 39% in
the same session, regret 0.9% to 1.2% and 0.8% to 1.4%.

**Transfer: what calibration buys.** The V100 calibration on the CPU plans predicts 10 times (dense) and 36
times (hyperindex) too long and ranks worse than flops (Spearman 0.32 and -0.13). The CPU calibration on the
V100 plans predicts 6 to 12 times too short and ranks at 0.43-0.64 (dense) and 0.11 (hyperindex), against 0.95-0.96
and 0.75-0.82 with the V100's own. The routes differ between the libraries (`numpy.einsum` loops, `cupy.einsum`
calls `matmul`) and so do the regimes: the V100 pays 40-130 microseconds per step whatever its size, the CPU 2-5
microseconds and then per multiply-add.

**Stability: two calibrations.** `v100_b` (job 256784, DGX104) against `v100_a` (job 256786, DGX103), same
grid, 2 minutes apart: predicted plan times are 8.0% (dense) and 6.2% (hyperindex) higher with `b`, almost
uniformly (p90 8.6% and 6.5%, max 9.1% and 6.8%), so ranking is the same (Spearman medians equal, same best plan
within 3 points). The device's work prices agree to 1-2% (`gemm:flops` 4.69e-13 s, `copy:el`, `mul:el`,
`copy:el_wide` 4.91e-11 s, `bgemm:flops`); the host's per-call prices are 4-15% higher with `b` and its copy
prices 10-12% (`cm_terms.csv`): the two nodes' hosts are not equally fast. `cpu8_b` (job 256757, DGX106) against `cpu8_a` (DGX103), run at the same time: 6.5% (dense) and
5.9% (hyperindex) higher, p90 7.5%, same ranking.

## What moves a host-bound timing by 5-30%

Most of the release's plans are host-bound on the V100: their time is the per-step overhead of the Python and
CUDA calls. That makes timings, and so a calibration's absolute level, depend on the state of the host.

- **Node and date.** The same plans on the same GPU type: the full run's times on DGX107, DGX109 and DGX110
  are 6-9% above those of 15 December on DGX109, and the full run's on DGX108 28% above (291 plans, job
  256726). Two calibrations
  on two nodes minutes apart differ by 6-8% (above).
- **Other jobs on the node.** In a first session (job 256754, DGX110, kept in `results/raw/cm/old_pool`) the
  dense plans timed in the first ten minutes were 11-14% slower than predicted and the last ones 1-3%. Other
  CPU jobs of ours ran on DGX109 and DGX110 that day; whether one overlapped is not recorded, so the cause is
  not established. `cm_session.py` now prints the node's jobs at each phase; in the final session another
  GPU job of ours started on DGX103 during the timing phase, and no shift of that size is visible (the bias is
  -0.3% to -4.6% per family in dense mode).
- **Two CPU jobs on one node** disturb each other: a per-step CPU profile taken while another CPU job of ours
  ran on the node showed small matrix products at twice their time alone. CPU jobs here ask for whole cores
  (`--hint=nomultithread`) on a node of their own.
- **A GPU with other processes.** Slurm handed out GPU 0 of DGX102, on which processes started outside Slurm
  were running (1857 MiB in use, 100% utilisation before our job started). That job (256783) was cancelled
  after 2 minutes and nothing from it is used. `cm_run.sbatch` now refuses a GPU that is in use.
- **CuPy's memory pool.** In the first session the same grid steps, timed again two minutes later in the same
  process, issued 9-18% slower (`tensordot`) and 2-6% slower (`einsum` products), by mean, median and minimum
  alike; the pool then held the freed blocks of the previous calibration. With the pool emptied before every
  step (now the protocol) the repeat agrees to 1-5%.

So a calibration predicts the level of the session it was made in to about 4%, and another session's level to
about 10% (30% on an odd node), while the order of a circuit's plans carries over.

## Limits and what is not established

- The routes and facts 1-5 are for NumPy 2.5.3 and CuPy 14.2.0 (CUDA 12.9 runtime, V100). Another version may
  route differently; `tests/test_cost.py` checks the layout rules against the installed libraries (the GPU ones
  on a GPU), not the timing facts. The slow-kernel rule (d = 18 or d >= 20) and `after_blas` were measured on
  the V100 only.
- complex64, dimensions 2 and 4. Other element types need their own calibration.
- The grid stops at 2^26 elements per array and 2^36 multiply-adds; the largest steps of the release's plans
  (2^41) are extrapolated with the GEMM price. On the CPU steps over 0.1 s are not calibrated at all (162 of
  949), so CPU plans over about 2^26 multiply-adds are extrapolated; they were not timed either.
- Thin matrix products (a result with 1 or 2 rows or columns) are priced by one extra term; on both backends
  their time varies by a factor of 2-10 between shapes with the same counts. They are rarely the large steps
  of a plan.
- CPU dense mode is 17% low. NumPy's `einsum` model (fact 5) is fitted to 11%; individual steps are off by up
  to 70%.
- Memory: out-of-memory is not predicted (`Program.peak_bytes` is the executor's count; the full run found the
  practical limit near half the card).
- The in-plan bias of 3-4% on the V100 is not modelled (a constant factor would remove it; none is applied).
- Hyperindex RQC plans were evaluated on 9 circuits only (same session); the full run's can't be used.
- Not done: the cotengra objective; a GPU other than the V100; a second CPU; thread counts other than 8.

## Reproduce

```
mkdir -p results/raw/cm/slurm
PYTHONPATH=src .venv/bin/python experiments/cm_plans.py                       # steps of all plans (CPU, 5 min)
PYTHONPATH=src .venv/bin/python experiments/cm_plans.py --seeded --circuits <the two samples> \
    --out results/raw/cm/plans_seeded
sbatch -p nchc,normal --exclude=DGX102 -t 01:00:00 --gres=gpu:1 --cpus-per-task=8 scripts/slurm/cm_run.sbatch \
    experiments/cm_session.py --backend cupy --name v100_a --quick-too --circuits <GPU sample> \
    --profile <6 circuits> -- --max-log2-flops 60 --max-gb 8 --max-run 2 --budget 1.5      # job 256786
sbatch ... scripts/slurm/cm_run.sbatch experiments/cm_session.py --backend cupy --name v100_b   # job 256784
sbatch -p nchc,normal -t 01:30:00 --cpus-per-task=8 --hint=nomultithread scripts/slurm/cm_run.sbatch \
    experiments/cm_session.py --backend numpy --name cpu8_a --quick-too --circuits <CPU sample> \
    --profile <6 circuits> -- --max-log2-flops 28 --max-run 3 --budget 10                   # job 256756
sbatch ... experiments/cm_session.py --backend numpy --name cpu8_b                           # job 256757
PYTHONPATH=src .venv/bin/python experiments/cm_time.py collect results/raw/cm/time/v100_a --name v100_a
PYTHONPATH=src .venv/bin/python experiments/cm_time.py collect results/raw/cm/time/cpu8_a --name cpu8_a
PYTHONPATH=src .venv/bin/python experiments/cm_eval.py
PYTHONPATH=src .venv/bin/python experiments/cm_ablate.py
```

The samples are `experiments/cm_time.py sample` (CPU: `--max-log2-flops 26 --per-family 5`) and, for the GPU, 3
circuits per family (9 for RQC) among those whose slowest plan is under 0.5 s in the full run; the circuits
timed are the `circuit` column of `results/cm_time_*.csv`. The CPU calibrations were measured by jobs 256756
and 256757 and fitted again afterwards with the final `numpy.einsum` terms (`python -m qctn.cost fit`).
GPU time for all of this, with the exploratory jobs: 1.1 GPU-hours.

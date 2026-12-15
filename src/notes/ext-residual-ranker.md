# Extension: learning on top of the cost model, and which generators to run

This goes beyond the paper (arXiv 2608.05819). It uses the open benchmark (`results/bench_v1/`,
[`ext-benchmark.md`](ext-benchmark.md)) and the calibrated cost model (`qctn.cost`,
[`ext-cost-model.md`](ext-cost-model.md)); no GPU time was spent on it. Code: `src/qctn/rank/residual.py`,
`src/qctn/rank/select.py`; experiments `experiments/rr_table.py` (what the cost model and the paper's features
say about every benchmark plan), `rr_rank.py` (question 1), `rr_select.py` (question 2), `rr_data.py` (shared
tables), `rr_cm_pipeline.py` (a table for the cost-model notes); Slurm wrapper `scripts/slurm/rr_run.sbatch`;
checks in `tests/test_rr.py`. Numbers: `results/rr_*.csv`, `results/cm_pipeline.csv`.

## Questions and short answers

1. **Does learning add anything to the cost model?** For choosing a plan, no measurable amount. On the
   benchmark (hyperindex, 250 circuits with at least two timed plans) the cost model's pick is within the
   benchmark's resolution (2.7%) of the fastest plan on 97.2% of the circuits, with a mean regret of 0.37%. A
   second timing of the same plans in the same block would reach 98.1% and 0.30%. A model trained on the cost
   model's errors reaches 98.0% and 0.28% with circuits held out and 96.4–98.0% and 0.29–0.35% with whole
   families held out; its pick differs from the cost model's beyond the resolution on 6 circuits of 250 (4
   better, 2 worse; with families held out 2 better, 4 worse). Learning does reduce the cost model's large
   errors on a small group of plans (32 of 1991, mostly Tamaki's unimproved decompositions), which are slow
   plans that are not picked. A ranker of the paper's kind, trained on our timings, is far behind the cost
   model (68.0% within the resolution, regret 3.2%) and worse than the flop count on a family it has not seen
   (55.6%, regret 15%).
2. **Can we avoid generating all seven plans?** Yes. MinFill plus FlowCutter with a 1 s limit, the faster of
   the two by the cost model, keeps 79% of what all seven save per contraction (19.1% of the MinFill time
   against 24.2%) for 3% of the fixed cost, and breaks even for the benchmark after 32 repeats instead of
   835. Running FlowCutter only where the MinFill plan has at least 2^29 flops (one threshold, chosen on
   training circuits) breaks even after 14. A selector learned from features of the network and of the MinFill
   plan is no better than that threshold when the families are known and worse when a family is new. For a
   single contraction nothing beats plain MinFill; the whole set of seven is the best choice only from about
   10^4 repeats.

## Data

- **Benchmark, hyperindex mode (primary).** The reference session s1: 1991 distinct timed plans on 253
  networks (229 with a timed MinFill plan), 14 families, complex64, 1 warm-up + 50 runs, the mean. Plans of the
  seven generators at the standard limits and of FlowCutter, Tamaki and Jdrasil at 1 s and 0.1 s. The table
  `results/bench_table.csv` gives the plan record's first timing; the MinFill plan's second and third timings
  and the second session s2 are used as noise controls only.
- **Benchmark, dense mode.** 313 plans on 39 sampled circuits.
- **Release plans, phase 4 full run (secondary).** The release's plans of the seven generators as timed a
  month earlier on four nodes: 910 hyperindex plans on 143 circuits (no RQC: the gate draw was not recorded)
  and 1368 dense plans on 221 circuits whose steps `cm_plans.py` cached and whose features are in
  `results/fp_features.csv`.
- **Per plan** (`experiments/rr_table.py`, job 256803: 8 CPUs on a compute node, 89 s; then `collect` on the
  login node, 93 s): the network is rebuilt and its hash checked; each distinct plan is compiled and its steps
  listed (`qctn.cost.program_steps`); the steps are priced with calibrations `v100_a` (DGX103, job 256786)
  and `v100_b` (DGX104, job 256784). `results/rr_plans.csv` has the prediction, the cost model's description of
  the plan (below), the paper's 18 features, and the seconds each of these took on the compute node: compiling
  0.097 s at the median (mean 0.20, at most 11.4), listing the steps 0.022 s, predicting 0.005 s, the 18
  features 0.002 s. `results/rr_networks.csv` has the network features of question 2 (0.039 s at the median,
  mean 0.094 s).

No calibration was made on the benchmark's nodes in its own sessions. The two existing ones are from DGX103
and DGX104, where 8 of the 12 reference tasks ran, minutes before those tasks.

## Question 1: learning on the cost model's errors

### Predictors

Lower is better for all of them. Learned ones are always scored on plans the model has not seen: `cv` holds
out circuits (5 folds of circuits, seed 42; seeds 1 and 2 as a check), `lofo` holds out a whole family at a
time (14 families; RQC is 99 of the 254 networks). The earlier work held out circuits only.

| name | what it is |
|---|---|
| `flops` | multiply-adds of the compiled plan |
| `cm`, `cm_b` | the cost model with calibration `v100_a` / `v100_b`; `cm_add` is its plain sum over steps |
| `two` | a + b·steps + c·flops, non-negative least squares on the relative error (the full-process analysis's time model) |
| `paper_ndcg`, `paper_pair` | a ranker of the paper's kind: its 13 features, LambdaMART, Notebook 5 parameters, rounds by grouped cross-validation inside the training rows, relevance from our measured times |
| `direct` | trees on log(seconds) from the paper's 18 features and log2 flops, no cost model |
| `res_level` | `cm` × exp(trees on log(measured / `cm`)); inputs: the cost model's description and the paper's features |
| `res_order` | the same with the target centred within each circuit, the inputs also given as differences from the circuit's mean |
| `res_order_cost` | `res_order` without the paper's features |
| `rank_cm` | LambdaMART (pairwise) on the inputs of `res_order` |

The cost model's description of a plan (`qctn.rank.residual.cost_inputs`, 31 numbers): the share of the
additive time in each of 12 groups of terms (per-call overhead, per-axis overhead, operand copies, `after_blas`,
elements copied / multiplied in the normal and in the slow kernel mode, matrix-product flops and elements, thin
products), the share of steps on each route, how much host and device overlap, the part of the time the device
holds the host up, the largest step's share and the largest 5% of the steps', the share in steps beyond the
calibration grid (over 2^26 elements per array or 2^36 multiply-adds), the number of steps and of distinct
steps, log2 of the flops, of the largest step and of the prediction. The residual trees are small and fixed:
depth 3, 200 rounds, learning rate 0.05, no tuning (`residual.PARAMS`).

### Head to head

`results/rr_ranking_summary.csv`, set `bench_hyper`, subset `all` (every timed plan of a circuit: 2 to 11,
median 8): 250 circuits with at least two plans. Spearman is the median over the 245 circuits with at least
three plans. "Within 2.7%": the pick is not distinguishable from the fastest plan in one block. "Resolved
regret": regret with picks inside the resolution counted as zero. Regret in seconds is summed over the 250
circuits (one contraction each; the fastest plans add up to 40.8 s).

| predictor | held out | Spearman | same best plan | within 2.7% of the best | mean regret | resolved regret | regret, s | resolved, s |
|---|---|---|---|---|---|---|---|---|
| `flops` (= `two`) | | 0.40 | 24.6% | 50.4% | 4.71% | 4.34% | 2.99 | 2.87 |
| `paper_ndcg` | circuits | 0.60 | 38.9% | 68.0% | 3.21% | 2.82% | 1.35 | 1.17 |
| | families | 0.42 | 27.3% | 55.6% | 15.1% | 14.8% | 5.86 | 5.68 |
| `paper_pair` | circuits | 0.64 | 37.5% | 65.2% | 3.36% | 3.01% | 1.52 | 1.42 |
| | families | 0.43 | 25.9% | 59.2% | 19.2% | 18.7% | 6.73 | 6.61 |
| `direct` | circuits | 0.54 | 30.8% | 56.4% | 3.41% | 3.00% | 1.30 | 1.18 |
| | families | 0.41 | 22.1% | 56.8% | 4.54% | 4.04% | 2.07 | 1.92 |
| `cm_add` | | 0.89 | 64.4% | 92.4% | 0.56% | 0.31% | 0.189 | 0.070 |
| `cm_b` | | 0.89 | 66.8% | 96.8% | 0.43% | 0.12% | 0.192 | 0.023 |
| **`cm`** | | 0.90 | 68.8% | 97.2% | 0.37% | 0.10% | 0.163 | 0.019 |
| `res_level` | circuits | 0.93 | 70.8% | 96.8% | 0.35% | 0.12% | 0.124 | 0.015 |
| | families | 0.92 | 68.4% | 95.2% | 0.48% | 0.20% | 0.275 | 0.130 |
| `res_order` | circuits | 0.94 | 74.0% | 98.0% | 0.28% | 0.08% | 0.085 | 0.010 |
| | families | 0.92 | 71.6% | 96.4% | 0.35% | 0.14% | 0.301 | 0.188 |
| `res_order_cost` | circuits | 0.93 | 72.8% | 98.0% | 0.31% | 0.08% | 0.134 | 0.013 |
| | families | 0.92 | 72.0% | 98.0% | 0.29% | 0.07% | 0.124 | 0.012 |
| `rank_cm` | circuits | 0.93 | 72.8% | 96.8% | 0.30% | 0.11% | 0.097 | 0.019 |
| | families | 0.88 | 62.4% | 92.8% | 1.14% | 0.86% | 0.377 | 0.249 |
| a second timing, same block | | 0.95 | 71.6% | 98.1% | 0.30% | 0.07% | 0.101 | 0.022 |

- The last row is the ceiling: each plan's time is perturbed by a difference drawn from the 905 measured
  differences between two timings of one plan in one block (the MinFill controls and the plans timed again
  under another name), and the perturbed times are scored against the measured ones (mean of 200 draws).
- The two-number model ranks exactly like `flops`: all plans of a circuit have the same number of steps.
- Other folds of circuits (seeds 1, 2): `res_order` 97.2% and 98.0% within the resolution, regret 0.31% and
  0.28%; `paper_ndcg` 65.6% and 72.0%, regret 5.0% and 3.0%.
- On the seven standard plans only (subset `std7`, 248 circuits): `cm` 72.2% the same best plan, 97.2% within
  the resolution, regret 0.38%; `res_order` 79.8%, 98.8%, 0.23% (circuits held out) and 77.0%, 96.8%, 0.32%
  (families); `paper_ndcg` 65.7% and 57.7% within the resolution, regret 3.5% and 14.1%; `flops` 52.4%, 5.0%;
  a second timing 76.7%, 98.3%, 0.27%.

**Pairs of predictors on the same circuits** (`results/rr_paired.csv`; a pick counts as faster when it is
faster by more than 2.7%; two-sided sign test on the circuits that differ; difference in mean regret with a
bootstrap interval over circuits):

| first against second | held out | first faster | second faster | same within 2.7% | sign test p | regret difference [95%] |
|---|---|---|---|---|---|---|
| `cm` against `flops` | | 120 | 2 | 128 | < 10^-4 | −4.3 [−6.1, −3.1] points |
| `cm` against `paper_ndcg` | circuits | 73 | 1 | 176 | < 10^-4 | −2.8 [−4.3, −1.8] |
| | families | 101 | 1 | 148 | < 10^-4 | −14.8 [−23.5, −8.2] |
| `cm` against `cm_add` | | 13 | 1 | 236 | 0.002 | −0.19 [−0.32, −0.07] |
| `res_order` against `cm` | circuits | 4 | 2 | 244 | 0.69 | −0.09 [−0.19, +0.01] |
| | families | 2 | 4 | 244 | 0.69 | −0.02 [−0.12, +0.08] |
| `res_order_cost` against `cm` | circuits | 4 | 2 | 244 | 0.69 | −0.06 [−0.16, +0.04] |
| | families | 4 | 2 | 244 | 0.69 | −0.08 [−0.18, +0.01] |
| `res_level` against `cm` | families | 1 | 6 | 243 | 0.13 | +0.10 [−0.01, +0.22] |
| `rank_cm` against `cm` | families | 4 | 15 | 231 | 0.02 | +0.77 [+0.18, +1.62] |
| `cm_b` against `cm` | | 0 | 1 | 249 | 1 | +0.06 [+0.02, +0.12] |

The cost model's pipeline recursion is worth 12 circuits against its own plain sum. No learned correction
changes the pick on more than 6 circuits, in either direction; the LambdaMART variant on the cost model's
inputs loses 15 circuits when the family is new.

### The noise floor

`results/rr_noise_floor.csv`, `results/rr_misses.csv`.

- **Picks.** Of the cost model's regret summed over the 250 circuits, 0.163 s, 88% is in picks that are
  within the resolution of the best plan; 0.019 s is resolved. It misses on 7 circuits, by 2.8% to 4.5%
  (RQC_6_20, QWALK_3, QFT_24, VQE_8, QFT_26, QNN_16, one pricing-call circuit), all with host-bound plans of
  15 to 160 ms. A second timing in the same block misses on 1.9% of the circuits. So the cost model's picks
  are at the floor the benchmark can measure, within about 2 circuits of 250.
- **The second session** (s2: other nodes, the same afternoon; 42 circuits, the same plans). Its times as a
  predictor of the reference session's: Spearman 0.94, the same best plan on 64.3%, within the resolution on
  97.6%, regret 0.36%. The cost model on those circuits: 0.90, 64.3%, 97.6%, 0.40%. `flops`: 0.36, 15%, 38%,
  6.8%. `res_order` (circuits held out): 0.91, 71%, 100%, 0.23%.
- **Order of all plans.** Here the cost model is not at the floor. The error in the ratio of two plans'
  times, over the 7292 pairs of plans of a circuit: median 1.5%, 90th percentile 5.0%, 95th 8.0%, 99th 35%;
  73% of the pairs are within 2.7%. Two timings of one plan differ by 0.5%, 1.8%, 2.7%, 4.1%; 95% within
  2.7%. With `res_order`: 1.1%, 4.2%, 6.3%, 16%; 81% (circuits held out) and 1.3%, 4.8%, 7.4%, 16%; 77%
  (families held out). That is what moves Spearman from 0.90 towards the ceiling of 0.95. The flop count's
  ratio of two plans is off by a factor of e at the median.
- **Where the errors are.** Plans the cost model predicts to be host-bound (the device holds the host up for
  at most 5% of the time; 1633 plans) deviate from their circuit's level by 0.7% at the median, 2.5% at the
  90th percentile, 5.2% at the 99th. Device-bound plans (358): 1.9%, 10%, 67%. 32 plans deviate by more than
  15%, 28 of them slower than predicted; 23 are Tamaki plans (12 at the 1 s limit: the decompositions it has
  not yet improved, of width in the hundreds), and half have steps beyond the calibration grid. The largest:
  Tamaki at 1 s on QFT_qasm_28 (6.2 s measured, 2.6 s predicted) and on QNN_25 (8.0 s, 3.4 s). `res_level`
  brings the median error of these 32 plans from 23% to 8% (circuits held out) and 13% (families), and the
  number of plans over 15% from 32 to 8 and 17. These are among the slowest plans of their circuits, so the
  pick does not change.

### Level and order

`results/rr_levels.csv`: log(measured / `cm`) split by node, session, circuit and plan (benchmark,
hyperindex).

| part | n | `v100_a` | `v100_b` |
|---|---|---|---|
| measured / predicted, median over all plans | 1991 | 1.082 | 1.024 |
| DGX103 / DGX104 / DGX106, median | 688 / 625 / 678 | 1.111 / 1.065 / 1.073 | 1.048 / 1.006 / 1.015 |
| sessions within a node, sd of the session medians | 12 | 2.4% | 2.5% |
| circuits within a session, sd of the circuit means (robust sd) | 253 | 3.2% (1.4%) | 3.6% (1.8%) |
| plans within a circuit, sd (robust sd) | 1988 | 5.1% (1.6%) | 5.4% (1.7%) |

- The level is a property of the session, not of the plan: one factor per session (fitted on the timings, so
  a diagnostic) leaves a median error of 1.2%, one factor per circuit 0.9%. Calibration `v100_a` was made on
  DGX103 and is furthest off on DGX103's benchmark sessions (11%, of which the model's known in-plan bias is
  3–4%): between two sessions on one node the level moves by as much as between two nodes. A calibration on
  DGX106 would not have removed this; none was made.
- Only the last row changes the order of a circuit's plans. Its bulk (robust sd 1.6%) is three times the
  noise of a timing; its tail is the device-bound plans above.

**Absolute error in seconds** (`results/rr_accuracy.csv`, benchmark, hyperindex, 1991 plans; |predicted /
measured − 1|):

| predictor | median | 90th pct | largest | mean error, ms | sum of errors, s |
|---|---|---|---|---|---|
| `cm` (`v100_a`) | 7.6% (bias −7.6%) | 12.1% | 59% | 21.5 | 42.8 |
| `cm_b` (`v100_b`) | 3.1% (bias −2.4%) | 7.3% | 59% | 14.9 | 29.7 |
| `cm` × one factor (fitted on these timings) | 2.7% | 5.8% | 55% | 12.8 | 25.4 |
| `cm` × one factor per session (fitted) | 1.2% | 3.9% | 55% | 11.0 | 21.9 |
| `res_level`, circuits held out | 2.8% | 5.7% | 30% | 7.2 | 14.3 |
| `res_level`, families held out | 2.8% | 5.8% | 32% | 8.3 | 16.5 |
| `two`, circuits held out | 6.5% | 21% | 94% | 37.5 | 74.7 |
| `direct`, circuits / families held out | 7.5% / 10.5% | 27% / 40% | 148% / 202% | 39.2 / 50.9 | 78.0 / 101 |

At the median the residual model does what one constant does: it learns the level of the sessions it was
trained on (which a new session will not share). Beyond the constant it nearly halves the mean error in milliseconds,
through the few large plans the cost model under-predicts. Without the cost model, trees on the paper's
features predict seconds no better than the two-number model.

### Other sets, and by family

| set (circuits) | `flops` | `paper_ndcg` cv / lofo | `cm` | `res_order` cv / lofo | `res_order` against `cm`, faster / slower (cv) |
|---|---|---|---|---|---|
| benchmark, dense (38) | 23.7%, 8.2% | 52.6%, 5.1% / 44.7%, 19.0% | 94.7%, 0.33% | 94.7%, 0.34% / 94.7%, 0.32% | 0 / 0 |
| release plans, hyperindex (143) | 44.8%, 6.2% | 61.5%, 4.6% / 55.9%, 5.2% | 91.6%, 0.89% | 88.1%, 1.15% / 90.2%, 1.10% | 2 / 7 |
| release plans, dense (221) | 40.3%, 8.0% | 65.6%, 4.6% / 62.4%, 7.7% | 93.2%, 0.73% | 92.3%, 0.75% / 93.2%, 0.69% | 2 / 2 |

(Pick within 2.7% of the best, mean regret.) The picture is the same on plans timed a month before the
calibration on other nodes. On the release's hyperindex plans the residual model is slightly worse than the
cost model alone.

By family (benchmark, hyperindex, `results/rr_ranking_family.csv`): the cost model's pick is within the
resolution on every circuit of 8 families and on 80–99% of the others (QWalk 4 of 5, VQE 6 of 7, pricing call
10 of 11, QFT 29 of 31, QNN 23 of 24, RQC 98 of 99). The paper-kind ranker with the family held out has a mean
regret of 26% on RQC (1.5% with RQC circuits in training; `flops` 3.4%), 18% on GHZ, 13% on QFT and 10% on
QFT_IQFT.

### What is not established (question 1)

- One GPU model, one executor, one afternoon. The cost model's ranking carried over to a session a month
  apart (release sets); a residual model trained in one session and applied in another was not tested, since
  the two sessions of the benchmark share the day and the plans.
- The residual model's parameters were fixed, not tuned. A larger model, or per-step inputs, was not tried;
  the ceiling leaves room for 1 point of picks and 0.05 of Spearman.
- "Within the resolution" uses the pooled 2.7%. The benchmark's resolution is 3.3% under 10 ms and 2.4% above
  100 ms (`results/bench_resolved.csv`); with those the cost model is within the resolution on 241 circuits
  instead of 243 of 250, `res_order` on 245 and 241 (unchanged), the paper-kind ranker on 166 and 136 instead
  of 170 and 139.
- The large errors are on plans far outside the calibration grid (steps of more than 2^26 elements, device
  queues of seconds). Whether a larger grid or the residual model is the better fix was not tested; a
  calibration would need more than the 3 minutes of this one.
- The ceiling is simulated from differences between two timings in one block; it assumes the noise of a plan
  does not depend on the plan beyond what those 905 pairs contain.

## Question 2: which generators to run

`experiments/rr_select.py`; 229 circuits with a timed MinFill plan (Σ t_mf = 50.0 s). Definitions as in
[`ext-full-process.md`](ext-full-process.md): T_s(N) = fixed_s + N·t_s; saving = t_mf − t_s; overhead =
fixed_s − fixed_mf; N* = overhead / saving; "N* of the benchmark" = summed overhead / summed saving; T / T_mf
at N is the benchmark's total time for N contractions of every circuit over MinFill's. Planning times are
the benchmark's own (compute nodes, generators one after another). Regret is against the fastest timed plan
of the circuit among all 13 configurations.

What a strategy pays: the planning time of every generator it runs, whether the plan can be contracted or
not; compiling the plan it contracts; and, when it picks by the cost model, compiling, listing and pricing
every distinct plan it generated (0.24 s at the median for two plans, 0.82 s for seven). A learned selector
also pays for the network features, the MinFill plan's description and two model calls (0.07 s at the
median). MinFill alone pays MinFill and one compilation.

### The generators one by one

`results/rr_generators.csv`. "Pair": MinFill plus this configuration, the faster of the two plans (bound).

| configuration | planning, median (sum) s | plan runs | returned MinFill's plan | faster / slower than MinFill beyond 2.7% | pair: saving | pair: N* of the benchmark |
|---|---|---|---|---|---|---|
| `mf` | 0.049 (22) | 229 | | | | |
| `gn` | 1.69 (2668) | 193 | 0 | 80 / 32 | 12.9% | 413 |
| `minfill_mrs` | 0.045 (69) | 204 | 2 | 58 / 50 | 6.7% | 20 |
| `minfillbg_mrs` | 0.27 (370) | 217 | 13 | 62 / 51 | 11.7% | 63 |
| `fc`, 10 s | 10.0 (2294) | 220 | 0 | 58 / 65 | 17.0% | 269 |
| `tamaki`, 10 s | 10.1 (2333) | 213 | 1 | 78 / 32 | 12.3% | 379 |
| `jdrasil`, 10 s | 10.1 (2053) | 229 | 0 | 105 / 27 | 20.3% | 202 |
| `fc`, 1 s | 1.01 (234) | 221 | 0 | 59 / 65 | 19.2% | 24 |
| `tamaki`, 1 s | 1.13 (281) | 164 | 0 | 43 / 51 | 1.8% | 315 |
| `jdrasil`, 1 s | 1.13 (265) | 223 | 5 | 94 / 28 | 14.9% | 35 |
| `fc`, 0.1 s | 0.11 (33) | 217 | 2 | 56 / 57 | 12.2% | 5.4 |
| `tamaki`, 0.1 s | 0.22 (70) | 229 | 212 | 0 / 16 | 0 | never |
| `jdrasil`, 0.1 s | 0.22 (71) | 228 | 228 | 0 / 0 | 0 | never |

FlowCutter is faster than MinFill on a quarter of the circuits and slower on another quarter, yet MinFill plus
FlowCutter saves nearly as much as MinFill plus Jdrasil, at a tenth of the planning time: its gains are on
the circuits where the gain is large. FlowCutter at 1 s saves more than at 10 s here (on the networks where
the two plans differ). Tamaki and Jdrasil at 0.1 s are left out of what follows.

### Strategies, independent of N

`results/rr_select_summary.csv` (per circuit: `rr_select_picks.csv.gz`). `| cm`: picked by the cost model;
`| oracle`: the fastest (a bound). `top1`, `top2`: MinFill plus the one or two configurations a learned
selector ranks first (below). `oracle_one`: MinFill plus the single configuration with the fastest plan.

| strategy | generators | saving | regret, ms | pick within 2.7% of the best | planning, median s | overhead, sum s | N* median | N* of the benchmark | T / T_mf at N = 10 | 100 | 1000 | 10^4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `minfill` | 1 | 0 | 53.6 | 29.7% | 0.049 | 0 | | | 1 | 1 | 1 | 1 |
| `all7 \| oracle` | 7 | 24.5% | 0.1 | 99.6% | 32.1 | 9786 | 10,254 | 799 | 18.1 | 2.69 | 0.951 | 0.775 |
| `all7 \| cm` | 7 | 24.2% | 0.8 | 96.1% | 32.1 | 10,101 | 11,238 | 835 | 18.6 | 2.76 | 0.960 | 0.778 |
| `all7 \| res_order`, circuits held out | 7 | 24.3% | 0.5 | 97.8% | 32.1 | 10,108 | 10,407 | 831 | 18.6 | 2.76 | 0.959 | 0.777 |
| `all7 \| res_order`, families held out | 7 | 23.9% | 1.4 | 95.6% | 32.1 | 10,108 | 10,791 | 846 | 18.6 | 2.76 | 0.963 | 0.781 |
| `all7 \| paper_ndcg`, circuits held out | 7 | 21.7% | 6.2 | 61.6% | 32.1 | 9749 | 27,058 | 899 | 18.0 | 2.71 | 0.978 | 0.803 |
| `all7 \| paper_ndcg`, families held out | 7 | 19.4% | 11.2 | 56.3% | 32.1 | 9749 | 29,064 | 1004 | 18.0 | 2.73 | 1.001 | 0.825 |
| `all7 \| flops` | 7 | 18.1% | 14.1 | 47.2% | 32.1 | 10,031 | 63,646 | 1109 | 18.5 | 2.80 | 1.020 | 0.839 |
| `all7@1s \| cm` (anytime solvers at 1 s) | 7 | 22.9% | 3.6 | 88.2% | 5.6 | 4232 | 2218 | 370 | 8.27 | 1.61 | 0.856 | 0.780 |
| `mf+jdrasil \| cm` | 2 | 20.3% | 9.3 | 67.7% | 10.2 | 2120 | 5899 | 209 | 4.56 | 1.22 | 0.840 | 0.802 |
| `mf+fc \| cm` | 2 | 16.9% | 16.6 | 35.8% | 10.1 | 2363 | never | 279 | 5.02 | 1.30 | 0.878 | 0.835 |
| `mf+gn \| cm` | 2 | 12.9% | 25.5 | 54.6% | 1.75 | 2719 | 2251 | 423 | 5.69 | 1.41 | 0.926 | 0.877 |
| `mf+minfill_mrs \| cm` | 2 | 6.6% | 39.2 | 42.8% | 0.09 | 124 | never | 38 | 1.16 | 0.959 | 0.937 | 0.934 |
| `mf+minfillbg_mrs \| cm` | 2 | 11.7% | 28.1 | 41.5% | 0.33 | 411 | never | 70 | 1.62 | 0.966 | 0.892 | 0.884 |
| **`mf+fc@1 \| cm`** | 2 | 19.1% | 11.9 | 34.9% | 1.06 | 302 | never | 32 | 1.37 | 0.871 | 0.815 | 0.810 |
| `mf+jdrasil@1 \| cm` | 2 | 14.9% | 21.1 | 57.2% | 1.18 | 328 | 898 | 44 | 1.45 | 0.918 | 0.858 | 0.852 |
| `mf+fc@0.1 \| cm` | 2 | 12.1% | 27.1 | 34.9% | 0.16 | 89 | never | 15 | 1.05 | 0.898 | 0.881 | 0.879 |
| `mf+fc@1+jdrasil@1 \| cm` | 3 | 20.7% | 8.3 | 61.1% | 2.19 | 619 | 1558 | 60 | 1.91 | 0.918 | 0.805 | 0.794 |
| `top1 \| cm`, circuits held out | 2 | 20.8% | 8.1 | 76.4% | 1.25 | 1718 | 470 | 165 | 3.85 | 1.13 | 0.827 | 0.795 |
| `top1 \| cm`, families held out | 2 | 13.0% | 25.3 | 65.1% | 2.14 | 1237 | 3374 | 191 | 3.07 | 1.12 | 0.895 | 0.873 |
| `top2 \| cm`, circuits held out | 3 | 22.8% | 3.7 | 86.5% | 11.2 | 2723 | 1004 | 238 | 5.61 | 1.31 | 0.826 | 0.777 |
| `oracle_one \| oracle` | 1.96 | 24.5% | 0 | 100% | 1.61 | 1116 | 215 | 91 | 2.75 | 0.978 | 0.777 | 0.757 |

"Never" as the median N*: on more than half of the circuits the pick is no faster than MinFill.

- With all seven, picking by the cost model keeps 98.7% of the best pick's saving (24.2% of 24.5%); the flop
  count keeps 74%, the paper-kind ranker 89% (circuits held out) and 79% (families held out).
- MinFill plus FlowCutter at 1 s: 79% of the saving of all seven for 3% of the overhead. The benchmark breaks
  even after 32 repeats and is ahead of all seven up to about 10^4. It is slower than MinFill beyond the
  resolution on 3.9% of the circuits (the cost model picked the slower of two plans), all seven by the cost
  model on 0.9%.
- When one cheap generator is run, selecting costs more than planning: compiling and pricing two plans takes
  0.24 s at the median, FlowCutter at 0.1 s takes 0.11 s. `mf+fc@0.1` breaks even after 5.5 repeats with a
  free pick and after 15 with the cost model's. The statement "the selector is not the bottleneck" of the
  full-process notes holds for seven generators at 10 s, not for the cheap sets.
- Even the oracle that runs only the right generator needs 91 repeats for the benchmark: the best plan is
  Jdrasil's at 10 s on 72 circuits.

### By the number of contractions

`results/rr_select_by_n.csv`: T / T_mf for the benchmark as one job. Strategies marked @N choose their set
for that N. `gate@N`: FlowCutter at 1 s only where the MinFill plan has at least 2^θ flops (hyperindex form),
θ being the threshold with the least total time on the training circuits. `fixed@N`: the fixed set of at most
two configurations with the least total time on the training circuits. `pay@N` (`pay2@N`): at most one (two)
configurations whose saving over N contractions, predicted by the selector with the MinFill time taken from
the cost model, exceeds their predicted planning time. `oracle_pay@N`: the one configuration with the largest
true net saving for N, if positive (a bound).

| N | `minfill` | `mf+fc@0.1` | `mf+fc@1` | `gate@N` cv / lofo | `pay@N` cv / lofo | `pay2@N` cv / lofo | `fixed@N` cv / lofo | `all7@1s` | `all7` | `oracle_pay@N` |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1.71 | 3.51 | 1.000 / 1.010 | 1.31 / 1.32 | 1.33 / 1.32 | 1 / 1 | 37.2 | 87.6 | 0.962 |
| 10 | 1 | 1.05 | 1.37 | 0.948 / 0.968 | 0.968 / 1.002 | 0.990 / 0.993 | 1 / 1 | 8.27 | 18.6 | 0.848 |
| 100 | 1 | 0.898 | 0.871 | 0.843 / 0.846 | 0.840 / 0.907 | 0.844 / 0.905 | 0.904 / 0.916 | 1.61 | 2.76 | 0.785 |
| 1000 | 1 | 0.881 | 0.815 | 0.818 / 0.818 | 0.807 / 0.884 | 0.791 / 0.847 | 0.812 / 0.811 | 0.856 | 0.960 | 0.762 |
| 10^4 | 1 | 0.879 | 0.810 | 0.810 / 0.810 | 0.797 / 0.873 | 0.775 / 0.832 | 0.785 / 0.809 | 0.780 | 0.778 | 0.756 |

(All picked by the cost model; cv: circuits held out, lofo: families held out.)

- **N = 1.** Nothing realisable is ahead of MinFill. The learned selector is 31% behind it: computing its
  inputs costs about as much as MinFill's planning, and it then plans on 7–10% of the circuits. With perfect
  knowledge 0.962 is possible (an extra generator on 10% of the circuits).
- **N = 10.** The threshold (2^36–2^37; FlowCutter on 7% of the circuits) gives 0.948 [0.890, 0.998] (95%
  bootstrap over circuits) and 0.968 [0.917, 1.007] with families held out. The selector: 0.968 [0.899, 1.028].
- **N = 100.** The threshold drops to 2^29–2^30 (FlowCutter on 39% of the circuits): 0.843, against 0.871 for
  FlowCutter everywhere (difference −0.028 [−0.041, −0.014], paired bootstrap). The selector with circuits held
  out is level with it (0.840, −0.032 [−0.055, −0.009] against FlowCutter everywhere). With families held out
  the threshold stays (0.846) and the selector falls behind FlowCutter everywhere (0.907, +0.036 [−0.024,
  +0.105]).
- **N = 1000.** FlowCutter everywhere 0.815, threshold 0.818, two fixed generators (`fc@1` and `jdrasil@1`)
  0.805–0.812. The selector with two generators reaches 0.791 with circuits held out (−0.024 [−0.039, −0.014])
  and 0.847 with families held out.
- **N = 10^4.** All seven by the cost model 0.778; the selector with two generators 0.775 (circuits held out);
  FlowCutter everywhere 0.810. The bound is 0.756.
- The thresholds chosen on the training circuits: 2^40 (N = 1), 2^36–2^37 (10), 2^29–2^30 (100 and 1000),
  2^20–2^29 (10^4); with families held out 2^39–2^40, 2^37–2^39, 2^29–2^32, 2^20–2^29.

The selector (`qctn.rank.select.GeneratorSelector`): per configuration, trees (depth 3, 150 rounds) on the
measured relative saving max(0, 1 − t_g / t_mf) and on log planning seconds, from 23 features of the network
(sizes, the qubits' interaction graph, tensor ranks, hyperindex structure, the line graph) and 10 of the
MinFill plan (width, flops, the cost model's prediction and description). What it uses
(`results/rr_select_importance.csv`, share of the trees' gain, mean over configurations): the share of
per-call overhead in the MinFill plan's predicted time 32%, the share of time the device holds the host up
20%, the largest step's share 12%; every network feature is under 4%. So it has learned the rule of the
threshold, whether the MinFill plan has arithmetic to save, in a noisier form. Without the MinFill plan's
features (`top1 network only`) it saves 20.6% with circuits held out and 12.0% with families held out,
against 20.8% and 13.0%.

### By the flops of the MinFill plan

`results/rr_select_by_flops.csv`. Saving and N* of the group, MinFill plus one configuration, picked by the
cost model.

| MinFill plan, hyperindex flops | circuits | Σ t_mf, s | `mf+fc@1`: saving, N* | `mf+fc@0.1` | `mf+jdrasil` (10 s) | `all7 \| cm` | T / T_mf at N = 10, `mf+fc@1` |
|---|---|---|---|---|---|---|---|
| < 2^30 | 145 | 20.1 | 1.5%, 600 | 1.6%, 159 | 2.0%, 3054 | 5.3%, 5737 | 1.77 |
| 2^30–2^33 | 27 | 4.3 | 17.1%, 45 | 13.6%, 15 | 28.2%, 227 | 32.2%, 760 | 1.52 |
| 2^33–2^36 | 33 | 12.4 | 16.2%, 27 | 14.4%, 9.3 | 13.9%, 205 | 17.9%, 696 | 1.23 |
| 2^36–2^39 | 21 | 10.2 | 38.7%, 7.9 | 28.0%, 4.5 | 44.1%, 49 | 47.6%, 263 | 0.926 |
| > 2^39 | 3 | 2.9 | 87.7%, 1.4 | 18.0%, 1.8 | 78.6%, 14 | 88.0%, 43 | 0.264 |

Below 2^30 flops (63% of the circuits) no strategy pays within hundreds of repeats. From 2^36 MinFill plus
FlowCutter at 1 s pays within 8 repeats, and on the three circuits above 2^39 after the second contraction.
The 20 circuits with the largest savings hold 72% of the best-of-seven saving (12 RQC, 5 QFT, 2 QFT_IQFT, 1
QFT_qasm).

### The full-process analysis again, on our own plans

`results/rr_vs_full_process.csv`. The earlier analysis ([`ext-full-process.md`](ext-full-process.md)) paired
the release's plans (timed in the full run) with our generators' planning times on the login node: 224
circuits, Σ t_mf = 53.4 s. Here both are the benchmark's: 229 circuits, 50.0 s.

| | earlier | here |
|---|---|---|
| best of seven: saving of the benchmark | 21.8% | 24.5% |
| best of seven: saving per contraction, mean / median | 51.9 / 6.2 ms | 53.5 / 4.2 ms |
| best of seven: N* of the benchmark / median circuit / never | 782 / 7,532 / 6.2% | 799 / 10,254 / 5.2% |
| best of seven: overhead, median | 32.8 s | 32.1 s |
| fewest flops: saving, regret, N* of the benchmark, never | 17.0%, 11.3 ms, 1012, 29% | 18.1%, 14.1 ms, 1109, 41% |
| paper-kind ranker, circuits held out: saving, regret, N* | 20.2%, 3.8 ms, 844 | 21.7%, 6.2 ms, 899 |
| ... share of the best pick's mean saving | 93% | 89% |
| cost model | not available | 24.2%, 0.8 ms, 835 |
| anytime solvers at 1 s, best pick: N* of the benchmark | 262 (plans assumed as fast as at 10 s) | 335 (measured: saving 23.2%) |
| MinFill + Girvan–Newman, best of two: saving, N* | 14.3%, 264 | 12.9%, 413 |
| MinFill + `minfill_mrs`, best of two: saving, N* | 6.9%, 24 | 6.7%, 20 |
| MinFill + `minfillbg_mrs`, best of two: saving, N* | 10.3%, 76 | 11.7%, 63 |

- The conclusions of the earlier notes hold: the pipeline of seven generators breaks even after about 800
  repeats for the benchmark and thousands for the median circuit; no circuit breaks even within 10 repeats.
- The median circuit gains less than estimated (4.2 ms against 6.2 ms; N* 10,254 against 7,532) and the total
  more (24.5% against 21.8%): with our own Jdrasil and Tamaki plans the savings are a little more
  concentrated.
- The ranker of the paper's kind is further from the best pick than estimated (regret 6.2 ms against 3.8 ms;
  89% of the saving against 93%), and it was never tested on an unseen family: there it keeps 79%.
- The what-if for 1 s limits was optimistic by a quarter (N* 335 measured against 262), as its caveat said:
  Tamaki's and Jdrasil's plans get worse. The single-solver what-ifs (Jdrasil alone at 1 s: N* 23; at 0.1 s:
  3) don't hold: measured, MinFill plus Jdrasil at 1 s breaks even after 35–44 repeats and Jdrasil at 0.1 s
  returns MinFill's plan. The cheap solver is FlowCutter, which the earlier analysis had no reason to single
  out.
- Girvan–Newman costs more here (2668 s over the 229 circuits; it was run up to 11,000 tensors and takes 598 s
  on GROVER_11), so MinFill plus Girvan–Newman needs 413 repeats instead of 264.

### Circuits whose MinFill plan doesn't fit

25 networks have no timed MinFill plan (it needs too much memory: RQC 14, QFT 8, QFT_IQFT 2, QFT_qasm 1) and
are outside every table above. On 24 of them another generator's plan ran: Girvan–Newman's on 18, FlowCutter's
at 1 s on 16, Jdrasil's on 16, FlowCutter's at 10 s on 15 and at 0.1 s on 14. Among the plans that ran, the
cost model's pick is within the resolution of the fastest on all 24. Whether a plan fits was taken from the
benchmark's own rule and outcome; the strategies above were not charged for trying a plan that then runs out
of memory (44 hyperindex plans did).

### What is not established (question 2)

- Totals over the benchmark are carried by few circuits; the bootstrap intervals over circuits are wide (T /
  T_mf at N = 100 for `mf+fc@1`: 0.871 [0.791, 0.944]) and differences between the good strategies are a few
  points. The paired intervals above are for this set of circuits.
- The threshold and the fixed sets were chosen on training circuits of the same benchmark. That 2^29 or 2^36
  is the right threshold on another GPU, executor or mix of circuits is not shown; the cost model's "share of
  per-call overhead in the MinFill plan" is the machine-independent form of the same rule and was not
  evaluated as a rule of its own.
- Planning times are from one CPU model under the benchmark's load; FlowCutter at 1 s returned the 10 s plan
  on 226 of 254 networks there. On a loaded node the anytime solvers return other plans
  ([`ext-benchmark.md`](ext-benchmark.md)).
- Selection costs (compile, steps, prediction, features) were measured once, with eight processes on one
  node. Compiling is Python bookkeeping (0.1 s at the median); a faster compile moves the cheap sets' break-even
  down (5.5 repeats instead of 15 for `mf+fc@0.1`).
- Generators run one after another; side by side was not costed here.
- The selector was not tuned, and other targets (the gain in seconds, a classifier) were not tried. With 229
  circuits and 14 families it may simply lack data: the claim is that it does not beat one threshold here, not
  that no selector can.
- The break-even counts leave out, for every strategy alike, building the network, moving the leaves to the
  GPU and the warm-up run.

## For the cost-model notes

**Pipeline against plain sum** (`results/cm_pipeline.csv`, `experiments/rr_cm_pipeline.py`), from the per-step
profile of job 256726 (`results/raw/cm/steps/explore1` in the main checkout: 21 circuits, 10 end-to-end runs
and 3 passes with a synchronisation after every step). Per step, the median of the three passes; divided by
the mean of the end-to-end runs; median over plans (10th–90th percentile, range):

| mode | plans | pipeline recursion on the measured step times | plain sum of the synchronised step times | sum of the host times |
|---|---|---|---|---|
| hyperindex | 146 | 1.009 (0.994–1.025; 0.975–1.044) | 1.057 (1.039–1.075; 1.016–1.114) | 1.008 |
| dense | 145 | 1.031 (1.011–1.044; 0.977–1.083) | 1.115 (1.090–1.151; 1.016–1.199) | 1.030 |

That is the notes' +1% and +3% for the recursion and 6% and 12% (5.7% and 11.5%) for the plain sum. With the
minimum of the passes instead of the median the figures are 1.000 and 1.018, 1.047 and 1.102; with the mean
1.019 and 1.044, 1.067 and 1.130. The device time of a step is taken as total − host, the tail after the call
returns. The calibrated model on the same plans (another node, so the level differs): its plain sum is 3.5%
(hyperindex) and 5.9% (dense) above its own prediction at the median.

**Slow kernels, "about 50 times".** By the fitted device prices (`results/cm_terms.csv`), a traversal with d
axes in the slow mode costs d × `el_wide` per element against `el`: for `v100_a` 34.9 and 38.7 times for a
copy at d = 18 and 20, 58.0 and 64.5 times for a product; for `v100_b` 35.1, 39.0, 58.6, 65.1. So "35 to 64
times slower per element" is what the prices give at the two smallest d of the slow mode. The ratio grows with
d: 50 (copy) and 84 (product) at d = 26, and the hyperindex plans of the benchmark that fit the card have
slow traversals of up to 26 axes (copies) and 24 (products). "About 50" is not a quantity the result files define;
it is the middle of that range. The notes now give the ratio with its definition. The docstring of
`qctn/cost/terms.py` still says "some 50 times less" (not changed here).

## Reproduce

    mkdir -p results/raw/rr/slurm
    sbatch -p nchc,normal -t 01:00:00 --cpus-per-task=8 scripts/slurm/rr_run.sbatch experiments/rr_table.py bench   # job 256803, 89 s
    PYTHONPATH=src .venv/bin/python experiments/rr_table.py collect      # 93 s: rr_plans.csv, rr_networks.csv
    PYTHONPATH=src .venv/bin/python experiments/rr_table.py release      # rr_release_plans.csv; needs results/raw/cm/plans
    sbatch -p nchc,normal -t 01:00:00 --cpus-per-task=8 scripts/slurm/rr_run.sbatch experiments/rr_rank.py --threads 8   # job 256828, 10 min
    PYTHONPATH=src .venv/bin/python experiments/rr_rank.py --reuse       # the tables again from rr_predictions.csv
    PYTHONPATH=src .venv/bin/python experiments/rr_select.py             # 2 min, 4 threads
    PYTHONPATH=src .venv/bin/python experiments/rr_cm_pipeline.py        # needs results/raw/cm/steps/explore1
    PYTHONPATH=src .venv/bin/python -m pytest tests/test_rr.py

`rr_rank.py` and `rr_select.py` read committed CSVs only. Trees are xgboost 2.1.4 with at most 8 threads;
bootstrap seeds are fixed. `rr_select.py` measures the seconds of one selector call on the machine it runs on
(4 ms), so its tables change in the last digits between runs.

| file | content |
|---|---|
| `rr_plans.csv` | per distinct benchmark plan and mode: compiled size, prediction and description under `v100_a`, prediction under `v100_b`, the paper's features, seconds to compile, list, predict, compute features |
| `rr_networks.csv` | per network: the features of question 2 and the seconds to compute them |
| `rr_release_plans.csv` | the same description for the release's plans of the full run |
| `rr_predictions.csv` | per set and plan: measured seconds and every predictor's held-out score |
| `rr_ranking.csv.gz`, `rr_ranking_summary.csv`, `rr_ranking_family.csv` | per circuit, summarised, by family |
| `rr_paired.csv` | pairs of predictors on the same circuits |
| `rr_accuracy.csv`, `rr_levels.csv` | error in seconds; the split of log(measured / predicted) |
| `rr_noise_floor.csv`, `rr_misses.csv` | ceilings from repeated timings and from the second session; errors in the ratio of two plans; the circuits where the cost model's pick is resolved from the best |
| `rr_generators.csv` | per configuration: planning, comparison with MinFill, the pair's saving |
| `rr_select_picks.csv.gz`, `rr_select_summary.csv` | per strategy and circuit; summarised |
| `rr_select_by_n.csv`, `rr_select_by_flops.csv` | by the number of contractions, with paired intervals; by the MinFill plan's flops |
| `rr_select_importance.csv` | the selector's gain per feature |
| `rr_vs_full_process.csv` | the all-seven and pair strategies next to `fp_*.csv` |
| `cm_pipeline.csv` | pipeline recursion and plain sum against measured end-to-end times |

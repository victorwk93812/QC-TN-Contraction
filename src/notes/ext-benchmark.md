# Extension: an open benchmark of contraction plans

This goes beyond the paper (arXiv 2608.05819). Until here we timed the release's plans. This run makes the plans
with our own seven generators, measures the planning time on the compute nodes, times the plans on the V100s, and
records what is needed to repeat or extend it. Code: `src/qctn/bench/` (format), `experiments/bench_*.py`,
`scripts/slurm/bench_*.sbatch`; checks in `tests/test_bench.py`. Data: `results/bench_v1/` (the dataset) and
`results/bench_*.csv` (tables derived from it). Raw output (logs, per-task files): `results/raw/bench/`
(gitignored). Background: [`deviations.md`](deviations.md), phases 3 and 4, and
[`release-issues.md`](release-issues.md).

## Why a format

The release's labels can't be traced: no timing code, plans that are step for step identical labelled 0.45 to
1.19, sessions and machines not recorded (release issues 1–4). A timing here is only as useful as what is known
about it, so each number carries its network, its plan, how the plan was made and how long that took, and where,
when in the session and under which protocol it was timed. The controls that measure the noise are part of every
run, not a separate study.

## Format (version 1)

A dataset is a directory of four plain files, JSON lines, one record per line:

| file | record | one per |
|---|---|---|
| `networks.jsonl` | `network` | tensor network |
| `plans.jsonl` | `plan` | run of a generator on a network |
| `steps.jsonl.gz` | `{"hash", "ssa"}` | distinct plan (its step list) |
| `timings.jsonl` | `timing` | timed execution of a plan: all repeats, back to back |

Every record has `record` (its type) and `format` (1). Unknown fields are an error, so a reader knows what it has.

**network**: `hash`, `circuit` (the name it goes by), `aliases` (other names of the same network), `family`,
`source` (the generator or file it is built from, a `qctn.catalog` label), `params`, `seed` (of the circuit's
random gates; null if it has none), `builder` (code and version that built it, `qctn.builders/2`), `tensors`,
`qubits`, `bonds`.

**plan**: `id` (`<circuit>/<generator>/<time limit>/<repeat>`), `hash` (null if the run gave no plan),
`network` (hash), `circuit`, `generator`, `generator_version` (solver repository and commit, JVM, and this
code's commit), `seed` (null for deterministic generators), `time_limit` (seconds before the solver is stopped;
null without one), `repeat` (0; 1, 2 for repeated runs of the same configuration), `planning_s` (wall time of
the generator, from the bond graph to the step list), `host` (class of the machine: CPU model, CPUs available
to the process, scheduler job or not; no hostname), `steps` (inline, or null: look `hash` up in
`steps.jsonl.gz`), `n_steps`, `status` (`ok`, `skipped: …`, `error: …`), `fallback` (the solver gave no
decomposition and MinFill's order was used), `cost` (compiled size per executor mode: ops, log2 flops, largest
rank, log2 of the peak memory in GB), `meta` (what the solver did: its own seconds, stopped or not, return code,
width, the node's load average before the run, seconds to build the bond graph, place in the task's sequence).

**timing**: `plan` (hash), `plan_id` (the plan record it was timed as), `network`, `circuit`, `role` (`plan`:
the first timing of that plan in the session; `control`: the MinFill plan again; `duplicate`: the same plan
again under another generator's name), `control` (`start`, `mid`, `end` on the MinFill plan's three timings),
`mode` (`hyper` or `dense`), `dtype`, `backend`, `versions` (Python, NumPy, CuPy, CUDA runtime and driver, this
code's commit), `device` (model), `protocol` (warm-up runs, repeats, timer, limits), `times` (seconds, every
measured repeat), `warmup_times`, `status` (`ok`, `oom`, `slow`, `budget`, `skipped: …`, `error: …`),
`session` (one process on one device), `position` (order in the session, from 0), `block_position` (order in
the circuit's block), `node`, `gpu_index`, `device_state` (the device just before the block: utilisation,
memory in use, temperature, clock, other processes on it), `result` (the contracted amplitude), `program`
(compiled size, predicted run time, compile seconds), `calibration` (a pointer to a calibration of that device
and session, or null; the cost-model work stores calibrations as JSON files, and this field is where a timing
names the one that applies).

**Hashes** are the first 16 hex digits of the SHA-256 of a canonical JSON text (sorted keys, no spaces).

- A network's hash covers its tensors' index lists in order, the index dimensions, and for each tensor the groups
  of axes along which it is diagonal (QXTns' hyperindex groups). That fixes what every plan costs in both
  executor modes. It doesn't cover the values beyond that: two random circuits that differ only in which
  non-diagonal gate was drawn hash alike. The seed is in the record, and timings record the amplitude.
- A plan's hash covers the network's hash and the steps in SSA form: leaves are numbered 0..n−1 in the network's
  order and step k makes tensor n + k. So it doesn't depend on how intermediates are named. It does depend on
  the order of the steps and of the two operands, which the executor follows. Two generator runs with the same
  hash made the same plan; it is timed once and both records point to it.

`qctn.bench.Dataset.load(dir)` reads a dataset, `.validate()` checks every record against the schema and every
link (plan → network, plan → steps → hash, timing → plan, positions unique within a session), and `.table()`
gives one row per plan record and mode with the planning seconds and the timing statistics. `make(kind, **fields)`
builds a validated record.

### Adding to it

- **A generator.** Run it on the networks (rebuild them from `networks.jsonl`: `qctn.catalog.candidates(circuit)[0]`,
  and check `qctn.bench.network_hash`), convert its steps with `to_ssa`, and write `plan` records with a new
  `generator` name, its version, seed, time limit, `planning_s` and `host`. Plans that coincide with existing
  ones get the existing hash and need no new timing. Then time the new hashes (`experiments/bench_time.py run`)
  in blocks that include the MinFill plan's three timings, so the new numbers have their own controls.
- **A backend** (another executor or library). Write `timing` records with its `backend` and `versions` for the
  existing plan hashes, same protocol, same block layout. Nothing else changes; the plans and their planning
  times are shared.
- **A machine.** The same with its `device`, `node`, `gpu_index` and `session`. Times from two machines are
  compared through the block's MinFill time or a calibration, not directly (see Noise). Planning on another
  machine gives new `plan` records with its `host`; anytime solvers can return other plans there.

## Seeded random circuits

`qctn.builders.rqc` drew its single-qubit gates (T, √X or √Y) from an unseeded generator, so two builds of an RQC
network had different hyperindex groups (phase 4 full run). It now takes `seed`, default `RQC_SEED = 42`, and
`qctn.catalog.candidates(name, seed=...)` passes it on. The catalog's labels and parameters are as before for
the default seed (another seed is appended as `[seed=k]`), the networks' structure doesn't depend on the seed,
and so the dense results and every table keyed by label are unchanged. `BUILDER_VERSION` is 2 from this change
on. The hyperindex times of the 82 RQC circuits in the full run were for unrecorded draws; the ones here are for
seed 42 and can be rebuilt (99 RQC networks; each timing session rebuilds the network and checks its hash
against the record before timing).

## Networks and the sample

`results/bench_circuits.csv`: the 254 canonical networks of phase 3 (`catalog.candidates(name)[0]` for the 257
circuit names with a plan of the seven generators; three pairs of names share a network and are aliases), 24 to
29499 tensors, 14 families (RQC 99, QFT 33, QNN 24, QFT_IQFT 21, GHZ 18, QFT_qasm 16, pricing call 11, Grover 7,
VQE 7, random 6, QWalk 5, Deutsch–Jozsa 4, portfolio QAOA 2, ground state 1).

A **sample** of 46 networks is used wherever something is done on part of the benchmark: per family a share
proportional to its size (at least one, at least two from four circuits up), evenly spaced over the family's
circuits sorted by size, among the circuits whose MinFill plan ran in the phase 4 full run. It has RQC 15, QFT
4, QNN 4, GHZ 3, QFT_IQFT 3, QFT_qasm 3, two each of Deutsch–Jozsa, Grover, pricing call, QWalk, random and VQE,
and one each of ground state and portfolio QAOA; 24 to 29499 tensors (column `sample`).

## Step 1: plans and planning times

`experiments/bench_generate.py run`, Slurm array 256758 (20 tasks of 8 CPUs, CPU only) on DGX107, DGX109 and
DGX110, Xeon E5-2698 v4. Within a task the generators run one after another: `mf`, `gn`, `minfill_mrs` and
`minfillbg_mrs` (10 s), then FlowCutter, Tamaki and Jdrasil at 10 s, at 1 s and at 0.1 s; on the 46 sampled
networks the three anytime solvers run twice more at each limit. Seeds: FlowCutter 0, Tamaki 42, Jdrasil 42
(`qctn.plans.pace`), recorded per plan. `planning_s` is the wall time of `qctn.plans.generators.generate`: the
order search (solver process included, with the wait for its output) and the conversion to steps. Building the
bond graph is not in it (median 1.4 ms, at most 0.09 s; in `meta`). Girvan–Newman was run up to 11000 tensors,
so on every network for which the release has a `gn` plan; it is skipped on the three larger ones.

Four tasks (shards 9, 12, 15, 18; 52 networks) landed on DGX107 while another user's jobs took its load average
from 18 to 85. Their output is set aside as a comparison (below) and the four shards were rerun on DGX109 and
DGX110 (array 256779). The dataset's planning times are therefore all from nodes with a load average of 0.3 to
12.7 (median 10.5: our own 7 to 9 tasks on a 40-core node, or 2 in the rerun; `meta.load1`). In all 4.3
task-hours for the dataset (34 CPU-hours allocated) and 0.9 for the set-aside runs.

Result: 4130 plan records on 254 networks, 2334 distinct plans. Of the 3302 runs of repeat 0, 3298 gave a plan,
2315 of them distinct (6 to 11 per network, median 9).

### Planning seconds

`results/bench_planning.csv` (repeat 0, compute node), next to phase 3's medians on the login node:

| generator | limit | plans | median | mean | 90th pct | max | sum | phase 3 median |
|---|---|---|---|---|---|---|---|---|
| `mf` | | 254 | 0.053 | 0.10 | 0.18 | 3.5 | 26 | 0.08 |
| `gn` | | 251 | 2.1 | 11.7 | 21.9 | 598 | 2943 | 2.55 |
| `minfill_mrs` | 10 s | 254 | 0.046 | 0.28 | 0.29 | 13.5 | 72 | 0.11 |
| `minfillbg_mrs` | 10 s | 254 | 0.33 | 1.7 | 5.7 | 39.9 | 426 | 0.51 |
| `fc` | 10 s | 254 | 10.01 | 10.02 | 10.03 | 10.5 | 2544 | 10.04 |
| `tamaki` | 10 s | 254 | 10.14 | 10.19 | 10.20 | 14.9 | 2587 | 10.22 |
| `jdrasil` | 10 s | 254 | 10.12 | 9.08 | 10.15 | 11.1 | 2306 | 10.15 |
| `fc` | 1 s | 254 | 1.008 | 1.02 | 1.04 | 1.7 | 259 | |
| `tamaki` | 1 s | 254 | 1.17 | 1.23 | 1.53 | 1.7 | 312 | |
| `jdrasil` | 1 s | 254 | 1.13 | 1.16 | 1.33 | 2.4 | 294 | |
| `fc` | 0.1 s | 254 | 0.108 | 0.14 | 0.14 | 3.9 | 36 | |
| `tamaki` | 0.1 s | 254 | 0.23 | 0.31 | 0.49 | 4.0 | 79 | |
| `jdrasil` | 0.1 s | 253 | 0.23 | 0.32 | 0.46 | 4.1 | 81 | |

All seven at the standard limits, one after another, take 32.5 s per network at the median and 42.9 s at the
mean (10905 s for the 254; 90th percentile 59 s, at most 649 s).
Girvan–Newman's largest runs are GROVER_11 (10262 tensors, 598 s), `pricingcall_…_21` (220 s) and QWALK_7
(198 s). Jdrasil ends on its own before 10 s on 30 networks. The two MinFill heuristics take over 10 s where
they are stopped and fall back.

### What the solvers do at short limits

Pilot, `experiments/bench_limits.py` (job 256732 on a compute node, `results/bench_limits.csv`): on 8 networks of
52 to 29499 tensors, each anytime solver twice at each limit, started as `qctn.plans.pace.run` starts it and
watched after the SIGTERM.

- **FlowCutter** has a first decomposition after 0.02–0.06 s and ends 1 to 260 ms after the SIGTERM. Its output
  file is complete when `pace.run` reads it (up to 1 s after the signal) in every case but GROVER_13 at 0.1 s,
  where it has none. At the instant of the signal, when QXGraphDecompositions' `flow_cutter` reads, the file was
  incomplete in 13 of 48 runs (2 at 10 s, 6 at 1 s, 5 at 0.1 s).
- **Tamaki** writes its decomposition when stopped, 0.1–0.7 s after the signal (return code 143). At 0.1 s the
  JVM is not far enough to answer (no decomposition, return code 143 or −15). At 1 s it answers, but on networks
  from about 500
  tensors its answer is a decomposition it has not yet improved: width 602 on QFT_21 where 10 s gives 25, 482
  on RQC_7_20 (29), 2036 on QNN_17 (24). On QWALK_7 it is 8261 even at 10 s, and on GROVER_13 at 10 s the
  answer comes 2.1 s after the signal, too late for the 1 s read.
- **Jdrasil** prints 0.11–1.05 s after the signal; valid at 1 s and 10 s on all 8, wider at 1 s on the large
  networks (54 against 37 on GROVER_13). At 0.1 s the JVM gives nothing. On GHZ_999 it ends on its own after 2 s.

In the full run (repeat 0, 254 networks; `results/bench_generation.csv`, `bench_limits_summary.csv`):

| | 10 s | 1 s | 0.1 s |
|---|---|---|---|
| FlowCutter: no decomposition, MinFill used | 0 | 0 | 2 (the two largest networks) |
| FlowCutter: same plan as at 10 s | | 226 | 127 |
| FlowCutter: costlier / cheaper than at 10 s (hyperindex flops) | | 21 / 7 | 93 / 29 |
| Tamaki: no decomposition, MinFill used | 1 (`pricingcall_…_25`) | 0 | 236 |
| Tamaki: same plan as at 10 s | | 48 | 1 |
| Tamaki: plan too large for the GPU (hyperindex form) | 21 | 82 | 20 |
| Jdrasil: no decomposition, MinFill used | 0 | 5 (GHZ, about 3900 tensors) | 253, 1 error |
| Jdrasil: same plan as at 10 s | | 67 | 0 |
| Jdrasil: costlier / cheaper than at 10 s | | 152 / 34 | 194 / 56 (MinFill's plan) |
| Jdrasil: plan too large for the GPU | 9 | 15 | 20 |
| FlowCutter: plan too large for the GPU | 15 | 15 | 15 |

"Too large": over 15 GB of live tensors, or a step with more than 52 einsum labels. MinFill's own plan is too
large on 20 networks, Girvan–Newman's on 34, `minfill_mrs`' on 39, `minfillbg_mrs`' on 24.

So "0.1 s" is not a setting of the two Java solvers: the plan is MinFill's, paid for with 0.2–0.5 s of JVM
start (Tamaki returns its own plan on 18 networks of up to 1168 tensors, median 185). One Jdrasil run at 0.1 s
(QNN_18) printed text that is not a decomposition and `generate` raised; it is recorded as an error and has no
plan. FlowCutter does work at 0.1 s: a plan of its own on 252 of 254 networks, the 10 s plan on half of them.
At 1 s, FlowCutter's plan is the 10 s plan on 89% of the networks; Jdrasil's is costlier on 60% (median +0.46
in log2 flops, 90th percentile +3.6); Tamaki's is too large to run on 82 networks (32%, against 21 at 10 s) and
costlier on most others (median +1.4 where both compile). The measured contraction times are in the timing
section below.

The two MinFill heuristics, at their 10 s limit, fall back on 14 (`minfillbg_mrs`) and 2 (`minfill_mrs`)
networks, all of 2677 tensors or more. That includes the fallbacks the release shows (GROVER_9, _11, _13, QNN_25,
QWALK_6, _7 and the pricing-call circuits of 21 to 25 qubits) and QFT_qasm_33 to _35, QNN_23 and QNN_24.

### Repeated runs with the same seed

`results/bench_repeats.csv`, `bench_repeats_summary.csv`: three runs of each anytime solver at each limit on the
46 sampled networks, same seed, same node, minutes apart.

| | limit | all three identical | two distinct plans | fallback in some runs only | largest spread, log2 flops |
|---|---|---|---|---|---|
| FlowCutter | 10 s | 46 | 0 | 0 | 0 |
| FlowCutter | 1 s | 46 | 0 | 0 | 0 |
| FlowCutter | 0.1 s | 45 | 1 | 0 | 1.6 |
| Tamaki | 10 s | 42 | 4 | 0 | 0.87 |
| Tamaki | 1 s | 43 | 3 | 0 | 0.30 |
| Tamaki | 0.1 s | 35 | 11 | 11 | 26.6 |
| Jdrasil | 10 s | 45 | 1 | 0 | 1.07 |
| Jdrasil | 1 s | 41 | 5 | 1 | 6.7 |
| Jdrasil | 0.1 s | 46 | 0 | 0 | 0 (always MinFill) |

No configuration gave three different plans. With a fixed seed the solvers are deterministic programs; what
varies is how far they get before the signal. At 10 s that changes the plan on 4 of 46 networks for Tamaki and 1
for Jdrasil, by less than 1.1 in log2 flops. Near the edge of what a limit allows it changes more: at 0.1 s
Tamaki sometimes answers and sometimes doesn't (11 networks), and the plan then differs by up to 2^26.6 in
flops. The deterministic generators (`mf`, `gn`, the two MinFill heuristics when they finish) were not repeated.

### The same runs on a loaded node

`results/bench_planning_load.csv`: the set-aside runs of 52 networks on DGX107 (load average about 68, over its
40 cores) against their reruns (load about 3).

- `mf`, `gn`, `minfill_mrs`, `minfillbg_mrs` took 1.4 to 1.6 times as long at the median (up to 2.2) and gave the
  same plans, except that `minfillbg_mrs` was stopped at 10 s on 3 networks instead of 1.
- The anytime solvers took the same time (the limit) and returned other plans: Tamaki at 10 s the same plan on
  38 of 72 runs, costlier on 19, cheaper on 15 (up to +3.4 in log2 flops); Jdrasil at 10 s the same on 58,
  costlier on 12 (up to +4.0); FlowCutter at 10 s the same on 71. At 1 s: FlowCutter 67 of 72, Tamaki 47 (up to
  +16), Jdrasil 41 (costlier on 26, up to +10.8).

A planning time, and for the anytime solvers the plan itself, belongs to a machine and its load. The `host`
field and `meta.load1` are there for that reason.

## Step 2: timing protocol

`experiments/bench_time.py`, `qctn.bench.protocol`. Per plan, as agreed for the project: complex64, the leaves
on the GPU before timing, 1 warm-up and 50 measured runs of the whole plan between CUDA events, every run's
time kept; the mean is the statistic, median and min are in the tables (`qctn.execute.time_program`, unchanged).
Hyperindex mode is the reference; dense is an extra.

A circuit's plans run back to back in one process on one GPU (a **block**):

- each distinct plan of repeat 0 once. Runs that gave the same step list (same plan hash) are timed once, under
  the first record in a fixed order (10 s and unlimited runs first, generators in the paper's order), and the
  other records point to that timing through the hash;
- the **MinFill plan three times**: first, in the middle and last (`control` = `start`, `mid`, `end`);
- the plans in between in a seeded random order (seed from circuit, mode and session), so a generator's place
  in the block doesn't follow from its name;
- on the sampled circuits, in the reference block, **plans that several generators produced are timed again**
  under each further generator's name (at most 3 per circuit, copies of the MinFill plan last, since that plan
  has its three timings anyway; role `duplicate`).

Before a block the network is rebuilt and its hash checked against the record. The GPU's state just before the
block is recorded (`device_state`), and a session does not start on a GPU that another process is using. Plans
are not run if their largest sum of live tensors is over 15 GB, if a step has more than 52 einsum labels, or
if the predicted run time is over 10 s (`results/p4_estimate.csv`); a plan stops being repeated once its measured
runs add up to 250 s (status `budget`). These limits were set for the GPU budget of this run (the full run of
phase 4 used 600 s for both and never reached them); they are in each record's `protocol`.

Sessions:

- **s1**, the reference: all 254 networks in hyperindex mode; on the sample also the duplicates and a dense
  block. 12 Slurm tasks.
- **s2**: the sample again in hyperindex mode, on other nodes, the same afternoon. 3 tasks.

The dense blocks and the s2 blocks predicted to take over 300 s were left out to keep the GPU time for the
reference blocks: dense for GROVER_13, QFT_21, QFT_IQFT_23, QFT_qasm_34, QNN_25, RQC_3_7_43 and
`pricingcall_…_25` (39 dense blocks remain), s2 for GROVER_13, QNN_25, QWALK_7 and `pricingcall_…_25` (42
remain, 24 to 3995 tensors, all 14 families). `results/bench_inventory.csv` lists every planned timing,
`results/bench_shards.csv` the blocks per task.

## What was timed

Slurm arrays 256787 (s1, 12 tasks, at most 4 and later 6 at once, partition `nchc`, DGX103, DGX104 and DGX106,
two tasks per node on GPUs 0 and 1) and 256788 (s2, 3 tasks, partition `normal`, DGX109 and DGX110), 15 December
2026, 14:53 to 16:33. Tesla V100-SXM2-16GB, CuPy 14.2.0, CUDA 12.9 runtime, code at `64f200f` (s2 and the first
four s1 tasks) and `7c8a750` (the other eight; the difference is how the GPU index is recorded). At submission 7 of the 64 GPUs on
the eight nodes up were allocated (6 by other users on DGX101 and DGX107, 1 by this project's cost-model work);
DGX105 and DGX111 were down and DGX108 drained. Every session started on a GPU with no other process and 0 to
3 MiB in use. `results/bench_sessions.csv` has one row per task.

GPU time: s1 7.96 h, s2 0.88 h, pilot 0.48 h, 9.3 GPU-hours in all (seconds inside the tasks; Slurm's accounting
is switched off here), of a budget of 15. The inventory had predicted 9.9 for s1 and s2.

`results/bench_timings.csv` (one row per timing record), 3741 records:

| | timed, 50 runs | fewer runs | warm-up over 10 s | out of memory | not run: memory | not run: over 52 labels | not run: predicted over 10 s |
|---|---|---|---|---|---|---|---|
| s1 hyperindex, 2315 distinct plans | 1989 | 2 | 2 | 44 | 247 | 29 | 2 |
| s1 dense, 39 circuits | 313 | 0 | 1 | 4 | 26 | 0 | 0 |
| s2 hyperindex, 42 circuits | 346 | 0 | 0 | 4 | 26 | 0 | 0 |

plus the MinFill plan's second and third timings (458 in s1 hyperindex on 229 circuits, 72 dense, 84 in s2) and 92
duplicates on the 46 sampled circuits. Of the 3298 plan records of repeat 0, 2904 have a timed plan in
hyperindex mode. 253 of the 254 networks have at least one (QFT_IQFT_25 has none); the MinFill plan ran on 229
(on the other 25 it needs too much memory: RQC 14, QFT 8, QFT_IQFT 2, QFT_qasm 1). A timed plan takes 0.003 to
5.1 s per run (median 0.094 s); the MinFill plans together 50.0 s (median 0.104 s).

The five plans that hit a time limit are all Tamaki's: at 1 s on QFT_qasm_28 (6.2 s per run, 41 runs) and
QFT_qasm_29 (warm-up 11.7 s), at 10 s on QNN_25 (8.0 s, 32 runs) and QNN_24 (warm-up 26 s), and at 1 s on RANDOM_15
in dense form (22 s). The model predicted 0.4 to 1 s for them, so `a + b·ops + c·flops` is off by a factor of
10 to 30 on plans of this kind.

Checks: every plan of a network contracts the same amplitude. Of the 3354 completed timings, 84 differ from
their network's median by more than 1e-3 relative, all on 11 circuits whose amplitude is below 6·10^-7 (Grover,
the pricing-call circuits of 21 to 25 qubits, QNN_21, QNN_25, VQE_16), which is complex64 rounding as in the
full run. The dataset validates (`Dataset.validate()`: schema, hashes recomputed from the steps, links).

Plans shared by generators: in the whole dataset the only step list that two different generators produce is
the MinFill plan itself, when a solver falls back to it (513 records, 17 of them at the standard limits, on
14 networks). No two generators ever arrive at the same non-MinFill step list. So the "identical plans" the
release labels differently are fallbacks, and the 92 duplicate timings here are all the MinFill plan under
Jdrasil's (44), Tamaki's (40) or a MinFill heuristic's (7) or FlowCutter's (1) name.

## Noise

`results/bench_noise.csv` (pairs in `bench_noise_pairs.csv`). Each line is the relative difference between two
numbers that should be equal, |a − b| / mean(a, b), mean of 50 runs each, hyperindex mode unless noted.

| level | what is compared | pairs | median | 90th pct | 95th pct | max |
|---|---|---|---|---|---|---|
| repeats | standard error of a 50-run mean, relative | 2969 timings | 0.11% | 0.29% | 0.36% | 5.4% |
| within a block | the MinFill plan's three timings, pairwise (both sessions) | 813 on 229 circuits | 0.51% | 1.8% | 2.7% | 5.0% |
| within a block, dense | the same | 108 on 36 circuits | 0.51% | 2.2% | 4.0% | 6.4% |
| identical plans | a plan timed again under another generator's name, same block | 92 on 46 circuits | 0.46% | 1.8% | 2.5% | 4.8% |
| across sessions, times | a plan in s2 against s1 (other node, same afternoon) | 346 on 42 circuits | 3.5% | 7.8% | 8.7% | 11.4% |
| across sessions, relative times | the same after dividing by the block's MinFill time | 346 | 0.81% | 3.1% | 3.8% | 7.4% |

- The repeats are the smallest part: two means of the same plan in one block differ by five times the standard
  error of either. The noise is between timings, not between runs.
- Within a block there is no drift: start to middle +0.07%, start to end +0.13% at the median.
- By time scale, the 95th percentile within a block is 3.4% for plans under 10 ms, 2.8% from 10 to 100 ms, 2.2%
  above 100 ms (the MinFill timings; the duplicates agree: 0.9%, 2.0%, 3.0% on fewer pairs).
- Across sessions the absolute times move together: per pair of nodes the median offset is between −6.0% (DGX103
  against DGX110) and +3.5% (DGX106 against DGX109). Dividing by the block's MinFill time removes most of it.
- The pilot adds two cases outside this table. On DGX102 the first GPU was in use by two processes outside the
  scheduler; next to them, plans of a few milliseconds ran in three quarters of the time they take on a clean
  GPU (the card is kept at full clock; an idle one starts at 135 MHz) and one MinFill control was 14% slower
  than the other two. Sessions now refuse such a GPU. And the full run of phase 4 had 171 of the hyperindex,
  non-RQC plans that are identical in the two runs (MinFill's included) on DGX108. The 167 of them with a time
  in both runs took 22% longer there than here at the median (2 to 4% on DGX107, DGX109 and DGX110). DGX108 has
  since been drained.

**What the benchmark can resolve.** Two plans of one circuit, timed in the same block, differ beyond the noise
(95%) when their means differ by more than 2.7% (3.3% under 10 ms, 2.4% above 100 ms; controls and duplicates
pooled). Across sessions the same holds for times relative to MinFill at 3.8%, and for absolute times at about
9%, more between unlike nodes. `results/bench_resolved.csv` applies the within-block threshold to s1:

- the plans of a circuit spread by a factor of 1.27 at the median (max / min mean time; 2.7 at the 75th
  percentile, 6.5 at the 90th);
- of the 7279 pairs of distinct plans of a circuit, 4332 (60%) are resolved;
- the fastest plan is resolved from MinFill's on 159 of 229 circuits (it is at least 5% faster on 114, 10% on
  79, 50% on 35; median 4.7%);
- the fastest plan is resolved from the second fastest on 60 of 253 circuits. A label "the best plan" is a
  measured fact on a quarter of the circuits; on the rest the top two are the same within the noise.

## Our plans against the release's

`results/bench_vs_release.csv`, `bench_vs_release_summary.csv`: our plan of each generator at the standard limit
against the release's plan of that generator on the same network, as timed in the full run
(`results/p4full_timing.csv`), 1798 release plan and mode pairs on 253 networks. "Relative" divides each time by
the MinFill time of its own run.

Identical step lists (hyperindex mode): `mf` 228 of 232, `gn` 207 of 210, `fc` 227 of 237, `minfill_mrs` 196 of
201, `minfillbg_mrs` 211 of 218, `tamaki` 48 of 221, `jdrasil` 0 of 219, as in phase 3.

**Identical plans, the two runs** (`fc`, `gn`, the MinFill heuristics, `tamaki`; not `mf`, whose relative time is
1 by construction):

| | pairs | this run / full run, median (10th–90th pct) | relative, median | relative, median abs. dev. | 95th pct |
|---|---|---|---|---|---|
| hyperindex, not RQC | 555 | 0.950 (0.81–1.01) | 1.001 | 1.2% | 6.6% |
| dense, sample | 147 | 0.936 (0.82–1.04) | 1.000 | 1.4% | 7.7% |
| hyperindex, RQC | 324 | 0.947 (0.79–1.03) | 0.999 | 2.5% | 54% |

"Pairs" counts the identical plans with a time in both runs (column `ratio` of `bench_vs_release.csv`); the
ratio of the two runs is over those. The three relative columns also need the MinFill time of both runs' blocks
(column `rel_ratio`), which leaves 538, 140 and 287 pairs. The 555 leave out MinFill's own plans; with them the
hyperindex, non-RQC plans identical in both runs are 706, 698 with a time in both, and that is the set the 171
and 167 plans on DGX108 above are counted in (130 of the 555 are among them).

This run is 5% faster than the full run at the median, and 18% faster on the plans the full run had on DGX108
(above). Relative to MinFill the two runs agree: median 1.00, half of the plans within 1.2%, 95% within 6.6%.
That is wider than the 3.8% between this run's two sessions; the full run was a month earlier (13 November),
on other nodes, one of them slow. The RQC rows in hyperindex mode don't agree and aren't expected to: the full run's
RQC networks had other, unrecorded gate draws (95th percentile 54%).

**Jdrasil and Tamaki, where the plans differ** (relative time of our plan / of the release's, hyperindex):

| | pairs timed in both | median | 10th–90th pct | ours faster by over 5% | slower by over 5% | sum of ours / sum of theirs |
|---|---|---|---|---|---|---|
| Jdrasil, not RQC | 139 of 147 | 0.995 | 0.97–1.04 | 10 | 12 | 0.94 |
| Jdrasil, RQC | 70 of 72 | 0.995 | 0.86–1.19 | 12 | 16 | 0.94 |
| Tamaki, not RQC | 84 of 91 | 1.000 | 0.97–1.05 | 7 | 9 | 1.53 |
| Tamaki, RQC | 68 of 82 | 0.995 | 0.87–1.16 | 13 | 13 | 1.02 |

At the median our Jdrasil and Tamaki plans run as fast as the release's, though none of the Jdrasil plans and
a fifth of the Tamaki plans are the same. Phase 3's flops gap for Jdrasil (median +0.38 in dense log2 flops)
doesn't show in the times (hyperindex flops: +0.06). The spread is real on single circuits, in both directions:
Jdrasil 3.0 times slower on QFT_29 and 1.9 on QFT_28, 16% faster on QFT_IQFT_18; Tamaki 10.7 times slower on
QNN_25 (the plan that hit the time limit; it is why Tamaki's sum is 1.53) and 2.1 times faster on QFT_qasm_34.
The RQC rows carry the draw difference as well. Pairing the release's times with our planning times, as the
full-process analysis did for these two generators, is therefore right at the median and wrong by up to a
factor of 10 on single circuits; `results/bench_table.csv` removes the need for it.

## Shorter limits: contraction time

`results/bench_limits_summary.csv`. Each solver's plan at 1 s and at 0.1 s against its own 10 s plan, in the
same block (hyperindex, s1). "Differ": plans with another step list than the 10 s plan.

| | timed at both limits | same plan | differ: slower by over 5% / faster by over 5% | differ: median ratio | largest ratio | sum of times / sum at 10 s |
|---|---|---|---|---|---|---|
| FlowCutter 1 s | 234 | 226 of 254 | 4 / 1 of 20 | 1.016 | 1.5 | 1.011 |
| FlowCutter 0.1 s | 225 | 127 | 27 / 10 of 98 | 1.009 | 7.5 | 1.097 |
| Tamaki 1 s | 162 | 48 | 41 / 9 of 118 | 1.000 | 9.2 | 1.357 |
| Tamaki 0.1 s (MinFill on 236) | 212 | 1 | 84 / 19 of 211 | 1.019 | 11.6 | 1.106 |
| Jdrasil 1 s | 234 | 67 | 42 / 8 of 168 | 1.005 | 5.1 | 1.170 |
| Jdrasil 0.1 s (MinFill on 253) | 228 | 0 | 77 / 21 of 228 | 1.022 | 6.8 | 1.236 |

- FlowCutter at 1 s is as good as at 10 s: 89% the same plan, and the others cost 1% in total. At 0.1 s it
  still returns its own plan and loses 10% in total, concentrated in 27 circuits.
- Jdrasil at 1 s loses 17% in total. Most of its plans change, the typical one by nothing (median 1.005), 42
  by more than 5%.
- Tamaki at 1 s loses 61 of its 223 timed plans (too large to run) and 36% of the time on the rest.
- The assumption "a 1 s plan is as good as the 10 s plan" holds for FlowCutter and not for the two Java solvers.

**Best of seven** (`results/bench_limits_best.csv`; the 229 circuits with a timed MinFill plan; the anytime
solvers at the given limit, the other four as they are; planning one after another):

| anytime limit | contraction time saved against MinFill | planning, median per circuit | planning, all circuits | break-even repeats, whole benchmark | best plan is MinFill's |
|---|---|---|---|---|---|
| 10 s | 24.5% (37.8 s of 50.0 s) | 32.1 s | 9808 s | 799 | 12 |
| 1 s | 23.2% | 5.6 s | 3907 s | 335 | 15 |
| 0.1 s | 21.5% | 2.9 s | 3302 s | 305 | 29 |

The full-process analysis had 22% and 782 repeats at 10 s from the release's plans; with our own plans, timed
in one pipeline, it is 24.5% and 799. Cutting the anytime limits to 1 s keeps 95% of the saving and more than
halves the break-even. Below that the planning time is Girvan–Newman's (2668 s of the 3302 s) and the saving
comes from the generators without a limit: at 0.1 s the best plan is `gn`'s on 76 circuits, `minfill_mrs`' on
52, `minfillbg_mrs`' on 43. At 10 s it is Jdrasil's on 97, `minfill_mrs`' on 44, `gn`'s on 31, Tamaki's on 28,
MinFill's on 12, `minfillbg_mrs`' on 11 and FlowCutter's on 6.

Per generator against MinFill (standard limits, circuits where both ran; a difference counts above 2.7%):
Jdrasil is faster on 105 and slower on 27 of 229 (sum of times 0.81 of MinFill's), `gn` 81 and 32 of 193
(0.84), Tamaki 81 and 31 of 212 (0.93), FlowCutter 60 and 65 of 220 (0.83), `minfillbg_mrs` 63 and 51 of 217
(0.93), `minfill_mrs` 58 and 50 of 204 (1.08).

Dense mode on the sample: a plan takes 1.78 times as long in hyperindex form as in dense form at the median
(470 plans timed in both; 1.75 in the full run).

## Limits

- One GPU type, one executor, one afternoon. The second session is the same day on other nodes of the same
  type; "another day" and "another GPU model" are not in the data. The comparison with the full run (a month
  earlier) is the only longer baseline, and it mixes in a slow node.
- The reference session ran two tasks per node at once. Whether a neighbour on the same node changes a timing
  was not tested.
- The time limits of this run (10 s predicted, 250 s measured per plan) are tighter than the paper's 10
  minutes. They cut five Tamaki plans; nothing else reached them.
- The second session and the dense blocks leave out the sampled circuits with the longest blocks (four and
  seven), so the noise across sessions is measured up to 3995 tensors and 2.4 s per run.
- Planning times are from one CPU model, with 2 to 9 of our own generator tasks per node. The loaded-node
  comparison is one node on one occasion. Girvan–Newman was not run on the three networks over 11000 tensors.
- Repeated generator runs cover the anytime solvers on 46 networks with one seed each; other seeds were not
  run, so "how much a plan depends on the seed" is not measured here (phase 3 has four seeds on one circuit).
- Plans that don't fit the GPU are recorded and not timed; no slicing.
- The network hash covers structure and hyperindex groups, not values (see Format).
- Solver commits are the pinned ones of `scripts/setup_solvers.sh`; the checkouts under `external/` were not
  re-read.

## Reproduce

    PYTHONPATH=src .venv/bin/python experiments/bench_generate.py circuits
    sbatch -p <partition> -c 8 --wrap "PYTHONPATH=src .venv/bin/python experiments/bench_limits.py"
    BENCH_TAG=gen1 sbatch --array=0-19%20 -p <partitions> -t 02:30:00 scripts/slurm/bench_generate.sbatch
    PYTHONPATH=src .venv/bin/python experiments/bench_generate.py collect --raw results/raw/bench/gen1
    PYTHONPATH=src .venv/bin/python experiments/bench_time.py inventory --max-run 10
    BENCH_TAG=time1 sbatch --array=0-11%4 -p nchc -t 01:45:00 scripts/slurm/bench_time.sbatch s1 --max-run 10 --budget 250
    BENCH_TAG=time1 sbatch --array=0-2 -p normal -t 00:50:00 scripts/slurm/bench_time.sbatch s2 --max-run 10 --budget 250
    PYTHONPATH=src .venv/bin/python experiments/bench_time.py collect --raw results/raw/bench/time1
    PYTHONPATH=src .venv/bin/python experiments/bench_analyze.py

The anytime solvers' plans, and so the plan hashes and everything after them, depend on the machine and its
load; a rerun reproduces the format and the protocol, not every number. Loading and checking the published
dataset needs none of that:

    from qctn.bench import Dataset
    ds = Dataset.load("results/bench_v1")
    assert ds.validate() == []
    table = ds.table()   # one row per plan record and mode: generator, limit, planning_s, n, mean, median, min, std

# Where the deck departs from PROPOSAL.md (and why)

## Slide numbering
Two primer slides were added after proposal slide 3 (user request, Oct 1 2026), so **deck number = proposal number + 2**
from proposal slide 4 on (then 53 slides + B1–B6). Section ids keep the proposal numbers (`s04` … `s51`); the primer slides
are `s03a` (bags and width on a star, two orders) and `s03b` (treewidth on tree / cycle / 3×3 grid / K₅).
A reproduction section (`rp1`–`rp5`, `deck/slides/repro.html`, Nov 2026) sits between Acts IV and V as deck slides 51–55,
so from proposal slide 49 on (Act V) **deck number = proposal number + 7**; the deck now has 58 slides + B1–B6.
It is not in the proposal: it records phase 1 of `src/README.md` (see `src/notes/deviations.md`).
Four slides on phases 2–4b were added after `rp4` (user request, Nov 13 2026): `rp5` the release next to the paper (grouped from
`src/notes/release-issues.md`), `rp6` what the labels track, `rp7` where a QXTns run spends its time, `rp8` identical plans with
different labels; "Next" moved from `rp5` to `rp9`. The section is now deck slides 51–59, so from proposal slide 49 on (Act V)
**deck number = proposal number + 11**; the deck has 62 slides + B1–B6. Traces R5–R8 (`traces/fig_repro.py`) read `results/p4q_*`,
`p4full_*`, `p4_timing.csv` and `p2_split_sources.csv`.
Until Dec 2026 a few ranges on `rp6`–`rp8` were aggregated differently from the prose in `src/notes/deviations.md` (Phase 4b) and
`src/notes/release-issues.md`. They now state the same numbers with the same definitions, written out in both places and asserted
in `test_R7_time_breakdown` and `test_R6_what_the_labels_track`: every range is over the 17 QASM circuits; a phase share is the
phase's time summed over a circuit's plans over the sum of the four phases (indices 47–52%, tensor_data 29–46%, einsum 2–15%,
host-side 85–98%); a ratio is the median over a circuit's plans of the per-plan ratio (CPU / GPU 0.74–1.02 on 15 circuits,
einsums alone 0.6–10%, 0.5–0.7 and 1.3–4.1 ms per step). What changed where:
- notes: phase shares (were 43–53, 30–46, 2–17, 1–6: no single definition gives these from `p4q_timing.csv`; the nearest is the
  per-plan range 43–54, 29–47, 1–17, 0.4–6, now quoted in brackets), host-side share (was 83–98), CPU / GPU (was 0.72, the ratio
  of per-circuit medians), bookkeeping share (was 36–52, same reason; now 36–55), the mock column's step-by-step Spearman range
  (was 0.73–0.98; the largest value is 0.9745), two 95% intervals of the Phase 4b table and the "other host-bound variants" range
  (now as in `p4q_summary.csv`), one identical-plan time (9.88 s, now 9.87);
- slides: einsums alone (was 0.5–10% per plan, now the per-circuit median 0.6–10%), ms per step (the trace rounded 4.147 to 4.15
  and then to 4.2, and 0.647 to 0.7; texts now come from unrounded values: 4.1 and 0.6).
`rp6` (deck slide 56) keeps both figures for the noise ceiling and says what each is: the chart's dashed line is the
re-measurement's mean over the chart's 15 circuits (0.57), the table's last row its median over all 223 (0.64). It is one
simulation, with mean 0.57 on both sets and median 0.62 and 0.64; each panel compares like with like.
The narrative arc (`F00`, deck slides 8 and 60) printed "slides 51–53" for Act V; it is 60–62 since the reproduction section,
which has no box in the arc. `test_F00_arc` and `test_slide_numbers_in_comments_and_readme` now check the arc, the file header
comments and the README row against the deck's own numbering.
A "beyond the paper" section (`bx1`–`bx8`, `deck/slides/beyond.html`, Dec 2026) follows the reproduction section as deck slides
60–67: `bx1` the two questions, `bx2`–`bx4` the whole process against plain MinFill (`src/notes/ext-full-process.md`), `bx5`–`bx7`
a calibrated cost function (`src/notes/ext-cost-model.md`), `bx8` what comes next. From proposal slide 49 on (Act V)
**deck number = proposal number + 19**; the deck has 70 slides + B1–B6. Traces X1–X6 (`traces/fig_beyond.py`) read `results/fp_*.csv`
and `results/cm_*`. `rp9` is no longer "Next": it says what the closed reproduction leaves open and that phase 5 was replaced by
this section. The arc has a seventh box, "Reproduction" (deck slides 51–67, both sections), without minutes: its time in the talk
isn't decided. Later results are named on `bx1` and `bx8` and get their slides before `bx8` (see below for the two that have).
When these slides were written, four cost-model numbers differed from the notes; the slide followed the committed result file.
All four are resolved (`src/notes/ext-cost-model.md` now has the result files' values, and one result file was added):
- Spearman of the cost model on the full run, dense: 0.95 (`cm_ranking_summary.csv`: 0.95499); the notes had 0.96.
- Full-run nodes, measured over predicted: 1.11–1.12 and "11–33% slower" (`cm_nodes.csv`: 1.1053 to 1.3323); the notes had 1.10–1.12.
- CuPy's slow element-wise kernels: "35–64 times slower per element", from the V100 calibration's prices in `cm_terms.csv` (the
  `*_wide` price times 18 or 20 axes over the plain per-element price, for copy and for multiply); "about 50 times" is no longer used.
- Plain sum against the pipeline: `bx5` first showed a comparison of two predictions (`cm_add` / `cm`), because the measured one was
  only in the raw output. `results/cm_pipeline.csv` now holds it, and the slide shows the measured figures: the plain sum of the
  synchronised step times is 5.7% (hyperindex) and 11.5% (dense) above the end-to-end time, the recursion 0.9% and 3.1%.
Generator medians are rounded half up from the CSV's decimals (0.415 → 0.42, 2.065 → 2.07), as in the notes.
Two more results joined the section (Dec 2026), after the cost-function slides and before `bx8`: `bn1`–`bn3` the open benchmark
(`src/notes/ext-benchmark.md`: the record format, the noise and what it resolves, what a time limit buys) and `bl1`–`bl3` learning on
top of the cost function and which generators to run (`src/notes/ext-residual-ranker.md`: picks against the noise floor, total time
against the number of contractions, the recipe by the size of the MinFill plan). The section is now deck slides 60–73, the arc's
box 51–73, Act V 74–76; from proposal slide 49 on **deck number = proposal number + 25**; the deck has 76 slides + B1–B6. Traces
X7–X12 read `results/bench_*.csv` and `results/rr_*.csv`. Slides changed by these results: `bx1` (four results done, larger circuits
running), `bx2` (the rerun confirms the numbers; "generating the candidates is what costs" now says "with seven generators"),
`bx3` (the "not measured" box on shorter limits became the measured 335 repeats against the assumed 262), `bx4`, `bx5` (above),
`bx7` (the head-to-head with a trained ranker is `bl1`), `bx8`, and `rp9` (random circuits: the benchmark draws them with a recorded seed).
Where these slides and the notes word a number differently:
- `bl2`'s table marks the best realisable strategy per row from `rr_select_by_n.csv`; at 1000 contractions MinFill + FlowCutter
  everywhere (0.815) and the threshold (0.818) differ by less than their intervals, and the slide marks the smaller.
- `bl3` gives the threshold as 2^29, the value chosen in four of the five folds (2^30 in the fifth); the notes write 2^29–2^30.
- `bn2` compares identical plans with the release's on the 538 pairs that have a time relative to MinFill in both runs (the notes'
  table counts 555 pairs timed in both); median and 95th percentile are the same (1.00, 6.6%).
- `bn3` counts Jdrasil at 0.1 s as MinFill's plan on 253 networks and no plan on one (an error), as the notes do; the bar shows 254.
A fifth result joined the section (Dec 2026), before its last slide: `lc1`–`lc4` larger circuits (`src/notes/ext-bench-large.md`: the
range and the reference set, break-even per network and for the set, which networks, the cost function on these plans). `bx8` is no
longer "Next": it puts the release's circuits and the larger ones side by side and ends the section on "it depends on how often the
network is contracted, and how large it is". Two backups follow B6: B7 (other gate draws) and B8 (extension: cotengra search, the
only place where a planner outside the paper's seven appears). The section is now deck slides 60–77, the arc's box 51–77, Act V
78–80, backups 81–88; from proposal slide 49 on **deck number = proposal number + 29**; the deck has 80 slides + B1–B8. Traces
X13–X18 read `results/bl_*.csv`. The slides on the first four results (`bx2`–`bl3`) now say in their titles or boxes that they are
about the release's circuits (a MinFill contraction of 0.1 s at the median).
Where the larger-circuit slides and the notes word a number differently, or a slide number is derived:
- Girvan–Newman is counted with a 30 s limit on every one of these slides, and `lc1` and `lc2` say that the limit is our choice and
  give the 300 s variant (set break-even 129 and 111).
- `lc3`'s two rows were by tensors (up to 2000, over 2000) until the gate-order result and are by qubits since (from 24, up to 22; see
  the paragraph on gate order below). Either pair is summed in the trace from the per-network rows of `bl_res_circuits.csv` with the
  definitions of `bl_res_strategies.csv`; that table has no row for them. The rows by tensors agree with the notes' text (74%, 34;
  62%, 0.9; 30%, 77; 0.1%) and stay in the trace (`X15:by_size`) and in the slide's notes.
- `lc4` gives the cost function's bias per generator from `bl_res_model.csv`: MinFill's plans 8.9% low, the others' 7–11% (Girvan–Newman
  7.1% on three plans; the notes' summary says 8–11%), Tamaki's 36.3%. "8 of 24 plans of other generators ran out of memory between
  11 and 13 GB" counts the reference session and the additions together and includes four plans of the extension, which the slide says.
- B7 counts "the same generator in every draw" and "saving within ten points" among the 11 networks with a MinFill time in more than
  one draw (11 and 9); `bl_res_seeds.csv` marks the twelfth network, which has one such draw, as holding too (12 and 10 of 12).
- The networks of over 2000 tensors are on 16 to 24 qubits (`bl_res_plans.csv`; a 2x12 grid of depth 133 is among them); the
  notes say "the deep grids of 16 to 22 qubits". `lc3` said so until it was split by qubits; its notes still do.
- The slides say "cost function" where the notes on larger circuits say "cost model": one name for it throughout the deck.
Takeaway 4 of Act V was "Ranking a diverse pool of plans beats committing to any single heuristic", which holds per contraction and
is in tension with `bx3`, `bl2` and `lc2`. Since the larger-circuits result it adds "per contraction; whether generating the pool
pays depends on how often the network is contracted and how large it is" (proposed then, accepted by the user), and since the
gate-order result a sentence on the pool missing the best plan (below). The roadmap's title on deck slide 8 is again "Roadmap: from a
cost problem to a learned ranker"; the addition proposed with takeaway 4 ("and to when choosing a plan pays") was taken back.
A plan outside the seven joined the larger circuits (Dec 2026): `lcg`, after `lc3`, on contracting the circuit in gate order
(`src/notes/ext-bench-large.md`, S11; trace X19 from `results/bl_res_gate_order*.csv` and `bl_gate_order_sessions.csv`). The section
is now deck slides 60–78, the arc's box 51–78, Act V 79–81, backups 82–89; from proposal slide 49 on **deck number = proposal
number + 30**; the deck has 81 slides + B1–B8. What changed with it:
- `lc2`, `lc3`, `bx8` and their report frames say "among the paper's seven generators" on every saving and break-even: the numbers are
  comparisons of the seven's plans with MinFill's, not with the best plan available. `lc2`'s "on 12 no plan that fits beats
  MinFill's" became "no plan of the seven"; `lc4` says "the fastest of the seven's plans".
- `lc3` is split by qubits at the gate-order boundary (up to 22, from 24; no reference network has 23) in place of the split by
  tensors, and its title no longer says that one fast generator "pays at once" (that held on 13 of 25 networks). The two rows are
  from the reference session `s1`: from 24 qubits 77% saved, break-even 28, MinFill + FlowCutter at 1 s 68% and 0.77; up to 22
  qubits 32%, 79, the pair 1%. The notes give the split by qubits for session `g1` only (24 to 46% saved and 66 to 88 contractions
  in the two bins up to 22 qubits); the slide's rows are not in the notes and are summed as described above.
- `lcg` and the last row of `bx8` are from session `g1`, in which MinFill's plan, the best of seven and gate order were timed again
  (MinFill 122.3 s, best of seven 46%); the tables around them are from `s1` (118.9 s, 47%). Both slides say that it is another
  session. MinFill plus gate order (54%) and MinFill plus FlowCutter at 1 s were not evaluated as one strategy.
- Takeaway 4 ends "And the pool can miss the best plan: on most of our larger circuits of up to 22 qubits, contracting in gate order
  was faster than every plan of the seven generators" (24 of 29 networks; 2 ties, 3 where one of the seven is faster).
- The slides say "gate-order plan" or "in gate order" and keep it apart from the seven in every table, as the notes do
  ("extra baseline"). Not established, and said on `lcg` and `bx8`: times on a quiet host, another GPU model, gate order on the
  release's circuits, the added depths and the other gate draws, and that the plan is optimal anywhere.
Proposal slide 10 (spectrum) became "Certificates that treewidth is large" (K₅ and the 4×4 grid); the spectrum
picture moved into the primer. Act I is 9 min, Act II 9 min (F00).

## Numbers and claims
- **Grid "best of 10 seeds"**: the proposal's log₂ costs (13.20, 18.35, 29.29, …) are the first seed (0–9) that reaches
  the minimum width, not the cheapest seed (13.14, 18.32, 29.04). `fast_elim.best_width_first_seed`.
- **Bowtie tree (F10)**: the prototype tree ((UP)(VQ))(H(RS)) has rank 2 but cost 52; the slide shows the optimum
  ((H(RS))(PU)) Q V with cost 50 (only two optimal trees, mirror images).
- **"Naive ND 68" on the cubic graph**: not reproducible without a definition. Measured ND variants: spectral 57,
  FlowCutter-lite 64, BFS levels 67, Kernighan–Lin (seed 0) 78 (`traces/separators.py`).
- **"Outside-in peeling"**: on the 10×10 grid MinFill works corners-first and in a checkerboard; mean elimination step
  rises from boundary to centre (32, 54, 62, 66, 67) but one boundary vertex is last. Slide title says "on average".
- **Slide 19 / slide 48 (proposal numbering)**: the paper has no runtime data for equal-width plans and no
  feature-importance ranking; slide 19 uses our own equal-width plans with different GEMM shapes, slide 48 shows the
  kept / discarded features of Table 2 (user decision).
- **Theorem attributions corrected** (see `theorem-facts.md`): Markov–Shi runtime uses tw of the circuit graph;
  O*(1.7347ⁿ) is Fomin–Todinca–Villanger 2015 (not Fomin–Villanger 2012); "minimal separators of minimal
  triangulations" is Parra–Scheffler 1997; modularity in A_ij form is Clauset–Newman–Moore 2004; PACE 2017 heuristic
  track was won by Tamaki et al., FlowCutter second.
- **Index graph node order**: `core.index_graph` now sorts legs so traces do not depend on Python's hash seed.

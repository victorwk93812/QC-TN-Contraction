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
isn't decided. Later results (open benchmark, larger circuits, a learned model on the cost function's errors) are named on `bx1`
and `bx8` and get their slides before `bx8`.
Where these slides state a number differently from the notes, the slide follows the committed result file:
- Spearman of the cost model on the full run, dense: 0.95 on the slide (`cm_ranking_summary.csv`: 0.95499); the notes print 0.96.
- Full-run nodes, measured over predicted: 1.11–1.12 and "11–33% slower" on the slide (`cm_nodes.csv`: 1.1053 to 1.3323); the notes
  print 1.10–1.12 and the summary "10–33%".
- CuPy's slow element-wise kernels: "35–64 times slower per element" on the slide, from the V100 calibration's prices in
  `cm_terms.csv` (the `*_wide` price times 18 or 20 axes over the plain per-element price, for copy and for multiply); the notes
  give 1.0–1.3 ns against 0.02–0.05 ns per element, summarised elsewhere as "about 50 times".
- Plain sum against the pipeline: the slide gives how far the model's additive prediction lies above its pipeline prediction
  (`cm_predictions.csv`, `cm_add` / `cm`, median over the same-session plans: 6% dense, 4% hyperindex). The measured comparison
  (the recursion within +1% and +3% of the end-to-end time, the plain sum of synchronised step times 6% and 12% too high; Slurm
  job 256726) is in the notes and in the raw output only, so it is in the speaker notes, not on the slide.
- Generator medians are rounded half up from the CSV's decimals (0.415 → 0.42, 2.065 → 2.07), as in the notes.
Not changed, and now in tension with `bx3`: takeaway 4 of Act V ("ranking a diverse pool of plans beats committing to any single
heuristic") holds per contraction; whether it pays depends on how often and how large (see the round's report).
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

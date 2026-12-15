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

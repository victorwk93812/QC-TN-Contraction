# Contraction-heuristics talk

Trace-driven reveal.js deck built from `PROPOSAL.md` with the `tn-slide-deck` skill.
Python computes every figure once as `data/<id>.json`; the deck only draws it.

## Set up a fresh clone (once)

`deck/index.html`, `deck/vendor/`, `deck/media/` and the environments are not in git; build them first.

```sh
cd slides
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
PUPPETEER_SKIP_DOWNLOAD=1 PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 npm install   # uses the system /usr/bin/chromium
sh export/vendor.sh                           # reveal.js, KaTeX, fonts → deck/vendor/ (offline deck)
.venv/bin/python export/build_deck.py         # deck/slides/*.html → deck/index.html   (required before serving)
sh export/render_clips.sh                     # optional: Manim clips → deck/media/ (a few minutes; needs TeX Live)
```

`data/*.json` is tracked, so the deck needs no recomputation; `.venv/bin/python -m traces.figures` rebuilds it.

## Run

```sh
.venv/bin/python export/build_deck.py         # after every edit of deck/slides/*.html or deck/shell.html
python3 tools/serve.py                        # port 8001; supports Range, so clips are seekable
# open http://localhost:8001/deck/   (S = speaker notes, F = fullscreen, ←/→ step, ↓ = clip under a slide)
```

Ctrl+C stops the server. Hard-reload (Ctrl+Shift+R) after a rebuild.

## Rebuild after a change

```sh
.venv/bin/python -m traces.figures            # regenerate data/*.json
.venv/bin/python traces/validate_trace.py data/*.json
.venv/bin/python -m pytest -q                 # every number on a slide is asserted here
.venv/bin/python export/build_deck.py         # deck/slides/*.html + deck/shell.html → deck/index.html
```

Edit slides in `deck/slides/<act>.html`, never `deck/index.html` (generated).

## Check before rehearsal

```sh
node export/shots.mjs [from to] [--last]      # PNG per fragment state → export/out/shots/ (PORT=<n> if not 8001;
                                              #   through container/run.sh: SINGULARITYENV_PORT=<n> APPTAINERENV_PORT=<n>)
node export/check_steppers.mjs                # forward / backward / re-entry consistency
node export/report_figs.mjs                   # deck figures used by the report → ../report/figures/*.png
.venv/bin/python export/lint_numbers.py       # digits typed into slides instead of bound
grep -rn "VERIFY:" deck/slides/               # claims still to check
```

## Layout

| Path | What |
|---|---|
| `traces/` | algorithms (`core.py` from the skill, `fast_elim.py`, `carving.py`, `exact.py`, `gn.py`, `flowcutter_lite.py`, `circuits.py`) and `figures.py` (one builder per figure) |
| `traces/tests/` | `test_acceptance.py` mirrors PROPOSAL's acceptance table; `test_figures.py` asserts slide numbers and that data files are current |
| `data/` | generated traces |
| `deck/` | `shell.html`, `slides/*.html`, `js/` (stepper, figure renderers, `deck.js` bootstrap and `data-bind`), `css/`, `vendor/` (offline reveal.js, KaTeX, fonts) |
| `notes/paper-facts.md` | every number quoted from arXiv 2608.05819, with table and page |
| `deck/slides/repro.html`, `traces/fig_repro.py` | reproduction section (deck slides 51–59): traces R1–R8 built from `../results/*.csv` and `../pyproject.toml`; findings in `../src/notes/deviations.md` and `../src/notes/release-issues.md` |
| `deck/slides/beyond.html`, `traces/fig_beyond.py`, `deck/js/figs/beyond.js` | "beyond the paper" section (deck slides 60–78): traces X1–X19 built from `../results/fp_*.csv` (the whole process against plain MinFill), `../results/cm_*` (the calibrated cost function), `../results/bench_*.csv` (the open benchmark), `../results/rr_*.csv` (learning on the cost function, which generators to run) and `../results/bl_*.csv` (larger circuits; X17 and X18 are on backups B7 and B8; X19 is the gate-order plan, an extra baseline outside the seven generators, timed in a session of its own); findings in `../src/notes/ext-full-process.md`, `ext-cost-model.md`, `ext-benchmark.md`, `ext-residual-ranker.md` and `ext-bench-large.md`. The section ends on `bx8`, the two circuit sizes side by side |
| `prototypes/` | the chat prototypes (visual reference only) |
| `export/` | build, screenshots, checks, PDF, figures for the report (`report_figs.mjs`) |

## Conventions

- Numbers on slides come from `data-bind="F10:tree.cost"` (trace id : JSON path) or from a stepper reading its trace.
- Seeds: MinFill tie-breaks use `random.Random(seed)` over the graph's node order; grid numbers use seeds 0–9 on the
  integer-relabelled grid and report the first seed that reaches the minimum width.
- Colours: accent = what matters now, derived = fill/intermediates, side-b = other side of a cut, muted = background.

## Treewidth solvers (deep dive 4)

```sh
git clone --depth 1 https://github.com/TCS-Meiji/PACE2017-TrackA tools/PACE2017-TrackA
git clone --depth 1 https://github.com/maxbannach/Jdrasil tools/Jdrasil
(cd tools/PACE2017-TrackA && javac tw/heuristic/*.java)          # Tamaki et al. heuristic
(cd tools/Jdrasil && mkdir -p build/classes && javac -d build/classes $(find subprojects/core/src/main/java -name "*.java"))
.venv/bin/python -m traces.run_solvers          # anytime curve → data/S42.json (~7 min; timing-dependent)
.venv/bin/python -m traces.run_solvers small    # scorecard runs on the talk's circuit → data/S44.json (~1 min)
```

The solvers are called directly with a 2 GB heap (Tamaki's own `tw-heuristic` script reserves 30 GB) and stopped
with SIGTERM at the budget, as in PACE; every returned decomposition is validated in `traces/solvers.py`.
These two data files are not regenerated by the tests (they take minutes); the tests validate them.

## Manim clips (optional vertical sub-slides, press ↓)

| Clip | Under deck slide | Scene | Traces |
|---|---|---|---|
| M5 | 1 (title) | `M5Ring` | F03, F04 |
| M1 | 25 (MinFill on the grid) | `M1Race` | M1_sweep, M1_minfill |
| M2 | 33 (nested dissection) | `M2NDTree` | F12, F14 |
| M3 | 36 (FlowCutter) | `M3FlowCutter` | F18 |
| M4 | 40 (dendrogram) | `M4GirvanNewman` | F20 |

`sh export/render_clips.sh` renders all five at 1080p30 into `deck/media/` with a poster PNG (last frame) each.
The main click-through and slide numbers (`h.v`) are unchanged; a clip slide shows as e.g. 36.2.

## PDF and notes (venues without a working browser)

```sh
python3 tools/serve.py &                        # 8001
npm run pdf                                     # → export/out/deck.pdf, one page per click (every stepper state, math last)
.venv/bin/python export/notes.py                # → export/out/notes.md, speaker notes + source and test of every number
```

`?export` in the URL swaps each Manim clip for its poster frame, so clip pages show the clip's end state.

## Progress deck (a second, short deck)

`deck/slides/progress.html` is a separate report of 15 to 20 minutes on the work after the reproduction: 12 slides
and 4 backups, one message, one figure and at most three lines per slide, everything else in the speaker notes. It
uses the talk deck's shell, theme and traces, and the talk deck does not include it. `export/build_deck.py` writes
both decks; the scripts below take the deck's name and default to the talk deck.

```sh
.venv/bin/python export/build_deck.py           # also writes deck/progress.html (generated, not tracked)
python3 tools/serve.py &                        # open http://localhost:8001/deck/progress.html   (S = speaker notes)
node export/shots.mjs progress --last           # PNG per slide → export/out/shots-progress/; --min-text prints the
                                                #   smallest text of each slide in screen pixels
node export/check_steppers.mjs progress         # passes with no states: the deck has no steppers
npm run pdf:progress                            # → export/out/progress.pdf, one page per slide in its final state
.venv/bin/python export/notes.py progress       # → export/out/notes-progress.md
.venv/bin/python export/lint_numbers.py progress
```

| Path | What |
|---|---|
| `deck/slides/progress.html` | the slides, ids `p01`–`p12` and `pb1`–`pb4` |
| `deck/js/figs/progress.js` | its own figures (`pgbars`, `pgphases`, `pgsweep`, `pgfidelity`, `pgwall`); `gateorder`, `picks`, `byn` and `noiseladder` are the talk deck's, from `beyond.js`, some with `data-` options |
| `traces/fig_beyond.py` | X19 (the gate-order plan, `../results/bl_res_gate_order*.csv`), X20 (the networks behind the memory limit, `../results/bl_sweep.csv`), X22 (the paper's circuits on our own plans) |
| `traces/ideas.py`, `notes/idea-facts.md` | X21: numbers of the idea round on approximate contraction (three AI workers, Claude sessions), entered by hand. Their scripts are not in the repository; the notes file gives each number's origin, whether it was measured or counted, and its caveat |

`test_figures.py` asserts every value the progress slides show (`PROGRESS_SHOWN`) and the form of the deck.

## Deferred

Postponed by decision on 2026-11-04; nothing here blocks the talk.

- **Clips that play inside the PDF.** The DeckTape PDF shows each Manim clip as its poster frame. A second
  PDF with embedded movie annotations would let Okular play M1–M5 in place.
- **Retitle deck slide 49** (`s47` in `deck/slides/act4.html`). "Results: the ranker finds the fastest plan 5× more often
  than MinFill" can be misread as "5× faster". The 5× is the Top-1 rate ratio, 60 % vs 12 % (paper Table 6),
  and it is the only number on the slides computed by hand instead of bound to a data file.

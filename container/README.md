# Toolchain container

Bare metal only needs the Python `.venv` (traces, tests, `build_deck.py`, `serve.py`).
The image carries everything else that is a pain to install without root:
Node + npm deps, Chromium, Manim/ffmpeg/pango, TeX Live + biber, Java.

GitHub Actions (`.github/workflows/container.yml`) builds `container/Dockerfile` on
pushes to `main` that touch it or the dependency files, and publishes
`ghcr.io/victorwk93812/qc-tn-toolchain`. Singularity pulls it here without root.

```sh
sh container/pull.sh                       # -> container/qctn-toolchain.sif (gitignored)

cd slides
../container/run.sh sh export/vendor.sh        # deck/vendor (reveal.js, KaTeX, fonts)
../container/run.sh sh export/render_clips.sh  # deck/media (Manim clips + posters)
.venv/bin/python export/build_deck.py          # bare metal, as before
python3 tools/serve.py 8001 &                  # bare metal; the container shares the host network
../container/run.sh npm run pdf                # export/out/deck.pdf via DeckTape
../container/run.sh node export/check_steppers.mjs
../container/run.sh node export/report_figs.mjs   # deck figures → report/figures/*.png (deck served, as above)

cd ../report && ../container/run.sh latexmk    # report/output/
```

**Another port.** `run.sh` starts the container with `--cleanenv`, so a variable set on the host, such as
`PORT=8123`, does not reach the Node scripts and they fall back to 8001. Pass it with Singularity's own prefix
(both spellings, so it works under Singularity and Apptainer):

```sh
python3 tools/serve.py 8123 &                  # bare metal, from slides/
SINGULARITYENV_PORT=8123 APPTAINERENV_PORT=8123 ../container/run.sh node export/shots.mjs 51 59
SINGULARITYENV_PORT=8123 APPTAINERENV_PORT=8123 ../container/run.sh node export/check_steppers.mjs
```

`npm run pdf` has port 8001 in its command line (`slides/package.json`), so it needs the server on 8001.

`run.sh` mounts the repo at its host path and keeps the working directory, so every
output lands in the normal tree and the bare-metal workflow picks it up unchanged.
It also creates `slides/node_modules` as a symlink to the image's copy; on the host
that link dangles, which is harmless (and gitignored).

Building without CI needs Docker, or Singularity `--fakeroot` (an `/etc/subuid`
entry), neither of which this account has on DGX106.

## Status (2026-11-11)

The CI image is published and `sh container/pull.sh` pulls it on DGX106 without root (no Docker or
`--fakeroot` needed). Checked there on 2026-11-11: `export/vendor.sh`, `export/shots.mjs` and
`export/check_steppers.mjs` run in the container (all 347 stepper states consistent). A worktree can
reuse the main checkout's image with `QCTN_SIF=<main checkout>/container/qctn-toolchain.sif`.
`shots.mjs` and `check_steppers.mjs` read the server port from `PORT` (default 8001), which helps on a
shared node where 8001 may be taken. Manim clips, the PDF export and the report build were not re-run for this note.

## Status (2026-12-15)

Re-run on the login node in a worktree, with the main checkout's image (`QCTN_SIF`) and the deck served on port
8137 because 8001 was taken: `export/vendor.sh` (reveal.js 5.2.1, KaTeX 0.18.10), `export/shots.mjs`,
`export/check_steppers.mjs`, the new `export/report_figs.mjs`, and the report build (`latexmk`, pdfLaTeX + biber,
30 pages). The port reached the scripts only as `SINGULARITYENV_PORT` / `APPTAINERENV_PORT` (see "Another port").
`shots.mjs` now names its files by the deck's slide number (a Manim clip under a slide no longer shifts the
numbers after it) and reports a slide only when its content is taller or wider than the slide.
Not re-run: Manim clips (`deck/media/` is absent in a fresh worktree, so the five clip slides show an empty
player and the browser logs a 404) and the DeckTape PDF export.

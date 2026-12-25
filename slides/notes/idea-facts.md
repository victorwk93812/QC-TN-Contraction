# Idea round on approximate contraction: facts used on the progress deck

In December 2026 three AI workers (Claude sessions) looked at approximate contraction from three angles (random projections and
sampling; representation: simplification, precision, sparsity; deterministic low rank), wrote a proposal each and
reviewed the other two. This file lists the numbers the progress deck (`deck/slides/progress.html`, slides 10, 11 and
backup B4) takes from that round, as `paper-facts.md` does for the paper.

**The scripts and outputs behind these numbers are not in the repository.** The proposals and reviews are working
notes outside it. The numbers below were copied by hand into `traces/ideas.py` (trace X21); the tests assert that
the slides show what that file says, and nothing in the repository can recompute them. Everything here was computed
on a CPU on small networks or counted from the size tables. None of it is a GPU timing.

Numbers on the same slides that do come from tracked tables are not listed here: the split of the networks behind
the memory limit (trace X20, `results/bl_sweep.csv`) and everything about the gate-order plan (trace X19,
`results/bl_res_gate_order*.csv`).

## Random projection on a cut (slide 10)

| Number | Origin | Measured or counted | Caveat |
|---|---|---|---|
| A sketch with m random rows is unbiased, rms error &#124;a&#124;&#124;b&#124;/sqrt(m) | proposal "randomized", section 0: derived (Wick's theorem), checked by sampling | derived; the nine variance formulas agree with sampling to within 4% on 51 of 67 estimator-and-cut pairs | the other 16 pairs are heavy-tailed estimators whose sample variance had not converged in 20,000 rows |
| Rows for relative error eta: R/eta², R = &#124;a&#124;²&#124;b&#124;²/&#124;Z&#124;² | same section | derived | |
| R is 0.5 to 7 times the cut's dimension D | same proposal, result in short | measured on 9 random-circuit cuts, D from 16 to 65,536, small networks on a CPU | the spread is that of one Porter-Thomas amplitude; small networks only |
| 10% error needs about 100 D rows | 1/eta² = 100 with R about D | follows from the two rows above | "about": with the measured R it is 50 to 700 D |
| 99% of the slices for 10% error | error about sqrt((1 − f)/f) for a fraction f of the slices | derived, checked with 2,000 draws on two cuts | |
| Fidelity 0.0153, 0.0615, 0.252, 0.499 for 1/64, 1/16, 1/4, 1/2 of the slices | same proposal, measurements: all 4,096 outputs of RQC 3x4 depth 32 (12 qubits), time cut, D = 4,096, mean of 8 draws | measured on a CPU; prediction m/D | one 12-qubit circuit |
| Gaussian sketch of m rows: fidelity m/(m + D) (0.0159, 0.0592, 0.202, 0.334, 0.500 for m = 64 … 4,096) | same table | measured on a CPU | in the trace, not on a slide |

What the lemma does give (speaker notes of slide 10): for quantities of order one, such as an expectation value, R
is of order one and 1/eta² rows suffice whatever D is.

## Exact alternatives (slide 11, backup B4)

| Number | Origin | Measured or counted | Caveat |
|---|---|---|---|
| The 30 QFT-type networks over the memory limit (QFT 13, QFT_IQFT 11, QFT from QASM 6) reduce to zero tensors, in at most 3.2 s | proposal "representation", section 1 (value-aware simplification: absorb rank-1 tensors, split exact products) | measured on a CPU for every one of the 30, and for the 4 networks that don't compile at 52 labels | basis-state inputs and outputs; the code is not in the repository; the count of 30 itself is in trace X20 |
| Random circuits of at most 28 qubits: the gate-order plan needs five state vectors, 10 GB at 28 qubits | review by "lowrank", section 1.4, sized on six compiled networks of 16 to 28 qubits | counted from sizes | since measured: `results/bl_res_gate_order_memory.csv` (trace X19), and the count of 1,486 is in trace X20 |

## Other ideas (backup B4, speaker notes)

| Number | Origin | Measured or counted | Caveat |
|---|---|---|---|
| Half-precision storage: relative amplitude error 1.6e-4 to 2.5e-3 on 11 of 12 random-circuit networks (7.9e-3 on the twelfth), 3% to over 100% on QNN and pricing-call networks | proposal "representation", section 2 | measured on a CPU, 16 to 144 qubits, float16 pairs with one exponent per tensor | the factor 2 in memory needs custom GPU kernels and was not built |
| A matrix product state at half the full bond dimension (128 of 256) on RQC 4x4 depth 24: fidelity 0.895, amplitude error 19 to 43%, 8 times the numbers of the state vector | proposal "lowrank", result in short | measured on a CPU | one 16-qubit circuit |
| The ranking of backup B4 | the last section of each of the three reviews | ranks 1 to 3 (gate order, simplification, slicing) are the same in all three | below rank 3 the three orders differ; the slide follows the review by "lowrank" and says so |

Since the round, rank 1 was built and timed on GPUs (`src/notes/ext-bench-large.md`, S11). Ranks 2 and 3 are options,
not decisions.

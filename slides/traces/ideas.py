"""ideas.py — numbers from the idea round on approximate contraction (December 2026), copied by hand from the
three AI workers' (Claude sessions) notes and their reviews of each other. See notes/idea-facts.md for each number's origin, what was
measured and what was only counted, and its caveat.

The scripts and outputs behind these numbers are NOT in the repository. They are hand-entered here, like the paper's
numbers in paper.py, and nothing in the tests can recompute them. Everything below was computed on a CPU on small
networks, or counted from the size tables; none of it is a GPU timing. Numbers that a tracked table does give (the
split of the networks behind the memory limit, the gate-order plan's timings) are not here: traces X19 and X20 read
them from results/.
"""

# Random projection on a cut (the Johnson-Lindenstrauss idea), worker "randomized", section 0 and its measurements.
# A cut of joint dimension D splits the network into two halves a, b; the value is Z = sum_i a_i b_i. A sketch with m
# random rows is unbiased with rms error |a||b| / sqrt(m); rows for relative error eta: R / eta^2, R = |a|^2 |b|^2 / |Z|^2.
PROJECTION = {
    "cuts": 9,                       # random-circuit cuts on which R was measured
    "dim_min": 16, "dim_max": 65536,   # their dimensions D
    "r_over_dim_min": 0.5, "r_over_dim_max": 7,   # measured R / D on those cuts
    "eta_pct": 10,                   # the relative error the slide quotes
    "rows_over_r": 100,              # 1 / eta^2 at eta = 10%: with R about D, about 100 D rows
    "slices_pct": 99,                # share of the slices to sum for 10% error (error about sqrt((1 - f) / f))
    "digits_exact": "six or seven",  # of an exact complex64 contraction, for comparison
}

# A fraction f of the slices gives a state of fidelity f: all 4096 outputs of RQC 3x4 depth 32 (12 qubits), time cut,
# D = 4096, mean of 8 draws. (slices kept, measured fidelity); the prediction is slices / D.
FIDELITY_NETWORK = {"name": "RQC 3x4, depth 32", "qubits": 12, "dim": 4096, "draws": 8}
FIDELITY = [(64, 0.0153), (256, 0.0615), (1024, 0.252), (2048, 0.499)]
# The same with a Gaussian sketch of m rows: predicted m / (m + D).
FIDELITY_GAUSSIAN = [(64, 0.0159), (256, 0.0592), (1024, 0.202), (2048, 0.334), (4096, 0.500)]

# Value-aware simplification (constant propagation), worker "representation", section 1: every QFT-type network whose
# MinFill plan is over the memory limit reduces to zero tensors; the amplitude is the scalar left over.
SIMPLIFY = {"networks": 30, "families": {"QFT": 13, "QFT_IQFT": 11, "QFT_qasm": 6}, "max_cpu_s": 3.2, "over_labels_too": 4}

# Half-precision storage of large intermediates (float16 pairs with one exponent per tensor), the same worker, section 2:
# relative amplitude error on random circuits of 16 to 144 qubits; on QNN and pricing-call networks it fails.
HALF_PRECISION = {"rqc_networks": 12, "rqc_within": 11, "error_lo": "1.6e-4", "error_hi": "2.5e-3", "error_worst": "7.9e-3",
                  "structured_error": "3% to over 100%"}

# Deterministic low rank, worker "lowrank": a matrix product state at half the full bond dimension on RQC 4x4 depth 24.
LOW_RANK = {"network": "RQC 4x4, depth 24", "bond": 128, "bond_full": 256, "fidelity": 0.895, "amplitude_error": "19 to 43%",
            "numbers_over_state_vector": 8}

# One ranking of the ideas. Each of the three reviews ends with a ranking of all ideas; they agree on ranks 1 to 3 (all
# exact). Below that their orders differ: the order here is the review by "lowrank" (sampled slices, exact rank
# reduction, half precision); "representation" has sampled slices and half precision at 4 and 5 and doesn't list rank
# reduction, "randomized" has rank reduction at 4, sampled slices at 5 and half precision at 6. Low-rank compression
# (a capped matrix product state, tensor-train intermediates) is at the end of all three. `status` is what exists today.
RANKING = [
    ("The gate-order plan as an eighth choice", "exact", "timed on GPUs since: the gate-order slides"),
    ("Value-aware simplification before planning", "exact", "CPU check: the 30 QFT-type networks reduce to a number"),
    ("Slicing, with large steps done in slabs", "exact", "counted only: for the random circuits of 30 qubits or more"),
    ("A fraction of the slices for a fraction of the fidelity", "approximate", "CPU check on 12 qubits; a mode of slicing"),
    ("Exact rank reduction inside a plan", "exact", "CPU check at small sizes; one measurement decides it"),
    ("Half-precision storage of large intermediates", "approximate", "CPU check: about 1e-3 on random circuits, fails on QNN and pricing call"),
    ("Low-rank compression (capped MPS, tensor trains)", "approximate", "CPU check: nothing to truncate on random circuits"),
]
RANKING_AGREED = 3      # ranks 1..3 are the same in all three reviews

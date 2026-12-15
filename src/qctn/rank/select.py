"""Choosing which plan generators to run, and what the whole process then costs.

The seven generators take 33 s per circuit together; a contraction takes 0.1 s. This module predicts, before any
generator but MinFill has run, which other generator is worth its planning time:

- `network_inputs`: features of the circuit and its network (sizes, the qubits' interaction graph, the line
  graph, hyperindex structure). Nothing in them needs a plan.
- `GeneratorSelector`: one small regression per generator configuration on the measured saving of that
  generator's plan over the MinFill plan, from those features (and, since MinFill is always run, features of
  the MinFill plan). `choose_top` gives the k most promising configurations; `choose_paying`, given the number
  of contractions N, the configurations whose predicted saving pays for their predicted planning time.
- `process_row`: the whole-process account of one circuit and one set of generators: planning seconds of
  everything that was run, the selection cost, the picked plan's contraction time, break-even repeats.

Definitions follow `experiments/fp_core.py` (T_s(N) = fixed_s + N t_s against MinFill alone). Used by
`experiments/rr_*.py`; results in `src/notes/ext-residual-ranker.md`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd

BASELINE = "mf"
# generator configurations: name -> (generator, time limit in seconds or None)
CONFIGS = {
    "mf": ("mf", None), "gn": ("gn", None), "minfill_mrs": ("minfill_mrs", 10.0),
    "minfillbg_mrs": ("minfillbg_mrs", 10.0), "fc": ("fc", 10.0), "tamaki": ("tamaki", 10.0),
    "jdrasil": ("jdrasil", 10.0), "fc@1": ("fc", 1.0), "tamaki@1": ("tamaki", 1.0), "jdrasil@1": ("jdrasil", 1.0),
    "fc@0.1": ("fc", 0.1), "tamaki@0.1": ("tamaki", 0.1), "jdrasil@0.1": ("jdrasil", 0.1),
}
SEVEN = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc", "tamaki", "jdrasil")
SEVEN_1S = ("mf", "gn", "minfill_mrs", "minfillbg_mrs", "fc@1", "tamaki@1", "jdrasil@1")


def config_name(generator: str, time_limit) -> str:
    """`fc`, 1.0 -> `fc@1`; the standard limits (10 s, or none) keep the generator's name."""
    if time_limit is None or (isinstance(time_limit, float) and math.isnan(time_limit)) or time_limit >= 10:
        return generator
    return f"{generator}@{time_limit:g}"


# ------------------------------------------------------------------------------------------------ features

def network_inputs(circuit, tn, arrays=None, line_graph=None) -> dict[str, float]:
    """Features of a circuit and its network that exist before any plan does.

    Sizes (`tensors`, `qubits`, `indices`, `gates_2q`, `depth`: tensors per qubit); the interaction graph of
    the qubits (an edge per pair with an entangling gate: `ig_edges`, `ig_density`, `ig_deg_mean`,
    `ig_deg_max`, and how far apart in the register the pairs are, `ig_span_mean`, `ig_span_max` relative to
    the number of qubits; `ig_repeat`: entangling gates per edge); the tensors' ranks; with `arrays`, the
    hyperindex structure (`diag_share`: tensors with a diagonal pair of axes; `hyper_keep`: hyperindex axes /
    dense axes over the leaves); with `line_graph` (`qctn.plans.qxtools.line_graph`), its size and degrees."""
    n, q = len(tn.tensors), circuit.n_qubits
    ranks = np.array([len(ix) for ix in tn.tensors.values()], float)
    pairs: dict[tuple, int] = {}
    two = 0
    for g in circuit.gates:
        if len(g.qubits) == 2:
            two += 1
            k = tuple(sorted(g.qubits))
            pairs[k] = pairs.get(k, 0) + 1
    deg = np.zeros(max(q, 1))
    span = []
    for (a, b) in pairs:
        deg[a] += 1
        deg[b] += 1
        span.append(abs(a - b))
    entangling = sum(1 for ix in tn.dims if ix[0] == "v")
    out = dict(tensors=float(n), qubits=float(q), indices=float(len(tn.dims)), gates_2q=float(two),
               entangling=float(entangling), depth=n / max(q, 1), log2_tensors=math.log2(max(n, 1)),
               ig_edges=float(len(pairs)), ig_density=len(pairs) / max(q * (q - 1) / 2, 1),
               ig_deg_mean=float(deg.mean()), ig_deg_max=float(deg.max()),
               ig_span_mean=float(np.mean(span)) / max(q, 1) if span else 0.0,
               ig_span_max=float(np.max(span)) / max(q, 1) if span else 0.0,
               ig_repeat=two / max(len(pairs), 1), rank_mean=float(ranks.mean()), rank3_share=float((ranks == 3).mean()),
               dim4_share=float(np.mean([d > 2 for d in tn.dims.values()])) if tn.dims else 0.0)
    if arrays is not None:
        from qctn.execute.tensors import diagonal_groups

        kept = dense = diag = 0
        for t, ix in tn.tensors.items():
            groups = diagonal_groups(arrays[t])
            diag += bool(groups)
            dense += len(ix)
            kept += len(ix) - sum(len(g) - 1 for g in groups)
        out.update(diag_share=diag / max(n, 1), hyper_keep=kept / max(dense, 1))
    if line_graph is not None:
        d = np.array([len(a) for a in line_graph.graph.adj[1:]], float)
        out.update(lg_vertices=float(len(d)), lg_edges=float(d.sum() / 2), lg_deg_mean=float(d.mean()) if len(d) else 0.0,
                   lg_deg_max=float(d.max()) if len(d) else 0.0)
    return out


NETWORK_FEATURES = ["tensors", "qubits", "indices", "gates_2q", "entangling", "depth", "log2_tensors", "ig_edges",
                    "ig_density", "ig_deg_mean", "ig_deg_max", "ig_span_mean", "ig_span_max", "ig_repeat", "rank_mean",
                    "rank3_share", "dim4_share", "diag_share", "hyper_keep", "lg_vertices", "lg_edges",
                    "lg_deg_mean", "lg_deg_max"]
# of the MinFill plan, which every strategy has: its width, size and what the cost model says about it
MINFILL_FEATURES = ["mf_width", "mf_log2_flops", "mf_max_rank", "mf_log2_cm", "mf_device_wait", "mf_top1",
                    "mf_extrap", "mf_sh_gemm_flops", "mf_sh_call", "mf_planning_s"]


# ------------------------------------------------------------------------------------------------ selector

PARAMS = {"objective": "reg:squarederror", "eta": 0.05, "max_depth": 3, "min_child_weight": 3, "subsample": 0.8,
          "colsample_bytree": 0.8, "lambda": 1.0, "seed": 42}
ROUNDS = 150


@dataclass
class GeneratorSelector:
    """Per configuration g: trees on what g's plan gains over MinFill's, and on log(planning seconds). Rows are
    circuits; `gain` and `planning` are tables with one column per configuration. The experiments use the
    relative saving max(0, 1 - t_g / t_mf) as the gain: MinFill's plan is always there to fall back on, so a
    slower plan costs its planning time and nothing more. A plan that can't be contracted (NaN) counts as
    `no_plan`. Circuits on which a configuration was not run (no planning time) are left out of its models."""
    features: list[str]
    configs: list[str]
    params: dict = field(default_factory=lambda: dict(PARAMS))
    rounds: int = ROUNDS
    nthread: int = 8
    no_plan: float = -0.5
    models: dict = field(default_factory=dict)

    def fit(self, x: pd.DataFrame, gain: pd.DataFrame, planning: pd.DataFrame) -> "GeneratorSelector":
        import xgboost as xgb

        X = x[self.features].to_numpy(float)
        for g in self.configs:
            y = gain[g].fillna(self.no_plan).to_numpy(float)
            p = planning[g].to_numpy(float)
            ok = np.isfinite(p)  # the configuration was run on this circuit
            par = {**self.params, "nthread": self.nthread}
            m_gain = xgb.train({**par, "base_score": float(y[ok].mean())}, xgb.DMatrix(X[ok], label=y[ok]), self.rounds)
            lp = np.log(np.maximum(p[ok], 1e-4))
            m_plan = xgb.train({**par, "base_score": float(lp.mean())}, xgb.DMatrix(X[ok], label=lp), self.rounds)
            self.models[g] = (m_gain, m_plan)
        return self

    def predict(self, x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(predicted gain, predicted planning seconds), one column per configuration."""
        import xgboost as xgb

        dm = xgb.DMatrix(x[self.features].to_numpy(float))
        gain = pd.DataFrame({g: m[0].predict(dm) for g, m in self.models.items()}, index=x.index)
        plan = pd.DataFrame({g: np.exp(m[1].predict(dm)) for g, m in self.models.items()}, index=x.index)
        return gain, plan


def choose_top(gain: pd.DataFrame, k: int) -> list[tuple[str, ...]]:
    """Per circuit: the k configurations with the largest predicted gain (MinFill is added by the caller)."""
    cols = np.array(gain.columns)
    order = np.argsort(-gain.to_numpy(float), axis=1, kind="stable")[:, :k]
    return [tuple(cols[o]) for o in order]


def choose_paying(saving: pd.DataFrame, planning: pd.DataFrame, t_mf: Sequence[float], n: float, k: int = 2,
                  margin: float = 1.0) -> list[tuple[str, ...]]:
    """Per circuit: up to k configurations whose predicted saving over N contractions, N t_mf x `saving` (the
    predicted relative saving), exceeds `margin` times their predicted planning seconds, largest predicted net
    saving first. An empty tuple means: contract the MinFill plan and plan nothing else."""
    cols = np.array(saving.columns)
    g, p = saving.to_numpy(float), planning[saving.columns].to_numpy(float)
    net = n * np.asarray(t_mf, float)[:, None] * g - margin * p
    out = []
    for row in net:
        order = np.argsort(-row, kind="stable")[:k]
        out.append(tuple(cols[o] for o in order if row[o] > 0))
    return out


# ------------------------------------------------------------------------------------------------ the whole process

def break_even(overhead: float, saving: float) -> float:
    """Repeats from which the strategy stays ahead of MinFill (as `fp_core.break_even`)."""
    if saving > 0:
        return max(overhead, 0.0) / saving
    return 0.0 if saving == 0 and overhead <= 0 else math.inf


def process_row(plans: pd.DataFrame, run: Sequence[str], pick: str = "oracle", score: str | None = None,
                candidate_cost: Sequence[str] = ("compile_s",), extra_s: float = 0.0) -> dict:
    """One circuit, one strategy. `plans`: one row per configuration that was run on the circuit (index: the
    configuration's name), with `planning_s`, `t` (seconds per contraction; NaN: the plan can't be contracted),
    `hash`, `compile_s`, and the columns named in `score` and `candidate_cost`.

    `run`: the configurations the strategy runs besides MinFill (those not in `plans` are ignored: not run on
    this circuit). Planning is paid for every one of them, whether its plan can be contracted or not. `pick`:

    - `oracle`: the fastest of the runnable plans; only that plan is compiled;
    - `first`: the first runnable plan in `run`, else MinFill's; only that plan is compiled;
    - `score`: the runnable plan with the smallest `score` column (MinFill's if a score is missing). Every
      distinct plan that was generated is compiled and scored first: `candidate_cost` columns are summed over
      them (a plan two configurations share is counted once). With a single distinct plan nothing is scored.

    `extra_s`: seconds the strategy spends besides (features of the network, a model call).

    Returns the planning and selection seconds, the pick, its time, the saving against MinFill, the overhead
    (extra seconds before the first contraction) and the break-even repeats."""
    mf = plans.loc[BASELINE]
    names = [BASELINE] + [g for g in dict.fromkeys(run) if g in plans.index and g != BASELINE]
    sub = plans.loc[names]
    ok = sub[sub.t.notna()]
    if pick == "oracle":
        chosen = ok.t.idxmin()
    elif pick == "first":
        rest = [g for g in ok.index if g != BASELINE]
        chosen = rest[0] if rest else BASELINE
    elif pick == "score":
        s = ok[score]
        chosen = s.idxmin() if s.notna().all() else BASELINE
    else:
        raise ValueError(f"pick must be oracle, score or first, not {pick!r}")
    uniq = sub[sub.hash.notna()].drop_duplicates("hash")
    if pick == "score" and len(uniq) > 1:
        select = float(np.nansum(uniq[list(candidate_cost)].to_numpy(float)))
    else:  # one plan to contract (also when every configuration returned MinFill's plan): nothing to choose
        select = float(ok.loc[chosen, "compile_s"])
    planning = float(sub.planning_s.sum())
    t_pick, t_mf = float(ok.loc[chosen, "t"]), float(mf.t)
    fixed_mf = float(mf.planning_s + mf.compile_s)
    fixed = planning + select + extra_s
    saving = t_mf - t_pick
    return dict(ran="+".join(names), n_run=len(names), picked=chosen, t_mf=t_mf, t_pick=t_pick, saving_s=saving,
                saving_rel=saving / t_mf, planning_s=planning, select_s=select + extra_s, fixed_mf_s=fixed_mf,
                overhead_s=fixed - fixed_mf, nstar=break_even(fixed - fixed_mf, saving))


def total_time_ratio(rows: pd.DataFrame, n: float) -> float:
    """Whole set, every circuit contracted n times: (fixed + n t_pick) summed, over MinFill alone."""
    return float((rows.fixed_mf_s + rows.overhead_s + n * rows.t_pick).sum() / (rows.fixed_mf_s + n * rows.t_mf).sum())

"""Calibrated cost function: predicted run time, in seconds, of a contraction plan on a given backend.

    from qctn import cost
    from qctn.execute import compile_plan

    model = cost.load("v100.json")            # a calibration made on the target machine (see below)
    program = compile_plan(tn, plan, hyper=True, arrays=arrays)
    model.predict(program)                    # seconds
    model.steps(program).contributions        # per step
    model.breakdown(program)                  # per term

    python -m qctn.cost calibrate --backend cupy --out v100.json     # a few minutes of synthetic steps

`steps` describes a compiled plan's steps without reference to a machine, `terms` counts the primitive work in a
step, `calibration` prices the terms on a backend by timing synthetic steps, `model` adds the prices up.
See `src/notes/ext-cost-model.md`.
"""
from qctn.cost.calibration import calibrate, fit, grid, load_measurement, measure, save_measurement
from qctn.cost.model import CostModel, Prediction, load, pipeline
from qctn.cost.steps import Step, make_step, program_steps
from qctn.cost.terms import terms

__all__ = ["CostModel", "Prediction", "Step", "calibrate", "fit", "grid", "load", "load_measurement", "make_step",
           "measure", "pipeline", "program_steps", "save_measurement", "terms"]

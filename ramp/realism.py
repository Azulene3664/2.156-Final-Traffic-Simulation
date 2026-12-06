"""Robustness test on the on-ramp road: existing controllers under more realistic conditions.

    python ramp/realism.py      -> ramp/results_realism.csv

Demand 2000 + 400 veh/h, every 10th main-road vehicle an AV, 10 test seeds. Same realism
conditions as ring/realism.py. No re-tuning.
"""
import csv
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from controllers import make, pi_saturation  # noqa: E402
from rollout import V_TARGET_MAX, rollout  # noqa: E402

CONDITIONS = {
    "nominal": {},
    "delay 0.5 s": dict(delay_s=0.5),
    "delay 1.0 s": dict(delay_s=1.0),
    "sensor noise": dict(obs_noise=1.0),
    "mixed drivers": dict(driver_spread=0.25),
    "weak AV": dict(weak_av=True),
    "all combined": dict(delay_s=0.5, obs_noise=1.0, driver_spread=0.25, weak_av=True),
}
SEEDS = range(10)
KEYS = ["controller", "condition", "seed", "outflow_vph", "waiting", "mean_speed", "frac_slow", "travel_time",
        "rms_acc", "filter_rate", "hard_brake_rate", "collisions"]


def controllers():
    c = {"human": None,
         "fixed target 20 m/s": ("fixed", None),
         "PI saturation (Stern et al.)": ("pi", None)}
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp", "linear_cma_seed*.json"))):
        c["local linear CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp_aware", "linear7_cma_seed*.json"))):
        c["merge-aware linear CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "robust", "ramp_linear7_robust_seed*.json"))):
        c["robust merge-aware CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    return c


def build(spec):
    if spec is None:
        return None
    kind, prm = spec
    if kind == "fixed":
        return lambda obs: np.full(len(obs), 2.0 * 20.0 / V_TARGET_MAX - 1.0)
    if kind == "pi":
        return pi_saturation
    return make(kind, prm)


def run(task):
    name, spec, cond, seed = task
    r = rollout(seed, build(spec), q_main=2000.0, q_ramp=400.0, real=CONDITIONS[cond])
    r.update(controller=name, condition=cond)
    return r


def main():
    ctrl = controllers()
    tasks = [(n, spec, c, s) for n, spec in ctrl.items() for c in CONDITIONS for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(run, tasks, chunksize=4)
    with open(os.path.join(HERE, "results_realism.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])
    g = lambda n, c, k: np.array([r[k] for r in rows if r["controller"] == n and r["condition"] == c], dtype=float)
    print("outflow (veh/h, mean over 10 seeds) and travel time (s); demand 2000 + 400 veh/h, 10 % AVs")
    print(f"{'controller':34s} " + " ".join(f"{c:>14s}" for c in CONDITIONS) + "  crashes")
    for n in ctrl:
        print(f"{n:34s} " + " ".join(f"{g(n, c, 'outflow_vph').mean():6.0f} {g(n, c, 'travel_time').mean():4.0f}s".rjust(14) for c in CONDITIONS)
              + f"  {int(sum(g(n, c, 'collisions').sum() for c in CONDITIONS)):>6d}")


if __name__ == "__main__":
    main()

"""How well do the tuned controllers transfer to other demands and AV shares? (no re-tuning)

    python ramp/sweep.py        -> ramp/results_sweep.csv

All controllers were tuned for a demand of 2000 + 400 veh/h with every 10th vehicle an AV.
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

from controllers import make  # noqa: E402
from rollout import rollout  # noqa: E402

DEMANDS = ((1800, 400), (2000, 200), (2000, 400), (2200, 400), (2000, 600))
AV_EVERY = (20, 10, 5)                     # 5 %, 10 %, 20 % of the main-road vehicles
SEEDS = range(10)
KEYS = ["controller", "q_main", "q_ramp", "av_every", "seed", "outflow_vph", "waiting", "mean_speed", "frac_slow",
        "travel_time", "rms_acc", "filter_rate", "hard_brake_rate", "collisions"]


def load():
    c = {}
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp", "linear_cma_seed*.json"))):
        c["local linear CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp_aware", "linear7_cma_seed*.json"))):
        c["merge-aware linear CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "robust", "ramp_linear7_robust_seed*.json"))):
        c["robust merge-aware CMA-ES seed " + p[-6]] = ("linear", json.load(open(p))["params"])
    return c


def run(task):
    name, spec, qm, qr, k, seed = task
    r = rollout(seed, make(*spec) if spec else None, av_every=k, q_main=qm, q_ramp=qr)
    r.update(controller=name, av_every=k if spec else 0)
    return r


def main():
    ctrl = load()
    tasks = [("human", None, qm, qr, 0, s) for qm, qr in DEMANDS for s in SEEDS]
    tasks += [(n, spec, qm, qr, 10, s) for n, spec in ctrl.items() for qm, qr in DEMANDS for s in SEEDS]
    tasks += [(n, spec, 2000, 400, k, s) for n, spec in ctrl.items() for k in AV_EVERY if k != 10 for s in SEEDS]
    with Pool(12) as pool:
        rows = pool.map(run, tasks)
    with open(os.path.join(HERE, "results_sweep.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])

    def g(name, qm, qr, k, key):
        return np.array([r[key] for r in rows if r["controller"] == name and r["q_main"] == qm and r["q_ramp"] == qr and r["av_every"] == k], dtype=float)

    def line(name, qm, qr, k):
        o, h = g(name, qm, qr, k, "outflow_vph"), g("human", qm, qr, 0, "outflow_vph")
        return (f"  {name:34s} {o.mean():6.0f} ±{o.std():4.0f} {g(name, qm, qr, k, 'travel_time').mean():6.0f}s {g(name, qm, qr, k, 'mean_speed').mean():6.1f} "
                f"{int((o > h).sum()):>3d}/{len(o):<2d} {int(g(name, qm, qr, k, 'collisions').sum()):>5d}")

    head = f"  {'controller':34s} {'outflow':>12s} {'travel':>7s} {'speed':>6s} {'better':>6s} {'crash':>5s}"
    for qm, qr in DEMANDS:
        print(f"\ndemand {qm} + {qr} veh/h, 10 % AVs\n{head}\n{line('human', qm, qr, 0)}")
        for n in ctrl:
            print(line(n, qm, qr, 10))
    for k in AV_EVERY:
        print(f"\ndemand 2000 + 400 veh/h, {100 // k} % AVs\n{head}\n{line('human', 2000, 400, 0)}")
        for n in ctrl:
            print(line(n, 2000, 400, k))


if __name__ == "__main__":
    main()

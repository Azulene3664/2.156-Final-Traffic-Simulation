"""Robustness test: the existing ring controllers under more realistic conditions (no re-training).

    python ring/realism.py      -> ring/results_realism.csv

Conditions (see ring/sim.py): actuation delay, measurement noise, heterogeneous human drivers,
a weaker AV, and all of them together. Each condition counts as one "course"; a controller passes
a course at a ring length when it removes the wave in at least 8 of 10 test seeds.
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

import sim  # noqa: E402
from controllers import FixedFraction, FollowerStopper, Linear, PISaturation, load_ppo  # noqa: E402
from rollout import rollout, warm_up  # noqa: E402

CONDITIONS = {
    "nominal": {},
    "delay 0.5 s": dict(delay_s=0.5),
    "delay 1.0 s": dict(delay_s=1.0),
    "sensor noise": dict(obs_noise=1.0),
    "mixed drivers": dict(driver_spread=0.25),
    "weak AV": dict(weak_av=True),
    "all combined": dict(delay_s=0.5, obs_noise=1.0, driver_spread=0.25, weak_av=True),
}
LENGTHS = (220, 240, 260, 280)
SEEDS = range(10)
KEYS = ["controller", "condition", "ring_length", "seed", "collided", "wave_removed", "t_dissipation", "mean_speed",
        "speed_std", "recovery_speed", "rms_acc", "filter_rate", "hard_brake_rate"]


def controllers():
    c = {"PI saturation (Stern et al.)": lambda L: PISaturation(),
         "FollowerStopper (told L)": lambda L: FollowerStopper(sim.equilibrium_speed(L)),
         "fixed 0.8 x ideal (told L)": lambda L: FixedFraction(L)}
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "repeat", "ring_linear_cma_seed*.json"))):
        prm = json.load(open(p))["params"]
        c["linear CMA-ES seed " + p[-6]] = lambda L, prm=prm: Linear(prm)
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "robust", "ring_linear_robust_seed*.json"))):
        prm = json.load(open(p))["params"]
        c["robust linear CMA-ES seed " + p[-6]] = lambda L, prm=prm: Linear(prm)
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "repeat", "ring_ppo_seed*.zip"))):
        f = load_ppo(p)
        c["PPO seed " + p[-5]] = lambda L, f=f: f
    return c


CTRL = {}


def run(task):
    cond, L, seed = task
    if not CTRL:
        CTRL.update(controllers())
    real = CONDITIONS[cond]
    state = warm_up(L, seed, real=real)
    out = [dict(rollout(L, seed, None, state=state, real=real), controller="human", condition=cond)]
    for name, make in CTRL.items():
        out.append(dict(rollout(L, seed, make(L), state=state, real=real), controller=name, condition=cond))
    return out


def main():
    tasks = [(c, L, s) for c in CONDITIONS for L in LENGTHS for s in SEEDS]
    with Pool(12) as pool:
        rows = [r for rs in pool.map(run, tasks, chunksize=2) for r in rs]
    with open(os.path.join(HERE, "results_realism.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])

    names = list(dict.fromkeys(r["controller"] for r in rows))
    g = lambda n, c, L, k: np.array([r[k] for r in rows if r["controller"] == n and r["condition"] == c and r["ring_length"] == L], dtype=float)
    print("waves removed out of 10 test seeds, per ring length " + "/".join(map(str, LENGTHS)) + " m;  [x/28] = courses passed (>= 8 of 10)")
    print(f"{'controller':32s} " + " ".join(f"{c:>17s}" for c in CONDITIONS) + "   passed")
    for n in names:
        cells, passed = [], 0
        for c in CONDITIONS:
            k = [int(g(n, c, L, "wave_removed").sum()) for L in LENGTHS]
            passed += sum(x >= 8 for x in k)
            cells.append("/".join(f"{x:d}" for x in k))
        print(f"{n:32s} " + " ".join(f"{x:>17s}" for x in cells) + f"   {passed:2d}/{len(CONDITIONS) * len(LENGTHS)}")
    print("\nmean speed (m/s) at 240 m / 260 m, and collisions over all runs")
    for n in names:
        print(f"{n:32s} " + " ".join(f"{g(n, c, 240, 'mean_speed').mean():5.2f}/{g(n, c, 260, 'mean_speed').mean():5.2f}".rjust(17) for c in CONDITIONS)
              + f"   crashes {int(sum(r['collided'] for r in rows if r['controller'] == n))}")


if __name__ == "__main__":
    main()

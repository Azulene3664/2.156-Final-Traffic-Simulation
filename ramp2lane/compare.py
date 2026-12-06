"""Compare AV controllers on the two-lane on-ramp road (10 test seeds) -> ramp2lane/results_compare.csv

    python ramp2lane/compare.py
    python ramp2lane/compare.py --q_main 2200 --q_ramp 800 --av_every 20   # other demand / AV share (no re-tuning)

All controllers see the same arrivals for the same seed. The two CMA-ES groups differ only in the communication radius.
"""
import argparse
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

from controllers import fixed_target, make, pi_saturation  # noqa: E402
from rollout import rollout  # noqa: E402

KEYS = ["controller", "seed", "q_main", "q_ramp", "av_every", "outflow_vph", "waiting", "system_speed", "mean_speed",
        "mean_speed_right", "mean_speed_left", "speed_std", "frac_slow", "travel_time", "lane_changes_per_h", "filter_rate",
        "hard_brake_rate", "collisions"]


def specs(models="ramp2lane"):
    """name -> how to build the controller in a worker process (None = human drivers only)."""
    c = {"human": None, "fixed target 20 m/s": ("fixed", None, 0), "PI saturation (Stern et al.)": ("pi", None, 0)}
    for p in sorted(glob.glob(os.path.join(ROOT, "models", models, "*_comm*_seed*.json"))):
        d = json.load(open(p))
        warm = ", warm start" if d.get("init") else ""
        name = f"{d['kind']} CMA-ES, comm {d['comm_radius']:.0f} m{warm}, seed {d['seed']}"
        c[name] = (d["kind"], d["params"], d["comm_radius"])
    return c


def build(spec):
    if spec is None:
        return None
    kind, params, comm = spec
    return fixed_target(20.0) if kind == "fixed" else pi_saturation() if kind == "pi" else make(kind, params, comm)


def run(task):
    name, spec, seed, cfg = task
    r = rollout(seed, build(spec), **cfg)
    r.update(controller=name, av_every=cfg["av_every"] if spec else 0)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--q_main", type=float, default=2000.0)
    ap.add_argument("--q_ramp", type=float, default=600.0)
    ap.add_argument("--av_every", type=int, default=10)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--models", default="ramp2lane", help="sub-folder of models/ with the tuned controllers")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = dict(q_main=args.q_main, q_ramp=args.q_ramp, av_every=args.av_every)
    args.out = args.out or os.path.join(HERE, "results_compare.csv" if args.models == "ramp2lane" else f"results_compare_{args.models}.csv")
    ctrl = specs(args.models)
    with Pool(args.procs) as pool:
        rows = pool.map(run, [(n, sp, s, cfg) for n, sp in ctrl.items() for s in range(args.seeds)])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])

    g = lambda n, k: np.array([r[k] for r in rows if r["controller"] == n], dtype=float)
    print(f"demand {args.q_main:.0f} per lane + {args.q_ramp:.0f} on-ramp veh/h, every {args.av_every}th main-road vehicle an AV, "
          f"{args.seeds} test seeds, 900 s after a 300 s warm-up")
    print(f"  {'controller':40s} {'outflow':>12s} {'waiting':>7s} {'speed':>11s} {'right':>6s} {'left':>6s} {'<5 m/s':>6s} {'travel':>7s} {'filter':>6s} {'better':>6s} {'crash':>5s}")
    for n in ctrl:
        fr = g(n, "filter_rate").mean()
        print(f"  {n:40s} {g(n, 'outflow_vph').mean():6.0f} ±{g(n, 'outflow_vph').std():4.0f} {g(n, 'waiting').mean():7.0f} "
              f"{g(n, 'mean_speed').mean():5.1f} ±{g(n, 'mean_speed').std():4.1f} {g(n, 'mean_speed_right').mean():6.1f} {g(n, 'mean_speed_left').mean():6.1f} "
              f"{100 * g(n, 'frac_slow').mean():5.1f}% {g(n, 'travel_time').mean():6.0f}s {'     -' if np.isnan(fr) else f'{100 * fr:5.1f}%'} "
              f"{int((g(n, 'system_speed') > g('human', 'system_speed')).sum()):>3d}/{args.seeds:<2d} {int(g(n, 'collisions').sum()):>5d}")
    print("better = seeds with a higher system speed (mean speed counting waiting vehicles as standing) than human drivers")


if __name__ == "__main__":
    main()

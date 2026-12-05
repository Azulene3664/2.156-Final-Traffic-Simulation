"""Compare AV controllers on the on-ramp road (10 test seeds) -> ramp/results_compare.csv

    python ramp/compare.py                              # demand 2000 + 400 veh/h, every 10th vehicle an AV
    python ramp/compare.py --q_main 2200 --av_every 20  # other demand / AV share (controllers are not re-tuned)
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from controllers import Linear, make, pi_saturation  # noqa: E402
from rollout import V_TARGET_MAX, rollout  # noqa: E402

KEYS = ["controller", "seed", "q_main", "q_ramp", "av_every", "outflow_vph", "waiting", "system_speed", "mean_speed", "speed_std",
        "frac_slow", "travel_time", "rms_acc", "filter_rate", "hard_brake_rate", "collisions"]


def load_ppo(path):
    from stable_baselines3 import PPO
    from env import MLP, actor_weights
    return MLP(actor_weights(PPO.load(path, device="cpu", custom_objects=dict(
        learning_rate=0.0, lr_schedule=lambda _: 0.0, clip_range=lambda _: 0.2))))


def controllers():
    c = {"human": None,
         "fixed target 20 m/s": lambda obs: np.full(len(obs), 2.0 * 20.0 / V_TARGET_MAX - 1.0),
         "PI saturation (Stern et al.)": pi_saturation}
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp", "linear_cma_seed*.json"))):
        c["linear CMA-ES seed " + p[-6]] = Linear(json.load(open(p))["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp", "ppo_seed*.zip"))):
        c["PPO seed " + p[-5]] = load_ppo(p)
    # merge-aware controllers: they also observe the distance to the merge point and whether a vehicle waits on the ramp
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp_aware", "*_cma_seed*.json"))):
        d = json.load(open(p))
        c[f"merge-aware {d['kind']} CMA-ES seed {p[-6]}"] = make(d["kind"], d["params"])
    for p in sorted(glob.glob(os.path.join(ROOT, "models", "ramp_aware", "ppo7_seed*.zip"))):
        c["merge-aware PPO seed " + p[-5]] = load_ppo(p)
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--q_main", type=float, default=2000.0)
    ap.add_argument("--q_ramp", type=float, default=400.0)
    ap.add_argument("--av_every", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(HERE, "results_compare.csv"))
    args = ap.parse_args()
    ctrl = controllers()
    rows = []
    for name, pol in ctrl.items():
        for seed in range(args.seeds):
            r = rollout(seed, pol, av_every=args.av_every, q_main=args.q_main, q_ramp=args.q_ramp)
            r.update(controller=name, av_every=args.av_every)
            rows.append(r)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(KEYS)
        for r in rows:
            w.writerow([r[k] for k in KEYS])
    print(f"demand {args.q_main:.0f} + {args.q_ramp:.0f} veh/h, every {args.av_every}th main-road vehicle is an AV, {args.seeds} test seeds, 900 s after a 300 s warm-up")
    print(f"  {'controller':34s} {'outflow':>12s} {'waiting':>7s} {'speed':>11s} {'<5 m/s':>6s} {'travel':>7s} {'rmsacc':>6s} {'filter':>6s} {'hardbr':>6s} {'better':>6s} {'crash':>5s}")
    g = lambda n, k: np.array([r[k] for r in rows if r["controller"] == n], dtype=float)
    for n in ctrl:
        fr, hb = g(n, "filter_rate").mean(), g(n, "hard_brake_rate").mean()
        print(f"  {n:34s} {g(n, 'outflow_vph').mean():6.0f} ±{g(n, 'outflow_vph').std():4.0f} {g(n, 'waiting').mean():7.0f} "
              f"{g(n, 'mean_speed').mean():5.1f} ±{g(n, 'mean_speed').std():4.1f} {100 * g(n, 'frac_slow').mean():5.1f}% {g(n, 'travel_time').mean():6.0f}s "
              f"{g(n, 'rms_acc').mean():6.2f} {'     -' if np.isnan(fr) else f'{100 * fr:5.1f}%'} {'     -' if np.isnan(hb) else f'{100 * hb:5.1f}%'} "
              f"{int((g(n, 'outflow_vph') > g('human', 'outflow_vph')).sum()):>3d}/{args.seeds:<2d} {int(g(n, 'collisions').sum()):>5d}")
    print("outflow = vehicles/hour leaving the road; waiting = vehicles that could not enter by the end; speed = mean speed on the road;"
          "\n<5 m/s = share of vehicle-time below 5 m/s; travel = mean travel time; better = seeds with higher outflow than human drivers only")


if __name__ == "__main__":
    main()
